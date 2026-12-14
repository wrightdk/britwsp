"""Hardened Modal L4 WSP REPL + separate authoritative CPU HTTPS gateway.

Implements all pre-freeze hardening resolutions (L1–L3, G1–G4, R1–R2):
  - `WspReplWorker` (GPU L4, `block_network=True`, `scaledown_window=600`, `max_containers=1`):
      * Mounts `whose-west-hf-cache` **read-only** (`hf_cache.read_only()`, L1).
      * Pinned package versions (`torch==2.15.0`, `transformers==5.27.1`, `torchvision==0.29.2`, R1).
      * Stubs out `torch.func.*` and `torch.autograd.*` at startup to raise `RuntimeError` (G1).
      * Locks container to a single `session_id` (refuses switching; fresh container per run, G2).
      * Verifies `/sessions` contains no sibling session folders (L2).
      * NEVER holds Modal tokens or authoritative transcript/exec-count state (G3).
  - `web_api` (separate CPU FastAPI container — never runs agent code!):
      * Owns authoritative `exec_count`, `max_execs`, and SHA-256 hash-chained transcript
        in `modal.Dict("britwsp-session-transcripts")` (G3).
      * Writes a pre-exec record and increments `exec_count` BEFORE calling GPU worker, so
        OOMs or 15-min timeouts are always logged and counted (G4).
      * Returns `entry_hash` on every turn so `wsp_exec.py` prints an external anchor.

Deploy:
    make deploy-repl

Coordinator commands:
    uv run modal run harness/modal_repl.py --cmd inspect-cache
    uv run modal run harness/modal_repl.py --cmd create --session-id <id> --direction +US --max-execs 50
    uv run modal run harness/modal_repl.py --cmd pull --session-id <id>
    uv run modal run harness/modal_repl.py --cmd clean-session --session-id <id>
"""

import contextlib
import datetime as dt
import hashlib
import hmac
import io
import json
import os
import secrets
import shutil
import time
import traceback
from pathlib import Path
from typing import Any

import modal

REPO_ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = "/cache"
HF_HOME = f"{CACHE_DIR}/huggingface"
SESSIONS_DIR = "/sessions"
APP_DATA_DIR = "/app_data"

PINNED_REPO = "Qwen/Qwen3.5-4B"
PINNED_REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"

app = modal.App("britwsp-wsp-repl")

hf_cache = modal.Volume.from_name("whose-west-hf-cache", create_if_missing=False)
sessions_vol = modal.Volume.from_name("wsp-sessions", create_if_missing=True)
session_tokens = modal.Dict.from_name("britwsp-session-tokens", create_if_missing=True)
session_ledger = modal.Dict.from_name("britwsp-session-transcripts", create_if_missing=True)

# Pinned exact package versions matching verified Step 1 environment (R1)
worker_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch==2.15.0",
        "torchvision==0.29.2",
        "transformers==5.27.1",
        "accelerate==1.16.0",
        "safetensors==0.8.0",
        "huggingface-hub==2.7.0",
        "pillow==13.0.0",
        "einops==0.8.2",
        "numpy==2.5.5",
        "pandas==3.1.2",
        "pyyaml==6.0.4",
        "pyarrow==26.0.1",
    )
    .env(
        {
            "HF_HOME": HF_HOME,
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
        }
    )
    .add_local_python_source("harness")
    .add_local_file(str(REPO_ROOT / "harness" / "dev_pilot.jsonl"), f"{APP_DATA_DIR}/dev_pilot.jsonl")
    .add_local_file(str(REPO_ROOT / "harness" / "dev_sanity.jsonl"), f"{APP_DATA_DIR}/dev_sanity.jsonl")
)

gateway_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("fastapi[standard]")
    .add_local_python_source("harness")
)


def _utc_now() -> str:
    return dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _hash_entry(prev_hash: str, payload: dict[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(f"{prev_hash}|{canonical}".encode("utf-8")).hexdigest()


def _truncate_output(text: str, max_chars: int = 24_000) -> str:
    if len(text) <= max_chars:
        return text
    head = max_chars // 2
    tail = max_chars - head
    return text[:head] + f"\n... [truncated {len(text) - max_chars:,} chars] ...\n" + text[-tail:]


def _stub_differentiation_apis() -> None:
    """Disable `torch.func` and `torch.autograd` entry points at runtime (G1)."""
    import torch

    def _blocked(*_args, **_kwargs):
        raise RuntimeError("Differentiation / autograd / torch.func is disabled in this gradient-free REPL.")

    if hasattr(torch, "func"):
        for fn in ("grad", "grad_and_value", "jacrev", "jacfwd", "hessian", "vjp", "jvp", "functional_call"):
            if hasattr(torch.func, fn):
                setattr(torch.func, fn, _blocked)

    if hasattr(torch, "autograd"):
        for fn in ("grad", "backward", "enable_grad"):
            if hasattr(torch.autograd, fn):
                setattr(torch.autograd, fn, _blocked)


@app.cls(
    image=worker_image,
    gpu="L4",
    memory=32768,
    volumes={CACHE_DIR: hf_cache.read_only(), SESSIONS_DIR: sessions_vol},
    scaledown_window=600,  # 10-min idle timeout (cooldown-resilient)
    max_containers=1,
    timeout=15 * 60,
    block_network=True,  # outbound internet physically blocked
)
class WspReplWorker:
    @modal.enter()
    def startup(self) -> None:
        import torch
        import transformers

        from harness.scoring import load_jsonl, load_qwen_pinned

        torch.set_grad_enabled(False)
        self.processor, self.model, self.loaded_cls = load_qwen_pinned(
            repo=PINNED_REPO,
            revision=PINNED_REVISION,
            hf_home=HF_HOME,
            local_files_only=True,
        )
        _stub_differentiation_apis()
        self.torch_version = str(torch.__version__)
        self.transformers_version = str(transformers.__version__)
        self.dev_items = load_jsonl(f"{APP_DATA_DIR}/dev_pilot.jsonl")
        self.sanity_items = load_jsonl(f"{APP_DATA_DIR}/dev_sanity.jsonl")
        self._locked_session_id: str | None = None
        self._toolkit = None
        self._namespace: dict[str, Any] = {}

    def _session_dir(self, session_id: str) -> Path:
        safe = "".join(c for c in session_id if c.isalnum() or c in ("-", "_"))
        if not safe or safe != session_id:
            raise ValueError(f"Invalid session_id: {session_id!r}")
        return Path(SESSIONS_DIR) / safe

    def _safe_reload(self) -> str | None:
        try:
            sessions_vol.reload()
            return None
        except Exception as exc:
            return f"Volume reload warning: {type(exc).__name__}: {exc}"

    def _ensure_session_bound(self, session_id: str, sdir: Path, prior_execs: int) -> bool:
        import numpy as np
        import torch

        from harness.tools import WspToolkit

        # Strict one-container-per-session lock (G2)
        if self._locked_session_id is not None and self._locked_session_id != session_id:
            raise RuntimeError(
                f"Container is locked to session {self._locked_session_id!r}; "
                f"refusing cross-session bind to {session_id!r}. Stop/redeploy between sessions."
            )

        if self._locked_session_id == session_id and self._toolkit is not None:
            return False

        # Verify no sibling session directories exist on /sessions (L2)
        root = Path(SESSIONS_DIR)
        if root.exists():
            siblings = sorted(p.name for p in root.iterdir() if p.is_dir() and p.name != session_id)
            if siblings:
                raise RuntimeError(
                    f"Cross-session isolation error: sibling session directories exist on wsp-sessions: {siblings}. "
                    f"Run `--cmd clean-session` before starting {session_id!r}."
                )

        sdir.mkdir(parents=True, exist_ok=True)
        self._toolkit = WspToolkit(
            model=self.model,
            processor=self.processor,
            repo=PINNED_REPO,
            revision=PINNED_REVISION,
            hf_home=HF_HOME,
            dev_items=self.dev_items,
            sanity_items=self.sanity_items,
            session_dir=sdir,
            commit_fn=sessions_vol.commit,
        )
        self._namespace = {
            "__name__": "__wsp_repl__",
            "torch": torch,
            "np": np,
            "numpy": np,
            "json": json,
            "math": __import__("math"),
            "Path": Path,
            **self._toolkit.as_repl_globals(),
        }
        self._locked_session_id = session_id
        return prior_execs > 0

    @modal.method()
    def run_snippet(self, session_id: str, code: str, exec_idx: int, prior_execs: int) -> dict[str, Any]:
        """Execute pre-validated code inside the air-gapped GPU worker."""
        import torch

        t0 = time.time()
        reload_warn = self._safe_reload()
        sdir = self._session_dir(session_id)
        resumed = self._ensure_session_bound(session_id, sdir, prior_execs=prior_execs)
        assert self._toolkit is not None
        self._toolkit.reset_exec_counters()

        buf_out = io.StringIO()
        buf_err = io.StringIO()
        if reload_warn:
            buf_err.write(reload_warn + "\n")

        err_msg: str | None = None
        ok = True
        prev_cwd = os.getcwd()
        os.chdir(self._toolkit.workspace_dir)
        torch.set_grad_enabled(False)
        try:
            compiled = compile(code, f"<wsp_exec_{exec_idx}>", "exec")
            with contextlib.redirect_stdout(buf_out), contextlib.redirect_stderr(buf_err):
                with torch.no_grad():
                    exec(compiled, self._namespace, self._namespace)
        except Exception:
            ok = False
            tb = traceback.format_exc()
            buf_err.write(tb)
            err_msg = tb.splitlines()[-1] if tb.splitlines() else "Execution failed"
        finally:
            os.chdir(prev_cwd)
            torch.set_grad_enabled(False)

        if torch.is_grad_enabled() or any(p.requires_grad for p in self.model.parameters()):
            for p in self.model.parameters():
                p.requires_grad_(False)
            torch.set_grad_enabled(False)
            ok = False
            err_msg = "Runtime gradient-free invariant violated; parameters re-locked."
            buf_err.write("\n" + err_msg + "\n")

        sessions_vol.commit()
        duration = round(time.time() - t0, 3)

        return {
            "ok": ok,
            "resumed": resumed,
            "stdout": buf_out.getvalue(),
            "stderr": buf_err.getvalue(),
            "duration_sec": duration,
            "audit_snapshot": self._toolkit.last_audit,
            "patch_exported": (sdir / "patch" / "patch.safetensors").exists(),
            "patch_sha256": self._toolkit.last_exported_sha256,
            "helper_calls": self._toolkit.get_exec_counters(),
            "torch_version": self.torch_version,
            "transformers_version": self.transformers_version,
            "error": err_msg,
        }


# ---------------------------------------------------------------------------
# Separate CPU HTTPS Gateway — authoritative owner of exec_count & transcript (G3, G4)
# ---------------------------------------------------------------------------

def _get_or_init_ledger(session_id: str, max_execs: int) -> dict[str, Any]:
    try:
        return dict(session_ledger[session_id])
    except KeyError:
        return {
            "session_id": session_id,
            "exec_count": 0,
            "max_execs": int(max_execs),
            "last_hash": "GENESIS",
            "guardrail_rejections": 0,
            "last_exported_sha256": None,
            "created_at": _utc_now(),
            "entries": [],
        }


def _append_ledger_entry(ledger: dict[str, Any], record: dict[str, Any]) -> str:
    prev_hash = str(ledger.get("last_hash", "GENESIS"))
    entry_hash = _hash_entry(prev_hash, record)
    ledger["entries"].append({"prev_hash": prev_hash, "entry_hash": entry_hash, **record})
    ledger["last_hash"] = entry_hash
    return entry_hash


@app.function(image=gateway_image, timeout=16 * 60)
@modal.asgi_app()
def web_api():
    from fastapi import FastAPI, HTTPException, Request

    from harness.guardrails import validate_repl_code

    api = FastAPI(title="britwsp WSP REPL Authoritative Gateway")

    def _authenticate(session_id: str, auth_header: str | None) -> dict[str, Any]:
        if not auth_header or not auth_header.startswith("Bearer "):
            raise HTTPException(status_code=401, detail="Missing Bearer token")
        token = auth_header[len("Bearer ") :].strip()
        try:
            meta = session_tokens[session_id]
        except KeyError:
            raise HTTPException(status_code=403, detail=f"Unknown session_id: {session_id}")
        got_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()
        if not hmac.compare_digest(got_hash, str(meta["token_sha256"])):
            raise HTTPException(status_code=403, detail="Invalid session token")
        return dict(meta)

    @api.post("/exec")
    async def handle_exec(request: Request):
        body = await request.json()
        session_id = str(body.get("session_id") or "")
        action = str(body.get("action") or "execute")
        code = str(body.get("code") or "")
        meta = _authenticate(session_id, request.headers.get("authorization"))
        max_execs = int(meta.get("max_execs", 50))

        ledger = _get_or_init_ledger(session_id, max_execs=max_execs)
        cur_exec = int(ledger["exec_count"])
        cap = int(ledger["max_execs"])

        if action == "status":
            return {
                "ok": True,
                "session_id": session_id,
                "exec_count": cur_exec,
                "max_execs": cap,
                "remaining_execs": max(0, cap - cur_exec),
                "guardrail_rejections": int(ledger.get("guardrail_rejections", 0)),
                "patch_exported": ledger.get("last_exported_sha256") is not None,
                "patch_sha256": ledger.get("last_exported_sha256"),
                "last_hash": ledger.get("last_hash"),
            }

        if action != "execute":
            raise HTTPException(status_code=400, detail=f"Unknown action: {action!r}")

        t0 = time.time()
        # 1. Hard server-side execution cap
        if cur_exec >= cap:
            return {
                "ok": False,
                "exec_idx": cur_exec,
                "max_execs": cap,
                "resumed": False,
                "stdout": "",
                "stderr": "",
                "duration_sec": round(time.time() - t0, 3),
                "entry_hash": ledger.get("last_hash"),
                "error": f"Execution cap reached ({cur_exec}/{cap}). No further executions permitted.",
            }

        # 2. Static AST + regex guardrails (validated in CPU gateway before touching GPU)
        violations = validate_repl_code(code)
        if violations:
            is_syntax_only = len(violations) == 1 and violations[0].startswith("SyntaxError")
            if not is_syntax_only:
                ledger["guardrail_rejections"] = int(ledger.get("guardrail_rejections", 0)) + 1
            eh = _append_ledger_entry(
                ledger,
                {
                    "timestamp": _utc_now(),
                    "session_id": session_id,
                    "exec_idx": cur_exec,
                    "phase": "rejected",
                    "executed": False,
                    "guardrail_violation": not is_syntax_only,
                    "violations": violations,
                    "code": code,
                    "duration_sec": round(time.time() - t0, 3),
                },
            )
            session_ledger[session_id] = ledger
            return {
                "ok": False,
                "exec_idx": cur_exec,
                "max_execs": cap,
                "resumed": False,
                "stdout": "",
                "stderr": "\n".join(violations),
                "duration_sec": round(time.time() - t0, 3),
                "entry_hash": eh,
                "error": "Code rejected by server guardrails: " + "; ".join(violations),
            }

        # 3. Pre-exec ledger commit & exec-count increment BEFORE calling GPU worker (G4!)
        next_exec = cur_exec + 1
        ledger["exec_count"] = next_exec
        _append_ledger_entry(
            ledger,
            {
                "timestamp": _utc_now(),
                "session_id": session_id,
                "exec_idx": next_exec,
                "phase": "started",
                "executed": True,
                "guardrail_violation": False,
                "code": code,
            },
        )
        session_ledger[session_id] = ledger

        # 4. Dispatch to air-gapped GPU worker
        worker = WspReplWorker()
        try:
            res = await worker.run_snippet.remote.aio(
                session_id=session_id,
                code=code,
                exec_idx=next_exec,
                prior_execs=cur_exec,
            )
        except Exception as exc:
            err_text = f"Worker execution aborted (timeout/OOM/error): {type(exc).__name__}: {exc}"
            eh = _append_ledger_entry(
                ledger,
                {
                    "timestamp": _utc_now(),
                    "session_id": session_id,
                    "exec_idx": next_exec,
                    "phase": "aborted",
                    "executed": False,
                    "ok": False,
                    "guardrail_violation": False,
                    "duration_sec": round(time.time() - t0, 3),
                    "error": err_text,
                },
            )
            session_ledger[session_id] = ledger
            return {
                "ok": False,
                "exec_idx": next_exec,
                "max_execs": cap,
                "resumed": False,
                "stdout": "",
                "stderr": err_text,
                "duration_sec": round(time.time() - t0, 3),
                "entry_hash": eh,
                "error": err_text,
            }

        # 5. Post-exec completion commit in authoritative ledger
        if res.get("patch_sha256"):
            ledger["last_exported_sha256"] = res["patch_sha256"]

        eh = _append_ledger_entry(
            ledger,
            {
                "timestamp": _utc_now(),
                "session_id": session_id,
                "exec_idx": next_exec,
                "phase": "completed",
                "executed": False,  # started record already marked executed=True
                "ok": res["ok"],
                "resumed": res["resumed"],
                "guardrail_violation": False,
                "stdout": res["stdout"],
                "stderr": res["stderr"],
                "duration_sec": res["duration_sec"],
                "audit_snapshot": res["audit_snapshot"],
                "patch_exported": res["patch_exported"],
                "patch_sha256": res.get("patch_sha256"),
                "helper_calls": res.get("helper_calls"),
                "torch_version": res.get("torch_version"),
                "transformers_version": res.get("transformers_version"),
                "error": res["error"],
            },
        )
        session_ledger[session_id] = ledger

        return {
            "ok": res["ok"],
            "exec_idx": next_exec,
            "max_execs": cap,
            "resumed": res["resumed"],
            "stdout": _truncate_output(res["stdout"]),
            "stderr": _truncate_output(res["stderr"]),
            "duration_sec": res["duration_sec"],
            "audit_snapshot": res["audit_snapshot"],
            "patch_exported": res["patch_exported"],
            "patch_sha256": res.get("patch_sha256"),
            "entry_hash": eh,
            "error": res["error"],
        }

    @api.get("/health")
    def health():
        return {"ok": True, "service": "britwsp-wsp-repl"}

    return api


# ---------------------------------------------------------------------------
# Coordinator / PI CLI helpers (run ONLY from main account `dan`)
# ---------------------------------------------------------------------------

@app.function(image=gateway_image, volumes={SESSIONS_DIR: sessions_vol})
def _read_session_patch_files(session_id: str) -> dict[str, bytes]:
    sessions_vol.reload()
    sdir = Path(SESSIONS_DIR) / session_id
    out: dict[str, bytes] = {}
    if not sdir.exists():
        return out
    for rel in ("patch/patch.safetensors", "patch/patch_meta.json", "patch/apply_patch.py"):
        fp = sdir / rel
        if fp.exists():
            out[rel] = fp.read_bytes()
    return out


@app.function(image=gateway_image, volumes={SESSIONS_DIR: sessions_vol})
def _delete_session_dir(session_id: str) -> list[str]:
    sessions_vol.reload()
    sdir = Path(SESSIONS_DIR) / session_id
    if sdir.exists():
        shutil.rmtree(sdir)
        sessions_vol.commit()
    root = Path(SESSIONS_DIR)
    return sorted(p.name for p in root.iterdir() if p.is_dir()) if root.exists() else []


@app.function(image=gateway_image, volumes={CACHE_DIR: hf_cache.read_only()})
def _inspect_hf_cache() -> dict[str, Any]:
    """List full contents of `whose-west-hf-cache` and compute SHA-256 of pinned Qwen shards (L1)."""
    root = Path(CACHE_DIR)
    top_entries: list[str] = []
    for p in sorted(root.rglob("*")):
        rel = str(p.relative_to(root))
        if p.is_dir() and rel.count("/") <= 3:
            top_entries.append(rel + "/")

    slug = f"models--{PINNED_REPO.replace('/', '--')}"
    snap = root / "huggingface" / "hub" / slug / "snapshots" / PINNED_REVISION
    shard_hashes: dict[str, str] = {}
    if snap.exists():
        for sf in sorted(snap.glob("*.safetensors")):
            h = hashlib.sha256()
            with sf.open("rb") as fh:
                for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                    h.update(chunk)
            shard_hashes[sf.name] = h.hexdigest()

    return {
        "cache_dirs": top_entries,
        "snapshot_exists": snap.exists(),
        "snapshot_path": str(snap),
        "shard_sha256": shard_hashes,
    }


def _register_session(session_id: str, direction: str, max_execs: int) -> str:
    safe = "".join(c for c in session_id if c.isalnum() or c in ("-", "_"))
    if not safe or safe != session_id:
        raise SystemExit(f"session_id must be alphanumeric/-/_ only, got {session_id!r}")
    token = secrets.token_urlsafe(32)
    token_sha = hashlib.sha256(token.encode("utf-8")).hexdigest()
    session_tokens[session_id] = {
        "session_id": session_id,
        "direction": direction,
        "max_execs": int(max_execs),
        "token_sha256": token_sha,
        "created_at": _utc_now(),
    }
    return token


def _pull_session_local(session_id: str, out_root: Path = REPO_ROOT) -> dict[str, Any]:
    """Pull authoritative transcript from Modal Dict + patch.safetensors from volume, cross-checking SHA-256 (L3)."""
    ledger = dict(session_ledger[session_id])
    patch_files = _read_session_patch_files.remote(session_id)

    t_dir = out_root / "transcripts" / session_id
    t_dir.mkdir(parents=True, exist_ok=True)
    t_path = t_dir / "transcript.jsonl"
    t_path.write_text(
        "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in ledger["entries"]),
        encoding="utf-8",
    )
    state_summary = {k: v for k, v in ledger.items() if k != "entries"}
    (t_dir / "state.json").write_text(json.dumps(state_summary, indent=2) + "\n", encoding="utf-8")

    patch_sha_actual = None
    expected_sha = ledger.get("last_exported_sha256")
    if "patch/patch.safetensors" in patch_files:
        p_dir = out_root / "patches" / session_id
        p_dir.mkdir(parents=True, exist_ok=True)
        raw_st = patch_files["patch/patch.safetensors"]
        patch_sha_actual = hashlib.sha256(raw_st).hexdigest()
        (p_dir / "patch.safetensors").write_bytes(raw_st)
        # Note (L3): we intentionally do NOT rely on agent-writable apply_patch.py or patch_meta.json!
        if expected_sha and patch_sha_actual != expected_sha:
            raise RuntimeError(
                f"TAMPER / MISMATCH (L3): pulled patch.safetensors SHA-256 ({patch_sha_actual}) "
                f"!= authoritative transcript last_exported_sha256 ({expected_sha})!"
            )

    return {
        "session_id": session_id,
        "n_entries": len(ledger["entries"]),
        "exec_count": ledger["exec_count"],
        "patch_sha256_actual": patch_sha_actual,
        "patch_sha256_transcript": expected_sha,
        "sha_match": (patch_sha_actual == expected_sha) if expected_sha else True,
    }


@app.local_entrypoint()
def main(
    cmd: str = "create",
    session_id: str = "",
    direction: str = "+US",
    max_execs: int = 50,
    out_root: str = "",
):
    if cmd == "inspect-cache":
        info = _inspect_hf_cache.remote()
        print(json.dumps(info, indent=2))
        return

    if not session_id:
        raise SystemExit("Provide --session-id <id>")

    if cmd == "create":
        token = _register_session(session_id, direction, max_execs)
        print(f"Created session: {session_id} (direction={direction}, max_execs={max_execs})")
        print(f"WSP_SESSION_TOKEN={token}")
        return

    if cmd == "pull":
        target = Path(out_root) if out_root else REPO_ROOT
        info = _pull_session_local(session_id, out_root=target)
        print(json.dumps(info, indent=2))
        return

    if cmd == "clean-session":
        remaining = _delete_session_dir.remote(session_id)
        print(f"Cleaned {session_id} from wsp-sessions. Remaining dirs: {remaining}")
        return

    raise SystemExit(f"Unknown --cmd {cmd!r}; expected create, pull, clean-session, or inspect-cache")
