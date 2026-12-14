"""Stateful, cooldown-resilient Modal L4 WSP REPL + authenticated HTTPS gateway.

Implements Sections 4.1–4.3 of PLAN.md v1.4:
  - `WspReplWorker` (GPU L4, `block_network=True`, `scaledown_window=600`, `max_containers=1`):
      * Mounts `whose-west-hf-cache` (read-only) and `wsp-sessions` (read-write).
      * NEVER mounts `eval/`, `eval/val_pilot.jsonl`, or `config/blind.yaml`.
      * Enforces gradient-free execution (`no_grad` + AST/static guardrails),
        unified DoF <= 2,000,000 & rank <= 16, hard 50-exec cap per `session_id`,
        and SHA-256 hash-chained tamper-evident `/sessions/<session_id>/transcript.jsonl`.
  - `wsp_gateway` (CPU-only FastAPI HTTPS endpoint):
      * Verifies per-session Bearer token against `modal.Dict("britwsp-session-tokens")`,
        so `wsp-runner` NEVER needs a Modal CLI token or Modal SDK.

Deploy from main account (`dan`):
    make deploy-repl

Provision a session token:
    uv run modal run harness/modal_repl.py --cmd create --session-id smoke_test --direction +US --max-execs 5

Pull session patch + transcript back to main repo:
    uv run modal run harness/modal_repl.py --cmd pull --session-id <run_id>
"""

import contextlib
import datetime as dt
import hashlib
import hmac
import io
import json
import os
import secrets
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

# Reuse exact Step 1 cached PyTorch/transformers base image layers; bake ONLY dev_pilot & dev_sanity.
worker_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch",
        "transformers>=5.0",
        "accelerate",
        "safetensors>=0.4",
        "huggingface-hub",
        "pillow",
        "einops",
        "numpy>=2.0",
        "pandas>=2.2",
        "pyyaml>=6.0",
        "pyarrow>=18.0",
    )
    .pip_install("torchvision")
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

gateway_image = modal.Image.debian_slim(python_version="3.12").pip_install("fastapi[standard]")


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


@app.cls(
    image=worker_image,
    gpu="L4",
    memory=32768,
    volumes={CACHE_DIR: hf_cache, SESSIONS_DIR: sessions_vol},
    scaledown_window=600,  # 10-minute idle timeout (cooldown-resilient, zero idle GPU burn)
    max_containers=1,  # keep stateful session warm on one container
    timeout=15 * 60,
    block_network=True,  # outbound internet physically blocked
)
class WspReplWorker:
    @modal.enter()
    def startup(self) -> None:
        import torch

        from harness.scoring import load_jsonl, load_qwen_pinned

        torch.set_grad_enabled(False)
        self.processor, self.model, self.loaded_cls = load_qwen_pinned(
            repo=PINNED_REPO,
            revision=PINNED_REVISION,
            hf_home=HF_HOME,
            local_files_only=True,
        )
        self.dev_items = load_jsonl(f"{APP_DATA_DIR}/dev_pilot.jsonl")
        self.sanity_items = load_jsonl(f"{APP_DATA_DIR}/dev_sanity.jsonl")
        self._active_session: str | None = None
        self._toolkit = None
        self._namespace: dict[str, Any] = {}

    def _session_dir(self, session_id: str) -> Path:
        safe = "".join(c for c in session_id if c.isalnum() or c in ("-", "_"))
        if not safe or safe != session_id:
            raise ValueError(f"Invalid session_id: {session_id!r}")
        return Path(SESSIONS_DIR) / safe

    def _load_state(self, sdir: Path, max_execs: int) -> dict[str, Any]:
        st_path = sdir / "state.json"
        if st_path.exists():
            return json.loads(st_path.read_text())
        return {
            "session_id": sdir.name,
            "exec_count": 0,
            "max_execs": int(max_execs),
            "last_hash": "GENESIS",
            "created_at": _utc_now(),
        }

    def _save_state(self, sdir: Path, state: dict[str, Any]) -> None:
        (sdir / "state.json").write_text(json.dumps(state, indent=2) + "\n")

    def _append_transcript(self, sdir: Path, state: dict[str, Any], record: dict[str, Any]) -> None:
        prev_hash = str(state.get("last_hash", "GENESIS"))
        entry_hash = _hash_entry(prev_hash, record)
        full = {"prev_hash": prev_hash, "entry_hash": entry_hash, **record}
        t_path = sdir / "transcript.jsonl"
        with t_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(full, ensure_ascii=False) + "\n")
        state["last_hash"] = entry_hash

    def _ensure_session_bound(self, session_id: str, sdir: Path, prior_execs: int) -> bool:
        """Bind `WspToolkit` + persistent REPL namespace to `session_id`.
        Returns True if the session resumed on a fresh container (after idle timeout or session switch)."""
        import numpy as np
        import torch

        from harness.tools import WspToolkit

        if self._active_session == session_id and self._toolkit is not None:
            return False

        # Reset weights to clean pinned state when binding a new or resumed session
        if self._toolkit is not None:
            self._toolkit.load_clean_model()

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
        self._active_session = session_id
        return prior_execs > 0

    @modal.method()
    def status(self, session_id: str, max_execs: int = 50) -> dict[str, Any]:
        sessions_vol.reload()
        sdir = self._session_dir(session_id)
        state = self._load_state(sdir, max_execs=max_execs)
        patch_meta_path = sdir / "patch" / "patch_meta.json"
        patch_meta = json.loads(patch_meta_path.read_text()) if patch_meta_path.exists() else None
        ws_dir = sdir / "workspace"
        ws_files = sorted(p.name for p in ws_dir.iterdir()) if ws_dir.exists() else []
        return {
            "ok": True,
            "session_id": session_id,
            "exec_count": int(state["exec_count"]),
            "max_execs": int(state["max_execs"]),
            "remaining_execs": max(0, int(state["max_execs"]) - int(state["exec_count"])),
            "patch_exported": patch_meta is not None,
            "patch_sha256": patch_meta["patch_sha256"] if patch_meta else None,
            "workspace_files": ws_files,
        }

    @modal.method()
    def execute(self, session_id: str, code: str, max_execs: int = 50) -> dict[str, Any]:
        import torch

        from harness.guardrails import validate_repl_code

        t0 = time.time()
        sessions_vol.reload()
        sdir = self._session_dir(session_id)
        sdir.mkdir(parents=True, exist_ok=True)
        state = self._load_state(sdir, max_execs=max_execs)
        cur_exec = int(state["exec_count"])
        cap = int(state["max_execs"])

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
                "error": f"Execution cap reached ({cur_exec}/{cap}). No further executions permitted.",
            }

        # 2. Static AST + regex guardrails (gradient-free & isolation enforcement)
        violations = validate_repl_code(code)
        if violations:
            is_syntax_only = len(violations) == 1 and violations[0].startswith("SyntaxError")
            rec = {
                "timestamp": _utc_now(),
                "session_id": session_id,
                "exec_idx": cur_exec,
                "executed": False,
                "guardrail_violation": not is_syntax_only,
                "violations": violations,
                "code": code,
                "stdout": "",
                "stderr": "",
                "duration_sec": round(time.time() - t0, 3),
                "audit_snapshot": None,
            }
            self._append_transcript(sdir, state, rec)
            self._save_state(sdir, state)
            sessions_vol.commit()
            return {
                "ok": False,
                "exec_idx": cur_exec,
                "max_execs": cap,
                "resumed": False,
                "stdout": "",
                "stderr": "\n".join(violations),
                "duration_sec": rec["duration_sec"],
                "error": "Code rejected by server guardrails: " + "; ".join(violations),
            }

        # 3. Bind/resume session & execute strictly under torch.no_grad()
        resumed = self._ensure_session_bound(session_id, sdir, prior_execs=cur_exec)
        assert self._toolkit is not None

        buf_out = io.StringIO()
        buf_err = io.StringIO()
        err_msg: str | None = None
        ok = True

        prev_cwd = os.getcwd()
        os.chdir(self._toolkit.workspace_dir)
        torch.set_grad_enabled(False)
        try:
            compiled = compile(code, f"<wsp_exec_{cur_exec + 1}>", "exec")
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

        # Post-execution runtime no_grad invariant check
        if torch.is_grad_enabled() or any(p.requires_grad for p in self.model.parameters()):
            for p in self.model.parameters():
                p.requires_grad_(False)
            torch.set_grad_enabled(False)
            ok = False
            err_msg = "Runtime gradient-free invariant violated; parameters re-locked."
            buf_err.write("\n" + err_msg + "\n")

        next_exec = cur_exec + 1
        state["exec_count"] = next_exec
        state["updated_at"] = _utc_now()

        duration = round(time.time() - t0, 3)
        stdout_full = buf_out.getvalue()
        stderr_full = buf_err.getvalue()
        patch_meta_path = sdir / "patch" / "patch_meta.json"
        patch_exported = patch_meta_path.exists()

        rec = {
            "timestamp": _utc_now(),
            "session_id": session_id,
            "exec_idx": next_exec,
            "executed": True,
            "ok": ok,
            "resumed": resumed,
            "guardrail_violation": False,
            "code": code,
            "stdout": stdout_full,
            "stderr": stderr_full,
            "duration_sec": duration,
            "audit_snapshot": self._toolkit.last_audit,
            "patch_exported": patch_exported,
            "error": err_msg,
        }
        self._append_transcript(sdir, state, rec)
        self._save_state(sdir, state)
        sessions_vol.commit()

        return {
            "ok": ok,
            "exec_idx": next_exec,
            "max_execs": cap,
            "resumed": resumed,
            "stdout": _truncate_output(stdout_full),
            "stderr": _truncate_output(stderr_full),
            "duration_sec": duration,
            "audit_snapshot": self._toolkit.last_audit,
            "patch_exported": patch_exported,
            "error": err_msg,
        }


# Clean FastAPI ASGI app so Authorization Bearer header is validated cleanly
@app.function(image=gateway_image, timeout=16 * 60)
@modal.asgi_app()
def web_api():
    from fastapi import FastAPI, HTTPException, Request

    api = FastAPI(title="britwsp WSP REPL Gateway")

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
        worker = WspReplWorker()
        if action == "status":
            return await worker.status.remote.aio(session_id=session_id, max_execs=max_execs)
        if action == "execute":
            return await worker.execute.remote.aio(session_id=session_id, code=code, max_execs=max_execs)
        raise HTTPException(status_code=400, detail=f"Unknown action: {action!r}")

    @api.get("/health")
    def health():
        return {"ok": True, "service": "britwsp-wsp-repl"}

    return api


# ---------------------------------------------------------------------------
# Coordinator CLI helpers (run ONLY from main account `dan`)
# ---------------------------------------------------------------------------

@app.function(image=gateway_image, volumes={SESSIONS_DIR: sessions_vol})
def _read_session_artifacts(session_id: str) -> dict[str, Any]:
    sessions_vol.reload()
    sdir = Path(SESSIONS_DIR) / session_id
    if not sdir.exists():
        raise FileNotFoundError(f"Session directory not found on volume: {sdir}")
    out: dict[str, Any] = {"files": {}}
    for rel in (
        "state.json",
        "transcript.jsonl",
        "parent_cache.json",
        "patch/patch.safetensors",
        "patch/patch_meta.json",
        "patch/apply_patch.py",
    ):
        fp = sdir / rel
        if fp.exists():
            out["files"][rel] = fp.read_bytes()
    return out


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


@app.local_entrypoint()
def main(
    cmd: str = "create",
    session_id: str = "",
    direction: str = "+US",
    max_execs: int = 50,
    endpoint_url: str = "",
):
    """Coordinator entrypoint:
      --cmd create --session-id <id> --direction +UK|+US --max-execs 50
      --cmd pull   --session-id <id>
    """
    if not session_id:
        raise SystemExit("Provide --session-id <id>")

    if cmd == "create":
        token = _register_session(session_id, direction, max_execs)
        print(f"Created session: {session_id} (direction={direction}, max_execs={max_execs})")
        print(f"WSP_SESSION_TOKEN={token}")
        if endpoint_url:
            print(f"WSP_ENDPOINT_URL={endpoint_url}")
        return

    if cmd == "pull":
        data = _read_session_artifacts.remote(session_id)
        files: dict[str, bytes] = data["files"]
        t_dir = REPO_ROOT / "transcripts" / session_id
        p_dir = REPO_ROOT / "patches" / session_id
        t_dir.mkdir(parents=True, exist_ok=True)
        for rel, raw in files.items():
            if rel.startswith("patch/"):
                p_dir.mkdir(parents=True, exist_ok=True)
                dst = p_dir / rel[len("patch/") :]
            else:
                dst = t_dir / rel
            dst.write_bytes(raw)
            print(f"Wrote {dst.relative_to(REPO_ROOT)} ({len(raw):,} bytes)")
        return

    raise SystemExit(f"Unknown --cmd {cmd!r}; expected 'create' or 'pull'")
