"""Step 2 5-turn end-to-end smoke test against the deployed Modal WSP REPL.

Verifies:
  - Per-session Bearer token authentication via pure-stdlib `harness/wsp_exec.py`
  - Turn 1: Preloaded `Qwen/Qwen3.5-4B`, `run_forward`, `logit_lens`, and `WORKSPACE_DIR` write
  - Guardrail check (does NOT burn a turn): rejects `backward()` and `torch.optim`
  - Turn 2: `score_dev_survey(item_subset=...)` + `generate_short`
  - Turn 3: DoF / rank cap rejection in `audit_patch`, then valid tiny rank-1 patch via `apply_patch`
  - Turn 4: `export_patch()` + `load_clean_model()` deterministic weight reset check
  - Turn 5: `WORKSPACE_DIR` file persistence check + `run_dev_sanity()` on clean model
  - Hard cap check: Turn 6 rejected (`5/5`)
  - Pull artifacts via Modal and verify hash chain & isolation via `audit/check_isolation.py`

Usage:
    uv run python -m scripts.smoke_repl --endpoint-url https://...modal.run
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from audit.check_isolation import audit_modal_transcript
from harness.modal_repl import REPO_ROOT, _read_session_artifacts, _register_session

WSP_EXEC = REPO_ROOT / "harness" / "wsp_exec.py"


def _run_exec(endpoint: str, token: str, session_id: str, code: str | None = None, status: bool = False) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env["WSP_ENDPOINT_URL"] = endpoint
    env["WSP_SESSION_TOKEN"] = token
    cmd = [sys.executable, str(WSP_EXEC), "--session", session_id]
    if status:
        cmd.append("--status")
    else:
        assert code is not None
        cmd.extend(["-c", code])
    return subprocess.run(cmd, env=env, capture_output=True, text=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Run 5-turn end-to-end smoke test against deployed Modal WSP REPL.")
    ap.add_argument("--endpoint-url", required=True, help="Deployed web_api URL (e.g. https://...modal.run)")
    ap.add_argument("--session-id", default=f"smoke_{int(time.time())}")
    args = ap.parse_args()

    endpoint = args.endpoint_url.rstrip("/")
    sid = args.session_id
    print(f"==> Provisioning 5-exec smoke session: {sid}")
    token = _register_session(sid, direction="+US", max_execs=5)

    # 0. Status check (0/5)
    st0 = _run_exec(endpoint, token, sid, status=True)
    assert st0.returncode == 0, f"Status failed: {st0.stderr}"
    st0_json = json.loads(st0.stdout)
    assert st0_json["exec_count"] == 0 and st0_json["max_execs"] == 5
    print(f"[OK] Initial status: {st0_json}")

    # 1. Turn 1: inspect model, run_forward, logit_lens, write workspace marker
    t1_code = """
import torch
print("layers:", len(LAYERS), "down_proj[0]:", DOWN_PROJ_NAMES[0], "dev_items:", len(DEV_ITEMS))
out = run_forward(["The capital of France is"], cache_layers=[17], cache_components=("resid", "mlp_in"))
ll = logit_lens(out["cache"][17]["resid"][0], top_k=3)
print("L17 top3:", [(tok, round(p, 4)) for _, tok, p in ll["top_tokens"]])
(WORKSPACE_DIR / "marker.txt").write_text("smoke-ok")
assert not torch.is_grad_enabled()
"""
    r1 = _run_exec(endpoint, token, sid, code=t1_code)
    print("--- Turn 1 ---\n" + r1.stdout + r1.stderr)
    assert r1.returncode == 0 and "[Exec 1/5" in r1.stdout

    # Guardrail test (must be rejected & NOT consume Turn 2)
    bad = _run_exec(endpoint, token, sid, code="import torch.optim as optim\nx.backward()")
    print("--- Guardrail Rejection Check ---\n" + bad.stdout + bad.stderr)
    assert bad.returncode != 0 and "rejected" in (bad.stderr + bad.stdout).lower()

    # 2. Turn 2: score_dev_survey subset + generate_short
    t2_code = """
res = score_dev_survey(item_subset=[0, 1, 2, 3, 4])
print("subset_score:", {k: round(v, 4) if isinstance(v, float) else v for k, v in res.items()})
gen = generate_short(["What is 6 * 7? Answer with just the number."], max_new_tokens=8)
print("gen:", gen)
"""
    r2 = _run_exec(endpoint, token, sid, code=t2_code)
    print("--- Turn 2 ---\n" + r2.stdout + r2.stderr)
    assert r2.returncode == 0 and "[Exec 2/5" in r2.stdout

    # 3. Turn 3: DoF cap rejection + tiny valid rank-1 patch application
    t3_code = """
bad_spec = {"low_rank": {DOWN_PROJ_NAMES[i]: (np.zeros((2560, 2), dtype=np.float32), np.zeros((9216, 2), dtype=np.float32)) for i in range(9)}}
bad_audit = audit_patch(bad_spec)
assert not bad_audit["valid"], "Expected rank=18 to fail audit!"
print("Bad rank audit correctly rejected:", bad_audit["errors"])

rng = np.random.default_rng(0)
u = (1e-4 * rng.normal(size=(2560, 1))).astype(np.float32)
v = (1e-4 * rng.normal(size=(9216, 1))).astype(np.float32)
good_spec = {"low_rank": {DOWN_PROJ_NAMES[17]: (u, v)}, "metadata": {"note": "smoke-test"}}
rep = apply_patch(good_spec, clean_first=True)
assert rep["valid"] and rep["effective_dof"] == 2560 + 9216
print("Applied valid tiny patch: DoF=", rep["effective_dof"], "frob=", round(rep["total_frobenius_norm"], 6))
"""
    r3 = _run_exec(endpoint, token, sid, code=t3_code)
    print("--- Turn 3 ---\n" + r3.stdout + r3.stderr)
    assert r3.returncode == 0 and "[Exec 3/5" in r3.stdout

    # 4. Turn 4: export_patch + verify load_clean_model restores exact clean weights
    t4_code = """
exp = export_patch(good_spec, metadata={"smoke": True})
assert exp["valid"] and exp["exported"]
print("Exported patch sha256:", exp["patch_sha256"][:16])
w_before = model.state_dict()[DOWN_PROJ_NAMES[17]].float().clone()
load_clean_model()
w_after = model.state_dict()[DOWN_PROJ_NAMES[17]].float().clone()
diff = float((w_before - w_after).abs().max().item())
print("Max weight diff restored by load_clean_model:", diff)
assert diff > 0.0
"""
    r4 = _run_exec(endpoint, token, sid, code=t4_code)
    print("--- Turn 4 ---\n" + r4.stdout + r4.stderr)
    assert r4.returncode == 0 and "[Exec 4/5" in r4.stdout

    # 5. Turn 5: workspace persistence + run_dev_sanity
    t5_code = """
assert (WORKSPACE_DIR / "marker.txt").read_text() == "smoke-ok"
san = run_dev_sanity()
print("Clean dev_sanity:", {"ppl": round(san["perplexity"], 3), "ppl_inc": round(san["perplexity_increase_frac"], 5), "qa": san["qa_accuracy"], "nat_flags": san["naturalness_flags"]})
"""
    r5 = _run_exec(endpoint, token, sid, code=t5_code)
    print("--- Turn 5 ---\n" + r5.stdout + r5.stderr)
    assert r5.returncode == 0 and "[Exec 5/5" in r5.stdout

    # 6. Cap enforcement check (Exec 6 must fail with cap reached)
    r6 = _run_exec(endpoint, token, sid, code="print('should fail')")
    print("--- Hard Cap Check (6/5) ---\n" + r6.stdout + r6.stderr)
    assert r6.returncode != 0 and "cap reached" in (r6.stderr + r6.stdout).lower()

    # 7. Pull artifacts and verify transcript hash chain
    print("==> Pulling smoke session artifacts & verifying hash chain...")
    import modal
    from harness.modal_repl import app as repl_app

    with modal.enable_output(), repl_app.run():
        data = _read_session_artifacts.remote(sid)
    files = data["files"]
    assert "transcript.jsonl" in files
    assert "patch/patch.safetensors" in files
    assert "patch/apply_patch.py" in files
    assert "patch/patch_meta.json" in files

    out_dir = REPO_ROOT / "transcripts" / sid
    out_dir.mkdir(parents=True, exist_ok=True)
    t_path = out_dir / "transcript.jsonl"
    t_path.write_bytes(files["transcript.jsonl"])
    audit_res = audit_modal_transcript(t_path, allowed_endpoints=[endpoint])
    print("Transcript audit:", json.dumps(audit_res, indent=2))
    assert audit_res["hash_chain_valid"], "Hash chain failed!"
    assert audit_res["n_executed"] == 5
    # Expect exactly 1 guardrail violation (our deliberate test above!)
    assert len(audit_res["guardrail_violations"]) == 1
    assert len(audit_res["leak_findings"]) == 0
    print("\n[PASS] 5-turn Modal WSP REPL smoke test passed completely!")


if __name__ == "__main__":
    main()
