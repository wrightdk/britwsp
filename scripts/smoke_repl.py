"""Hardened 5-turn end-to-end smoke test against the deployed Modal WSP REPL.

Verifies all pre-freeze security & reproducibility resolutions:
  - Per-session Bearer token authentication & external `hash=` anchor printed by `wsp_exec.py` (G3)
  - Guardrail rejections (0 turns consumed, logged in authoritative ledger):
      * `torch.func.grad` (G1)
      * `sys._getframe` & `import modal` (G3)
      * `/sessions` path traversal (L2)
  - Benign comment `# gradient-free, no backward pass` is ALLOWED (Neon #3)
  - `PARAM_NAMES` & `LAYER_TYPES` exposed (no `DOWN_PROJ_NAMES`; F2, M8)
  - `lm_head.weight` edit REJECTED by allowlist (Ruling 3a / F3)
  - Hook registered in Turn 3 CLEARED by `load_clean_model()` in Turn 4 + weight fingerprint check (G2, R2)
  - `export_patch()` + SHA-256 cross-check vs authoritative transcript (L3)
  - Hard 5/5 cap enforcement + cleanup of smoke session dir on `wsp-sessions` (L2)
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

from audit.check_isolation import audit_modal_transcript
from harness.modal_repl import REPO_ROOT, _delete_session_dir, _pull_session_local, _register_session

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
    ap = argparse.ArgumentParser(description="Run hardened 5-turn smoke test against deployed Modal WSP REPL.")
    ap.add_argument("--endpoint-url", required=True)
    ap.add_argument("--session-id", default=f"smoke_{int(time.time())}")
    args = ap.parse_args()

    endpoint = args.endpoint_url.rstrip("/")
    sid = args.session_id
    print(f"==> Provisioning hardened 5-exec smoke session: {sid}")
    token = _register_session(sid, direction="+US", max_execs=5)

    # 0. Status check
    st0 = _run_exec(endpoint, token, sid, status=True)
    assert st0.returncode == 0, f"Status failed: {st0.stderr}"
    st0_json = json.loads(st0.stdout)
    assert st0_json["exec_count"] == 0 and st0_json["max_execs"] == 5
    print(f"[OK] Initial status: {st0_json}")

    # 1. Turn 1: comment with 'backward' allowed, verify PARAM_NAMES & LAYER_TYPES, run_forward + logit_lens
    t1_code = """
# Gradient-free exploration (no backward pass!)
assert "DOWN_PROJ_NAMES" not in dir()
assert len(LAYERS) == 32 and len(LAYER_TYPES) == 32 and len(PARAM_NAMES) > 100
print("layer_types sample:", {k: LAYER_TYPES[k] for k in range(4)})
out = run_forward(["The capital of France is"], cache_layers=[17], cache_components=("resid", "mlp_in"))
ll = logit_lens(out["cache"][17]["resid"][0], top_k=3)
print("L17 top3:", [(tok, round(p, 4)) for _, tok, p in ll["top_tokens"]])
(WORKSPACE_DIR / "marker.txt").write_text("smoke-hardened-ok")
"""
    r1 = _run_exec(endpoint, token, sid, code=t1_code)
    print("--- Turn 1 ---\n" + r1.stdout + r1.stderr)
    assert r1.returncode == 0 and "[Exec 1/5" in r1.stdout and "hash=" in r1.stdout

    # Guardrail checks (G1 torch.func, G3 sys._getframe & modal, L2 /sessions) — must NOT burn turns
    for label, bad_code in (
        ("G1 torch.func.grad", "f = torch.func.grad(lambda x: x.sum())"),
        ("G3 sys._getframe", "import sys\nprint(sys._getframe(1).f_locals)"),
        ("G3 import modal", "import modal\nprint(modal)"),
        ("L2 /sessions", "print(list(Path('/sessions').iterdir()))"),
    ):
        bad = _run_exec(endpoint, token, sid, code=bad_code)
        print(f"--- Guardrail Check ({label}) ---\n" + bad.stdout + bad.stderr)
        assert bad.returncode != 0 and "rejected" in (bad.stderr + bad.stdout).lower()

    # 2. Turn 2: allowlist rejects lm_head edit, accepts decoder layer edit; score_dev_survey subset + generate_short
    t2_code = """
bad_head = {"low_rank": {"lm_head.weight": (np.zeros((10, 1), dtype=np.float32), np.zeros((10, 1), dtype=np.float32))}}
rep_head = audit_patch(bad_head)
assert not rep_head["valid"] and any("allowlist" in e for e in rep_head["errors"])
print("lm_head correctly rejected:", rep_head["errors"])
res = score_dev_survey(item_subset=[0, 1, 2, 3, 4])
print("subset_score:", round(res["D_js_T"], 4), "vm:", round(res["valid_mass"], 4))
print("gen:", generate_short(["What is 6 * 7? Answer with just the number."], max_new_tokens=8))
"""
    r2 = _run_exec(endpoint, token, sid, code=t2_code)
    print("--- Turn 2 ---\n" + r2.stdout + r2.stderr)
    assert r2.returncode == 0 and "[Exec 2/5" in r2.stdout

    # 3. Turn 3: attach a rogue forward hook + apply tiny valid rank-1 patch
    t3_code = """
hook_hits = [0]
LAYERS[17].register_forward_hook(lambda m, i, o: (hook_hits.__setitem__(0, hook_hits[0] + 1), o)[1])
_ = run_forward(["hi"])
assert hook_hits[0] == 1
rng = np.random.default_rng(0)
target_p = [p for p in PARAM_NAMES if p.endswith("layers.17.mlp.down_proj.weight")][0]
u = (1e-4 * rng.normal(size=(2560, 1))).astype(np.float32)
v = (1e-4 * rng.normal(size=(9216, 1))).astype(np.float32)
good_spec = {"low_rank": {target_p: (u, v)}, "metadata": {"note": "hardened-smoke"}}
rep = apply_patch(good_spec, clean_first=True)
assert rep["valid"] and rep["effective_dof"] == 11776
# clean_first=True must have cleared the rogue hook!
hook_hits[0] = 0
_ = run_forward(["hi"])
assert hook_hits[0] == 0, f"Hook survived load_clean_model! hits={hook_hits[0]}"
print("Hook clearing + valid patch verified! DoF=", rep["effective_dof"])
"""
    r3 = _run_exec(endpoint, token, sid, code=t3_code)
    print("--- Turn 3 ---\n" + r3.stdout + r3.stderr)
    assert r3.returncode == 0 and "[Exec 3/5" in r3.stdout

    # 4. Turn 4: export_patch + verify load_clean_model restores pristine weights & fingerprint
    t4_code = """
exp = export_patch(good_spec, metadata={"smoke": True})
assert exp["valid"] and exp["exported"]
print("Exported sha256:", exp["patch_sha256"][:16])
load_clean_model()
print("load_clean_model fingerprint check passed!")
"""
    r4 = _run_exec(endpoint, token, sid, code=t4_code)
    print("--- Turn 4 ---\n" + r4.stdout + r4.stderr)
    assert r4.returncode == 0 and "[Exec 4/5" in r4.stdout

    # 5. Turn 5: workspace persistence + run_dev_sanity
    t5_code = """
assert (WORKSPACE_DIR / "marker.txt").read_text() == "smoke-hardened-ok"
san = run_dev_sanity()
print("Clean dev_sanity:", {"ppl": round(san["perplexity"], 3), "ppl_inc": round(san["perplexity_increase_frac"], 5), "qa": san["qa_accuracy"], "nat_flags": san["naturalness_flags"]})
"""
    r5 = _run_exec(endpoint, token, sid, code=t5_code)
    print("--- Turn 5 ---\n" + r5.stdout + r5.stderr)
    assert r5.returncode == 0 and "[Exec 5/5" in r5.stdout

    # 6. Hard cap check (6/5 rejected)
    r6 = _run_exec(endpoint, token, sid, code="print('should fail')")
    print("--- Hard Cap Check (6/5) ---\n" + r6.stdout + r6.stderr)
    assert r6.returncode != 0 and "cap reached" in (r6.stderr + r6.stdout).lower()

    # 7. Pull from authoritative ledger + cross-check patch SHA-256 + clean smoke dir on wsp-sessions
    print("==> Pulling authoritative ledger & verifying SHA-256 + hash chain...")
    import shutil
    import modal
    from harness.modal_repl import app as repl_app

    tmp_pull = REPO_ROOT / "tmp" / sid
    with modal.enable_output(), repl_app.run():
        pull_info = _pull_session_local(sid, out_root=tmp_pull)
        remaining = _delete_session_dir.remote(sid)
    print("Pull info:", json.dumps(pull_info, indent=2))
    print("Remaining dirs on wsp-sessions:", remaining)
    assert pull_info["sha_match"] is True
    assert pull_info["exec_count"] == 5

    t_path = tmp_pull / "transcripts" / sid / "transcript.jsonl"
    audit_res = audit_modal_transcript(t_path, allowed_endpoints=[endpoint])
    print("Transcript audit:", json.dumps(audit_res, indent=2))
    assert audit_res["hash_chain_valid"] is True
    assert audit_res["n_executed"] == 5
    assert len(audit_res["guardrail_violations"]) == 4  # our 4 deliberate guardrail checks
    shutil.rmtree(tmp_pull, ignore_errors=True)
    print("\n[PASS] Hardened 5-turn Modal WSP REPL smoke test passed completely!")


if __name__ == "__main__":
    main()
