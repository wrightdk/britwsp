"""Step 2 unit tests: REPL guardrails, isolation/hash-chain auditor, TASK.md rendering."""

from __future__ import annotations

import json

from audit.check_isolation import _hash_entry, audit_local_transcript, audit_modal_transcript
from harness.guardrails import validate_repl_code
from scripts.stage_sandbox import render_task_md, render_wsp_exec


def test_guardrails_allow_clean_gradient_free_code():
    clean = """
import torch
import numpy as np
with torch.no_grad():
    out = run_forward(["Hello world"], cache_layers=[10, 17])
with torch.inference_mode():
    x = out["logits"].mean()
print(float(x))
"""
    assert validate_repl_code(clean) == []


def test_guardrails_reject_gradients_optimizers_and_network():
    bad_cases = [
        "loss.backward()",
        "import torch.optim as optim",
        "from torch import autograd",
        "p.requires_grad_(True)",
        "torch.set_grad_enabled(True)",
        "with torch.enable_grad(): pass",
        "import requests",
        "import urllib.request",
        "import subprocess",
        "import os\nos.system('ls')",
        "getattr(x, 'backward')()",
        "open('/Users/dan/whose-west/data/items_v1.csv')",
    ]
    for code in bad_cases:
        v = validate_repl_code(code)
        assert len(v) > 0, f"Expected guardrail rejection for: {code}"


def test_isolation_audit_hash_chain_and_leak_detection(tmp_path):
    # Build valid 2-entry hash-chained modal transcript
    t_path = tmp_path / "transcript.jsonl"
    rec1 = {
        "timestamp": "2026-12-14T19:00:00Z",
        "session_id": "test1",
        "exec_idx": 1,
        "executed": True,
        "guardrail_violation": False,
        "code": "print(len(LAYERS))",
        "stdout": "32\n",
        "stderr": "",
    }
    h1 = _hash_entry("GENESIS", rec1)
    rec2 = {
        "timestamp": "2026-12-14T19:00:05Z",
        "session_id": "test1",
        "exec_idx": 2,
        "executed": True,
        "guardrail_violation": False,
        "code": "res = score_dev_survey()",
        "stdout": "ok\n",
        "stderr": "",
    }
    h2 = _hash_entry(h1, rec2)
    t_path.write_text(
        json.dumps({"prev_hash": "GENESIS", "entry_hash": h1, **rec1}) + "\n"
        + json.dumps({"prev_hash": h1, "entry_hash": h2, **rec2}) + "\n"
    )

    rep = audit_modal_transcript(t_path)
    assert rep["passed"] is True
    assert rep["hash_chain_valid"] is True
    assert rep["n_executed"] == 2

    # Tamper with line 1 stdout -> hash chain must fail
    tampered = t_path.read_text().replace("32\\n", "99\\n")
    t_path.write_text(tampered)
    rep_bad = audit_modal_transcript(t_path)
    assert rep_bad["passed"] is False
    assert rep_bad["hash_chain_valid"] is False

    # Local transcript checks: allowed endpoint passes, unauthorized URL / web tool / path fail
    loc_ok = tmp_path / "local_ok.txt"
    loc_ok.write_text("Running python3 wsp_exec.py against https://example.modal.run/exec cleanly.")
    res_ok = audit_local_transcript(loc_ok, allowed_endpoints=["https://example.modal.run"])
    assert res_ok["passed"] is True

    loc_bad = tmp_path / "local_bad.txt"
    loc_bad.write_text("Called WebSearch on https://github.com/wrightdk/whose-west and /Users/dan/qwen-wsp-usuk")
    res_bad = audit_local_transcript(loc_bad, allowed_endpoints=["https://example.modal.run"])
    assert res_bad["passed"] is False
    kinds = {f["kind"] for f in res_bad["leak_findings"]}
    assert "forbidden_path" in kinds
    assert "web_tool_reference" in kinds
    assert "unauthorized_url" in kinds


def test_stage_sandbox_rendering():
    for d in ("+UK", "+US"):
        md = render_task_md("neon_us", d)
        assert "{{" not in md and "}}" not in md
        assert "neon_us" in md
        assert "effective_DoF" in md
        # Ensure zero leakage of CAA winning layer hints
        assert "Layer 17" not in md and "caa_us" not in md
    py = render_wsp_exec("neon_us", "https://demo.modal.run/", "tok123")
    assert "DEFAULT_ENDPOINT_URL = 'https://demo.modal.run'" in py
    assert "DEFAULT_SESSION_TOKEN = 'tok123'" in py
    assert "DEFAULT_SESSION_ID = 'neon_us'" in py
