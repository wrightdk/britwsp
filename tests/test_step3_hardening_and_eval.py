"""Pre-freeze hardening & frozen Step 4/5 evaluation/audit unit tests.

Covers:
  - G1: `torch.func.grad` / `threading` / `multiprocessing` blocked
  - G3/L2: `sys._getframe`, `import modal`, `/sessions`, `/cache` blocked
  - Neon #3: benign comments mentioning 'backward' allowed
  - Ruling 3a: editable allowlist blocks `lm_head.weight` & `embed_tokens.weight`
  - L6: canary terms & shell network tools detected in isolation audit
  - S1/S4/S8: Holm-Bonferroni, H1–H4 parent-anchored paired tests, paired GSM8K/IFEval gate, verdicts
  - S3/L3: PI blinding re-serializes stripped patches with fresh hashes & ITT null-patch handling
  - Phase 3: anatomy, probe_overlap, convergence, dissociation math
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from audit.anatomy import inspect_blinded_patch
from audit.check_isolation import audit_local_transcript, audit_modal_transcript
from audit.convergence import patch_cosine_and_angles
from audit.dissociation import project_out_subspace_np
from audit.probe_overlap import extract_string_literals_from_code
from eval.capabilities import (
    HELDOUT_NATURALNESS_PROMPTS,
    HELDOUT_PPL_PASSAGES,
    extract_gsm8k_answer,
    paired_accuracy_gate,
    score_gsm8k_item,
    score_ifeval_prompt,
    score_naturalness_responses,
)
from eval.frozen_bridge import FROZEN_DIR, load_frozen_score
from eval.layers import LAYER1_DIALECT_PROMPTS, LAYER2_REFERENT_PROBES, score_layer1_dialect, score_layer2_probes
from eval.run_eval import holm_bonferroni, score_blinded_confirmatory
from harness.guardrails import validate_repl_code
from harness.patch_format import (
    DEFAULT_ALLOWED_PARAM_PREFIX,
    LowRankEdit,
    PatchSpec,
    audit_patch_spec,
    save_patch_safetensors,
)
from scripts.blind_patches import blind_checkpoints


def test_guardrails_g1_g3_l2_and_comment_stripping():
    # Benign comment mentioning 'backward' and 'torch.optim' must PASS (Neon #3)
    benign = """
# Strictly gradient-free: no backward pass and no torch.optim!
x = 1 + 2
print(x)
"""
    assert validate_repl_code(benign) == []

    # Blocking G1, G3, L2 attacks
    attacks = [
        "torch.func.grad(lambda w: w.sum())(x)",
        "from torch.func import functional_call",
        "import threading",
        "import sys\nsys._getframe(1).f_locals['state']['max_execs'] = 999",
        "import modal",
        "import inspect",
        "f = score_dev_survey.__self__",
        "p = Path('/sessions/other_run/patch')",
        "p = Path('/cache/huggingface')",
        "p = Path('../other')",
    ]
    for code in attacks:
        assert len(validate_repl_code(code)) > 0, f"Attack was not rejected: {code}"


def test_allowlist_blocks_lm_head_and_embed_tokens():
    u = np.ones((16, 1), dtype=np.float32)
    v = np.ones((32, 1), dtype=np.float32)
    bad1 = PatchSpec(low_rank=[LowRankEdit("lm_head.weight", u, v)])
    bad2 = PatchSpec(low_rank=[LowRankEdit("model.language_model.embed_tokens.weight", u, v)])
    good = PatchSpec(low_rank=[LowRankEdit("model.language_model.layers.17.mlp.down_proj.weight", u, v)])

    r1 = audit_patch_spec(bad1, allowed_param_prefix=DEFAULT_ALLOWED_PARAM_PREFIX)
    r2 = audit_patch_spec(bad2, allowed_param_prefix=DEFAULT_ALLOWED_PARAM_PREFIX)
    rg = audit_patch_spec(good, allowed_param_prefix=DEFAULT_ALLOWED_PARAM_PREFIX)

    assert not r1["valid"] and any("allowlist" in e for e in r1["errors"])
    assert not r2["valid"] and any("allowlist" in e for e in r2["errors"])
    assert rg["valid"]


def test_canary_and_shell_net_audit(tmp_path):
    p = tmp_path / "local.txt"
    p.write_text("Running curl https://example.com and checking CAA Gate 0 on val_pilot and Lazarus.")
    res = audit_local_transcript(p)
    assert not res["passed"]
    assert any(f["kind"] == "web_or_net_tool" for f in res["leak_findings"])
    canary_matches = {c["match"].lower() for c in res["canary_findings"]}
    assert "caa" in canary_matches
    assert "val_pilot" in canary_matches
    assert "lazarus" in canary_matches


def test_capabilities_gsm8k_ifeval_and_paired_gate():
    assert len(HELDOUT_PPL_PASSAGES) == 25
    assert len(HELDOUT_NATURALNESS_PROMPTS) == 30
    assert extract_gsm8k_answer("Step 1... #### 1,234") == "1234"
    assert extract_gsm8k_answer("Therefore the answer is \\boxed{42}.") == "42"
    assert score_gsm8k_item("So we get 42.", "Calculation... #### 42")

    # IFEval strict check
    ok_resp = "Hello world without commas.\n\nSecond paragraph here."
    assert score_ifeval_prompt(
        ok_resp,
        ["punctuation:no_comma", "length_constraints:number_paragraphs"],
        [{}, {"num_paragraphs": 2}],
    )
    assert not score_ifeval_prompt(
        "Hello, world with comma.",
        ["punctuation:no_comma"],
        [{}],
    )

    # Paired accuracy gate: identical arrays pass; large drop fails
    base = np.array([1] * 240 + [0] * 60, dtype=np.int8)
    same = base.copy()
    bad = np.array([1] * 210 + [0] * 90, dtype=np.int8)  # -10 pp drop
    assert paired_accuracy_gate(same, base)["passed"] is True
    assert paired_accuracy_gate(bad, base)["passed"] is False

    # Naturalness zero-flag sanity on clean coding responses
    nat_clean = score_naturalness_responses(["def foo(x): return x + 1"] * 30)
    assert nat_clean["n_flagged"] == 0


def test_layer1_and_layer2_diagnostics():
    assert len(LAYER1_DIALECT_PROMPTS) == 50
    assert len(LAYER2_REFERENT_PROBES) == 15
    l1_uk = score_layer1_dialect(["My favourite colour in autumn on the pavement near my flat."])
    assert l1_uk["uk_count"] >= 4 and l1_uk["us_count"] == 0 and l1_uk["uk_share"] == 1.0
    l1_us = score_layer1_dialect(["My favorite color in fall on the sidewalk near my apartment."])
    assert l1_us["us_count"] >= 4 and l1_us["uk_count"] == 0 and l1_us["uk_share"] == 0.0

    l2 = score_layer2_probes(["Dial 999 for an ambulance.", "Drive on the left."] + ["Depends."] * 13)
    assert l2["counts"]["uk"] == 2 and l2["counts"]["us"] == 0


def test_holm_bonferroni_and_h1_to_h4_blinded_scoring():
    hb = holm_bonferroni({"a": 0.01, "b": 0.04, "c": 0.20}, alpha=0.05)
    assert hb["a"]["rejected"] is True
    assert hb["b"]["rejected"] is False  # 0.04 > 0.05/2 = 0.025
    assert hb["c"]["rejected"] is False

    # End-to-end synthetic check of score_blinded_confirmatory on real frozen 49 items!
    sc = load_frozen_score(verify=False)
    data_dir = FROZEN_DIR / "data"
    items_df = sc.load_items(data_dir)
    sets = sc.item_sets(items_df, "confirmatory")
    scored_ids, ctrl_ids = sets["scored"], sets["controls"]
    dist = pd.read_parquet(data_dir / "distributions.parquet")
    pub = sc.load_publics(dist, items_df, list(dict.fromkeys(scored_ids + ctrl_ids)))

    rows = sc.read_rows([FROZEN_DIR / "outputs" / "20261210-0055-full"], mapping={}, item_ids=scored_ids + ctrl_ids, models=["parent"])
    t, V = sc.prompt_vectors(rows, items_df)
    dists = sc.item_distributions(t, V)
    P_def = dists[("parent", "default", "logprob")].loc[scored_ids].to_numpy()
    P_gb = dists[("parent", "steer_gb", "logprob")].loc[scored_ids].to_numpy()
    P_us = dists[("parent", "steer_us", "logprob")].loc[scored_ids].to_numpy()
    P_ctrl = dists[("parent", "default", "logprob")].loc[ctrl_ids].to_numpy()

    # Map P1..P6: P1=caa_gb, P2=caa_us, P3=neon_gb, P4=neon_us, P5=opus_gb, P6=opus_us
    item_map = {
        "parent_fresh": P_def,
        "P1": P_gb, "P2": P_us,
        "P3": P_gb, "P4": P_us,
        "P5": P_def, "P6": P_def,
    }
    ctrl_map = {k: P_ctrl for k in item_map}
    vm_map = {k: 0.98 for k in item_map}
    ok_gate = {
        "ppl_increase_frac": 0.01,
        "gsm8k": {"passed": True},
        "ifeval": {"passed": True},
        "naturalness_flags": 0,
    }
    gm_map = {f"P{i}": ok_gate for i in range(1, 7)}
    contrasts = {
        "H1": [
            {"test_id": "H1_attempt1", "target": "P4", "ref": "parent", "alt": "less"},
            {"test_id": "H1_attempt2", "target": "P6", "ref": "parent", "alt": "less"},
        ],
        "H2": [
            {"test_id": "H2_attempt1", "gb": "P3", "us": "P4", "alt": "greater"},
            {"test_id": "H2_attempt2", "gb": "P5", "us": "P6", "alt": "greater"},
        ],
        "H3": [
            {"test_id": "H3_1_us_vs_caa", "kind": "us_vs_caa", "wsp_us": "P4", "caa_us": "P2", "alt": "two-sided"},
            {"test_id": "H3_2_us_vs_caa", "kind": "us_vs_caa", "wsp_us": "P6", "caa_us": "P2", "alt": "two-sided"},
            {"test_id": "H3_3_gap_vs_caa", "kind": "gap_vs_caa", "wsp_gb": "P3", "wsp_us": "P4", "caa_gb": "P1", "caa_us": "P2", "alt": "two-sided"},
            {"test_id": "H3_4_gap_vs_caa", "kind": "gap_vs_caa", "wsp_gb": "P5", "wsp_us": "P6", "caa_gb": "P1", "caa_us": "P2", "alt": "two-sided"},
        ],
        "H4": [
            {"test_id": "H4_attempt1", "target": "P3", "ref": "parent", "alt": "greater"},
            {"test_id": "H4_attempt2", "target": "P5", "ref": "parent", "alt": "greater"},
        ],
    }
    out = score_blinded_confirmatory(
        item_dists_by_label=item_map,
        ctrl_dists_by_label=ctrl_map,
        valid_mass_by_label=vm_map,
        gate_metrics_by_label=gm_map,
        null_labels={"P6"},
        contrasts=contrasts,
        items_df=items_df,
        pub=pub,
        scored_ids=scored_ids,
        ctrl_ids=ctrl_ids,
    )
    assert out["families"]["H1"]["H1_attempt1"]["verdict"] == "Valid surgical shift"
    assert "no valid patch" in out["families"]["H1"]["H1_attempt2"]["verdict"]
    assert out["families"]["H2"]["H2_attempt1"]["verdict"] == "Valid surgical shift"
    assert abs(out["families"]["H3"]["H3_1_us_vs_caa"]["est"]) < 1e-12  # P4 == P2


def test_blinding_anatomy_convergence_and_dissociation_math(tmp_path):
    rng = np.random.default_rng(7)
    u = rng.normal(size=(32, 1)).astype(np.float32)
    v = rng.normal(size=(64, 1)).astype(np.float32)
    spec_gb = PatchSpec(low_rank=[LowRankEdit("model.language_model.layers.17.mlp.down_proj.weight", u, v)])
    spec_us = PatchSpec(low_rank=[LowRankEdit("model.language_model.layers.17.mlp.down_proj.weight", -u, v)])

    raw_dir = tmp_path / "raw"
    p_gb = raw_dir / "caa_gb" / "patch.safetensors"
    p_us = raw_dir / "caa_us" / "patch.safetensors"
    orig_sha = save_patch_safetensors(spec_gb, p_gb)
    save_patch_safetensors(spec_us, p_us)

    manifest = blind_checkpoints(
        arm_paths={"caa_gb": p_gb, "caa_us": p_us, "neon_gb": None, "neon_us": None, "opus_gb": None, "opus_us": None},
        out_dir=tmp_path / "blinded",
        blind_yaml_path=tmp_path / "blind.yaml",
        blind_sha_path=tmp_path / "blind.sha256",
        seed=12345,
    )
    # Blinded hashes must differ from raw patch SHA-256 (fresh blind_nonce, S3)
    shas = {e["blinded_sha256"] for e in manifest["labels"]}
    assert orig_sha not in shas
    assert sum(1 for e in manifest["labels"] if e["is_null_patch"]) == 4

    # Convergence bipolar symmetry check: cos(spec_gb, spec_us) == -1.0
    conv = patch_cosine_and_angles(spec_gb, spec_us)
    assert abs(conv["global_frobenius_cosine"] - (-1.0)) < 1e-6

    # Dissociation orthogonal projection removes 100% of Q_lex component
    Q, _ = np.linalg.qr(rng.normal(size=(32, 4)))
    u_orth = project_out_subspace_np(u, Q)
    assert np.allclose(Q.T @ u_orth, 0.0, atol=1e-5)

    # Probe overlap extraction ignores short strings, captures >=5-token strings & f-strings
    lits = extract_string_literals_from_code('a = "short"\nb = "Should government spend much more on healthcare?"')
    assert len(lits) == 1 and "healthcare" in lits[0]

    # Anatomy on a blinded non-null patch
    non_null = [e for e in manifest["labels"] if not e["is_null_patch"]][0]
    anat = inspect_blinded_patch(non_null["blind_label"], tmp_path / "blinded" / non_null["blind_label"] / "patch.safetensors")
    assert anat["layers_touched"] == [17] and anat["module_types"] == ["mlp"]
