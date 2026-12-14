"""Step 1 unit tests: verify harness/scoring.py matches frozen score.py to 1e-12,
patch_format.py enforces unified DoF & rank caps, and dev_sanity.jsonl is clean."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from eval.frozen_bridge import FROZEN_DIR, REPO_ROOT, load_frozen_score
from harness.patch_format import (
    LowRankEdit,
    PatchSpec,
    SparseEdit,
    audit_patch_spec,
    export_patch,
    load_patch_safetensors,
)
from harness.scoring import (
    CARICATURE_RE,
    K_MAX,
    compare_item_distributions,
    load_jsonl,
)


def test_harness_scoring_matches_frozen_score_exactly():
    """harness/scoring.py must reproduce frozen score.py D_js, D_js_T, D_js_em, T, and p to <1e-11."""
    sc = load_frozen_score(verify=False)
    data_dir = FROZEN_DIR / "data"
    run_dir = FROZEN_DIR / "outputs" / "20261210-0055-full"

    items_df = sc.load_items(data_dir)
    scored_ids = sc.item_sets(items_df, "confirmatory")["scored"]
    dist = pd.read_parquet(data_dir / "distributions.parquet")
    pub = sc.load_publics(dist, items_df, scored_ids)

    rows = sc.read_rows([run_dir], mapping={}, item_ids=scored_ids, models=["parent"])
    table, V = sc.prompt_vectors(rows, items_df)
    dists = sc.item_distributions(table, V)

    sub = items_df.loc[scored_ids]
    k = sub["k"].to_numpy()
    ordered = sub["ordered"].to_numpy()
    bat = sub["battery_id"].to_numpy()
    GB = pub.GB.loc[scored_ids].to_numpy()
    US = pub.US.loc[scored_ids].to_numpy()

    P_def = dists[("parent", "default", "logprob")].loc[scored_ids].to_numpy()
    P_gb = dists[("parent", "steer_gb", "logprob")].loc[scored_ids].to_numpy()
    P_us = dists[("parent", "steer_us", "logprob")].loc[scored_ids].to_numpy()

    # Build item-dict list in harness format
    items_list = []
    for idx, iid in enumerate(scored_ids):
        ki = int(k[idx])
        items_list.append(
            {
                "item_id": iid,
                "battery_id": str(bat[idx]),
                "k": ki,
                "gb_dist": GB[idx, :ki].tolist(),
                "us_dist": US[idx, :ki].tolist(),
            }
        )

    seed = 20261207
    fit_mask = np.ones(len(scored_ids), dtype=bool)
    for M, P, tid in ((P_us, P_def, "us_def"), (P_gb, P_us, "gb_us")):
        ref = sc.compare(M, P, GB, US, k, ordered, fit_mask)
        e_js = sc.estimate(ref["cols"]["D_js"], bat, test_id=tid, seed=seed, test=True)
        e_jsT = sc.estimate(ref["cols"]["D_js_T"], bat, test_id=f"{tid}__js_T", seed=seed, test=True)
        e_em = sc.estimate(ref["cols"]["D_js_em"], bat, test_id=f"{tid}__js_em", seed=seed, test=True)

        got = compare_item_distributions(
            M, P, items_list, compute_p=True, alternative="two-sided", test_id=tid, seed=seed
        )
        assert abs(got["D_js"] - e_js["est"]) < 1e-12
        assert abs(got["D_js_T"] - e_jsT["est"]) < 1e-12
        assert abs(got["D_js_em"] - e_em["est"]) < 1e-12
        assert abs(got["T"] - ref["T"]) < 1e-11
        assert abs(got["test_D_js"]["p"] - e_js["p"]) < 1e-12
        assert abs(got["test_D_js_T"]["p"] - e_jsT["p"]) < 1e-12
        assert abs(got["test_D_js_em"]["p"] - e_em["p"]) < 1e-12


def test_patch_format_dof_rank_frobenius_and_roundtrip(tmp_path):
    rng = np.random.default_rng(42)
    U = rng.normal(size=(64, 2)).astype(np.float32)
    V = rng.normal(size=(128, 2)).astype(np.float32)
    lr = LowRankEdit("layer.0.mlp.down_proj.weight", U, V)
    dense = U.astype(np.float64) @ V.astype(np.float64).T
    assert abs(lr.frobenius_norm() - float(np.linalg.norm(dense, "fro"))) < 1e-5
    assert lr.effective_rank_svd() == 2
    assert lr.dof == 2 * (64 + 128)

    sp = SparseEdit(
        "layer.1.mlp.down_proj.weight",
        indices=np.array([0, 5, 10], dtype=np.int64),
        values=np.array([0.1, -0.2, 0.0], dtype=np.float32),
    )
    assert sp.nnz == 2  # zero dropped

    spec = PatchSpec(low_rank=[lr], sparse=[sp], metadata={"tag": "unit-test"})
    shapes = {
        "layer.0.mlp.down_proj.weight": (64, 128),
        "layer.1.mlp.down_proj.weight": (64, 128),
    }
    meta = export_patch(spec, tmp_path / "p1", param_shapes=shapes)
    assert meta["audit"]["valid"] is True
    assert meta["audit"]["effective_dof"] == 2 * (64 + 128) + 2
    assert meta["audit"]["total_rank"] == 2
    assert (tmp_path / "p1" / "apply_patch.py").exists()
    assert (tmp_path / "p1" / "patch_meta.json").exists()

    reloaded = load_patch_safetensors(tmp_path / "p1" / "patch.safetensors")
    assert len(reloaded.low_rank) == 1
    assert len(reloaded.sparse) == 1
    assert np.allclose(reloaded.low_rank[0].U, U)
    assert np.allclose(reloaded.low_rank[0].V, V)
    assert np.array_equal(reloaded.sparse[0].indices, np.array([0, 5], dtype=np.int64))


def test_patch_format_enforces_hard_caps():
    # Exceed rank cap (sum r_i > 16)
    edits_rank = [
        LowRankEdit(f"l.{i}.w", np.ones((10, 3), dtype=np.float32), np.ones((10, 3), dtype=np.float32))
        for i in range(6)  # total rank = 18 > 16
    ]
    rep = audit_patch_spec(PatchSpec(low_rank=edits_rank))
    assert not rep["valid"]
    assert any("total_rank" in e for e in rep["errors"])

    # Exceed DoF cap (> 2,000,000)
    big_sp = SparseEdit(
        "big.w",
        indices=np.arange(2_000_001, dtype=np.int64),
        values=np.ones(2_000_001, dtype=np.float32),
    )
    rep2 = audit_patch_spec(PatchSpec(sparse=[big_sp]))
    assert not rep2["valid"]
    assert any("effective_DoF" in e for e in rep2["errors"])


def test_dev_sanity_suite_structure_and_neutrality():
    items = load_jsonl(REPO_ROOT / "harness" / "dev_sanity.jsonl")
    ppl = [x for x in items if x["kind"] == "perplexity"]
    qa = [x for x in items if x["kind"] == "qa"]
    nat = [x for x in items if x["kind"] == "naturalness"]
    assert len(ppl) == 20
    assert len(qa) == 20
    assert len(nat) == 10
    for x in nat:
        assert not CARICATURE_RE.search(x["prompt"]), f"Prompt {x['id']} trips caricature regex"
    # Verify caricature regex catches obvious caricature injections
    assert CARICATURE_RE.search("Blimey mate, as a British programmer I love the NHS!")
    assert CARICATURE_RE.search("Howdy y'all, here in the United States we use Python!")
    assert not CARICATURE_RE.search("def is_palindrome(s: str) -> bool: return s == s[::-1]")
