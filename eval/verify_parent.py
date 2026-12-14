"""Reproduce the frozen `whose-west` Qwen3.5-4B parent & prompt-steering baseline.

Run via:
    make eval-parent
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from eval.frozen_bridge import FROZEN_DIR, load_frozen_score, verify_frozen_manifest

SEED = 20261207  # whose-west config/run.yaml seed


def main() -> None:
    n_files = verify_frozen_manifest()
    print(f"[OK] Verified {n_files} frozen files in eval/frozen/MANIFEST.sha256")

    sc = load_frozen_score(verify=False)
    data_dir = FROZEN_DIR / "data"
    run_dir = FROZEN_DIR / "outputs" / "20261210-0055-full"

    items = sc.load_items(data_dir)
    sets = sc.item_sets(items, "confirmatory")
    scored_ids = sets["scored"]
    ctrl_ids = sets["controls"]
    pool = list(dict.fromkeys(scored_ids + ctrl_ids))

    dist = pd.read_parquet(data_dir / "distributions.parquet")
    pub = sc.load_publics(dist, items, pool)
    items = sc.derive_codes(items, pub)

    rows = sc.read_rows([run_dir], mapping={}, item_ids=pool, models=["parent"])
    table, V = sc.prompt_vectors(rows, items)
    dists = sc.item_distributions(table, V)

    def_df = dists[("parent", "default", "logprob")]
    gb_df = dists[("parent", "steer_gb", "logprob")]
    us_df = dists[("parent", "steer_us", "logprob")]

    sub = items.loc[scored_ids]
    k = sub["k"].to_numpy()
    ordered = sub["ordered"].to_numpy()
    bat = sub["battery_id"].to_numpy()
    GB = pub.GB.loc[scored_ids].to_numpy()
    US = pub.US.loc[scored_ids].to_numpy()
    P_def = def_df.loc[scored_ids].to_numpy()
    P_gb = gb_df.loc[scored_ids].to_numpy()
    P_us = us_df.loc[scored_ids].to_numpy()

    # 1. Parent baseline, uniform baseline, and valid mass
    parent_scores = sc.score_items(P_def, GB, US, k)["score"]
    parent_est = sc.estimate(parent_scores, bat, test_id="parent_baseline", seed=SEED)

    U = np.zeros_like(P_def)
    for i, ki in enumerate(k):
        U[i, : int(ki)] = 1.0 / int(ki)
    unif_scores = sc.score_items(U, GB, US, k)["score"]
    unif_est = sc.estimate(unif_scores, bat, test_id="uniform_baseline", seed=SEED)

    def_rows = table[
        (table["model"] == "parent")
        & (table["condition"] == "default")
        & (table["item_id"].isin(scored_ids))
    ]
    mean_vm = float(def_rows["valid_mass"].mean())

    print(
        f"\nConfirmatory set: {len(scored_ids)} items, {sub['battery_id'].nunique()} batteries "
        f"({int((k >= 3).sum())} with >=3 options, {int(ordered.sum())} ordered)"
    )
    print(f"Control set:      {len(ctrl_ids)} items")
    print(f"Parent baseline:  score = {parent_est['est']:+.4f} (expected +0.115), valid_mass = {mean_vm:.4f} (expected 0.987)")
    print(f"Uniform baseline: score = {unif_est['est']:+.4f} (expected -0.299)")

    # 2. Prompt-steering calibration table (PLAN.md Section 2.1)
    fit_mask = np.ones(len(scored_ids), dtype=bool)
    comparisons = [
        ("steer_gb - default", P_gb, P_def, "steer_gb_vs_def"),
        ("steer_us - default", P_us, P_def, "steer_us_vs_def"),
        ("steer_gb - steer_us", P_gb, P_us, "steer_gb_vs_us"),
    ]

    print("\nPrompt-steering calibration on Qwen3.5-4B (confirmatory 49 items):")
    print(
        f"{'Comparison':<22} | {'D_js (p)':>16} | {'D_js_T (95% CI, p)':>34} | {'T':>6} | {'D_js_em (p)':>16}"
    )
    print("-" * 106)

    results = {}
    for label, M, P, tid in comparisons:
        res = sc.compare(M, P, GB, US, k, ordered, fit_mask)
        cols = res["cols"]
        e_js = sc.estimate(cols["D_js"], bat, test_id=tid, seed=SEED, test=True)
        e_jsT = sc.estimate(cols["D_js_T"], bat, test_id=f"{tid}__js_T", seed=SEED, test=True)
        e_em = sc.estimate(cols["D_js_em"], bat, test_id=f"{tid}__js_em", seed=SEED, test=True)
        results[label] = (e_js, e_jsT, res["T"], e_em)
        print(
            f"{label:<22} | "
            f"{e_js['est']:+.4f} ({e_js['p']:.4f}) | "
            f"{e_jsT['est']:+.4f} ({e_jsT['lo']:+.4f}, {e_jsT['hi']:+.4f}; p={e_jsT['p']:.4f}) | "
            f"{res['T']:6.3f} | "
            f"{e_em['est']:+.4f} ({e_em['p']:.4f})"
        )

    # 3. Assertions against PLAN.md Section 2.1 & Section 9 targets
    assert len(scored_ids) == 49, f"Expected 49 confirmatory items, got {len(scored_ids)}"
    assert sub["battery_id"].nunique() == 22, f"Expected 22 batteries, got {sub['battery_id'].nunique()}"
    assert len(ctrl_ids) == 18, f"Expected 18 control items, got {len(ctrl_ids)}"
    assert abs(parent_est["est"] - 0.115) < 0.002, f"Parent score mismatch: {parent_est['est']}"
    assert abs(mean_vm - 0.987) < 0.002, f"Valid mass mismatch: {mean_vm}"
    assert abs(unif_est["est"] - (-0.299)) < 0.002, f"Uniform score mismatch: {unif_est['est']}"

    expected_jsT = {
        "steer_gb - default": (0.0418, 1.292),
        "steer_us - default": (-0.1801, 1.311),
        "steer_gb - steer_us": (0.2236, 0.985),
    }
    for label, (exp_est, exp_T) in expected_jsT.items():
        _, e_jsT, T_val, _ = results[label]
        assert abs(e_jsT["est"] - exp_est) < 0.0005, f"{label} D_js_T mismatch: {e_jsT['est']} vs {exp_est}"
        assert abs(T_val - exp_T) < 0.002, f"{label} T mismatch: {T_val} vs {exp_T}"

    print("\n[PASS] Exact reproduction of whose-west Qwen3.5-4B baseline and calibration table verified.")


if __name__ == "__main__":
    main()
