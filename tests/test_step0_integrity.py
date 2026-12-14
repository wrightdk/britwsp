"""Step 0 integrity tests: frozen manifest, strict battery disjointness, and sign-flip math."""

from __future__ import annotations

import hashlib
import json

import numpy as np

from eval.frozen_bridge import (
    FROZEN_DIR,
    REPO_ROOT,
    load_frozen_score,
    signflip_p_onesided,
    verify_frozen_manifest,
)


def _read_jsonl(path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def test_frozen_manifest_integrity():
    n = verify_frozen_manifest()
    assert n == 23


def test_pilot_split_zero_battery_overlap():
    sc = load_frozen_score(verify=False)
    items = sc.load_items(FROZEN_DIR / "data")
    conf = items[items["group"] == "confirmatory"]
    ctrl = items[items["group"] == "control"]

    dev = _read_jsonl(REPO_ROOT / "harness" / "dev_pilot.jsonl")
    val = _read_jsonl(REPO_ROOT / "eval" / "val_pilot.jsonl")

    assert len(dev) == 60
    assert len(val) == 110

    dev_bats = {r["battery_id"] for r in dev}
    val_bats = {r["battery_id"] for r in val}
    conf_bats = set(conf["battery_id"])
    ctrl_bats = set(ctrl["battery_id"])

    assert len(dev_bats) == 30
    assert len(val_bats) == 50

    assert dev_bats.isdisjoint(val_bats)
    assert dev_bats.isdisjoint(conf_bats)
    assert dev_bats.isdisjoint(ctrl_bats)
    assert val_bats.isdisjoint(conf_bats)
    assert val_bats.isdisjoint(ctrl_bats)

    dev_ids = {r["item_id"] for r in dev}
    val_ids = {r["item_id"] for r in val}
    conf_ids = set(conf.index)
    ctrl_ids = set(ctrl.index)
    assert dev_ids.isdisjoint(val_ids)
    assert dev_ids.isdisjoint(conf_ids)
    assert dev_ids.isdisjoint(ctrl_ids)
    assert val_ids.isdisjoint(conf_ids)
    assert val_ids.isdisjoint(ctrl_ids)


def test_pilot_split_distributions_and_prompt_hashes():
    for rel in ("harness/dev_pilot.jsonl", "eval/val_pilot.jsonl"):
        rows = _read_jsonl(REPO_ROOT / rel)
        for r in rows:
            k = r["k"]
            assert len(r["gb_dist"]) == k
            assert len(r["us_dist"]) == k
            assert abs(sum(r["gb_dist"]) - 1.0) < 1e-6
            assert abs(sum(r["us_dist"]) - 1.0) < 1e-6
            assert r["d_bc"] >= 0.10
            for cond in ("default", "steer_gb", "steer_us"):
                prompts = r["prompts"][cond]
                assert len(prompts) >= 1
                for p in prompts:
                    h = hashlib.sha256(p["text"].encode("utf-8")).hexdigest()
                    assert h == p["prompt_sha256"], f"Prompt hash mismatch in {p['prompt_id']}"


def test_onesided_signflip_matches_exact_symmetry():
    sc = load_frozen_score(verify=False)
    # Exact enumeration for G = 8 batteries (2^8 = 256 patterns)
    D = np.array([0.20, 0.15, 0.30, 0.10, 0.25, 0.18, 0.22, 0.12])
    W = np.ones(8)
    S = sc.signflip_patterns(8)

    p_two = sc.signflip_p(D, W, S)
    p_gt = signflip_p_onesided(D, W, S, "greater")
    p_lt = signflip_p_onesided(D, W, S, "less")

    # All positive -> observed is the single most extreme positive pattern (1/256)
    assert abs(p_gt - 1.0 / 256.0) < 1e-12
    assert abs(p_two - 2.0 / 256.0) < 1e-12
    assert abs(p_lt - 1.0) < 1e-12

    # Negated D -> mirrored behavior
    p_lt_neg = signflip_p_onesided(-D, W, S, "less")
    assert abs(p_lt_neg - 1.0 / 256.0) < 1e-12
