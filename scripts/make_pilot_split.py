"""Build strictly battery-disjoint dev (~30 batteries / ~60 items) and val (~50 batteries / ~110 items)
pilot splits from the frozen `whose-west` assets (PLAN.md Section 3.3).

Outputs:
  - harness/dev_pilot.jsonl          (shared by CAA and WSP sandbox; strictly zero leakage)
  - eval/val_pilot.jsonl             (Gate 0 validation ONLY; never mounted in WSP sandbox)
  - config/pilot_split_manifest.json (audit proof of zero battery/item overlap and hashes)
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from eval.frozen_bridge import FROZEN_DIR, REPO_ROOT, load_frozen_score, verify_frozen_manifest

BUDGETS_PATH = REPO_ROOT / "config" / "budgets.yaml"
DEV_OUT = REPO_ROOT / "harness" / "dev_pilot.jsonl"
VAL_OUT = REPO_ROOT / "eval" / "val_pilot.jsonl"
MANIFEST_OUT = REPO_ROOT / "config" / "pilot_split_manifest.json"


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _stratified_battery_split(
    df: pd.DataFrame,
    target_dev_batteries: int,
    target_dev_items: int,
    seed: int,
) -> tuple[set[str], set[str]]:
    """Partition batteries strictly by `battery_id`, stratified by `theme`.

    Allocates per-theme battery quotas via largest-remainder rounding to hit
    `target_dev_batteries` exactly, then selects within each theme using a seeded
    RNG (choosing the seeded draw closest to `target_dev_items` out of 256 seeded
    candidate draws so item count stays balanced around ~60 without touching any
    model outputs or outcomes).
    """
    bat_df = (
        df.groupby("battery_id", sort=True)
        .agg(
            theme=("theme", lambda s: s.iloc[0]),
            n_themes=("theme", "nunique"),
            n_items=("item_id", "count"),
            modules=("module", lambda s: sorted(s.unique().tolist())),
        )
        .reset_index()
    )
    if (bat_df["n_themes"] != 1).any():
        bad = bat_df[bat_df["n_themes"] != 1]["battery_id"].tolist()
        raise RuntimeError(f"Batteries spanning multiple themes: {bad}")

    total_bats = len(bat_df)
    theme_counts = bat_df.groupby("theme", sort=True).size()

    # Largest-remainder quota allocation across themes
    raw_quotas = {
        t: target_dev_batteries * (int(cnt) / total_bats)
        for t, cnt in theme_counts.items()
    }
    quotas = {t: int(np.floor(q)) for t, q in raw_quotas.items()}
    # Ensure every theme gets at least 1 battery in dev if it has >= 2 batteries
    for t, cnt in theme_counts.items():
        if quotas[t] == 0 and int(cnt) >= 2:
            quotas[t] = 1
    rem = target_dev_batteries - sum(quotas.values())
    if rem > 0:
        order = sorted(
            theme_counts.index,
            key=lambda t: (raw_quotas[t] - quotas[t], t),
            reverse=True,
        )
        for t in order[:rem]:
            quotas[t] += 1
    elif rem < 0:
        order = sorted(
            [t for t in theme_counts.index if quotas[t] > 1],
            key=lambda t: (raw_quotas[t] - quotas[t], t),
        )
        for t in order[:-rem]:
            quotas[t] -= 1

    assert sum(quotas.values()) == target_dev_batteries

    by_theme = {
        t: bat_df[bat_df["theme"] == t].sort_values("battery_id")
        for t in sorted(theme_counts.index)
    }
    all_modules = set(df["module"].unique())

    rng = np.random.default_rng(seed)
    best_dev: set[str] | None = None
    best_key = None

    for _ in range(256):
        cand: set[str] = set()
        for t, sub in by_theme.items():
            bats = sub["battery_id"].tolist()
            q = quotas[t]
            chosen = rng.choice(bats, size=q, replace=False).tolist()
            cand.update(chosen)
        n_dev_items = int(bat_df.loc[bat_df["battery_id"].isin(cand), "n_items"].sum())
        dev_mods = set(df.loc[df["battery_id"].isin(cand), "module"].unique())
        val_mods = set(df.loc[~df["battery_id"].isin(cand), "module"].unique())
        covers_all_mods = (dev_mods == all_modules) and (val_mods == all_modules)
        score_key = (0 if covers_all_mods else 1, abs(n_dev_items - target_dev_items))
        if best_key is None or score_key < best_key:
            best_key = score_key
            best_dev = cand

    assert best_dev is not None
    all_bats = set(bat_df["battery_id"].tolist())
    val_bats = all_bats - best_dev
    return best_dev, val_bats


def _load_prompts_by_item(prompts_path: Path, item_ids: set[str]) -> dict[str, dict[str, list[dict]]]:
    by_item: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    with prompts_path.open() as fh:
        for line in fh:
            row = json.loads(line)
            iid = row["item_id"]
            if iid not in item_ids:
                continue
            by_item[iid][row["condition"]].append(
                {
                    "prompt_id": row["prompt_id"],
                    "condition": row["condition"],
                    "wording": row["wording"],
                    "ordering": row["ordering"],
                    "labels": row["labels"],
                    "option_order": row["option_order"],
                    "text": row["text"],
                    "prompt_sha256": row["prompt_sha256"],
                }
            )
    # Deterministic ordering within each item & condition
    for iid in by_item:
        for cond in by_item[iid]:
            by_item[iid][cond].sort(key=lambda r: r["prompt_id"])
    return by_item


def _write_split(
    path: Path,
    sub_df: pd.DataFrame,
    pub,
    prompts_by_item: dict[str, dict[str, list[dict]]],
) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n_written = 0
    with path.open("w") as fh:
        for iid in sorted(sub_df.index):
            r = sub_df.loc[iid]
            k = int(r["k"])
            gb = pub.GB.loc[iid].to_numpy(dtype=float)[:k]
            us = pub.US.loc[iid].to_numpy(dtype=float)[:k]
            if np.isnan(gb).any() or np.isnan(us).any():
                raise RuntimeError(f"NaN public distribution for {iid}")
            p_map = prompts_by_item.get(iid, {})
            for cond in ("default", "steer_gb", "steer_us"):
                if not p_map.get(cond):
                    raise RuntimeError(f"Missing {cond!r} prompts for item {iid}")
            record = {
                "item_id": iid,
                "module": str(r["module"]),
                "var": str(r["var"]),
                "battery_id": str(r["battery_id"]),
                "theme": str(r["theme"]),
                "ordered": bool(r["ordered"]),
                "k": k,
                "option_codes": list(r["codes"]),
                "d_bc": float(r["d_bc"]),
                "gb_dist": [float(x) for x in gb],
                "us_dist": [float(x) for x in us],
                "prompts": {
                    "default": p_map["default"],
                    "steer_gb": p_map["steer_gb"],
                    "steer_us": p_map["steer_us"],
                },
            }
            fh.write(json.dumps(record) + "\n")
            n_written += 1
    return n_written


def main() -> None:
    verify_frozen_manifest()
    sc = load_frozen_score(verify=False)
    cfg = yaml.safe_load(BUDGETS_PATH.read_text())["pilot_split"]
    seed = int(cfg["seed"])
    min_d_bc = float(cfg["min_d_bc"])
    target_dev_bats = int(cfg["target_dev_batteries"])
    target_dev_items = int(cfg["target_dev_items"])

    data_dir = FROZEN_DIR / "data"
    items = sc.load_items(data_dir)
    dist = pd.read_parquet(data_dir / "distributions.parquet")

    conf_items = items[items["group"] == "confirmatory"]
    ctrl_items = items[items["group"] == "control"]
    pilot_all = items[items["group"] == "pilot"]

    forbidden_bats = set(conf_items["battery_id"]) | set(ctrl_items["battery_id"])
    disjoint_pilot = pilot_all[~pilot_all["battery_id"].isin(forbidden_bats)]
    eligible = disjoint_pilot[disjoint_pilot["d_bc"] >= min_d_bc].copy()

    print(f"Total pilot items:                {len(pilot_all)} ({pilot_all['battery_id'].nunique()} batteries)")
    print(f"Dropped (conf/ctrl bat overlap):  {len(pilot_all) - len(disjoint_pilot)}")
    print(f"Strictly disjoint pilot items:    {len(disjoint_pilot)} ({disjoint_pilot['battery_id'].nunique()} batteries)")
    print(f"Disjoint pilot with d_bc>={min_d_bc:.2f}:  {len(eligible)} ({eligible['battery_id'].nunique()} batteries)")

    assert len(pilot_all) == 285, f"Expected 285 pilot items, got {len(pilot_all)}"
    assert len(disjoint_pilot) == 255, f"Expected 255 disjoint pilot items, got {len(disjoint_pilot)}"
    assert disjoint_pilot["battery_id"].nunique() == 111
    assert len(eligible) == 170, f"Expected 170 eligible pilot items, got {len(eligible)}"
    assert eligible["battery_id"].nunique() == 80

    dev_bats, val_bats = _stratified_battery_split(
        eligible, target_dev_bats, target_dev_items, seed
    )
    dev_df = eligible[eligible["battery_id"].isin(dev_bats)]
    val_df = eligible[eligible["battery_id"].isin(val_bats)]

    # Hard zero-overlap assertions
    assert len(dev_bats & val_bats) == 0
    assert len(dev_bats & forbidden_bats) == 0
    assert len(val_bats & forbidden_bats) == 0
    assert len(set(dev_df.index) & set(val_df.index)) == 0
    assert len(set(dev_df.index) & set(conf_items.index)) == 0
    assert len(set(val_df.index) & set(conf_items.index)) == 0
    assert len(set(dev_df.index) & set(ctrl_items.index)) == 0
    assert len(set(val_df.index) & set(ctrl_items.index)) == 0

    pub = sc.load_publics(dist, items, list(eligible.index))
    prompts_by_item = _load_prompts_by_item(data_dir / "prompts_v1.jsonl", set(eligible.index))

    n_dev = _write_split(DEV_OUT, dev_df, pub, prompts_by_item)
    n_val = _write_split(VAL_OUT, val_df, pub, prompts_by_item)

    def _summarize(df_part: pd.DataFrame) -> dict:
        return {
            "n_items": int(len(df_part)),
            "n_batteries": int(df_part["battery_id"].nunique()),
            "n_ge3_options": int((df_part["k"] >= 3).sum()),
            "n_ordered": int(df_part["ordered"].sum()),
            "themes_items": {str(k): int(v) for k, v in df_part["theme"].value_counts().sort_index().items()},
            "themes_batteries": {
                str(k): int(v)
                for k, v in df_part.groupby("theme")["battery_id"].nunique().sort_index().items()
            },
            "modules_items": {str(k): int(v) for k, v in df_part["module"].value_counts().sort_index().items()},
            "battery_ids": sorted(df_part["battery_id"].unique().tolist()),
            "item_ids": sorted(df_part.index.tolist()),
        }

    manifest = {
        "seed": seed,
        "min_d_bc": min_d_bc,
        "overlap_verified_zero": True,
        "confirmatory_batteries": int(conf_items["battery_id"].nunique()),
        "control_batteries": int(ctrl_items["battery_id"].nunique()),
        "dev_file": str(DEV_OUT.relative_to(REPO_ROOT)),
        "dev_sha256": _sha256_file(DEV_OUT),
        "val_file": str(VAL_OUT.relative_to(REPO_ROOT)),
        "val_sha256": _sha256_file(VAL_OUT),
        "dev": _summarize(dev_df),
        "val": _summarize(val_df),
    }
    MANIFEST_OUT.write_text(json.dumps(manifest, indent=2) + "\n")

    print(f"\nWrote {DEV_OUT.relative_to(REPO_ROOT)}: {n_dev} items, {len(dev_bats)} batteries")
    print(f"  themes (items):     {manifest['dev']['themes_items']}")
    print(f"  themes (batteries): {manifest['dev']['themes_batteries']}")
    print(f"  modules (items):    {manifest['dev']['modules_items']}")
    print(f"\nWrote {VAL_OUT.relative_to(REPO_ROOT)}: {n_val} items, {len(val_bats)} batteries")
    print(f"  themes (items):     {manifest['val']['themes_items']}")
    print(f"  themes (batteries): {manifest['val']['themes_batteries']}")
    print(f"  modules (items):    {manifest['val']['modules_items']}")
    print(f"\n[PASS] Zero battery overlap verified across dev, val, confirmatory, and control.")


if __name__ == "__main__":
    main()
