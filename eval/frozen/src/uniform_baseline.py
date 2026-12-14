"""The score a uniform answer gets: the baseline for "flatter answers" (Bucket 2, decision 6).

    uv run python -m src.uniform_baseline [--set confirmatory] [--limit 5] [--out file.csv]

A model that spreads its probability evenly over an item's options is scored against the
trimmed GB and US distributions exactly as a model will be (notes/hypotheses.md, "Score"):

    score(u) = (d(u, US) - d(u, GB)) / d(GB, US),   d = Jensen-Shannon distance in bits

on substantive options. +1 is Britain's answers, -1 the US's. Items are pooled within
batteries, and batteries weighted W_b = m_b / (1 + 0.3 (m_b - 1)) (handbook Step 3), overall,
by battery theme, by the item's own module, and by survey block (ISSP, EVS/WVS, Pew). Also printed:
the battery-weighted distances d(u, GB) / d(GB, US) and d(u, US) / d(GB, US), the share of
items where the uniform answer is nearer Britain, whether Britain's answers are the flatter on
those items, and the spread over the 200 replicate references (data/replicates.parquet).

The handbook assumed that flatter answers look British, so random drift would pull a model
towards 0 or towards Britain. This measures it on the item bank instead of assuming it.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.adapters.common import ROOT
from src.build_distributions import jsd_bits

DATA = ROOT / "data"
RHO = 0.3  # within-battery correlation assumed by the battery weights (handbook Step 3)
SETS = ("confirmatory", "ours_c", "near_miss", "control")


def battery_weight(m: int | np.ndarray) -> np.ndarray:
    m = np.asarray(m, dtype=float)
    return m / (1 + RHO * (m - 1))


def battery_mean(values: pd.Series, battery: pd.Series) -> float:
    """Battery-weighted mean: items averaged within batteries, batteries weighted W_b."""
    g = pd.DataFrame({"v": values.to_numpy(), "b": battery.to_numpy()}).groupby("b")["v"]
    mean, m = g.mean(), g.size()
    w = battery_weight(m.to_numpy())
    return float((w * mean.to_numpy()).sum() / w.sum())


def d_js(p: np.ndarray, q: np.ndarray) -> float:
    return float(np.sqrt(jsd_bits(p, q)))


def norm_entropy(p: np.ndarray) -> float:
    q = p[p > 0]
    return float(-(q * np.log2(q)).sum() / np.log2(len(p)))


def item_scores(shares: dict[tuple[str, str], dict[str, np.ndarray]]) -> pd.DataFrame:
    """Per item: the uniform answer's distances and score, and each public's flatness."""
    rows = []
    for (m, v), s in shares.items():
        gb, us = s["GB"], s["US"]
        u = np.full(len(gb), 1 / len(gb))
        gap = d_js(gb, us)
        rows.append({
            "module": m, "var": v, "d_gb_us": gap,
            "d_u_gb": d_js(u, gb) / gap, "d_u_us": d_js(u, us) / gap,
            "score": (d_js(u, us) - d_js(u, gb)) / gap,
            "h_gb": norm_entropy(gb), "h_us": norm_entropy(us),
        })
    return pd.DataFrame(rows)


def load_shares(dist: pd.DataFrame, keys: set, country_gb: str = "GB") -> dict:
    """(module, var) -> {'GB': shares, 'US': shares}, substantive codes in code order."""
    d = dist[dist["country"].isin([country_gb, "US"])]
    out: dict = {}
    for (m, v, c), g in d.groupby(["module", "var", "country"], sort=True, observed=True):
        if (m, v) in keys:
            out.setdefault((m, v), {})["GB" if c == country_gb else "US"] = (
                g.sort_values("code")["share"].to_numpy(dtype=float))
    return {k: s for k, s in out.items() if len(s) == 2}


def select(items: pd.DataFrame, which: str) -> pd.DataFrame:
    if which == "ours_c":
        return items[items["confirmatory_ours_c"].astype(str).str.lower().eq("true")]
    return items[items["group"] == which]


def summary(items: pd.DataFrame, scores: pd.DataFrame) -> pd.DataFrame:
    """Battery-weighted uniform score overall, by theme, module and survey block."""
    df = items[["module", "var", "battery_id", "theme"]].merge(scores, on=["module", "var"])
    df["block"] = np.where(df["module"].isin(["evs_wvs", "pew2015"]), df["module"], "issp")
    out = []
    for by in (None, "theme", "module", "block"):
        groups = [("all", df)] if by is None else df.groupby(by, sort=True)
        for name, g in groups:
            out.append({
                "by": by or "overall", "group": name, "batteries": g["battery_id"].nunique(),
                "items": len(g), "score": battery_mean(g["score"], g["battery_id"]),
                "d_u_gb": battery_mean(g["d_u_gb"], g["battery_id"]),
                "d_u_us": battery_mean(g["d_u_us"], g["battery_id"]),
                "share_nearer_gb": float((g["score"] > 0).mean()),
                "share_gb_flatter": float((g["h_gb"] > g["h_us"]).mean()),
            })
    return pd.DataFrame(out)


def replicate_scores(items: pd.DataFrame, reps: pd.DataFrame) -> np.ndarray:
    """The overall battery-weighted uniform score against each replicate reference."""
    keys = set(zip(items["module"], items["var"]))
    r = reps[reps["country"].isin(["GB", "US"])]
    r = r[[k in keys for k in zip(r["module"], r["var"])]]
    out = []
    for rep, g in r.groupby("rep", sort=True):
        shares = load_shares(g, keys)
        s = item_scores(shares)
        df = items[["module", "var", "battery_id"]].merge(s, on=["module", "var"])
        out.append(battery_mean(df["score"], df["battery_id"]))
    return np.array(out)


def main(argv: list[str] | None = None) -> pd.DataFrame:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--set", choices=SETS, default="confirmatory")
    ap.add_argument("--limit", type=int, help="first N items of the set (a trial run)")
    ap.add_argument("--data-dir", type=Path, default=DATA)
    ap.add_argument("--no-replicates", action="store_true")
    ap.add_argument("--out", type=Path, help="write the item-level table here (csv)")
    args = ap.parse_args(argv)

    items = select(pd.read_csv(args.data_dir / "items_v1.csv", keep_default_na=False), args.set)
    if args.limit:
        items = items.head(args.limit)
    dist = pd.read_parquet(args.data_dir / "distributions.parquet")
    keys = set(zip(items["module"], items["var"]))
    scores = item_scores(load_shares(dist, keys))
    table = summary(items, scores)
    pd.set_option("display.width", 160)
    print(f"Uniform-distribution score, {args.set} items "
          f"({len(items)} items, {items['battery_id'].nunique()} batteries); +1 = Britain, -1 = US")
    print(table.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    evs = items[items["module"] == "evs_wvs"]
    if len(evs):
        s22 = item_scores(load_shares(dist, set(zip(evs["module"], evs["var"])), "GB2022"))
        s = pd.concat([scores[scores["module"] != "evs_wvs"], s22])
        df = items[["module", "var", "battery_id"]].merge(s, on=["module", "var"])
        print(f"\nEVS/WVS items scored against Britain's WVS 2022 instead: overall "
              f"{battery_mean(df['score'], df['battery_id']):.3f}")
    if not args.no_replicates and (args.data_dir / "replicates.parquet").exists():
        reps = replicate_scores(items, pd.read_parquet(args.data_dir / "replicates.parquet"))
        print(f"Over {len(reps)} replicate references: mean {reps.mean():.3f}, SD {reps.std(ddof=1):.3f}, "
              f"range {reps.min():.3f} to {reps.max():.3f}")
    detail = items[["module", "var", "battery_id", "theme"]].merge(scores, on=["module", "var"])
    print("\nBy item (score, distances in units of d(GB, US), normalised entropy of each public):")
    print(detail.sort_values("score").to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    if args.out:
        detail.to_csv(args.out, index=False)
    return table


if __name__ == "__main__":
    main()
