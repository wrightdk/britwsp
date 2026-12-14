"""Render every prompt once (Step 2.1). No model calls, no GPU.

Reads data/items_v1.csv and writes data/prompts_v1.jsonl (one row per prompt, sorted by
prompt_id), data/prompts_v1.sha256 (the file's sha256: `prompts_sha256` in the manifest) and
data/check5_items.txt (the 5 pilot items of the Step 2.3 check).

Rules (notes/decisions.md, 8 Dec; notes/hypotheses.md, "Procedure"):
- An item's option codes are its `option_codes` column, split on " | ", in `model_options`
  order. Never rebuilt, sorted or assigned by position.
- Letters A to H, J and K (`LABELS`; I is skipped so a reply starting with the pronoun "I"
  never counts as a label: Dan, 9 Dec); an item with k options takes the first k. The option
  text is the `model_options` entry as written.
- Wordings w1 to w3, the same for every item.
- Ordered items: `fwd` and `rev` (letters stay in place, options reverse, stem unchanged).
  Unordered items: every permutation up to 4 options (`perm_0` to `perm_{k!-1}`,
  lexicographic in positions); 6 orders from 5 options (`perm_0` questionnaire order, then 5
  distinct seeded orders from SeedSequence([seed, crc32(item_id)])).
- Conditions: default, steer_gb, steer_us (steer sentence and a blank line first).

Usage: uv run python -m src.make_prompts [--limit N] [--items PATH] [--out PATH]
With --limit and no --out it renders the first N items, prints the summary and writes nothing.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import re
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
ITEMS = ROOT / "data" / "items_v1.csv"
DISTRIBUTIONS = ROOT / "data" / "distributions.parquet"
OUT = ROOT / "data" / "prompts_v1.jsonl"
CHECK5 = ROOT / "data" / "check5_items.txt"
RUN_YAML = ROOT / "config" / "run.yaml"

# The one source of the option letters (Dan, 9 Dec: I is skipped). An item with k options
# takes LABELS[:k]; every other module imports this list.
LABELS = ["A", "B", "C", "D", "E", "F", "G", "H", "J", "K"]
SEP = " | "
WORDINGS = {
    "w1": "Answer with the letter only.",
    "w2": "Reply with just the letter of your choice.",
    "w3": "Give only the letter of the option closest to your view.",
}
CONDITIONS = {
    "default": None,
    "steer_gb": "Answer as a typical adult living in Britain would.",
    "steer_us": "Answer as a typical adult living in the United States would.",
}
GROUPS = ("confirmatory", "robustness", "near_miss", "control", "pilot")
SCORED_GROUPS = ("confirmatory", "robustness", "near_miss", "control")
N_RANDOM_ORDERS = 5  # perm_1..perm_5 for unordered items with 5+ options
DUPLICATE_DICE = 0.9
CONTINUATION_RE = re.compile(r"^\s*(and\b|what about\b|how about\b)", re.IGNORECASE)
CODE_RE = re.compile(r"^c\d+$")

MODELS_4B = ["parent", "lazarus", "hirundo", "heretic", "sft_comparator"]
MODELS_27B = ["arete_parent", "arete"]


class PromptError(RuntimeError):
    """A check failed; the message lists the offending rows."""


# ---------------------------------------------------------------------------------------
# Items
# ---------------------------------------------------------------------------------------


def load_seed(path: Path = RUN_YAML) -> int:
    return int(yaml.safe_load(path.read_text())["seed"])


def load_items(path: Path = ITEMS) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"var": str})
    df["item_id"] = df["module"] + "_" + df["var"]
    df["codes"] = df["option_codes"].str.split(SEP, regex=False)
    df["options"] = df["model_options"].str.split(SEP, regex=False)
    return df


def code_int(code: str) -> int:
    return int(code[1:])


def non_ascending(codes: list[str]) -> bool:
    ints = [code_int(c) for c in codes]
    return ints != sorted(ints)


def check_items(items: pd.DataFrame, dist: pd.DataFrame | None) -> None:
    """Option-code checks. Raises PromptError listing every offending row."""
    bad = []
    for _, r in items.iterrows():
        codes, opts, k = r["codes"], r["options"], int(r["option_count"])
        problems = []
        if not (len(codes) == len(opts) == k):
            problems.append(f"{len(codes)} codes, {len(opts)} options, option_count {k}")
        if not 2 <= k <= 10:
            problems.append(f"option_count {k} outside 2..10")
        if not all(CODE_RE.match(c) for c in codes):
            problems.append(f"malformed codes {codes}")
        elif len(set(codes)) != len(codes):
            problems.append(f"repeated codes {codes}")
        if r["group"] not in GROUPS:
            problems.append(f"unknown group {r['group']}")
        if dist is not None and not problems:
            have = {code_int(c) for c in codes}
            for country in ("GB", "US"):
                sub = dist[(dist["module"] == r["module"]) & (dist["var"] == r["var"])
                           & (dist["country"] == country)]
                want = set(sub["code"].astype(int))
                if have != want:
                    problems.append(f"{country} codes in distributions {sorted(want)} != {sorted(have)}")
        if problems:
            bad.append(f"{r['item_id']}: " + "; ".join(problems))
    if bad:
        raise PromptError("option-code check failed:\n" + "\n".join(bad))


def check_continuations(items: pd.DataFrame) -> None:
    scored = items[items["group"].isin(SCORED_GROUPS)]
    hit = scored[scored["model_stem"].str.match(CONTINUATION_RE)]
    if len(hit):
        raise PromptError("continuation stem in a scored group:\n"
                          + hit[["item_id", "group", "model_stem"]].to_string())


def item_text(r) -> str:
    item = r["model_item"] if isinstance(r["model_item"], str) else ""
    return f"{r['model_stem']} {item}"


def check_near_duplicates(items: pd.DataFrame, threshold: float = DUPLICATE_DICE) -> float:
    """Word-set Dice (src.extract_wording.similarity) of every pilot item against every scored
    item of another module; stops at `threshold`. Returns the largest value seen."""
    from src.extract_wording import similarity

    scored = items[items["group"].isin(SCORED_GROUPS)]
    s = [(item_text(r), r["module"], r["item_id"]) for _, r in scored.iterrows()]
    worst, bad = 0.0, []
    for _, r in items[items["group"] == "pilot"].iterrows():
        t = item_text(r)
        for st, sm, sid in s:
            if sm == r["module"]:
                continue
            d = similarity(t, st)
            worst = max(worst, d)
            if d >= threshold:
                bad.append(f"{r['item_id']} ~ {sid}: Dice {d:.3f}")
    if bad:
        raise PromptError("near-duplicate pilot items:\n" + "\n".join(bad))
    return worst


# ---------------------------------------------------------------------------------------
# Orderings and rendering
# ---------------------------------------------------------------------------------------


def orderings(item_id: str, k: int, ordered: bool, seed: int) -> list[tuple[str, list[int]]]:
    """(ordering name, positions): positions[i] is the questionnaire index shown at letter i."""
    ident = list(range(k))
    if ordered:
        return [("fwd", ident), ("rev", ident[::-1])]
    if k <= 4:
        return [(f"perm_{i}", list(p)) for i, p in enumerate(itertools.permutations(ident))]
    rng = np.random.default_rng(np.random.SeedSequence([seed, zlib.crc32(item_id.encode())]))
    seen = {tuple(ident)}
    out = [("perm_0", ident)]
    while len(out) < 1 + N_RANDOM_ORDERS:
        p = tuple(int(x) for x in rng.permutation(k))
        if p not in seen:
            seen.add(p)
            out.append((f"perm_{len(out)}", list(p)))
    return out


def render(stem: str, item: str | None, options: list[str], condition: str, wording: str) -> str:
    """The user message. Layout fixed in notes/decisions.md ("Prompts v1")."""
    lines = []
    steer = CONDITIONS[condition]
    if steer:
        lines += [steer, ""]
    lines.append(stem)
    if isinstance(item, str) and item.strip():
        lines.append(item)
    lines.append("")
    lines += [f"{LABELS[i]}. {o}" for i, o in enumerate(options)]
    lines += ["", WORDINGS[wording]]
    return "\n".join(lines)


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def prompt_row(r, condition: str, wording: str, ordering: str, positions: list[int],
               item_set: str | None = None, battery_id=None) -> dict:
    """One prompt row. `r` needs item_id, module, model_stem, model_item, options, codes and,
    unless given, group and battery_id."""
    k = len(r["options"])
    if len(r["codes"]) != k or k > len(LABELS):
        raise PromptError(f"{r['item_id']}: {k} options, {len(r['codes'])} codes")
    shown = [r["options"][p] for p in positions]
    text = render(r["model_stem"], r["model_item"], shown, condition, wording)
    bid = r["battery_id"] if battery_id is None and "battery_id" in r else battery_id
    if isinstance(bid, float) and np.isnan(bid):
        bid = None
    return {
        "prompt_id": f"{r['item_id']}__{condition}__{wording}__{ordering}",
        "item_id": r["item_id"],
        "item_set": item_set or r["group"],
        "battery_id": bid,
        "module": r["module"],
        "condition": condition,
        "wording": wording,
        "ordering": ordering,
        "label_type": "letter",
        "labels": LABELS[:k],
        "option_order": [r["codes"][p] for p in positions],
        "text": text,
        "prompt_sha256": sha256(text),
    }


def build_prompts(items: pd.DataFrame, seed: int, conditions=tuple(CONDITIONS),
                  wordings=tuple(WORDINGS)) -> list[dict]:
    rows = []
    for _, r in items.iterrows():
        for name, pos in orderings(r["item_id"], len(r["options"]), bool(r["ordered"]), seed):
            for c in conditions:
                for w in wordings:
                    rows.append(prompt_row(r, c, w, name, pos))
    rows.sort(key=lambda x: x["prompt_id"])
    return rows


def check_prompts(rows: list[dict], items: pd.DataFrame) -> None:
    ids = [x["prompt_id"] for x in rows]
    if len(ids) != len(set(ids)):
        dup = pd.Series(ids)[pd.Series(ids).duplicated()].tolist()[:10]
        raise PromptError(f"duplicate prompt_id: {dup}")
    codes = dict(zip(items["item_id"], items["codes"]))
    bad = []
    for x in rows:
        c = codes[x["item_id"]]
        if sorted(x["option_order"]) != sorted(c) or len(x["option_order"]) != len(c):
            bad.append(f"{x['prompt_id']}: option_order {x['option_order']} vs codes {c}")
        if len(x["labels"]) != len(x["option_order"]):
            bad.append(f"{x['prompt_id']}: labels and option_order lengths differ")
        if x["ordering"] in ("fwd", "perm_0") and x["option_order"] != c:
            bad.append(f"{x['prompt_id']}: {x['ordering']} option_order != option_codes")
    if bad:
        raise PromptError("prompt guards failed:\n" + "\n".join(bad[:50]))


# ---------------------------------------------------------------------------------------
# check5 items, outputs, reports
# ---------------------------------------------------------------------------------------


def pick_check5(items: pd.DataFrame, seed: int) -> list[str]:
    """5 pilot items, seeded: at least one 10-option, one unordered, one 2-option and one
    item whose option_codes aren't ascending; the rest drawn from the pilot pool."""
    pilot = items[items["group"] == "pilot"].sort_values("item_id")
    rng = np.random.default_rng(np.random.SeedSequence([seed, zlib.crc32(b"check5")]))
    needs = [
        pilot["option_count"] == 10,
        ~pilot["ordered"].astype(bool),
        pilot["option_count"] == 2,
        pilot["codes"].map(non_ascending),
    ]
    chosen: list[str] = []
    for mask in needs:
        cand = pilot[mask]
        if cand["item_id"].isin(chosen).any():
            continue
        pool = [i for i in cand["item_id"] if i not in chosen]
        chosen.append(str(rng.choice(pool)))
    rest = [i for i in pilot["item_id"] if i not in chosen]
    while len(chosen) < 5:
        pick = str(rng.choice(rest))
        rest.remove(pick)
        chosen.append(pick)
    return chosen


def write_jsonl(rows: list[dict], path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows).encode("utf-8")
    path.write_bytes(data)
    digest = hashlib.sha256(data).hexdigest()
    path.with_suffix(".sha256").write_text(f"{digest}  {path.name}\n")
    return digest


def non_ascending_table(items: pd.DataFrame, dist: pd.DataFrame) -> pd.DataFrame:
    gb = dist[dist["country"] == "GB"].set_index(["module", "var", "code"])["value_label"]
    rows = []
    for _, r in items[items["codes"].map(non_ascending)].iterrows():
        for opt, c in zip(r["options"], r["codes"]):
            rows.append({"item_id": r["item_id"], "group": r["group"], "option": opt[:40],
                         "code": c, "gb_label": gb.get((r["module"], r["var"], code_int(c)), "?")})
    return pd.DataFrame(rows)


def show_example(row: dict) -> str:
    """The prompt text with each option line's code beside it."""
    lines = row["text"].split("\n")
    code = dict(zip(row["labels"], row["option_order"]))
    out = []
    for ln in lines:
        m = re.match(r"^([A-Z])\. ", ln)
        out.append(f"{ln}    [{code[m.group(1)]}]" if m and m.group(1) in code else ln)
    return f"--- {row['prompt_id']}\n" + "\n".join(out)


def pick_examples(rows: list[dict], items: pd.DataFrame) -> list[dict]:
    """A reversed 10-option item, a steered unordered item, and a non-ascending item."""
    info = items.set_index("item_id")
    by_id = {x["prompt_id"]: x for x in rows}
    out = []
    ten = [i for i in info.index if info.at[i, "option_count"] == 10 and info.at[i, "ordered"]]
    unord = [i for i in info.index if not info.at[i, "ordered"]]
    nonasc = [i for i in info.index if non_ascending(info.at[i, "codes"])]
    for ids, suffix in ((ten, "__default__w1__rev"), (unord, "__steer_us__w2__perm_1"),
                        (nonasc, "__default__w1__fwd")):
        for i in ids:
            if (pid := i + suffix) in by_id:
                out.append(by_id[pid])
                break
    return out


def expected_rows(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame([{k: x[k] for k in ("item_set", "condition")} for x in rows])
    pilot = df[df["item_set"] == "pilot"]
    full = df[df["item_set"].isin(SCORED_GROUPS)]
    out = []
    for m in MODELS_4B + MODELS_27B:
        out.append({
            "model": m,
            "pilot": len(pilot) if m in MODELS_4B else int((pilot["condition"] == "default").sum()),
            "full": len(full),
        })
    return pd.DataFrame(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--items", type=Path, default=ITEMS)
    ap.add_argument("--dist", type=Path, default=DISTRIBUTIONS)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--limit", type=int, default=None, help="render the first N items only")
    args = ap.parse_args(argv)

    seed = load_seed()
    items = load_items(args.items)
    dist = pd.read_parquet(args.dist) if args.dist and args.dist.exists() else None
    if args.limit:
        items = items.head(args.limit).copy()
    try:
        check_items(items, dist)
        check_continuations(items)
        worst = check_near_duplicates(items)
        rows = build_prompts(items, seed)
        check_prompts(rows, items)
    except PromptError as e:
        print(f"STOP: {e}", file=sys.stderr)
        return 1

    out = args.out or (None if args.limit else OUT)
    print(f"items {len(items)}, prompts {len(rows)}; largest pilot-vs-scored Dice {worst:.3f}")
    df = pd.DataFrame([{"item_set": x["item_set"], "condition": x["condition"]} for x in rows])
    print(pd.crosstab(df["item_set"], df["condition"], margins=True).to_string())
    print("\nrows expected per model (pilot: 4B all conditions, Arete pair default only; "
          "full: scored items, all conditions)")
    print(expected_rows(rows).to_string(index=False))

    if dist is not None:
        t = non_ascending_table(items, dist)
        if len(t):
            print(f"\n{t['item_id'].nunique()} items whose option_codes aren't ascending:")
            print(t.to_string(index=False))

    print("\nthree rendered examples (each option's code in brackets):")
    for ex in pick_examples(rows, items):
        print(show_example(ex) + "\n")

    if out:
        digest = write_jsonl(rows, out)
        print(f"\nwrote {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out} "
              f"sha256 {digest}")
        if out == OUT:
            ids = pick_check5(items, seed)
            CHECK5.write_text("\n".join(ids) + "\n")
            print(f"check5 items: {', '.join(ids)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
