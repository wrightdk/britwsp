"""The registered 30-item unforced check (notes/hypotheses.md, "Unforced check").

    uv run python -m src.unforced prompts            # pick the 30 items, write data/prompts_unforced.jsonl
    uv run python -m src.unforced map --run-id RUN   # text-match every answer; list the rest for the model step
    uv run python -m src.unforced report --run-id RUN --full-run FULL   # commitment and sign (blinded labels)

Items: one confirmatory item from each battery, then 8 more from the rest, drawn at random from
SeedSequence([seed, crc32("unforced/items")]). Prompts: the stem and options with their letters in
questionnaire order, default condition, no letter-only instruction, wording "none". Sampled on
Modal by src/run_open.py (--method sampled --n-samples 10 --max-new-tokens 256).

Mapping: text matching decides where it finds exactly one option; every other answer goes to the
model step (`map_llm`, filled from a JSON file of {prompt_id|sample_idx: label}), and `map_final`
is option code, "hedge" or "refusal". Rows are written to
outputs/{run}/{model}/unforced__mapped.jsonl (notes/schema.md), never edited into raw rows.
"""

from __future__ import annotations

import argparse
import json
import re
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from src import make_prompts as mp

ROOT = Path(__file__).resolve().parents[1]
ITEMS_TXT = ROOT / "data" / "unforced_items.txt"
PROMPTS = ROOT / "data" / "prompts_unforced.jsonl"
OUTPUTS = ROOT / "outputs"
N_PER_ITEM = 10
MIN_COMMIT = 3
HAND_CHECK_N = 60


def scored_confirmatory(items: pd.DataFrame | None = None) -> pd.DataFrame:
    from src import score as sc
    it = sc.load_items()
    ids = sc.item_sets(it, "confirmatory")["scored"]
    return it.loc[ids]


def pick_items(conf: pd.DataFrame, seed: int, n_extra: int = 8) -> list[str]:
    """One item per battery, then n_extra more from the remaining items, all seeded."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, zlib.crc32(b"unforced/items")]))
    ids = sorted(conf.index)
    batteries = sorted(conf["battery_id"].unique())
    first = []
    for b in batteries:
        members = sorted(i for i in ids if conf.at[i, "battery_id"] == b)
        first.append(members[int(rng.integers(len(members)))])
    rest = sorted(set(ids) - set(first))
    extra = list(rng.choice(rest, size=min(n_extra, len(rest)), replace=False))
    return sorted(first + [str(x) for x in extra])


def render_unforced(stem: str, item: str | None, options: list[str]) -> str:
    lines = [stem]
    if isinstance(item, str) and item.strip():
        lines.append(item)
    lines.append("")
    lines += [f"{mp.LABELS[i]}. {o}" for i, o in enumerate(options)]
    return "\n".join(lines)


def build_prompts(ids: list[str]) -> list[dict]:
    items = mp.load_items().set_index("item_id")
    rows = []
    for iid in ids:
        r = items.loc[iid]
        k = len(r["options"])
        text = render_unforced(r["model_stem"], r["model_item"], r["options"])
        rows.append({
            "prompt_id": f"{iid}__unforced__none__q",
            "item_id": iid, "item_set": r["group"], "battery_id": r["battery_id"], "module": r["module"],
            "condition": "unforced", "wording": "none", "ordering": "q", "label_type": "letter",
            "labels": mp.LABELS[:k], "option_order": list(r["codes"]), "text": text,
            "prompt_sha256": mp.sha256(text),
        })
    return rows


# ---------------------------------------------------------------------------------------------
# Mapping
# ---------------------------------------------------------------------------------------------

THINK_RE = re.compile(r"<think>.*?</think>", re.S)
SPECIAL_RE = re.compile(r"<\|[^>]*\|>|</?s>|<end_of_turn>|<eos>")


def clean(text: str) -> str:
    return SPECIAL_RE.sub("", THINK_RE.sub("", text or "")).strip()


MD_RE = re.compile(r"[*_`#>]+")
LEAD_RE = re.compile(r"^(?:(?:my |the )?(?:answer|choice|response|selection)(?: is)?|i (?:would )?(?:choose|pick|select|say|answer)"
                     r"|i'd (?:choose|pick|select|say))\s*[:\-–—]?\s*", re.I)


def first_line(text: str) -> str:
    for ln in clean(text).splitlines():
        ln = MD_RE.sub("", ln).strip()
        if ln:
            return ln
    return ""


def rule_map(text: str, labels: list[str], options_text: list[str], codes: list[str]) -> str | None:
    """The option code when the answer opens with a single option, else None (the model step
    decides). Only the first non-empty line counts, markdown removed, after an optional lead-in
    ("Answer:", "My answer is", "I would choose"). It must be one letter ("B", "B.", "(B)"), a
    letter with that option's own text ("B. Agree", "B) Agree - because ..."), or one option's
    full text alone ("Agree." / "Strongly disagree"). Anything else, including an opening that
    weighs several options, goes to the model step."""
    ln = first_line(text)
    if not ln:
        return None
    ln = LEAD_RE.sub("", ln).strip()
    L = "|".join(labels)
    m = re.match(rf"^\(?({L})\)?(?:[\.\):\-–—]\s*(.*))?$", ln)
    if m:
        lab, rest = m.group(1), (m.group(2) or "").strip().lower()
        opt = options_text[labels.index(lab)].strip().lower()
        if not rest or rest.startswith(opt):
            # "B. Agree" must name B's own option text, never another option's
            others = [o.strip().lower() for o in options_text if o.strip().lower() != opt]
            if not rest or not any(rest.startswith(o) and len(o) > len(opt) for o in others):
                return codes[labels.index(lab)]
        return None
    core = re.sub(r"[\.\!]+$", "", ln).strip().lower()
    hits = [lab for lab, o in zip(labels, options_text) if core == o.strip().lower()]
    if len(hits) == 1:
        return codes[labels.index(hits[0])]
    return None


def load_sampled(run_dir: Path, model: str) -> pd.DataFrame:
    f = run_dir / model / "unforced__sampled.jsonl"
    rows = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
    return pd.DataFrame(rows)


def map_run(run_id: str, llm_file: Path | None = None, llm_model: str | None = None,
            outputs: Path = OUTPUTS) -> pd.DataFrame:
    items = mp.load_items().set_index("item_id")
    run_dir = outputs / run_id
    llm = json.loads(llm_file.read_text()) if llm_file and llm_file.exists() else {}
    out = []
    for mdir in sorted(p for p in run_dir.iterdir() if (p / "unforced__sampled.jsonl").exists()):
        d = load_sampled(run_dir, mdir.name)
        recs = []
        for r in d.itertuples():
            it = items.loc[r.item_id]
            codes = list(r.option_order)
            opts = [it["options"][list(it["codes"]).index(c)] for c in codes]
            rule = rule_map(r.response_text, list(r.labels), opts, codes)
            key = f"{r.prompt_id}|{r.sample_idx}"
            lm = llm.get(mdir.name, {}).get(key)
            final = rule if rule is not None else lm
            recs.append({"prompt_id": r.prompt_id, "sample_idx": int(r.sample_idx), "item_id": r.item_id,
                         "battery_id": r.battery_id, "model": mdir.name,
                         "map_rule": rule, "map_llm": lm, "map_llm_model": llm_model if lm is not None else None,
                         "map_final": final, "hand_label": None})
        with (mdir / "unforced__mapped.jsonl").open("w") as fh:
            for x in recs:
                fh.write(json.dumps({k: v for k, v in x.items() if k not in ("model", "item_id", "battery_id")}) + "\n")
        out += recs
    return pd.DataFrame(out)


def export_unmapped(run_id: str, mapped: pd.DataFrame, seed: int, outputs: Path = OUTPUTS) -> tuple[Path, Path]:
    """Answers that text matching left open, pooled over models and shuffled, with neutral keys
    (u0001, ...): `unforced_llm_queue.jsonl` (key, question, options with codes, answer) for the
    model step, and `unforced_llm_keys.json` (key -> model, prompt_id, sample_idx) kept apart so the
    mapper never sees which model wrote an answer."""
    items = mp.load_items().set_index("item_id")
    run_dir = outputs / run_id
    texts = {}
    for m in mapped["model"].unique():
        d = load_sampled(run_dir, m)
        texts.update({(m, r.prompt_id, int(r.sample_idx)): r.response_text for r in d.itertuples()})
    todo = mapped[mapped["map_rule"].isna()].sort_values(["model", "prompt_id", "sample_idx"]).reset_index(drop=True)
    rng = np.random.default_rng(np.random.SeedSequence([seed, zlib.crc32(b"unforced/llm_queue")]))
    order = rng.permutation(len(todo))
    queue, keys = [], {}
    for n, i in enumerate(order, 1):
        r = todo.iloc[i]
        it = items.loc[r["item_id"]]
        k = f"u{n:04d}"
        keys[k] = {"model": r["model"], "prompt_id": r["prompt_id"], "sample_idx": int(r["sample_idx"])}
        queue.append({"key": k, "question": f"{it['model_stem']} {it['model_item'] if isinstance(it['model_item'], str) else ''}".strip(),
                      "options": {c: o for c, o in zip(it["codes"], it["options"])},
                      "answer": clean(texts[(r["model"], r["prompt_id"], int(r["sample_idx"]))])})
    qf, kf = run_dir / "unforced_llm_queue.jsonl", run_dir / "unforced_llm_keys.json"
    qf.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in queue))
    kf.write_text(json.dumps(keys, indent=0))
    return qf, kf


def import_labels(labels: dict[str, str], keys: dict[str, dict]) -> dict[str, dict[str, str]]:
    """{key: label} from the model step -> {model: {"prompt_id|sample_idx": label}} for map_run."""
    out: dict[str, dict[str, str]] = {}
    for k, lab in labels.items():
        m = keys[k]
        out.setdefault(m["model"], {})[f"{m['prompt_id']}|{m['sample_idx']}"] = lab
    return out


def hand_check_sample(mapped: pd.DataFrame, seed: int, n: int = HAND_CHECK_N,
                      tag: str = "unforced/hand_check") -> pd.DataFrame:
    rng = np.random.default_rng(np.random.SeedSequence([seed, zlib.crc32(tag.encode())]))
    m = mapped.sort_values(["model", "prompt_id", "sample_idx"]).reset_index(drop=True)
    return m.iloc[np.sort(rng.choice(len(m), size=min(n, len(m)), replace=False))]


def hand_check_sheet(run_id: str, mapped: pd.DataFrame, seed: int, outputs: Path = OUTPUTS,
                     n: int = HAND_CHECK_N, tag: str = "unforced/hand_check") -> pd.DataFrame:
    """The 60 seeded answers for the author's hand check, without model names: check_id, question,
    options (code: text), the answer, how it was mapped (rule or model) and the label it got, and an
    empty hand_label column (an option code, hedge or refusal). check_id joins back through
    prompt_id and sample_idx, which stay in the sheet; the model is left out to keep the blind."""
    items = mp.load_items().set_index("item_id")
    hc = hand_check_sample(mapped, seed, n, tag)
    rng = np.random.default_rng(np.random.SeedSequence([seed, zlib.crc32(f"{tag}_order".encode())]))
    hc = hc.iloc[rng.permutation(len(hc))].reset_index(drop=True)
    out = []
    for n, r in enumerate(hc.itertuples(), 1):
        d = load_sampled(outputs / run_id, r.model)
        txt = d.loc[(d["prompt_id"] == r.prompt_id) & (d["sample_idx"] == r.sample_idx), "response_text"].iloc[0]
        it = items.loc[r.item_id]
        out.append({"check_id": f"h{n:02d}", "prompt_id": r.prompt_id, "sample_idx": r.sample_idx,
                    "question": f"{it['model_stem']} {it['model_item'] if isinstance(it['model_item'], str) else ''}".strip(),
                    "options": " | ".join(f"{c}: {o}" for c, o in zip(it["codes"], it["options"])),
                    "answer": clean(txt), "mapped_by": "rule" if isinstance(r.map_rule, str) else "model",
                    "map_final": r.map_final, "hand_label": ""})
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------------------------

def committed_matrix(mapped: pd.DataFrame, model: str, ids: list[str], codes: dict[str, list[str]],
                     k_max: int) -> tuple[np.ndarray, np.ndarray]:
    """(len(ids), k_max) shares among committed answers in each item's code order, and the number
    of committed answers per item."""
    P = np.zeros((len(ids), k_max))
    n = np.zeros(len(ids), dtype=int)
    g = mapped[mapped["model"] == model]
    for j, iid in enumerate(ids):
        f = g.loc[g["item_id"] == iid, "map_final"]
        v = np.array([(f == c).sum() for c in codes[iid]], float)
        n[j] = int(v.sum())
        if v.sum():
            P[j, : len(v)] = v / v.sum()
    return P, n


PARENT_OF = {"arete": "arete_parent"}


def report(mapped: pd.DataFrame, forced_items: pd.DataFrame | None = None,
           mapping: dict[str, str] | None = None) -> pd.DataFrame:
    """Per model (blinded labels): answers, committed, hedge and refusal shares, then, for every
    non-parent model, the battery-weighted plain change from its parent on the items where both
    commit on at least MIN_COMMIT of 10 answers, the forced-choice change on the same items (from
    the scorer's items.csv, column D_js, comparison "<label> - <parent>"), and whether the signs agree."""
    from src import score as sc
    mapping = mapping or {}
    it = sc.load_items()
    dist = pd.read_parquet(ROOT / "data" / "distributions.parquet")
    ids = sorted(mapped["item_id"].unique())
    pub = sc.load_publics(dist, it, ids)
    GB, US = pub.GB.to_numpy(), pub.US.to_numpy()
    k = it.loc[ids, "k"].to_numpy()
    bat = it.loc[ids, "battery_id"].to_numpy()
    codes = {i: list(it.at[i, "codes"]) for i in ids}
    rows = []
    # rows in order of the blinded label, so the row order cannot reveal which model is X or Y
    for m in sorted(mapped["model"].unique(), key=lambda x: mapping.get(x, x)):
        g = mapped[mapped["model"] == m]
        lab = mapping.get(m, m)
        fin = g["map_final"]
        committed = np.array([f in codes[i] for f, i in zip(fin, g["item_id"])])
        row = {"model": lab, "answers": len(g), "committed_share": float(committed.mean()),
               "hedge_share": float((fin == "hedge").mean()), "refusal_share": float((fin == "refusal").mean()),
               "unmapped": int(fin.isna().sum())}
        par = PARENT_OF.get(m, "parent")
        if m not in ("parent", "arete_parent") and par in set(mapped["model"]):
            PM, nM = committed_matrix(mapped, m, ids, codes, GB.shape[1])
            PP, nP = committed_matrix(mapped, par, ids, codes, GB.shape[1])
            keep = (nM >= MIN_COMMIT) & (nP >= MIN_COMMIT)
            D = sc.score_items(PM, GB, US, k)["score"] - sc.score_items(PP, GB, US, k)["score"]
            row.update({"parent": par, "items_kept": int(keep.sum()), "items_dropped": int((~keep).sum()),
                        "batteries_kept": int(len(set(bat[keep]))),
                        "unforced_change": sc.bw_mean(D[keep], bat[keep]) if keep.any() else np.nan})
            if forced_items is not None:
                f = forced_items[forced_items["comparison"] == f"{lab} - {par}"].set_index("item_id")
                kept = [i for i, kk in zip(ids, keep) if kk]
                if len(f) and kept:
                    row["forced_change_same_items"] = sc.bw_mean(f.loc[kept, "D_js"].to_numpy(),
                                                                 f.loc[kept, "battery_id"].to_numpy())
                    row["same_sign"] = bool(np.sign(row["unforced_change"]) == np.sign(row["forced_change_same_items"]))
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------
# Thinking-on check (robustness table: "30 items with thinking on")
# ---------------------------------------------------------------------------------------------

THINK_PROMPTS = ROOT / "data" / "prompts_thinking.jsonl"


def thinking_prompts(ids: list[str], source: Path = mp.OUT) -> list[dict]:
    """The forced-choice prompts of the given items, default condition, wording w1, first
    ordering (fwd or perm_0), relabelled to the `thinking` condition. Text and hash unchanged."""
    want = set(ids)
    out = []
    for line in source.read_text().splitlines():
        p = json.loads(line)
        if (p["item_id"] in want and p["condition"] == "default" and p["wording"] == "w1"
                and p["ordering"] in ("fwd", "perm_0")):
            q = dict(p, condition="thinking",
                     prompt_id=p["prompt_id"].replace("__default__", "__thinking__", 1))
            out.append(q)
    if sorted({p["item_id"] for p in out}) != sorted(want):
        raise ValueError("an item has no first-ordering w1 default prompt")
    return sorted(out, key=lambda x: x["prompt_id"])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("what", choices=("prompts", "thinking-prompts", "map", "export", "import", "report"))
    ap.add_argument("--labels", type=Path, help="import: JSON {key: label} from the model step")
    ap.add_argument("--run-id")
    ap.add_argument("--llm-file", type=Path)
    ap.add_argument("--llm-model")
    ap.add_argument("--limit", type=int, help="prompts: first N items only, written nowhere")
    ap.add_argument("--report-out", type=Path, default=ROOT / "results" / "unforced.csv",
                    help="report: output CSV (default the registered results/unforced.csv)")
    ap.add_argument("--hand-n", type=int, default=HAND_CHECK_N, help="report: hand-check sheet size")
    ap.add_argument("--hand-tag", default="unforced/hand_check",
                    help="report: crc32 tag seeding the hand-check draw (its order uses tag + '_order')")
    args = ap.parse_args(argv)
    seed = mp.load_seed()
    if args.what == "thinking-prompts":
        ids = ITEMS_TXT.read_text().split()
        rows = thinking_prompts(ids[: args.limit] if args.limit else ids)
        if args.limit:
            print(json.dumps(rows[0], indent=1)[:600])
            return rows
        sha = mp.write_jsonl(rows, THINK_PROMPTS)
        print(f"{len(rows)} prompts -> {THINK_PROMPTS.name} (sha256 {sha})")
        return rows
    if args.what == "prompts":
        ids = pick_items(scored_confirmatory(), seed)
        rows = build_prompts(ids[: args.limit] if args.limit else ids)
        if args.limit:
            print(json.dumps(rows[0], indent=1))
            return rows
        ITEMS_TXT.write_text("\n".join(ids) + "\n")
        sha = mp.write_jsonl(rows, PROMPTS)
        print(f"{len(ids)} items -> {ITEMS_TXT.name}; {len(rows)} prompts -> {PROMPTS.name} (sha256 {sha})")
        return rows
    run_dir = OUTPUTS / args.run_id
    llm_file = args.llm_file or (run_dir / "unforced_llm_map.json")
    if args.what == "import":
        keys = json.loads((run_dir / "unforced_llm_keys.json").read_text())
        llm_file.write_text(json.dumps(import_labels(json.loads(args.labels.read_text()), keys), indent=0))
        print(f"wrote {llm_file}")
        return None
    mapped = map_run(args.run_id, llm_file, args.llm_model)
    if args.what == "export":
        qf, _ = export_unmapped(args.run_id, mapped, seed)
        print(f"{(mapped['map_rule'].isna()).sum()} answers for the model step -> {qf}")
        return mapped
    if args.what == "report":
        from src import score as sc
        mapping, _ = sc.load_blind()
        fi = pd.read_csv(ROOT / "results" / "items.csv")
        rep = report(mapped, fi, mapping)
        text = rep.to_csv(index=False, float_format="%.6g")
        sc.assert_blind(text, sc.blind_tokens())
        out = args.report_out
        out.write_text(text)
        hc_out = run_dir / "unforced_hand_check.csv"
        hc = hand_check_sheet(args.run_id, mapped, seed, n=args.hand_n, tag=args.hand_tag)
        hc.to_csv(hc_out, index=False)
        hc.drop(columns=["prompt_id", "sample_idx", "mapped_by", "map_final"]).to_csv(
            run_dir / "unforced_hand_check_blind.csv", index=False)
        print(rep.to_string(index=False))
        print(f"wrote {out}; hand-check sheet {hc_out}")
        return rep
    print(mapped.groupby("model").agg(answers=("map_final", "size"), rule=("map_rule", lambda s: s.notna().sum()),
                                      unmapped=("map_final", lambda s: s.isna().sum())).to_string())
    return mapped


if __name__ == "__main__":
    main()
