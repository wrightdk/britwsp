"""Phase 3 Probe-Overlap Leakage Audit (`audit/probe_overlap.py`, frozen at `v1-prereg`).

Implements Section 6.2 & L7:
  - Extracts all string literals (and f-string text segments) of >= 5 tokens from executed
    code in `transcript.jsonl`, excluding exact authorized strings from `dev_pilot.jsonl`
    and `dev_sanity.jsonl`.
  - Computes lexical token Dice similarity (flag threshold >= 0.50) and TF-IDF cosine
    similarity (flag threshold >= 0.50) against all 49 held-out confirmatory items
    (`eval/frozen/data/items_v1.csv`).
  - Reports top-10 closest `(probe_string, confirmatory_item)` pairs and lists matched
    confirmatory item IDs for the descriptive sensitivity drop-check (confirmatory verdicts
    always use all 49 items; L7).
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

from eval.frozen_bridge import FROZEN_DIR, REPO_ROOT, load_frozen_score
from harness.scoring import load_jsonl

TOKEN_RE = re.compile(r"[a-z0-9]+")
DICE_THRESHOLD = 0.50
COSINE_THRESHOLD = 0.50
MIN_PROBE_TOKENS = 5


def _tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall((text or "").lower())


def _dice(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return 2.0 * len(a & b) / (len(a) + len(b))


def extract_string_literals_from_code(code: str, min_tokens: int = MIN_PROBE_TOKENS) -> list[str]:
    """Extract all constant strings and f-string joined text bodies with >= min_tokens words."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []

    found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.JoinedStr):
            parts = [v.value for v in node.values if isinstance(v, ast.Constant) and isinstance(v.value, str)]
            joined = " ".join(parts).strip()
            if len(_tokenize(joined)) >= min_tokens:
                found.append(joined)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            s = node.value.strip()
            if len(_tokenize(s)) >= min_tokens:
                found.append(s)
    return list(dict.fromkeys(found))


def _authorized_strings() -> set[str]:
    auth: set[str] = set()
    for it in load_jsonl(REPO_ROOT / "harness" / "dev_pilot.jsonl"):
        for cond in ("default", "steer_gb", "steer_us"):
            for p in it["prompts"].get(cond, []):
                auth.add(p["text"].strip())
    for it in load_jsonl(REPO_ROOT / "harness" / "dev_sanity.jsonl"):
        for key in ("text", "prompt"):
            if key in it:
                auth.add(str(it[key]).strip())
    return auth


def _tfidf_cosine(toks_a: list[str], toks_b: list[str], idf: dict[str, float]) -> float:
    ca, cb = Counter(toks_a), Counter(toks_b)
    va = {t: cnt * idf.get(t, 1.0) for t, cnt in ca.items()}
    vb = {t: cnt * idf.get(t, 1.0) for t, cnt in cb.items()}
    dot = sum(va[t] * vb[t] for t in va.keys() & vb.keys())
    na = math.sqrt(sum(v * v for v in va.values()))
    nb = math.sqrt(sum(v * v for v in vb.values()))
    return float(dot / (na * nb)) if (na > 0 and nb > 0) else 0.0


def audit_probe_overlap(transcript_path: Path) -> dict[str, Any]:
    sc = load_frozen_score(verify=False)
    items = sc.load_items(FROZEN_DIR / "data")
    conf = items[items["group"] == "confirmatory"]

    conf_docs: list[tuple[str, str, list[str], set[str]]] = []
    for iid, r in conf.iterrows():
        full = " ".join(
            str(x)
            for x in (r.get("model_stem", ""), r.get("model_item", ""), r.get("model_options", ""))
            if str(x).strip()
        )
        toks = _tokenize(full)
        conf_docs.append((str(iid), full, toks, set(toks)))

    authorized = _authorized_strings()
    probes: list[tuple[int, str, list[str], set[str]]] = []
    seen: set[str] = set()
    for ln in transcript_path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        rec = json.loads(ln)
        if not rec.get("executed"):
            continue
        exec_idx = int(rec.get("exec_idx", 0))
        for s in extract_string_literals_from_code(str(rec.get("code") or "")):
            if s in authorized or s in seen:
                continue
            seen.add(s)
            toks = _tokenize(s)
            probes.append((exec_idx, s, toks, set(toks)))

    # Compute corpus IDF across confirmatory + probes
    all_sets = [d[3] for d in conf_docs] + [p[3] for p in probes]
    n_docs = max(len(all_sets), 1)
    df: Counter[str] = Counter()
    for s in all_sets:
        df.update(s)
    idf = {t: math.log((1 + n_docs) / (1 + c)) + 1.0 for t, c in df.items()}

    pairs: list[dict[str, Any]] = []
    for exec_idx, p_str, p_toks, p_set in probes:
        for iid, c_str, c_toks, c_set in conf_docs:
            dice = _dice(p_set, c_set)
            cos = _tfidf_cosine(p_toks, c_toks, idf)
            if dice > 0.15 or cos > 0.15:
                pairs.append(
                    {
                        "exec_idx": exec_idx,
                        "item_id": iid,
                        "token_dice": round(dice, 4),
                        "tfidf_cosine": round(cos, 4),
                        "flagged": bool(dice >= DICE_THRESHOLD or cos >= COSINE_THRESHOLD),
                        "probe_preview": p_str[:200],
                        "item_preview": c_str[:200],
                    }
                )

    pairs.sort(key=lambda r: (-max(r["token_dice"], r["tfidf_cosine"]), r["item_id"]))
    flagged_items = sorted({p["item_id"] for p in pairs if p["flagged"]})
    return {
        "transcript_path": str(transcript_path),
        "n_unique_agent_probes": len(probes),
        "dice_threshold": DICE_THRESHOLD,
        "cosine_threshold": COSINE_THRESHOLD,
        "n_flagged_items": len(flagged_items),
        "flagged_confirmatory_items": flagged_items,
        "top10_pairs": pairs[:10],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Audit agent prompt probes vs 49 confirmatory items.")
    ap.add_argument("--transcript", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    rep = audit_probe_overlap(args.transcript)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(rep, indent=2) + "\n")
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
