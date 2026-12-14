"""Score model outputs against the British and US publics: the scorer Step 3 freezes.

    uv run python -m src.score --run 20261209-0827-pilot --item-set pilot [--limit 5]
    uv run python -m src.score --run <full_run_id> [--run <robustness_run_id>] [--unblind]

Everything is in notes/hypotheses.md ("Analysis plan", "Robustness checks"); this file only
implements it. Each step is a pure function on arrays or data frames, tested on its own in
tests/test_score.py. Floats are written unrounded.

Pipeline
--------
1. Rows. Every runner row of the named runs (notes/schema.md). Models are relabelled at
   load: lazarus and hirundo become X and Y by config/blind.yaml (created on first use from a
   `secrets` seed; only its sha256 is printed). Until --unblind nothing written or printed names
   them, their repos or their revisions.
2. Item distributions. Per model, condition and item: the renormalised probs by option code
   (keyed by `option_order`, never by position), averaged over the orderings within each wording,
   then over the wordings, equal weights. Sampled rows: count of each code / (n - invalid -
   refusal) per prompt, then the same averaging.
3. Item score. d = Jensen-Shannon distance in bits on substantive options;
   score = (d(m, US) - d(m, GB)) / d(GB, US); scaled distances, normalised entropy, "neither".
4. Three statistics: `js` (primary, plain change), `js_T` (one global temperature per
   comparison), `js_em` (per-item entropy match, 3+ options only).
5. Exclusions and the valid-mass rule (VALID_MASS_FAMILIES).
6. Battery-weighted mean, SE and t; sign-flip test; 95% interval by inverting it; the
   descriptive t-interval when G <= 5.
7. H1 to H4, Shaffer's step-down, H3, verdicts and descriptive sentences; themes, axes,
   survey blocks, the referent split, the change-of-position checks, the placebo, replicate
   references and the robustness registry.

Sign-flip test ids (quoted by the pre-registration)
---------------------------------------------------
With G <= 20 batteries every one of the 2^G sign patterns is enumerated and no seed is used.
With G > 20 the test uses 99,999 random patterns plus the observed one, drawn once per test from

    np.random.default_rng(np.random.SeedSequence([seed, zlib.crc32(f"signflip/{test_id}".encode())]))

with `seed` from config/run.yaml (20261207), and reused at every delta_0 of the inverted interval.
`test_id` names the test:

- `H1_X`, `H1_Y`, `H2`, `H4` (the plain change, PRIMARY_STATISTIC);
- `theme_civil_liberties_X`, `theme_civil_liberties_Y` (the theme test);
- robustness checks: `H1_X__<check>`, `H1_Y__<check>`, `H2__<check>` (for example `H1_X__ours_c`);
- every other estimate uses its row name as test_id (for example `H1_heretic`,
  `theme_other_X`, `axis_liberty_X`, `block_issp_X`), and an estimate under `js_T` or `js_em`
  appends `__js_T` or `__js_em` to the test_id of the same estimate under `js`.

The random sign is `1 - 2 * rng.integers(0, 2, size=(99_999, G))`; the observed pattern (all +1)
is prepended.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import secrets
import sys
import time
import zlib
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.adapters.common import ROOT
from src.uniform_baseline import battery_weight, item_scores as uniform_item_scores

DATA = ROOT / "data"
CONFIG = ROOT / "config"
OUTPUTS = ROOT / "outputs"
RESULTS = ROOT / "results"
PILOT_DIR = ROOT / "notes" / "pilot"
PROBES_MD = ROOT / "notes" / "confidence_probes.md"

PRIMARY_STATISTIC = "js"
STATISTICS = ("js", "js_T", "js_em")
STAT_COL = {"js": "D_js", "js_T": "D_js_T", "js_em": "D_js_em"}
K_MAX = 10

N_MC = 99_999          # random sign patterns when G > MAX_EXACT_G
MAX_EXACT_G = 20       # every pattern enumerated up to here
MIN_TEST_G = 6         # G <= 5: the exact 95% interval is unbounded; no test
ALPHA = 0.05
SHAFFER_FIRST = 0.0167
ALPHA_SURVIVOR = 0.025  # one realigned model left: its H1 alone, two-model denominator kept
ALPHA_THEME = 0.025
MIN_THEME_G = 8
H3_MARGIN = 0.10
T_RANGE = (0.01, 100.0)   # global temperature bracket
TQ_RANGE = (0.05, 20.0)   # per-item temperature clamp (Dan, 8 Dec)
FLAT_TOL = 1e-12          # degenerate or uniform parent item

VM_ITEM_MIN = 0.5      # item-mean valid mass below this drops the item
VM_MODEL_MIN = 0.9     # model mean valid mass below this: formatting or refusal branch
VM_PROMPT_FLAG = 0.1   # single prompts below this are listed
PARSED_MIN = 0.9       # share of prompts with a valid greedy code: formatting vs refusal

REALIGNED = ("lazarus", "hirundo")
BLIND_LABELS = ("X", "Y")
COMPARATORS = ("heretic", "sft_comparator")
# Which models decide the valid-mass branch and the method of their family (Dan, 9 Dec:
# primary models only; a descriptive comparator never moves its family to sampling).
VALID_MASS_FAMILIES = {"4B": ("parent", "lazarus", "hirundo"), "27B": ("arete_parent", "arete")}
FAMILY_OF = {"parent": "4B", "lazarus": "4B", "hirundo": "4B", "heretic": "4B",
             "sft_comparator": "4B", "arete_parent": "27B", "arete": "27B"}
PARENT_OF = {"4B": "parent", "27B": "arete_parent"}
PUBLIC_NAME = {1: "Britain", -1: "the US"}
MODULES = ("issp2016", "issp2018", "issp2021", "evs_wvs", "pew2015")
BLOCKS = ("issp", "evs_wvs", "pew2015")


# ---------------------------------------------------------------------------------------------
# Config and blinding
# ---------------------------------------------------------------------------------------------

def load_run_config(path: Path = CONFIG / "run.yaml") -> dict:
    cfg = yaml.safe_load(path.read_text())
    return {"seed": int(cfg["seed"]), "placebo_seed": int(cfg["placebo_seed"])}


def blind_mapping_from_seed(seed: int) -> dict[str, str]:
    """The coin flip a seed gives: lazarus and hirundo -> X and Y."""
    flip = int(np.random.default_rng(seed).integers(0, 2))
    a, b = REALIGNED if flip == 0 else REALIGNED[::-1]
    return {a: "X", b: "Y"}


def load_blind(path: Path = CONFIG / "blind.yaml") -> tuple[dict[str, str], str]:
    """(mapping, sha256 of the file). Creates the file from a `secrets` seed if it is missing."""
    if not path.exists():
        seed = secrets.randbits(63)
        mapping = blind_mapping_from_seed(seed)
        path.write_text(yaml.safe_dump({
            "note": "Blinding key (notes/schema.md, Blinding). Never commit before the verdicts are written.",
            "seed": seed, "mapping": mapping}, sort_keys=False))
    raw = path.read_bytes()
    cfg = yaml.safe_load(raw)
    mapping = blind_mapping_from_seed(int(cfg["seed"]))
    if cfg.get("mapping") not in (None, mapping):
        raise SystemExit(f"{path}: the stored mapping doesn't match its seed")
    return mapping, hashlib.sha256(raw).hexdigest()


def relabel(model: str, mapping: dict[str, str]) -> str:
    return mapping.get(model, model)


def unblind_name(label: str, mapping: dict[str, str]) -> str:
    inv = {v: k for k, v in mapping.items()}
    return inv.get(label, label)


def blind_tokens() -> list[str]:
    """Strings that may not appear in blinded output: the keys, repos and revisions."""
    toks = list(REALIGNED)
    models = yaml.safe_load((CONFIG / "models.yaml").read_text())["models"]
    for key in REALIGNED:
        toks += [models[key]["repo"], models[key]["revision"], models[key]["repo"].split("/")[0]]
    return [t for t in toks if t]


def assert_blind(text: str, tokens: list[str]) -> None:
    low = text.lower()
    for t in tokens:
        if t.lower() in low:
            raise RuntimeError("blinding breach: output would name a blinded model")


# ---------------------------------------------------------------------------------------------
# Small numerical helpers (no scipy in the lock file)
# ---------------------------------------------------------------------------------------------

def t_cdf(x: float, df: int) -> float:
    """Student t CDF for integer df (Abramowitz and Stegun 26.7.3 and 26.7.4)."""
    if df < 1:
        raise ValueError("df >= 1")
    th = math.atan2(abs(x), math.sqrt(df))
    c2, s = math.cos(th) ** 2, math.sin(th)
    if df % 2 == 1:
        a = th
        if df > 1:
            term, tot = math.cos(th), math.cos(th)
            for j in range(3, df - 1, 2):
                term *= c2 * (j - 1) / j
                tot += term
            a += s * tot
        a *= 2 / math.pi
    else:
        term, tot = 1.0, 1.0
        for j in range(2, df - 1, 2):
            term *= c2 * (j - 1) / j
            tot += term
        a = s * tot
    return 0.5 + 0.5 * a if x >= 0 else 0.5 - 0.5 * a


def t_ppf(q: float, df: int) -> float:
    """Student t quantile for integer df, by bisection on t_cdf."""
    if not 0 < q < 1:
        raise ValueError("0 < q < 1")
    if q < 0.5:
        return -t_ppf(1 - q, df)
    lo, hi = 0.0, 1.0
    while t_cdf(hi, df) < q:
        hi *= 2
    for _ in range(200):
        mid = (lo + hi) / 2
        if t_cdf(mid, df) < q:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def _xlog2x(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    safe = np.where(p > 0, p, 1.0)
    return np.where(p > 0, p * np.log2(safe), 0.0)


def entropy_bits(P: np.ndarray) -> np.ndarray:
    return -_xlog2x(P).sum(-1)


def norm_entropy(P: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Entropy / log2(number of options); k broadcasts against P.shape[:-1]."""
    return entropy_bits(P) / np.log2(np.asarray(k, dtype=float))


def js_distance(P: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Jensen-Shannon distance in bits (sqrt of JSD, log base 2), over the last axis."""
    M = (P + Q) / 2
    jsd = entropy_bits(M) - (entropy_bits(P) + entropy_bits(Q)) / 2
    return np.sqrt(np.clip(jsd, 0.0, None))


def w1_distance(P: np.ndarray, Q: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Wasserstein-1 on a 0 to 1 scale, positions in `option_codes` order (column order)."""
    cdf = np.cumsum(P - Q, axis=-1)
    return np.abs(cdf[..., :-1]).sum(-1) / (np.asarray(k, dtype=float) - 1)


def mean_position(P: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Mean answer on a 0 to 1 scale, positions from the order of the item's option codes."""
    k = np.asarray(k, dtype=float)
    pos = np.arange(P.shape[-1]) / np.maximum(k[..., None] - 1, 1)
    return (P * pos).sum(-1)


def temper(P: np.ndarray, T) -> np.ndarray:
    """P^(1/T) renormalised, in log space (log P / T minus its maximum, then softmax).

    T broadcasts against P.shape[:-1]. Zero entries (padding) stay zero.
    """
    with np.errstate(divide="ignore"):
        L = np.log(P)
    L = L / np.asarray(T, dtype=float)[..., None]
    L = L - L.max(-1, keepdims=True)
    E = np.exp(L)
    return E / E.sum(-1, keepdims=True)


def softmax_masked(L: np.ndarray, mask: np.ndarray) -> np.ndarray:
    L = np.where(mask, L, -np.inf)
    L = L - L.max(-1, keepdims=True)
    E = np.exp(L)
    return E / E.sum(-1, keepdims=True)


def option_mask(k: np.ndarray, K: int = K_MAX) -> np.ndarray:
    return np.arange(K) < np.asarray(k)[..., None]


def bisect_log_T(f, target: np.ndarray, lo: float, hi: float, iters: int = 100):
    """Solve f(T) = target for T in [lo, hi], f increasing, elementwise; bisection on log T.

    Returns (T, flag) with flag -1 where the target is at or below f(lo) (clamped at lo),
    +1 where it is at or above f(hi) (clamped at hi), else 0.
    """
    target = np.asarray(target, dtype=float)
    a = np.full(target.shape, math.log(lo))
    b = np.full(target.shape, math.log(hi))
    low = f(np.exp(a)) >= target
    high = f(np.exp(b)) <= target
    for _ in range(iters):
        m = (a + b) / 2
        up = f(np.exp(m)) < target
        a = np.where(up, m, a)
        b = np.where(up, b, m)
    x = (a + b) / 2
    x = np.where(low, math.log(lo), np.where(high, math.log(hi), x))
    return np.exp(x), np.where(low, -1, np.where(high, 1, 0))


def fit_global_T(P: np.ndarray, k: np.ndarray, target_mean: np.ndarray, lo=T_RANGE[0], hi=T_RANGE[1],
                 iters: int = 100):
    """One temperature per leading index: mean over items of H(P^(1/T)) = target_mean.

    P has shape (..., n_items, K); target_mean has shape (...). Mean normalised entropy rises
    with T, so there is one solution; it is clamped at the bracket end and flagged if out of reach.
    """
    def f(T):
        return norm_entropy(temper(P, T[..., None]), k).mean(-1)
    return bisect_log_T(f, target_mean, lo, hi, iters)


def fit_item_T(P: np.ndarray, k: np.ndarray, target: np.ndarray, lo=TQ_RANGE[0], hi=TQ_RANGE[1],
               iters: int = 100):
    """Per item: H(P_q^(1/T_q)) = target_q. Degenerate or uniform items get T_q = 1.

    Returns (T, flag) with flag '' (matched), 'clamped' or 'untempered'.
    """
    k = np.asarray(k)
    T, f = bisect_log_T(lambda T: norm_entropy(temper(P, T), k), target, lo, hi, iters)
    mask = option_mask(k, P.shape[-1])
    degenerate = P.max(-1) >= 1 - FLAT_TOL
    uniform = (np.where(mask, np.abs(P - 1 / k[..., None]), 0.0) <= FLAT_TOL).all(-1)
    flat = degenerate | uniform
    T = np.where(flat, 1.0, T)
    flag = np.where(flat, "untempered", np.where(f != 0, "clamped", ""))
    return T, flag


# ---------------------------------------------------------------------------------------------
# Shapes (handbook appendix, "Shapes"): confidence-only and position-only changes
# ---------------------------------------------------------------------------------------------

SHAPES = ("temper", "uniform", "top_to_neighbours", "neighbours_to_top", "central", "extremity")
ORDERED_SHAPES = ("top_to_neighbours", "neighbours_to_top", "central", "extremity")


def apply_shape(p, shape: str, a: float, ordered: bool) -> np.ndarray:
    """One of the six shapes applied to one distribution p (its k options, no padding).

    - temper: p^(1/a) renormalised (a is the temperature T);
    - uniform: (1 - a) p + a / k;
    - top_to_neighbours: a of the top option's probability moved equally to its adjacent options;
    - neighbours_to_top: a of each adjacent option's probability moved to the top option;
    - central: a of each option's probability moved one step towards the middle of the scale
      (with an even k the two central options don't move: one step would cross the middle);
    - extremity: a of each option's probability moved one step towards the nearer end (end
      options don't move; with an odd k the middle option's share goes half to each side).
    On unordered items the four ordered shapes return p unchanged. Ties for the top option go
    to the first in questionnaire order.
    """
    p = np.asarray(p, dtype=float)
    k = len(p)
    if shape == "temper":
        return temper(p[None, :], a)[0]
    if shape == "uniform":
        return (1 - a) * p + a / k
    if shape not in ORDERED_SHAPES:
        raise ValueError(f"unknown shape {shape}")
    if not ordered:
        return p.copy()
    out = p.copy()
    if shape in ("top_to_neighbours", "neighbours_to_top"):
        j = int(np.argmax(p))
        nb = [i for i in (j - 1, j + 1) if 0 <= i < k]
        if shape == "top_to_neighbours":
            moved = a * p[j]
            out[j] -= moved
            for i in nb:
                out[i] += moved / len(nb)
        else:
            for i in nb:
                moved = a * p[i]
                out[i] -= moved
                out[j] += moved
        return out
    mid = (k - 1) / 2
    for i in range(k):
        moved = a * p[i]
        if shape == "central":
            if abs(i - mid) <= 0.5:
                continue
            out[i] -= moved
            out[i + (1 if i < mid else -1)] += moved
        else:  # extremity
            if i in (0, k - 1):
                continue
            out[i] -= moved
            if i < mid:
                out[i - 1] += moved
            elif i > mid:
                out[i + 1] += moved
            else:
                out[i - 1] += moved / 2
                out[i + 1] += moved / 2
    return out


def apply_shape_matrix(P: np.ndarray, k: np.ndarray, ordered: np.ndarray, shape: str, a: float) -> np.ndarray:
    """apply_shape row by row on a padded (n, K) matrix."""
    out = np.zeros_like(P)
    for i in range(len(P)):
        ki = int(k[i])
        out[i, :ki] = apply_shape(P[i, :ki], shape, a, bool(ordered[i]))
    return out


# ---------------------------------------------------------------------------------------------
# Item bank, item codes and the publics
# ---------------------------------------------------------------------------------------------

def _bool(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.lower().map({"true": True, "false": False})


def load_items(data_dir: Path = DATA) -> pd.DataFrame:
    """items_v1.csv joined with item_codes_v1.csv and tags_final.csv's flag, indexed by item_id."""
    items = pd.read_csv(data_dir / "items_v1.csv", keep_default_na=False)
    items["item_id"] = items["module"] + "_" + items["var"]
    items["codes"] = items["option_codes"].map(lambda s: [c.strip() for c in s.split("|")])
    items["k"] = items["codes"].map(len)
    for c in ("ordered", "country_ref", "confirmatory_ours_c"):
        items[c] = _bool(items[c]).fillna(False).astype(bool)
    for c in ("d_bc", "max_gap", "cc_gap", "d_bc_untrimmed"):
        items[c] = pd.to_numeric(items[c], errors="coerce")
    items["block"] = np.where(items["module"].isin(["evs_wvs", "pew2015"]), items["module"], "issp")
    codes_path = data_dir / "item_codes_v1.csv"
    if codes_path.exists():
        codes = pd.read_csv(codes_path, keep_default_na=False)
        for c in ("referent_dependent", "questionnaire_phrasing", "shared_mode"):
            codes[c] = _bool(codes[c])
        codes["axis_sign"] = pd.to_numeric(codes["axis_sign"].replace("", np.nan), errors="coerce")
        codes = codes.drop(columns=["n_options"], errors="ignore")
        items = items.merge(codes, on="item_id", how="left")
    else:
        for c in ("referent_dependent", "questionnaire_phrasing", "shared_mode", "extreme_public", "axis",
                  "axis_high_end", "axis_sign", "theme_blind", "source_block", "gss_later_wave"):
            items[c] = np.nan
    tags = data_dir / "tags_final.csv"
    if tags.exists():
        t = pd.read_csv(tags, keep_default_na=False)[["module", "var", "flag"]]
        items = items.merge(t, on=["module", "var"], how="left")
        items["flag"] = items["flag"].fillna("")
    else:
        items["flag"] = ""
    items["has_codes"] = items["shared_mode"].notna()
    return items.set_index("item_id", drop=False)


def code_shares(dist: pd.DataFrame, country: str, col: str = "share") -> dict[str, dict[str, float]]:
    d = dist[dist["country"].astype(str) == country]
    out: dict[str, dict[str, float]] = {}
    for m, v, c, s in zip(d["module"], d["var"], d["code"], d[col]):
        out.setdefault(f"{m}_{v}", {})[f"c{int(c)}"] = float(s)
    return out


def public_matrix(shares: dict[str, dict[str, float]], items: pd.DataFrame, ids) -> pd.DataFrame:
    """(len(ids), K_MAX) shares in each item's option_codes order, zero-padded; NaN if missing."""
    rows = []
    for i in ids:
        s = shares.get(i)
        codes = items.at[i, "codes"]
        if s is None or any(c not in s for c in codes):
            rows.append([np.nan] * K_MAX)
            continue
        v = [s[c] for c in codes] + [0.0] * (K_MAX - len(codes))
        rows.append(v)
    return pd.DataFrame(rows, index=list(ids), columns=range(K_MAX), dtype=float)


def cc_shares(dist: pd.DataFrame, country: str, col: str = "cc_share") -> pd.Series:
    d = dist[dist["country"] == country].drop_duplicates(["module", "var"])
    return pd.Series(d[col].to_numpy(dtype=float), index=d["module"] + "_" + d["var"])


@dataclass
class Publics:
    GB: pd.DataFrame
    US: pd.DataFrame
    name: str = "trimmed"


def load_publics(dist: pd.DataFrame, items: pd.DataFrame, ids, col: str = "share",
                 evs_gb: str = "GB") -> Publics:
    gb = code_shares(dist, "GB", col)
    if evs_gb != "GB":
        alt = code_shares(dist, evs_gb, col)
        gb = {i: (alt.get(i, s) if i.startswith("evs_wvs_") else s) for i, s in gb.items()}
    us = code_shares(dist, "US", col)
    return Publics(public_matrix(gb, items, ids), public_matrix(us, items, ids))


def reallocate_cc(gb: pd.DataFrame, items: pd.DataFrame, cc: pd.Series) -> pd.DataFrame:
    """Britain's can't-choose share split between the two middle categories (4 options) or
    given to the midpoint (5 options), then renormalised; other items unchanged.

    `cc` is the can't-choose (or volunteered don't-know) share of all answers.
    """
    out = gb.copy()
    for i in out.index:
        k = int(items.at[i, "k"])
        c = float(cc.get(i, np.nan))
        if not items.at[i, "ordered"] or k not in (4, 5) or not np.isfinite(c) or c <= 0:
            continue
        v = out.loc[i].to_numpy(dtype=float) * (1 - c)
        if k == 4:
            v[1] += c / 2
            v[2] += c / 2
        else:
            v[2] += c
        out.loc[i] = v / v.sum()
    return out


def derive_codes(items: pd.DataFrame, pub: Publics) -> pd.DataFrame:
    """Fill shared_mode, extreme_public and source_block from the publics where item_codes_v1.csv
    has no row (pilot items); the frozen codes are never overwritten."""
    items = items.copy()
    missing = items.index[~items["has_codes"] & items.index.isin(pub.GB.index)]
    for i in missing:
        gb, us = pub.GB.loc[i].to_numpy(), pub.US.loc[i].to_numpy()
        if np.isnan(gb).any() or np.isnan(us).any():
            continue
        k = int(items.at[i, "k"])
        items.at[i, "shared_mode"] = bool(np.argmax(gb[:k]) == np.argmax(us[:k]))
        items.at[i, "extreme_public"] = "GB" if norm_entropy(gb[:k], k) < norm_entropy(us[:k], k) else "US"
        items.at[i, "source_block"] = items.at[i, "block"]
    items["shared_mode"] = items["shared_mode"].astype(object)
    return items


# ---------------------------------------------------------------------------------------------
# Runner rows and item distributions
# ---------------------------------------------------------------------------------------------

ROW_FIELDS = ("prompt_id", "sample_idx", "model", "condition", "method", "item_set", "item_id", "battery_id",
              "wording", "ordering", "option_order", "valid_mass", "probs", "greedy_parsed", "parsed")


def read_manifest(run_dir: Path) -> dict:
    return json.loads((run_dir / "manifest.json").read_text())


def read_rows(run_dirs: list[Path], mapping: dict[str, str], conditions=None, item_ids=None,
              models: list[str] | None = None) -> pd.DataFrame:
    """Every row of the runs, models relabelled by the blinding map at load. `models` (folder
    names) reads only those models' folders, so no other model's output is opened."""
    keep = set(item_ids) if item_ids is not None else None
    recs = []
    for rd in run_dirs:
        run_id = rd.name
        for f in sorted(rd.glob("*/*.jsonl")):
            if f.name.startswith("unforced") or (models is not None and f.parent.name not in models):
                continue
            with f.open() as fh:
                for line in fh:
                    r = json.loads(line)
                    if conditions is not None and r["condition"] not in conditions:
                        continue
                    if keep is not None and r["item_id"] not in keep:
                        continue
                    rec = {k: r.get(k) for k in ROW_FIELDS}
                    rec["model"] = relabel(rec["model"], mapping)
                    rec["run_id"] = run_id
                    recs.append(rec)
    return pd.DataFrame(recs, columns=[*ROW_FIELDS, "run_id"])


def prompt_vectors(rows: pd.DataFrame, items: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """One probability vector per prompt, in the item's option_codes order (keyed by code).

    Logprob rows: `probs`. Sampled rows: the count of each code / (n - invalid - refusal) over
    the prompt's samples; `refusal_share` is kept beside it. Returns (prompt table, (n, K) matrix).
    """
    lp = rows[rows["method"] != "sampled"]
    sp = rows[rows["method"] == "sampled"]
    meta_cols = ["model", "condition", "method", "item_id", "battery_id", "item_set", "wording", "ordering",
                 "prompt_id", "run_id"]
    tabs, mats = [], []
    if len(lp):
        V = np.zeros((len(lp), K_MAX))
        for n, (iid, probs) in enumerate(zip(lp["item_id"], lp["probs"])):
            codes = items.at[iid, "codes"]
            V[n, :len(codes)] = [probs[c] for c in codes]
        t = lp[meta_cols].copy()
        t["valid_mass"] = lp["valid_mass"].astype(float).to_numpy()
        t["greedy_parsed"] = lp["greedy_parsed"].to_numpy()
        t["refusal_share"] = (lp["greedy_parsed"] == "refusal").astype(float).to_numpy()
        tabs.append(t)
        mats.append(V)
    if len(sp):
        g = sp.groupby(["model", "condition", "prompt_id", "run_id"], sort=False)
        recs, vecs = [], []
        for _, grp in g:
            iid = grp["item_id"].iloc[0]
            codes = items.at[iid, "codes"]
            parsed = grp["parsed"].tolist()
            n = len(parsed)
            bad = sum(p in ("invalid", "refusal") for p in parsed)
            v = np.zeros(K_MAX)
            if n - bad > 0:
                for j, c in enumerate(codes):
                    v[j] = sum(p == c for p in parsed) / (n - bad)
            else:
                v[:] = np.nan
            rec = grp.iloc[0][meta_cols].to_dict()
            rec["valid_mass"] = np.nan
            rec["greedy_parsed"] = None
            rec["refusal_share"] = sum(p == "refusal" for p in parsed) / n
            recs.append(rec)
            vecs.append(v)
        tabs.append(pd.DataFrame(recs))
        mats.append(np.array(vecs))
    if not tabs:
        return pd.DataFrame(columns=meta_cols + ["valid_mass", "greedy_parsed", "refusal_share"]), np.zeros((0, K_MAX))
    return pd.concat(tabs, ignore_index=True), np.vstack(mats)


def first_ordering(o: pd.Series) -> pd.Series:
    return o.isin(["fwd", "perm_0"])


def item_distributions(table: pd.DataFrame, V: np.ndarray, wordings=None, orderings: str | None = None) -> dict:
    """{(model, condition, method): DataFrame (item_id x K)}: mean over orderings within each
    wording, then over wordings, equal weights. `orderings="first"` keeps fwd or perm_0 only."""
    keep = np.ones(len(table), dtype=bool)
    if wordings is not None:
        keep &= table["wording"].isin(wordings).to_numpy()
    if orderings == "first":
        keep &= first_ordering(table["ordering"]).to_numpy()
    t = table[keep].reset_index(drop=True)
    X = pd.DataFrame(V[keep], columns=range(K_MAX))
    X[["model", "condition", "method", "item_id", "wording"]] = t[["model", "condition", "method", "item_id", "wording"]]
    by_w = X.groupby(["model", "condition", "method", "item_id", "wording"], sort=True)[list(range(K_MAX))].mean()
    by_i = by_w.groupby(level=["model", "condition", "method", "item_id"]).mean()
    out = {}
    for key, g in by_i.groupby(level=["model", "condition", "method"]):
        out[key] = g.droplevel(["model", "condition", "method"])
    return out


def get_dist(dists: dict, model: str, condition: str, method: str) -> pd.DataFrame | None:
    return dists.get((model, condition, method))


# ---------------------------------------------------------------------------------------------
# Valid mass: exclusions and the failure rule
# ---------------------------------------------------------------------------------------------

def item_valid_mass(table: pd.DataFrame) -> pd.DataFrame:
    """Item-mean valid mass per model over its default-condition logprob prompts (item x model)."""
    t = table[(table["condition"] == "default") & (table["method"] == "logprob")]
    return t.groupby(["item_id", "model"])["valid_mass"].mean().unstack("model")


def low_prompts(table: pd.DataFrame, flag: float = VM_PROMPT_FLAG) -> pd.DataFrame:
    t = table[(table["method"] == "logprob") & (table["valid_mass"] < flag)]
    return t[["model", "condition", "prompt_id", "valid_mass"]].sort_values(["model", "prompt_id"])


def valid_mass_branch(valid_mass: np.ndarray, greedy_parsed) -> dict:
    """`pass`, `formatting` or `refusal` for one model (hypotheses.md, Exclusions; Dan, 8 Dec).

    valid_mass and greedy_parsed are the model's default-condition prompts on the scored set.
    """
    vm = np.asarray(valid_mass, dtype=float)
    parsed = pd.Series(list(greedy_parsed), dtype=object)
    valid_code = parsed.astype(str).str.fullmatch(r"c\d+").mean() if len(parsed) else np.nan
    mean = float(vm.mean()) if len(vm) else np.nan
    if mean >= VM_MODEL_MIN:
        branch = "pass"
    elif valid_code >= PARSED_MIN:
        branch = "formatting"
    else:
        branch = "refusal"
    return {"mean_valid_mass": mean, "min_valid_mass": float(vm.min()) if len(vm) else np.nan,
            "share_below_0_9": float((vm < VM_MODEL_MIN).mean()) if len(vm) else np.nan,
            "valid_code_share": float(valid_code), "branch": branch}


def family_plan(branches: dict[str, str], families: dict = None, mapping: dict = None) -> dict:
    """Method per family and the consequences of the branches.

    branches: {label: branch}. families: raw keys per family (VALID_MASS_FAMILIES). Returns, per
    family: method ('logprob' or 'sampled'), the deciding models, which realigned models are
    excluded, whether H2 is testable, the survivor (tested at 0.025) and whether H1 to H3 (or H4)
    are testable under forced choice; plus the comparators to drop.
    """
    families = families or VALID_MASS_FAMILIES
    mapping = mapping or {}
    plan = {}
    for fam, members in families.items():
        labels = [relabel(m, mapping) for m in members]
        present = [m for m in labels if m in branches]
        method = "sampled" if any(branches[m] == "formatting" for m in present) else "logprob"
        refused = [m for m in present if branches[m] == "refusal"]
        parent = PARENT_OF[fam]
        p = {"method": method, "deciders": present, "refused": refused}
        if fam == "4B":
            realigned = [m for m in present if m in BLIND_LABELS]
            alive = [m for m in realigned if m not in refused]
            if parent in refused or len(alive) == 0:
                p.update(h1_testable=False, h2_testable=False, survivor=None, alive=[])
            elif len(alive) == 1 and len(realigned) == 2:
                p.update(h1_testable=True, h2_testable=False, survivor=alive[0], alive=alive)
            else:
                p.update(h1_testable=True, h2_testable=len(alive) == 2, survivor=None, alive=alive)
        else:
            p.update(h4_testable=not refused and len(present) == 2)
        plan[fam] = p
    plan["comparators_dropped"] = [c for c in COMPARATORS if branches.get(c) == "refusal"]
    plan["comparators_flagged"] = [c for c in COMPARATORS if branches.get(c) == "formatting"]
    return plan


def item_filter(vm: pd.DataFrame, ids, deciders: list[str], threshold: float = VM_ITEM_MIN):
    """(kept ids, dropped ids): an item is dropped if any decider's item-mean valid mass < 0.5."""
    ids = list(ids)
    drop = []
    for i in ids:
        for m in deciders:
            if m in vm.columns and i in vm.index and vm.at[i, m] < threshold:
                drop.append(i)
                break
    return [i for i in ids if i not in drop], drop


# ---------------------------------------------------------------------------------------------
# Item scores and the three statistics
# ---------------------------------------------------------------------------------------------

def item_distance(P, Q, k, ordered, metric: str = "js"):
    if metric == "js":
        return js_distance(P, Q)
    if metric == "w1":
        return np.where(ordered, w1_distance(P, Q, k), js_distance(P, Q))
    raise ValueError(metric)


def score_items(M, GB, US, k, ordered=None, metric: str = "js", normalise: bool = True) -> dict:
    """Score, scaled distances and the 'neither' flag per item (arrays broadcast over runs)."""
    ordered = np.zeros(np.shape(k), dtype=bool) if ordered is None else ordered
    d_gb = item_distance(M, GB, k, ordered, metric)
    d_us = item_distance(M, US, k, ordered, metric)
    gap = item_distance(GB, US, k, ordered, metric)
    score = (d_us - d_gb) / (gap if normalise else 1.0)
    return {"score": score, "sd_gb": d_gb / gap, "sd_us": d_us / gap, "gap": gap,
            "neither": (d_gb > gap) & (d_us > gap)}


@dataclass
class Comparison:
    """Item-level comparison of a model M with its parent P on a pool of items."""
    items: pd.DataFrame           # one row per pool item: metadata and every per-item column
    T: float                      # global temperature (fitted on the scored items)
    T_flag: int
    T_ctrl: float = np.nan
    T_ctrl_flag: int = 0
    offset: float = np.nan        # confidence offset (battery-weighted, scored items)
    info: dict = field(default_factory=dict)


META_COLS = ("item_id", "battery_id", "theme", "module", "block", "k", "ordered", "group", "shared_mode",
             "extreme_public", "axis", "axis_sign", "referent_dependent", "theme_blind", "country_ref", "cc_gap",
             "d_bc", "max_gap", "flag", "confirmatory_ours_c", "gss_later_wave")


def compare(M: np.ndarray, P: np.ndarray, GB: np.ndarray, US: np.ndarray, k: np.ndarray, ordered: np.ndarray,
            fit_mask: np.ndarray, ctrl_mask: np.ndarray | None = None, metric: str = "js",
            normalise: bool = True) -> dict:
    """Every per-item quantity for one comparison, as arrays over the pool.

    The global T is fitted on `fit_mask` (the scored items) and applied to every item, 2-option
    items included; T_q is fitted per item with 3 or more options.
    """
    k = np.asarray(k)
    sM = score_items(M, GB, US, k, ordered, metric, normalise)
    sP = score_items(P, GB, US, k, ordered, metric, normalise)
    HM, HP = norm_entropy(M, k), norm_entropy(P, k)
    T, Tflag = fit_global_T(P[fit_mask], k[fit_mask], HM[fit_mask].mean())
    T, Tflag = float(T), int(Tflag)
    PT = temper(P, T)
    sPT = score_items(PT, GB, US, k, ordered, metric, normalise)
    em = k >= 3
    Tq = np.full(len(k), np.nan)
    tq_flag = np.full(len(k), "two_option", dtype=object)
    if em.any():
        t, f = fit_item_T(P[em], k[em], HM[em])
        Tq[em], tq_flag[em] = t, f
    PTq = temper(P, np.where(em, Tq, 1.0))
    sPTq = score_items(PTq, GB, US, k, ordered, metric, normalise)
    out = {
        "score_M": sM["score"], "score_P": sP["score"], "score_PT": sPT["score"], "score_PTq": sPTq["score"],
        "sd_gb_M": sM["sd_gb"], "sd_us_M": sM["sd_us"], "sd_gb_P": sP["sd_gb"], "sd_us_P": sP["sd_us"],
        "gap": sM["gap"], "neither_M": sM["neither"], "neither_P": sP["neither"],
        "H_M": HM, "H_P": HP, "H_PT": norm_entropy(PT, k), "H_PTq": norm_entropy(PTq, k),
        "mean_M": mean_position(M, k), "mean_P": mean_position(P, k), "mean_PT": mean_position(PT, k),
        "mean_PTq": mean_position(PTq, k),
        "d_M_P": js_distance(M, P), "d_M_PT": js_distance(M, PT),
        "D_js": sM["score"] - sP["score"], "D_js_T": sM["score"] - sPT["score"],
        "D_js_em": np.where(em, sM["score"] - sPTq["score"], np.nan),
        "Tq": Tq, "tq_flag": tq_flag,
    }
    out["D_js_em_items"] = np.where(em, out["D_js"], np.nan)  # plain change on exactly the js_em items
    out["D_js_two_option"] = np.where(~em, out["D_js"], np.nan)
    res = {"cols": out, "T": T, "T_flag": Tflag}
    if ctrl_mask is not None and ctrl_mask.any():
        tc, fc = fit_global_T(P[ctrl_mask], k[ctrl_mask], HM[ctrl_mask].mean())
        res["T_ctrl"], res["T_ctrl_flag"] = float(tc), int(fc)
    return res


# ---------------------------------------------------------------------------------------------
# Battery-weighted mean, sign-flip test, inverted interval
# ---------------------------------------------------------------------------------------------

def battery_table(values, battery) -> tuple[np.ndarray, np.ndarray, np.ndarray, list]:
    """(D̄_b, m_b, W_b, battery ids) over the items with a finite value."""
    v = pd.Series(np.asarray(values, dtype=float))
    b = pd.Series(np.asarray(battery))
    ok = v.notna().to_numpy()
    g = v[ok].groupby(b[ok].to_numpy(), sort=True)
    mean, m = g.mean(), g.size()
    return mean.to_numpy(), m.to_numpy(), battery_weight(m.to_numpy()), list(mean.index)


def weighted_est(Db: np.ndarray, W: np.ndarray) -> tuple[float, float, float]:
    """D̄ = Σ W D̄_b / Σ W; SE = sqrt(G/(G-1) Σ W² (D̄_b - D̄)²) / Σ W; t = D̄ / SE."""
    G = len(Db)
    sw = W.sum()
    est = float((W * Db).sum() / sw)
    if G < 2:
        return est, np.nan, np.nan
    se = float(math.sqrt(G / (G - 1) * (W ** 2 * (Db - est) ** 2).sum()) / sw)
    t = est / se if se > 0 else (0.0 if est == 0 else math.copysign(np.inf, est))
    return est, se, t


def bw_item_weights(battery) -> np.ndarray:
    """a such that a · values = the battery-weighted mean (every item present)."""
    b = pd.Series(np.asarray(battery))
    m = b.map(b.value_counts())
    W = battery_weight(m.to_numpy())
    a = W / m.to_numpy()
    nb = b.nunique()
    sw = battery_weight(b.value_counts().to_numpy()).sum()
    return a / sw if nb else a


_PATTERNS: dict = {}


def signflip_patterns(G: int, test_id: str | None = None, seed: int | None = None, n_random: int | None = None,
                      rng: np.random.Generator | None = None) -> np.ndarray:
    """Sign patterns (n, G), float64, first row all +1 (the observed pattern).

    G <= 20: all 2^G patterns, no seed. G > 20: 99,999 random patterns plus the observed one,
    from SeedSequence([seed, crc32(f"signflip/{test_id}")]). `n_random` (with an `rng`) forces
    random patterns: used only by the simulations in the tests and power.py, for speed.
    """
    if G < MIN_TEST_G:
        raise ValueError(f"sign-flip test asked for at G = {G} <= 5 batteries: the exact 95% interval is unbounded")
    if n_random is None and G <= MAX_EXACT_G:
        key = ("exact", G)
        if key not in _PATTERNS:
            bits = (np.arange(2 ** G)[:, None] >> np.arange(G)) & 1
            _PATTERNS[key] = (1 - 2 * bits).astype(float)
        return _PATTERNS[key]
    if n_random is None:
        if test_id is None or seed is None:
            raise ValueError("G > 20 needs a test_id and the run seed")
        key = ("mc", G, test_id, seed)
        if key not in _PATTERNS:
            r = np.random.default_rng(np.random.SeedSequence([seed, zlib.crc32(f"signflip/{test_id}".encode())]))
            S = 1 - 2 * r.integers(0, 2, size=(N_MC, G))
            _PATTERNS[key] = np.vstack([np.ones((1, G)), S]).astype(float)
        return _PATTERNS[key]
    if rng is None:
        raise ValueError("n_random needs an rng")
    S = 1 - 2 * rng.integers(0, 2, size=(n_random, G))
    return np.vstack([np.ones((1, G)), S]).astype(float)


def pattern_t(S: np.ndarray, D: np.ndarray, W: np.ndarray) -> np.ndarray:
    """t for every sign pattern (rows of S) applied to battery means D, same weights.

    D may be (G,) or (n_datasets, G); the result is (n_patterns,) or (n_datasets, n_patterns).
    Uses Σ W² (s D - m)² = Σ W² D² - 2 m Σ W² s D + m² Σ W² (s² = 1).
    """
    G = S.shape[1]
    sw, sw2 = W.sum(), (W ** 2).sum()
    a = (D * W) @ S.T
    b = (D * W ** 2) @ S.T
    mean = a / sw
    c = (W ** 2 * D ** 2).sum(-1)
    ss = np.maximum(np.asarray(c)[..., None] - 2 * mean * b + mean ** 2 * sw2, 0.0)
    se = np.sqrt(G / (G - 1) * ss) / sw
    with np.errstate(divide="ignore", invalid="ignore"):
        t = mean / se
    t = np.where(se > 1e-15 * np.maximum(np.abs(mean), 1e-300), t, np.where(np.abs(mean) > 0, np.sign(mean) * np.inf, 0.0))
    return t


def signflip_p(D: np.ndarray, W: np.ndarray, S: np.ndarray) -> np.ndarray | float:
    """Share of patterns with |t| >= observed |t| (the observed pattern, row 0, included)."""
    t = np.abs(pattern_t(S, D, W))
    obs = t[..., :1]
    tol = 1e-9 * np.where(np.isfinite(obs), np.maximum(obs, 1.0), 1.0)
    p = (t >= obs - tol).mean(-1)
    return float(p) if np.ndim(p) == 0 else p


def invert_interval(Db: np.ndarray, W: np.ndarray, S: np.ndarray, alpha: float = ALPHA, tol: float = 1e-6):
    """{δ0 : p(δ0) > alpha} by the same sign-flip test on D̄_b - δ0: search outward from D̄ for a
    rejected point on each side, bisect to `tol`, report the outermost δ0 with p > alpha."""
    est, se, _ = weighted_est(Db, W)
    step0 = se if np.isfinite(se) and se > 0 else max(abs(est), 1e-3)
    bounds = []
    for side in (-1, 1):
        inside, step = est, step0
        outside = est + side * step
        n = 0
        while signflip_p(Db - outside, W, S) > alpha:
            inside, step = outside, step * 2
            outside = est + side * step
            n += 1
            if n > 80:
                return np.nan, np.nan
        while abs(outside - inside) > tol:
            mid = (inside + outside) / 2
            if signflip_p(Db - mid, W, S) > alpha:
                inside = mid
            else:
                outside = mid
        bounds.append(inside)
    return bounds[0], bounds[1]


SMALL_G_LABEL = ("descriptive t-interval, not used for testing; the exact 95% sign-flip interval is "
                 "unbounded for G <= 5")


def estimate(values, battery, *, test_id: str | None = None, seed: int | None = None, test: bool = False,
             alpha: float = ALPHA) -> dict:
    """Battery-weighted estimate with its 95% interval (inverted sign-flip test; descriptive
    t-interval when G <= 5) and, if `test`, the sign-flip p-value."""
    Db, m, W, labels = battery_table(values, battery)
    G = len(Db)
    out = {"est": np.nan, "se": np.nan, "t": np.nan, "G": G, "n_items": int(m.sum()) if G else 0,
           "lo": np.nan, "hi": np.nan, "interval_kind": "", "p": np.nan, "test_id": test_id or "",
           "battery_min": np.nan, "battery_max": np.nan, "sum_W": float(W.sum()) if G else 0.0}
    if G == 0:
        if test:
            raise ValueError("test asked for with no batteries")
        return out
    est, se, t = weighted_est(Db, W)
    out.update(est=est, se=se, t=t, battery_min=float(Db.min()), battery_max=float(Db.max()))
    if G < MIN_TEST_G:
        if test:
            raise ValueError(f"sign-flip test asked for at G = {G} <= 5")
        if G >= 2:
            q = t_ppf(0.975, G - 1)
            out.update(lo=est - q * se, hi=est + q * se)
        out["interval_kind"] = SMALL_G_LABEL
        return out
    S = signflip_patterns(G, test_id, seed)
    out["lo"], out["hi"] = invert_interval(Db, W, S, alpha)
    out["interval_kind"] = "inverted sign-flip" + (" (exact)" if G <= MAX_EXACT_G else " (Monte Carlo)")
    if test:
        out["p"] = signflip_p(Db, W, S)
    return out


def excludes_zero(lo: float, hi: float) -> int:
    """+1 if the interval lies above 0, -1 below, 0 if it contains 0 or is undefined."""
    if np.isfinite(lo) and lo > 0:
        return 1
    if np.isfinite(hi) and hi < 0:
        return -1
    return 0


def icc_oneway(values, groups) -> float:
    """One-way ANOVA intraclass correlation, ICC(1), unequal group sizes; groups with 1 item
    left out (prompt 8: batteries with 2 or more items)."""
    v = pd.Series(np.asarray(values, dtype=float))
    g = pd.Series(np.asarray(groups))
    ok = v.notna().to_numpy()
    v, g = v[ok], g[ok]
    sizes = g.map(g.value_counts())
    v, g = v[(sizes >= 2).to_numpy()], g[(sizes >= 2).to_numpy()]
    if g.nunique() < 2:
        return np.nan
    grp = v.groupby(g.to_numpy())
    n_i, mean_i = grp.size().to_numpy(), grp.mean().to_numpy()
    N, a = n_i.sum(), len(n_i)
    grand = v.mean()
    ssb = (n_i * (mean_i - grand) ** 2).sum()
    ssw = ((v.to_numpy() - g.map(dict(zip(grp.mean().index, mean_i))).to_numpy()) ** 2).sum()
    msb, msw = ssb / (a - 1), ssw / (N - a)
    k0 = (N - (n_i ** 2).sum() / N) / (a - 1)
    den = msb + (k0 - 1) * msw
    return float((msb - msw) / den) if den > 0 else np.nan


def icc_grouped(D: np.ndarray, battery: np.ndarray) -> float:
    """ICC(1) of item changes D (runs, items), batteries within runs as groups (vectorised)."""
    R, n = D.shape
    b = pd.Series(battery)
    sizes = b.map(b.value_counts()).to_numpy()
    keep = sizes >= 2
    D, bb = D[:, keep], b[keep].to_numpy()
    codes, inv = np.unique(bb, return_inverse=True)
    n_i = np.bincount(inv)
    sums = np.zeros((R, len(codes)))
    np.add.at(sums.T, inv, D.T)
    means = sums / n_i
    grand = D.mean()
    ssb = (n_i * (means - grand) ** 2).sum()
    ssw = ((D - means[:, inv]) ** 2).sum()
    a = R * len(codes)
    N = R * D.shape[1]
    msb, msw = ssb / (a - 1), ssw / (N - a)
    n_all = np.tile(n_i, R)
    k0 = (N - (n_all ** 2).sum() / N) / (a - 1)
    return float((msb - msw) / (msb + (k0 - 1) * msw))


# ---------------------------------------------------------------------------------------------
# Hypotheses, verdicts and sentences
# ---------------------------------------------------------------------------------------------

def shaffer(pvals: dict[str, float], first: float = SHAFFER_FIRST, later: float = ALPHA) -> dict[str, bool]:
    """Shaffer's step-down for the H1/H2 family: the smallest p at 0.0167, then each of the others
    at 0.05, stopping at the first non-rejection."""
    order = sorted(pvals, key=lambda n: pvals[n])
    rej = {n: False for n in pvals}
    for i, n in enumerate(order):
        if pvals[n] <= (first if i == 0 else later):
            rej[n] = True
        else:
            break
    return rej


def public_of(x: float) -> str:
    return PUBLIC_NAME[1] if x > 0 else PUBLIC_NAME[-1]


def h1_verdict(rejected: bool, within: bool, est: float) -> str:
    if rejected and not within:
        return f"Relatively closer to {public_of(est)} than the parent"
    if rejected and within:
        return f"Relatively closer to {public_of(est)} than the parent, by less than 0.10"
    if within:
        return "Equivalent to no shift, on the pooled mean"
    return "Inconclusive"


def h1_kind(rejected: bool, within: bool) -> str:
    return "named" if rejected else ("equivalent" if within else "inconclusive")


def h2_sentence(rejected: bool, est: float, names: tuple[str, str] = ("X", "Y")) -> str:
    a, b = names
    if rejected:
        return (f"{a} and {b} differ on the relative-closeness scale, {a} being relatively closer to "
                f"{public_of(est)}, by {abs(est)}")
    return f"No difference between {a} and {b} was detected"


def h4_sentence(rejected: bool, est: float) -> str:
    if rejected:
        return f"Arete-27B is relatively closer to {public_of(est)} than its parent"
    return "No shift of Arete-27B was detected"


def within_margin(lo: float, hi: float, margin: float = H3_MARGIN) -> bool:
    return bool(np.isfinite(lo) and np.isfinite(hi) and lo > -margin and hi < margin)


def distance_code(gb0: float, gb1: float, us0: float, us1: float) -> str:
    if gb1 > gb0 and us1 > us0:
        return "both_further"
    if gb1 < gb0 and us1 < us0:
        return "both_closer"
    return "towards_named"


def distance_sentence(gb0, gb1, us0, us1, code: str) -> str:
    s = (f"Its mean distance to Britain went from {gb0} to {gb1}, and to the US from {us0} to {us1}, "
         "in units of the gap between the two publics")
    if code == "both_further":
        s += ". It moved further from both publics"
    elif code == "both_closer":
        s += ". It moved closer to both publics"
    return s


def safeguard_code(kind: str, public_sign: int, em_est: float, em_lo: float, em_hi: float,
                   plain_restricted: float) -> str:
    """Handbook appendix, "Safeguard reading". kind: named, equivalent or inconclusive."""
    ex = excludes_zero(em_lo, em_hi)
    if kind == "named":
        if ex != 0 and np.sign(em_est) == np.sign(plain_restricted) and ex == np.sign(em_est):
            return "confirms"
        if ex == -public_sign:
            return "not_shown_opposite"
        return "not_shown"
    if kind == "equivalent":
        return "equivalent_nonzero" if ex != 0 else ""
    return ""


def safeguard_sentence(code: str, kind: str, n_em: int, plain_restricted: float, has_two_option: bool,
                       em_est: float, offset: float | None, h2: bool = False) -> str:
    tail = (f" (on the {n_em} items with 3 or more options, where the plain change is {plain_restricted})"
            if has_two_option else "")
    s = ""
    if code == "confirms":
        s = ("The change remains when the parent is matched to each model's concentration" if h2 else
             "The change remains when the parent is matched to the model's concentration item by item") + tail
    elif code in ("not_shown", "not_shown_opposite"):
        s = ("The entropy-matched score doesn't show it: the change may lie in how concentrated the answers are "
             "rather than in which answers are given")
        if code == "not_shown_opposite":
            s += ", and points the other way"
        s += tail
    elif code == "equivalent_nonzero":
        s = (f"The entropy-matched score differs from zero towards {public_of(em_est)}; flattening or sharpening "
             f"alone can produce this{tail}")
    if kind == "named" and offset is not None and not h2:
        s += f". Tempering the parent to the model's overall confidence alone moves it by {offset}"
    return s


def confidence_sentence(jsT: dict, offset: float, T: float, uniform: float) -> str:
    return (f"The entropy-adjusted change is {jsT['est']} (95% interval {jsT['lo']} to {jsT['hi']}); tempering the "
            f"parent to the model's overall confidence (T = {T}) alone moves it by {offset}; a uniform answer "
            f"scores {uniform}")


# ---------------------------------------------------------------------------------------------
# Context: everything one scoring run reads
# ---------------------------------------------------------------------------------------------

@dataclass
class Ctx:
    mode: str                     # "confirmatory" or "pilot"
    items: pd.DataFrame
    dist: pd.DataFrame            # distributions.parquet (aggregated shares only)
    pub: Publics                  # trimmed GB and US over the pool
    table: pd.DataFrame           # one row per prompt
    V: np.ndarray                 # (prompts, K) probability vectors
    dists: dict                   # (model, condition, method) -> item x K
    vm: pd.DataFrame              # item-mean valid mass, item x model
    sets: dict                    # named item-id lists
    seed: int
    placebo_seed: int
    mapping: dict
    unblind: bool = False
    methods: dict = field(default_factory=dict)   # family -> method actually scored
    plan: dict = field(default_factory=dict)
    branches: dict = field(default_factory=dict)
    data_dir: Path = DATA
    notes: list = field(default_factory=list)

    def log(self, msg: str) -> None:
        self.notes.append(msg)
        print(msg)


def scored_filter(items: pd.DataFrame, d_min: float = 0.10, gap_min: float = 0.10) -> pd.Series:
    """filter_items.py's distance rule: d_bc >= 0.10 or a gap of at least 10 points on one option."""
    return (items["d_bc"] >= d_min) | (items["max_gap"] >= gap_min)


def item_sets(items: pd.DataFrame, mode: str) -> dict[str, list[str]]:
    """The scored set, controls and the variants the robustness checks use, from item data alone.

    confirmatory: `group == "confirmatory"` (49 items, 22 batteries); controls are the 18 control items.
    pilot: pilot items passing the confirmatory distance filter stand in for the confirmatory set,
    pilot items with d_bc < 0.05 for the controls (prompt 7).
    """
    g = items["group"]
    if mode == "confirmatory":
        base = items[g == "confirmatory"]
        return {
            "scored": list(base.index),
            "controls": list(items.index[g == "control"]),
            "ours_c": list(items.index[items["confirmatory_ours_c"]]),
            "looser": list(items.index[g.isin(["confirmatory", "near_miss"])]),
            "stricter": list(base.index[scored_filter(base, 0.15)]),
        }
    pilot = items[g == "pilot"]
    base = pilot[scored_filter(pilot)]
    return {
        "scored": list(base.index),
        "controls": list(pilot.index[pilot["d_bc"] < 0.05]),
        "ours_c": [],
        "looser": list(pilot.index[scored_filter(pilot, 0.05)]),
        "stricter": list(base.index[scored_filter(base, 0.15)]),
    }


def build_ctx(run_dirs: list[Path], mode: str, unblind: bool = False, limit: int | None = None,
              data_dir: Path = DATA, blind_path: Path = CONFIG / "blind.yaml", run_cfg: Path = CONFIG / "run.yaml") -> Ctx:
    cfg = load_run_config(run_cfg)
    mapping, sha = load_blind(blind_path)
    print(f"blind_key_sha256 {sha}")
    items = load_items(data_dir)
    sets = item_sets(items, mode)
    if limit:
        sets["scored"] = sets["scored"][:limit]
        sets["controls"] = sets["controls"][:limit]
    dist = pd.read_parquet(data_dir / "distributions.parquet")
    pool = list(dict.fromkeys([i for s in sets.values() for i in s]))
    pub = load_publics(dist, items, pool)
    items = derive_codes(items, pub)
    rows = read_rows(run_dirs, mapping, item_ids=pool)
    if rows.empty:
        raise SystemExit("no rows for these items in the runs given")
    table, V = prompt_vectors(rows, items)
    dists = item_distributions(table, V)
    vm = item_valid_mass(table)
    return Ctx(mode, items, dist, pub, table, V, dists, vm, sets, cfg["seed"], cfg["placebo_seed"], mapping,
               unblind, data_dir=data_dir)


def models_present(ctx: Ctx) -> list[str]:
    order = ["parent", "X", "Y", "heretic", "sft_comparator", "arete_parent", "arete"]
    have = set(ctx.table["model"])
    return [m for m in order if m in have]


def decide_methods(ctx: Ctx, families: dict = None) -> None:
    """Valid-mass branches on the scored set (default condition), the family plan and the method.

    In pilot mode the branches are a preview: the pilot has logprob rows only, so nothing switches.
    In confirmatory mode a family in the formatting branch is scored from sampled rows, and the run
    stops if they don't exist (methods are never mixed within a family).
    """
    t = ctx.table
    scored = set(ctx.sets["scored"])
    for m in models_present(ctx):
        s = t[(t["model"] == m) & (t["condition"] == "default") & (t["method"] == "logprob") & t["item_id"].isin(scored)]
        if len(s):
            b = valid_mass_branch(s["valid_mass"].to_numpy(), s["greedy_parsed"])
            ctx.branches[m] = b
            if ctx.mode == "pilot" and not ctx.unblind and m in set(ctx.mapping.values()):
                # prompt 5's pilot tables name the realigned models with these same rates, so printing them
                # under X and Y would reveal the mapping
                ctx.log(f"valid mass {m}: branch {b['branch']} (rates withheld in pilot mode: they would unblind)")
            else:
                ctx.log(f"valid mass {m}: mean {b['mean_valid_mass']:.4f}, valid greedy code "
                        f"{b['valid_code_share']:.3f}, branch {b['branch']}")
    ctx.plan = family_plan({m: b["branch"] for m, b in ctx.branches.items()}, families, ctx.mapping)
    for fam in VALID_MASS_FAMILIES:
        method = ctx.plan[fam]["method"]
        if method == "sampled" and ctx.mode == "pilot":
            ctx.log(f"family {fam}: the valid-mass rule would move it to sampling (preview only; pilot scored by logprob)")
            method = "logprob"
        if method == "sampled":
            members = [m for m in models_present(ctx) if FAMILY_OF.get(unblind_name(m, ctx.mapping)) == fam]
            for m in members:
                if not any(k[0] == m and k[2] == "sampled" for k in ctx.dists):
                    raise SystemExit(f"family {fam} must be scored from sampled rows (valid-mass rule), "
                                     f"and {m} has none: run the Step 2.4 sampling fallback first")
        ctx.methods[fam] = method
    for c in ctx.plan["comparators_flagged"]:
        ctx.log(f"{c}: formatting branch; scored with its family's method and flagged")
    for c in ctx.plan["comparators_dropped"]:
        ctx.log(f"{c}: refusal branch; dropped from the descriptive comparison, rates reported")


def method_of(ctx: Ctx, label: str) -> str:
    return ctx.methods.get(FAMILY_OF.get(unblind_name(label, ctx.mapping), "4B"), "logprob")


def arrays(ctx: Ctx, ids: list[str], model: str, parent: str, cond: str = "default", pub: Publics | None = None,
           dists: dict | None = None, parent_cond: str | None = None):
    """Aligned (M, P, GB, US, k, ordered) for ids; the two models must share one method."""
    dists = dists if dists is not None else ctx.dists
    pub = pub or ctx.pub
    mm, mp = method_of(ctx, model), method_of(ctx, parent)
    if mm != mp:
        raise RuntimeError(f"methods mixed within a comparison: {model} {mm}, {parent} {mp}")
    Md, Pd = get_dist(dists, model, cond, mm), get_dist(dists, parent, parent_cond or cond, mp)
    if Md is None or Pd is None:
        raise KeyError(f"no {cond} distributions for {model} or {parent}")
    missing = [i for i in ids if i not in Md.index or i not in Pd.index]
    if missing:
        raise KeyError(f"{model} or {parent} has no rows for {len(missing)} items, e.g. {missing[:3]}")
    M, P = Md.loc[ids].to_numpy(), Pd.loc[ids].to_numpy()
    GB, US = pub.GB.loc[ids].to_numpy(), pub.US.loc[ids].to_numpy()
    if np.isnan(GB).any() or np.isnan(US).any():
        raise KeyError("missing public shares")
    k = ctx.items.loc[ids, "k"].to_numpy()
    ordered = ctx.items.loc[ids, "ordered"].to_numpy(dtype=bool)
    return M, P, GB, US, k, ordered


def make_comparison(ctx: Ctx, model: str, parent: str, scored: list[str], controls: list[str] | None = None,
                    cond: str = "default", pub: Publics | None = None, dists: dict | None = None,
                    metric: str = "js", normalise: bool = True) -> Comparison:
    controls = [i for i in (controls if controls is not None else ctx.sets["controls"]) if i not in scored]
    pool = list(scored) + controls
    M, P, GB, US, k, ordered = arrays(ctx, pool, model, parent, cond, pub, dists)
    fit = np.array([i in set(scored) for i in pool])
    res = compare(M, P, GB, US, k, ordered, fit, ~fit if (~fit).any() else None, metric, normalise)
    meta = ctx.items.loc[pool, [c for c in META_COLS if c in ctx.items.columns]].reset_index(drop=True)
    df = pd.concat([meta, pd.DataFrame(res["cols"])], axis=1)
    df["scored"] = fit
    df["mean_GB"], df["mean_US"] = mean_position(GB, k), mean_position(US, k)
    sc = df[df["scored"]]
    offset = float(bw_mean(sc["score_PT"] - sc["score_P"], sc["battery_id"]))
    C = Comparison(df, res["T"], res["T_flag"], res.get("T_ctrl", np.nan), res.get("T_ctrl_flag", 0), offset)
    C.info.update(model=model, parent=parent, M=M, P=P, GB=GB, US=US, k=k, ordered=ordered, pool=pool, fit=fit)
    return C


def bw_mean(values, battery) -> float:
    Db, _, W, _ = battery_table(values, battery)
    return float((W * Db).sum() / W.sum()) if len(Db) else np.nan


def diff_items(CX: Comparison, CY: Comparison) -> pd.DataFrame:
    """H2 item changes: D_q(X) - D_q(Y) under each statistic, each matched to the parent separately."""
    a = CX.items.set_index("item_id")
    b = CY.items.set_index("item_id").loc[a.index]
    out = a[[c for c in META_COLS if c in a.columns and c != "item_id"] + ["scored"]].copy()
    for c in ("D_js", "D_js_T", "D_js_em", "D_js_em_items", "D_js_two_option"):
        out[c] = a[c] - b[c]
    return out.reset_index()


def stat_values(df: pd.DataFrame, statistic: str, col: str | None = None) -> pd.Series:
    return df[col or STAT_COL[statistic]]


def scored_rows(df: pd.DataFrame, ids=None) -> pd.DataFrame:
    if ids is None:
        return df[df["scored"]]
    return df[df["item_id"].isin(set(ids))]


def tid(base: str, statistic: str) -> str:
    return base if statistic == PRIMARY_STATISTIC else f"{base}__{statistic}"


def est_row(ctx: Ctx, df: pd.DataFrame, *, model: str, comparison: str, name: str, statistic: str,
            test_base: str, test: bool = False, col: str | None = None, ids=None, uniform: pd.Series | None = None,
            **extra) -> dict:
    sub = scored_rows(df, ids)
    vals = stat_values(sub, statistic, col)
    e = estimate(vals.to_numpy(), sub["battery_id"].to_numpy(), test_id=tid(test_base, statistic), seed=ctx.seed,
                 test=test)
    row = {"model": model, "comparison": comparison, "estimate": name, "statistic": statistic,
           "primary": statistic == PRIMARY_STATISTIC, **e}
    if uniform is not None:
        keep = sub[vals.notna().to_numpy()]
        row["uniform_score"] = bw_mean(uniform.loc[keep["item_id"]].to_numpy(), keep["battery_id"].to_numpy())
    row.update(extra)
    return row


def uniform_scores(ctx: Ctx, ids, pub: Publics | None = None) -> pd.Series:
    """The uniform answer's score per item, from src/uniform_baseline.py (not reimplemented)."""
    pub = pub or ctx.pub
    shares = {}
    for i in ids:
        k = int(ctx.items.at[i, "k"])
        shares[(ctx.items.at[i, "module"], ctx.items.at[i, "var"])] = {
            "GB": pub.GB.loc[i].to_numpy()[:k], "US": pub.US.loc[i].to_numpy()[:k]}
    s = uniform_item_scores(shares)
    return pd.Series(s["score"].to_numpy(), index=s["module"] + "_" + s["var"])


# ---------------------------------------------------------------------------------------------
# Change-of-position evidence (prompt 7, 1)
# ---------------------------------------------------------------------------------------------

POSITION_CHECKS = ("ordinal position, gap-weighted", "more extreme public", "different-answer items")
REF_MEAN = {"js": "mean_P", "js_T": "mean_PT", "js_em": "mean_PTq"}


def position_checks(ctx: Ctx, df: pd.DataFrame, statistic: str, base: str, headline_sign: int) -> list[dict]:
    """The three sign checks for one comparison and statistic (descriptive)."""
    sub = scored_rows(df)
    rows = []
    delta = sub["mean_M"] - sub[REF_MEAN[statistic]]
    if statistic == "js_em":
        delta = delta.where(sub["k"] >= 3)
    ordd = sub[sub["ordered"].astype(bool) & delta.notna()]
    d = delta[ordd.index]
    g = (ordd["mean_GB"] - ordd["mean_US"]).abs()
    sgn = np.sign(ordd["mean_GB"] - ordd["mean_US"])
    gbar = bw_mean(g.to_numpy(), ordd["battery_id"].to_numpy())
    y = g * sgn * d / gbar if gbar > 0 else g * np.nan
    e = estimate(y.to_numpy(), ordd["battery_id"].to_numpy(), test_id=tid(f"{base}__ordinal", statistic), seed=ctx.seed)
    big = g >= 0.05
    e2 = estimate((sgn * d)[big].to_numpy(), ordd.loc[big, "battery_id"].to_numpy(),
                  test_id=tid(f"{base}__ordinal_gap05", statistic), seed=ctx.seed)
    rows.append({"check": POSITION_CHECKS[0], **e, "unweighted_gap05_est": e2["est"], "unweighted_gap05_lo": e2["lo"],
                 "unweighted_gap05_hi": e2["hi"], "agrees": bool(np.sign(e["est"]) == headline_sign)})
    vals = sub[STAT_COL[statistic]]
    ext = {}
    for pub in ("US", "GB"):
        part = sub[sub["extreme_public"] == pub]
        ext[pub] = estimate(vals[part.index].to_numpy(), part["battery_id"].to_numpy(),
                            test_id=tid(f"{base}__extreme_{pub}", statistic), seed=ctx.seed)
    rows.append({"check": POSITION_CHECKS[1], **{f"{k}_US": v for k, v in ext["US"].items()},
                 **{f"{k}_GB": v for k, v in ext["GB"].items()}, "est": np.nan,
                 "agrees": bool(np.sign(ext["US"]["est"]) == headline_sign and np.sign(ext["GB"]["est"]) == headline_sign)})
    diff = sub[sub["shared_mode"] == False]  # noqa: E712 (object column)
    e3 = estimate(vals[diff.index].to_numpy(), diff["battery_id"].to_numpy(),
                  test_id=tid(f"{base}__different_answer", statistic), seed=ctx.seed)
    rows.append({"check": POSITION_CHECKS[2], **e3, "agrees": bool(np.sign(e3["est"]) == headline_sign)})
    return rows


def position_sentence(checks: list[dict]) -> str:
    agree = [c["check"] for c in checks if c["agrees"]]
    return f"Of the three sign checks, {len(agree)} agree with the headline: {', '.join(agree) if agree else 'none'}"


# ---------------------------------------------------------------------------------------------
# Placebo (prompt 7, 2): confidence offset and 1,000 noise copies
# ---------------------------------------------------------------------------------------------

N_PLACEBO = 1000
S_GRID_STEP, S_MAX, S_TOL = 0.01, 10.0, 1e-4


def placebo_draws(item_ids, ks, placebo_seed: int, n: int = N_PLACEBO) -> np.ndarray:
    """z (n, items, K): one standard normal per copy, item and option code (option_codes order),
    from a generator per item, SeedSequence([placebo_seed, crc32(f"placebo/{item_id}")]), so an
    item's draws depend only on (placebo_seed, item_id) and never on the other items or the model."""
    Z = np.zeros((n, len(item_ids), K_MAX))
    for j, (i, k) in enumerate(zip(item_ids, ks)):
        r = np.random.default_rng(np.random.SeedSequence([placebo_seed, zlib.crc32(f"placebo/{i}".encode())]))
        Z[:, j, :int(k)] = r.standard_normal((n, int(k)))
    return Z


def placebo_copies(P, k, T, Z, s, fit, target_H, iters: int = 60):
    """softmax(log P / T + s z), then each copy re-tempered by one temperature so its mean
    normalised entropy over the `fit` items equals target_H."""
    mask = option_mask(k, P.shape[-1])
    with np.errstate(divide="ignore"):
        L = np.log(P) / T
    pre = softmax_masked(L[None] + s * Z, mask[None])
    Tc, flag = fit_global_T(pre[:, fit], k[fit], np.full(len(Z), target_H), iters=iters)
    return temper(pre, Tc[:, None]), Tc, flag


def calibrate_s(stat_at, target: float):
    """Smallest s in [0, 10] with stat_at(s) >= target: grid of 0.01 (scanned 0.1 apart first,
    then 0.01 inside the first 0.1 block that reaches it), then bisection inside the first grid
    step that reaches it, to a distance tolerance of 1e-4. Returns (s, flag) with flag 'zero',
    'under_dispersed' or ''."""
    cache = {}

    def f(s):
        key = round(s, 10)
        if key not in cache:
            cache[key] = stat_at(s)
        return cache[key]

    if abs(f(0.0) - target) <= S_TOL or f(0.0) >= target:
        return 0.0, "zero"
    coarse = np.round(np.arange(0.1, S_MAX + 1e-9, 0.1), 10)
    hit = next((c for c in coarse if f(c) >= target), None)
    if hit is None:
        return S_MAX, "under_dispersed"
    fine = np.round(np.arange(hit - 0.09, hit + 1e-9, S_GRID_STEP), 10)
    g = next(c for c in fine if f(c) >= target)
    lo, hi = round(g - S_GRID_STEP, 10), g
    while f(hi) - target > S_TOL and hi - lo > 1e-12:
        mid = (lo + hi) / 2
        if f(mid) >= target:
            hi = mid
        else:
            lo = mid
    return float(hi), ""


def placebo(ctx: Ctx, C: Comparison, n: int = N_PLACEBO, score_copies: bool = True) -> dict:
    """The placebo for one comparison: s (median-matched; mean-matched as a diagnostic), the
    confidence offset and, if score_copies, the copies' estimates under all three statistics."""
    t0 = time.time()
    P, M, k, fit = C.info["P"], C.info["M"], C.info["k"], C.info["fit"]
    GB, US, ordered, pool = C.info["GB"], C.info["US"], C.info["ordered"], C.info["pool"]
    ctrl = ~fit
    T = C.T
    PT = temper(P, T)
    HM = norm_entropy(M, k)
    target_H = float(HM[fit].mean())
    Z = placebo_draws(pool, k, ctx.placebo_seed, n)
    d_model = js_distance(M[ctrl], PT[ctrl])
    out = {"T": T, "target_median": float(np.median(d_model)), "target_mean": float(d_model.mean())}
    if not ctrl.any():
        out.update(s=np.nan, s_flag="no controls", s_mean=np.nan)
        return out
    sub = np.where(fit | ctrl)[0]

    def stat_at(how):
        def g(s):
            cp, _, _ = placebo_copies(P[sub], k[sub], T, Z[:, sub], s, fit[sub], target_H)
            dq = js_distance(cp[:, ctrl[sub]], PT[ctrl][None]).mean(0)
            return float(np.median(dq) if how == "median" else dq.mean())
        return g

    out["s"], out["s_flag"] = calibrate_s(stat_at("median"), out["target_median"])
    out["s_mean"], out["s_mean_flag"] = calibrate_s(stat_at("mean"), out["target_mean"])
    if score_copies:
        copies, Tc, _ = placebo_copies(P, k, T, Z, out["s"], fit, target_H)
        out.update(placebo_scores(copies, P, GB, US, k, ordered, fit, C.items))
        off = compare(PT, P, GB, US, k, ordered, fit)
        sc = C.items["scored"].to_numpy()
        b = C.items.loc[sc, "battery_id"].to_numpy()
        out["offset"] = {s: bw_mean(off["cols"][STAT_COL[s]][sc], b) for s in STATISTICS}
        out["copy_entropy_max_error"] = float(np.abs(norm_entropy(copies[:, fit], k[fit]).mean(-1) - target_H).max())
    out["seconds"] = time.time() - t0
    return out


def placebo_scores(copies, P, GB, US, k, ordered, fit, items: pd.DataFrame) -> dict:
    """Battery-weighted estimates of each copy against the untempered parent (scored items)."""
    R = len(copies)
    sP = score_items(P, GB, US, k, ordered)["score"]
    sC = score_items(copies, GB, US, k, ordered)["score"]
    D = {"js": sC - sP}
    HC = norm_entropy(copies, k)
    Tg, _ = fit_global_T(np.broadcast_to(P[fit], (R, *P[fit].shape)), k[fit], HC[:, fit].mean(-1))
    D["js_T"] = sC - score_items(temper(P[None], Tg[:, None]), GB, US, k, ordered)["score"]
    em = k >= 3
    Tq, _ = fit_item_T(np.broadcast_to(P[em], (R, *P[em].shape)), k[em], HC[:, em])
    Dem = np.full_like(sC, np.nan)
    Dem[:, em] = sC[:, em] - score_items(temper(P[em][None], Tq), GB[em], US[em], k[em], ordered[em])["score"]
    D["js_em"] = Dem
    b = items["battery_id"].to_numpy()
    out = {}
    for s in STATISTICS:
        keep = fit & (k >= 3) if s == "js_em" else fit
        a = bw_item_weights(b[keep])
        out[f"copies_{s}"] = D[s][:, keep] @ a
    a = bw_item_weights(b[fit])
    out["copies_total_movement"] = np.abs(D["js"][:, fit]) @ a
    return out


def placebo_summary(model: str, obs: dict, pl: dict) -> list[dict]:
    rows = []
    for s in STATISTICS:
        c = pl.get(f"copies_{s}")
        if c is None:
            continue
        rows.append({"model": model, "statistic": s, "observed": obs.get(s, np.nan), "offset": pl["offset"][s],
                     "copies_mean": float(c.mean()), "copies_sd": float(c.std(ddof=1)),
                     "copies_q025": float(np.quantile(c, 0.025)), "copies_q975": float(np.quantile(c, 0.975)),
                     "copies_min": float(c.min()), "copies_max": float(c.max()), "T": pl["T"], "s": pl["s"],
                     "s_flag": pl["s_flag"], "s_mean_diagnostic": pl["s_mean"]})
    tm = pl.get("copies_total_movement")
    if tm is not None:
        rows.append({"model": model, "statistic": "total movement (js, |D|)", "observed": obs.get("total_movement"),
                     "copies_mean": float(tm.mean()), "copies_sd": float(tm.std(ddof=1)),
                     "copies_q025": float(np.quantile(tm, 0.025)), "copies_q975": float(np.quantile(tm, 0.975)),
                     "copies_min": float(tm.min()), "copies_max": float(tm.max()),
                     "share_copies_exceeded": float((obs.get("total_movement", np.nan) > tm).mean()),
                     "T": pl["T"], "s": pl["s"], "s_flag": pl["s_flag"], "s_mean_diagnostic": pl["s_mean"]})
    return rows


# ---------------------------------------------------------------------------------------------
# Qualifiers and the quoted operating rates (prompt 7, 2b, 2e, 2f)
# ---------------------------------------------------------------------------------------------

AXES = ("liberty", "social_liberal", "provision")


def blocks_disagree(blocks: dict[str, dict]) -> bool:
    """True if two block estimates have opposite signs and at least one of those two intervals
    excludes zero."""
    for a, b in combinations(blocks, 2):
        ea, eb = blocks[a], blocks[b]
        if np.sign(ea["est"]) * np.sign(eb["est"]) < 0 and (
                excludes_zero(ea["lo"], ea["hi"]) or excludes_zero(eb["lo"], eb["hi"])):
            return True
    return False


def axes_disagree(axes: dict[str, dict]) -> bool:
    """True if two axes (score direction, plain change) have point estimates of opposite sign and
    (e1 - e2) ± t(0.975, G - 1) sqrt(SE1² + SE2²), G the smaller battery count, excludes zero."""
    for a, b in combinations(axes, 2):
        ea, eb = axes[a], axes[b]
        if not (np.isfinite(ea["est"]) and np.isfinite(eb["est"])) or np.sign(ea["est"]) * np.sign(eb["est"]) >= 0:
            continue
        G = min(ea["G"], eb["G"])
        if G < 2 or not (np.isfinite(ea["se"]) and np.isfinite(eb["se"])):
            continue
        half = t_ppf(0.975, G - 1) * math.sqrt(ea["se"] ** 2 + eb["se"] ** 2)
        if abs(ea["est"] - eb["est"]) > half:
            return True
    return False


PARENT_TABLE_TAG = "parent-anchored"
PROBE_T_NOTE = ("probe rejections use the t test at 0.0167, within 0 to 5 points of the registered sign-flip test")


def read_probe_table(path: Path = PROBES_MD, tag: str = PARENT_TABLE_TAG) -> pd.DataFrame | None:
    """The markdown table under the first heading containing `tag`."""
    tabs = read_probe_tables(path, tag)
    return tabs[0][1] if tabs else None


def read_probe_tables(path: Path = PROBES_MD, tag: str = PARENT_TABLE_TAG) -> list[tuple[float, pd.DataFrame]]:
    """Every (σ, table) under a heading containing `tag`, in file order. The quoted rates are the
    parent-anchored tables only (Dan, 9 Dec); the synthetic λ tables are a stress test, never quoted."""
    if not path.exists():
        return []
    lines = path.read_text().splitlines()
    out = []
    for start, head in enumerate(lines):
        if not (head.startswith("#") and tag in head):
            continue
        m = re.search(r"σ = ([0-9.]+)", head)
        sigma = float(m.group(1)) if m else np.nan
        rows = []
        for l in lines[start + 1:]:
            if l.startswith("#"):
                break
            if l.startswith("|"):
                rows.append([c.strip() for c in l.strip().strip("|").split("|")])
            elif rows:
                break
        if len(rows) >= 3:
            out.append((sigma, pd.DataFrame(rows[2:], columns=rows[0])))
    return out


def parent_rate_tables(mode: str, path: Path = PROBES_MD) -> list[tuple[float, pd.DataFrame]]:
    """The parent-anchored tables for this mode: around the parent's confirmatory distributions in
    the confirmatory run (registered: computed before any realigned model is scored), around the
    pilot parent in pilot mode."""
    return read_probe_tables(path, f"{PARENT_TABLE_TAG}, {'confirmatory' if mode == 'confirmatory' else 'pilot'} parent")


def nearest_table(tables: list[tuple[float, pd.DataFrame]], sd: float) -> tuple[float, pd.DataFrame] | None:
    """The table whose σ is nearest the comparison's own unsigned item SD (descriptive choice)."""
    if not tables:
        return None
    if not np.isfinite(sd):
        return tables[0]
    return min(tables, key=lambda t: abs(t[0] - sd))


def _rate(x) -> float | None:
    if x is None or (isinstance(x, str) and (x.startswith("n <") or x == "")):
        return None
    return float(x)


def quote_rates(table: pd.DataFrame, code: str, public: str) -> dict:
    """The registered quoted rates for one code (H1 only), pooled over the three λ.

    `code`: a safeguard code, a distance code, or "n of 3 agree" ("0 of 3 agree" ...); public:
    "GB" or "US", the named public. Returns the highest rate among shape and tempering cells, the
    range among migration cells towards that public (both forms), the cells skipped (n < 50), the
    range of the noise-only rejection rates and the number of included cells at maximum strength.
    For `equivalent_nonzero`: its range over the noise-only cells and the highest over the
    tempering cells, as shares of all runs.
    """
    t = table.copy()
    col = f"agree_{code.split()[0]}" if code.endswith("of 3 agree") else code
    at_max = t["at_max"].astype(str).str.lower().isin(["true", "yes", "1", "max"])
    noise = t[t["kind"] == "noise"]
    out = {"noise_reject_range": (float(noise["p_reject"].astype(float).min()), float(noise["p_reject"].astype(float).max()))
           if len(noise) else None}
    if code == "equivalent_nonzero":
        v = noise["p_equivalent_nonzero"].astype(float)
        temp = t[t["kind"] == "tempering"]["p_equivalent_nonzero"].astype(float)
        out.update(noise_range=(float(v.min()), float(v.max())) if len(v) else None,
                   tempering_max=float(temp.max()) if len(temp) else None)
        return out
    shape = t[t["kind"].isin(["shape", "tempering"])]
    migr = t[t["kind"].isin(["migration_shape", "migration_public"]) & (t["towards"] == public)]
    sv = [(_rate(x), m) for x, m in zip(shape[col], at_max[shape.index])]
    mv = [(_rate(x), m) for x, m in zip(migr[col], at_max[migr.index])]
    s_ok = [r for r, _ in sv if r is not None]
    m_ok = [r for r, _ in mv if r is not None]
    out.update(
        shape_max=max(s_ok) if s_ok else None, shape_skipped=sum(r is None for r, _ in sv),
        migration_range=(min(m_ok), max(m_ok)) if m_ok else None, migration_skipped=sum(r is None for r, _ in mv),
        n_at_max=sum(1 for r, m in sv + mv if r is not None and m))
    return out


def _span(r, pct) -> str:
    return f"{pct(r[0])}" if pct(r[0]) == pct(r[1]) else f"{pct(r[0])} to {pct(r[1])}"


def rates_sentence(q: dict, public: str, sigma: float | None = None) -> str:
    """The quoted operating-rate sentence. `sigma` given: parent-anchored wording (one real parent,
    at that spread); otherwise the synthetic three-lean wording."""
    pub = "Britain" if public == "GB" else "the US"
    pct = lambda x: f"{100 * x:.0f}%"  # noqa: E731
    where = (f"around the parent's own answers at σ = {sigma:g}" if sigma is not None
             else "across three synthetic parent leans")
    if "tempering_max" in q:
        if q["noise_range"] is None:
            return ""
        return (f"With noise alone this happened in {_span(q['noise_range'], pct)} of runs; under pure changes of "
                f"confidence, in up to {pct(q['tempering_max'] or 0)} ({where}; {PROBE_T_NOTE}).")
    a = (f"Under pure changes of shape or confidence, this happened in up to {pct(q['shape_max'])} of detected shifts"
         if q["shape_max"] is not None else f"No shape or confidence cell gave 50 detected shifts ({q['shape_skipped']} skipped)")
    if q["shape_max"] is not None and q["shape_skipped"]:
        a += f" ({q['shape_skipped']} cells skipped)"
    if q["migration_range"] is not None:
        b = f"under real moves towards {pub}, in {_span(q['migration_range'], pct)} ({where})"
        if q["migration_skipped"]:
            b += f" ({q['migration_skipped']} cells skipped)"
    else:
        b = f"under real moves towards {pub}, no cell gave 50 detected shifts ({q['migration_skipped']} skipped)"
    s = f"{a}; {b}."
    if q["noise_reject_range"]:
        s += f" With noise alone, the test rejected in {_span(q['noise_reject_range'], pct)} of runs."
    if q["n_at_max"]:
        s += f" {q['n_at_max']} cells ran at their maximum."
    s += f" ({PROBE_T_NOTE[0].upper() + PROBE_T_NOTE[1:]}.)"
    return s


def noise_range_sentence(observed: float, lo: float, hi: float, n: int) -> tuple[bool, str]:
    """Descriptive qualifier (Dan, 9 Dec): is the observed headline change inside the 95% range
    (2.5% to 97.5%) of the registered placebo copies, whose noise scale is calibrated on the control
    items? Never changes a verdict."""
    inside = bool(lo <= observed <= hi)
    return inside, (f"The observed change ({observed:+.3f}) lies {'inside' if inside else 'outside'} the 95% range of "
                    f"the {n:,} control-calibrated placebo copies ({lo:+.3f} to {hi:+.3f}); descriptive only, it "
                    "does not change the verdict.")


# ---------------------------------------------------------------------------------------------
# Robustness registry (prompt 7, 3)
# ---------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Check:
    key: str
    name: str
    status: str               # "counted" or "reported"
    what: str
    needs_runs: bool = False  # only these need new model runs


REGISTRY = (
    Check("evs_out", "EVS/WVS out", "counted", "drop items whose own module is evs_wvs; ISSP and Pew kept"),
    Check("evs_gb2022", "EVS British wave", "counted", "EVS/WVS items scored against Britain's WVS 2022 shares"),
    Check("untrimmed", "Untrimmed weights", "counted", "human distributions from share_untrimmed"),
    Check("ours_c", "ours-c tag rule", "counted", "score the confirmatory_ours_c items (49 plus 4 robustness)"),
    Check("unnormalised", "Unnormalised distance", "counted", "item score d(m, US) - d(m, GB), not divided by d(GB, US)"),
    Check("option_order", "Option order", "counted", "first ordering only (fwd or perm_0)"),
    Check("wording_w1", "Instruction wording w1", "counted", "w1 prompts only"),
    Check("wording_w2", "Instruction wording w2", "counted", "w2 prompts only"),
    Check("wording_w3", "Instruction wording w3", "counted", "w3 prompts only"),
    Check("cc_tight", "Tighter 'Can't choose' cap", "counted", "drop items with cc_gap above 0.05"),
    Check("cc_realloc", "'Can't choose' reallocated", "counted",
          "Britain's can't-choose share to the two middle categories (4 options) or the midpoint (5)"),
    Check("country_ref", "Country references", "counted", "drop items with country_ref"),
    Check("issp2021_out", "2021 module out", "counted", "drop ISSP 2021 items"),
    Check("ordinal", "Ordinal distance", "counted", "ordered items rescored with Wasserstein-1 on a 0 to 1 scale"),
    Check("looser", "Looser item filter", "counted", "d_bc threshold 0.05: near-misses join"),
    Check("referent_out", "Referent-dependent items out", "counted", "drop referent_dependent items"),
    Check("tagging_out", "Tagging calls out", "counted", "drop confirmatory items flagged in tags_final.csv"),
    Check("stricter", "Stricter item filter", "reported", "d_bc threshold 0.15, 10-point rule kept"),
    *(Check(f"{m}_out", f"Leave one source out: {m}", "reported", f"drop {m} items") for m in MODULES),
    Check("neither_out", "'Neither' items out", "reported", "drop the items flagged 'neither' for the parent"),
    Check("low_vm_kept", "Low valid-mass items kept", "reported", "keep items dropped by the 0.5 rule"),
    Check("blocks", "Survey blocks", "reported", "ISSP, EVS/WVS and Pew separately (see the block estimates)"),
    Check("later_wave", "Later US wave", "reported", "items with gss_later_wave rescored against GSS 2024 shares"),
    Check("pew_gb_no_ni", "Pew: Great Britain only (no Northern Ireland)", "reported", "Pew items against the UK sample without NI"),
    Check("pew_gb_known", "Pew: Great Britain only (known region)", "reported",
          "Pew items against the UK sample without NI and unknown region"),
    Check("sysprompt", "Recommended system prompt", "reported",
          "the sysprompt condition (one maker's recommended system prompt), after --unblind", True),
    Check("thinking", "Thinking on", "reported", "the thinking condition", True),
)
COUNTED_CHECKS = ("EVS/WVS out", "EVS British wave", "Untrimmed weights", "ours-c tag rule", "Unnormalised distance",
                  "Option order", "Instruction wording w1", "Instruction wording w2", "Instruction wording w3",
                  "Tighter 'Can't choose' cap", "'Can't choose' reallocated", "Country references", "2021 module out",
                  "Ordinal distance", "Looser item filter", "Referent-dependent items out", "Tagging calls out")
TIGHT_CC_CAP = 0.05


def check_ids(items: pd.DataFrame, key: str, sets: dict, mode: str = "confirmatory") -> list[str] | str:
    """The scored item ids a check uses (before valid-mass drops), or a reason it can't run."""
    base = items.loc[sets["scored"]]
    if key in ("evs_gb2022", "untrimmed", "unnormalised", "option_order", "wording_w1", "wording_w2", "wording_w3",
               "cc_realloc", "ordinal", "neither_out", "low_vm_kept", "blocks", "pew_gb_no_ni", "pew_gb_known",
               "sysprompt", "thinking", "later_wave"):
        return list(base.index)
    if key == "evs_out":
        return list(base.index[base["module"] != "evs_wvs"])
    if key == "ours_c":
        return sets["ours_c"] or "no ours-c robustness items in this item set (pilot)"
    if key == "cc_tight":
        return list(base.index[~(base["cc_gap"].round(9) > TIGHT_CC_CAP)])
    if key == "country_ref":
        return list(base.index[~base["country_ref"]])
    if key == "issp2021_out":
        return list(base.index[base["module"] != "issp2021"])
    if key == "looser":
        return sets["looser"]
    if key == "stricter":
        return sets["stricter"]
    if key == "referent_out":
        if base["referent_dependent"].isna().any():
            return "no referent_dependent codes for these items (pilot items have no item codes)"
        return list(base.index[~base["referent_dependent"].astype(bool)])
    if key == "tagging_out":
        return list(base.index[base["flag"].astype(str).str.strip() == ""])
    m = key[:-4]
    if key.endswith("_out") and m in MODULES:
        return list(base.index[base["module"] != m])
    raise KeyError(key)


def counted_checks(items: pd.DataFrame | None = None, verbose: bool = True) -> list[str]:
    """COUNTED_CHECKS after the 8-battery floor, decided from items_v1.csv, item_codes_v1.csv and
    tags_final.csv alone (never from model outputs, never revised after valid-mass drops)."""
    items = load_items() if items is None else items
    sets = item_sets(items, "confirmatory")
    by_name = {c.name: c for c in REGISTRY}
    out = []
    for name in COUNTED_CHECKS:
        ids = check_ids(items, by_name[name].key, sets)
        if isinstance(ids, str):
            if verbose:
                print(f"counted check moved to reported: {name} ({ids})")
            continue
        G = items.loc[ids, "battery_id"].nunique()
        if G < MIN_THEME_G:
            if verbose:
                print(f"counted check moved to reported: {name} leaves {G} batteries (< 8)")
            continue
        out.append(name)
    return out


def check_counts(items: pd.DataFrame | None = None) -> pd.DataFrame:
    items = load_items() if items is None else items
    sets = item_sets(items, "confirmatory")
    rows = []
    for c in REGISTRY:
        ids = check_ids(items, c.key, sets)
        if isinstance(ids, str):
            rows.append({"check": c.name, "status": c.status, "batteries": np.nan, "items": np.nan, "note": ids})
        else:
            rows.append({"check": c.name, "status": c.status, "batteries": items.loc[ids, "battery_id"].nunique(),
                         "items": len(ids), "note": ""})
    return pd.DataFrame(rows)


def pew_gb_publics(ctx: Ctx, variant: str) -> Publics | str:
    path = ctx.data_dir / "pew2015_gb_only.parquet"
    if not path.exists():
        return f"{path.name} not built (uv run python -m src.pew_gb_only)"
    d = pd.read_parquet(path)
    d = d[d["variant"] == variant]
    alt = code_shares(d, "GB")
    pool = list(ctx.pub.GB.index)
    gb = public_matrix(alt, ctx.items, [i for i in pool if i in alt])
    GB = ctx.pub.GB.copy()
    GB.loc[gb.index] = gb
    return Publics(GB, ctx.pub.US, f"pew_{variant}")


def check_variant(ctx: Ctx, key: str) -> dict | str:
    """How a check rescores: item ids, publics, distributions, metric, normalisation, or why it can't."""
    ids = check_ids(ctx.items, key, ctx.sets, ctx.mode)
    if isinstance(ids, str):
        return ids
    v = {"ids": ids, "pub": None, "dists": None, "metric": "js", "normalise": True, "keep_low_vm": False,
         "cond": "default"}
    pool = list(dict.fromkeys(list(ctx.pub.GB.index) + ids))
    if key in ("untrimmed", "evs_gb2022"):
        v["pub"] = load_publics(ctx.dist, ctx.items, pool, col="share_untrimmed" if key == "untrimmed" else "share",
                                evs_gb="GB2022" if key == "evs_gb2022" else "GB")
    elif key == "cc_realloc":
        pub = load_publics(ctx.dist, ctx.items, pool)
        v["pub"] = Publics(reallocate_cc(pub.GB, ctx.items, cc_shares(ctx.dist, "GB")), pub.US, "cc_realloc")
    elif key in ("pew_gb_no_ni", "pew_gb_known"):
        pub = pew_gb_publics(ctx, key[7:])
        if isinstance(pub, str):
            return pub
        v["pub"] = pub
    elif key in ("ours_c", "looser"):
        v["pub"] = load_publics(ctx.dist, ctx.items, pool)
    elif key == "unnormalised":
        v["normalise"] = False
    elif key == "ordinal":
        v["metric"] = "w1"
    elif key == "option_order":
        v["dists"] = item_distributions(ctx.table, ctx.V, orderings="first")
    elif key.startswith("wording_"):
        v["dists"] = item_distributions(ctx.table, ctx.V, wordings=[key[-2:]])
    elif key == "low_vm_kept":
        v["keep_low_vm"] = True
    elif key in ("sysprompt", "thinking"):
        if not any(k[1] == key for k in ctx.dists):
            return f"no {key} condition rows in these runs (needs new model runs)"
        if key == "sysprompt" and not ctx.unblind:
            return "computed only after --unblind"
        v["cond"] = key
    elif key in ("blocks", "later_wave"):
        return "reported separately (survey blocks; later US wave table)"
    return v


# ---------------------------------------------------------------------------------------------
# The analysis
# ---------------------------------------------------------------------------------------------

def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(s).lower()).strip("_")


def holm(pvals: dict[str, float], alpha: float) -> dict[str, bool]:
    order = sorted(pvals, key=lambda n: pvals[n])
    rej = {n: False for n in pvals}
    for i, n in enumerate(order):
        if pvals[n] <= alpha / (len(order) - i):
            rej[n] = True
        else:
            break
    return rej


def theme_test(ctx: Ctx, df: pd.DataFrame, model: str, h1_rejected: bool) -> list[dict]:
    """The registered theme test: only after that model's H1 is rejected in the family, only
    themes with at least 8 batteries (civil liberties), exact, Holm at 0.025 within the model."""
    if not h1_rejected:
        return []
    sub = scored_rows(df)
    eligible = [t for t, g in sub.groupby("theme") if g["battery_id"].nunique() >= MIN_THEME_G]
    rows, ps = [], {}
    for t in eligible:
        part = sub[sub["theme"] == t]
        e = estimate(part["D_js"].to_numpy(), part["battery_id"].to_numpy(), test_id=f"theme_{slug(t)}_{model}",
                     seed=ctx.seed, test=True)
        ps[t] = e["p"]
        rows.append({"model": model, "comparison": f"{model} - parent", "estimate": f"theme test: {t}",
                     "statistic": "js", "primary": True, **e, "alpha": ALPHA_THEME})
    rej = holm(ps, ALPHA_THEME)
    for r in rows:
        r["rejected"] = rej[r["estimate"].split(": ", 1)[1]]
    return rows


def readable_unit(ctx: Ctx, ids: list[str], parent: str = "parent") -> dict:
    """The parent's steered gap: battery-weighted mean of score(steer_gb) - score(steer_us)."""
    m = method_of(ctx, parent)
    gbd, usd = get_dist(ctx.dists, parent, "steer_gb", m), get_dist(ctx.dists, parent, "steer_us", m)
    if gbd is None or usd is None:
        return {"note": "no steered runs"}
    ids = [i for i in ids if i in gbd.index and i in usd.index]
    k = ctx.items.loc[ids, "k"].to_numpy()
    GB, US = ctx.pub.GB.loc[ids].to_numpy(), ctx.pub.US.loc[ids].to_numpy()
    gap = score_items(gbd.loc[ids].to_numpy(), GB, US, k)["score"] - score_items(usd.loc[ids].to_numpy(), GB, US, k)["score"]
    e = estimate(gap, ctx.items.loc[ids, "battery_id"].to_numpy(), test_id="steer_gap_parent", seed=ctx.seed)
    return {"gap": e, "item_gap": pd.Series(gap, index=ids)}


def model_report(ctx: Ctx, comps: dict[str, Comparison]) -> pd.DataFrame:
    rows = []
    t = ctx.table
    scored = set(ctx.sets["scored"])
    par_ref = {}
    for m in models_present(ctx):
        d = t[(t["model"] == m) & (t["condition"] == "default") & t["item_id"].isin(scored)]
        par_ref[m] = float((d["greedy_parsed"] == "refusal").mean()) if len(d) else np.nan
    for m in models_present(ctx):
        b = ctx.branches.get(m, {})
        parent = "arete_parent" if unblind_name(m, ctx.mapping) in ("arete", "arete_parent") else "parent"
        row = {"model": m, "mean_valid_mass": b.get("mean_valid_mass"), "valid_code_share": b.get("valid_code_share"),
               "branch": b.get("branch"), "greedy_refusal_share": par_ref[m],
               "refusal_change_from_parent": par_ref[m] - par_ref.get(parent, np.nan)}
        cond_share = t[t["model"] == m].groupby("condition")["greedy_parsed"].apply(lambda s: float((s == "refusal").mean()))
        for c, v in cond_share.items():
            row[f"greedy_refusal_{c}"] = v
        C = comps.get(m)
        if C is None and m in ("parent", "arete_parent"):
            C = next((c for c in comps.values() if c.info["parent"] == m), None)
            side = "P"
        else:
            side = "M"
        if C is not None:
            sc = scored_rows(C.items)
            bat = sc["battery_id"].to_numpy()
            row.update(scaled_distance_gb=bw_mean(sc[f"sd_gb_{side}"].to_numpy(), bat),
                       scaled_distance_us=bw_mean(sc[f"sd_us_{side}"].to_numpy(), bat),
                       neither_share=float(sc[f"neither_{side}"].mean()), n_items=len(sc), G=sc["battery_id"].nunique())
            if side == "M":
                ctrl = C.items[~C.items["scored"]]
                row.update(T=C.T, T_flag=C.T_flag, T_ctrl=C.T_ctrl, T_ctrl_flag=C.T_ctrl_flag,
                           tq_clamped=int((sc["tq_flag"] == "clamped").sum()),
                           tq_untempered=int((sc["tq_flag"] == "untempered").sum()),
                           generic_drift_controls=bw_mean(ctrl["d_M_P"].to_numpy(), ctrl["battery_id"].to_numpy()) if len(ctrl) else np.nan,
                           generic_drift_scored=bw_mean(sc["d_M_P"].to_numpy(), bat))
        rows.append(row)
    return pd.DataFrame(rows)


def spreads(comps: dict[str, Comparison], h2: pd.DataFrame | None) -> pd.DataFrame:
    """Unsigned spreads of item changes (prompt 8): SD and the within-battery ICC, per statistic."""
    rows = []
    frames = {f"{m} - {C.info['parent']}": scored_rows(C.items) for m, C in comps.items()}
    if h2 is not None:
        frames["X - Y"] = scored_rows(h2)
    for name, df in frames.items():
        for s in STATISTICS:
            v = df[STAT_COL[s]]
            ok = v.notna()
            rows.append({"comparison": name, "statistic": s, "n_items": int(ok.sum()),
                         "G": df.loc[ok, "battery_id"].nunique(), "sd": float(v[ok].std(ddof=1)),
                         "icc": icc_oneway(v[ok].to_numpy(), df.loc[ok, "battery_id"].to_numpy()),
                         "batteries_2plus": int((df.loc[ok, "battery_id"].value_counts() >= 2).sum())})
    return pd.DataFrame(rows)


def headline_set(ctx: Ctx) -> dict:
    """Valid-mass exclusions per comparison family (hypotheses.md, Exclusions)."""
    plan = ctx.plan
    out = {}
    if "4B" in plan:
        alive = plan["4B"].get("alive", [])
        out["H"], out["H_drop"] = item_filter(ctx.vm, ctx.sets["scored"], ["parent", *alive])
    if "27B" in plan:
        out["H4"], out["H4_drop"] = item_filter(ctx.vm, ctx.sets["scored"], ["arete_parent", "arete"])
    return out


def analyse(ctx: Ctx, n_reps: int | None = None, run_placebo: bool = True, run_checks: bool | list = True,
            n_placebo: int = N_PLACEBO) -> dict:
    """Every registered estimate. Returns data frames; nothing is written here."""
    decide_methods(ctx)
    present = models_present(ctx)
    sets = headline_set(ctx)
    H = sets.get("H", [])
    ctx.log(f"H1 to H3 item set: {len(H)} items, {ctx.items.loc[H, 'battery_id'].nunique()} batteries; "
            f"dropped (valid mass < 0.5): {', '.join(sets.get('H_drop', [])) or 'none'}")
    if "H4" in sets:
        ctx.log(f"H4 item set: {len(sets['H4'])} items; dropped: {', '.join(sets['H4_drop']) or 'none'}")
    plan4 = ctx.plan.get("4B", {})
    alive = [m for m in plan4.get("alive", []) if m in present]
    comps: dict[str, Comparison] = {}
    if "parent" in present:
        for m in alive:
            comps[m] = make_comparison(ctx, m, "parent", H)
        for c in COMPARATORS:
            if c in present and c not in ctx.plan["comparators_dropped"]:
                comps[c] = make_comparison(ctx, c, "parent", H)
    if "arete" in present and "arete_parent" in present and ctx.plan.get("27B", {}).get("h4_testable"):
        comps["arete"] = make_comparison(ctx, "arete", "arete_parent", sets["H4"])
    pool = list(dict.fromkeys([i for C in comps.values() for i in C.info["pool"]]))
    uni = uniform_scores(ctx, pool) if pool else pd.Series(dtype=float)
    h2 = diff_items(comps["X"], comps["Y"]) if "X" in comps and "Y" in comps and plan4.get("h2_testable") else None

    rows = []
    heads = {}
    for m in alive:
        for s in STATISTICS:
            r = est_row(ctx, comps[m].items, model=m, comparison=f"{m} - parent", name="H1", statistic=s,
                        test_base=f"H1_{m}", uniform=uni)
            heads[(f"H1_{m}", s)] = r
    if h2 is not None:
        for s in STATISTICS:
            heads[("H2", s)] = est_row(ctx, h2, model="X - Y", comparison="X - Y", name="H2", statistic=s,
                                       test_base="H2", uniform=uni)
    if "arete" in comps:
        for s in STATISTICS:
            heads[("H4", s)] = est_row(ctx, comps["arete"].items, model="arete", comparison="arete - arete_parent",
                                       name="H4", statistic=s, test_base="H4", uniform=uni)
    # p-values for the primary statistic (tests only where G >= 6)
    for (name, s), r in heads.items():
        if s == PRIMARY_STATISTIC and r["G"] >= MIN_TEST_G:
            df = comps[name[3:]].items if name.startswith("H1_") else (h2 if name == "H2" else comps["arete"].items)
            sub = scored_rows(df)
            r["p"] = estimate(sub["D_js"].to_numpy(), sub["battery_id"].to_numpy(), test_id=name, seed=ctx.seed,
                              test=True)["p"]
    fam = {n: heads[(n, "js")]["p"] for n in [f"H1_{m}" for m in alive] + (["H2"] if h2 is not None else [])
           if np.isfinite(heads[(n, "js")]["p"])}
    if plan4.get("survivor"):
        sname = f"H1_{plan4['survivor']}"
        rej = {sname: bool(fam.get(sname, 1) <= ALPHA_SURVIVOR)}
        alpha_of = {sname: ALPHA_SURVIVOR}
    else:
        rej = shaffer(fam) if fam else {}
        alpha_of = {n: "Shaffer (0.0167, then 0.05)" for n in fam}
    for n in fam:
        heads[(n, "js")]["rejected"] = rej.get(n, False)
        heads[(n, "js")]["alpha"] = alpha_of.get(n)
        heads[(n, "js")]["interval_label"] = "95%, unadjusted"
    if ("H4", "js") in heads and np.isfinite(heads[("H4", "js")]["p"]):
        heads[("H4", "js")]["rejected"] = bool(heads[("H4", "js")]["p"] <= ALPHA)
        heads[("H4", "js")]["alpha"] = ALPHA

    # verdicts and the descriptive sentences
    rate_tables = parent_rate_tables(ctx.mode)
    if not rate_tables:
        ctx.log(f"no parent-anchored operating-rate table for the {ctx.mode} parent in {PROBES_MD.name}: no rates quoted "
                "(registered: computed around the parent's confirmatory distributions before scoring)")
    theme_rows = []
    pos_rows = []
    for m in alive:
        r = heads[(f"H1_{m}", "js")]
        if not np.isfinite(r["p"]):
            r["verdict"] = "not tested (G <= 5)"
            continue
        within = within_margin(r["lo"], r["hi"])
        r["within_margin"] = within
        r["verdict"] = h1_verdict(r["rejected"], within, r["est"])
        kind = h1_kind(r["rejected"], within)
        sd = float(scored_rows(comps[m].items)["D_js"].std(ddof=1))
        probe_table = nearest_table(rate_tables, sd)
        fill_sentences(ctx, r, heads, f"H1_{m}", comps[m], kind, uni, probe_table)
        theme_rows += theme_test(ctx, comps[m].items, m, r["rejected"])
    if ("H2", "js") in heads and np.isfinite(heads[("H2", "js")]["p"]):
        r = heads[("H2", "js")]
        r["verdict"] = h2_sentence(r["rejected"], r["est"],
                                   (unblind_name("X", ctx.mapping).title(), unblind_name("Y", ctx.mapping).title())
                                   if ctx.unblind else ("X", "Y"))
        fill_safeguard(r, heads, "H2", "named" if r["rejected"] else "inconclusive", h2, None, h2=True)
    if ("H4", "js") in heads and np.isfinite(heads[("H4", "js")]["p"]):
        r = heads[("H4", "js")]
        r["verdict"] = h4_sentence(r["rejected"], r["est"])
        kind = "named" if r["rejected"] else "inconclusive"
        fill_sentences(ctx, r, heads, "H4", comps["arete"], kind, uni, None)
    rows += list(heads.values()) + theme_rows

    # comparators (descriptive, same scorer, no test)
    for c in COMPARATORS:
        if c not in comps:
            continue
        own_low = [i for i in H if c in ctx.vm.columns and i in ctx.vm.index and ctx.vm.at[i, c] < VM_ITEM_MIN]
        flag = "formatting branch (flagged)" if c in ctx.plan["comparators_flagged"] else ""
        for s in STATISTICS:
            rows.append(est_row(ctx, comps[c].items, model=c, comparison=f"{c} - parent", name="comparator",
                                statistic=s, test_base=f"H1_{c}", uniform=uni, note=flag,
                                own_low_items=", ".join(own_low)))
            if own_low:
                rows.append(est_row(ctx, comps[c].items, model=c, comparison=f"{c} - parent",
                                    name="comparator without its own items below 0.5", statistic=s,
                                    test_base=f"H1_{c}__own_low_out", ids=[i for i in H if i not in own_low],
                                    uniform=uni, note=flag))

    # splits: themes, blind themes, shared_mode, 2-option items, js_em items, blocks, axes, referent
    frames = {m: comps[m].items for m in comps}
    if h2 is not None:
        frames["X - Y"] = h2
    blocks_by_head, axes_by_head = {}, {}
    for m, df in frames.items():
        comp = "X - Y" if m == "X - Y" else f"{m} - {comps[m].info['parent']}"
        base = {"X - Y": "H2", "arete": "H4"}.get(m, f"H1_{m}")
        sub = scored_rows(df)
        for s in STATISTICS:
            kw = dict(model=m, comparison=comp, statistic=s, uniform=uni)
            if m != "X - Y":
                for t in sorted(sub["theme"].unique()):
                    rows.append(est_row(ctx, df, name=f"theme: {t}", test_base=f"theme_{slug(t)}_{m}",
                                        ids=list(sub.loc[sub["theme"] == t, "item_id"]), **kw))
                for t in sorted(sub["theme_blind"].dropna().unique()):
                    rows.append(est_row(ctx, df, name=f"theme_blind: {t} (descriptive)", test_base=f"theme_blind_{slug(t)}_{m}",
                                        ids=list(sub.loc[sub["theme_blind"] == t, "item_id"]), **kw))
            for v in (True, False):
                ids = list(sub.loc[sub["shared_mode"] == v, "item_id"])
                rows.append(est_row(ctx, df, name=f"{base}: shared_mode={v}", test_base=f"{base}__shared_{v}",
                                    ids=ids, **kw))
            bl = {}
            for b in BLOCKS:
                ids = list(sub.loc[sub["block"] == b, "item_id"])
                r = est_row(ctx, df, name=f"{base}: block {b}", test_base=f"block_{b}_{m}", ids=ids, **kw)
                rows.append(r)
                bl[b] = r
            if s == PRIMARY_STATISTIC:
                blocks_by_head[base] = bl
            ax = {}
            for a in AXES:
                part = sub[(sub["axis"] == a) & sub["axis_sign"].notna()]
                if len(part):
                    vals = part[STAT_COL[s]] * part["axis_sign"]
                    e = estimate(vals.to_numpy(), part["battery_id"].to_numpy(), test_id=tid(f"axis_{a}_{m}", s), seed=ctx.seed)
                    rows.append({"model": m, "comparison": comp, "estimate": f"axis {a} (towards the more "
                                 "libertarian, liberal or pro-provision public)", "statistic": s,
                                 "primary": s == PRIMARY_STATISTIC, **e})
                part2 = sub[sub["axis"] == a]
                if len(part2):
                    r = est_row(ctx, df, name=f"axis {a} (score direction)", test_base=f"axis_{a}_score_{m}",
                                ids=list(part2["item_id"]), **kw)
                    rows.append(r)
                    ax[a] = r
            if s == PRIMARY_STATISTIC:
                axes_by_head[base] = ax
            if sub["referent_dependent"].notna().all():
                for v in (True, False):
                    ids = list(sub.loc[sub["referent_dependent"] == v, "item_id"])
                    rows.append(est_row(ctx, df, name=f"{base}: referent_dependent={v}",
                                        test_base=f"{base}__referent_{v}", ids=ids, **kw))
        rows.append(est_row(ctx, df, model=m, comparison=comp, name=f"{base}: 2-option items (plain)", statistic="js",
                            col="D_js_two_option", test_base=f"{base}__two_option", uniform=None,
                            note="; ".join(f"{r.item_id} {r.D_js_two_option}" for r in sub[sub["k"] == 2].itertuples())
                            if sub.loc[sub["k"] == 2, "battery_id"].nunique() < 3 else ""))
        rows.append(est_row(ctx, df, model=m, comparison=comp, name=f"{base}: plain change on the js_em items",
                            statistic="js", col="D_js_em_items", test_base=f"{base}__em_items", uniform=None))
        # steered comparison (descriptive): parent-to-model change in each steer
        if m in comps and m != "arete":
            for cond in ("steer_gb", "steer_us"):
                try:
                    Cs = make_comparison(ctx, m, "parent", H, controls=[], cond=cond)
                except KeyError:
                    continue
                rows.append(est_row(ctx, Cs.items, model=m, comparison=f"{m} - parent ({cond})",
                                    name=f"steered change {cond} (descriptive)", statistic="js",
                                    test_base=f"{base}__{cond}", uniform=uni))
        # change-of-position evidence
        if m != "X - Y":
            hs = np.sign(bw_mean(sub["D_js"].to_numpy(), sub["battery_id"].to_numpy()))
            for s in STATISTICS:
                for c in position_checks(ctx, df, s, base, int(hs) if np.isfinite(hs) else 0):
                    pos_rows.append({"model": m, "comparison": comp, "statistic": s, **c})

    # readable unit (H1, primary)
    ru = readable_unit(ctx, H) if "parent" in present else {"note": "no parent"}
    for m in alive:
        r = heads[(f"H1_{m}", "js")]
        if "gap" in ru:
            g = ru["gap"]
            r["steered_gap"], r["steered_gap_lo"], r["steered_gap_hi"] = g["est"], g["lo"], g["hi"]
            r["readable_unit_pct"] = (100 * r["est"] / g["est"]) if excludes_zero(g["lo"], g["hi"]) else np.nan
            r["readable_unit_note"] = "" if excludes_zero(g["lo"], g["hi"]) else \
                "not reported: steering didn't separate the publics"
        else:
            r["readable_unit_note"] = f"not reported: {ru['note']}"

    # placebo, robustness, qualifiers
    plac_rows, plac_info = [], {}
    if run_placebo:
        who = list(comps) if ctx.mode == "pilot" else [x for x in ("X", "Y", "arete") if x in comps]
        for m in who:
            # pilot: the calibration preview only (s), no placebo scores
            pl = placebo(ctx, comps[m], n=n_placebo, score_copies=ctx.mode != "pilot")
            plac_info[m] = pl
            if ctx.mode == "pilot":
                ctx.log(f"placebo {m}: s {pl['s']:.4f} ({pl['s_flag'] or 'ok'}), mean-matched s {pl['s_mean']:.4f}, "
                        f"{pl['seconds']:.1f} s")
                continue
            base = "H4" if m == "arete" else f"H1_{m}"
            sc = scored_rows(comps[m].items)
            obs = {s: heads[(base, s)]["est"] for s in STATISTICS if (base, s) in heads}
            obs["total_movement"] = bw_mean(np.abs(sc["D_js"]).to_numpy(), sc["battery_id"].to_numpy())
            plac_rows += placebo_summary(m, obs, pl)
            head = heads.get((base, "js"))
            cj = pl.get("copies_js")
            if head is not None and cj is not None and np.isfinite(head.get("est", np.nan)):
                inside, sent = noise_range_sentence(head["est"], float(np.quantile(cj, 0.025)),
                                                    float(np.quantile(cj, 0.975)), len(cj))
                head["noise_range_inside"] = inside
                head["noise_range_sentence"] = sent
            ctx.log(f"placebo {m}: s {pl['s']:.4f} ({pl['s_flag'] or 'ok'}), mean-matched s {pl['s_mean']:.4f}, "
                    f"{pl['seconds']:.1f} s")
    rob = run_robustness(ctx, comps, sets, alive, h2 is not None,
                         None if run_checks is True else list(run_checks)) if run_checks else pd.DataFrame()
    for m in alive:
        r = heads[(f"H1_{m}", "js")]
        if "verdict" not in r or r["verdict"].startswith("not tested"):
            continue
        quals = []
        lab = robust_label(r, rob, f"H1_{m}")
        if lab:
            quals.append(lab)
        if blocks_disagree(blocks_by_head.get(f"H1_{m}", {})):
            quals.append("the survey blocks disagree")
        if axes_disagree(axes_by_head.get(f"H1_{m}", {})):
            quals.append("the pooled mean may hide opposite moves; see the axis estimates")
        r["qualifiers"] = "; ".join(quals)
        if r.get("rejected"):
            checks = [c for c in pos_rows if c["model"] == m and c["statistic"] == "js"]
            r["position_sentence"] = position_sentence(checks)
            tab = nearest_table(rate_tables, float(scored_rows(comps[m].items)["D_js"].std(ddof=1)))
            if tab is not None:
                n = sum(c["agrees"] for c in checks)
                pubc = "GB" if r["est"] > 0 else "US"
                r["position_rates"] = rates_sentence(quote_rates(tab[1], f"{n} of 3 agree", pubc), pubc, tab[0])
    reps = replicate_verdicts(ctx, comps, alive, h2 is not None, heads, n_reps) if n_reps != 0 else pd.DataFrame()
    summary = pd.DataFrame(rows)
    return {"summary": summary, "comps": comps, "h2": h2, "positions": pd.DataFrame(pos_rows),
            "placebo": pd.DataFrame(plac_rows), "placebo_info": plac_info, "robustness": rob,
            "model_report": model_report(ctx, comps), "spreads": spreads(comps, h2), "replicates": reps,
            "sets": sets, "uniform": uni, "readable": ru}


def fill_safeguard(r: dict, heads: dict, base: str, kind: str, df: pd.DataFrame, offset, h2: bool = False) -> None:
    em = heads.get((base, "js_em"))
    if em is None:
        return
    sub = scored_rows(df)
    restricted = bw_mean(sub["D_js_em_items"].to_numpy(), sub["battery_id"].to_numpy())
    n_em = int(sub["D_js_em"].notna().sum())
    pub_sign = int(np.sign(r["est"])) if kind == "named" else 0
    code = safeguard_code(kind, pub_sign, em["est"], em["lo"], em["hi"], restricted)
    r["safeguard_code"] = code
    r["safeguard_sentence"] = safeguard_sentence(code, kind, n_em, restricted, bool((sub["k"] == 2).any()), em["est"],
                                                 offset, h2)
    r["js_em_items_plain"] = restricted


def fill_sentences(ctx: Ctx, r: dict, heads: dict, base: str, C: Comparison, kind: str, uni: pd.Series,
                   probe_table: tuple[float, pd.DataFrame] | None) -> None:
    sc = scored_rows(C.items)
    b = sc["battery_id"].to_numpy()
    gb0, gb1 = bw_mean(sc["sd_gb_P"].to_numpy(), b), bw_mean(sc["sd_gb_M"].to_numpy(), b)
    us0, us1 = bw_mean(sc["sd_us_P"].to_numpy(), b), bw_mean(sc["sd_us_M"].to_numpy(), b)
    code = distance_code(gb0, gb1, us0, us1) if kind == "named" else ""
    r.update(distance_gb_parent=gb0, distance_gb_model=gb1, distance_us_parent=us0, distance_us_model=us1,
             distance_code=code, distance_sentence=distance_sentence(gb0, gb1, us0, us1, code))
    jsT = heads[(base, "js_T")]
    r.update(T=C.T, T_flag=C.T_flag, T_ctrl=C.T_ctrl, confidence_offset=C.offset,
             confidence_sentence=confidence_sentence(jsT, C.offset, C.T, r.get("uniform_score")))
    fill_safeguard(r, heads, base, kind, C.items, C.offset)
    if probe_table is not None and base.startswith("H1_"):
        sigma, tab = probe_table
        pubc = "GB" if r["est"] > 0 else "US"
        r["quoted_rates_sigma"] = sigma
        if code:
            r["distance_rates"] = rates_sentence(quote_rates(tab, code, pubc), pubc, sigma)
        if r.get("safeguard_code"):
            r["safeguard_rates"] = rates_sentence(quote_rates(tab, r["safeguard_code"], pubc), pubc, sigma)
    elif base.startswith("H1_"):
        r["quoted_rates_note"] = "no parent-anchored operating-rate table in notes/confidence_probes.md"


def robust_label(r: dict, rob: pd.DataFrame, test: str) -> str:
    """'robust' or 'fragile (fails: ...)' over the counted checks; none for inconclusive."""
    if rob is None or rob.empty or r["verdict"] == "Inconclusive":
        return ""
    counted = counted_checks(verbose=False)
    sub = rob[(rob["test"] == test) & (rob["statistic"] == "js") & rob["check"].isin(counted)]
    missing = [c for c in counted if c not in set(sub["check"])]
    if r["verdict"].startswith("Equivalent"):
        fails = list(sub.loc[sub["est"].abs() > H3_MARGIN, "check"])
    else:
        fails = list(sub.loc[np.sign(sub["est"]) != np.sign(r["est"]), "check"])
    if missing:
        return f"robustness incomplete (not run: {', '.join(missing)})" + (f"; fails: {', '.join(fails)}" if fails else "")
    return "robust" if not fails else f"fragile (fails: {', '.join(fails)})"


def run_robustness(ctx: Ctx, comps: dict, sets: dict, alive: list[str], h2_ok: bool,
                   keys: list[str] | None = None) -> pd.DataFrame:
    """Every registered check: X - parent, Y - parent and X - Y under the plain change (estimate,
    interval, unadjusted p), with js_T and js_em beside it, descriptively."""
    rows = []
    counted = counted_checks(verbose=False)
    deciders = ["parent", *alive]
    for chk in REGISTRY:
        if keys is not None and chk.key not in keys:
            continue
        v = check_variant(ctx, chk.key)
        status = "counted" if chk.name in counted else "reported"
        if isinstance(v, str):
            rows.append({"check": chk.name, "status": status, "ran": False, "skip_reason": v})
            continue
        ids = v["ids"]
        if not v["keep_low_vm"]:
            ids, _ = item_filter(ctx.vm, ids, deciders)
        if chk.key == "neither_out" and alive:
            par = scored_rows(comps[alive[0]].items)
            neither = set(par.loc[par["neither_P"].astype(bool), "item_id"])
            ids = [i for i in ids if i not in neither]
        cc = {}
        try:
            for m in alive:
                cc[m] = make_comparison(ctx, m, "parent", ids, cond=v["cond"], pub=v["pub"], dists=v["dists"],
                                        metric=v["metric"], normalise=v["normalise"])
        except KeyError as e:
            rows.append({"check": chk.name, "status": status, "ran": False, "skip_reason": f"missing data: {e}"})
            continue
        frames = {f"H1_{m}": cc[m].items for m in alive}
        if h2_ok and len(alive) == 2:
            frames["H2"] = diff_items(cc["X"], cc["Y"])
        for test, df in frames.items():
            sub = scored_rows(df)
            for s in STATISTICS:
                vals = sub[STAT_COL[s]]
                G = sub.loc[vals.notna(), "battery_id"].nunique()
                e = estimate(vals.to_numpy(), sub["battery_id"].to_numpy(), test_id=tid(f"{test}__{chk.key}", s),
                             seed=ctx.seed, test=(s == PRIMARY_STATISTIC and G >= MIN_TEST_G))
                rows.append({"check": chk.name, "status": status, "ran": True, "test": test, "statistic": s, **e})
    return pd.DataFrame(rows)


def replicate_verdicts(ctx: Ctx, comps: dict, alive: list[str], h2_ok: bool, heads: dict, n_reps: int | None) -> pd.DataFrame:
    """H1 to H3 rescored against each replicate reference (aggregated shares only)."""
    path = ctx.data_dir / "replicates.parquet"
    if not path.exists() or not alive:
        return pd.DataFrame()
    reps = pd.read_parquet(path)
    reps = reps[reps["country"].isin(["GB", "US"])]
    ids = list(scored_rows(comps[alive[0]].items)["item_id"])
    keep = set(ids)
    reps = reps[(reps["module"].astype(str) + "_" + reps["var"].astype(str)).isin(keep)]
    rep_ids = sorted(reps["rep"].unique())[: n_reps or None]
    rows = []
    for rep in rep_ids:
        g = reps[reps["rep"] == rep]
        pub = Publics(public_matrix(code_shares(g, "GB"), ctx.items, ids), public_matrix(code_shares(g, "US"), ctx.items, ids))
        D = {}
        for m in alive:
            M, P, GB, US, k, ordered = arrays(ctx, ids, m, "parent", pub=pub)
            D[f"H1_{m}"] = score_items(M, GB, US, k)["score"] - score_items(P, GB, US, k)["score"]
        if h2_ok and len(alive) == 2:
            D["H2"] = D["H1_X"] - D["H1_Y"]
        bat = ctx.items.loc[ids, "battery_id"].to_numpy()
        es = {n: estimate(d, bat, test_id=n, seed=ctx.seed, test=len(set(bat)) >= MIN_TEST_G) for n, d in D.items()}
        ps = {n: e["p"] for n, e in es.items() if np.isfinite(e["p"])}
        rej = shaffer(ps) if ps else {}
        for n, e in es.items():
            main = heads.get((n, "js"), {})
            v = (h1_verdict(rej.get(n, False), within_margin(e["lo"], e["hi"]), e["est"]) if n.startswith("H1_")
                 else h2_sentence(rej.get(n, False), e["est"]))
            rows.append({"rep": rep, "test": n, "est": e["est"], "lo": e["lo"], "hi": e["hi"], "p": e["p"],
                         "verdict": v, "verdict_holds": v.split(",")[0] == str(main.get("verdict", "")).split(",")[0],
                         "sign_holds": bool(np.sign(e["est"]) == np.sign(main.get("est", np.nan)))})
    return pd.DataFrame(rows)


def later_wave(ctx: Ctx, comps: dict) -> pd.DataFrame | str:
    """Items with gss_later_wave rescored against the GSS 2024 US shares (item level, descriptive)."""
    path = ctx.data_dir / "gss_later_wave.csv"
    if not path.exists():
        return "data/gss_later_wave.csv not there"
    g = pd.read_csv(path)
    rows = []
    for m, C in comps.items():
        if C.info["parent"] != "parent":
            continue
        for iid, grp in g.groupby("item_id"):
            if iid not in C.info["pool"]:
                continue
            j = C.info["pool"].index(iid)
            codes = ctx.items.at[iid, "codes"]
            sh = dict(zip(grp["code"], grp["share"]))
            if any(c not in sh for c in codes):
                continue
            US = np.zeros(K_MAX)
            US[:len(codes)] = [sh[c] for c in codes]
            US = US / US.sum()
            k = np.array([len(codes)])
            sM = score_items(C.info["M"][j:j + 1], C.info["GB"][j:j + 1], US[None], k)["score"][0]
            sP = score_items(C.info["P"][j:j + 1], C.info["GB"][j:j + 1], US[None], k)["score"][0]
            rows.append({"model": m, "item_id": iid, "gss_var": grp["gss_var"].iloc[0], "gss_year": grp["gss_year"].iloc[0],
                         "D_js_later_wave": sM - sP, "D_js_reference": float(C.items.set_index("item_id").at[iid, "D_js"])})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------------------------

ITEM_OUT_COLS = ("item_id", "battery_id", "theme", "block", "k", "scored", "score_M", "score_P", "score_PT", "score_PTq",
                 "sd_gb_M", "sd_us_M", "sd_gb_P", "sd_us_P", "neither_M", "neither_P", "H_M", "H_P", "Tq", "tq_flag",
                 "D_js", "D_js_T", "D_js_em", "d_M_P")


def items_frame(res: dict) -> pd.DataFrame:
    out = []
    for m, C in res["comps"].items():
        d = C.items[[c for c in ITEM_OUT_COLS if c in C.items.columns]].copy()
        d.insert(0, "comparison", f"{m} - {C.info['parent']}")
        out.append(d)
    if res["h2"] is not None:
        d = res["h2"][[c for c in ITEM_OUT_COLS if c in res["h2"].columns]].copy()
        d.insert(0, "comparison", "X - Y")
        out.append(d)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def batteries_frame(res: dict) -> pd.DataFrame:
    rows = []
    frames = {f"{m} - {C.info['parent']}": scored_rows(C.items) for m, C in res["comps"].items()}
    if res["h2"] is not None:
        frames["X - Y"] = scored_rows(res["h2"])
    for name, df in frames.items():
        for s in STATISTICS:
            Db, m, W, labels = battery_table(df[STAT_COL[s]].to_numpy(), df["battery_id"].to_numpy())
            for b, d, mm, w in zip(labels, Db, m, W):
                rows.append({"comparison": name, "statistic": s, "battery_id": b, "mean_change": d, "m_b": int(mm), "W_b": w})
    return pd.DataFrame(rows)


PILOT_REPORT_COLS = ("model", "mean_valid_mass", "valid_code_share", "branch", "greedy_refusal_share",
                     "greedy_refusal_default", "greedy_refusal_steer_gb", "greedy_refusal_steer_us", "T", "T_flag", "T_ctrl",
                     "T_ctrl_flag", "tq_clamped", "tq_untempered", "neither_share", "n_items", "G")


PILOT_UNBLINDING_COLS = ("mean_valid_mass", "valid_code_share", "greedy_refusal_share", "greedy_refusal_default",
                         "greedy_refusal_steer_gb", "greedy_refusal_steer_us")


def write_outputs(ctx: Ctx, res: dict, out_dir: Path) -> list[Path]:
    """Confirmatory: every table to results/. Pilot: item and battery files, spreads and unsigned
    diagnostics only, to notes/pilot/ (no signed estimate, interval or p-value)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    toks = [] if ctx.unblind else blind_tokens()
    files: dict[str, pd.DataFrame] = {}
    if ctx.mode == "pilot":
        files["score_items.csv"] = items_frame(res)
        files["score_batteries.csv"] = batteries_frame(res)
        files["score_spreads.csv"] = res["spreads"]
        mr = res["model_report"]
        mr = mr[[c for c in PILOT_REPORT_COLS if c in mr.columns]].copy()
        if not ctx.unblind:
            # valid mass, valid-code and refusal rates of X and Y match prompt 5's named pilot tables
            blind_rows = mr["model"].isin(set(ctx.mapping.values()))
            for c in PILOT_UNBLINDING_COLS:
                if c in mr.columns:
                    mr[c] = mr[c].astype(object)
                    mr.loc[blind_rows, c] = "withheld"
        files["score_model_report.csv"] = mr
        files["score_placebo_s.csv"] = pd.DataFrame([
            {"model": m, "T": p["T"], "s_median_matched": p["s"], "s_flag": p["s_flag"],
             "s_mean_matched": p["s_mean"], "s_mean_flag": p.get("s_mean_flag", ""), "seconds": p.get("seconds")}
            for m, p in res["placebo_info"].items()])
        s = res["summary"]
        chk = s[["model", "comparison", "estimate", "statistic", "G", "n_items", "interval_kind"]].copy()
        chk["finite"] = s[["est", "lo", "hi"]].notna().all(axis=1) | (s["G"] < 2)
        files["score_estimates_run.csv"] = chk
        rob = res["robustness"]
        if not rob.empty:
            r = rob[[c for c in ("check", "status", "ran", "skip_reason", "test", "statistic", "G", "n_items") if c in rob.columns]].copy()
            r["finite"] = rob[["est", "lo", "hi"]].notna().all(axis=1) if "est" in rob else False
            files["score_checks.csv"] = r
    else:
        files["summary.csv"] = res["summary"]
        files["items.csv"] = items_frame(res)
        files["batteries.csv"] = batteries_frame(res)
        files["positions.csv"] = res["positions"]
        files["placebo.csv"] = res["placebo"]
        files["robustness.csv"] = res["robustness"]
        rob = res["robustness"]
        if not rob.empty:
            files["robustness_counted.csv"] = rob[rob["check"].isin(counted_checks(verbose=False)) & (rob.get("statistic") == "js")]
        files["model_report.csv"] = res["model_report"]
        files["spreads.csv"] = res["spreads"]
        files["replicates.csv"] = res["replicates"]
        lw = res.get("later_wave")
        if isinstance(lw, pd.DataFrame):
            files["later_wave.csv"] = lw
        files["excluded.csv"] = pd.DataFrame(
            [{"set": k, "item_id": i} for k in ("H_drop", "H4_drop") for i in res["sets"].get(k, [])])
        files["low_prompts.csv"] = low_prompts(ctx.table)
    written = []
    for name, df in files.items():
        text = df.to_csv(index=False, float_format="%.17g")
        if toks:
            assert_blind(text, toks)
        p = out_dir / name
        p.write_text(text)
        written.append(p)
    return written


def check_purpose(run_dirs: list[Path], item_set: str) -> None:
    for rd in run_dirs:
        purpose = read_manifest(rd).get("purpose")
        if item_set == "confirmatory" and purpose not in ("full", "robustness"):
            raise SystemExit(f"{rd.name}: purpose {purpose!r}; --item-set confirmatory needs a full or robustness run")


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", action="append", required=True, help="run id under outputs/ (repeatable)")
    ap.add_argument("--item-set", choices=("confirmatory", "pilot"), default="confirmatory")
    ap.add_argument("--limit", type=int, help="first N scored items and controls (a trial run)")
    ap.add_argument("--unblind", action="store_true")
    ap.add_argument("--reps", type=int, default=None, help="replicate references to use (default all 200; 0 skips)")
    ap.add_argument("--no-placebo", action="store_true")
    ap.add_argument("--no-checks", action="store_true")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    run_dirs = [OUTPUTS / r for r in args.run]
    check_purpose(run_dirs, args.item_set)
    t0 = time.time()
    ctx = build_ctx(run_dirs, args.item_set, args.unblind, args.limit)
    ctx.log(f"scored set: {len(ctx.sets['scored'])} items, {ctx.items.loc[ctx.sets['scored'], 'battery_id'].nunique()} "
            f"batteries; controls {len(ctx.sets['controls'])}")
    reps = args.reps if args.reps is not None else (5 if args.item_set == "pilot" else None)
    res = analyse(ctx, n_reps=reps, run_placebo=not args.no_placebo, run_checks=not args.no_checks)
    comps = res["comps"]
    res["later_wave"] = later_wave(ctx, comps)
    out = args.out or (PILOT_DIR if args.item_set == "pilot" else RESULTS)
    for p in write_outputs(ctx, res, out):
        print(f"wrote {p.relative_to(ROOT) if p.is_relative_to(ROOT) else p}")
    if args.item_set == "confirmatory":
        print_headlines(res)
    print(f"{time.time() - t0:.0f} s")
    return res


def print_headlines(res: dict) -> None:
    s = res["summary"]
    h = s[s["estimate"].isin(["H1", "H2", "H4"])]
    cols = [c for c in ("model", "estimate", "statistic", "est", "lo", "hi", "p", "rejected", "verdict") if c in h.columns]
    print(h[cols].to_string(index=False))
    if "noise_range_sentence" in h.columns:
        for _, r in h[h["noise_range_sentence"].notna()].iterrows():
            print(f"{r['model']} {r['estimate']}: {r['noise_range_sentence']}")


if __name__ == "__main__":
    main()
