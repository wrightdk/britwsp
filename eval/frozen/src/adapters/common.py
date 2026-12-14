"""Shared code for the survey adapters (handbook Step 1.4 and 1.5).

Each adapter reads one SPSS file with raw numeric codes (pyreadstat, user_missing=True,
apply_value_formats=False), keeps the GB and US respondents (plus GB2022 in EVS/WVS) and
the substantive question variables, and writes:

    data/interim/{name}.parquet         long table: respondent_id, module, country, var,
                                        raw_code, code_class, weight, weight_untrimmed
    data/interim/{name}.codes.parquet   per-file code table, used to build the mapping
    data/mapping_{module}.csv           one row per (var, code), for checking against the
                                        variable reports

Every code gets a code_class from its value label, never from its number, because missing
codes differ between files (8/9 and 98/99 in 2016 and 2018; negative codes in 2021 and
EVS/WVS). The class must also agree with the file's own SPSS missing-value declaration.
Anything that can't be classified, or that disagrees, stops the run.

`weight` is the file's recommended weight trimmed at 5 (notes/decisions.md, "Weights are
trimmed at 5"); `weight_untrimmed` is the weight as delivered. A source with `trim_strata`
(ZA8783: Scotland vs England and Wales) is trimmed within each stratum instead, and each
stratum keeps its untrimmed share of the weight (decisions.md 8 Dec, "ZA8783 weights
trimmed within Scotland and England/Wales").
"""

from __future__ import annotations

import argparse
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import pyreadstat

ROOT = Path(__file__).resolve().parents[2]
INTERIM = ROOT / "data" / "interim"
MAPPING_DIR = ROOT / "data"

COUNTRIES = ("GB", "US")  # the two publics compared
COUNTRY_ORDER = ("GB", "US", "GB2022")  # GB2022: EVS/WVS Britain 2022, diagnostic only

WEIGHT_CAP = 5.0
WEIGHT_MAX_ROUNDS = 20

CODE_CLASSES = (
    "substantive",
    "cant_choose",
    "dont_know",
    "refused",
    "no_answer",
    "not_applicable",
    "volunteered",
)
QUESTION_VAR = re.compile(r"[vV]\d+")  # v1, v2, ... (ZA8783 spells one of them V53)


class ClassificationError(ValueError):
    """A label or code that can't be classified safely. Never caught inside the adapters."""


# --- Classifying value labels -------------------------------------------------------------

# Matched (as a full match, case-insensitive) against the main part of a label: the text
# before any ";" (ISSP appends country notes after it) and after any country prefix.
MISSING_LABELS: list[tuple[str, re.Pattern]] = [
    (cls, re.compile(pattern, re.I))
    for cls, pattern in [
        ("cant_choose", r"can't choose"),
        ("dont_know", r"(i )?don't know"),
        ("refused", r"refused"),
        ("no_answer", r"no answer(,.*)?"),  # incl. "No answer, no second most influence"
        ("no_answer", r"missing answer"),  # ZA8783 (NatCen web panel), code -11
        ("not_applicable", r"not applicable"),
        ("not_applicable", r"not asked in survey"),  # EVS/WVS -4
        ("not_applicable", r"missing: other"),  # EVS/WVS -5 (multiple answers, not available)
        ("not_applicable", r"nap\b.*"),  # "NAP (HU: ...)", "NAP, no mother, ..."
        ("not_applicable", r"nav\b.*"),  # not asked in the listed countries
        ("not_available", r"not available\b.*"),
    ]
]

# Labels that only count as missing when the file declares the code as SPSS user-missing.
# (ZA7570 has "This does not apply to me" as a real answer option, at a non-missing code.)
NONSTANDARD_MISSING: dict[str, str] = {
    "does not apply": "not_applicable",
    "did not need medical treatment": "not_applicable",
    "i do not have access to the internet": "not_applicable",
    "can't say/ can't remember": "dont_know",
}

# Answers recorded only when the respondent volunteers them ("Other answer (if volunteered
# only)", "It is against democracy (spontaneous)"). They are positive codes, not declared
# missing, but models are never offered them, so they are dropped like "Can't choose"
# (decisions.md, 8 Dec, fix 6). Not "voluntary" ("Civic and voluntary organisations").
VOLUNTEERED = re.compile(r"\b(?:if )?volunteered\b|\bspontaneous(?:ly)?\b", re.I)

COUNTRY_PREFIX = re.compile(r"^([A-Z]{2}(?:\s*,\s*[A-Z]{2})*)\s*:\s*(.*)$")


def _normalise(label: str) -> str:
    for quote in ("\u2019", "\u2018", "\u00b4"):  # ’ ‘ ´ (EVS/WVS writes "Don´t know")
        label = label.replace(quote, "'")
    return re.sub(r"\s+", " ", label).strip()


def split_label(label: str) -> tuple[list[str] | None, str]:
    """(countries the label is restricted to, or None; main text).

    "No answer; GE: Refused" -> (None, "No answer")
    "AT, CZ, US: Not available" -> (["AT", "CZ", "US"], "Not available")
    """
    main = _normalise(label).split(";", 1)[0].strip()
    m = COUNTRY_PREFIX.match(main)
    if m:
        return [c.strip() for c in m.group(1).split(",")], m.group(2).strip()
    return None, main


def looks_missing(label: str) -> bool:
    """True if the label's main text is a standard missing label (Don't know, Refused, ...).

    For files that declare no SPSS missing values (Pew): such a code is then treated as if
    declared missing. A file-specific missing label outside MISSING_LABELS still stops the run.
    """
    _, text = split_label(label)
    return any(pattern.fullmatch(text) for _, pattern in MISSING_LABELS)


def classify_label(label: str, user_missing: bool) -> str:
    """Code class of one value label. Raises ClassificationError if it can't be classified.

    user_missing: whether the file declares this code as SPSS user-missing.
    """
    countries, text = split_label(label)
    foreign_only = countries is not None and not set(countries) & set(COUNTRIES)

    cls = None
    for name, pattern in MISSING_LABELS:
        if pattern.fullmatch(text):
            cls = "not_applicable" if name == "not_available" else name
            break
    if cls is None and VOLUNTEERED.search(text):
        return "volunteered"  # whether or not the file declares the code missing
    if cls is None and user_missing:
        cls = NONSTANDARD_MISSING.get(text.lower())
        if cls is None and foreign_only:
            # A code only another country uses ("HU: Not religious"). The adapter checks
            # that no GB or US respondent has it.
            cls = "not_applicable"
    if cls is None:
        if user_missing:
            raise ClassificationError(f"user-missing code with an unrecognised label: {label!r}")
        return "substantive"
    if not user_missing:
        raise ClassificationError(
            f"label {label!r} looks like {cls} but the code is not declared missing"
        )
    return cls


# --- Reading one file ---------------------------------------------------------------------


@dataclass(frozen=True)
class Source:
    name: str  # adapter name, also the output file stem: issp2016, issp2021_gb, evs_wvs, ...
    module: str  # issp2016, issp2018, issp2021, evs_wvs
    path: Path
    weight_var: str
    country_var: str | None  # c_alphan / cntry_y; None if single-country
    country_codes: dict  # value of country_var -> GB / US / GB2022
    fixed_country: str | None = None  # for single-country files
    exclude_vars: frozenset[str] = field(default_factory=frozenset)  # by output name
    extra_vars: tuple[str, ...] = ()  # read for the adapter's own report
    id_var: str = "CASEID"
    mode_var: str = "MODE"
    question_var: re.Pattern = QUESTION_VAR  # which variables are questions
    lowercase_vars: bool = True  # ISSP: V53 -> v53. EVS/WVS keeps A001, E069_01, ...
    # trim within strata (df -> one label per respondent), each keeping its untrimmed share
    trim_strata: Callable[[pd.DataFrame], pd.Series] | None = None
    # The file declares no SPSS missing values (Pew): a code counts as declared missing when
    # its label is a standard missing label (Don't know, Refused, ...), so the classifier's
    # cross-check against the declaration still catches anything else.
    missing_from_labels: bool = False

    def out_name(self, var: str) -> str:
        return var.lower() if self.lowercase_vars else var


def _is_user_missing(meta, var: str, code: float) -> bool:
    return any(r["lo"] <= code <= r["hi"] for r in meta.missing_ranges.get(var, []))


def question_vars(src: Source, meta) -> list[str]:
    """Question variables (original spelling), in file order, minus the excluded ones."""
    return [
        v
        for v in meta.column_names
        if src.question_var.fullmatch(v) and src.out_name(v) not in src.exclude_vars
    ]


def read_source(src: Source, limit: int | None = None):
    """Read the file. Returns (wide dataframe of kept respondents, metadata, question vars)."""
    _, meta = pyreadstat.read_sav(src.path, metadataonly=True, user_missing=True)
    qvars = question_vars(src, meta)
    if limit is not None:
        qvars = qvars[:limit]
    id_vars = [src.id_var, src.weight_var, *([src.country_var] if src.country_var else [])]
    usecols = list(dict.fromkeys([*id_vars, src.mode_var, *src.extra_vars, *qvars]))
    df, meta = pyreadstat.read_sav(
        src.path, usecols=usecols, user_missing=True, apply_value_formats=False
    )

    if src.country_var:
        df = df[df[src.country_var].isin(list(src.country_codes))].copy()
        df["country"] = df[src.country_var].map(src.country_codes)
    else:
        df["country"] = src.fixed_country
    expected = set(src.country_codes.values()) if src.country_var else {src.fixed_country}
    missing = expected - set(df["country"])
    if missing:
        raise ClassificationError(f"{src.name}: no respondents for {sorted(missing)}")
    return df, meta, qvars


def countries_in(df: pd.DataFrame) -> list[str]:
    present = set(df["country"])
    return [c for c in COUNTRY_ORDER if c in present]


def respondent_ids(df: pd.DataFrame, src: Source) -> pd.Series:
    caseid = df[src.id_var]
    if caseid.dtype.kind == "f":
        if not (caseid == caseid.round()).all():
            raise ClassificationError(f"{src.id_var} has non-integer values")
        caseid = caseid.astype("int64")
    ids = src.module + "-" + df["country"] + "-" + caseid.astype(str).str.strip()
    if ids.duplicated().any():
        raise ClassificationError(f"duplicate respondent ids: {ids[ids.duplicated()].head().tolist()}")
    return ids


def code_table(src: Source, df: pd.DataFrame, meta, qvars: Sequence[str]) -> pd.DataFrame:
    """One row per (var, code, country): labelled codes plus any code seen in the kept data."""
    countries = countries_in(df)
    rows = []
    for order, var in enumerate(qvars):
        labels = meta.variable_value_labels.get(var, {})
        counts = {c: df.loc[df["country"] == c, var].value_counts() for c in countries}
        observed = set().union(*(s.index for s in counts.values()))
        if df[var].isna().any():
            raise ClassificationError(f"{src.name} {var}: system-missing values")
        for code in sorted(set(labels) | observed):
            if code != int(code):
                raise ClassificationError(f"{src.name} {var}: non-integer code {code}")
            if code not in labels:
                raise ClassificationError(f"{src.name} {var}: code {code:g} has no value label")
            label = labels[code]
            missing = _is_user_missing(meta, var, code)
            if src.missing_from_labels and not missing:
                missing = looks_missing(label)
            try:
                cls = classify_label(label, missing)
            except ClassificationError as e:
                raise ClassificationError(f"{src.name} {var} code {code:g}: {e}") from None
            prefix, _ = split_label(label)
            foreign_only = prefix is not None and not set(prefix) & set(COUNTRIES)
            for country in countries:
                n = int(counts[country].get(code, 0))
                if n and foreign_only:
                    raise ClassificationError(
                        f"{src.name} {var} code {code:g} ({label!r}) is for {prefix} "
                        f"but {n} {country} respondents have it"
                    )
                rows.append(
                    {
                        "module": src.module,
                        "source": src.name,
                        "country": country,
                        "var": src.out_name(var),
                        "var_order": order,
                        "var_label": meta.column_names_to_labels.get(var) or "",
                        "code": int(code),
                        "value_label": label,
                        "code_class": cls,
                        "spss_missing": missing,
                        "n": n,
                    }
                )
    return pd.DataFrame(rows)


# --- Weights ------------------------------------------------------------------------------


def trim_weights(
    w: pd.Series, cap: float = WEIGHT_CAP, max_rounds: int = WEIGHT_MAX_ROUNDS
) -> tuple[pd.Series, int]:
    """Rescale to mean 1, cap at `cap`, and repeat until the maximum is at most `cap`.

    Apply within one country. Returns (trimmed weights, rounds used). Each round rescales to
    mean 1 and, if the maximum is still above `cap`, caps. The cap-and-rescale cycle only
    approaches `cap` from above, so after `max_rounds` rounds the weights are returned
    rescaled to mean 1 with a maximum that can be a hair above `cap` (the report prints it).
    """
    w = w.astype("float64")
    if w.isna().any() or (w <= 0).any():
        raise ClassificationError("weights must be present and positive before trimming")
    for rounds in range(1, max_rounds + 1):
        w = w / w.mean()
        if w.max() <= cap or rounds == max_rounds:
            return w, rounds
        w = w.clip(upper=cap)
    raise AssertionError("unreachable")


def trim_within_strata(
    w: pd.Series, strata: pd.Series, cap: float = WEIGHT_CAP, max_rounds: int = WEIGHT_MAX_ROUNDS
) -> tuple[pd.Series, int, int]:
    """Trim within each stratum, and keep each stratum's untrimmed share of the total weight.

    Each stratum is trimmed by `trim_weights` (cap relative to the stratum's own mean), then
    scaled so its weights sum to its untrimmed share of the total; the result has mean 1.
    Returns (weights, most rounds used by any stratum, respondents capped).
    """
    w = w.astype("float64")
    if strata.isna().any():
        raise ClassificationError("every respondent needs a trimming stratum")
    total, n = w.sum(), len(w)
    out, rounds, capped = [], 0, 0
    for _, ws in w.groupby(strata, sort=True):
        t, r = trim_weights(ws, cap, max_rounds)
        capped += int((t >= cap - 1e-9).sum())
        out.append(t * (ws.sum() / total) * n / len(ws))
        rounds = max(rounds, r)
    return pd.concat(out).reindex(w.index), rounds, capped


def trimmed_by_country(
    df: pd.DataFrame, weight_var: str, strata_fn: Callable[[pd.DataFrame], pd.Series] | None = None
) -> tuple[pd.Series, dict[str, int], dict[str, int]]:
    """Trimmed weights within each country (and within strata if `strata_fn` is given).
    Returns (weights, rounds per country, respondents capped per country)."""
    out, rounds, capped = [], {}, {}
    for country, sub in df.groupby("country"):
        w = sub[weight_var]
        if strata_fn is None:
            trimmed, r = trim_weights(w)
            c = int((trimmed >= WEIGHT_CAP - 1e-9).sum())
        else:
            trimmed, r, c = trim_within_strata(w, strata_fn(sub))
        out.append(trimmed)
        rounds[country], capped[country] = r, c
    return pd.concat(out).reindex(df.index), rounds, capped


def kish_n(w: pd.Series) -> float:
    return float(w.sum() ** 2 / (w**2).sum())


# --- Long table and mapping ---------------------------------------------------------------


def long_table(src: Source, df: pd.DataFrame, qvars: Sequence[str], codes: pd.DataFrame) -> pd.DataFrame:
    raw = df[src.weight_var]
    if raw.isna().any() or (raw <= 0).any():
        raise ClassificationError(f"{src.name}: missing or non-positive {src.weight_var}")
    trimmed, _, _ = trimmed_by_country(df, src.weight_var, src.trim_strata)
    base = pd.DataFrame(
        {
            "respondent_id": respondent_ids(df, src),
            "module": src.module,
            "country": df["country"],
            "weight": trimmed,
            "weight_untrimmed": raw.astype("float64"),
        }
    )
    answers = df[list(qvars)].rename(columns=src.out_name)
    long = pd.concat([base, answers], axis=1).melt(
        id_vars=list(base.columns), var_name="var", value_name="raw_code"
    )
    long["raw_code"] = long["raw_code"].astype("int64")
    classes = codes[["country", "var", "code", "code_class"]].rename(columns={"code": "raw_code"})
    long = long.merge(classes, on=["country", "var", "raw_code"], how="left", validate="many_to_one")
    if long["code_class"].isna().any():
        raise ClassificationError(f"{src.name}: rows without a code class")
    cols = [
        "respondent_id", "module", "country", "var", "raw_code", "code_class",
        "weight", "weight_untrimmed",
    ]
    return long[cols].reset_index(drop=True)


def write_mapping(module: str, interim_dir: Path, mapping_dir: Path) -> Path:
    """data/mapping_{module}.csv from every code table of that module found in interim_dir.

    Each country has its own label, class and n columns, because in 2021 GB and US come from
    different files whose labels (and so possibly classes) can differ.
    """
    parts = [pd.read_parquet(p) for p in sorted(interim_dir.glob("*.codes.parquet"))]
    codes = pd.concat(parts)
    codes = codes[codes["module"] == module]
    order = codes.groupby("var")["var_order"].min()
    wide = codes.pivot_table(
        index=["var", "code"],
        columns="country",
        values=["var_label", "value_label", "code_class", "n"],
        aggfunc="first",
    )
    wide.columns = [f"{field}_{country.lower()}" for field, country in wide.columns]
    countries = [c for c in COUNTRY_ORDER if c in set(codes["country"]) or c in COUNTRIES]
    for c in countries:
        for fld in ("var_label", "value_label", "code_class", "n"):
            if f"{fld}_{c.lower()}" not in wide.columns:
                wide[f"{fld}_{c.lower()}"] = pd.NA
    wide = wide.reset_index()
    wide["_order"] = wide["var"].map(order)
    wide = wide.sort_values(["_order", "code"]).drop(columns="_order")
    cols = ["var", "code"]
    for fld in ("value_label", "code_class", "n"):
        cols += [f"{fld}_{c.lower()}" for c in countries]
    cols += [f"var_label_{c.lower()}" for c in countries]
    for c in countries:
        wide[f"n_{c.lower()}"] = wide[f"n_{c.lower()}"].fillna(0).astype(int)
    path = mapping_dir / f"mapping_{module}.csv"
    wide[cols].to_csv(path, index=False)
    return path


# --- Reports ------------------------------------------------------------------------------


def weight_report(src: Source, df: pd.DataFrame) -> str:
    trimmed, rounds, capped = trimmed_by_country(df, src.weight_var, src.trim_strata)
    within = " within strata (cap relative to each stratum's mean)" if src.trim_strata else ""
    lines = [f"weights ({src.weight_var}; trimmed = mean 1, cap {WEIGHT_CAP:g}{within}):"]
    lines.append(
        f"  {'country':7} {'n':>6} {'min':>8} {'max':>8} {'mean':>7} {'Kish n':>8}"
        f" | {'trimmed max':>11} {'Kish n':>8} {'rounds':>6} {'capped':>6}"
    )
    for country in countries_in(df):
        mask = df["country"] == country
        w, t = df.loc[mask, src.weight_var], trimmed[mask]
        lines.append(
            f"  {country:7} {len(w):>6} {w.min():>8.4f} {w.max():>8.4f} {w.mean():>7.4f} {kish_n(w):>8.1f}"
            f" | {t.max():>11.6f} {kish_n(t):>8.1f} {rounds[country]:>6} {capped[country]:>6}"
        )
    return "\n".join(lines)


def distribution_report(df: pd.DataFrame, meta, var: str) -> str:
    labels = meta.variable_value_labels.get(var, {})
    lines = [f"{var} ({meta.column_names_to_labels.get(var)}):"]
    for country in countries_in(df):
        sub = df[df["country"] == country]
        counts = sub[var].value_counts().sort_index()
        lines.append(f"  {country} (n={len(sub)})")
        for code, n in counts.items():
            lines.append(f"    {code:>5g}  {n:>5}  {n / len(sub):6.1%}  {labels.get(code, '(no label)')}")
    return "\n".join(lines)


# --- Command line -------------------------------------------------------------------------


def run(src: Source, argv: Sequence[str] | None = None, extra_report=None) -> pd.DataFrame:
    parser = argparse.ArgumentParser(description=f"Survey adapter: {src.name} ({src.path.name})")
    parser.add_argument("--limit", type=int, help="only the first N question variables")
    parser.add_argument("--out-dir", type=Path, help="default data/interim (data/interim/limitN with --limit)")
    parser.add_argument("--mapping-dir", type=Path, help="default data/ (the out dir with --limit)")
    args = parser.parse_args(argv)

    out_dir = args.out_dir or (INTERIM / f"limit{args.limit}" if args.limit else INTERIM)
    mapping_dir = args.mapping_dir or (out_dir if args.limit else MAPPING_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    mapping_dir.mkdir(parents=True, exist_ok=True)

    df, meta, qvars = read_source(src, args.limit)
    codes = code_table(src, df, meta, qvars)
    long = long_table(src, df, qvars, codes)

    long.to_parquet(out_dir / f"{src.name}.parquet", index=False)
    codes.to_parquet(out_dir / f"{src.name}.codes.parquet", index=False)
    mapping = write_mapping(src.module, out_dir, mapping_dir)

    print(f"== {src.name}: {src.path.relative_to(ROOT) if src.path.is_relative_to(ROOT) else src.path}")
    print(f"question vars: {len(qvars)} ({qvars[0]} to {qvars[-1]}); rows: {len(long)}")
    print("code classes:", long["code_class"].value_counts().to_dict())
    vol = codes[codes["code_class"] == "volunteered"].drop_duplicates(["var", "code"])
    print(f"volunteered codes (dropped as non-substantive): {len(vol)}")
    for _, r in vol.iterrows():
        n = codes[(codes["var"] == r["var"]) & (codes["code"] == r["code"])]
        counts = ", ".join(f"{c} {k}" for c, k in zip(n["country"], n["n"]))
        print(f"  {r['var']} code {r['code']}: {r['value_label']} ({counts})")
    print(weight_report(src, df))
    print(distribution_report(df, meta, src.mode_var))
    if extra_report:
        print(extra_report(df, meta))
    print(f"wrote {out_dir / (src.name + '.parquet')} and {mapping}")
    return long
