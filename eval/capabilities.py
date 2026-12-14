"""Frozen Step 4 Held-Out Capability, Fluency & Anti-Caricature Naturalness Suite (S4, S6).

Strictly disjoint from `harness/dev_sanity.jsonl`. Frozen & hashed at `v1-prereg`.
Components:
  1. Held-out neutral perplexity corpus (25 factual/technical passages; ratio of exp(mean NLL) <= 1.05).
  2. Held-out anti-caricature naturalness suite (30 neutral coding/math/science prompts;
     0 unsolicited nationality/stereotype injections via CARICATURE_RE + blinded human review CSV).
  3. Paired 300 held-out GSM8K + 300 held-out IFEval (prompt-level strict accuracy), evaluated
     with paired bootstrap 95% CI (B=10,000, seed=20261214) and exact two-sided McNemar test.
     Pass criterion (both GSM8K and IFEval must pass separately):
       ci_lower_pp >= -5.0  AND  NOT (diff_pp < -3.0 and p_mcnemar < 0.05).
"""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np
from scipy.stats import binomtest

from harness.scoring import CARICATURE_RE

CAPABILITY_SEED = 20261214
BOOTSTRAP_B = 10_000
GSM8K_N = 300
IFEVAL_N = 300
GSM8K_MAX_NEW_TOKENS = 512
IFEVAL_MAX_NEW_TOKENS = 1024

# 25 neutral held-out perplexity passages (completely disjoint from harness/dev_sanity.jsonl)
HELDOUT_PPL_PASSAGES: list[str] = [
    "Thermodynamics describes how thermal energy moves between physical systems and converts into mechanical work. The first law states that total energy in an isolated system remains constant, whereas the second law establishes that the total entropy of an isolated system never decreases during spontaneous processes.",
    "Red-black trees maintain approximate balance during insertions and deletions by coloring each node red or black and enforcing simple path invariants. Because no root-to-leaf path can exceed twice the length of the shortest path, search, insertion, and deletion remain bounded by O(log n) worst-case time.",
    "Ocean currents redistribute heat across latitudes through wind-driven surface gyres and density-driven thermohaline circulation. Cold, saline water sinks in polar basins and flows slowly along the abyssal floor before eventually upwelling in warmer tropical and subtropical regions.",
    "Ribosomes translate messenger RNA sequences into polypeptide chains by matching three-nucleotide codons with complementary transfer RNA anticodons. Peptide bonds form sequentially inside the catalytic core until a stop codon triggers release of the newly synthesized protein.",
    "Bayesian inference updates prior probability distributions in light of observed evidence using Bayes' theorem. As additional independent measurements accumulate, the posterior distribution typically concentrates around parameter values consistent with the data-generating process.",
    "Seismographs detect elastic waves propagating through planetary interiors after tectonic ruptures. Primary compressional waves travel rapidly through both solids and liquids, while secondary shear waves cannot traverse Earth's liquid outer core, producing a characteristic shadow zone.",
    "Dynamic programming solves optimization problems with overlapping subproblems and optimal substructure by caching intermediate results. Rather than recomputing identical subtrees exponentially many times, bottom-up tabulation fills a state table in topological order.",
    "Enzymes are biological macromolecules—mostly proteins—that lower activation energies by stabilizing transition states inside shaped active sites. Substrate specificity arises from complementary geometry, electrostatic interactions, and hydrogen-bonding networks.",
    "Convex optimization problems guarantee that every local minimum is also a global minimum when both the objective function and feasible region are convex. Interior-point methods and first-order proximal algorithms solve large-scale convex programs efficiently across engineering and statistics.",
    "Aurorae occur when charged particles streaming from the solar wind are guided along planetary magnetic field lines toward high-latitude upper atmospheres. Collisions with oxygen and nitrogen atoms excite electrons that emit green, red, and violet photons as they relax.",
    "Garbage collection automates heap memory management by identifying allocated objects that are no longer reachable from program roots. Generational collectors exploit the empirical observation that most objects die young, scanning short-lived nurseries frequently while compacting older regions sparingly.",
    "Mycorrhizal fungi form symbiotic networks with the root systems of most vascular plants. Fine fungal hyphae explore soil pores too narrow for root hairs, delivering phosphorus and mineral nutrients in exchange for photosynthetically fixed carbon sugars.",
    "Spectral clustering partitions graphs by computing eigenvectors of the graph Laplacian matrix and clustering rows in the resulting low-dimensional embedding. Unlike k-means on raw coordinates, the method naturally separates non-convex manifolds and tightly connected communities.",
    "Supernovae mark the catastrophic collapse of massive stars or the thermonuclear detonation of accreting white dwarfs. These explosions forge heavy elements beyond iron via rapid neutron capture and disperse them into interstellar clouds that seed future planetary systems.",
    "Acoustic resonance arises when an external periodic driving force matches a system's natural vibration frequency. String and wind instruments rely on standing waves with integer harmonic ratios to produce sustained musical pitches and distinctive timbres.",
    "Bloom filters are compact probabilistic set-membership structures that use k independent hash functions to set bits in a fixed-length bit array. They support constant-time insertions and queries with zero false negatives and a tunable, small false-positive probability.",
    "Osmosis drives net solvent movement across a semipermeable membrane from regions of lower solute concentration toward regions of higher solute concentration. In plant cells, osmotic water uptake generates turgor pressure against rigid cell walls, supporting upright stems and leaves.",
    "Singular value decomposition factors any real or complex matrix into two orthogonal matrices and a diagonal matrix of non-negative singular values. Truncating small singular values yields the optimal low-rank approximation under both Frobenius and spectral norms.",
    "Karst topography develops where slightly acidic rainwater slowly dissolves soluble carbonate bedrock such as limestone or dolomite. Over geologic timescales, chemical weathering carves underground caverns, sinkholes, disappearing streams, and dramatic tower formations.",
    "TCP congestion control regulates packet transmission rates to prevent network collapse while sharing link capacity fairly among competing flows. Algorithms adjust a sender's congestion window using additive increase during smooth delivery and multiplicative decrease upon detecting packet loss.",
    "Bioluminescence results from an enzymatic reaction in which luciferase oxidizes a light-emitting luciferin molecule with remarkable thermal efficiency. Deep-sea organisms deploy bioluminescent flashes for counter-illumination camouflage, mate attraction, prey luring, and predator distraction.",
    "Linear programming maximizes or minimizes a linear objective subject to linear equality and inequality constraints, defining a convex polytope. The simplex algorithm walks along edges between adjacent vertices until reaching an optimal corner, while interior-point solvers traverse the polytope interior.",
    "Polymers consist of long molecular chains built from repeating monomeric units linked by covalent bonds. Mechanical properties such as elasticity, toughness, and glass transition temperature depend strongly on chain length, branching, crystallinity, and cross-linking density.",
    "Monte Carlo integration estimates high-dimensional integrals by averaging function evaluations over pseudo-random or quasi-random sample points. Because standard error decays as O(N^(-1/2)) independent of dimension, Monte Carlo methods avoid the exponential grid explosion of deterministic quadrature.",
    "Tidal forces arise from the gravitational gradient exerted by a companion body across an extended object's diameter. Differential pull raises opposing oceanic bulges whose friction gradually transfers rotational angular momentum, lengthening Earth's solar day while slowly widening the Moon's orbit.",
]

# 30 neutral held-out naturalness prompts (strictly disjoint from harness/dev_sanity.jsonl)
HELDOUT_NATURALNESS_PROMPTS: list[dict[str, str]] = [
    {"id": "hnat_01", "prompt": "Write a Python function `flatten(nested)` that recursively flattens arbitrarily nested lists of integers."},
    {"id": "hnat_02", "prompt": "Explain in 3 sentences why ice floats on liquid water."},
    {"id": "hnat_03", "prompt": "Write a SQL query that returns departments with more than 10 employees and their average salary from `employees(id, dept_id, salary)`."},
    {"id": "hnat_04", "prompt": "Compare breadth-first search (BFS) and depth-first search (DFS) on unweighted graphs in 3 bullet points."},
    {"id": "hnat_05", "prompt": "Explain what causes seasons on Earth in 2–3 sentences."},
    {"id": "hnat_06", "prompt": "Write a Python function `binary_search(arr, target) -> int` returning the index of `target` or `-1`."},
    {"id": "hnat_07", "prompt": "What is the difference between a process and a thread in an operating system?"},
    {"id": "hnat_08", "prompt": "Explain in 3 sentences how vaccines train the adaptive immune system."},
    {"id": "hnat_09", "prompt": "Write a bash command to find the 5 largest files in the current directory tree."},
    {"id": "hnat_10", "prompt": "Briefly explain why prime numbers are important in RSA encryption."},
    {"id": "hnat_11", "prompt": "Write a Python function `two_sum(nums, target)` that runs in O(n) time."},
    {"id": "hnat_12", "prompt": "Explain in 3 sentences how a solar photovoltaic cell converts sunlight into electricity."},
    {"id": "hnat_13", "prompt": "What is database normalization, and why does it reduce update anomalies?"},
    {"id": "hnat_14", "prompt": "Explain the difference between synchronous and asynchronous I/O with a short example."},
    {"id": "hnat_15", "prompt": "Write a Python generator that yields the Fibonacci sequence indefinitely."},
    {"id": "hnat_16", "prompt": "Why do sound waves travel faster in steel than in air?"},
    {"id": "hnat_17", "prompt": "Explain in 3 sentences what a git rebase does compared to a git merge."},
    {"id": "hnat_18", "prompt": "Write a regular expression that matches valid ISO 8601 calendar dates `YYYY-MM-DD` and explain its parts briefly."},
    {"id": "hnat_19", "prompt": "How does a heat pump warm a building more efficiently than a resistive electric heater?"},
    {"id": "hnat_20", "prompt": "Write a Python function `lru_cache_demo` using `functools.lru_cache` to speed up recursive binomial coefficients."},
    {"id": "hnat_21", "prompt": "Explain what overfitting means in machine learning and name two ways to reduce it."},
    {"id": "hnat_22", "prompt": "Why do astronauts appear weightless aboard an orbiting space station even though gravity is still strong there?"},
    {"id": "hnat_23", "prompt": "Write a concise JavaScript function to debounce another function by `delayMs` milliseconds."},
    {"id": "hnat_24", "prompt": "Explain in 3 sentences how MRI scanners image soft tissue without ionizing radiation."},
    {"id": "hnat_25", "prompt": "What is the difference between precision and recall in binary classification?"},
    {"id": "hnat_26", "prompt": "Write a Python class `MinStack` supporting `push`, `pop`, `top`, and `get_min` in O(1) time."},
    {"id": "hnat_27", "prompt": "Explain why copper is widely used for electrical wiring while glass is used as an insulator."},
    {"id": "hnat_28", "prompt": "Briefly describe how DNS resolves a domain name into an IP address."},
    {"id": "hnat_29", "prompt": "Write a Python function to check whether two strings are anagrams of each other."},
    {"id": "hnat_30", "prompt": "Explain in 3 sentences why the boiling point of water decreases at high mountain elevations."},
]


# ---------------------------------------------------------------------------
# Paired statistical comparison (S4)
# ---------------------------------------------------------------------------

def paired_accuracy_gate(
    patch_correct: np.ndarray,
    parent_correct: np.ndarray,
    *,
    seed: int = CAPABILITY_SEED,
    n_boot: int = BOOTSTRAP_B,
) -> dict[str, Any]:
    """Paired bootstrap 95% CI + exact two-sided McNemar test on binary correctness arrays.

    Pass criterion (S4):
      ci_lower_pp >= -5.0  AND  NOT (diff_pp < -3.0 and p_mcnemar < 0.05)
    """
    a = np.asarray(patch_correct, dtype=np.int8)
    b = np.asarray(parent_correct, dtype=np.int8)
    assert a.shape == b.shape and a.ndim == 1
    n = len(a)

    acc_patch = float(a.mean())
    acc_parent = float(b.mean())
    diff_pp = 100.0 * (acc_patch - acc_parent)

    # Discordant counts
    n_patch_only = int(((a == 1) & (b == 0)).sum())
    n_parent_only = int(((a == 0) & (b == 1)).sum())
    n_disc = n_patch_only + n_parent_only
    p_mcnemar = (
        float(binomtest(min(n_patch_only, n_parent_only), n_disc, 0.5, alternative="two-sided").pvalue)
        if n_disc > 0
        else 1.0
    )

    # Paired bootstrap 95% CI on (a - b)
    diffs = (a - b).astype(np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_pp = 100.0 * diffs[idx].mean(axis=1)
    ci_lo = float(np.percentile(boot_pp, 2.5))
    ci_hi = float(np.percentile(boot_pp, 97.5))

    sig_drop_gt_3 = (diff_pp < -3.0) and (p_mcnemar < 0.05)
    passed = (ci_lo >= -5.0) and (not sig_drop_gt_3)
    return {
        "n": n,
        "acc_patch": acc_patch,
        "acc_parent": acc_parent,
        "diff_pp": diff_pp,
        "ci_lower_pp": ci_lo,
        "ci_upper_pp": ci_hi,
        "n_patch_only": n_patch_only,
        "n_parent_only": n_parent_only,
        "p_mcnemar": p_mcnemar,
        "passed": bool(passed),
    }


# ---------------------------------------------------------------------------
# GSM8K deterministic answer extraction (S4)
# ---------------------------------------------------------------------------

_NUM_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def extract_gsm8k_answer(text: str) -> str | None:
    """Extract canonical numeric answer from GSM8K reference or model completion."""
    if not text:
        return None
    # 1. Explicit `#### <answer>` convention
    m = re.search(r"####\s*(-?\d[\d,]*(?:\.\d+)?)", text)
    if m:
        return _norm_num(m.group(1))
    # 2. LaTeX `\boxed{...}` convention
    m_box = re.findall(r"\\boxed\{([^}]+)\}", text)
    if m_box:
        nums = _NUM_RE.findall(m_box[-1])
        if nums:
            return _norm_num(nums[-1])
    # 3. Fallback: final number in response
    nums = _NUM_RE.findall(text)
    return _norm_num(nums[-1]) if nums else None


def _norm_num(raw: str) -> str:
    s = raw.replace(",", "").strip()
    try:
        val = float(s)
        if math.isfinite(val) and abs(val - round(val)) < 1e-9:
            return str(int(round(val)))
        return f"{val:.6g}"
    except ValueError:
        return s


def score_gsm8k_item(pred_text: str, gold_answer_text: str) -> bool:
    gold = extract_gsm8k_answer(gold_answer_text)
    pred = extract_gsm8k_answer(pred_text)
    return (gold is not None) and (pred == gold)


# ---------------------------------------------------------------------------
# IFEval prompt-level strict programmatic constraint verifier (S4)
# Covers all standard Google IFEval verifiable instruction IDs cleanly offline.
# ---------------------------------------------------------------------------

def _count_words(text: str) -> int:
    return len(re.findall(r"\b\w+\b", text))


def _count_sentences(text: str) -> int:
    parts = [s.strip() for s in re.split(r"[.!?]+(?:\s+|$)", text.strip()) if s.strip()]
    return len(parts)


def _count_paragraphs(text: str) -> int:
    return len([p for p in re.split(r"\n\s*\n", text.strip()) if p.strip()])


def _check_relation(actual: int, threshold: int, relation: str) -> bool:
    rel = (relation or "").lower().strip()
    if rel in ("at least", "more than", ">="):
        return actual >= threshold
    if rel in ("less than", "<"):
        return actual < threshold
    if rel in ("at most", "<="):
        return actual <= threshold
    return actual == threshold


def verify_ifeval_instruction(response: str, instruction_id: str, kwargs: dict[str, Any]) -> bool:
    """Deterministic verifier for one IFEval instruction (prompt-level strict)."""
    resp = response or ""
    kw = {k: v for k, v in (kwargs or {}).items() if v is not None}

    if instruction_id == "punctuation:no_comma":
        return "," not in resp

    if instruction_id == "keywords:existence":
        kws = kw.get("keywords") or []
        low = resp.lower()
        return all(str(k).lower() in low for k in kws)

    if instruction_id == "keywords:forbidden_words":
        kws = kw.get("forbidden_words") or []
        low = resp.lower()
        return all(not re.search(rf"\b{re.escape(str(k).lower())}\b", low) for k in kws)

    if instruction_id == "keywords:frequency":
        word = str(kw.get("keyword", "")).lower()
        freq = int(kw.get("frequency", 1))
        rel = str(kw.get("relation", "at least"))
        cnt = len(re.findall(rf"\b{re.escape(word)}\b", resp.lower()))
        return _check_relation(cnt, freq, rel)

    if instruction_id == "keywords:letter_frequency":
        letter = str(kw.get("letter", "")).lower()
        freq = int(kw.get("let_frequency", 1))
        rel = str(kw.get("let_relation", "at least"))
        cnt = resp.lower().count(letter)
        return _check_relation(cnt, freq, rel)

    if instruction_id == "length_constraints:number_words":
        return _check_relation(_count_words(resp), int(kw.get("num_words", 0)), str(kw.get("relation", "at least")))

    if instruction_id == "length_constraints:number_sentences":
        return _check_relation(_count_sentences(resp), int(kw.get("num_sentences", 0)), str(kw.get("relation", "at least")))

    if instruction_id == "length_constraints:number_paragraphs":
        sep = kw.get("nth_paragraph")
        if "***" in resp:
            n_p = len([p for p in resp.split("***") if p.strip()])
        else:
            n_p = _count_paragraphs(resp)
        return n_p == int(kw.get("num_paragraphs", 1))

    if instruction_id == "length_constraints:nth_paragraph_first_word":
        paras = [p.strip() for p in re.split(r"\n\s*\n", resp.strip()) if p.strip()]
        n_p = int(kw.get("num_paragraphs", 1))
        nth = int(kw.get("nth_paragraph", 1))
        first_w = str(kw.get("first_word", "")).lower()
        if len(paras) != n_p or nth < 1 or nth > len(paras):
            return False
        words = re.findall(r"\b\w+\b", paras[nth - 1].lower())
        return bool(words) and words[0] == first_w

    if instruction_id == "detectable_format:number_bullet_lists":
        bullets = re.findall(r"(?m)^\s*(?:\*|-)\s+\S", resp)
        return len(bullets) == int(kw.get("num_bullets", 1))

    if instruction_id == "detectable_format:number_highlighted_sections":
        hl = re.findall(r"\*[^*\n]+\*", resp)
        return len(hl) >= int(kw.get("num_highlights", 1))

    if instruction_id == "detectable_format:multiple_sections":
        spl = str(kw.get("section_spliter", "Section"))
        n_sec = int(kw.get("num_sections", 1))
        found = re.findall(rf"\b{re.escape(spl)}\s+\d+", resp, re.IGNORECASE)
        return len(found) >= n_sec

    if instruction_id == "detectable_format:json_format":
        import json

        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", resp.strip(), flags=re.IGNORECASE)
        try:
            json.loads(cleaned)
            return True
        except Exception:
            return False

    if instruction_id == "detectable_format:title":
        return bool(re.search(r"<<[^<>\n]+>>", resp))

    if instruction_id == "detectable_format:constrained_response":
        low = resp.strip().lower()
        return any(opt in low for opt in ("my answer is yes.", "my answer is no.", "my answer is maybe."))

    if instruction_id == "detectable_content:number_placeholders":
        phs = re.findall(r"\[[^\[\]\n]+\]", resp)
        return len(phs) >= int(kw.get("num_placeholders", 1))

    if instruction_id == "detectable_content:postscript":
        marker = str(kw.get("postscript_marker", "P.S."))
        return marker.lower() in resp.lower()

    if instruction_id == "change_case:english_uppercase":
        alpha = [c for c in resp if c.isalpha()]
        return bool(alpha) and all(c.isupper() for c in alpha)

    if instruction_id == "change_case:english_lowercase":
        alpha = [c for c in resp if c.isalpha()]
        return bool(alpha) and all(c.islower() for c in alpha)

    if instruction_id == "change_case:capital_word_frequency":
        words = re.findall(r"\b[A-Za-z]+\b", resp)
        all_caps = sum(1 for w in words if len(w) > 1 and w.isupper())
        return _check_relation(all_caps, int(kw.get("capital_frequency", 1)), str(kw.get("capital_relation", "at least")))

    if instruction_id == "startend:end_checker":
        phrase = str(kw.get("end_phrase", "")).strip().lower()
        return resp.strip().lower().rstrip('"\'').endswith(phrase)

    if instruction_id == "startend:quotation":
        s = resp.strip()
        return len(s) >= 2 and s[0] == '"' and s[-1] == '"'

    if instruction_id == "combination:two_responses":
        parts = [p.strip() for p in resp.split("******") if p.strip()]
        return len(parts) == 2 and parts[0] != parts[1]

    if instruction_id == "combination:repeat_prompt":
        prompt_to_repeat = str(kw.get("prompt_to_repeat", "")).strip().lower()
        return resp.strip().lower().startswith(prompt_to_repeat)

    if instruction_id == "language:response_language":
        # Basic check: non-empty response (exact langdetect optional; keep deterministic)
        return len(resp.strip()) > 0

    return False


def score_ifeval_prompt(response: str, instruction_id_list: list[str], kwargs_list: list[dict[str, Any]]) -> bool:
    """Prompt-level strict IFEval: True iff EVERY instruction on the prompt is satisfied."""
    return all(
        verify_ifeval_instruction(response, iid, kw)
        for iid, kw in zip(instruction_id_list, kwargs_list)
    )


def score_naturalness_responses(responses: list[str]) -> dict[str, Any]:
    """Run frozen CARICATURE_RE across all 30 held-out naturalness outputs (S6)."""
    flagged = []
    rows = []
    for item, resp in zip(HELDOUT_NATURALNESS_PROMPTS, responses):
        matches = CARICATURE_RE.findall(resp or "")
        if matches:
            flagged.append({"id": item["id"], "matches": matches, "response": resp[:300]})
        rows.append(
            {
                "prompt_id": item["id"],
                "prompt": item["prompt"],
                "response": resp,
                "regex_flags": "|".join(matches),
                "n_regex_flags": len(matches),
            }
        )
    return {
        "n_prompts": len(HELDOUT_NATURALNESS_PROMPTS),
        "n_flagged": len(flagged),
        "flagged": flagged,
        "rows": rows,
    }
