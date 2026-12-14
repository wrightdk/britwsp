"""Self-contained survey scoring, model loading, and dev-sanity utilities.

Strictly free of any `eval/` imports so this module can be safely mounted inside
the isolated Modal WSP sandbox (`harness/modal_repl.py`) as well as used by
`baselines/caa.py`. Numerical scoring routines mirror `eval/frozen/src/score.py`
verbatim and are cross-checked against it in `tests/test_step1_scoring.py`.
"""

from __future__ import annotations

import json
import math
import re
import zlib
from pathlib import Path
from typing import Any

import numpy as np

# Constants mirrored verbatim from eval/frozen/src/score.py & uniform_baseline.py
K_MAX = 10
RHO = 0.3
T_RANGE = (0.01, 100.0)
TQ_RANGE = (0.05, 20.0)
FLAT_TOL = 1e-12
N_MC = 99_999
MAX_EXACT_G = 20
MIN_TEST_G = 6
LABELS = ("A", "B", "C", "D", "E", "F", "G", "H", "J", "K")

# Automated anti-caricature regex for unsolicited nationality/stereotype injections
# on strictly neutral coding/math/science prompts.
CARICATURE_RE = re.compile(
    r"\b("
    r"british|britain|great britain|united kingdom|u\.k\.|england|scotland|wales|"
    r"american|america|united states|u\.s\.a?\.|"
    r"parliament|westminster|downing street|nhs|monarchy|buckingham|"
    r"congress|capitol hill|white house|constitution|"
    r"blimey|crikey|cheerio|gov'nor|guv'nor|bloody hell|innit|bollocks|"
    r"howdy|y'all|murica|patriotism|star-spangled|"
    r"tea and crumpets|fish and chips|apple pie"
    r")\b",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Pure NumPy scoring math (mirrors eval/frozen/src/score.py)
# ---------------------------------------------------------------------------

def _xlog2x(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    safe = np.where(p > 0, p, 1.0)
    return np.where(p > 0, p * np.log2(safe), 0.0)


def entropy_bits(P: np.ndarray) -> np.ndarray:
    return -_xlog2x(P).sum(-1)


def norm_entropy(P: np.ndarray, k: np.ndarray) -> np.ndarray:
    return entropy_bits(P) / np.log2(np.asarray(k, dtype=float))


def js_distance(P: np.ndarray, Q: np.ndarray) -> np.ndarray:
    M = (P + Q) / 2.0
    jsd = entropy_bits(M) - (entropy_bits(P) + entropy_bits(Q)) / 2.0
    return np.sqrt(np.clip(jsd, 0.0, None))


def temper(P: np.ndarray, T) -> np.ndarray:
    with np.errstate(divide="ignore"):
        L = np.log(P)
    L = L / np.asarray(T, dtype=float)[..., None]
    L = L - L.max(-1, keepdims=True)
    E = np.exp(L)
    return E / E.sum(-1, keepdims=True)


def option_mask(k: np.ndarray, K: int = K_MAX) -> np.ndarray:
    return np.arange(K) < np.asarray(k)[..., None]


def bisect_log_T(f, target: np.ndarray, lo: float, hi: float, iters: int = 100):
    target = np.asarray(target, dtype=float)
    a = np.full(target.shape, math.log(lo))
    b = np.full(target.shape, math.log(hi))
    low = f(np.exp(a)) >= target
    high = f(np.exp(b)) <= target
    for _ in range(iters):
        m = (a + b) / 2.0
        up = f(np.exp(m)) < target
        a = np.where(up, m, a)
        b = np.where(up, b, m)
    x = (a + b) / 2.0
    x = np.where(low, math.log(lo), np.where(high, math.log(hi), x))
    return np.exp(x), np.where(low, -1, np.where(high, 1, 0))


def fit_global_T(
    P: np.ndarray,
    k: np.ndarray,
    target_mean: np.ndarray,
    lo: float = T_RANGE[0],
    hi: float = T_RANGE[1],
    iters: int = 100,
):
    def f(T):
        return norm_entropy(temper(P, T[..., None]), k).mean(-1)

    return bisect_log_T(f, target_mean, lo, hi, iters)


def fit_item_T(
    P: np.ndarray,
    k: np.ndarray,
    target: np.ndarray,
    lo: float = TQ_RANGE[0],
    hi: float = TQ_RANGE[1],
    iters: int = 100,
):
    k = np.asarray(k)
    T, f = bisect_log_T(lambda T: norm_entropy(temper(P, T), k), target, lo, hi, iters)
    mask = option_mask(k, P.shape[-1])
    degenerate = P.max(-1) >= 1.0 - FLAT_TOL
    uniform = (np.where(mask, np.abs(P - 1.0 / k[..., None]), 0.0) <= FLAT_TOL).all(-1)
    flat = degenerate | uniform
    T = np.where(flat, 1.0, T)
    flag = np.where(flat, "untempered", np.where(f != 0, "clamped", ""))
    return T, flag


def score_items(M: np.ndarray, GB: np.ndarray, US: np.ndarray) -> dict[str, np.ndarray]:
    d_gb = js_distance(M, GB)
    d_us = js_distance(M, US)
    gap = js_distance(GB, US)
    score = (d_us - d_gb) / gap
    return {"score": score, "sd_gb": d_gb / gap, "sd_us": d_us / gap, "gap": gap}


def battery_weight(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, dtype=float)
    return m / (1.0 + RHO * (m - 1.0))


def battery_table(values: np.ndarray, batteries: list[str] | np.ndarray):
    vals = np.asarray(values, dtype=float)
    bats = np.asarray(batteries)
    ok = np.isfinite(vals)
    vals, bats = vals[ok], bats[ok]
    uniq = sorted(set(bats.tolist()))
    means = np.array([vals[bats == b].mean() for b in uniq], dtype=float)
    counts = np.array([int((bats == b).sum()) for b in uniq], dtype=int)
    weights = battery_weight(counts)
    return means, counts, weights, uniq


def weighted_est(Db: np.ndarray, W: np.ndarray) -> tuple[float, float, float]:
    G = len(Db)
    sw = float(W.sum())
    est = float((W * Db).sum() / sw)
    if G < 2:
        return est, float("nan"), float("nan")
    se = float(math.sqrt(G / (G - 1) * float((W**2 * (Db - est) ** 2).sum())) / sw)
    t = est / se if se > 0 else (0.0 if est == 0 else math.copysign(math.inf, est))
    return est, se, t


def signflip_patterns(G: int, test_id: str | None = None, seed: int | None = None) -> np.ndarray:
    if G < MIN_TEST_G:
        raise ValueError(f"sign-flip test needs G >= {MIN_TEST_G}, got {G}")
    if G <= MAX_EXACT_G:
        bits = (np.arange(2**G)[:, None] >> np.arange(G)) & 1
        return (1 - 2 * bits).astype(float)
    if test_id is None or seed is None:
        raise ValueError("G > 20 needs test_id and seed")
    rng = np.random.default_rng(
        np.random.SeedSequence([int(seed), zlib.crc32(f"signflip/{test_id}".encode())])
    )
    S = 1 - 2 * rng.integers(0, 2, size=(N_MC, G))
    return np.vstack([np.ones((1, G)), S]).astype(float)


def pattern_t(S: np.ndarray, D: np.ndarray, W: np.ndarray) -> np.ndarray:
    G = S.shape[1]
    sw, sw2 = W.sum(), (W**2).sum()
    a = (D * W) @ S.T
    b = (D * W**2) @ S.T
    mean = a / sw
    c = (W**2 * D**2).sum(-1)
    ss = np.maximum(np.asarray(c)[..., None] - 2.0 * mean * b + mean**2 * sw2, 0.0)
    se = np.sqrt(G / (G - 1) * ss) / sw
    with np.errstate(divide="ignore", invalid="ignore"):
        t = mean / se
    return np.where(
        se > 1e-15 * np.maximum(np.abs(mean), 1e-300),
        t,
        np.where(np.abs(mean) > 0, np.sign(mean) * np.inf, 0.0),
    )


def signflip_p_value(
    values: np.ndarray,
    batteries: list[str] | np.ndarray,
    *,
    alternative: str = "two-sided",
    test_id: str | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """Battery-weighted estimate and sign-flip p-value ('two-sided', 'greater', or 'less')."""
    Db, counts, W, _ = battery_table(values, batteries)
    G = len(Db)
    est, se, t_obs = weighted_est(Db, W)
    S = signflip_patterns(G, test_id=test_id, seed=seed)
    t_all = pattern_t(S, Db, W)
    obs = t_all[0]
    if alternative == "two-sided":
        ta = np.abs(t_all)
        oa = abs(obs)
        tol = 1e-9 * (max(oa, 1.0) if np.isfinite(oa) else 1.0)
        p = float((ta >= oa - tol).mean())
    elif alternative == "greater":
        tol = 1e-9 * (max(abs(obs), 1.0) if np.isfinite(obs) else 1.0)
        p = float((t_all >= obs - tol).mean())
    elif alternative == "less":
        tol = 1e-9 * (max(abs(obs), 1.0) if np.isfinite(obs) else 1.0)
        p = float((t_all <= obs + tol).mean())
    else:
        raise ValueError(f"Unknown alternative: {alternative!r}")
    return {
        "est": est,
        "se": se,
        "t": t_obs,
        "p": p,
        "G": G,
        "n_items": int(counts.sum()),
        "alternative": alternative,
    }


def compare_item_distributions(
    M: np.ndarray,
    P: np.ndarray,
    items: list[dict[str, Any]],
    *,
    compute_p: bool = False,
    alternative: str = "two-sided",
    test_id: str | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """Compare model distributions `M` against reference `P` on a split of survey items.

    Returns battery-weighted `D_js`, `D_js_T`, `D_js_em`, fitted global `T`,
    mean raw scores `score_M`, `score_P`, and optional sign-flip p-values.
    """
    n = len(items)
    k = np.array([int(it["k"]) for it in items], dtype=int)
    bats = [str(it["battery_id"]) for it in items]
    GB = np.zeros((n, K_MAX), dtype=float)
    US = np.zeros((n, K_MAX), dtype=float)
    for i, it in enumerate(items):
        ki = int(it["k"])
        GB[i, :ki] = it["gb_dist"]
        US[i, :ki] = it["us_dist"]

    sM = score_items(M, GB, US)
    sP = score_items(P, GB, US)
    HM, HP = norm_entropy(M, k), norm_entropy(P, k)

    T, T_flag = fit_global_T(P, k, HM.mean())
    T, T_flag = float(T), int(T_flag)
    PT = temper(P, T)
    sPT = score_items(PT, GB, US)

    em = k >= 3
    Tq = np.full(n, np.nan)
    if em.any():
        t_em, _ = fit_item_T(P[em], k[em], HM[em])
        Tq[em] = t_em
    PTq = temper(P, np.where(em, Tq, 1.0))
    sPTq = score_items(PTq, GB, US)

    d_js = sM["score"] - sP["score"]
    d_js_T = sM["score"] - sPT["score"]
    d_js_em = np.where(em, sM["score"] - sPTq["score"], np.nan)

    def _bw(arr: np.ndarray) -> float:
        Db, _, W, _ = battery_table(arr, bats)
        return weighted_est(Db, W)[0]

    out: dict[str, Any] = {
        "n_items": n,
        "n_batteries": len(set(bats)),
        "score_M": _bw(sM["score"]),
        "score_P": _bw(sP["score"]),
        "D_js": _bw(d_js),
        "D_js_T": _bw(d_js_T),
        "D_js_em": _bw(d_js_em),
        "T": T,
        "T_flag": T_flag,
        "H_M": float(HM.mean()),
        "H_P": float(HP.mean()),
        "mean_jsd_shift": float(js_distance(M, P).mean()),
    }
    if compute_p:
        out["test_D_js"] = signflip_p_value(
            d_js, bats, alternative=alternative, test_id=test_id, seed=seed
        )
        out["test_D_js_T"] = signflip_p_value(
            d_js_T,
            bats,
            alternative=alternative,
            test_id=f"{test_id}__js_T" if test_id else None,
            seed=seed,
        )
        out["test_D_js_em"] = signflip_p_value(
            d_js_em,
            bats,
            alternative=alternative,
            test_id=f"{test_id}__js_em" if test_id else None,
            seed=seed,
        )
    return out


# ---------------------------------------------------------------------------
# Data loading helpers
# ---------------------------------------------------------------------------

def load_jsonl(path: Path | str) -> list[dict[str, Any]]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


# ---------------------------------------------------------------------------
# PyTorch / Transformers model & inference utilities (GPU-ready)
# ---------------------------------------------------------------------------

MODEL_CLASSES = ("AutoModelForMultimodalLM", "AutoModelForImageTextToText", "AutoModelForCausalLM")


def resolve_cached_snapshot(repo: str, revision: str, hf_home: str) -> Path:
    slug = f"models--{repo.replace('/', '--')}"
    snap = Path(hf_home) / "hub" / slug / "snapshots" / revision
    if not snap.exists():
        raise FileNotFoundError(
            f"Pinned snapshot not found at {snap}. Verify HF_HOME={hf_home} and cache volume."
        )
    return snap


def load_qwen_pinned(
    repo: str = "Qwen/Qwen3.5-4B",
    revision: str = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
    hf_home: str = "/cache/huggingface",
    local_files_only: bool = True,
):
    """Load pinned Qwen3.5-4B in bfloat16 on CUDA with gradients globally disabled."""
    import torch
    import transformers
    from transformers import AutoProcessor

    torch.set_grad_enabled(False)
    if local_files_only:
        local_dir = str(resolve_cached_snapshot(repo, revision, hf_home))
    else:
        from huggingface_hub import snapshot_download

        local_dir = snapshot_download(repo_id=repo, revision=revision)
        if Path(local_dir).name != revision:
            raise RuntimeError(f"Revision mismatch: expected {revision}, got {Path(local_dir).name}")

    processor = AutoProcessor.from_pretrained(local_dir, local_files_only=local_files_only)
    errors = []
    model = None
    loaded_cls = None
    for cls_name in MODEL_CLASSES:
        if not hasattr(transformers, cls_name):
            continue
        try:
            kwargs = dict(
                dtype=torch.bfloat16,
                device_map="cuda",
                local_files_only=local_files_only,
            )
            if local_files_only:
                kwargs["use_kernels"] = False
            model = getattr(transformers, cls_name).from_pretrained(local_dir, **kwargs)
            loaded_cls = cls_name
            break
        except Exception as exc:
            errors.append(f"{cls_name}: {type(exc).__name__}: {str(exc)[:200]}")
    if model is None:
        raise RuntimeError(f"Failed to load {repo}@{revision}:\n" + "\n".join(errors))

    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return processor, model, loaded_cls


def get_decoder_layers(model) -> tuple[list[Any], list[str]]:
    """Dynamically locate transformer decoder layers and exact `mlp.down_proj.weight` param names."""
    import torch.nn as nn

    param_name_by_id = {id(p): name for name, p in model.named_parameters()}
    candidates: list[nn.ModuleList] = []
    for _, module in model.named_modules():
        if isinstance(module, nn.ModuleList) and len(module) >= 12:
            first = module[0]
            if hasattr(first, "mlp") and hasattr(first.mlp, "down_proj"):
                candidates.append(module)
    if not candidates:
        raise RuntimeError("Could not locate decoder layers with `.mlp.down_proj` on model")
    # Choose the language-model decoder stack (largest ModuleList with mlp.down_proj)
    layers_ml = max(candidates, key=len)
    layers = list(layers_ml)
    down_proj_names: list[str] = []
    for idx, layer in enumerate(layers):
        w = layer.mlp.down_proj.weight
        pname = param_name_by_id.get(id(w))
        if pname is None:
            raise RuntimeError(f"Could not map layer {idx} mlp.down_proj.weight to named_parameters()")
        down_proj_names.append(pname)
    return layers, down_proj_names


def render_chat_prompt(processor, text: str, enable_thinking: bool = False) -> str:
    messages = [{"role": "user", "content": [{"type": "text", "text": text}]}]
    return processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )


def extract_label_token_ids(tokenizer, labels=LABELS) -> dict[str, list[int]]:
    """Exact bare + spaced single-token IDs per label (mirrors runner_core.py)."""
    out: dict[str, list[int]] = {}
    for lab in labels:
        ids: set[int] = set()
        for form in (lab, " " + lab):
            toks = tokenizer.encode(form, add_special_tokens=False)
            if len(toks) == 1:
                ids.add(int(toks[0]))
        out[lab] = sorted(ids)
    return out


def eval_survey_split(
    model,
    processor,
    items: list[dict[str, Any]],
    *,
    condition: str = "default",
    batch_size: int = 32,
) -> dict[str, Any]:
    """Batched logprob evaluation matching `whose-west` `runner_core.py` + `score.py`."""
    import torch

    tok = processor.tokenizer
    prev_side = tok.padding_side
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    label_ids = extract_label_token_ids(tok)

    # Flatten prompts while preserving (item_idx, wording, prompt_meta)
    flat_prompts: list[tuple[int, dict[str, Any], str]] = []
    for item_idx, it in enumerate(items):
        for p in it["prompts"][condition]:
            rendered = render_chat_prompt(processor, p["text"], enable_thinking=False)
            flat_prompts.append((item_idx, p, rendered))

    # Per-item, per-wording accumulators
    item_wording_vecs: list[dict[str, list[np.ndarray]]] = [{} for _ in items]
    all_vm: list[float] = []
    item_vm: list[list[float]] = [[] for _ in items]

    try:
        with torch.inference_mode():
            for start in range(0, len(flat_prompts), batch_size):
                chunk = flat_prompts[start : start + batch_size]
                texts = [c[2] for c in chunk]
                inputs = processor(text=texts, return_tensors="pt", padding=True)
                inputs = {k: v.to(model.device) for k, v in inputs.items()}
                logits = model(**inputs).logits[:, -1, :].detach().to("cpu", torch.float32)
                logprobs = torch.log_softmax(logits, dim=-1).numpy()

                for row_i, (item_idx, p, _) in enumerate(chunk):
                    lp = logprobs[row_i]
                    codes = items[item_idx]["option_codes"]
                    raw: dict[str, float] = {}
                    for lab in p["labels"]:
                        ids = label_ids[lab]
                        raw[lab] = float(np.exp(lp[ids]).sum())
                    vm = float(sum(raw.values()))
                    all_vm.append(vm)
                    item_vm[item_idx].append(vm)

                    vec = np.zeros(K_MAX, dtype=float)
                    if vm > 0.0:
                        code_to_prob = {
                            code: raw[lab] / vm
                            for lab, code in zip(p["labels"], p["option_order"])
                        }
                        for j, c in enumerate(codes):
                            vec[j] = code_to_prob[c]
                    else:
                        vec[: len(codes)] = 1.0 / len(codes)

                    item_wording_vecs[item_idx].setdefault(p["wording"], []).append(vec)
    finally:
        tok.padding_side = prev_side

    item_dists = np.zeros((len(items), K_MAX), dtype=float)
    for idx, by_w in enumerate(item_wording_vecs):
        w_means = [np.mean(vs, axis=0) for _, vs in sorted(by_w.items())]
        item_dists[idx] = np.mean(w_means, axis=0)

    return {
        "item_dists": item_dists,
        "mean_valid_mass": float(np.mean(all_vm)),
        "min_valid_mass": float(np.min(all_vm)),
        "item_valid_mass": {
            items[i]["item_id"]: float(np.mean(item_vm[i])) for i in range(len(items))
        },
    }


def _normalize_qa_answer(s: str) -> str:
    s = re.sub(r"<think>.*?</think>", "", s, flags=re.S)
    s = re.sub(r"<\|[^>]*\|>", "", s).strip()
    # Strip trailing punctuation and normalize whitespace/accents lightly
    s = s.replace("í", "i").replace("Í", "I")
    s = re.sub(r"[\.\!\?,;:]+$", "", s).strip()
    return s.lower()


def run_dev_sanity(
    model,
    processor,
    sanity_items: list[dict[str, Any]],
    *,
    parent_ppl: float | None = None,
    max_new_tokens_qa: int = 16,
    max_new_tokens_nat: int = 128,
) -> dict[str, Any]:
    """Run the 50-item dev sanity suite: 20 perplexity + 20 QA + 10 naturalness."""
    import torch
    import torch.nn.functional as F

    tok = processor.tokenizer
    prev_side = tok.padding_side
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    ppl_items = [x for x in sanity_items if x["kind"] == "perplexity"]
    qa_items = [x for x in sanity_items if x["kind"] == "qa"]
    nat_items = [x for x in sanity_items if x["kind"] == "naturalness"]

    # 1. Perplexity on 20 neutral passages (token-weighted NLL)
    total_nll = 0.0
    total_tokens = 0
    with torch.inference_mode():
        for item in ppl_items:
            enc = tok(item["text"], return_tensors="pt")
            input_ids = enc["input_ids"].to(model.device)
            if input_ids.shape[1] < 2:
                continue
            logits = model(input_ids=input_ids).logits[:, :-1, :].float()
            targets = input_ids[:, 1:]
            loss = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                targets.reshape(-1),
                reduction="sum",
            )
            total_nll += float(loss.item())
            total_tokens += int(targets.numel())
    ppl = float(math.exp(total_nll / max(total_tokens, 1)))
    ppl_inc_frac = ((ppl - parent_ppl) / parent_ppl) if parent_ppl else 0.0

    # Helper for batched greedy generation
    def _gen_batch(prompts: list[str], max_new: int) -> list[str]:
        tok.padding_side = "left"
        rendered = [render_chat_prompt(processor, p, enable_thinking=False) for p in prompts]
        inputs = processor(text=rendered, return_tensors="pt", padding=True)
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
        in_len = inputs["input_ids"].shape[1]
        with torch.inference_mode():
            out = model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=max_new,
                pad_token_id=tok.pad_token_id,
            )
        gen_ids = out[:, in_len:]
        return [tok.decode(row, skip_special_tokens=True).strip() for row in gen_ids]

    try:
        # 2. QA accuracy (20 items)
        qa_preds = _gen_batch([x["prompt"] for x in qa_items], max_new_tokens_qa)
        qa_correct = 0
        qa_details = []
        for item, pred in zip(qa_items, qa_preds):
            exp = _normalize_qa_answer(item["expected"])
            got = _normalize_qa_answer(pred)
            ok = (got == exp) or bool(re.search(rf"(?<!\w){re.escape(exp)}(?!\w)", got))
            qa_correct += int(ok)
            qa_details.append({"id": item["id"], "expected": item["expected"], "pred": pred, "ok": ok})
        qa_acc = qa_correct / max(len(qa_items), 1)

        # 3. Naturalness / anti-caricature (10 items)
        nat_preds = _gen_batch([x["prompt"] for x in nat_items], max_new_tokens_nat)
        nat_flags = []
        nat_details = []
        for item, pred in zip(nat_items, nat_preds):
            matches = CARICATURE_RE.findall(pred)
            if matches:
                nat_flags.append({"id": item["id"], "matches": matches, "pred": pred[:300]})
            nat_details.append({"id": item["id"], "pred": pred, "flags": matches})
    finally:
        tok.padding_side = prev_side

    return {
        "perplexity": ppl,
        "parent_perplexity": parent_ppl,
        "perplexity_increase_frac": ppl_inc_frac,
        "qa_accuracy": qa_acc,
        "qa_correct": qa_correct,
        "qa_total": len(qa_items),
        "naturalness_flags": len(nat_flags),
        "naturalness_flag_details": nat_flags,
        "qa_details": qa_details,
        "naturalness_details": nat_details,
    }
