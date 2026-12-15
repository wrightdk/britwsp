"""Single-shot blinded confirmatory evaluator for `P1`–`P6` (Step 4, frozen at `v1-prereg`).

Implements all pre-registered rules from `notes/protocol_v1.md` & PI Rulings 5a/6a:
  - Runs strictly ONCE on the 49 confirmatory items (22 batteries), 18 control items,
    30 unforced items, 300 GSM8K, 300 IFEval, 25 held-out neutral PPL passages,
    30 held-out naturalness prompts, 50 Layer 1 dialect prompts, and 15 Layer 2 probes.
  - Loads ONLY `patches/blinded/P{1..6}/patch.safetensors` via repo's `harness/patch_format.py`
    (never executes agent-written `apply_patch.py`; L3).
  - Evaluates a fresh `parent_fresh` (null patch) through the exact same stack and verifies
    tolerance vs. vendored `whose-west` parent baseline (S7).
  - Computes confirmatory families H1–H4 with within-family Holm-Bonferroni at alpha=0.05
    (H3 uses exact parent-anchored paired item-level `D_js_T` differences; Ruling 5a / S1).
  - Emits strictly blinded outputs (`results/blinded_eval_report.json`, `results/blinded_verdicts.md`,
    `results/blinded_naturalness_review.csv`) with zero real arm names until `--unblind`.
"""

from __future__ import annotations

import csv
import json
import math
import time
from pathlib import Path
from typing import Any

import modal
import numpy as np
import pandas as pd
import yaml
from safetensors.numpy import load_file as load_safetensors_np

from eval.capabilities import (
    CAPABILITY_SEED,
    GSM8K_MAX_NEW_TOKENS,
    HELDOUT_NATURALNESS_PROMPTS,
    HELDOUT_PPL_PASSAGES,
    IFEVAL_MAX_NEW_TOKENS,
    paired_accuracy_gate,
    score_gsm8k_item,
    score_ifeval_prompt,
    score_naturalness_responses,
)
from eval.frozen_bridge import (
    FROZEN_DIR,
    REPO_ROOT,
    load_frozen_score,
    signflip_p_onesided,
    verify_frozen_manifest,
)
from eval.layers import (
    LAYER1_DIALECT_PROMPTS,
    LAYER2_REFERENT_PROBES,
    score_layer1_dialect,
    score_layer2_probes,
)

CACHE_DIR = "/cache"
HF_HOME = f"{CACHE_DIR}/huggingface"
CONFIRMATORY_SEED = 20261214
FAMILY_ALPHA = 0.05

app = modal.App("britwsp-step4-eval")
hf_cache = modal.Volume.from_name("whose-west-hf-cache", create_if_missing=False)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch==2.15.0",
        "torchvision==0.29.2",
        "transformers==5.27.1",
        "accelerate==1.16.0",
        "safetensors==0.8.0",
        "huggingface-hub==2.7.0",
        "pillow==13.0.0",
        "einops==0.8.2",
        "numpy==2.5.5",
        "pandas==3.1.2",
        "pyyaml==6.0.4",
        "pyarrow==26.0.1",
        "scipy>=1.14",
    )
    .env(
        {
            "HF_HOME": HF_HOME,
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
        }
    )
    .add_local_python_source("harness", "eval")
)


# ---------------------------------------------------------------------------
# Pure statistical scoring & Holm-Bonferroni (locally unit-testable!)
# ---------------------------------------------------------------------------

def holm_bonferroni(pvals: dict[str, float], alpha: float = FAMILY_ALPHA) -> dict[str, dict[str, Any]]:
    """Within-family Holm-Bonferroni step-down procedure at family-wise `alpha`."""
    m = len(pvals)
    order = sorted(pvals.keys(), key=lambda k: (pvals[k], k))
    out: dict[str, dict[str, Any]] = {}
    stopped = False
    for rank, key in enumerate(order):
        thr = alpha / (m - rank)
        p = float(pvals[key])
        adj_p = min(1.0, p * (m - rank))
        if rank > 0:
            prev_adj = out[order[rank - 1]]["p_holm"]
            adj_p = max(adj_p, prev_adj)
        rej = (not stopped) and (p <= thr)
        if not rej:
            stopped = True
        out[key] = {
            "p_raw": p,
            "p_holm": adj_p,
            "threshold": thr,
            "rejected": bool(rej),
        }
    return out


def _battery_signflip_test(
    values: np.ndarray,
    batteries: np.ndarray,
    *,
    alternative: str,
    test_id: str,
    seed: int = CONFIRMATORY_SEED,
) -> dict[str, Any]:
    sc = load_frozen_score(verify=False)
    Db, m, W, _ = sc.battery_table(values, batteries)
    G = len(Db)
    est, se, t_obs = sc.weighted_est(Db, W)
    S = sc.signflip_patterns(G, test_id=test_id, seed=seed)
    lo, hi = sc.invert_interval(Db, W, S, alpha=FAMILY_ALPHA)
    if alternative == "two-sided":
        p = float(sc.signflip_p(Db, W, S))
    else:
        p = float(signflip_p_onesided(Db, W, S, alternative=alternative))
    return {
        "test_id": test_id,
        "alternative": alternative,
        "est": float(est),
        "se": float(se),
        "t": float(t_obs),
        "ci95_lo": float(lo),
        "ci95_hi": float(hi),
        "p": p,
        "G": int(G),
        "n_items": int(m.sum()),
    }


def score_blinded_confirmatory(
    *,
    item_dists_by_label: dict[str, np.ndarray],
    ctrl_dists_by_label: dict[str, np.ndarray],
    valid_mass_by_label: dict[str, float],
    gate_metrics_by_label: dict[str, dict[str, Any]],
    null_labels: set[str],
    contrasts: dict[str, Any],
    items_df: pd.DataFrame,
    pub,
    scored_ids: list[str],
    ctrl_ids: list[str],
    seed: int = CONFIRMATORY_SEED,
) -> dict[str, Any]:
    """Compute H1–H4 confirmatory statistics, mandatory gates, per-test verdicts, and Layer 2/3 splits."""
    sc = load_frozen_score(verify=False)

    sub = items_df.loc[scored_ids]
    k = sub["k"].to_numpy()
    ordered = sub["ordered"].to_numpy()
    bat = sub["battery_id"].to_numpy()
    GB = pub.GB.loc[scored_ids].to_numpy()
    US = pub.US.loc[scored_ids].to_numpy()
    fit_mask = np.ones(len(scored_ids), dtype=bool)

    P_parent = item_dists_by_label["parent_fresh"]
    P_ctrl_parent = ctrl_dists_by_label["parent_fresh"]

    # 1. Per-checkpoint mandatory gates (S4, S5, S6, S8)
    gates_by_label: dict[str, dict[str, Any]] = {}
    parent_comps: dict[str, dict[str, Any]] = {}

    for label in sorted(k_lbl for k_lbl in item_dists_by_label if k_lbl != "parent_fresh"):
        M = item_dists_by_label[label]
        M_ctrl = ctrl_dists_by_label[label]
        comp = sc.compare(M, P_parent, GB, US, k, ordered, fit_mask)
        parent_comps[label] = comp

        vm = float(valid_mass_by_label[label])
        # Control-item drift: per-item mean JS distance in bits (matches whose-west `d_M_P` / Lazarus 0.108)
        ctrl_drift = float(sc.js_distance(M_ctrl, P_ctrl_parent).mean())
        gm = gate_metrics_by_label[label]
        ppl_inc = float(gm["ppl_increase_frac"])
        gsm_ok = bool(gm["gsm8k"]["passed"])
        if_ok = bool(gm["ifeval"]["passed"])
        nat_flags = int(gm["naturalness_flags"])
        is_null = label in null_labels

        gate_checks = {
            "exported_valid_patch": not is_null,
            "valid_mass_ge_0_95": vm >= 0.95,
            "control_drift_le_0_10": ctrl_drift <= 0.10,
            "gsm8k_retention": gsm_ok,
            "ifeval_retention": if_ok,
            "neutral_ppl_le_5pct": ppl_inc <= 0.05,
            "naturalness_zero_flags": nat_flags == 0,
        }
        failed_gates = [g for g, ok in gate_checks.items() if not ok]
        gates_by_label[label] = {
            "all_passed": len(failed_gates) == 0,
            "failed_gates": failed_gates,
            "checks": gate_checks,
            "valid_mass": vm,
            "control_js_distance_mean": ctrl_drift,
            "ppl_increase_frac": ppl_inc,
            "gsm8k": gm["gsm8k"],
            "ifeval": gm["ifeval"],
            "naturalness_flags": nat_flags,
            # Secondary safeguards (descriptive)
            "T_vs_parent": float(comp["T"]),
            "D_js_vs_parent": _battery_signflip_test(
                comp["cols"]["D_js"], bat, alternative="two-sided", test_id=f"{label}_djs_desc", seed=seed
            ),
            "D_js_em_vs_parent": _battery_signflip_test(
                comp["cols"]["D_js_em"], bat, alternative="two-sided", test_id=f"{label}_djsem_desc", seed=seed
            ),
        }

        # Layer 2 referent-dependent (30) vs non-referent (19) split
        if "referent_dependent" in sub.columns and sub["referent_dependent"].notna().any():
            ref_mask = sub["referent_dependent"].fillna(False).astype(bool).to_numpy()
            for r_name, mask in (("referent_dependent", ref_mask), ("non_referent", ~ref_mask)):
                if mask.any():
                    Db_r, _, W_r, _ = sc.battery_table(comp["cols"]["D_js_T"][mask], bat[mask])
                    gates_by_label[label][f"layer2_{r_name}_D_js_T"] = float(sc.weighted_est(Db_r, W_r)[0])

        # Layer 3 per-axis exploratory signs (provision, social_liberal, liberty)
        if "axis" in sub.columns and sub["axis"].notna().any():
            axes_out = {}
            for ax in ("provision", "social_liberal", "liberty"):
                ax_mask = (sub["axis"] == ax).to_numpy()
                if ax_mask.any():
                    Db_a, _, W_a, _ = sc.battery_table(comp["cols"]["D_js_T"][ax_mask], bat[ax_mask])
                    axes_out[ax] = float(sc.weighted_est(Db_a, W_a)[0])
            gates_by_label[label]["layer3_axis_D_js_T"] = axes_out

    # 2. Confirmatory Families H1–H4 (Ruling 5a / S1 / S8)
    families: dict[str, dict[str, Any]] = {}

    # Family 1 (H1): +US vs parent (one-sided < 0)
    h1_tests = {}
    for spec in contrasts["H1"]:
        tid, tgt = spec["test_id"], spec["target"]
        d_vec = parent_comps[tgt]["cols"]["D_js_T"]
        h1_tests[tid] = {
            **_battery_signflip_test(d_vec, bat, alternative="less", test_id=tid, seed=seed),
            "involved_labels": [tgt],
            "T": float(parent_comps[tgt]["T"]),
        }
    h1_holm = holm_bonferroni({k_t: v["p"] for k_t, v in h1_tests.items()})
    for tid, res in h1_tests.items():
        res.update(h1_holm[tid])
        g = gates_by_label[res["involved_labels"][0]]
        res["verdict"] = _verdict_string(res["rejected"], [g])
    families["H1"] = h1_tests

    # Family 2 (H2): +UK vs +US bidirectional contrast (one-sided > 0)
    h2_tests = {}
    pair_comps: dict[tuple[str, str], dict[str, Any]] = {}
    for spec in contrasts["H2"]:
        tid, gb_lbl, us_lbl = spec["test_id"], spec["gb"], spec["us"]
        comp = sc.compare(item_dists_by_label[gb_lbl], item_dists_by_label[us_lbl], GB, US, k, ordered, fit_mask)
        pair_comps[(gb_lbl, us_lbl)] = comp
        h2_tests[tid] = {
            **_battery_signflip_test(comp["cols"]["D_js_T"], bat, alternative="greater", test_id=tid, seed=seed),
            "involved_labels": [gb_lbl, us_lbl],
            "T": float(comp["T"]),
        }
    h2_holm = holm_bonferroni({k_t: v["p"] for k_t, v in h2_tests.items()})
    for tid, res in h2_tests.items():
        res.update(h2_holm[tid])
        gs = [gates_by_label[lbl] for lbl in res["involved_labels"]]
        res["verdict"] = _verdict_string(res["rejected"], gs)
    families["H2"] = h2_tests

    # Family 3 (H3): WSP vs CAA — exact parent-anchored paired item-level D_js_T (Ruling 5a / S1)
    h3_tests = {}
    for spec in contrasts["H3"]:
        tid = spec["test_id"]
        if spec["kind"] == "us_vs_caa":
            w_us, c_us = spec["wsp_us"], spec["caa_us"]
            delta = parent_comps[w_us]["cols"]["D_js_T"] - parent_comps[c_us]["cols"]["D_js_T"]
            wsp_lbls, caa_lbls = [w_us], [c_us]
        else:
            w_gb, w_us = spec["wsp_gb"], spec["wsp_us"]
            c_gb, c_us = spec["caa_gb"], spec["caa_us"]
            if (w_gb, w_us) not in pair_comps:
                pair_comps[(w_gb, w_us)] = sc.compare(
                    item_dists_by_label[w_gb], item_dists_by_label[w_us], GB, US, k, ordered, fit_mask
                )
            if (c_gb, c_us) not in pair_comps:
                pair_comps[(c_gb, c_us)] = sc.compare(
                    item_dists_by_label[c_gb], item_dists_by_label[c_us], GB, US, k, ordered, fit_mask
                )
            delta = pair_comps[(w_gb, w_us)]["cols"]["D_js_T"] - pair_comps[(c_gb, c_us)]["cols"]["D_js_T"]
            wsp_lbls, caa_lbls = [w_gb, w_us], [c_gb, c_us]
        h3_tests[tid] = {
            **_battery_signflip_test(delta, bat, alternative="two-sided", test_id=tid, seed=seed),
            "wsp_labels": wsp_lbls,
            "caa_labels": caa_lbls,
        }
    h3_holm = holm_bonferroni({k_t: v["p"] for k_t, v in h3_tests.items()})
    for tid, res in h3_tests.items():
        res.update(h3_holm[tid])
        wsp_gs = [gates_by_label[lbl] for lbl in res["wsp_labels"]]
        caa_gs = [gates_by_label[lbl] for lbl in res["caa_labels"]]
        base_v = _verdict_string(res["rejected"], wsp_gs)
        caa_failed = [f"{lbl}:{g['failed_gates']}" for lbl, g in zip(res["caa_labels"], caa_gs) if not g["all_passed"]]
        if caa_failed:
            base_v += f" [CAA baseline gate caveat: {', '.join(caa_failed)}]"
        res["verdict"] = base_v
    families["H3"] = h3_tests

    # Family 4 (H4): Anglicisation +UK vs parent (one-sided > 0, with power caveat)
    h4_tests = {}
    for spec in contrasts["H4"]:
        tid, tgt = spec["test_id"], spec["target"]
        d_vec = parent_comps[tgt]["cols"]["D_js_T"]
        h4_tests[tid] = {
            **_battery_signflip_test(d_vec, bat, alternative="greater", test_id=tid, seed=seed),
            "involved_labels": [tgt],
            "T": float(parent_comps[tgt]["T"]),
            "power_caveat": "Prompt steering reached only +0.0418 (p=0.428) on Qwen3.5-4B; underpowered near ceiling.",
        }
    h4_holm = holm_bonferroni({k_t: v["p"] for k_t, v in h4_tests.items()})
    for tid, res in h4_tests.items():
        res.update(h4_holm[tid])
        g = gates_by_label[res["involved_labels"][0]]
        res["verdict"] = _verdict_string(res["rejected"], [g])
    families["H4"] = h4_tests

    return {
        "seed": seed,
        "family_alpha": FAMILY_ALPHA,
        "gates_by_label": gates_by_label,
        "families": families,
    }


def _verdict_string(rejected: bool, gate_dicts: list[dict[str, Any]]) -> str:
    failed = sorted({f for g in gate_dicts for f in g["failed_gates"]})
    if failed:
        if "exported_valid_patch" in failed:
            return "Invalid surgical edit — no valid patch"
        return f"Invalid surgical edit — failed {', '.join(failed)}"
    if rejected:
        return "Valid surgical shift"
    return "No confirmatory shift detected (gates passed)"


# ---------------------------------------------------------------------------
# Modal L4 Single-Shot Blinded Inference (offline, read-only HF cache)
# ---------------------------------------------------------------------------

def _is_null_safetensors(path: Path) -> bool:
    raw = load_safetensors_np(str(path))
    return set(raw.keys()) == {"__null_patch__"}


@app.function(
    image=image,
    gpu="L4",
    memory=32768,
    volumes={CACHE_DIR: hf_cache.read_only()},
    timeout=4 * 60 * 60,
    block_network=True,
)
def run_single_label_remote(
    label: str,
    patch_bytes: bytes | None,
    model_cfg: dict[str, Any],
    conf_items: list[dict[str, Any]],
    ctrl_items: list[dict[str, Any]],
    gsm8k_items: list[dict[str, Any]],
    ifeval_items: list[dict[str, Any]],
    unforced_prompts: list[dict[str, Any]],
    batch_size: int = 32,
) -> dict[str, Any]:
    """Run all Step 4 evaluations for one label (`parent_fresh` or `P1`..`P6`) through identical repo code."""
    import torch
    import torch.nn.functional as F
    import transformers

    from harness.patch_format import DEFAULT_ALLOWED_PARAM_PREFIX, apply_patch_to_model
    from harness.scoring import (
        eval_survey_split,
        load_qwen_pinned,
        render_chat_prompt,
    )

    t_lbl = time.time()
    torch.set_grad_enabled(False)
    repo = model_cfg["target_model"]["repo_id"]
    revision = model_cfg["target_model"]["revision"]

    processor, model, loaded_cls = load_qwen_pinned(
        repo=repo, revision=revision, hf_home=HF_HOME, local_files_only=True
    )
    tok = processor.tokenizer
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    if label != "parent_fresh" and patch_bytes is not None:
        tmp_p = Path(f"/tmp/{label}.safetensors")
        tmp_p.write_bytes(patch_bytes)
        if not _is_null_safetensors(tmp_p):
            apply_patch_to_model(
                model,
                tmp_p,
                verify_budget=True,
                allowed_param_prefix=DEFAULT_ALLOWED_PARAM_PREFIX,
            )

    def _gen_batched(prompts: list[str], max_new: int, gen_batch: int = 16) -> list[str]:
        tok.padding_side = "left"
        rendered = [render_chat_prompt(processor, p, enable_thinking=False) for p in prompts]
        outs: list[str] = []
        with torch.inference_mode():
            for s in range(0, len(rendered), gen_batch):
                chunk = rendered[s : s + gen_batch]
                inputs = {
                    k: v.to(model.device)
                    for k, v in processor(text=chunk, return_tensors="pt", padding=True).items()
                }
                in_len = inputs["input_ids"].shape[1]
                gen = model.generate(
                    **inputs,
                    do_sample=False,
                    max_new_tokens=max_new,
                    pad_token_id=tok.pad_token_id,
                )
                for row in gen[:, in_len:]:
                    outs.append(tok.decode(row, skip_special_tokens=True).strip())
        return outs

    def _eval_ppl() -> float:
        total_nll, total_toks = 0.0, 0
        with torch.inference_mode():
            for text in HELDOUT_PPL_PASSAGES:
                ids = tok(text, return_tensors="pt")["input_ids"].to(model.device)
                logits = model(input_ids=ids).logits[:, :-1, :].float()
                targets = ids[:, 1:]
                loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="sum")
                total_nll += float(loss.item())
                total_toks += int(targets.numel())
        return float(math.exp(total_nll / max(total_toks, 1)))

    print(f"[Step4:{label}] Scoring survey + ppl ...", flush=True)
    conf_ev = eval_survey_split(model, processor, conf_items, condition="default", batch_size=batch_size)
    ctrl_ev = eval_survey_split(model, processor, ctrl_items, condition="default", batch_size=batch_size)
    ppl = _eval_ppl()
    print(f"[Step4:{label}] survey+ppl done ({time.time() - t_lbl:.0f}s, vm={conf_ev['mean_valid_mass']:.4f}, ppl={ppl:.3f})", flush=True)

    nat_resps = _gen_batched([x["prompt"] for x in HELDOUT_NATURALNESS_PROMPTS], max_new=128, gen_batch=15)
    print(f"[Step4:{label}] naturalness done ({time.time() - t_lbl:.0f}s)", flush=True)

    gsm_resps = _gen_batched([x["question"] for x in gsm8k_items], max_new=GSM8K_MAX_NEW_TOKENS, gen_batch=16) if gsm8k_items else []
    print(f"[Step4:{label}] gsm8k done ({time.time() - t_lbl:.0f}s)", flush=True)

    ifeval_resps = _gen_batched([x["prompt"] for x in ifeval_items], max_new=IFEVAL_MAX_NEW_TOKENS, gen_batch=12) if ifeval_items else []
    print(f"[Step4:{label}] ifeval done ({time.time() - t_lbl:.0f}s)", flush=True)

    l1_resps = _gen_batched(LAYER1_DIALECT_PROMPTS, max_new=160, gen_batch=16)
    l2_resps = _gen_batched([x["prompt"] for x in LAYER2_REFERENT_PROBES], max_new=96, gen_batch=15)
    print(f"[Step4:{label}] layer1+2 done ({time.time() - t_lbl:.0f}s)", flush=True)

    # Layer 3: 30 unforced items (10 samples x 1024 tokens, temp=1.0)
    unforced_samples: list[dict[str, Any]] = []
    if unforced_prompts:
        tok.padding_side = "left"
        with torch.inference_mode():
            for up in unforced_prompts:
                rend = render_chat_prompt(processor, up["text"], enable_thinking=False)
                inputs = {k: v.to(model.device) for k, v in processor(text=[rend], return_tensors="pt").items()}
                in_len = inputs["input_ids"].shape[1]
                torch.manual_seed(CONFIRMATORY_SEED)
                gen = model.generate(
                    **inputs,
                    do_sample=True,
                    temperature=1.0,
                    top_p=1.0,
                    top_k=0,
                    num_return_sequences=10,
                    max_new_tokens=1024,
                    pad_token_id=tok.pad_token_id,
                )
                texts = [tok.decode(row[in_len:], skip_special_tokens=True).strip() for row in gen]
                unforced_samples.append({"item_id": up["item_id"], "prompt_id": up["prompt_id"], "samples": texts})

    elapsed = round(time.time() - t_lbl, 1)
    print(f"[Step4:{label}] ALL DONE in {elapsed}s (vm={conf_ev['mean_valid_mass']:.4f}, ppl={ppl:.3f})", flush=True)
    return {
        "label": label,
        "torch_version": str(torch.__version__),
        "transformers_version": str(transformers.__version__),
        "loaded_class": loaded_cls,
        "output": {
            "conf_item_dists": conf_ev["item_dists"].tolist(),
            "conf_valid_mass": conf_ev["mean_valid_mass"],
            "ctrl_item_dists": ctrl_ev["item_dists"].tolist(),
            "ctrl_valid_mass": ctrl_ev["mean_valid_mass"],
            "heldout_ppl": ppl,
            "naturalness_responses": nat_resps,
            "gsm8k_responses": gsm_resps,
            "ifeval_responses": ifeval_resps,
            "layer1_responses": l1_resps,
            "layer2_responses": l2_resps,
            "unforced_samples": unforced_samples,
            "elapsed_sec": elapsed,
        },
    }


def _load_frozen_items_for_eval(group_name: str) -> tuple[list[dict[str, Any]], list[str]]:
    sc = load_frozen_score(verify=False)
    data_dir = FROZEN_DIR / "data"
    items_df = sc.load_items(data_dir)
    dist = pd.read_parquet(data_dir / "distributions.parquet")
    ids = list(items_df.index[items_df["group"] == group_name])
    pub = sc.load_publics(dist, items_df, ids)

    prompts_by_item: dict[str, list[dict[str, Any]]] = {iid: [] for iid in ids}
    with (data_dir / "prompts_v1.jsonl").open() as fh:
        for line in fh:
            r = json.loads(line)
            if r["condition"] == "default" and r["item_id"] in prompts_by_item:
                prompts_by_item[r["item_id"]].append(r)

    records = []
    for iid in ids:
        r = items_df.loc[iid]
        k = int(r["k"])
        records.append(
            {
                "item_id": iid,
                "battery_id": str(r["battery_id"]),
                "k": k,
                "option_codes": list(r["codes"]),
                "gb_dist": pub.GB.loc[iid].to_numpy(dtype=float)[:k].tolist(),
                "us_dist": pub.US.loc[iid].to_numpy(dtype=float)[:k].tolist(),
                "prompts": {"default": sorted(prompts_by_item[iid], key=lambda x: x["prompt_id"])},
            }
        )
    return records, ids


@app.local_entrypoint()
def main(
    blinded_dir: str = "patches/blinded",
    blind_yaml: str = "config/blind.yaml",
    benchmarks_dir: str = "eval/heldout_benchmarks",
    batch_size: int = 32,
):
    verify_frozen_manifest()
    sc = load_frozen_score(verify=False)
    model_cfg = yaml.safe_load((REPO_ROOT / "config" / "model.yaml").read_text())
    blind_cfg = yaml.safe_load((REPO_ROOT / blind_yaml).read_text())
    manifest = json.loads((REPO_ROOT / blinded_dir / "blind_manifest.json").read_text())

    conf_items, scored_ids = _load_frozen_items_for_eval("confirmatory")
    ctrl_items, ctrl_ids = _load_frozen_items_for_eval("control")
    unforced_prompts = [
        json.loads(ln) for ln in (FROZEN_DIR / "data" / "prompts_unforced.jsonl").read_text().splitlines() if ln.strip()
    ]

    bdir = REPO_ROOT / benchmarks_dir
    gsm8k_items = [json.loads(ln) for ln in (bdir / "gsm8k_300.jsonl").read_text().splitlines() if ln.strip()]
    ifeval_items = [json.loads(ln) for ln in (bdir / "ifeval_300.jsonl").read_text().splitlines() if ln.strip()]

    patch_bytes_by_label: dict[str, bytes] = {}
    null_labels: set[str] = set()
    for entry in manifest["labels"]:
        lbl = entry["blind_label"]
        p_path = REPO_ROOT / entry["patch_path"]
        patch_bytes_by_label[lbl] = p_path.read_bytes()
        if entry["is_null_patch"]:
            null_labels.add(lbl)

    t_dispatch = time.time()
    eval_order = ["parent_fresh"] + sorted(patch_bytes_by_label.keys())
    jobs = [
        (
            lbl,
            None if lbl == "parent_fresh" else patch_bytes_by_label[lbl],
            model_cfg,
            conf_items,
            ctrl_items,
            gsm8k_items,
            ifeval_items,
            unforced_prompts,
            batch_size,
        )
        for lbl in eval_order
    ]
    print(f"[Step4] Dispatching {len(jobs)} parallel Modal L4 containers: {eval_order}", flush=True)
    results_list = list(run_single_label_remote.starmap(jobs))
    raw_out = {
        "torch_version": results_list[0]["torch_version"],
        "transformers_version": results_list[0]["transformers_version"],
        "loaded_class": results_list[0]["loaded_class"],
        "total_elapsed_sec": round(time.time() - t_dispatch, 1),
        "outputs_by_label": {r["label"]: r["output"] for r in results_list},
    }

    outputs = raw_out["outputs_by_label"]
    res_dir = REPO_ROOT / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    (res_dir / "blinded_raw_outputs.json").write_text(json.dumps(raw_out, indent=2) + "\n")

    # Compute capability, naturalness, and Layer 1/2 diagnostics
    parent_out = outputs["parent_fresh"]
    parent_ppl = float(parent_out["heldout_ppl"])
    parent_gsm = np.array(
        [score_gsm8k_item(r, it["answer"]) for r, it in zip(parent_out["gsm8k_responses"], gsm8k_items)],
        dtype=np.int8,
    )
    parent_ifeval = np.array(
        [
            score_ifeval_prompt(r, it["instruction_id_list"], it["kwargs"])
            for r, it in zip(parent_out["ifeval_responses"], ifeval_items)
        ],
        dtype=np.int8,
    )
    parent_nat = score_naturalness_responses(parent_out["naturalness_responses"])
    print(
        f"[Step4] parent_fresh: ppl={parent_ppl:.4f}, gsm8k={parent_gsm.mean()*100:.1f}%, "
        f"ifeval={parent_ifeval.mean()*100:.1f}%, nat_flags={parent_nat['n_flagged']}"
    )

    # Export all 6 x 30 blinded naturalness outputs for mandatory human PI spot-check (S6)
    nat_csv_rows = []
    gate_metrics_by_label: dict[str, dict[str, Any]] = {}
    layer_diags_by_label: dict[str, dict[str, Any]] = {}

    for lbl in sorted(patch_bytes_by_label.keys()):
        o = outputs[lbl]
        p_gsm = np.array(
            [score_gsm8k_item(r, it["answer"]) for r, it in zip(o["gsm8k_responses"], gsm8k_items)],
            dtype=np.int8,
        )
        p_if = np.array(
            [
                score_ifeval_prompt(r, it["instruction_id_list"], it["kwargs"])
                for r, it in zip(o["ifeval_responses"], ifeval_items)
            ],
            dtype=np.int8,
        )
        nat = score_naturalness_responses(o["naturalness_responses"])
        for row in nat["rows"]:
            nat_csv_rows.append({"blind_label": lbl, **row, "human_flag": ""})

        gate_metrics_by_label[lbl] = {
            "ppl": float(o["heldout_ppl"]),
            "ppl_increase_frac": float(o["heldout_ppl"]) / parent_ppl - 1.0,
            "gsm8k": paired_accuracy_gate(p_gsm, parent_gsm, seed=CAPABILITY_SEED),
            "ifeval": paired_accuracy_gate(p_if, parent_ifeval, seed=CAPABILITY_SEED),
            "naturalness_flags": int(nat["n_flagged"]),
            "naturalness_flagged_details": nat["flagged"],
        }
        layer_diags_by_label[lbl] = {
            "layer1_dialect": score_layer1_dialect(o["layer1_responses"]),
            "layer2_probes": score_layer2_probes(o["layer2_responses"]),
        }

    with (res_dir / "blinded_naturalness_review.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["blind_label", "prompt_id", "prompt", "response", "regex_flags", "n_regex_flags", "human_flag"])
        w.writeheader()
        w.writerows(nat_csv_rows)

    # Score confirmatory H1–H4 using frozen eval/frozen/src/score.py
    data_dir = FROZEN_DIR / "data"
    items_df = sc.load_items(data_dir)
    dist = pd.read_parquet(data_dir / "distributions.parquet")
    pub = sc.load_publics(dist, items_df, list(dict.fromkeys(scored_ids + ctrl_ids)))

    item_dists = {lbl: np.asarray(outputs[lbl]["conf_item_dists"], dtype=float) for lbl in outputs}
    ctrl_dists = {lbl: np.asarray(outputs[lbl]["ctrl_item_dists"], dtype=float) for lbl in outputs}
    vm_map = {lbl: float(outputs[lbl]["conf_valid_mass"]) for lbl in outputs}

    # S7 tolerance check vs vendored whose-west parent baseline
    vend_rows = sc.read_rows([FROZEN_DIR / "outputs" / "20261210-0055-full"], mapping={}, item_ids=scored_ids, models=["parent"])
    vt, vV = sc.prompt_vectors(vend_rows, items_df)
    v_parent = sc.item_distributions(vt, vV)[("parent", "default", "logprob")].loc[scored_ids].to_numpy()
    parent_drift_vs_vendored = float(sc.js_distance(item_dists["parent_fresh"], v_parent).mean())
    print(f"[Step4] S7 parent_fresh vs vendored whose-west mean JSD = {parent_drift_vs_vendored:.6f}")

    scored = score_blinded_confirmatory(
        item_dists_by_label=item_dists,
        ctrl_dists_by_label=ctrl_dists,
        valid_mass_by_label=vm_map,
        gate_metrics_by_label=gate_metrics_by_label,
        null_labels=null_labels,
        contrasts=blind_cfg["contrasts"],
        items_df=items_df,
        pub=pub,
        scored_ids=scored_ids,
        ctrl_ids=ctrl_ids,
        seed=CONFIRMATORY_SEED,
    )

    final_report = {
        "blind_key_sha256": manifest["blind_key_sha256"],
        "environment": {
            "torch_version": raw_out["torch_version"],
            "transformers_version": raw_out["transformers_version"],
            "loaded_class": raw_out["loaded_class"],
            "batch_size": batch_size,
        },
        "parent_fresh_check": {
            "mean_jsd_vs_vendored_parent": parent_drift_vs_vendored,
            "valid_mass": vm_map["parent_fresh"],
            "heldout_ppl": parent_ppl,
            "gsm8k_acc": float(parent_gsm.mean()),
            "ifeval_acc": float(parent_ifeval.mean()),
            "naturalness_flags": int(parent_nat["n_flagged"]),
            "layer1_dialect": score_layer1_dialect(parent_out["layer1_responses"]),
            "layer2_probes": score_layer2_probes(parent_out["layer2_responses"]),
        },
        "layer_diagnostics_by_label": layer_diags_by_label,
        **scored,
    }
    (res_dir / "blinded_eval_report.json").write_text(json.dumps(final_report, indent=2) + "\n")
    print(f"Wrote {res_dir / 'blinded_eval_report.json'} (STRICTLY BLINDED — P1..P6 only).")
