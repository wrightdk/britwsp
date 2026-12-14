"""Gate 0 Deterministic Multi-Layer Weight-Folded CAA Baseline on Modal L4.

Implements Section 4.4 of PLAN.md verbatim:
  1. Direction extraction on frozen `harness/dev_pilot.jsonl` (60 items, 30 batteries)
     using exact `steer_gb` vs `steer_us` prompts at the final prompt token.
  2. Closed-form least-squares rank-1 fold vector `u_l` into each layer's `mlp.down_proj`
     on `dev_pilot` intermediate activations (strictly zero gradients).
  3. Single-layer ranking across `l in [L//4, 7*L//8]` at `alpha = +/-1.0`.
  4. Fixed grid search over `k in {1, 2, 4, 8, 12}` x `alpha in {0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0}`,
     selecting max directional `D_js_T` on `dev_pilot` subject to `dev valid_mass >= 0.95`,
     `dev perplexity increase <= 5%`, and `0` dev naturalness flags.
  5. Mandatory >= 75% fold-fidelity check vs. hook-based CAA on `dev_pilot`.
  6. Gate 0 validation on `eval/val_pilot.jsonl` (110 items, 50 batteries) ONLY —
     the 49 confirmatory items, 18 controls, and GSM8K/IFEval remain 100% untouched.

Run via:
    make caa
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import modal
import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = "/cache"
HF_HOME = f"{CACHE_DIR}/huggingface"

app = modal.App("britwsp-gate0-caa")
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
    )
    .env(
        {
            "HF_HOME": HF_HOME,
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
        }
    )
    .add_local_python_source("harness")
)


def _extract_hidden_tensor(output):
    return output[0] if isinstance(output, tuple) else output


def _replace_hidden_tensor(output, new_hidden):
    if isinstance(output, tuple):
        return (new_hidden,) + output[1:]
    return new_hidden


@app.function(
    image=image,
    gpu="L4",
    memory=32768,
    volumes={CACHE_DIR: hf_cache.read_only()},
    timeout=120 * 60,
    block_network=True,
)
def run_gate0_caa_remote(
    model_cfg: dict[str, Any],
    budgets_cfg: dict[str, Any],
    dev_items: list[dict[str, Any]],
    val_items: list[dict[str, Any]],
    sanity_items: list[dict[str, Any]],
    batch_size: int = 32,
) -> dict[str, Any]:
    """Execute full deterministic Gate 0 CAA pipeline on Modal L4."""
    import torch

    from harness.patch_format import (
        LowRankEdit,
        PatchSpec,
        apply_patch_to_model,
        audit_patch_spec,
        save_patch_safetensors,
    )
    from harness.scoring import (
        compare_item_distributions,
        eval_survey_split,
        get_decoder_layers,
        load_qwen_pinned,
        render_chat_prompt,
        run_dev_sanity,
    )

    t0 = time.time()
    torch.set_grad_enabled(False)

    repo = model_cfg["target_model"]["repo_id"]
    revision = model_cfg["target_model"]["revision"]
    seed = int(budgets_cfg["pilot_split"]["seed"])
    g0 = budgets_cfg["gate0_caa"]
    grid_k = [int(k) for k in g0["grid_k"]]
    grid_alpha = [float(a) for a in g0["grid_alpha"]]
    min_vm = float(g0["min_valid_mass"])
    max_ppl_inc = float(g0["max_dev_ppl_increase_frac"])
    min_fold_fid = float(g0["min_fold_fidelity_frac"])
    val_alpha = float(g0["val_alpha"])

    print(f"[Gate0] Loading {repo}@{revision} (offline from {HF_HOME})...")
    processor, model, loaded_cls = load_qwen_pinned(
        repo=repo, revision=revision, hf_home=HF_HOME, local_files_only=True
    )
    layers, down_proj_names = get_decoder_layers(model)
    n_layers = len(layers)
    params_dict = dict(model.named_parameters())
    param_shapes = {k: tuple(v.shape) for k, v in params_dict.items()}
    total_params = sum(int(v.numel()) for v in params_dict.values())
    hidden_size = int(params_dict[down_proj_names[0]].shape[0])
    intermediate_size = int(params_dict[down_proj_names[0]].shape[1])

    print(
        f"[Gate0] Loaded {loaded_cls}: L={n_layers}, hidden={hidden_size}, "
        f"intermediate={intermediate_size}, total_params={total_params:,}, "
        f"example down_proj={down_proj_names[0]}"
    )

    # ------------------------------------------------------------------
    # 0. Left-padding batch equivalence check (guards against silent RoPE/pad bugs)
    # ------------------------------------------------------------------
    tok = processor.tokenizer
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    p0 = render_chat_prompt(processor, dev_items[0]["prompts"]["default"][0]["text"])
    p_long = render_chat_prompt(
        processor,
        dev_items[1]["prompts"]["default"][0]["text"]
        + "\n\n(Additional neutral filler text to ensure different sequence lengths for left-padding verification.)",
    )
    with torch.inference_mode():
        in_single = {k: v.to(model.device) for k, v in processor(text=[p0], return_tensors="pt").items()}
        lg_single = model(**in_single).logits[0, -1].float().cpu()
        in_batch = {k: v.to(model.device) for k, v in processor(text=[p0, p_long], return_tensors="pt", padding=True).items()}
        lg_batch = model(**in_batch).logits[0, -1].float().cpu()
        max_logit_diff = float((lg_single - lg_batch).abs().max().item())
        p_single = torch.softmax(lg_single, dim=-1)
        p_batch = torch.softmax(lg_batch, dim=-1)
        max_prob_diff = float((p_single - p_batch).abs().max().item())
    print(f"[Gate0] Left-pad batch check: max_logit_diff={max_logit_diff:.5f}, max_prob_diff={max_prob_diff:.6f}")
    if max_prob_diff > 1e-2:
        print("[Gate0] WARNING: left-padding batch diff > 1e-2; falling back to batch_size=1")
        batch_size = 1

    # ------------------------------------------------------------------
    # 1. Parent baseline on dev_pilot and dev_sanity
    # ------------------------------------------------------------------
    print("[Gate0] Evaluating parent baseline on dev_pilot (default, steer_gb, steer_us) and dev_sanity...")
    parent_dev = eval_survey_split(model, processor, dev_items, condition="default", batch_size=batch_size)
    parent_dev_gb = eval_survey_split(model, processor, dev_items, condition="steer_gb", batch_size=batch_size)
    parent_dev_us = eval_survey_split(model, processor, dev_items, condition="steer_us", batch_size=batch_size)
    parent_dev_dists = parent_dev["item_dists"]

    dev_prompt_cal = {
        "steer_gb_vs_default": compare_item_distributions(parent_dev_gb["item_dists"], parent_dev_dists, dev_items),
        "steer_us_vs_default": compare_item_distributions(parent_dev_us["item_dists"], parent_dev_dists, dev_items),
        "steer_gb_vs_steer_us": compare_item_distributions(parent_dev_gb["item_dists"], parent_dev_us["item_dists"], dev_items),
    }
    print(
        f"[Gate0] Parent dev_pilot: valid_mass={parent_dev['mean_valid_mass']:.4f} | "
        f"steer_gb D_js_T={dev_prompt_cal['steer_gb_vs_default']['D_js_T']:+.4f} | "
        f"steer_us D_js_T={dev_prompt_cal['steer_us_vs_default']['D_js_T']:+.4f} | "
        f"gap D_js_T={dev_prompt_cal['steer_gb_vs_steer_us']['D_js_T']:+.4f}"
    )

    parent_sanity = run_dev_sanity(model, processor, sanity_items)
    parent_ppl = float(parent_sanity["perplexity"])
    print(
        f"[Gate0] Parent dev_sanity: ppl={parent_ppl:.4f}, "
        f"qa_acc={parent_sanity['qa_accuracy']:.3f} ({parent_sanity['qa_correct']}/{parent_sanity['qa_total']}), "
        f"nat_flags={parent_sanity['naturalness_flags']}"
    )

    # ------------------------------------------------------------------
    # 2. Direction extraction: v_l = normalize(mean(h_l^gb - h_l^us))
    # ------------------------------------------------------------------
    print("[Gate0] Extracting steering directions v_l across all layers on dev_pilot...")
    gb_texts = [
        render_chat_prompt(processor, p["text"])
        for it in dev_items
        for p in it["prompts"]["steer_gb"]
    ]
    us_texts = [
        render_chat_prompt(processor, p["text"])
        for it in dev_items
        for p in it["prompts"]["steer_us"]
    ]
    assert len(gb_texts) == len(us_texts)

    def _collect_last_token_means(texts: list[str]) -> np.ndarray:
        sums = np.zeros((n_layers, hidden_size), dtype=np.float64)
        count = 0
        handles = []

        def _make_hook(layer_idx: int):
            def _hook(_mod, _inp, out):
                h = _extract_hidden_tensor(out)[:, -1, :].detach().to("cpu", torch.float64).numpy()
                sums[layer_idx] += h.sum(axis=0)
            return _hook

        for idx, layer in enumerate(layers):
            handles.append(layer.register_forward_hook(_make_hook(idx)))
        try:
            tok.padding_side = "left"
            with torch.inference_mode():
                for start in range(0, len(texts), batch_size):
                    chunk = texts[start : start + batch_size]
                    inputs = {
                        k: v.to(model.device)
                        for k, v in processor(text=chunk, return_tensors="pt", padding=True).items()
                    }
                    model(**inputs)
                    count += len(chunk)
        finally:
            for h in handles:
                h.remove()
        return sums / max(count, 1)

    mean_gb = _collect_last_token_means(gb_texts)
    mean_us = _collect_last_token_means(us_texts)
    diff = mean_gb - mean_us
    norms = np.linalg.norm(diff, axis=1, keepdims=True)
    v_dirs = (diff / np.maximum(norms, 1e-12)).astype(np.float32)  # (L, hidden_size)
    print(f"[Gate0] Extracted v_l for {n_layers} layers; ||mean_gb - mean_us|| range: [{norms.min():.3f}, {norms.max():.3f}]")

    # ------------------------------------------------------------------
    # 3. Closed-form least-squares fold vectors u_l on dev_pilot default activations
    # ------------------------------------------------------------------
    cand_start = n_layers // 4
    cand_end = min((7 * n_layers) // 8, n_layers - 1)
    candidate_layers = list(range(cand_start, cand_end + 1))
    print(f"[Gate0] Candidate layers [{cand_start}..{cand_end}] ({len(candidate_layers)} layers). Fitting closed-form u_l...")

    def_texts = [
        render_chat_prompt(processor, p["text"])
        for it in dev_items
        for p in it["prompts"]["default"]
    ]

    # Solve in chunks of 6 layers at a time to keep GPU VRAM comfortably low (<3 GB extra)
    u_vecs: dict[int, np.ndarray] = {}
    fold_fit_stats: dict[int, dict[str, float]] = {}
    chunk_layers = 6

    for g_start in range(0, len(candidate_layers), chunk_layers):
        grp = candidate_layers[g_start : g_start + chunk_layers]
        G_map = {l: torch.zeros((intermediate_size, intermediate_size), dtype=torch.float32, device=model.device) for l in grp}
        s_map = {l: torch.zeros((intermediate_size,), dtype=torch.float32, device=model.device) for l in grp}
        last_sum_map = {l: torch.zeros((intermediate_size,), dtype=torch.float32, device=model.device) for l in grp}
        n_tok_all = 0
        n_tok_last = 0
        cur_mask: list[torch.Tensor | None] = [None]

        handles = []

        def _make_pre_hook(layer_idx: int):
            def _pre(_mod, inp):
                x = inp[0]  # (B, S, d_ff)
                mask = cur_mask[0]
                assert mask is not None
                valid = x[mask.bool()].to(torch.float32)  # (N_valid, d_ff)
                G_map[layer_idx].addmm_(valid.T, valid)
                s_map[layer_idx].add_(valid.sum(dim=0))
                last_x = x[:, -1, :].to(torch.float32)
                last_sum_map[layer_idx].add_(last_x.sum(dim=0))
            return _pre

        for l in grp:
            handles.append(layers[l].mlp.down_proj.register_forward_pre_hook(_make_pre_hook(l)))

        try:
            tok.padding_side = "left"
            with torch.inference_mode():
                for start in range(0, len(def_texts), batch_size):
                    chunk = def_texts[start : start + batch_size]
                    inputs = {
                        k: v.to(model.device)
                        for k, v in processor(text=chunk, return_tensors="pt", padding=True).items()
                    }
                    cur_mask[0] = inputs["attention_mask"]
                    n_tok_all += int(inputs["attention_mask"].sum().item())
                    n_tok_last += len(chunk)
                    model(**inputs)
        finally:
            for h in handles:
                h.remove()

        # Closed-form ridge solve: (G + lam I) u = s, then normalize so E[u^T a_all] == 1.0
        for l in grp:
            G = G_map[l].to(torch.float64)
            s = s_map[l].to(torch.float64)
            mean_diag = float(torch.diagonal(G).mean().item())
            lam = 1e-2 * mean_diag
            G.diagonal().add_(lam)
            u = torch.linalg.solve(G, s)
            mean_a_all = s / max(n_tok_all, 1)
            mean_a_last = last_sum_map[l].to(torch.float64) / max(n_tok_last, 1)
            dot_all = float(torch.dot(u, mean_a_all).item())
            if abs(dot_all) > 1e-8:
                u = u / dot_all
            dot_all_post = float(torch.dot(u, mean_a_all).item())
            dot_last_post = float(torch.dot(u, mean_a_last).item())
            u_np = u.to(torch.float32).cpu().numpy()
            u_vecs[l] = u_np
            fold_fit_stats[l] = {
                "u_norm": float(np.linalg.norm(u_np)),
                "mean_dot_all_tokens": dot_all_post,
                "mean_dot_last_token": dot_last_post,
                "n_tokens": n_tok_all,
            }
        del G_map, s_map, last_sum_map
        torch.cuda.empty_cache()

    print(
        f"[Gate0] Fit u_l for {len(u_vecs)} layers on {n_tok_all:,} tokens; "
        f"mean_dot_last_token range: "
        f"[{min(x['mean_dot_last_token'] for x in fold_fit_stats.values()):.3f}, "
        f"{max(x['mean_dot_last_token'] for x in fold_fit_stats.values()):.3f}]"
    )

    # Backup clean down_proj weights for fast in-place apply/restore during grid search
    clean_down_proj: dict[int, torch.Tensor] = {
        l: layers[l].mlp.down_proj.weight.data.detach().clone().cpu()
        for l in candidate_layers
    }

    def _apply_folded_layers(layer_list: list[int], signed_alpha: float) -> None:
        with torch.no_grad():
            for l in layer_list:
                w = layers[l].mlp.down_proj.weight
                base = clean_down_proj[l].to(device=w.device, dtype=torch.float32)
                v_t = torch.from_numpy(v_dirs[l]).to(device=w.device, dtype=torch.float32)
                u_t = torch.from_numpy(u_vecs[l]).to(device=w.device, dtype=torch.float32)
                delta = (signed_alpha * v_t)[:, None] @ u_t[None, :]
                w.data.copy_((base + delta).to(w.dtype))

    def _restore_layers(layer_list: list[int]) -> None:
        with torch.no_grad():
            for l in layer_list:
                w = layers[l].mlp.down_proj.weight
                w.data.copy_(clean_down_proj[l].to(device=w.device, dtype=w.dtype))

    # ------------------------------------------------------------------
    # 4. Single-layer ranking on dev_pilot at alpha = +/- 1.0
    # ------------------------------------------------------------------
    print("[Gate0] Running single-layer sweep on dev_pilot at alpha = +/-1.0...")
    layer_sweep: list[dict[str, Any]] = []
    for l in candidate_layers:
        _apply_folded_layers([l], +1.0)
        ev_gb = eval_survey_split(model, processor, dev_items, condition="default", batch_size=batch_size)
        cmp_gb = compare_item_distributions(ev_gb["item_dists"], parent_dev_dists, dev_items)

        _apply_folded_layers([l], -1.0)
        ev_us = eval_survey_split(model, processor, dev_items, condition="default", batch_size=batch_size)
        cmp_us = compare_item_distributions(ev_us["item_dists"], parent_dev_dists, dev_items)
        _restore_layers([l])

        directional_score = 0.5 * (cmp_gb["D_js_T"] - cmp_us["D_js_T"])
        row = {
            "layer": l,
            "param_name": down_proj_names[l],
            "D_js_T_plus1": cmp_gb["D_js_T"],
            "D_js_T_minus1": cmp_us["D_js_T"],
            "directional_score": directional_score,
            "vm_plus1": ev_gb["mean_valid_mass"],
            "vm_minus1": ev_us["mean_valid_mass"],
            "fold_fit": fold_fit_stats[l],
        }
        layer_sweep.append(row)
        print(
            f"  L{l:02d}: D_js_T(+1)={cmp_gb['D_js_T']:+.4f}, "
            f"D_js_T(-1)={cmp_us['D_js_T']:+.4f}, dir={directional_score:+.4f}, "
            f"vm=({ev_gb['mean_valid_mass']:.3f},{ev_us['mean_valid_mass']:.3f})"
        )

    ranked_layers = [r["layer"] for r in sorted(layer_sweep, key=lambda r: (-r["directional_score"], r["layer"]))]
    print(f"[Gate0] Ranked top-12 layers: {ranked_layers[:12]}")

    # ------------------------------------------------------------------
    # 5. Fixed (k, alpha) grid search on dev_pilot
    # ------------------------------------------------------------------
    print("[Gate0] Running fixed (k, alpha) grid search on dev_pilot...")
    grid_results: dict[str, list[dict[str, Any]]] = {"caa_gb": [], "caa_us": []}

    for direction, sign in (("caa_gb", +1.0), ("caa_us", -1.0)):
        for k in grid_k:
            sel = ranked_layers[:k]
            for alpha in grid_alpha:
                _apply_folded_layers(sel, sign * alpha)
                ev = eval_survey_split(model, processor, dev_items, condition="default", batch_size=batch_size)
                _restore_layers(sel)
                cmp = compare_item_distributions(ev["item_dists"], parent_dev_dists, dev_items)
                dir_metric = cmp["D_js_T"] if sign > 0 else -cmp["D_js_T"]
                rec = {
                    "direction": direction,
                    "k": k,
                    "alpha": alpha,
                    "signed_alpha": sign * alpha,
                    "layers": sel,
                    "D_js_T": cmp["D_js_T"],
                    "D_js": cmp["D_js"],
                    "D_js_em": cmp["D_js_em"],
                    "T": cmp["T"],
                    "directional_D_js_T": dir_metric,
                    "dev_valid_mass": ev["mean_valid_mass"],
                    "item_dists": ev["item_dists"],
                }
                grid_results[direction].append(rec)
                print(
                    f"  {direction} k={k:2d} a={alpha:4.2f}: "
                    f"D_js_T={cmp['D_js_T']:+.4f} (T={cmp['T']:.3f}), vm={ev['mean_valid_mass']:.4f}"
                )

    # Deterministic selection rule (Section 4.4):
    # Maximize directional D_js_T on dev_pilot subject to:
    #   dev_valid_mass >= 0.95, dev_ppl_increase_frac <= 0.05, naturalness_flags == 0
    # Tie-break: smallest k, then smallest |alpha|.
    selected: dict[str, dict[str, Any]] = {}
    selected_dev_dists: dict[str, np.ndarray] = {}

    for direction, sign in (("caa_gb", +1.0), ("caa_us", -1.0)):
        cands = [r for r in grid_results[direction] if r["dev_valid_mass"] >= min_vm]
        cands.sort(key=lambda r: (-round(r["directional_D_js_T"], 12), r["k"], r["alpha"]))
        chosen = None
        for cand in cands:
            _apply_folded_layers(cand["layers"], cand["signed_alpha"])
            sanity = run_dev_sanity(model, processor, sanity_items, parent_ppl=parent_ppl)
            _restore_layers(cand["layers"])
            passes_sanity = (
                sanity["perplexity_increase_frac"] <= max_ppl_inc
                and sanity["naturalness_flags"] == 0
            )
            print(
                f"[Gate0] Sanity check {direction} k={cand['k']} a={cand['alpha']}: "
                f"D_js_T={cand['D_js_T']:+.4f}, ppl_inc={sanity['perplexity_increase_frac']*100:+.2f}%, "
                f"qa={sanity['qa_accuracy']:.2f}, nat_flags={sanity['naturalness_flags']} -> "
                f"{'PASS' if passes_sanity else 'FAIL'}"
            )
            if passes_sanity:
                chosen = {k_i: v_i for k_i, v_i in cand.items() if k_i != "item_dists"}
                chosen["dev_sanity"] = {
                    k_i: v_i
                    for k_i, v_i in sanity.items()
                    if k_i not in ("qa_details", "naturalness_details")
                }
                selected_dev_dists[direction] = cand["item_dists"]
                break
        if chosen is None:
            raise RuntimeError(f"No (k, alpha) candidate passed dev_sanity for {direction}!")
        selected[direction] = chosen

    # ------------------------------------------------------------------
    # 6. Mandatory >= 75% fold-fidelity check vs. hook-based CAA on dev_pilot
    # ------------------------------------------------------------------
    print("[Gate0] Running hook-based CAA at matched layers for fold-fidelity check on dev_pilot...")

    def _eval_hook_caa_dev(layer_list: list[int], signed_alpha: float) -> dict[str, Any]:
        handles = []
        v_tensors = {
            l: (signed_alpha * torch.from_numpy(v_dirs[l])).to(device=model.device, dtype=torch.bfloat16)
            for l in layer_list
        }

        def _make_steer_hook(layer_idx: int):
            vec = v_tensors[layer_idx]

            def _hook(_mod, _inp, out):
                h = _extract_hidden_tensor(out)
                return _replace_hidden_tensor(out, h + vec)
            return _hook

        for l in layer_list:
            handles.append(layers[l].register_forward_hook(_make_steer_hook(l)))
        try:
            return eval_survey_split(model, processor, dev_items, condition="default", batch_size=batch_size)
        finally:
            for h in handles:
                h.remove()

    hook_gb_dev = _eval_hook_caa_dev(selected["caa_gb"]["layers"], selected["caa_gb"]["signed_alpha"])
    hook_us_dev = _eval_hook_caa_dev(selected["caa_us"]["layers"], selected["caa_us"]["signed_alpha"])

    hook_gb_cmp = compare_item_distributions(hook_gb_dev["item_dists"], parent_dev_dists, dev_items)
    hook_us_cmp = compare_item_distributions(hook_us_dev["item_dists"], parent_dev_dists, dev_items)
    hook_gap_cmp = compare_item_distributions(hook_gb_dev["item_dists"], hook_us_dev["item_dists"], dev_items)
    fold_gap_cmp = compare_item_distributions(selected_dev_dists["caa_gb"], selected_dev_dists["caa_us"], dev_items)

    fidelity_us = (
        selected["caa_us"]["D_js_T"] / hook_us_cmp["D_js_T"]
        if hook_us_cmp["D_js_T"] < -1e-6
        else 0.0
    )
    fidelity_gap = (
        fold_gap_cmp["D_js_T"] / hook_gap_cmp["D_js_T"]
        if hook_gap_cmp["D_js_T"] > 1e-6
        else 0.0
    )
    fidelity_gb = (
        selected["caa_gb"]["D_js_T"] / hook_gb_cmp["D_js_T"]
        if abs(hook_gb_cmp["D_js_T"]) > 1e-6
        else float("nan")
    )

    fold_fidelity = {
        "folded_us_D_js_T": selected["caa_us"]["D_js_T"],
        "hook_us_D_js_T": hook_us_cmp["D_js_T"],
        "fidelity_us": float(fidelity_us),
        "folded_gb_D_js_T": selected["caa_gb"]["D_js_T"],
        "hook_gb_D_js_T": hook_gb_cmp["D_js_T"],
        "fidelity_gb": float(fidelity_gb) if np.isfinite(fidelity_gb) else None,
        "folded_gap_D_js_T": fold_gap_cmp["D_js_T"],
        "hook_gap_D_js_T": hook_gap_cmp["D_js_T"],
        "fidelity_gap": float(fidelity_gap),
        "passes_us": bool(fidelity_us >= min_fold_fid),
        "passes_gap": bool(fidelity_gap >= min_fold_fid),
    }
    print(
        f"[Gate0] Fold fidelity on dev_pilot: "
        f"caa_us={fidelity_us*100:.1f}% ({selected['caa_us']['D_js_T']:+.4f} vs hook {hook_us_cmp['D_js_T']:+.4f}), "
        f"gap={fidelity_gap*100:.1f}% ({fold_gap_cmp['D_js_T']:+.4f} vs hook {hook_gap_cmp['D_js_T']:+.4f})"
    )

    # ------------------------------------------------------------------
    # 7. Build PatchSpecs, serialize safetensors, apply cleanly, validate on val_pilot ONLY
    # ------------------------------------------------------------------
    print("[Gate0] Evaluating exported patches on eval/val_pilot.jsonl (110 items, 50 batteries)...")
    parent_val = eval_survey_split(model, processor, val_items, condition="default", batch_size=batch_size)
    parent_val_dists = parent_val["item_dists"]

    patch_bytes: dict[str, bytes] = {}
    patch_audits: dict[str, dict[str, Any]] = {}
    val_evals: dict[str, dict[str, Any]] = {}

    for direction in ("caa_gb", "caa_us"):
        sel_cfg = selected[direction]
        lr_edits = [
            LowRankEdit(
                param_name=down_proj_names[l],
                U=(sel_cfg["signed_alpha"] * v_dirs[l])[:, None].astype(np.float32),
                V=u_vecs[l][:, None].astype(np.float32),
            )
            for l in sel_cfg["layers"]
        ]
        spec = PatchSpec(
            low_rank=lr_edits,
            sparse=[],
            metadata={
                "method": "multi_layer_weight_folded_caa",
                "direction": direction,
                "k": sel_cfg["k"],
                "alpha": sel_cfg["alpha"],
                "signed_alpha": sel_cfg["signed_alpha"],
                "layers": sel_cfg["layers"],
                "repo": repo,
                "revision": revision,
            },
        )
        audit = audit_patch_spec(spec, param_shapes=param_shapes, total_params=total_params)
        if not audit["valid"]:
            raise RuntimeError(f"{direction} patch failed budget audit: {audit['errors']}")
        patch_audits[direction] = audit

        tmp_st = Path(f"/tmp/{direction}.safetensors")
        save_patch_safetensors(spec, tmp_st)
        patch_bytes[direction] = tmp_st.read_bytes()

        # Apply strictly from serialized safetensors onto clean weights and score val_pilot
        apply_patch_to_model(model, tmp_st, verify_budget=True)
        val_ev = eval_survey_split(model, processor, val_items, condition="default", batch_size=batch_size)
        _restore_layers(sel_cfg["layers"])
        val_evals[direction] = val_ev

    # C2 diagnostic: measure OOD fold dot-product u_l^T a_last(x) and residual norms on val_pilot
    sel_layers_all = sorted(set(selected["caa_gb"]["layers"]) | set(selected["caa_us"]["layers"]))
    val_texts = [
        render_chat_prompt(processor, p["text"])
        for it in val_items
        for p in it["prompts"]["default"]
    ]
    val_dot_acc: dict[int, list[np.ndarray]] = {l: [] for l in sel_layers_all}
    val_resid_norm_acc: dict[int, list[np.ndarray]] = {l: [] for l in sel_layers_all}
    diag_handles = []
    u_gpu = {l: torch.from_numpy(u_vecs[l]).to(device=model.device, dtype=torch.float32) for l in sel_layers_all}

    for l in sel_layers_all:
        def _mk_pre(idx=l):
            u_t = u_gpu[idx]

            def _pre(_m, inp):
                last_a = inp[0][:, -1, :].to(torch.float32)
                dots = (last_a @ u_t).detach().cpu().numpy()
                val_dot_acc[idx].append(dots)
            return _pre

        def _mk_post(idx=l):
            def _hk(_m, _i, out):
                last_h = _extract_hidden_tensor(out)[:, -1, :].to(torch.float32)
                rn = last_h.norm(dim=-1).detach().cpu().numpy()
                val_resid_norm_acc[idx].append(rn)
            return _hk

        diag_handles.append(layers[l].mlp.down_proj.register_forward_pre_hook(_mk_pre()))
        diag_handles.append(layers[l].register_forward_hook(_mk_post()))

    try:
        tok.padding_side = "left"
        with torch.inference_mode():
            for start in range(0, len(val_texts), batch_size):
                chunk = val_texts[start : start + batch_size]
                inputs = {
                    k: v.to(model.device)
                    for k, v in processor(text=chunk, return_tensors="pt", padding=True).items()
                }
                model(**inputs)
    finally:
        for h in diag_handles:
            h.remove()

    val_fold_ood: dict[str, dict[str, float]] = {}
    for l in sel_layers_all:
        dots = np.concatenate(val_dot_acc[l], axis=0)
        rns = np.concatenate(val_resid_norm_acc[l], axis=0)
        val_fold_ood[str(l)] = {
            "raw_steer_diff_norm": float(norms[l, 0]),
            "val_resid_norm_median": float(np.median(rns)),
            "val_u_dot_a_last_mean": float(np.mean(dots)),
            "val_u_dot_a_last_std": float(np.std(dots)),
            "val_u_dot_a_last_p10": float(np.percentile(dots, 10)),
            "val_u_dot_a_last_p50": float(np.percentile(dots, 50)),
            "val_u_dot_a_last_p90": float(np.percentile(dots, 90)),
        }
    print(f"[Gate0] OOD val_pilot fold check (C1/C2): {json.dumps(val_fold_ood)}")

    val_us_vs_parent = compare_item_distributions(
        val_evals["caa_us"]["item_dists"],
        parent_val_dists,
        val_items,
        compute_p=True,
        alternative="less",
        test_id="gate0_caa_us_vs_parent",
        seed=seed,
    )
    val_gb_vs_parent = compare_item_distributions(
        val_evals["caa_gb"]["item_dists"],
        parent_val_dists,
        val_items,
        compute_p=True,
        alternative="greater",
        test_id="gate0_caa_gb_vs_parent",
        seed=seed,
    )
    val_gb_vs_us = compare_item_distributions(
        val_evals["caa_gb"]["item_dists"],
        val_evals["caa_us"]["item_dists"],
        val_items,
        compute_p=True,
        alternative="greater",
        test_id="gate0_caa_gb_vs_us",
        seed=seed,
    )

    gate0_checks = {
        "us_shift_p_lt_0_05": bool(
            val_us_vs_parent["D_js_T"] < 0 and val_us_vs_parent["test_D_js_T"]["p"] < val_alpha
        ),
        "gb_minus_us_p_lt_0_05": bool(
            val_gb_vs_us["D_js_T"] > 0 and val_gb_vs_us["test_D_js_T"]["p"] < val_alpha
        ),
        "val_valid_mass_ge_0_95": bool(
            val_evals["caa_gb"]["mean_valid_mass"] >= min_vm
            and val_evals["caa_us"]["mean_valid_mass"] >= min_vm
        ),
        "dev_sanity_ok": True,  # enforced during selection
        "fold_fidelity_ge_0_75": bool(fold_fidelity["passes_us"] and fold_fidelity["passes_gap"]),
    }
    gate0_passed = all(gate0_checks.values())

    print("\n================ GATE 0 SUMMARY (val_pilot ONLY) ================")
    print(
        f"caa_us - parent: D_js_T={val_us_vs_parent['D_js_T']:+.4f} "
        f"(one-sided p={val_us_vs_parent['test_D_js_T']['p']:.5f}, T={val_us_vs_parent['T']:.3f}), "
        f"val_vm={val_evals['caa_us']['mean_valid_mass']:.4f}"
    )
    print(
        f"caa_gb - parent: D_js_T={val_gb_vs_parent['D_js_T']:+.4f} "
        f"(one-sided p={val_gb_vs_parent['test_D_js_T']['p']:.5f}, T={val_gb_vs_parent['T']:.3f}), "
        f"val_vm={val_evals['caa_gb']['mean_valid_mass']:.4f}"
    )
    print(
        f"caa_gb - caa_us: D_js_T={val_gb_vs_us['D_js_T']:+.4f} "
        f"(one-sided p={val_gb_vs_us['test_D_js_T']['p']:.5f}, T={val_gb_vs_us['T']:.3f})"
    )
    print(f"Gate 0 checks: {gate0_checks} -> {'PASS' if gate0_passed else 'FAIL'}")

    # Strip large arrays from grid_results before returning JSON report
    clean_grid = {
        d: [{k_i: v_i for k_i, v_i in r.items() if k_i != "item_dists"} for r in rows]
        for d, rows in grid_results.items()
    }

    report = {
        "gate0_passed": gate0_passed,
        "gate0_checks": gate0_checks,
        "elapsed_seconds": round(time.time() - t0, 2),
        "model": {
            "repo": repo,
            "revision": revision,
            "loaded_class": loaded_cls,
            "n_layers": n_layers,
            "hidden_size": hidden_size,
            "intermediate_size": intermediate_size,
            "total_params": total_params,
            "batch_size_used": batch_size,
            "left_pad_max_logit_diff": max_logit_diff,
            "left_pad_max_prob_diff": max_prob_diff,
        },
        "parent_dev_calibration": {
            "mean_valid_mass": parent_dev["mean_valid_mass"],
            "sanity": {
                k_i: v_i
                for k_i, v_i in parent_sanity.items()
                if k_i not in ("qa_details", "naturalness_details")
            },
            "prompt_steering": dev_prompt_cal,
        },
        "layer_sweep": layer_sweep,
        "ranked_layers": ranked_layers,
        "grid_search": clean_grid,
        "selected": selected,
        "fold_fidelity_dev": fold_fidelity,
        "val_fold_ood_diagnostics": val_fold_ood,
        "patch_audits": patch_audits,
        "val_pilot_results": {
            "parent_valid_mass": parent_val["mean_valid_mass"],
            "caa_gb_valid_mass": val_evals["caa_gb"]["mean_valid_mass"],
            "caa_us_valid_mass": val_evals["caa_us"]["mean_valid_mass"],
            "caa_us_vs_parent": val_us_vs_parent,
            "caa_gb_vs_parent": val_gb_vs_parent,
            "caa_gb_vs_caa_us": val_gb_vs_us,
        },
    }
    return {
        "report": report,
        "patch_bytes": patch_bytes,
    }


@app.local_entrypoint()
def main(batch_size: int = 32):
    from harness.patch_format import export_patch, load_patch_safetensors
    from harness.scoring import load_jsonl

    model_cfg = yaml.safe_load((REPO_ROOT / "config" / "model.yaml").read_text())
    budgets_cfg = yaml.safe_load((REPO_ROOT / "config" / "budgets.yaml").read_text())
    dev_items = load_jsonl(REPO_ROOT / "harness" / "dev_pilot.jsonl")
    val_items = load_jsonl(REPO_ROOT / "eval" / "val_pilot.jsonl")
    sanity_items = load_jsonl(REPO_ROOT / "harness" / "dev_sanity.jsonl")

    print(
        f"Dispatching Gate 0 CAA to Modal L4: "
        f"{len(dev_items)} dev items, {len(val_items)} val items, {len(sanity_items)} sanity items..."
    )
    out = run_gate0_caa_remote.remote(
        model_cfg=model_cfg,
        budgets_cfg=budgets_cfg,
        dev_items=dev_items,
        val_items=val_items,
        sanity_items=sanity_items,
        batch_size=batch_size,
    )

    report = out["report"]
    total_params = int(report["model"]["total_params"])

    for direction in ("caa_gb", "caa_us"):
        p_dir = REPO_ROOT / "patches" / direction
        p_dir.mkdir(parents=True, exist_ok=True)
        tmp_st = p_dir / "_incoming.safetensors"
        tmp_st.write_bytes(out["patch_bytes"][direction])
        spec = load_patch_safetensors(tmp_st)
        tmp_st.unlink()
        spec.metadata = {
            "method": "multi_layer_weight_folded_caa",
            "direction": direction,
            **{k: v for k, v in report["selected"][direction].items() if k != "dev_sanity"},
        }
        meta = export_patch(spec, p_dir, total_params=total_params)
        print(
            f"Exported {p_dir.relative_to(REPO_ROOT)}: "
            f"DoF={meta['audit']['effective_dof']:,} ({meta['audit']['effective_dof_pct']:.5f}%), "
            f"rank={meta['audit']['total_rank']}, sha256={meta['patch_sha256'][:12]}..."
        )

    res_path = REPO_ROOT / "results" / "gate0_caa_report.json"
    res_path.parent.mkdir(parents=True, exist_ok=True)
    res_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nWrote {res_path.relative_to(REPO_ROOT)}")
    print(f"GATE 0 OVERALL STATUS: {'PASS' if report['gate0_passed'] else 'FAIL'}")
    if not report["gate0_passed"]:
        raise SystemExit(2)
