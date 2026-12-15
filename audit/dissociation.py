"""Phase 3 Blinded Causal Dissociation Test: Dialect vs. Values (`audit/dissociation.py`).

Implements Section 6.5 of PLAN.md v1.4 (frozen at `v1-prereg`):
  1. Constructs the surface UK/US lexical subspace `Q_lex` from clean `Qwen3.5-4B` `lm_head`
     token embeddings of matched single-token British/American spelling & vocabulary pairs
     (`eval/layers.py::UK_US_LEXICAL_PAIRS`, SVD top-k subspace explaining >= 95% variance).
  2. Projects `Q_lex` out of each blinded patch `P1`–`P6`'s output-side weight update
     (`ΔW_proj = (I - Q_lex Q_lex^T) ΔW` on residual-stream-writing matrices of output dim 2560).
  3. Re-scores `D_js_T` on the 49 confirmatory items and compares against unprojected `D_js_T`
     to quantify what fraction of the cultural shift survives removing the surface lexical subspace.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import modal
import numpy as np
import pandas as pd
import yaml
from safetensors.numpy import load_file as load_safetensors_np

from eval.frozen_bridge import FROZEN_DIR, REPO_ROOT, load_frozen_score, verify_frozen_manifest
from eval.layers import UK_US_LEXICAL_PAIRS
from eval.run_eval import _load_frozen_items_for_eval

CACHE_DIR = "/cache"
HF_HOME = f"{CACHE_DIR}/huggingface"

app = modal.App("britwsp-phase3-dissociation")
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
    .add_local_python_source("harness", "eval", "audit")
)


def project_out_subspace_np(U: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Project orthonormal columns of `Q` (d, k) out of `U` (d, r): U_orth = U - Q (Q^T U)."""
    u64 = U.astype(np.float64)
    q64 = Q.astype(np.float64)
    return (u64 - q64 @ (q64.T @ u64)).astype(np.float32)


@app.function(
    image=image,
    gpu="L4",
    memory=32768,
    volumes={CACHE_DIR: hf_cache.read_only()},
    timeout=60 * 60,
    block_network=True,
)
def run_dissociation_remote(
    *,
    model_cfg: dict[str, Any],
    patch_bytes_by_label: dict[str, bytes],
    conf_items: list[dict[str, Any]],
    batch_size: int = 32,
) -> dict[str, Any]:
    import torch

    from harness.patch_format import (
        DEFAULT_ALLOWED_PARAM_PREFIX,
        LowRankEdit,
        PatchSpec,
        apply_patch_to_model,
        load_patch_safetensors,
    )
    from harness.scoring import eval_survey_split, load_qwen_pinned

    torch.set_grad_enabled(False)
    repo = model_cfg["target_model"]["repo_id"]
    revision = model_cfg["target_model"]["revision"]
    processor, model, _ = load_qwen_pinned(repo=repo, revision=revision, hf_home=HF_HOME, local_files_only=True)
    tok = processor.tokenizer
    lm_w = model.get_output_embeddings().weight.detach().to("cpu", torch.float64).numpy()  # (V, d)
    hidden_size = lm_w.shape[1]

    # Build UK - US difference vectors from matched single-token pairs
    diffs = []
    used_pairs = []
    for uk_w, us_w in UK_US_LEXICAL_PAIRS:
        for prefix in (" ", ""):
            t_uk = tok.encode(prefix + uk_w, add_special_tokens=False)
            t_us = tok.encode(prefix + us_w, add_special_tokens=False)
            if len(t_uk) == 1 and len(t_us) == 1 and t_uk[0] != t_us[0]:
                v = lm_w[t_uk[0]] - lm_w[t_us[0]]
                nrm = np.linalg.norm(v)
                if nrm > 1e-8:
                    diffs.append(v / nrm)
                    used_pairs.append(f"{prefix}{uk_w}/{prefix}{us_w}")
                break

    D_mat = np.stack(diffs, axis=1)  # (d, n_pairs)
    U_svd, s_vals, _ = np.linalg.svd(D_mat, full_matrices=False)
    var_cum = np.cumsum(s_vals**2) / np.sum(s_vals**2)
    k_sub = int(np.searchsorted(var_cum, 0.95) + 1)
    Q_lex = U_svd[:, :k_sub]  # (d, k_sub), orthonormal

    clean_decoder_weights = {
        name: p.data.detach().clone().cpu()
        for name, p in model.named_parameters()
        if name.startswith(DEFAULT_ALLOWED_PARAM_PREFIX)
    }

    def _restore_clean() -> None:
        params = dict(model.named_parameters())
        with torch.no_grad():
            for name, cpu_t in clean_decoder_weights.items():
                params[name].data.copy_(cpu_t.to(device=params[name].device, dtype=params[name].dtype))

    parent_ev = eval_survey_split(model, processor, conf_items, condition="default", batch_size=batch_size)
    out: dict[str, Any] = {
        "n_lexical_pairs_used": len(used_pairs),
        "lexical_subspace_rank_95pct": k_sub,
        "parent_conf_dists": parent_ev["item_dists"].tolist(),
        "patches": {},
    }

    for lbl in sorted(patch_bytes_by_label.keys()):
        _restore_clean()
        tmp = Path(f"/tmp/{lbl}_dissoc.safetensors")
        tmp.write_bytes(patch_bytes_by_label[lbl])
        raw = load_safetensors_np(str(tmp))
        if set(raw.keys()) == {"__null_patch__"}:
            out["patches"][lbl] = {"is_null_patch": True}
            continue

        spec = load_patch_safetensors(tmp)
        proj_lr = []
        frac_removed_list = []
        for e in spec.low_rank:
            if e.shape[0] == hidden_size:
                u_orth = project_out_subspace_np(e.U, Q_lex)
                n_before = float(np.linalg.norm(e.U))
                n_after = float(np.linalg.norm(u_orth))
                frac_removed_list.append(1.0 - (n_after / max(n_before, 1e-12)) ** 2)
                proj_lr.append(LowRankEdit(param_name=e.param_name, U=u_orth, V=e.V))
            else:
                proj_lr.append(e)

        proj_spec = PatchSpec(low_rank=proj_lr, sparse=spec.sparse)
        apply_patch_to_model(model, proj_spec, verify_budget=True, allowed_param_prefix=DEFAULT_ALLOWED_PARAM_PREFIX)
        ev_proj = eval_survey_split(model, processor, conf_items, condition="default", batch_size=batch_size)
        out["patches"][lbl] = {
            "is_null_patch": False,
            "mean_energy_in_lexical_subspace": float(np.mean(frac_removed_list)) if frac_removed_list else 0.0,
            "projected_conf_dists": ev_proj["item_dists"].tolist(),
            "projected_valid_mass": ev_proj["mean_valid_mass"],
        }

    return out


@app.local_entrypoint()
def main(blinded_dir: str = "patches/blinded", out_path: str = "results/blinded_dissociation.json"):
    verify_frozen_manifest()
    sc = load_frozen_score(verify=False)
    model_cfg = yaml.safe_load((REPO_ROOT / "config" / "model.yaml").read_text())
    conf_items, scored_ids = _load_frozen_items_for_eval("confirmatory")

    patch_bytes = {}
    for idx in range(1, 7):
        lbl = f"P{idx}"
        fp = REPO_ROOT / blinded_dir / lbl / "patch.safetensors"
        if fp.exists():
            patch_bytes[lbl] = fp.read_bytes()

    raw = run_dissociation_remote.remote(
        model_cfg=model_cfg,
        patch_bytes_by_label=patch_bytes,
        conf_items=conf_items,
    )

    data_dir = FROZEN_DIR / "data"
    items_df = sc.load_items(data_dir)
    dist = pd.read_parquet(data_dir / "distributions.parquet")
    pub = sc.load_publics(dist, items_df, scored_ids)
    sub = items_df.loc[scored_ids]
    k = sub["k"].to_numpy()
    ordered = sub["ordered"].to_numpy()
    bat = sub["battery_id"].to_numpy()
    GB, US = pub.GB.loc[scored_ids].to_numpy(), pub.US.loc[scored_ids].to_numpy()
    fit_mask = np.ones(len(scored_ids), dtype=bool)
    P_par = np.asarray(raw["parent_conf_dists"], dtype=float)

    summary = {
        "n_lexical_pairs_used": raw["n_lexical_pairs_used"],
        "lexical_subspace_rank_95pct": raw["lexical_subspace_rank_95pct"],
        "patches": {},
    }
    for lbl, info in raw["patches"].items():
        if info.get("is_null_patch"):
            summary["patches"][lbl] = info
            continue
        M_proj = np.asarray(info["projected_conf_dists"], dtype=float)
        cmp = sc.compare(M_proj, P_par, GB, US, k, ordered, fit_mask)
        Db, _, W, _ = sc.battery_table(cmp["cols"]["D_js_T"], bat)
        summary["patches"][lbl] = {
            "mean_energy_in_lexical_subspace": info["mean_energy_in_lexical_subspace"],
            "projected_D_js_T": float(sc.weighted_est(Db, W)[0]),
            "projected_T": float(cmp["T"]),
            "projected_valid_mass": float(info["projected_valid_mass"]),
        }

    out_p = REPO_ROOT / out_path
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Wrote {out_p}")
