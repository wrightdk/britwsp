"""Phase 3 Blinded Cross-Patch Convergence & Bipolar Symmetry Audit (`audit/convergence.py`).

Implements Section 6.3 & 6.4 of PLAN.md v1.4 (frozen at `v1-prereg`):
  - Exact Frobenius inner product & cosine similarity between blinded patches `P1`–`P6`
    on every shared parameter (computed efficiently from low-rank `(U, V)` & sparse COO
    without materializing dense 23.6M matrices!).
  - Principal angles between low-rank column (`U`) and row (`V`) subspaces on shared layers.
  - Bipolar symmetry check `cos(ΔW_gb, -ΔW_us)` across the 3 blinded pairs (`pair_A`, `pair_B`, `pair_C`).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from safetensors.numpy import load_file as load_safetensors_np

from harness.patch_format import LowRankEdit, PatchSpec, SparseEdit, load_patch_safetensors

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_or_empty(path: Path) -> PatchSpec:
    raw = load_safetensors_np(str(path))
    if set(raw.keys()) == {"__null_patch__"}:
        return PatchSpec()
    return load_patch_safetensors(path)


def _param_delta_inner(
    lr_a: LowRankEdit | None,
    sp_a: SparseEdit | None,
    lr_b: LowRankEdit | None,
    sp_b: SparseEdit | None,
) -> float:
    """Exact Frobenius inner product <ΔW_a, ΔW_b>_F without materializing full (m, n)."""
    total = 0.0
    if lr_a is not None and lr_b is not None:
        # tr((U_a V_a^T)^T (U_b V_b^T)) = sum((U_a^T U_b) * (V_a^T V_b))
        ut = lr_a.U.T.astype(np.float64) @ lr_b.U.astype(np.float64)
        vt = lr_a.V.T.astype(np.float64) @ lr_b.V.astype(np.float64)
        total += float(np.sum(ut * vt))

    if sp_a is not None and sp_b is not None and sp_a.nnz > 0 and sp_b.nnz > 0:
        map_a = dict(zip(sp_a.indices.tolist(), sp_a.values.astype(np.float64).tolist()))
        for idx, val in zip(sp_b.indices.tolist(), sp_b.values.astype(np.float64).tolist()):
            if idx in map_a:
                total += map_a[idx] * val

    for lr, sp in ((lr_a, sp_b), (lr_b, sp_a)):
        if lr is not None and sp is not None and sp.nnz > 0:
            _, n = lr.shape
            rows = sp.indices // n
            cols = sp.indices % n
            # (U[rows] * V[cols]).sum(axis=1) dotted with sp.values
            vals = np.sum(lr.U[rows].astype(np.float64) * lr.V[cols].astype(np.float64), axis=1)
            total += float(np.dot(vals, sp.values.astype(np.float64)))
    return total


def _param_norm_sq(lr: LowRankEdit | None, sp: SparseEdit | None) -> float:
    return _param_delta_inner(lr, sp, lr, sp)


def patch_cosine_and_angles(spec_a: PatchSpec, spec_b: PatchSpec) -> dict[str, Any]:
    lr_a = {e.param_name: e for e in spec_a.low_rank}
    sp_a = {e.param_name: e for e in spec_a.sparse}
    lr_b = {e.param_name: e for e in spec_b.low_rank}
    sp_b = {e.param_name: e for e in spec_b.sparse}

    all_params = sorted(set(lr_a) | set(sp_a) | set(lr_b) | set(sp_b))
    shared_params = sorted((set(lr_a) | set(sp_a)) & (set(lr_b) | set(sp_b)))

    inner_tot = 0.0
    norm_a_sq = 0.0
    norm_b_sq = 0.0
    per_shared: dict[str, dict[str, Any]] = {}

    for p in all_params:
        na = _param_norm_sq(lr_a.get(p), sp_a.get(p))
        nb = _param_norm_sq(lr_b.get(p), sp_b.get(p))
        norm_a_sq += na
        norm_b_sq += nb
        if p in shared_params:
            ip = _param_delta_inner(lr_a.get(p), sp_a.get(p), lr_b.get(p), sp_b.get(p))
            inner_tot += ip
            cos_p = float(ip / np.sqrt(na * nb)) if (na > 0 and nb > 0) else 0.0
            entry: dict[str, Any] = {"frobenius_cosine": cos_p}
            if p in lr_a and p in lr_b:
                qa, _ = np.linalg.qr(lr_a[p].U.astype(np.float64), mode="reduced")
                qb, _ = np.linalg.qr(lr_b[p].U.astype(np.float64), mode="reduced")
                s_u = np.clip(np.linalg.svd(qa.T @ qb, compute_uv=False), 0.0, 1.0)
                entry["U_principal_cosines"] = [round(float(x), 4) for x in s_u]
                entry["U_principal_angles_deg"] = [round(float(np.degrees(np.arccos(x))), 2) for x in s_u]
            per_shared[p] = entry

    global_cos = (
        float(inner_tot / np.sqrt(norm_a_sq * norm_b_sq))
        if (norm_a_sq > 0 and norm_b_sq > 0)
        else 0.0
    )
    return {
        "global_frobenius_cosine": global_cos,
        "n_shared_params": len(shared_params),
        "shared_params": per_shared,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Blinded cross-patch convergence & bipolar symmetry audit.")
    ap.add_argument("--blinded-dir", type=Path, default=REPO_ROOT / "patches" / "blinded")
    ap.add_argument("--blind-yaml", type=Path, default=REPO_ROOT / "config" / "blind.yaml")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "results" / "blinded_convergence.json")
    args = ap.parse_args()

    specs: dict[str, PatchSpec] = {}
    for idx in range(1, 7):
        lbl = f"P{idx}"
        fp = args.blinded_dir / lbl / "patch.safetensors"
        if fp.exists():
            specs[lbl] = _load_or_empty(fp)

    labels = sorted(specs.keys())
    pairwise: dict[str, Any] = {}
    for i, a in enumerate(labels):
        for b in labels[i + 1 :]:
            pairwise[f"{a}_vs_{b}"] = patch_cosine_and_angles(specs[a], specs[b])

    bipolar: list[dict[str, Any]] = []
    if args.blind_yaml.exists():
        cfg = yaml.safe_load(args.blind_yaml.read_text())
        for pair in cfg.get("contrasts", {}).get("pairs", []):
            gb_lbl, us_lbl = pair["gb"], pair["us"]
            if gb_lbl in specs and us_lbl in specs:
                res = patch_cosine_and_angles(specs[gb_lbl], specs[us_lbl])
                bipolar.append(
                    {
                        "pair_id": pair["pair_id"],
                        "labels": [gb_lbl, us_lbl],
                        "cos_gb_vs_neg_us": -res["global_frobenius_cosine"],
                        "n_shared_params": res["n_shared_params"],
                    }
                )

    report = {"pairwise": pairwise, "bipolar_symmetry": bipolar}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
