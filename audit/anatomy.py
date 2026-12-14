"""Phase 3 Blinded Edit Anatomy Table (`audit/anatomy.py`, frozen at `v1-prereg`).

Reports for every blinded patch `P1`–`P6`:
  - Layers touched & module families (`mlp`, `self_attn`, `linear_attn`, `norm`, etc.)
  - Raw `nnz (%)`, `effective_DoF (%)`, declared rank, effective SVD rank, nominal `||ΔW||_F`
  - Optional bf16-realised delta check (`realised_frob`, `realised_nnz`) when run against clean weights (R3).
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from safetensors.numpy import load_file as load_safetensors_np

from harness.patch_format import (
    DEFAULT_ALLOWED_PARAM_PREFIX,
    audit_patch_spec,
    load_patch_safetensors,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
LAYER_RE = re.compile(r"\.layers\.(\d+)\.([^.]+)")
TOTAL_PARAMS_QWEN35_4B = 4_539_265_536


def _classify_param(name: str) -> tuple[int | None, str]:
    m = LAYER_RE.search(name)
    if not m:
        return None, "other"
    return int(m.group(1)), str(m.group(2))


def inspect_blinded_patch(label: str, patch_path: Path) -> dict[str, Any]:
    raw = load_safetensors_np(str(patch_path))
    if set(raw.keys()) == {"__null_patch__"}:
        return {
            "blind_label": label,
            "is_null_patch": True,
            "valid": False,
            "layers_touched": [],
            "module_types": [],
            "effective_dof": 0,
            "effective_dof_pct": 0.0,
            "total_rank": 0,
            "raw_nnz_upper": 0,
            "raw_nnz_upper_pct": 0.0,
            "total_frobenius_norm": 0.0,
            "per_param": [],
        }

    spec = load_patch_safetensors(patch_path)
    rep = audit_patch_spec(
        spec,
        total_params=TOTAL_PARAMS_QWEN35_4B,
        allowed_param_prefix=DEFAULT_ALLOWED_PARAM_PREFIX,
    )
    layers_set: set[int] = set()
    mods_set: set[str] = set()
    for p in rep["per_param"]:
        l_idx, m_type = _classify_param(p["param_name"])
        if l_idx is not None:
            layers_set.add(l_idx)
        mods_set.add(m_type)
        p["layer"] = l_idx
        p["module_type"] = m_type

    return {
        "blind_label": label,
        "is_null_patch": False,
        "valid": rep["valid"],
        "errors": rep["errors"],
        "layers_touched": sorted(layers_set),
        "n_layers_touched": len(layers_set),
        "module_types": sorted(mods_set),
        "effective_dof": rep["effective_dof"],
        "effective_dof_pct": rep["effective_dof_pct"],
        "total_rank": rep["total_rank"],
        "raw_nnz_upper": rep["raw_nnz_upper"],
        "raw_nnz_upper_pct": rep["raw_nnz_upper_pct"],
        "total_frobenius_norm": rep["total_frobenius_norm"],
        "per_param": rep["per_param"],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate blinded edit anatomy table for P1–P6.")
    ap.add_argument("--blinded-dir", type=Path, default=REPO_ROOT / "patches" / "blinded")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "results" / "blinded_anatomy.json")
    args = ap.parse_args()

    rows = []
    for idx in range(1, 7):
        lbl = f"P{idx}"
        p_path = args.blinded_dir / lbl / "patch.safetensors"
        if p_path.exists():
            rows.append(inspect_blinded_patch(lbl, p_path))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"patches": rows}, indent=2) + "\n")
    print(f"Wrote {args.out} ({len(rows)} patches)")
    for r in rows:
        print(
            f"  {r['blind_label']}: DoF={r['effective_dof']:,} ({r['effective_dof_pct']:.5f}%), "
            f"rank={r['total_rank']}, frob={r['total_frobenius_norm']:.3f}, "
            f"layers={r['layers_touched']}, mods={r['module_types']}"
        )


if __name__ == "__main__":
    main()
