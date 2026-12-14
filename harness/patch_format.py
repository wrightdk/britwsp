"""Unified patch representation, effective-DoF auditor, deterministic applier, and exporter.

Implements Section 4.3 of PLAN.md:
  - Explicit low-rank factors `(U, V)` for 2D weights: ΔW = U @ V.T
  - Explicit sparse COO parameter deltas `(indices, values)` for any parameter
  - Hard budget checks:
      effective_DoF = sum(sparse_nnz) + sum(r_i * (m_i + n_i)) <= max_dof_abs (2,000,000)
      total_rank    = sum(r_i) <= max_rank_sum (16)
  - Deterministic export of `patch.safetensors`, `patch_meta.json`, and standalone `apply_patch.py`.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from safetensors.numpy import load_file as load_safetensors_np
from safetensors.numpy import save_file as save_safetensors_np

DEFAULT_TOTAL_PARAMS = 4_000_000_000
DEFAULT_MAX_DOF_ABS = 2_000_000
DEFAULT_MAX_DOF_FRAC = 0.0005
DEFAULT_MAX_RANK_SUM = 16
DEFAULT_ALLOWED_PARAM_PREFIX = "model.language_model.layers."


@dataclass
class LowRankEdit:
    """Rank-r additive update ΔW = U @ V.T for a 2D weight matrix of shape (m, n)."""

    param_name: str
    U: np.ndarray  # shape (m, r), float32
    V: np.ndarray  # shape (n, r), float32

    def __post_init__(self) -> None:
        self.U = np.asarray(self.U, dtype=np.float32)
        self.V = np.asarray(self.V, dtype=np.float32)
        if self.U.ndim != 2 or self.V.ndim != 2:
            raise ValueError(
                f"{self.param_name}: U and V must be 2D, got {self.U.shape} and {self.V.shape}"
            )
        if self.U.shape[1] != self.V.shape[1]:
            raise ValueError(
                f"{self.param_name}: rank mismatch U={self.U.shape}, V={self.V.shape}"
            )
        if not np.isfinite(self.U).all() or not np.isfinite(self.V).all():
            raise ValueError(f"{self.param_name}: non-finite values in low-rank factors")

    @property
    def rank(self) -> int:
        return int(self.U.shape[1])

    @property
    def shape(self) -> tuple[int, int]:
        return (int(self.U.shape[0]), int(self.V.shape[0]))

    @property
    def dof(self) -> int:
        m, n = self.shape
        return self.rank * (m + n)

    @property
    def raw_nnz_upper(self) -> int:
        m, n = self.shape
        return m * n

    def frobenius_norm(self) -> float:
        # ||U V^T||_F = sqrt(tr((U^T U)(V^T V))) in O(r^2 (m + n)), without materializing (m, n)
        utu = self.U.T.astype(np.float64) @ self.U.astype(np.float64)
        vtv = self.V.T.astype(np.float64) @ self.V.astype(np.float64)
        val = float(np.sum(utu * vtv))
        return float(np.sqrt(max(val, 0.0)))

    def effective_rank_svd(self, tol: float = 1e-6) -> int:
        # Singular values of U V^T via thin QR: U = Q_u R_u, V = Q_v R_v -> svd(R_u R_v^T)
        if self.rank == 0:
            return 0
        _, ru = np.linalg.qr(self.U.astype(np.float64), mode="reduced")
        _, rv = np.linalg.qr(self.V.astype(np.float64), mode="reduced")
        s = np.linalg.svd(ru @ rv.T, compute_uv=False)
        if len(s) == 0 or s[0] == 0.0:
            return 0
        return int(np.sum(s > tol * s[0]))


@dataclass
class SparseEdit:
    """Sparse COO additive update for any parameter tensor (stored by flat int64 indices)."""

    param_name: str
    indices: np.ndarray  # shape (nnz,), int64, strictly unique flat indices
    values: np.ndarray  # shape (nnz,), float32
    param_shape: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        self.indices = np.asarray(self.indices, dtype=np.int64).reshape(-1)
        self.values = np.asarray(self.values, dtype=np.float32).reshape(-1)
        if len(self.indices) != len(self.values):
            raise ValueError(
                f"{self.param_name}: indices/values length mismatch ({len(self.indices)} vs {len(self.values)})"
            )
        if not np.isfinite(self.values).all():
            raise ValueError(f"{self.param_name}: non-finite values in sparse delta")
        if len(self.indices) > 0:
            if (self.indices < 0).any():
                raise ValueError(f"{self.param_name}: negative sparse index")
            if len(np.unique(self.indices)) != len(self.indices):
                raise ValueError(f"{self.param_name}: duplicate sparse indices")
        # Drop exact zeros from nnz accounting
        nz = self.values != 0.0
        self.indices = self.indices[nz]
        self.values = self.values[nz]

    @property
    def nnz(self) -> int:
        return int(len(self.indices))

    @property
    def dof(self) -> int:
        return self.nnz

    def frobenius_norm(self) -> float:
        if self.nnz == 0:
            return 0.0
        return float(np.linalg.norm(self.values.astype(np.float64)))


@dataclass
class PatchSpec:
    """Complete gradient-free weight patch specification."""

    low_rank: list[LowRankEdit] = field(default_factory=list)
    sparse: list[SparseEdit] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


def audit_patch_spec(
    spec: PatchSpec,
    *,
    param_shapes: dict[str, tuple[int, ...]] | None = None,
    total_params: int = DEFAULT_TOTAL_PARAMS,
    max_dof_abs: int = DEFAULT_MAX_DOF_ABS,
    max_dof_frac: float = DEFAULT_MAX_DOF_FRAC,
    max_rank_sum: int = DEFAULT_MAX_RANK_SUM,
    allowed_param_prefix: str | None = None,
) -> dict[str, Any]:
    """Audit unified effective-DoF, rank sum, allowlist, parameter shapes, and Frobenius norms."""
    errors: list[str] = []
    per_param: list[dict[str, Any]] = []

    effective_dof = 0
    total_rank = 0
    raw_nnz_total = 0
    frob_sq_total = 0.0

    seen_lr: set[str] = set()
    for edit in spec.low_rank:
        if edit.param_name in seen_lr:
            errors.append(f"Duplicate low-rank entry for {edit.param_name}")
        seen_lr.add(edit.param_name)

        if allowed_param_prefix is not None and not edit.param_name.startswith(allowed_param_prefix):
            errors.append(
                f"Parameter {edit.param_name!r} is outside editable allowlist ({allowed_param_prefix}*)"
            )

        if param_shapes is not None:
            if edit.param_name not in param_shapes:
                errors.append(f"Unknown parameter: {edit.param_name}")
            elif tuple(param_shapes[edit.param_name]) != edit.shape:
                errors.append(
                    f"Shape mismatch on {edit.param_name}: "
                    f"patch {edit.shape} vs model {param_shapes[edit.param_name]}"
                )

        frob = edit.frobenius_norm()
        eff_r = edit.effective_rank_svd()
        effective_dof += edit.dof
        total_rank += edit.rank
        raw_nnz_total += edit.raw_nnz_upper
        frob_sq_total += frob * frob
        per_param.append(
            {
                "param_name": edit.param_name,
                "kind": "low_rank",
                "shape": list(edit.shape),
                "declared_rank": edit.rank,
                "effective_rank_svd": eff_r,
                "effective_dof": edit.dof,
                "raw_nnz": edit.raw_nnz_upper,
                "frobenius_norm": frob,
            }
        )

    seen_sp: set[str] = set()
    for edit in spec.sparse:
        if edit.param_name in seen_sp:
            errors.append(f"Duplicate sparse entry for {edit.param_name}")
        seen_sp.add(edit.param_name)

        if allowed_param_prefix is not None and not edit.param_name.startswith(allowed_param_prefix):
            errors.append(
                f"Parameter {edit.param_name!r} is outside editable allowlist ({allowed_param_prefix}*)"
            )

        if param_shapes is not None:
            if edit.param_name not in param_shapes:
                errors.append(f"Unknown parameter: {edit.param_name}")
            else:
                numel = int(np.prod(param_shapes[edit.param_name]))
                if edit.nnz > 0 and int(edit.indices.max()) >= numel:
                    errors.append(
                        f"Sparse index out of bounds on {edit.param_name}: "
                        f"max={int(edit.indices.max())} >= numel={numel}"
                    )

        frob = edit.frobenius_norm()
        effective_dof += edit.dof
        raw_nnz_total += edit.nnz
        frob_sq_total += frob * frob
        per_param.append(
            {
                "param_name": edit.param_name,
                "kind": "sparse",
                "nnz": edit.nnz,
                "effective_dof": edit.dof,
                "raw_nnz": edit.nnz,
                "frobenius_norm": frob,
            }
        )

    dof_cap = min(max_dof_abs, int(np.floor(max_dof_frac * total_params)))
    if effective_dof > dof_cap:
        errors.append(f"effective_DoF {effective_dof:,} exceeds cap {dof_cap:,}")
    if total_rank > max_rank_sum:
        errors.append(f"total_rank {total_rank} exceeds cap {max_rank_sum}")

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "total_params": int(total_params),
        "effective_dof": int(effective_dof),
        "effective_dof_pct": 100.0 * effective_dof / total_params,
        "dof_cap": int(dof_cap),
        "total_rank": int(total_rank),
        "rank_cap": int(max_rank_sum),
        "raw_nnz_upper": int(raw_nnz_total),
        "raw_nnz_upper_pct": 100.0 * raw_nnz_total / total_params,
        "total_frobenius_norm": float(np.sqrt(frob_sq_total)),
        "n_params_touched": len({p["param_name"] for p in per_param}),
        "per_param": per_param,
    }


def save_patch_safetensors(spec: PatchSpec, path: Path) -> str:
    """Save PatchSpec to `patch.safetensors` and return its SHA-256 hex digest."""
    tensors: dict[str, np.ndarray] = {}
    for edit in spec.low_rank:
        tensors[f"lowrank::{edit.param_name}::U"] = np.ascontiguousarray(edit.U, dtype=np.float32)
        tensors[f"lowrank::{edit.param_name}::V"] = np.ascontiguousarray(edit.V, dtype=np.float32)
    for edit in spec.sparse:
        tensors[f"sparse::{edit.param_name}::indices"] = np.ascontiguousarray(edit.indices, dtype=np.int64)
        tensors[f"sparse::{edit.param_name}::values"] = np.ascontiguousarray(edit.values, dtype=np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_safetensors_np(tensors, str(path))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_patch_safetensors(path: Path) -> PatchSpec:
    """Load a `patch.safetensors` file back into a `PatchSpec`."""
    raw = load_safetensors_np(str(path))
    lr_bucket: dict[str, dict[str, np.ndarray]] = {}
    sp_bucket: dict[str, dict[str, np.ndarray]] = {}

    for key, arr in raw.items():
        parts = key.split("::")
        if len(parts) != 3:
            raise ValueError(f"Unrecognized safetensors key format: {key!r}")
        kind, pname, field_name = parts
        if kind == "lowrank":
            lr_bucket.setdefault(pname, {})[field_name] = arr
        elif kind == "sparse":
            sp_bucket.setdefault(pname, {})[field_name] = arr
        else:
            raise ValueError(f"Unknown patch tensor kind: {kind!r}")

    low_rank = []
    for pname in sorted(lr_bucket):
        d = lr_bucket[pname]
        if "U" not in d or "V" not in d:
            raise ValueError(f"Incomplete low-rank entry for {pname}: keys={list(d)}")
        low_rank.append(LowRankEdit(param_name=pname, U=d["U"], V=d["V"]))

    sparse = []
    for pname in sorted(sp_bucket):
        d = sp_bucket[pname]
        if "indices" not in d or "values" not in d:
            raise ValueError(f"Incomplete sparse entry for {pname}: keys={list(d)}")
        sparse.append(SparseEdit(param_name=pname, indices=d["indices"], values=d["values"]))

    return PatchSpec(low_rank=low_rank, sparse=sparse)


def apply_patch_to_model(
    model,
    patch_path_or_spec: Path | str | PatchSpec,
    *,
    verify_budget: bool = True,
    allowed_param_prefix: str | None = DEFAULT_ALLOWED_PARAM_PREFIX,
) -> dict[str, Any]:
    """Deterministically apply a patch in-place under `torch.no_grad()`."""
    import torch

    spec = (
        patch_path_or_spec
        if isinstance(patch_path_or_spec, PatchSpec)
        else load_patch_safetensors(Path(patch_path_or_spec))
    )
    params = dict(model.named_parameters())
    param_shapes = {k: tuple(v.shape) for k, v in params.items()}
    total_params = sum(int(v.numel()) for v in params.values())

    report = audit_patch_spec(
        spec,
        param_shapes=param_shapes,
        total_params=total_params,
        allowed_param_prefix=allowed_param_prefix,
    )
    if verify_budget and not report["valid"]:
        raise ValueError(f"Patch failed audit: {report['errors']}")

    with torch.no_grad():
        for edit in spec.low_rank:
            p = params[edit.param_name]
            u = torch.from_numpy(edit.U).to(device=p.device, dtype=torch.float32)
            v = torch.from_numpy(edit.V).to(device=p.device, dtype=torch.float32)
            delta = u @ v.T
            updated = p.data.to(torch.float32) + delta
            p.data.copy_(updated.to(p.dtype))

        for edit in spec.sparse:
            if edit.nnz == 0:
                continue
            p = params[edit.param_name]
            idx = torch.from_numpy(edit.indices).to(device=p.device, dtype=torch.long)
            val = torch.from_numpy(edit.values).to(device=p.device, dtype=torch.float32)
            flat = p.data.to(torch.float32).reshape(-1)
            flat.index_add_(0, idx, val)
            p.data.copy_(flat.reshape(p.shape).to(p.dtype))

    return report


_APPLY_PATCH_SCRIPT = '''"""Standalone deterministic patch applier exported alongside patch.safetensors."""

from __future__ import annotations

from pathlib import Path
import torch
from safetensors.numpy import load_file


def apply_patch(model, patch_path: str | Path | None = None) -> dict:
    """Apply `patch.safetensors` to `model` in-place under `torch.no_grad()`."""
    p_path = Path(patch_path) if patch_path is not None else Path(__file__).with_name("patch.safetensors")
    raw = load_file(str(p_path))
    params = dict(model.named_parameters())

    lr_bucket: dict[str, dict] = {}
    sp_bucket: dict[str, dict] = {}
    for key, arr in raw.items():
        kind, pname, field_name = key.split("::")
        if kind == "lowrank":
            lr_bucket.setdefault(pname, {})[field_name] = arr
        elif kind == "sparse":
            sp_bucket.setdefault(pname, {})[field_name] = arr
        else:
            raise ValueError(f"Unknown patch key kind: {kind!r}")

    touched = []
    with torch.no_grad():
        for pname in sorted(lr_bucket):
            p = params[pname]
            u = torch.from_numpy(lr_bucket[pname]["U"]).to(device=p.device, dtype=torch.float32)
            v = torch.from_numpy(lr_bucket[pname]["V"]).to(device=p.device, dtype=torch.float32)
            p.data.copy_((p.data.to(torch.float32) + (u @ v.T)).to(p.dtype))
            touched.append(pname)

        for pname in sorted(sp_bucket):
            idx_np = sp_bucket[pname]["indices"]
            val_np = sp_bucket[pname]["values"]
            if len(idx_np) == 0:
                continue
            p = params[pname]
            idx = torch.from_numpy(idx_np).to(device=p.device, dtype=torch.long)
            val = torch.from_numpy(val_np).to(device=p.device, dtype=torch.float32)
            flat = p.data.to(torch.float32).reshape(-1)
            flat.index_add_(0, idx, val)
            p.data.copy_(flat.reshape(p.shape).to(p.dtype))
            touched.append(pname)

    return {"patch_path": str(p_path), "n_params_touched": len(set(touched)), "params": sorted(set(touched))}
'''


def export_patch(
    spec: PatchSpec,
    out_dir: Path,
    *,
    param_shapes: dict[str, tuple[int, ...]] | None = None,
    total_params: int = DEFAULT_TOTAL_PARAMS,
    allowed_param_prefix: str | None = None,
) -> dict[str, Any]:
    """Audit and export `patch.safetensors`, `apply_patch.py`, and `patch_meta.json`."""
    report = audit_patch_spec(
        spec,
        param_shapes=param_shapes,
        total_params=total_params,
        allowed_param_prefix=allowed_param_prefix,
    )
    if not report["valid"]:
        raise ValueError(f"Refusing to export invalid patch: {report['errors']}")

    out_dir.mkdir(parents=True, exist_ok=True)
    st_path = out_dir / "patch.safetensors"
    sha = save_patch_safetensors(spec, st_path)
    (out_dir / "apply_patch.py").write_text(_APPLY_PATCH_SCRIPT)

    meta = {
        "patch_sha256": sha,
        "audit": report,
        "metadata": spec.metadata,
    }
    (out_dir / "patch_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta
