"""Standalone deterministic patch applier exported alongside patch.safetensors."""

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
