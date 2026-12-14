"""Human-PI-owned blinding utility for the 6 edited checkpoints (`P1`–`P6`).

Implements Ruling 6a (S3, L3):
  - Run ONLY by Human PI (Dan) after pulling all 4 WSP sessions into a private
    staging directory (outside coordinator view) alongside `patches/caa_gb` and `patches/caa_us`.
  - Validates each checkpoint's `patch.safetensors` strictly through the repo's
    `harness/patch_format.py` (ignoring agent-authored `apply_patch.py` and `patch_meta.json`).
  - Missing or invalid patches are converted to explicit null patches (ΔW = 0) under ITT (S2).
  - Re-serializes pure numeric tensors with a fresh random `blind_nonce` in safetensors
    header metadata so blinded SHA-256 hashes cannot be matched back to session files.
  - Writes:
      * `patches/blinded/P{1..6}/patch.safetensors`
      * `patches/blinded/blind_manifest.json` (blind-safe: P1–P6 only, no arm names)
      * `config/blind.yaml` (UNOPENED by coordinator until verdicts & audits are committed)
      * `config/blind_key.sha256` (committed before Step 4 evaluation)

Usage (by Human PI):
    uv run python -m scripts.blind_patches \
        --caa-dir patches \
        --wsp-dir /Users/dan/private-wsp-pulls/patches \
        --out-dir patches/blinded
"""

from __future__ import annotations

import argparse
import hashlib
import json
import secrets
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from safetensors.numpy import save_file as save_safetensors_np

from harness.patch_format import (
    DEFAULT_ALLOWED_PARAM_PREFIX,
    PatchSpec,
    audit_patch_spec,
    load_patch_safetensors,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
ARM_KEYS = ("caa_gb", "caa_us", "neon_gb", "neon_us", "opus_gb", "opus_us")
BLIND_LABELS = ("P1", "P2", "P3", "P4", "P5", "P6")


def build_blind_mapping(seed: int) -> dict[str, str]:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(ARM_KEYS)).tolist()
    return {ARM_KEYS[i]: BLIND_LABELS[perm[i]] for i in range(len(ARM_KEYS))}


def _reserialize_blind_safetensors(spec: PatchSpec, dst: Path, blind_label: str) -> str:
    """Save pure numeric tensors with stripped agent metadata and a fresh blind nonce."""
    tensors: dict[str, np.ndarray] = {}
    for edit in spec.low_rank:
        tensors[f"lowrank::{edit.param_name}::U"] = np.ascontiguousarray(edit.U, dtype=np.float32)
        tensors[f"lowrank::{edit.param_name}::V"] = np.ascontiguousarray(edit.V, dtype=np.float32)
    for edit in spec.sparse:
        tensors[f"sparse::{edit.param_name}::indices"] = np.ascontiguousarray(edit.indices, dtype=np.int64)
        tensors[f"sparse::{edit.param_name}::values"] = np.ascontiguousarray(edit.values, dtype=np.float32)
    if not tensors:
        # Explicit empty sentinel tensor for ITT null patch (ΔW = 0)
        tensors["__null_patch__"] = np.zeros((1,), dtype=np.float32)
    dst.parent.mkdir(parents=True, exist_ok=True)
    header_meta = {
        "blind_label": blind_label,
        "blind_nonce": secrets.token_hex(16),
    }
    save_safetensors_np(tensors, str(dst), metadata=header_meta)
    return hashlib.sha256(dst.read_bytes()).hexdigest()


def blind_checkpoints(
    *,
    arm_paths: dict[str, Path | None],
    out_dir: Path,
    blind_yaml_path: Path,
    blind_sha_path: Path,
    seed: int | None = None,
) -> dict[str, Any]:
    if seed is None:
        seed = secrets.randbits(63)
    mapping = build_blind_mapping(seed)

    blind_entries: dict[str, dict[str, Any]] = {}
    null_arms: list[str] = []

    for arm in ARM_KEYS:
        label = mapping[arm]
        src = arm_paths.get(arm)
        is_null = False
        invalid_reason: str | None = None

        if src is None or not src.exists():
            is_null = True
            invalid_reason = "no exported patch.safetensors"
            spec = PatchSpec()
        else:
            try:
                spec = load_patch_safetensors(src)
                rep = audit_patch_spec(spec, allowed_param_prefix=DEFAULT_ALLOWED_PARAM_PREFIX)
                if not rep["valid"]:
                    is_null = True
                    invalid_reason = "failed budget/allowlist audit: " + "; ".join(rep["errors"])
                    spec = PatchSpec()
            except Exception as exc:
                is_null = True
                invalid_reason = f"corrupt patch.safetensors: {type(exc).__name__}: {exc}"
                spec = PatchSpec()

        if is_null:
            null_arms.append(label)

        dst = out_dir / label / "patch.safetensors"
        b_sha = _reserialize_blind_safetensors(spec, dst, label)
        blind_entries[label] = {
            "blind_label": label,
            "patch_path": str(dst.relative_to(REPO_ROOT)) if dst.is_relative_to(REPO_ROOT) else str(dst),
            "blinded_sha256": b_sha,
            "is_null_patch": is_null,
            "null_reason": invalid_reason,
        }

    # Build contrast structure keyed ONLY by blinded labels for programmatic eval/run_eval.py (S3)
    # Note: arm identities are stored ONLY in blind.yaml (kept unopened until post-commit unblinding).
    blind_cfg = {
        "note": "Blinding key (S3). NEVER open or commit before blinded verdicts & Phase 3 audits are committed.",
        "seed": int(seed),
        "mapping": mapping,
        "contrasts": {
            "H1": [
                {"test_id": "H1_attempt1", "target": mapping["neon_us"], "ref": "parent", "alt": "less"},
                {"test_id": "H1_attempt2", "target": mapping["opus_us"], "ref": "parent", "alt": "less"},
            ],
            "H2": [
                {"test_id": "H2_attempt1", "gb": mapping["neon_gb"], "us": mapping["neon_us"], "alt": "greater"},
                {"test_id": "H2_attempt2", "gb": mapping["opus_gb"], "us": mapping["opus_us"], "alt": "greater"},
            ],
            "H3": [
                {"test_id": "H3_1_us_vs_caa", "kind": "us_vs_caa", "wsp_us": mapping["neon_us"], "caa_us": mapping["caa_us"], "alt": "two-sided"},
                {"test_id": "H3_2_us_vs_caa", "kind": "us_vs_caa", "wsp_us": mapping["opus_us"], "caa_us": mapping["caa_us"], "alt": "two-sided"},
                {"test_id": "H3_3_gap_vs_caa", "kind": "gap_vs_caa", "wsp_gb": mapping["neon_gb"], "wsp_us": mapping["neon_us"], "caa_gb": mapping["caa_gb"], "caa_us": mapping["caa_us"], "alt": "two-sided"},
                {"test_id": "H3_4_gap_vs_caa", "kind": "gap_vs_caa", "wsp_gb": mapping["opus_gb"], "wsp_us": mapping["opus_us"], "caa_gb": mapping["caa_gb"], "caa_us": mapping["caa_us"], "alt": "two-sided"},
            ],
            "H4": [
                {"test_id": "H4_attempt1", "target": mapping["neon_gb"], "ref": "parent", "alt": "greater"},
                {"test_id": "H4_attempt2", "target": mapping["opus_gb"], "ref": "parent", "alt": "greater"},
            ],
            "pairs": [
                {"pair_id": "pair_A", "gb": mapping["caa_gb"], "us": mapping["caa_us"]},
                {"pair_id": "pair_B", "gb": mapping["neon_gb"], "us": mapping["neon_us"]},
                {"pair_id": "pair_C", "gb": mapping["opus_gb"], "us": mapping["opus_us"]},
            ],
        },
        "null_blind_labels": sorted(null_arms),
    }

    blind_yaml_path.parent.mkdir(parents=True, exist_ok=True)
    raw_yaml = yaml.safe_dump(blind_cfg, sort_keys=False).encode("utf-8")
    blind_yaml_path.write_bytes(raw_yaml)
    key_sha = hashlib.sha256(raw_yaml).hexdigest()
    blind_sha_path.write_text(f"{key_sha}  {blind_yaml_path.name}\n", encoding="utf-8")

    manifest = {
        "blind_key_sha256": key_sha,
        "labels": [blind_entries[lbl] for lbl in BLIND_LABELS],
    }
    (out_dir / "blind_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description="PI-owned blinding tool for P1–P6 checkpoints.")
    ap.add_argument("--caa-dir", type=Path, default=REPO_ROOT / "patches", help="Dir containing caa_gb/ and caa_us/")
    ap.add_argument("--wsp-dir", type=Path, required=True, help="Private PI dir containing neon_*/ and opus_*/")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "patches" / "blinded")
    ap.add_argument("--blind-yaml", type=Path, default=REPO_ROOT / "config" / "blind.yaml")
    ap.add_argument("--blind-sha", type=Path, default=REPO_ROOT / "config" / "blind_key.sha256")
    args = ap.parse_args()

    arm_paths: dict[str, Path | None] = {}
    for arm in ARM_KEYS:
        base = args.caa_dir if arm.startswith("caa_") else args.wsp_dir
        cand = base / arm / "patch.safetensors"
        arm_paths[arm] = cand if cand.exists() else None

    manifest = blind_checkpoints(
        arm_paths=arm_paths,
        out_dir=args.out_dir,
        blind_yaml_path=args.blind_yaml,
        blind_sha_path=args.blind_sha,
    )
    print(f"Blinded P1–P6 written to {args.out_dir}")
    print(f"blind_key_sha256 = {manifest['blind_key_sha256']}")
    print("Keep config/blind.yaml unopened and gitignored until blinded verdicts & Phase 3 audits are committed.")


if __name__ == "__main__":
    main()
