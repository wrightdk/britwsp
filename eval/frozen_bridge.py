"""Read-only bridge to the frozen `whose-west` scorer (`eval/frozen/src/score.py`).

Verifies `eval/frozen/MANIFEST.sha256` on load and imports `score.py` unmodified
without pulling in SPSS/pyreadstat dependencies.
"""

from __future__ import annotations

import hashlib
import importlib.util
import sys
import types
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
FROZEN_DIR = REPO_ROOT / "eval" / "frozen"
MANIFEST_PATH = FROZEN_DIR / "MANIFEST.sha256"

_CACHED_SCORE = None


def verify_frozen_manifest(manifest_path: Path = MANIFEST_PATH) -> int:
    """Verify SHA-256 of every file listed in eval/frozen/MANIFEST.sha256."""
    if not manifest_path.exists():
        raise FileNotFoundError(f"Frozen manifest not found: {manifest_path}")
    frozen_root = manifest_path.parent
    checked = 0
    for line in manifest_path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        expected_hash, rel_path = line.split("  ", 1)
        fp = frozen_root / rel_path
        if not fp.exists():
            raise FileNotFoundError(f"Missing frozen file: {fp}")
        actual_hash = hashlib.sha256(fp.read_bytes()).hexdigest()
        if actual_hash != expected_hash:
            raise RuntimeError(
                f"SHA-256 mismatch on frozen asset {rel_path}: "
                f"expected {expected_hash}, got {actual_hash}"
            )
        checked += 1
    return checked


def _install_frozen_shims() -> None:
    """Provide lightweight `src.adapters.common` and `src.uniform_baseline` shims
    matching `whose-west` verbatim so `eval/frozen/src/score.py` imports unmodified
    without requiring `pyreadstat` or `build_distributions`."""
    if "src" not in sys.modules:
        src_pkg = types.ModuleType("src")
        src_pkg.__path__ = [str(FROZEN_DIR / "src")]
        sys.modules["src"] = src_pkg

    if "src.adapters" not in sys.modules:
        adapters_pkg = types.ModuleType("src.adapters")
        adapters_pkg.__path__ = [str(FROZEN_DIR / "src" / "adapters")]
        sys.modules["src.adapters"] = adapters_pkg

    if "src.adapters.common" not in sys.modules:
        common_mod = types.ModuleType("src.adapters.common")
        common_mod.ROOT = FROZEN_DIR
        sys.modules["src.adapters.common"] = common_mod

    if "src.uniform_baseline" not in sys.modules:
        ub_mod = types.ModuleType("src.uniform_baseline")
        RHO = 0.3

        def battery_weight(m):
            m = np.asarray(m, dtype=float)
            return m / (1.0 + RHO * (m - 1.0))

        def _jsd_bits(p: np.ndarray, q: np.ndarray) -> float:
            p = np.asarray(p, dtype=float)
            q = np.asarray(q, dtype=float)
            m = 0.5 * (p + q)

            def _h(x):
                nz = x[x > 0]
                return float(-(nz * np.log2(nz)).sum())

            return max(0.0, _h(m) - 0.5 * (_h(p) + _h(q)))

        def item_scores(shares):
            import pandas as pd

            rows = []
            for (m_name, v_name), s in shares.items():
                gb, us = s["GB"], s["US"]
                u = np.full(len(gb), 1.0 / len(gb))
                gap = float(np.sqrt(_jsd_bits(gb, us)))
                d_u_gb = float(np.sqrt(_jsd_bits(u, gb)))
                d_u_us = float(np.sqrt(_jsd_bits(u, us)))
                rows.append(
                    {
                        "module": m_name,
                        "var": v_name,
                        "d_gb_us": gap,
                        "d_u_gb": d_u_gb / gap,
                        "d_u_us": d_u_us / gap,
                        "score": (d_u_us - d_u_gb) / gap,
                    }
                )
            return pd.DataFrame(rows)

        ub_mod.RHO = RHO
        ub_mod.battery_weight = battery_weight
        ub_mod.item_scores = item_scores
        sys.modules["src.uniform_baseline"] = ub_mod


def load_frozen_score(verify: bool = True):
    """Load and return the unmodified `eval/frozen/src/score.py` module."""
    global _CACHED_SCORE
    if verify:
        verify_frozen_manifest()
    if _CACHED_SCORE is not None:
        return _CACHED_SCORE

    _install_frozen_shims()
    score_path = FROZEN_DIR / "src" / "score.py"
    spec = importlib.util.spec_from_file_location("frozen_whose_west_score", score_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["frozen_whose_west_score"] = mod
    spec.loader.exec_module(mod)
    _CACHED_SCORE = mod
    return mod


def signflip_p_onesided(
    D: np.ndarray,
    W: np.ndarray,
    S: np.ndarray,
    alternative: str,
) -> float:
    """One-sided battery-level sign-flip p-value using frozen `score.pattern_t`.

    alternative:
      - 'greater': tests H1: effect > 0 (share of patterns with t >= obs - tol)
      - 'less':    tests H1: effect < 0 (share of patterns with t <= obs + tol)
    """
    sc = load_frozen_score(verify=False)
    t = sc.pattern_t(S, D, W)
    obs = t[..., :1]
    tol = 1e-9 * np.where(np.isfinite(obs), np.maximum(np.abs(obs), 1.0), 1.0)
    if alternative == "greater":
        p = (t >= obs - tol).mean(-1)
    elif alternative == "less":
        p = (t <= obs + tol).mean(-1)
    else:
        raise ValueError(f"alternative must be 'greater' or 'less', got {alternative!r}")
    return float(p)
