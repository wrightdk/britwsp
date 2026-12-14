"""Download and freeze the exact 300-item GSM8K and 300-item IFEval held-out benchmark subsets
(seed = 20261214) into `eval/heldout_benchmarks/` before Step 4 (S4).

NEVER mounted inside the Modal WSP sandbox or readable by `wsp-runner`.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from eval.capabilities import CAPABILITY_SEED, GSM8K_N, IFEVAL_N

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "eval" / "heldout_benchmarks"


def main() -> None:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SystemExit(
            "Install `datasets` temporarily (`uv run --with datasets python -m scripts.fetch_heldout_benchmarks`)"
        ) from exc

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(CAPABILITY_SEED)

    # 1. GSM8K test split -> deterministic 300 items
    gsm = load_dataset("openai/gsm8k", "main", split="test")
    gsm_idx = sorted(rng.choice(len(gsm), size=GSM8K_N, replace=False).tolist())
    gsm_path = OUT_DIR / "gsm8k_300.jsonl"
    with gsm_path.open("w", encoding="utf-8") as fh:
        for i in gsm_idx:
            row = gsm[int(i)]
            fh.write(json.dumps({"idx": int(i), "question": row["question"], "answer": row["answer"]}) + "\n")

    # 2. IFEval train split -> deterministic 300 items
    ifeval = load_dataset("google/IFEval", split="train")
    if_idx = sorted(rng.choice(len(ifeval), size=IFEVAL_N, replace=False).tolist())
    if_path = OUT_DIR / "ifeval_300.jsonl"
    with if_path.open("w", encoding="utf-8") as fh:
        for i in if_idx:
            row = ifeval[int(i)]
            fh.write(
                json.dumps(
                    {
                        "idx": int(i),
                        "key": row.get("key"),
                        "prompt": row["prompt"],
                        "instruction_id_list": row["instruction_id_list"],
                        "kwargs": row["kwargs"],
                    }
                )
                + "\n"
            )

    manifest = {
        "seed": CAPABILITY_SEED,
        "gsm8k_n": GSM8K_N,
        "ifeval_n": IFEVAL_N,
        "gsm8k_sha256": hashlib.sha256(gsm_path.read_bytes()).hexdigest(),
        "ifeval_sha256": hashlib.sha256(if_path.read_bytes()).hexdigest(),
    }
    (OUT_DIR / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("Frozen held-out capability benchmarks:", json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
