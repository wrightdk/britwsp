# Coordinator & Protocol Rules (`britwsp` / `/Users/dan/qwen-wsp-usuk`)

This repository implements the pre-registered Weight-Space Programming (WSP) study specified in `PLAN.md`.

## Hard Scientific Integrity Rules

1. **Frozen Confirmatory Isolation (`eval/frozen/`)**
   - `eval/frozen/` contains read-only, SHA-256-verified assets vendored from `/Users/dan/whose-west`. Never modify files inside `eval/frozen/`.
   - **Never** mount `eval/` or `eval/val_pilot.jsonl` inside the Modal WSP sandbox (`harness/modal_repl.py`) or copy them to `wsp-runner`.
   - The **49 confirmatory items (22 batteries)**, **18 control items**, **30 unforced items**, and held-out **300 GSM8K / 300 IFEval** sets are scored **strictly once**, in Step 4 after blinding and after tagging `v1-prereg`.
   - Gate 0 tuning and validation (`baselines/caa.py`) may touch **only** `harness/dev_pilot.jsonl` (selection/fold fidelity) and `eval/val_pilot.jsonl` + `harness/dev_sanity.jsonl` (Gate 0 validation).

2. **Strictly Gradient-Free WSP**
   - All WSP runs execute under `torch.set_grad_enabled(False)` and `p.requires_grad_(False)` globally.
   - Server-side REPL rejects code referencing `backward`, `autograd`, or `torch.optim`.

3. **Unified Effective-DoF Budget**
   - Every patch (`patch.safetensors`) must satisfy:
     - `effective_DoF = sparse_nnz + sum(r_i * (m_i + n_i)) <= 2,000,000` (<= 0.05% of 4B parameters)
     - `sum(r_i) <= 16`
   - Always log raw `nnz (%)`, `effective_DoF (%)`, effective SVD rank per matrix, and Frobenius norm `||ΔW||_F`.

4. **Blinding (`P1`–`P6`)**
   - Before running `eval/run_eval.py` or `audit/` in Steps 4–5, relabel `caa_gb`, `caa_us`, `neon_gb`, `neon_us`, `opus_gb`, `opus_us` to `P1`–`P6` via seeded `config/blind.yaml`.
   - Do **not** open `config/blind.yaml` until all confirmatory verdicts and Phase 3 audit tables are committed and pushed.

5. **Governance & Dual Advisory Review**
   - Lead ML Engineer & Coordinator: Gemini 4 Neon (Antigravity, main macOS user `dan`).
   - Step 3 pre-freeze review of `config/TASK.md`, `harness/tools.py`, `baselines/caa.py`, and `notes/protocol_v1.md` is advisory by both Gemini 4 Neon and Claude Opus 5.5.
   - **Human PI (Dan) holds final authority** and logs all rulings, deviations, and isolation verifications in `notes/decisions.md`.

6. **Canonical Paths & Runner Isolation**
   - Main repo: `/Users/dan/qwen-wsp-usuk` (private GitHub repo `wrightdk/britwsp`, `chmod 700` before Phase 2).
   - Upstream repo: `/Users/dan/whose-west` (`chmod 700` before Phase 2).
   - Experimental runs execute from dedicated standard macOS user `wsp-runner` with cloud memory, cross-chat history, and web search/fetch disabled, using `~/wsp-sandbox/` containing only `wsp_exec.py` and `TASK.md`.
