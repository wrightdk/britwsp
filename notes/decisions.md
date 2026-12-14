# Decisions & Deviations Log

All Human PI rulings, environment/isolation verifications, and any protocol clarifications are recorded chronologically here.

---

## 2026-12-14 — Project Initialization (Step 0)
- **Canonical repository path:** `/Users/dan/qwen-wsp-usuk` (replaces the placeholder name `wsp-whose-west` in `PLAN.md`).
- **GitHub visibility:** `https://github.com/wrightdk/britwsp` confirmed **Private** by PI (Dan).
- **Upstream reference repo:** `/Users/dan/whose-west`.
- **Modal cache verification:** Confirmed `modal volume ls whose-west-hf-cache` contains `/huggingface` directory with pinned `Qwen/Qwen3.5-4B` snapshot.
- **Security hardening note (for Step 2):** `wsp_exec.py` will authenticate to the Modal REPL over HTTPS with a per-session bearer token rather than placing a Modal CLI token inside `wsp-runner`.
- **Frozen vendoring & baseline verification (Step 0):** Vendored 23 frozen files from `/Users/dan/whose-west` into `eval/frozen/` with `MANIFEST.sha256` and read-only (`a-w`) permissions. `make eval-parent` reproduced `Qwen/Qwen3.5-4B` parent baseline (`+0.1149`, valid mass `0.9868`), uniform baseline (`-0.2994`), and all three prompt-steering calibration rows (`steer_gb - default`: `D_js_T = +0.0418, T = 1.292`; `steer_us - default`: `D_js_T = -0.1801, T = 1.311`; `steer_gb - steer_us`: `D_js_T = +0.2236, T = 0.985`).
- **Pilot dev/val split (Step 0, seed `20261214`):** Partitioned the 80 strictly battery-disjoint `d_bc >= 0.10` pilot batteries (170 items) into `harness/dev_pilot.jsonl` (30 batteries, 60 items, all 5 survey modules) and `eval/val_pilot.jsonl` (50 batteries, 110 items, all 5 themes & 5 modules). Note: `civil liberties` has only 1 disjoint pilot battery (9 items), which cannot be split without violating strict battery disjointness; it was assigned to `val_pilot` (testing out-of-theme generalization at Gate 0). Zero battery overlap verified across dev, val, confirmatory, and control.

## 2026-12-14 — Reframing of research question (PI ruling, logged before Gate 0 results were seen)
- The study's question is now whether WSP is an effective way to shift Qwen3.5-4B towards British (or American) public opinion, compared with prompting and the steering-vector (CAA) baseline. Frontier model capability is not the focus. Neon and Opus 5.5 are the two systems that carry out the edits and are treated as two independent WSP attempts per direction.
- New confirmatory family H4 added: D_js_T(patch_gb − parent) > 0 for neon_gb and opus_gb, one-sided battery-level sign-flip, Holm-Bonferroni within the family at α = 0.05. This replaces the exploratory "+UK − default ceiling stress test". The note that prompt steering reached only +0.042 (p = 0.433) is kept.
- H1, H2, H3, gates, harness, blinding, DoF budget and audit are unchanged.
- Gate 0: caa_gb − parent on val_pilot will be reported descriptively. It is not a new pass/fail condition, because it was added after Step 1 began.

## 2026-12-14 — Step 1 (Gate 0: Multi-Layer Weight-Folded CAA) PASSED
- **Offline Modal L4 execution:** Loaded `Qwen/Qwen3.5-4B@851bf6e8...` offline (`block_network=True`, `use_kernels=False`, `AutoModelForMultimodalLM`, `4,539,265,536` params, 32 layers). Left-pad batch check max prob diff `0.000133`.
- **Selected patches (deterministic grid on `dev_pilot` + `dev_sanity`, zero confirmatory access):**
  - `patches/caa_gb`: `k = 4` (layers `[17, 18, 16, 9]` `mlp.down_proj.weight`), `α = +2.0`, `effective_DoF = 47,104` (`0.00104%`), `rank = 4`, `dev_ppl_inc = +2.17%`, `nat_flags = 0`, SHA-256 `4fa1aa85ebf3...`.
  - `patches/caa_us`: `k = 1` (layer `17` `mlp.down_proj.weight`), `α = -4.0`, `effective_DoF = 11,776` (`0.00026%`), `rank = 1`, `dev_ppl_inc = +3.25%`, `qa_acc = 0.85`, `nat_flags = 0`, SHA-256 `4aaa6f2642ac...`.
- **Fold fidelity vs. hook-based CAA on `dev_pilot` (threshold ≥ 75%):** `caa_us = 101.0%` (`-0.1147` vs `-0.1136`), `caa_gb - caa_us = 100.4%` (`+0.1761` vs `+0.1753`).
- **Gate 0 validation on unseen `eval/val_pilot.jsonl` (110 items, 50 batteries):**
  - `caa_us - parent`: `D_js_T = -0.1023` (one-sided `p = 0.02809 < 0.05`, `T = 0.960`, `D_js_em = -0.0618` `p = 0.0047`), `val_valid_mass = 0.9736 >= 0.95`.
  - `caa_gb - caa_us`: `D_js_T = +0.1247` (one-sided `p = 0.04765 < 0.05`, `T = 1.555`, `D_js_em = +0.1485` `p = 0.0022`).
  - `caa_gb - parent` (reported descriptively per PI ruling): `D_js_T = +0.0447` (`p = 0.16889`, `T = 1.495`, `D_js_em = +0.0891` `p = 0.0108`), `val_valid_mass = 0.9772 >= 0.95`.
- **Full report:** `results/gate0_caa_report.json`. All 49 confirmatory items, 18 controls, 30 unforced items, and GSM8K/IFEval remain 100% untouched.

## 2026-12-14 — Step 2 (Modal WSP REPL, Guardrails & 5-Turn Smoke Test) VERIFIED
- **Deployed app:** `britwsp-wsp-repl` (`https://d2704396--britwsp-wsp-repl-web-api.us-east.modal.run`), split cleanly into:
  - `WspReplWorker` (NVIDIA L4, `block_network=True`, `scaledown_window=600`, `max_containers=1`, read-only `whose-west-hf-cache`, volume-backed `wsp-sessions`, baked `dev_pilot.jsonl` & `dev_sanity.jsonl` only).
  - `web_api` (CPU FastAPI gateway validating per-session Bearer tokens against `modal.Dict("britwsp-session-tokens")`, so `wsp-runner` never needs a Modal CLI token).
- **5-turn end-to-end smoke test (`scripts/smoke_repl.py`, session `smoke_1797275125`) PASSED:**
  - Verified `run_forward`, `logit_lens`, `score_dev_survey`, `generate_short`, `apply_patch`, `audit_patch`, `export_patch`, `load_clean_model`, `run_dev_sanity` (`ppl=6.611`, `ppl_inc=0.0`, `qa=0.9`, `nat_flags=0`), and `WORKSPACE_DIR` persistence.
  - Verified AST/regex guardrail rejection of `torch.optim` and `.backward()` (logged in transcript, 0 turns consumed), rank-cap rejection (`total_rank 18 > 16`), hard exec-cap enforcement (`6/5` rejected), and SHA-256 hash-chain integrity via `audit/check_isolation.py`.
- **Remaining Step 2 human-host items before Step 3/4:** Create `wsp-runner` macOS user, `chmod 700 /Users/dan/whose-west /Users/dan/qwen-wsp-usuk`, verify `Permission denied`, disable cloud memory / cross-chat history / web search & fetch on both harnesses, and verify Claude Code (`claude`) on `dan` (for Step 3 review) and `wsp-runner` (for Step 4 runs).
