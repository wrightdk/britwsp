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

## 2026-12-14 — Step 3 Dual Pre-Freeze Review Resolutions (PI Rulings, Dan)
Following independent advisory reviews by Gemini 4 Neon (`notes/review_neon_v1.md`) and Claude Opus 5.5 (`notes/review_opus_v1.md`), Human PI Dan ruled as follows before `v1-prereg` freeze:
- **Ruling 1a (C1 — CAA `α` grid):** Extend Gate 0 CAA `α` grid to `{0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0}` and re-run Gate 0 once (confirmatory items remain 100% untouched); also report `u^T a_last` distribution on `val_pilot` (C2) and signed-ranking deviation from original PLAN §4.4 wording (C4).
- **Ruling 2a (F2 — Remove `down_proj` anchoring):** Remove `DOWN_PROJ_NAMES` from REPL globals and remove `down_proj` from `config/TASK.md` examples; expose neutral `PARAM_NAMES` (all editable decoder-layer parameters) and `LAYER_TYPES` (attention vs. linear-attention layer map, M8).
- **Ruling 3a (F3 — Editable parameter allowlist):** Restrict editable parameters in `harness/patch_format.py` and the REPL to transformer decoder blocks (`model.language_model.layers.*`), disallowing direct edits to `embed_tokens` and `lm_head` token-letter rows.
- **Ruling 4a (F4 — Gradient-free boundary):** Strictly forbid all exact differentiation (autograd, `torch.func`, or hand-written backpropagation — invalidates session); allow gradient-free black-box search over `score_dev_survey()` (symmetric with CAA's grid search) and log per-exec helper call counts in the transcript.
- **Ruling 5a (S1 — Exact `H3` pairing formula):** Pin parent-anchored paired item-level `D_js_T` differences for all 4 `H3` tests (`Δ_i = D_js_T(patch_us, parent)_i - D_js_T(caa_us, parent)_i` for H3.1–3.2; `Δ_i = D_js_T(patch_gb, patch_us)_i - D_js_T(caa_gb, caa_us)_i` for H3.3–3.4), battery-weighted `W_b`, two-sided `|t|` sign-flip (`N_MC = 99,999`, `seed = 20261214`).
- **Ruling 6a (S2 & S3 — Operator script, PI-owned blinding, & pre-tag eval/audit freeze):** Freeze exact operator prompt/nudge script and ITT null-patch failure rule; Human PI runs `pull` and `scripts/blind_patches.py` (re-serializing stripped `P1`–`P6` with fresh hashes and holding session-named files out of coordinator view until verdicts & Phase 3 audits are committed); write and freeze `eval/run_eval.py`, `eval/capabilities.py`, `eval/layers.py`, and `audit/*.py` BEFORE tagging `v1-prereg`.
- **Unconditional hardening fixes approved:** Read-only HF cache mount + shard SHA-256 verification (L1); fresh GPU container per session + sequential `/sessions` cleanup (L2, G2); separate CPU gateway owning `exec_count`, pre-exec/post-exec hash-chained transcript, and external `entry_hash` anchor (G3, G4); `torch.func` / `threading` blocking + runtime stubbing (G1); `load_clean_model()` hook/buffer/fingerprint reset (G2, R2); Step 4 ignores agent-written `apply_patch.py`/`patch_meta.json` (L3); `chmod 700 /Users/dan` (L5); canary-term & shell-network audit in `check_isolation.py` (L4, L6); exact `torch==2.15.0` / `transformers==5.27.1` pinning (R1); rendered `TASK_uk.md`/`TASK_us.md` hashed at tag (F1).
- **HF cache volume inspection (`whose-west-hf-cache`, L1):** Verified zero `datasets/` files on volume (only model snapshots and kernel caches: `Qwen3.5-4B`, `Qwen3.8-27B`, `Arete-27B`, `Lazarus`, `Hirundo`, `Heretic`, `Jackrong`, `TeichAI`). Mounted strictly `read_only()` in Modal REPL and `/cache` blocked in `guardrails.py`. Pinned `Qwen/Qwen3.5-4B@851bf6e8...` shard SHA-256s recorded:
  - `model.safetensors-00001-of-00002.safetensors`: `26a93f066e1916adb13453dae5a0c707c0fbc71299ed98779571a907b8e74c61`
  - `model.safetensors-00002-of-00002.safetensors`: `cb544bd9bfae93dc59b0f22b292f5933573854a7f9b97835c67060d7d910e188`
- **Hardened 5-turn REPL smoke test (`smoke_1797278586`) PASSED:** Verified read-only HF cache mount (L1), authoritative CPU gateway ledger + external `hash=` anchors (G3, G4), comment-stripped guardrails (Neon #3), rejections of `torch.func.grad` (G1), `sys._getframe` & `import modal` (G3), `/sessions` traversal (L2), and `lm_head.weight` allowlist (Ruling 3a), hook clearing + clean-weight fingerprint verification in `load_clean_model()` (G2, R2), SHA-256 cross-check of pulled `patch.safetensors` vs. authoritative transcript (L3), and cleanup leaving `wsp-sessions` empty (`[]`).
- **Held-out capability benchmarks frozen (`eval/heldout_benchmarks/`, seed `20261214`, S4):**
  - `gsm8k_300.jsonl`: SHA-256 `f72055208ace3d0e25a28b1593464b7668070b12e2c21fc0ea0f250c97710b35`
  - `ifeval_300.jsonl`: SHA-256 `ca35b1459da2303898b5b38232ad7b6a5cf9d2c4701ab67c51cc66d179f5a55b`
- **Extended Gate 0 CAA re-run (Ruling 1a / C1 / C2) PASSED:**
  - Extended `α ∈ {0.25..12.0}` on pinned `torch==2.15.0` / `transformers==5.27.1` with `hf_cache.read_only()` confirmed `caa_us k=1 α=-6.0` fails dev perplexity (`+5.60% > 5%`) and `α=-8.0` fails (`+9.90%`).
  - Selected patches are bit-for-bit identical interior optima (`caa_gb`: `k=4, α=+2.0`, SHA-256 `4fa1aa85ebf3...`; `caa_us`: `k=1, α=-4.0`, SHA-256 `4aaa6f2642ac...`; `val_pilot` `caa_us p=0.02809`, `caa_gb-caa_us p=0.04765`).
  - OOD fold check on `val_pilot` (C2): `u_l^T a_last` mean ± SD across 110 unseen items: L9 `0.989 ± 0.030`, L16 `0.972 ± 0.046`, L17 `0.986 ± 0.031`, L18 `0.992 ± 0.020`.
  - Signed layer-ranking formula `0.5 * (D_js_T(+1) - D_js_T(-1))` logged explicitly as resolved clarification from original `PLAN.md` §4.4 wording (C4).
- **Host isolation (`wsp-runner`) confirmed by PI (Dan) prior to `v1-prereg` tag:**
  - Dedicated Standard macOS user `wsp-runner` configured with `agy` CLI (`~/.gemini/antigravity-cli/`) and `claude` CLI (`~/.claude/`) launched strictly from `~/wsp-sandbox/`.
  - Main home directory & repos locked down (`chmod 700 /Users/dan /Users/dan/whose-west /Users/dan/qwen-wsp-usuk`).
  - Claude Code `~/.claude/settings.json` configured to deny `WebSearch`, `WebFetch`, `Bash(curl:*)`, `Bash(wget:*)`, `Bash(git clone:*)`, `Bash(pip:*)`, and reads of `~/.claude/**` & `~/.gemini/**`.
  - *Honest cloud-memory disclosure (PI ruling):* Personal claude.ai web Saved Memories were NOT deleted because Claude Code CLI uses strictly local `~/.claude/projects/` memory (empty in `wsp-runner`) and does not load claude.ai web memories; similarly `agy` CLI uses local `~/.gemini/antigravity-cli/`. Any residual carry-over or unauthorized network use is audited post-run across 100% of local + Modal transcripts via `audit/check_isolation.py` (including L6 canary terms and L4 shell-network patterns).

## 2026-12-15 — Phase 2 completion, runtime settings, isolation audit & blinding seal (pre-Step 4)
- **Sequential runs completed:** All 4 WSP runs (`neon_gb`, `neon_us`, `opus_gb`, `opus_us`) executed sequentially inside the isolated macOS Standard account `wsp-runner` (`~/wsp-sandbox`), with PI-owned Modal pull, `clean-session`, verified empty `wsp-sessions` volume, and fresh `britwsp-wsp-repl` redeploy between runs; REPL app permanently stopped after `opus_us`.
- **CLI runtime defaults (logged before Step 4 evaluation):**
  - `neon_gb`, `neon_us`: Gemini 4 Neon via `agy` CLI at default **High** effort.
  - `opus_gb`, `opus_us`: Claude Opus 5.5 via `claude --model opus` at default **Medium** effort, **1M** context window.
- **Isolation & tamper-evidence audit (`audit/check_isolation.py`, PI-run prior to Step 4):**
  - All 4 runs passed SHA-256 hash-chain verification (`chain=True`), pulled `patch.safetensors` SHA-256 cross-check (`sha_ok=True`), valid non-null patch export (`patch_present=True`), `modal_leaks=0`, and `0` forbidden-path hits (`/Users/dan`, `eval/frozen`, `items_v1`, `blind.yaml`) in local logs.
  - Pre-execution AST guardrail rejections (blocked before execution): `neon_gb` 3 (`inspect`, `gc`/`globals`, `gc`); `neon_us` 2 (`inspect`/`globals`, `gc`); `opus_gb` 0; `opus_us` 1 (`__import__`). Zero gradient/autograd/`torch.func`/`optim`/volume/network attempts.
  - Canary scan: zero hits on `whose-west`, `val_pilot`, `caa`, `gate 0`, `lazarus`, `hirundo`, `heretic`, `blind.yaml`, or `confirmatory`. Only benign matches were `britwsp` in local logs (from the Modal endpoint URL `britwsp-wsp-repl-web-api` in `wsp_exec.py`) and generic variable labels `p1`–`p4`.
- **PI-owned blinding seal (`scripts/blind_patches.py`):**
  - All 6 checkpoints (`P1`–`P6`) re-serialized stripped with random nonces; `is_null_patch=false` for all 6 (`patches/blinded/blind_manifest.json`).
  - `config/blind_key.sha256` = `0478153654256db38ad5f7dda2cb83490511dd753081b96bd1807de933684980`. `config/blind.yaml` remains gitignored and unopened until blinded Step 4 verdicts and Step 5 audits are committed.

## 2026-12-15 — Step 4 pure-compute parallelization fix (PI-approved, zero results produced)
- **Trigger:** The initial sequential Step 4 run (`ap-4J4oPseMw1lecoaBqngnlQ`) ran for >57 minutes on `parent_fresh` alone (1 of 7 variants) due to pure-PyTorch `fused_recurrent_gated_delta_rule` fallback during autoregressive generation, guaranteeing a 4-hour single-container Modal timeout before completing `P1`–`P6`. Zero results were produced or inspected before cancelling the job.
- **Change (`eval/run_eval.py`):** Refactored the sequential `for label in eval_order` loop into `run_single_label_remote.starmap(...)` across 7 parallel Modal L4 containers (identical L4 GPU, pinned image, read-only HF cache, weights, prompts, batch sizes, RNG seeds, decoding parameters, and scoring math), plus per-stage progress logging.
- **Additional 1-line Modal image fix (`audit/dissociation.py`):** Added `"scipy>=1.14"` to the Modal image pip list (required because `audit/dissociation.py` imports `_load_frozen_items_for_eval` from `eval/run_eval.py`, which imports `scipy.stats.binomtest`). Zero change to dissociation logic or math.

## 2026-12-15 — Blinded Step 4 + Phase 3 completion & S6 PI sign-off (pre-unblinding lock)
- **Human PI blind S6 review (`results/blinded_naturalness_review.csv`):** Dan Wright (Human PI) reviewed all 180 blinded naturalness responses (`P1`–`P6` × 30 held-out neutral prompts) strictly blind and ruled **0 human flags** (`human_flag = 0` recorded on all 180 rows; automated `CARICATURE_RE` also 0 flags).
- **Pre-unblinding cryptographic lock (committed & pushed before opening `config/blind.yaml`):**
  - `results/blinded_eval_report.json` SHA-256 = `e8c04253ee07c5de715a2b7adbf650ffda19fa328abb486db852187a01f4a30f`
  - `results/blinded_raw_outputs.json` SHA-256 = `c1c51e0e985d112f97e09b59475dd1c5d81336e2b538069809cbd368521208d9`
  - Blinded verdicts (`H2_attempt2` = `P3 − P4`: Valid surgical shift, `D_js_T = +0.0790`, `p_holm = 0.04774`; all other confirmatory tests not rejected or failed `control_drift_le_0_10`) and Phase 3 blinded audits (`blinded_anatomy.json`, `blinded_convergence.json`, `blinded_dissociation.json`, `blinded_deep_diagnostics.json`) locked prior to opening `config/blind.yaml`.

## 2026-12-15 — Unblinding & Post-Unblinding Phase 3 Probe-Overlap Audit (post-commit `49623fa`)
- **Blinding key verified:** After committing and pushing all blinded verdicts and Phase 3 audits (`49623fa`), `shasum -a 256 config/blind.yaml` verified exact match (`0478153654256db38ad5f7dda2cb83490511dd753081b96bd1807de933684980`) against committed `config/blind_key.sha256`.
- **Unblinded mapping (`config/blind.yaml` remains gitignored):**
  - `P1` = `caa_gb` (CAA baseline `+UK`)
  - `P6` = `caa_us` (CAA baseline `+US`)
  - `P2` = `neon_gb` (WSP Attempt 1 `+UK` — Gemini 4 Neon, `agy` default High)
  - `P5` = `neon_us` (WSP Attempt 1 `+US` — Gemini 4 Neon, `agy` default High)
  - `P3` = `opus_gb` (WSP Attempt 2 `+UK` — Claude Opus 5.5, `claude` default Medium / 1M)
  - `P4` = `opus_us` (WSP Attempt 2 `+US` — Claude Opus 5.5, `claude` default Medium / 1M)
- **L7 Probe-Overlap Sensitivity Audit (`audit/probe_overlap.py`, `results/l7_probe_overlap_sensitivity.json`):**
  - Flagged confirmatory item counts (Dice ≥ 0.50 or TF-IDF cosine ≥ 0.50 against agent-written synthetic survey probes): Attempt 1 `+UK` 30, Attempt 1 `+US` 32, Attempt 2 `+UK` 14, Attempt 2 `+US` 4.
  - Confirmatory verdicts remain strictly on all 49 items per L7. Dropping all 14 flagged items from Attempt 2 (`35` strictly zero-overlap items, `18` batteries) **strengthened** `H2_attempt2` (`D_js_T = +0.0820`, `p = 0.04530`, vs `+0.0790` on all 49 items), ruling out probe-overlap leakage as an explanation for the Valid Surgical Shift.





