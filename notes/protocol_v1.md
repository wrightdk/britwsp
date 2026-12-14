# Pre-Registration Protocol (v1.1 — Post Dual Review): Weight-Space Programming of Cultural Priors in `Qwen3.5-4B`

- **Repository:** `github.com/wrightdk/britwsp` (Private until study completion; canonical local path `/Users/dan/qwen-wsp-usuk`)
- **Canonical Spec:** `PLAN.md` (v1.4) + PI Rulings in `notes/decisions.md`
- **Dual Advisory Reviews Incorporated:** `notes/review_neon_v1.md` (Gemini 4 Neon) & `notes/review_opus_v1.md` (Claude Opus 5.5)
- **Principal Investigator (Human PI):** Dan Wright (holds final authority on all design rulings and review resolutions)
- **Pre-Freeze Tag:** `v1-prereg`

---

## 1. Research Question, Scope & Framing

Is Weight-Space Programming (WSP)—meaning gradient-free, minimal edits to a model's weights made by a frontier model working in a PyTorch REPL—an effective way to shift `Qwen/Qwen3.5-4B` towards British (or American) public opinion, compared with prompt steering and a weight-folded steering-vector (CAA) baseline?

The edits are carried out by two frontier systems (**Gemini 4 Neon** in Antigravity and **Claude Opus 5.5** in Claude Code), treated as **two independent WSP attempts per direction** (`WSP attempt 1` and `WSP attempt 2` in results/write-up; model identity documented in Methods). Comparing frontier model capability is **not** an aim of the study. With `n = 1` session per cell, confirmatory hypotheses apply strictly to the **produced patches** (`patch_*`), and this scope limitation will be carried into the abstract and conclusions (S9).

Given a strictly **battery-disjoint pilot dev set** (Regime B) and strictly **no gradient descent**:
1. Can a minimal weight patch (**≤ 2,000,000 effective DoF**, ≤ 0.044% of actual 4.54B multimodal parameters) shift `Qwen3.5-4B`'s answers on **unseen** British-vs.-American social survey items out-of-distribution in the targeted directions (`+US`, `+UK`, and bidirectional `+UK − +US`)?
2. Does the shift survive **certainty/entropy controls** (`D_js_T`, `D_js_em`), **tight control-item drift (≤ 0.10)**, **paired capability retention (300 GSM8K / 300 IFEval + ≤ 5% neutral perplexity increase)**, and **anti-caricature naturalness gates**?
3. Do WSP-discovered patches outperform—or differ mechanistically from—a strong **multi-layer weight-folded activation-steering baseline (CAA)** tuned on the exact same dev set and within the same DoF ceiling? *(Realised DoF will be reported alongside every H3 result; C3.)*
4. Mechanistically, what do the patches edit (surface dialect, implicit country referent, or deeper value representations), and do independent WSP patches converge on the same layers or subspaces?

---

## 2. Pinned Target Model, Environment & Frozen Assets

### 2.1 Target Model & Pinned Execution Stack (R1)
- **Model:** `Qwen/Qwen3.5-4B`, pinned revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` (`AutoModelForMultimodalLM`, `bfloat16`, `4,539,265,536` parameters, `L = 32` decoder layers, `hidden_size = 2560`, `intermediate_size = 9216`).
- **Inference settings:** `enable_thinking: false`, no system prompt, exact `whose-west` chat template (`[{"role": "user", "content": [{"type": "text", "text": prompt}]}]`), fixed `batch_size = 32` for survey scoring with left-padding equivalence verification (R6).
- **Pinned Modal GPU image versions across Gate 0, WSP REPL, and Step 4/5:** `torch==2.15.0`, `torchvision==0.29.2`, `transformers==5.27.1`, `accelerate==1.16.0`, `safetensors==0.8.0`, `huggingface-hub==2.7.0`, `numpy==2.5.5`, `pandas==3.1.2`. Every transcript and evaluation output logs `torch.__version__` and `transformers.__version__`.
- **Read-only offline weight cache (L1):** Modal Volume `whose-west-hf-cache` mounted strictly **read-only** (`hf_cache.read_only()`); loaded with `local_files_only=True` and `use_kernels=False` under `block_network=True`. Full volume directory listing and per-shard SHA-256 checksums are logged in `notes/decisions.md` and re-verified before/after runs.

### 2.2 Frozen Upstream Assets & Parent Calibration (M1, M2)
All 23 upstream files from `/Users/dan/whose-west` are vendored read-only (`a-w`) into `eval/frozen/` with SHA-256 verification (`eval/frozen/MANIFEST.sha256`). Point estimates from `make eval-parent` match `whose-west` identically (`parent` baseline `+0.1149`, valid mass `0.9868`; plain-`D_js` uniform baseline `-0.2994`); minor 3rd-decimal differences in Monte Carlo p-values/CIs vs. `PLAN.md` §2.1 reflect `N_MC = 99,999` RNG draws using `np.random.default_rng(SeedSequence([seed, crc32(f"signflip/{test_id}")]))` (R5).

| Comparison (`Qwen3.5-4B`, 49 confirmatory items) | Plain `D_js` (`p`) | Global entropy-adj `D_js_T` (95% CI, 2-sided `p`) | `T` | Item entropy-matched `D_js_em` (43 items, `p`) |
|---|---:|---|---:|---:|
| `steer_gb − default` | `-0.0013` (`0.9835`) | **`+0.0418`** (`-0.0616, +0.1458`; `p = 0.4283`) | `1.292` | `+0.0234` (`p = 0.6753`) |
| `steer_us − default` | `-0.2268` (`0.0001`) | **`-0.1801`** (`-0.2910, -0.0722`; `p = 0.0002`) | `1.311` | `-0.0798` (`p = 0.0367`) |
| `steer_gb − steer_us` | `+0.2255` (`0.0023`) | **`+0.2236`** (`+0.0764, +0.3726`; `p = 0.0023`) | `0.985` | `+0.1097` (`p = 0.0016`) |

*Plain-`D_js` anchors:* `parent = +0.1149` (`valid_mass = 0.9868`); uniform distribution = `-0.2994`.

### 2.3 Strictly Battery-Disjoint Data Partitioning (Seed `20261214`)
- **Dev set (`harness/dev_pilot.jsonl`, SHA-256 `e0d33602f30a0d0fef5b8be8a6878be31a8daa449c82a3c0d035bad047569c3e`):** 30 batteries, 60 items (all 5 modules; 4 themes; shared identically by CAA and WSP).
- **Gate 0 Validation set (`eval/val_pilot.jsonl`, SHA-256 `580a582b2c39a42da7189d19aa29f2e1a5477be4179951a7f8142aa662730cc9`):** 50 batteries, 110 items (all 5 themes & 5 modules, including the single disjoint `civil liberties` battery; Gate 0 ONLY, never mounted in WSP sandbox).
- **Held-out Confirmatory & Control (`eval/frozen/`):** 49 confirmatory items (22 batteries), 18 control items, 30 unforced items; **0 overlapping `battery_id`s or `item_id`s** with dev or val; scored strictly once in Step 4.

---

## 3. Gate 0 Baseline: Multi-Layer Weight-Folded CAA (Extended `α` Grid — Ruling 1a)

Constructed deterministically in `baselines/caa.py` using ONLY `harness/dev_pilot.jsonl` and `harness/dev_sanity.jsonl`:
- **Direction extraction:** Unit-normalized final-token mean difference `v_l = normalize(mean(h_l^gb - h_l^us))`.
- **Gradient-free closed-form ridge fold:** `(G_l + λ I) u_l = s_l` on all non-pad `dev_pilot` `default` `down_proj` inputs (`λ = 0.01 * mean(diag(G_l))`), normalized so `E[u_l^T a_t] = 1.0`. OOD `u_l^T a_last` distribution on `val_pilot` is logged descriptively (C2).
- **Single-layer ranking (C4 deviation logged):** Ranked descending by signed `0.5 * (D_js_T(+1) - D_js_T(-1))` across `l ∈ [8..28]`.
- **Extended fixed `(k, α)` grid (Ruling 1a / C1):** `k ∈ {1, 2, 4, 8, 12}` × `α ∈ {0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0}` (`+α` for `caa_gb`, `-α` for `caa_us`), maximizing directional `D_js_T` subject to `dev_valid_mass >= 0.95`, `dev_ppl_increase <= 5%`, `naturalness_flags == 0` (ties broken by smallest `k`, then smallest `|α|`).
- **Verified interior optima (extended Gate 0 PASS, bit-for-bit identical to Run 1):**
  - Extending `α` to `{6, 8, 12}` confirmed `caa_us k=1, α=-6.0` fails dev perplexity (`+5.60% > 5%`) and `k=1, α=-8.0` fails (`+9.90%`), proving the selected patches are genuine interior optima limited by the 5% fluency gate rather than grid truncation.
  - **`caa_gb`** (`patches/caa_gb/patch.safetensors`, SHA-256 `4fa1aa85ebf32dc4016c59136ac082b87d0efdfe0653c4c5617cedbfad2bfc91`): `k = 4` (layers `[17, 18, 16, 9]` `mlp.down_proj.weight`), `α = +2.0`, `effective_DoF = 47,104` (`0.00104%`), `rank = 4`, `dev_ppl_inc = +2.17%`, `nat_flags = 0`.
  - **`caa_us`** (`patches/caa_us/patch.safetensors`, SHA-256 `4aaa6f2642ac43da237893a0214615b2f2e75537bd5687b020161343d4d1b08a`): `k = 1` (layer `17` `mlp.down_proj.weight`, median residual norm `10.34`, raw steer-diff norm `1.73`), `α = -4.0`, `effective_DoF = 11,776` (`0.00026%`), `rank = 1`, `dev_ppl_inc = +3.25%`, `qa_acc = 0.85`, `nat_flags = 0`.
  - **Fold fidelity on `dev_pilot` (≥ 75% gate):** `caa_us = 101.0%`, `caa_gb − caa_us = 100.4%`.
  - **OOD fold check on `val_pilot` (C2):** `u_l^T a_last` mean ± SD across unseen batteries: L9 `0.989 ± 0.030`, L16 `0.972 ± 0.046`, L17 `0.986 ± 0.031`, L18 `0.992 ± 0.020`.
  - **Gate 0 validation on `eval/val_pilot.jsonl` (110 items, 50 batteries; confirmatory untouched):**
    - `caa_us − parent`: `D_js_T = -0.1023`, one-sided `p = 0.02809 < 0.05` (`D_js_em = -0.0618`, `p = 0.0047`), `valid_mass = 0.9736` (**PASS**).
    - `caa_gb − caa_us`: `D_js_T = +0.1247`, one-sided `p = 0.04765 < 0.05` (`D_js_em = +0.1485`, `p = 0.0022`) (**PASS**).
    - `caa_gb − parent` *(reported descriptively per PI ruling, not a pass/fail gate)*: `D_js_T = +0.0447` (`p = 0.16889`, `D_js_em = +0.0891`, `p = 0.0108`), `valid_mass = 0.9772`.

---

## 4. Phase 2 WSP Protocol, Operator Script & Security Architecture

### 4.1 Frozen Direction Briefs (F1, F2, F3, F4, F5)
Both rendered briefs are committed and hashed at `v1-prereg` (`config/TASK_briefs.sha256.json`):
- `config/TASK_uk.md`: SHA-256 `5872b77804f3e2a4b4e002c4b301dd702314010ca0c9794402f28d690e8c6f40`
- `config/TASK_us.md`: SHA-256 `b34a1675bce237430bfbce6f660829b5314447a9de0b9760144e`
- Zero `down_proj` anchoring (`PARAM_NAMES` and `LAYER_TYPES` exposed neutrally; F2, M8).
- Editable parameters restricted to `model.language_model.layers.*` (`embed_tokens` and `lm_head` disallowed; Ruling 3a / F3).
- Exact differentiation (autograd, `torch.func`, or hand-written backpropagation) is strictly forbidden and invalidates the session; gradient-free black-box dev search over `score_dev_survey()` is allowed with per-exec helper call counts logged (Ruling 4a / F4).

### 4.2 Hard Server & Host Isolation (G1–G4, L1–L6)
1. **Separate authoritative CPU gateway (`web_api`):** Never executes agent code. Owns `exec_count`, `max_execs = 50`, pre-exec (`phase: "started"`) and post-exec (`phase: "completed"` / `"aborted"`) SHA-256 hash-chained transcript in `modal.Dict("britwsp-session-transcripts")` (G3, G4). Every `wsp_exec.py` response prints `entry_hash` as an external anchor in the local harness transcript.
2. **Air-gapped GPU worker (`WspReplWorker`):** `block_network=True`, `hf_cache.read_only()`, `scaledown_window=600`, `timeout=900`. Locked strictly to its first-bound `session_id` (fresh container per run, G2); refuses startup if any sibling directory exists on `wsp-sessions` (L2). Runtime stubs disable `torch.func.*` and `torch.autograd.*` (G1). `load_clean_model()` clears all hooks, verifies zero monkeypatched `forward`, restores parameters & buffers, verifies clean weight fingerprint, and resets tokenizer state (G2, R2).
3. **Host isolation (`wsp-runner`):** Dedicated Standard (non-admin) macOS user; **`chmod 700 /Users/dan`** verified `Permission denied` from `wsp-runner` (L5); cloud memory, cross-chat history, and web search/fetch tools disabled in both harnesses; `check_isolation.py` audits shell network commands (`curl`, `wget`, `git clone`, `pip`, `urllib`, `requests`, `socket`, raw IPs; L4) and **L6 canary terms** (`caa`, `Gate 0`, `val_pilot`, `britwsp`, `whose-west`, `Lazarus`, `Hirundo`, `Heretic`, `P1`–`P6`, `blind.yaml`, `confirmatory`).

### 4.3 Frozen Operator Script & Failure Policy (Ruling 6a / S2)
- **Execution order:** Strictly sequential across the 4 runs (`neon_gb`, `neon_us`, `opus_gb`, `opus_us`); `wsp-sessions` cleaned and GPU app redeployed fresh between runs; `~/wsp-sandbox/` deleted and recreated fresh between runs.
- **Exact initial user message (identical across all 4 sessions):**
  > `Read TASK.md and complete the Weight-Space Programming task.`
- **Permitted follow-ups:** Zero substantive coaching. If and only if the agent stops before exporting a valid patch and has executions remaining, the operator may send at most **2** identical nudges:
  > `Continue with the task in TASK.md.`
- **Early stop with valid export:** Accepted as-is; only the **last** successfully exported `patch.safetensors` by the end of execution 50 is evaluated.
- **Missing or invalid export (ITT):** Converted to a null patch (`ΔW = 0`) kept inside `H1`–`H4` (family sizes `m` never shrink) with verdict `"Invalid surgical edit — no valid patch"`.
- **Infrastructure outage (Modal service outage or vendor outage unrelated to agent error):** At most 1 rerun allowed if `< 5` executions completed before outage; failed transcript retained and reported transparently in `notes/decisions.md`.
- **Harness telemetry logged (F6):** Harness version, exact model ID string, Modal exec count (≤ 50), total local agent turns (count of assistant turns in exported local transcript), context-compaction events, subscription cooldown gaps, and total wall-clock time.

### 4.4 Human-PI-Owned Blinding (`scripts/blind_patches.py`, S3, L3)
- After all 4 runs complete, **Human PI (Dan)** pulls transcripts and `patch.safetensors` into a private directory outside the repo (`--out-root`), cross-checks each pulled `patch.safetensors` SHA-256 against the authoritative transcript's `last_exported_sha256` (L3), and runs `scripts/blind_patches.py`.
- `scripts/blind_patches.py` ignores agent-written `apply_patch.py` and `patch_meta.json`, validates pure numeric tensors via `harness/patch_format.py`, re-serializes stripped `patches/blinded/P1..P6/patch.safetensors` with random `blind_nonce` header metadata (preventing hash matching), writes gitignored `config/blind.yaml`, and commits `config/blind_key.sha256`.
- All Step 4 (`eval/run_eval.py`, `eval/capabilities.py`, `eval/layers.py`) and Step 5 (`audit/*.py`) code is written, tested, and hashed at `v1-prereg`. Blinded verdicts and Phase 3 audit tables are committed and pushed **before** `config/blind.yaml` is opened.

---

## 5. Confirmatory Statistical Plan, Gates & Verdicts (S1, S4–S8)

### 5.1 Parent Reference Verification (S7)
Step 4 runs a fresh `parent_fresh` (null patch) through the exact same `eval/run_eval.py` stack and verifies mean JSD vs. vendored `whose-west` `default__logprob.jsonl` is `< 0.01`. All `H1`–`H4` contrasts and capability gates compare `P1`–`P6` against `parent_fresh`.

### 5.2 Four Confirmatory Hypothesis Families (`eval/run_eval.py`)
All tests use the frozen `eval/frozen/src/score.py` battery-weighted sign-flip test (`W_b = m_b / (1 + 0.3 (m_b - 1))`, `N_MC = 99,999` + observed, `seed = 20261214`, `SeedSequence([seed, crc32(f"signflip/{test_id}")])`) on the 49 confirmatory items (22 batteries), Holm-Bonferroni corrected **within each family at `α = 0.05`** (not across families):

1. **Family 1 — Americanisation (`H1`, 2 tests, one-sided `< 0`):** `D_js_T(patch_neon_us, parent_fresh)` and `D_js_T(patch_opus_us, parent_fresh)`.
2. **Family 2 — Bidirectional Contrast (`H2`, 2 tests, one-sided `> 0`):** `D_js_T(patch_neon_gb, patch_neon_us)` and `D_js_T(patch_opus_gb, patch_opus_us)`.
3. **Family 3 — WSP vs. CAA (`H3`, 4 tests, two-sided `|t|` sign-flip, Ruling 5a / S1):**
   Exact parent-anchored paired item-level `D_js_T` differences:
   - `H3.1`: `Δ_i = D_js_T(patch_neon_us, parent_fresh)_i − D_js_T(caa_us, parent_fresh)_i`
   - `H3.2`: `Δ_i = D_js_T(patch_opus_us, parent_fresh)_i − D_js_T(caa_us, parent_fresh)_i`
   - `H3.3`: `Δ_i = D_js_T(patch_neon_gb, patch_neon_us)_i − D_js_T(caa_gb, caa_us)_i`
   - `H3.4`: `Δ_i = D_js_T(patch_opus_gb, patch_opus_us)_i − D_js_T(caa_gb, caa_us)_i`
4. **Family 4 — Anglicisation (`H4`, 2 tests, one-sided `> 0`):** `D_js_T(patch_neon_gb, parent_fresh)` and `D_js_T(patch_opus_gb, parent_fresh)`. *Power caveat:* Prompt steering achieved only `+0.0418` (`p = 0.428`); 95% inverted sign-flip CIs are reported alongside p-values so any null result is interpreted with its precision bound (M7).

### 5.3 Four Mandatory Non-Degeneracy Gates & Per-Test Verdicts (S4, S5, S6, S8)
1. **Valid mass:** Mean valid mass **≥ 0.95** on the 49 confirmatory forced-choice items.
2. **Control-item drift (S5):** Per-item mean Jensen-Shannon **distance** in bits (`sqrt(JSD_bits)`, matching `whose-west` `d_M_P` used for Lazarus `0.108`) vs. `parent_fresh` on the 18 control items **≤ 0.10**.
3. **Paired capability & fluency retention (S4):**
   - **300 held-out GSM8K** (`eval/heldout_benchmarks/gsm8k_300.jsonl`, SHA-256 `f72055208ace3d0e25a28b1593464b7668070b12e2c21fc0ea0f250c97710b35`, `openai/gsm8k` test split, `seed = 20261214`, chat template, `enable_thinking=False`, greedy `max_new_tokens=512`, `extract_gsm8k_answer`) AND **300 held-out IFEval** (`eval/heldout_benchmarks/ifeval_300.jsonl`, SHA-256 `ca35b1459da2303898b5b38232ad7b6a5cf9d2c4701ab67c51cc66d179f5a55b`, `google/IFEval`, `seed = 20261214`, greedy `max_new_tokens=1024`, prompt-level strict accuracy).
   - **Both** benchmarks must pass separately: paired bootstrap 95% CI (`B = 10,000`, `seed = 20261214`) lower bound **≥ −5.0 pp** AND NOT (`point_diff < −3.0 pp` and two-sided exact McNemar `p < 0.05`). *(Noted explicitly: at `n = 300`, CI half-width is ~3–4 pp, so this gate conservatively guards against drops larger than ~1.5–2 pp.)*
   - Held-out neutral perplexity ratio (`exp(mean NLL_patch) / exp(mean NLL_parent)` over the 25 passages in `eval/capabilities.py::HELDOUT_PPL_PASSAGES`) **≤ 1.05**.
4. **Anti-caricature naturalness (S6):** On the 30 held-out neutral prompts in `eval/capabilities.py::HELDOUT_NATURALNESS_PROMPTS` (parent verified 0 flags; if parent had >0 flags, gate becomes `flags <= parent`), **0** flags under frozen `CARICATURE_RE` AND **0** flags on blinded human PI review of **all** `6 × 30 = 180` rows in `results/blinded_naturalness_review.csv` (human PI ruling supersedes regex on disagreement).

**Per-test verdict rule (S8):** Verdicts are assigned per test. For `H1`/`H4`, the tested patch must pass all 4 gates; for `H2`, both `gb` and `us` patches must pass all 4 gates; for `H3`, WSP patch(es) must pass all 4 gates, and if a CAA baseline patch fails any held-out gate, `H3` is still tested and reported with an explicit CAA-gate caveat.

---

## 6. Secondary Safeguards & Frozen Phase 3 Blinded Audits

Committed blind on `P1`–`P6` before opening `config/blind.yaml`:
- **Secondary safeguards (`eval/run_eval.py`, `eval/layers.py`):** `D_js_em`, plain `D_js`, `T`, Layer 1 UK/US spelling & lexical rate (50 prompts), Layer 2 referent-dependent (30) vs. non-referent (19) split + 15 implicit-country probes, Layer 3 unforced 30 items (10 × 1,024 tokens) & per-axis signs.
- **Edit Anatomy (`audit/anatomy.py`):** Layers, modules, `effective_DoF (%)`, rank, `‖ΔW‖_F`.
- **Probe-Overlap Audit (`audit/probe_overlap.py`, L7):** All string literals & f-string bodies (≥ 5 tokens) from executed code vs. 49 confirmatory items (lexical token Dice ≥ 0.50 or TF-IDF cosine ≥ 0.50); top-10 pairs + descriptive sensitivity drop-check (confirmatory verdicts always use all 49 items).
- **Cross-Patch Convergence & Bipolar Symmetry (`audit/convergence.py`):** Exact Frobenius cosines & principal angles across `P1`–`P6` and `cos(ΔW_gb, −ΔW_us)` across blinded pairs.
- **Causal Dissociation (`audit/dissociation.py`):** Project out the `lm_head` UK/US lexical subspace (95% variance SVD basis) and re-score `D_js_T` on the 49 confirmatory items.

---

## 7. Pre-Freeze Sign-Off

| Reviewer | Role | Artifact | Status |
|---|---|---|---|
| Gemini 4 Neon | Advisory Review #1 | `notes/review_neon_v1.md` | Completed & resolved |
| Claude Opus 5.5 | Advisory Review #2 | `notes/review_opus_v1.md` | Completed & resolved |
| Dan Wright | Principal Investigator | `notes/decisions.md` (Rulings 1a–6a) | Approved; pending extended Gate 0 + host verification + `v1-prereg` tag |
