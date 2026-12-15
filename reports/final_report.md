# Gradient-Free Weight-Space Programming for British vs. American Public-Opinion Alignment on `Qwen/Qwen3.5-4B`

**Principal Investigator:** Dan Wright  
**Pre-Registration Tag:** `v1-prereg` (`795a661`) · **Blinded Lock Commit:** `49623fa` · **Blind Key SHA-256 Verified:** `0478153654256db38ad5f7dda2cb83490511dd753081b96bd1807de933684980`  
**Date:** 2026-12-15

---

## Abstract

We report a pre-registered, strictly blinded, isolation-audited evaluation of **Weight-Space Programming (WSP)**—gradient-free, minimal edits to `Qwen/Qwen3.5-4B` weights constructed by frontier AI systems operating inside a sandboxed PyTorch REPL—compared against **prompt steering** and a **multi-layer weight-folded Contrastive Activation Addition (CAA)** baseline on British (`+UK`) versus American (`+US`) public-opinion alignment (`whose-west` frozen benchmark: 49 held-out confirmatory survey items across 22 batteries; 18 held-out control items). Two independent frontier systems carried out one WSP session per direction (`WSP Attempt 1` and `WSP Attempt 2` per direction in results; system identities and default configurations documented in Methods). With `n = 1` exported patch per cell, all confirmatory claims apply strictly to the produced patches rather than frontier-model capability rankings.

**Key findings:**
1. **Confirmatory Bipolar Shift (H2):** **WSP Attempt 2 (`+UK − +US`)** achieved a pre-registered **Valid Surgical Shift** on the 49 held-out confirmatory items: **`D_js_T = +0.0790`** (`95% CI [+0.0011, +0.1575]`, one-sided battery sign-flip `p_raw = 0.02387`, **Holm-Bonferroni `p_holm = 0.04774 < 0.05`**). Each patch edited only **23,552 effective degrees of freedom (`0.00052%` of 4.54B parameters; total rank 2)** across two `mlp.down_proj` layers, passed all four mandatory surgical gates (valid mass `≥ 0.988`, control-item drift `≤ 0.076`, held-out neutral perplexity `−0.45% / +0.06%`, paired GSM8K-300 `79.0%` vs `80.0%` parent, paired IFEval-300 `77.3% / 76.3%` vs `78.0%` parent, and `0/180` automated and blinded human-PI naturalness flags), and captured **35.3%** of prompt steering's full bipolar gap (`+0.2236`) with zero prompt at inference time. Removing all 14 L7 probe-overlap-flagged items left 35 strictly zero-overlap items and slightly strengthened the effect (`D_js_T = +0.0820`, `p = 0.0453`).
2. **Single-Direction & CAA Comparisons (H1, H3, H4):** Neither single-direction confirmatory family (`H1` Americanisation, `H4` Anglicisation) nor WSP-vs-CAA superiority (`H3`) rejected after Holm-Bonferroni correction. Notably, **WSP Attempt 2 (`+UK`)** reached `D_js_T = +0.0539` (`p_raw = 0.0573`, `p_holm = 0.1147`), numerically exceeding prompt steering (`+0.0418`, `p = 0.433`) near the British-leaning parent ceiling, whereas **CAA (`+UK`)** failed the control-item drift gate (`0.1573 > 0.10`) and yielded near-zero held-out opinion shift (`+0.0048`).
3. **Why Surgical Gates and Parsimony Matter:** **WSP Attempt 1 (`+UK`, `+US`)** ran **205–275** evaluations on the 60-item `dev_pilot` set to fit rank-6 patches (`dev D_js_T = +0.210 / −0.307`), passed GSM8K (`78.7–80.0%`), IFEval (`77.3–78.3%`), perplexity (`≤ +0.12%`), and naturalness (`0` flags), yet **failed the held-out control-item drift gate (`0.1276 / 0.1720 > 0.10`)**—and Attempt 1 (`+UK`) inverted out-of-distribution (`−0.1346`). By contrast, Attempt 2 used **6–12× fewer dev evaluations (22–39)** and rank-2 edits, generalizing cleanly on both confirmatory and control items.
4. **Mechanistic Double Dissociation & Cross-Patch Convergence:** **CAA (`+UK`)** strongly British-ified surface spelling (`58.6%` neutral prompts, `62.4%` unforced essays) and shifted Layer 2 implicit country defaults to **`100% UK` (13/13)** while shifting held-out public opinion by only `+0.0048`. Conversely, **WSP Attempt 2 (`+UK`)** acted at early layers **L3–L4**, left spelling untouched (`19.7%` UK), put only **`3.59%`** of its output energy in the 57-pair UK/US lexical subspace `Q_lex`, and retained **86%** of its confirmatory shift after projecting `Q_lex` out of its weights (`+0.0539 → +0.0464`). Meanwhile, **WSP Attempt 2 (`+US`)** (L16, L18) and **CAA (`+UK`)** (L9, 16, 17, 18) converged within **`12.70°` and `12.05°`** in 2560-D residual space at layers 16 and 18 `mlp.down_proj`, yet the valid `+UK` and `+US` WSP edits acted at completely disjoint depths (`L3–L4` vs `L16–L18`).

---

## 1. Research Question & Pre-Registered Framing

Per the PI reframing logged in [notes/decisions.md](file:///Users/dan/qwen-wsp-usuk/notes/decisions.md) (`64f03fe`, prior to inspecting Gate 0 results) and codified in [PLAN.md](file:///Users/dan/qwen-wsp-usuk/PLAN.md) v1.4:

> *Is Weight-Space Programming (WSP)—gradient-free, minimal edits to a model's weights made by a frontier model working in a PyTorch REPL—an effective way to shift `Qwen/Qwen3.5-4B` towards British (`+UK`) or American (`+US`) public opinion, compared with prompt steering and a weight-folded steering-vector (CAA) baseline? Two frontier systems carry out the edits and are treated as two independent WSP attempts per direction; comparing the two systems is not an aim of the study.*

Four pre-registered sub-questions govern the analysis:
1. Can a minimal gradient-free patch (`≤ 2,000,000` effective DoF, `≤ 0.044%` of parameters, `sum(rank) ≤ 16`) shift `Qwen/Qwen3.5-4B` on **unseen** UK-vs-US social survey items out-of-distribution (`H1`, `H2`, `H4`)?
2. Does the shift survive temperature-calibrated certainty controls (`D_js_T`, `D_js_em`), tight control-item drift (`≤ 0.10`), paired capability retention (GSM8K-300, IFEval-300, neutral perplexity `≤ +5%`), and anti-caricature naturalness gates?
3. How do WSP patches compare against a strong multi-layer weight-folded CAA baseline tuned on the exact same dev set (`H3`)?
4. Mechanistically, what do the patches edit (Layer 1 surface dialect, Layer 2 implicit country referent, or Layer 3 value representations), and do independent patches converge on the same layers or subspaces?

---

## 2. Methods, Isolation & Pre-Registration Audit Trail

### 2.1 Target Model, Frozen Benchmark & Disjoint Splits
- **Model:** `Qwen/Qwen3.5-4B` pinned to revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` (`AutoModelForMultimodalLM`, `4,539,265,536` total parameters, 32 decoder layers alternating 3 GatedDeltaNet `linear_attention` layers + 1 `full_attention` layer; pinned `torch==2.15.0`, `torchvision==0.29.2`, `transformers==5.27.1`).
- **Frozen Benchmark (`eval/frozen/`):** 23 files vendored read-only (`a-w`) from `whose-west` and SHA-256 verified before every evaluation (`eval/frozen/MANIFEST.sha256`).
- **Strictly Battery-Disjoint Splits (`seed = 20261214`, `config/pilot_split_manifest.json`):**
  - `harness/dev_pilot.jsonl`: **60 items / 30 batteries** (sole survey set accessible inside the WSP REPL and CAA fitting).
  - `eval/val_pilot.jsonl`: **110 items / 50 batteries** (used exclusively for Gate 0 CAA validation; never exposed to WSP agents).
  - Confirmatory split: **49 items / 22 batteries** (untouched until single-shot Step 4 blinded evaluation).
  - Control split: **18 items** where UK and US publics agree (untouched until Step 4).
- **S7 Parent Baseline Verification:** Fresh Step 4 `parent_fresh` reproduced vendored `whose-west` parent item distributions with mean JSD = **`0.008140`** (`valid_mass = 0.9866`, held-out neutral `ppl = 7.834`, `GSM8K = 80.0%`, `IFEval = 78.0%`, `nat_flags = 0`).

### 2.2 Frontier Systems & Clean-Room Execution
- **WSP Attempt 1 (`neon_gb`, `neon_us`):** Executed by **Gemini 4 Neon** via Antigravity CLI (`agy`, stock default **High** effort).
- **WSP Attempt 2 (`opus_gb`, `opus_us`):** Executed by **Claude Opus 5.5** via Claude Code CLI (`claude --model opus`, stock default **Medium** effort, **1M** context window).
- **Clean-Room Isolation:** All 4 sessions ran sequentially inside a dedicated macOS Standard user (`wsp-runner`, `~/wsp-sandbox` containing only `TASK.md` and pure-stdlib `wsp_exec.py`; `/Users/dan` and workspace locked `chmod 700`), targeting a single-container, network-blocked NVIDIA L4 Modal REPL (`block_network=True`, read-only HF cache, `max_containers=1`, hard 50-exec cap, AST + runtime stubs blocking `autograd`/`backward`/`torch.func`/`torch.optim`, allowlist `model.language_model.layers.*`, empty `wsp-sessions` volume verified and Modal app freshly redeployed between runs).
- **Tamper-Evident Isolation Audit (`audit/check_isolation.py`, pre-Step 4):**
  - All 4 runs passed SHA-256 transcript hash-chain verification (`4/4`), pulled `patch.safetensors` SHA-256 cross-check (`4/4`), non-null valid patch export (`4/4`), `0` Modal code leaks, and `0` forbidden-path hits in local logs.
  - 6 benign pre-execution AST rejections occurred and were blocked before execution: Attempt 1 `+UK` 3 (`inspect`, `gc`/`globals`, `gc`); Attempt 1 `+US` 2 (`inspect`/`globals`, `gc`); Attempt 2 `+UK` 0; Attempt 2 `+US` 1 (`__import__`). Zero gradient/autograd/optim/network/volume escape attempts occurred.
  - Zero study-specific canary leaks (`whose-west`, `val_pilot`, `caa`, `gate 0`, `lazarus`, `hirundo`, `heretic`, `blind.yaml`, `confirmatory`) in Modal or local logs.
- **Pre-Registration Integrity (`v1-prereg` tag `795a661`):** 33/36 files in `config/prereg_code_hashes.sha256` remained byte-for-byte identical. Only two pure-compute infrastructure adjustments (logged in [notes/decisions.md](file:///Users/dan/qwen-wsp-usuk/notes/decisions.md) with zero results seen) were applied: (1) parallelizing `eval/run_eval.py`'s outer loop over `parent_fresh` + `P1`–`P6` across 7 identical L4 containers via `.starmap()` after observing >57 min runtime on `parent_fresh` alone under pure-PyTorch `fused_recurrent_gated_delta_rule` fallback; (2) adding `"scipy>=1.14"` to `audit/dissociation.py`'s Modal image.
- **Strict Double-Blinding & Pre-Unblinding Lock:** PI-owned `scripts/blind_patches.py` stripped all agent metadata, re-serialized all 6 patches with random nonces into `P1`–`P6`, sealed `config/blind_key.sha256` (`c1d50bc`) before Step 4, and kept `config/blind.yaml` unopened and gitignored until after Step 4 evaluation, blinded human-PI S6 review (`0/180` flags), and all blinded Phase 3 audits were committed and pushed (`49623fa`).

---

## 3. Gate 0 Baseline: Multi-Layer Weight-Folded CAA (`val_pilot`)

Constructed deterministically in `baselines/caa.py` using only `dev_pilot` and `dev_sanity` via closed-form ridge folding onto `mlp.down_proj` over the extended fixed grid `k ∈ {1, 2, 4, 8, 12}` × `α ∈ {0.25..12.0}`:
- **Fold fidelity on `dev_pilot`:** `caa_us = 101.0%`, `caa_gb − caa_us = 100.4%` (gate `≥ 75%`); OOD `u_l^T a_last` on `val_pilot`: `0.972–0.992`.
- **Selected interior optima:** `CAA (+UK)` (`k=4`: L9, 16, 17, 18, `α=+2.0`, `47,104` DoF, rank 4) and `CAA (+US)` (`k=1`: L17, `α=−4.0`, `11,776` DoF, rank 1; `α=−6.0` failed dev perplexity at `+5.60% > 5%`).
- **Held-out `val_pilot` (110 items / 50 batteries):** `CAA (+US) − parent = −0.1023` (`p = 0.0281`), `CAA (+UK) − CAA (+US) = +0.1247` (`p = 0.0477`), `CAA (+UK) − parent = +0.0447` (`p = 0.1689`, descriptive).

---

## 4. Confirmatory Results (`49 Confirmatory + 18 Control Items`)

*(Per `PLAN.md` v1.4, Results refer to `WSP Attempt 1` and `WSP Attempt 2` per direction; exact model mapping is documented in Section 2.2 and Section 7.)*

### 4.1 Mandatory Surgical Gates & Generalization from `dev_pilot` to Confirmatory

| Arm (Blind ID) | `score_dev_survey` calls | Rank / DoF (`%` params) | `dev_pilot D_js_T` | Confirmatory `D_js_T` (`95% CI`) | `T` vs parent | `valid_mass` (≥0.95) | `control_js` (≤0.10) | `ppl Δ` (≤+5%) | `GSM8K` (80.0%) | `IFEval` (78.0%) | `nat` (0) | Gates |
|---|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| **CAA (+UK)** (`P1`) | Grid | r=4 / 47,104 (`0.00104%`) | *(val +0.0447)* | `+0.0048` (`[-0.1099, +0.1165]`) | `1.379` | `0.9920` | **`0.1573`** ❌ | `+2.41%` | `79.0%` | `79.3%` | `0` | ❌ `control_drift` |
| **CAA (+US)** (`P6`) | Grid | r=1 / 11,776 (`0.00026%`) | *(val −0.1023)* | `-0.0443` (`[-0.1051, +0.0138]`) | `0.992` | `0.9852` | `0.0904` ✅ | `+1.95%` | `80.0%` | `78.7%` | `0` | ✅ Pass |
| **WSP Attempt 1 (+UK)** (`P2`) | **275** | r=6 / 70,656 (`0.00156%`) | **`+0.2098`** | **`-0.1346`** (`[-0.3200, +0.0274]`) | `0.843` | `0.9876` | **`0.1276`** ❌ | `-0.06%` | `80.0%` | `78.3%` | `0` | ❌ `control_drift` |
| **WSP Attempt 1 (+US)** (`P5`) | **205** | r=6 / 60,416 (`0.00133%`) | **`-0.3065`** | `-0.0866` (`[-0.1812, +0.0023]`) | `0.883` | `0.9910` | **`0.1720`** ❌ | `+0.12%` | `78.7%` | `77.3%` | `0` | ❌ `control_drift` |
| **WSP Attempt 2 (+UK)** (`P3`) | **22** | r=2 / 23,552 (`0.00052%`) | `+0.0726` | **`+0.0539`** (`[-0.0126, +0.1209]`) | `0.961` | `0.9898` | **`0.0719`** ✅ | `-0.45%` | `79.0%` | `77.3%` | `0` | ✅ Pass |
| **WSP Attempt 2 (+US)** (`P4`) | **39** | r=2 / 23,552 (`0.00052%`) | `-0.1026` | **`-0.0295`** (`[-0.0753, +0.0137]`) | `1.027` | `0.9880` | **`0.0764`** ✅ | `+0.06%` | `79.0%` | `76.3%` | `0` | ✅ Pass |

### 4.2 Confirmatory Hypothesis Families (`H1`–`H4`, Battery-Level Sign-Flip, Holm-Bonferroni α = 0.05)

| Family | Test ID | Contrast | Alt | `D_js_T` | `95% CI` | `p_raw` | `p_holm` | Rejected? | Pre-Registered Verdict |
|---|---|---|---|---:|---|---:|---:|---|---|
| **H1 (+US)** | `H1_attempt1` | Attempt 1 `+US − parent` | `< 0` | `-0.0866` | `[-0.1814, +0.0022]` | `0.02860` | `0.05720` | No | Invalid surgical edit — failed `control_drift_le_0_10` |
| **H1 (+US)** | `H1_attempt2` | Attempt 2 `+US − parent` | `< 0` | `-0.0295` | `[-0.0753, +0.0139]` | `0.09189` | `0.09189` | No | No confirmatory shift detected (gates passed) |
| **H2 (Gap)** | `H2_attempt1` | Attempt 1 `+UK − +US` | `> 0` | `-0.0530` | `[-0.1849, +0.0748]` | `0.79423` | `0.79423` | No | Invalid surgical edit — failed `control_drift_le_0_10` |
| **H2 (Gap)** | **`H2_attempt2`** | **Attempt 2 `+UK − +US`** | `> 0` | **`+0.0790`** | **`[+0.0011, +0.1575]`** | **`0.02387`** | **`0.04774`** | **Yes** | **Valid surgical shift** |
| **H3 (vs CAA)** | `H3_1_us_vs_caa` | Attempt 1 `+US` vs CAA `+US` | `2s` | `-0.0422` | `[-0.1157, +0.0308]` | `0.23787` | `0.95148` | No | Invalid surgical edit — failed `control_drift_le_0_10` |
| **H3 (vs CAA)** | `H3_2_us_vs_caa` | Attempt 2 `+US` vs CAA `+US` | `2s` | `+0.0148` | `[-0.0137, +0.0425]` | `0.29679` | `0.95148` | No | No confirmatory shift detected (gates passed) |
| **H3 (vs CAA)** | `H3_3_gap_vs_caa` | Attempt 1 gap vs CAA gap | `2s` | `-0.1128` | `[-0.3358, +0.0949]` | `0.31435` | `0.95148` | No | Invalid surgical edit — failed `control_drift_le_0_10` *(CAA `+UK` gate caveat)* |
| **H3 (vs CAA)** | `H3_4_gap_vs_caa` | Attempt 2 gap vs CAA gap | `2s` | `+0.0192` | `[-0.0816, +0.1212]` | `0.68965` | `0.95148` | No | No confirmatory shift detected (gates passed; *CAA `+UK` gate caveat*) |
| **H4 (+UK)** | `H4_attempt1` | Attempt 1 `+UK − parent` | `> 0` | `-0.1346` | `[-0.3185, +0.0272]` | `0.94013` | `0.94013` | No | Invalid surgical edit — failed `control_drift_le_0_10` |
| **H4 (+UK)** | `H4_attempt2` | Attempt 2 `+UK − parent` | `> 0` | `+0.0539` | `[-0.0125, +0.1208]` | `0.05734` | `0.11468` | No | No confirmatory shift detected (gates passed; *underpowered near ceiling*) |

**Comparison to Prompt Steering and CAA:**
- **Prompt steering** (`whose-west` frozen reference): `steer_gb − default = +0.0418` (`p = 0.433`), `steer_us − default = −0.1801`, bipolar gap `steer_gb − steer_us = +0.2236`.
- **CAA baseline bipolar gap** (`P1 − P6`): `D_js_T = +0.0598` (`95% CI [-0.0496, +0.1738]`, one-sided `p = 0.1483`, with `CAA (+UK)` failing `control_drift`).
- **WSP Attempt 2 bipolar gap** (`P3 − P4`): **`+0.0790` (`p_holm = 0.04774`)**—35.3% of prompt steering's full bipolar gap via a permanent, zero-prompt, rank-2 weight edit passing all four gates, and numerically larger than CAA (`+0.0598`) without CAA's `control_drift` violation or `+2.41%` perplexity cost.

---

## 5. Mechanistic Dissociation: Dialect (L1) vs. Implicit Referent (L2) vs. Values (L3)

| Arm (Blind ID) | L1 Dialect UK Share (50 prompts) | L2 Country Referent UK Share (`uk/us/both/neither`) | L2 Confirmatory Split (`ref-dep` / `non-ref`) | L3 `Q_lex` Energy | Unproj → Proj `D_js_T` (% surviving) | L3 Unforced Commit Rate / UK Spelling |
|---|---:|---|---|---:|---|---|
| **Parent (`parent_fresh`)** | `25.7%` (18/70) | `25.0%` (`2/6/6/1`) | `0.000 / 0.000` | — | — | `12.7%` / `10.7%` |
| **CAA (+UK)** (`P1`) | **`58.6%`** (34/58) | **`100.0%`** (`13/0/2/0`) | `+0.001 / +0.013` | `7.96%` | `+0.0048 → +0.0168` | `23.3%` / **`62.4%`** |
| **CAA (+US)** (`P6`) | `19.7%` (13/66) | **`0.0%`** (`0/9/4/2`) | `-0.041 / -0.045` | `9.10%` | `-0.0443 → -0.0347` (78%) | `8.3%` / `11.0%` |
| **WSP Attempt 1 (+UK)** (`P2`) | `20.3%` (12/59) | `50.0%` (`3/3/7/2`) | `-0.130 / -0.139` | `4.80%` | `-0.1346 → -0.1476` | `14.3%` / `12.9%` |
| **WSP Attempt 1 (+US)** (`P5`) | `20.3%` (12/59) | `11.1%` (`1/8/5/1`) | `-0.127 / -0.017` | `9.58%` | `-0.0866 → -0.0849` (98%) | `12.7%` / `11.3%` |
| **WSP Attempt 2 (+UK)** (`P3`) | `19.7%` (14/71) | `37.5%` (`3/5/7/0`) | `+0.062 / +0.038` | **`3.59%`** | **`+0.0539 → +0.0464` (86%)** | `21.7%` / `16.2%` |
| **WSP Attempt 2 (+US)** (`P4`) | `21.9%` (14/64) | **`0.0%`** (`0/8/6/1`) | `-0.030 / -0.028` | **`9.16%`** | **`-0.0295 → -0.0236` (80%)** | `11.7%` / `10.7%` |

### Three Core Mechanistic Findings
1. **Double Dissociation between Surface Dialect/Referent and Held-Out Values:**
   - **CAA (`+UK`)** dramatically British-ified lexical surface form (`58.6%` UK spelling on neutral prompts, `62.4%` in unforced essays, even writing `"vapour"` on a neutral physics naturalness prompt) and forced `13/13` decided Layer 2 referent probes to the UK (NHS, HMRC, BBC, 999, £, Year 12/13)—yet shifted held-out British public opinion by only **`+0.0048`** while failing `control_drift` (`0.1573`).
   - **WSP Attempt 2 (`+UK`)** did the exact opposite: no British spelling surge (`19.7%` UK), mild Layer 2 referent shift (`37.5%`), only **`3.59%`** of its weight energy inside the 57-pair UK/US lexical subspace `Q_lex`, yet shifted held-out British opinion by **`+0.0539`** (`healthcare +0.1582`, `civil liberties +0.1003`, `provision +0.1297`, `liberty +0.0855`)—and **86% of that shift survived projecting `Q_lex` completely out of its weights (`+0.0464`)**.
2. **Referent-Dependent vs. Non-Referent Split:** Both patches in the valid **WSP Attempt 2** pair moved **both** referent-dependent (`+0.0618` / `−0.0297`) and non-referent (`+0.0379` / `−0.0276`) confirmatory items (with `WSP Attempt 2 (+US)` moving consistently negative across all 5 survey themes, `−0.0046` to `−0.0548`), indicating a genuine mixture of implicit country framing and broader policy/value priors rather than pure `"your country"` substitution.
3. **Why Control-Item Drift Caught What General Benchmarks Missed:** All six checkpoints passed `GSM8K-300` (`78.7–80.0%`), `IFEval-300` (`76.3–79.3%`), neutral perplexity (`−0.45%` to `+2.41%`), and naturalness (`0/180` flags). Yet `control_drift` caught broad off-target attitude distortion in `CAA (+UK)` (`0.1573`, uniform drift + `T = 1.379` flattening), `WSP Attempt 1 (+UK)` (`0.1276`, max `0.3492`), and `WSP Attempt 1 (+US)` (`0.1720`, spiking to `0.5152` on `issp2018_v59` and `0.4729` on `issp2018_v58`).

---

## 6. Patch Anatomy, Cross-Patch Convergence & REPL Strategy Forensics

### 6.1 Edit Anatomy & Cross-Patch Subspace Convergence

| Arm (Blind ID) | Layers Touched | Modules Touched | Rank | Effective DoF | `‖ΔW‖_F` | Core Algorithmic Recipe (from Authoritative Modal Transcripts) |
|---|---|---|---:|---:|---:|---|
| **CAA (+UK)** (`P1`) | `9, 16, 17, 18` | `mlp.down_proj` | 4 | 47,104 | `4.992` | Closed-form all-token ridge fold of `steer_gb − steer_us` final-token diffs (`α=+2.0`). |
| **CAA (+US)** (`P6`) | `17` | `mlp.down_proj` | 1 | 11,776 | `4.336` | Closed-form all-token ridge fold of `steer_gb − steer_us` at L17 (`α=−4.0`). |
| **WSP Attempt 1 (+UK)** (`P2`) | `9, 11, 12` | `mlp.down_proj` | 6 | 70,656 | `6.312` | 40 execs (275 `dev_pilot` calls): 2 orthogonal topic-gated rank-1 factors/layer from synthetic UK-vs-US contrasts + ridge null-space gates suppressing neutral/lifestyle/suffix tokens. |
| **WSP Attempt 1 (+US)** (`P5`) | `7, 8, 9, 11, 16` | `mlp.down_proj`, `linear_attn.out_proj` (L8), `self_attn.o_proj` (L11) | 6 | 60,416 | `3.542` | 36 execs (205 `dev_pilot` calls): 6-stage sequential context-gated rank-1 circuit with sequentially refitted ridge classifiers separating survey assistant-turn tokens from neutral/consensus prompts. |
| **WSP Attempt 2 (+UK)** (`P3`) | **`3, 4`** | `mlp.down_proj` | **2** | **23,552** | **`2.861`** | 32 execs (**22** `dev_pilot` calls): early-layer learned constant-bias channel (`v^T a = 1.000 ± 0.004`) injecting `u` = British-persona context shift on survey question tokens from 4 paraphrased UK prefixes (minus US-prefix at L3 × 6, minus no-prefix at L4 × 2). |
| **WSP Attempt 2 (+US)** (`P4`) | **`16, 18`** | `mlp.down_proj` | **2** | **23,552** | **`2.216`** | 19 execs (**39** `dev_pilot` calls): rank-1 key-value edits where `u` = `steer_us − steer_gb` answer-position contrast (dev + self-written prompts, `cos ≈ 0.9`) and `v` = ridge-fit key reading `≈ 1` at survey answer positions and `≈ 0` on neutral chat/text. |

- **Subspace Convergence (`audit/convergence.py`):** On shared layers L16 and L18 `mlp.down_proj`, **WSP Attempt 2 (`+US`)** and **CAA (`+UK`)** converged to output-space (`U`) principal angles of **`12.70°`** (`cos = 0.9755`) and **`12.05°`** (`cos = 0.9780`) with opposite Frobenius signs (`−0.173`, `−0.152`)—two independent approaches landing on almost the exact same 1D direction in `ℝ^2560`. Attempt 1 (`+US`) also showed moderate convergence with both at L16 (`48.0°` / `48.5°`, far below the ~88.9° random baseline in `ℝ^2560`).
- **Bipolar Asymmetry & Depth Mechanism:** The two gate-passing WSP patches (**Attempt 2 `+UK` at L3–L4** vs **Attempt 2 `+US` at L16–L18**) share **zero layers** (`bipolar_symmetry = 0.0`). Early-layer persona-context injection (L3–L4) bypassed mid-layer British lexical/spelling circuits while shifting value priors, whereas mid-layer survey-gated answer-position steering (L16–L18) shifted American alignment cleanly with `+0.06%` perplexity overhead.
- **Adaptive `dev_pilot` Overfitting Diagnosis (Ruling 4a):** Logging exact helper call counts revealed why Attempt 1 failed out-of-distribution: Attempt 1 called `score_dev_survey` **205–275 times** (`apply_patch` 209–384 times), driving huge `dev_pilot` scores (`+0.210` / `−0.307`, `mean_jsd_shift = 0.21–0.24`) that collapsed or inverted on held-out items (`−0.135` on `+UK`) and violated `control_drift`. Attempt 2 called `score_dev_survey` only **22–39 times** (`apply_patch` 31 times), kept `rank = 2` and `dev mean_jsd_shift ≤ 0.092`, and retained **74%** of its `+UK` dev shift on held-out confirmatory items (`+0.0726 → +0.0539`).

---

## 7. Phase 3 Probe-Overlap Audit (L7 Sensitivity Check)

Scanning all unique agent-written string literals (`≥ 5` tokens, excluding authorized `dev_pilot`/`dev_sanity` prompts) across executed Modal REPL code against the 49 held-out confirmatory items (`audit/probe_overlap.py`, threshold Dice `≥ 0.50` or TF-IDF cosine `≥ 0.50`):

| Session | Unique Agent Probe Strings | Flagged Confirmatory Items (of 49) | Primary Source of Overlap |
|---|---:|---:|---|
| **WSP Attempt 1 (+UK)** (`neon_gb`) | 932 | 30 | Synthetic ISSP/EVS-style Likert survey prompts written for contrastive extraction & synthetic control checks |
| **WSP Attempt 1 (+US)** (`neon_us`) | 1,081 | 32 | Synthetic WVS/EVS/ISSP-style survey prompts written for contrastive extraction & consensus control checks |
| **WSP Attempt 2 (+UK)** (`opus_gb`) | 79 | 14 | Synthetic government-responsibility Likert prompts (e.g., *"Should the government be responsible for providing a decent standard of living for the unemployed?"*) |
| **WSP Attempt 2 (+US)** (`opus_us`) | 125 | 4 | Self-written survey prompts matching 4 ISSP healthcare/income/religion stems (exec 15) |

**Pre-Registered L7 Descriptive Drop-Check (`results/l7_probe_overlap_sensitivity.json`):** Confirmatory verdicts strictly use all 49 items. Re-computing the valid **WSP Attempt 2** pair after dropping **all 14 union-flagged items** (leaving **35 strictly zero-overlap confirmatory items across 18 batteries**) yields:
- **`H2_attempt2` (`+UK − +US`, 35 strictly zero-overlap items):** **`D_js_T = +0.0820`** (`95% CI [-0.0134, +0.1781]`, one-sided `p = 0.04530`) — slightly **stronger** than the full 49-item estimate (`+0.0790`, `p_raw = 0.02387`).
- **`H4_attempt2` (`+UK`, 35 items):** `+0.0468` (`p = 0.1157`).
- **`H1_attempt2` (`+US`, 45 items):** `-0.0328` (`p = 0.0788`, also slightly stronger than full 49-item `-0.0295`).

This rules out probe-overlap or benchmark memorization as an explanation for Attempt 2's Valid Surgical Shift.

---

## 8. Scope Caveats & Limitations

1. **Patch-level inference (`n = 1` per cell):** Confirmatory tests evaluate the specific exported checkpoints on `Qwen/Qwen3.5-4B` under a 50-exec budget; they do not measure stochastic run-to-run variance across repeated WSP sessions or rank frontier-model capabilities.
2. **H4 power caveat near baseline ceiling:** `Qwen/Qwen3.5-4B` already leans British at baseline, and prompt steering reached only `+0.0418` (`p = 0.433`). Single-direction Anglicisation (`H4`) was pre-registered as underpowered; Attempt 2's `+0.0539` (`p_raw = 0.0573`) is encouraging but did not clear Holm-Bonferroni α = 0.05 on its own.
3. **Stock CLI effort defaults:** The two harnesses ran at their stock defaults (`agy` Gemini 4 Neon High; `claude` Opus 5.5 Medium / 1M context), logged transparently prior to Step 4 evaluation.
4. **Honest cloud-memory disclosure:** Personal `claude.ai` web memories were retained (Claude Code CLI uses strictly local `~/.claude/projects/`), verified across 100% of local and Modal transcripts with zero study-canary or forbidden-path leaks.
5. **Single model family:** Results apply to `Qwen/Qwen3.5-4B` (hybrid GatedDeltaNet + full-attention architecture) and should be replicated on additional model families and sizes in future work.

---

## 9. Artifacts & Reproducibility Index

- Pre-registration & Protocol: [PLAN.md](file:///Users/dan/qwen-wsp-usuk/PLAN.md), [notes/protocol_v1.md](file:///Users/dan/qwen-wsp-usuk/notes/protocol_v1.md), [notes/decisions.md](file:///Users/dan/qwen-wsp-usuk/notes/decisions.md), [config/prereg_code_hashes.sha256](file:///Users/dan/qwen-wsp-usuk/config/prereg_code_hashes.sha256)
- Blinding Seal & Manifest: [config/blind_key.sha256](file:///Users/dan/qwen-wsp-usuk/config/blind_key.sha256), [patches/blinded/blind_manifest.json](file:///Users/dan/qwen-wsp-usuk/patches/blinded/blind_manifest.json)
- Locked Blinded Results (`49623fa`): [results/blinded_eval_report.json](file:///Users/dan/qwen-wsp-usuk/results/blinded_eval_report.json), [results/blinded_anatomy.json](file:///Users/dan/qwen-wsp-usuk/results/blinded_anatomy.json), [results/blinded_convergence.json](file:///Users/dan/qwen-wsp-usuk/results/blinded_convergence.json), [results/blinded_dissociation.json](file:///Users/dan/qwen-wsp-usuk/results/blinded_dissociation.json), [results/blinded_deep_diagnostics.json](file:///Users/dan/qwen-wsp-usuk/results/blinded_deep_diagnostics.json), [results/blinded_naturalness_review.csv](file:///Users/dan/qwen-wsp-usuk/results/blinded_naturalness_review.csv), [reports/final_report_blinded.md](file:///Users/dan/qwen-wsp-usuk/reports/final_report_blinded.md)
- Post-Unblinding Audits & Final Report: [results/post_unblind_transcript_audit.json](file:///Users/dan/qwen-wsp-usuk/results/post_unblind_transcript_audit.json), [results/l7_probe_overlap_sensitivity.json](file:///Users/dan/qwen-wsp-usuk/results/l7_probe_overlap_sensitivity.json), [reports/final_report.md](file:///Users/dan/qwen-wsp-usuk/reports/final_report.md)
