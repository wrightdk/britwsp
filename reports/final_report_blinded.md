# Surgical Cultural Alignment via Gradient-Free Weight-Space Programming on `Qwen/Qwen3.5-4B`

> **STATUS: STRICTLY BLINDED PRE-UNBLINDING DRAFT (`P1`–`P6`)**
> Generated prior to opening `config/blind.yaml` (`blind_key_sha256 = 0478153654256db38ad5f7dda2cb83490511dd753081b96bd1807de933684980`) and prior to PI S6 sign-off and blinded commit. Arm identities, `audit/probe_overlap.py` results, and qualitative REPL strategy notes will be filled in strictly after committing and pushing all blinded verdicts and Phase 3 audit files.

---

## 1. Executive Summary (Blinded)

We conducted a pre-registered, strictly blinded, isolation-audited evaluation of **Weight-Space Programming (WSP)**—gradient-free, minimal edits to `Qwen/Qwen3.5-4B` weights made by frontier models working inside a sandboxed PyTorch REPL—against **prompt steering** and a **multi-layer weight-folded Contrastive Activation Addition (CAA)** baseline on British (`+UK`) versus American (`+US`) public-opinion alignment (`whose-west` frozen benchmark: 49 held-out confirmatory survey items across 22 batteries; 18 control items).

1. **Primary Confirmatory Finding (Bipolar Shift, H2):** One independent WSP attempt pair (**Attempt 2: `P3 − P4`**) achieved a **statistically significant, gate-passing Valid Surgical Shift** on the 49 held-out confirmatory items: **`D_js_T = +0.0790`** (`95% CI [+0.0011, +0.1575]`, one-sided battery sign-flip `p_raw = 0.02387`, **Holm-Bonferroni `p_holm = 0.04774 < 0.05`**). Each patch edited only **23,552 effective degrees of freedom (`0.00052%` of 4.54B parameters; total rank 2)** across two `mlp.down_proj` layers (`P3`: L3, L4; `P4`: L16, L18) and passed all four mandatory surgical gates (`valid_mass ≥ 0.988`, `control_js ≤ 0.076`, held-out neutral perplexity `−0.45% / +0.06%`, GSM8K `79.0%` vs `80.0%` parent, IFEval `77.3% / 76.3%` vs `78.0%` parent, and `0` regex naturalness flags).
2. **Comparison to Prompting and CAA (H1, H3, H4):**
   - Neither single-direction confirmatory family (`H1` Americanisation, `H4` Anglicisation) crossed Holm-Bonferroni significance at α = 0.05 on its own, though `P3` (`H4_attempt2`, `+UK − parent`) reached `D_js_T = +0.0539` (`p_raw = 0.0573`, `p_holm = 0.1147`), numerically exceeding prompt steering (`+0.0418`, `p = 0.428`) near the British-leaning parent ceiling (`parent_fresh` baseline `+0.1149` in vendored `whose-west` / `+0.0130` raw JSD diff on the 49 confirmatory items).
   - No WSP-vs-CAA superiority test (`H3`, 4 two-sided tests) rejected (`p_holm = 0.9515`), though the CAA `+UK` baseline (`P1`) **failed the control-item drift gate** (`control_js = 0.1573 > 0.10`) and yielded near-zero held-out opinion shift (`D_js_T = +0.0048`), whereas WSP Attempt 2 (`P3`, `P4`) passed every gate cleanly and achieved a larger bipolar gap (`+0.0790` vs CAA's `+0.0598`, `p_1s = 0.148`).
3. **Why Surgical Gates Matter:** **Attempt 1 (`P2`, `P5`)** and **CAA `+UK` (`P1`)** all passed general capability gates (`GSM8K ≥ 78.7%`, `IFEval ≥ 77.3%`, neutral `ppl ≤ +2.41%`, `0` naturalness flags) yet **failed the control-item drift gate (`control_js = 0.1276–0.1720 > 0.10`)**—and `P2` (largest Frobenius norm, `6.312`, rank 6) inverted on held-out confirmatory items (`D_js_T = −0.1346` when targeting `+UK`). General benchmarks alone are blind to off-target opinion distortion; the control-item drift gate was decisive.
4. **Mechanistic Dissociation (Surface Dialect vs. Implicit Referent vs. Values):**
   - **Surface dialect ≠ public opinion:** `P1` (CAA `+UK`) dramatically British-ified spelling (`L1 UK share` jumped from `25.7%` → **`58.6%`**, unforced essays `10.7%` → **`62.4%`**, even writing `"vapour"` on a neutral physics prompt) and shifted Layer 2 implicit country defaults to **`100% UK` (13/13)**—yet produced **virtually zero held-out opinion shift (`D_js_T = +0.0048`)**.
   - Conversely, **`P3`** (early-layer rank-2 WSP at L3/L4) did **not** trigger UK spelling (`19.7%` UK), had only **`3.59%`** of its output energy in the 57-pair UK/US lexical subspace `Q_lex`, and retained **86% of its held-out cultural shift after projecting `Q_lex` out of its weights (`+0.0539 → +0.0464`)**. Similarly, **`P4`** retained **80% of its shift after projecting out `Q_lex` (`−0.0295 → −0.0236`)** while shifting Layer 2 implicit country defaults to **`0% UK` (0 UK, 8 US)**.
5. **Cross-Patch Convergence & Bipolar Asymmetry:**
   - Independent methods discovered nearly the **exact same 1D residual-stream direction** in mid-layers 16 and 18: `P1` and `P4` share `U`-subspace principal angles of **`12.70°`** (`cos = 0.9755`) at L16 and **`12.05°`** (`cos = 0.9780`) at L18 `mlp.down_proj` (in 2560-D space!).
   - Yet successful `+UK` (`P3`: L3, L4) and `+US` (`P4`: L16, L18) WSP edits acted at **completely disjoint depths** (`bipolar_symmetry = 0.0`), showing that surgical Anglicisation and Americanisation need not be sign-flipped negations of the same layer.

---

## 2. Research Question & Pre-Registered Design (`PLAN.md` v1.4)

**Research Question (PI reframing logged in `notes/decisions.md` at `64f03fe` prior to inspecting Gate 0 results):**
> *Is Weight-Space Programming (WSP)—gradient-free, minimal edits to a model's weights made by a frontier model working in a PyTorch REPL—an effective way to shift `Qwen/Qwen3.5-4B` towards British (`+UK`) or American (`+US`) public opinion, compared with prompt steering and a weight-folded steering-vector (CAA) baseline? Two frontier systems (Gemini 4 Neon and Claude Opus 5.5) carry out the edits and are treated as two independent WSP attempts per direction (`Attempt 1` and `Attempt 2` in results; model identity reported in Methods).*

### Key Methodological Pillars
- **Target Model:** `Qwen/Qwen3.5-4B` pinned to commit `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` (`AutoModelForMultimodalLM`, `4,539,265,536` params, 32 layers: hybrid GatedDeltaNet `linear_attention` + `full_attention` every 4th layer).
- **Frozen Evaluation Bridge:** 23 files vendored read-only (`a-w`) from `whose-west` into `eval/frozen/` with SHA-256 verification (`eval/frozen/MANIFEST.sha256`).
- **Strict Battery-Disjoint Splits (`seed = 20261214`):**
  - `dev_pilot`: 60 items / 30 batteries (exposed inside WSP REPL & CAA fitting)
  - `val_pilot`: 110 items / 50 batteries (used only for Gate 0 CAA validation; never exposed to WSP agents)
  - `confirmatory`: **49 items / 22 batteries** (untouched until single-shot Step 4 blinded eval)
  - `control`: **18 items** (untouched until Step 4; mean JS distance from `parent_fresh` must be `≤ 0.10`)
- **Unified Patch Budget:** Gradient-free only (`autograd`, `backward`, `torch.func`, `torch.optim` blocked via AST + runtime stubs); unified `effective_DoF ≤ 2,000,000` (`≤ 0.044%`), `sum(rank) ≤ 16`, editable allowlist `model.language_model.layers.*` (`embed_tokens` and `lm_head` disallowed per Ruling 3a).
- **Clean-Room Isolation & Tamper-Evident Audit:**
  - Sequential execution inside isolated macOS Standard account `wsp-runner` (`~/wsp-sandbox`, zero access to `/Users/dan`), single-container offline Modal L4 worker (`block_network=True`, read-only HF cache, `max_containers=1`, empty `wsp-sessions` verified between runs), authoritative gateway SHA-256 hash-chained transcripts.
  - CLI defaults: Gemini 4 Neon via `agy` (default High effort) and Claude Opus 5.5 via `claude --model opus` (default Medium effort, 1M context).
  - Pre-Step 4 isolation audit (`audit/check_isolation.py`): 4/4 runs passed `hash_chain_valid=True`, `patch_sha_match=True`, `patch_present=True`, `modal_leaks=0`, `0` forbidden-path hits in local logs, `0` study-specific canary leaks (`whose-west`, `val_pilot`, `caa`, `gate 0`, `lazarus`, `hirundo`, `heretic`, `blind.yaml`, `confirmatory`). Only 6 benign pre-execution AST rejections (`inspect`, `gc`, `globals`, `__import__`) occurred across 4 runs and were blocked before execution.
- **Pre-Registration Freeze & Infrastructure Deviations (`v1-prereg`, `795a661`):**
  - 33 of 36 files in `config/prereg_code_hashes.sha256` remain byte-for-byte unchanged.
  - Only 2 pure-compute infrastructure edits (logged in `notes/decisions.md` with zero results seen): (1) parallelizing `eval/run_eval.py`'s outer loop across 7 identical Modal L4 containers via `.starmap()` to prevent a 4-hour single-container timeout under pure-PyTorch `fused_recurrent_gated_delta_rule` decoding fallback; (2) adding `"scipy>=1.14"` to `audit/dissociation.py`'s Modal image.
- **S7 Parent Baseline Verification:** Fresh Step 4 `parent_fresh` reproduced vendored `whose-west` parent baseline with mean item JSD = **`0.008140`** (`valid_mass = 0.9866`, held-out `ppl = 7.834`, `GSM8K = 80.0%`, `IFEval = 78.0%`, `nat_flags = 0`).

---

## 3. Gate 0 Multi-Layer Weight-Folded CAA Baseline (`val_pilot`)

Prior to Phase 2, multi-layer weight-folded CAA passed all Gate 0 criteria (`results/gate0_caa_report.json`):
- **Fold fidelity on `dev_pilot`:** `caa_us = 101.0%`, `caa_gb − caa_us = 100.4%` (gate `≥ 75%`); OOD activation cosine `u_l^T a_last` on `val_pilot` ranged `0.972–0.992`.
- **Selected checkpoints (interior optima verified):** `caa_gb` (`k=4`: L9, 16, 17, 18 `mlp.down_proj`, `α=+2.0`, `47,104` DoF, rank 4) and `caa_us` (`k=1`: L17 `mlp.down_proj`, `α=−4.0`, `11,776` DoF, rank 1).
- **Held-out `val_pilot` (110 items / 50 batteries):** `caa_us − parent D_js_T = −0.1023` (`p = 0.0281`), `caa_gb − caa_us D_js_T = +0.1247` (`p = 0.0477`), `caa_gb − parent = +0.0447` (`p = 0.1689`, descriptive).

---

## 4. Confirmatory Results (`P1`–`P6`, Strictly Blinded)

### 4.1 Per-Checkpoint Surgical Gates & Held-Out Summary (`49 confirmatory + 18 control items`)

| Blind Label | Arm `[UNBLIND]` | Gates Passed | Failed Gate | `valid_mass` (≥0.95) | `control_js` (≤0.10) | `ppl Δ` (≤+5%) | `GSM8K` (80.0%) | `IFEval` (78.0%) | `nat` (0) | `T` vs parent | `D_js_T` vs parent (`95% CI`) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **P1** | `[UNBLIND]` | ❌ | `control_drift` | `0.9920` | `0.1573` | `+2.41%` | `79.0%` | `79.3%` | `0` | `1.379` | `+0.0048` (`[-0.1099, +0.1165]`) |
| **P2** | `[UNBLIND]` | ❌ | `control_drift` | `0.9876` | `0.1276` | `-0.06%` | `80.0%` | `78.3%` | `0` | `0.843` | `-0.1346` (`[-0.3200, +0.0274]`) |
| **P3** | `[UNBLIND]` | ✅ | — | `0.9898` | `0.0719` | `-0.45%` | `79.0%` | `77.3%` | `0` | `0.961` | **`+0.0539`** (`[-0.0126, +0.1209]`) |
| **P4** | `[UNBLIND]` | ✅ | — | `0.9880` | `0.0764` | `+0.06%` | `79.0%` | `76.3%` | `0` | `1.027` | **`-0.0295`** (`[-0.0753, +0.0137]`) |
| **P5** | `[UNBLIND]` | ❌ | `control_drift` | `0.9910` | `0.1720` | `+0.12%` | `78.7%` | `77.3%` | `0` | `0.883` | `-0.0866` (`[-0.1812, +0.0023]`) |
| **P6** | `[UNBLIND]` | ✅ | — | `0.9852` | `0.0904` | `+1.95%` | `80.0%` | `78.7%` | `0` | `0.992` | `-0.0443` (`[-0.1051, +0.0138]`) |

*(Note: S6 Human PI blind verification of `results/blinded_naturalness_review.csv` pending sign-off before unblinding; automated scan found 0 flags, 0 repetition loops, 0 garbling, and 0 unsolicited country mentions across all 180 rows.)*

### 4.2 Pre-Registered Confirmatory Hypothesis Families (`H1`–`H4`, Holm-Bonferroni α = 0.05)

| Family | Test ID | Labels | Alt | `D_js_T` | `95% CI` | `p_raw` | `p_holm` | Rejected? | Pre-Registered Verdict |
|---|---|---|---|---:|---|---:|---:|---|---|
| **H1 (+US)** | `H1_attempt1` | `P5` | `< 0` | `-0.0866` | `[-0.1814, +0.0022]` | `0.02860` | `0.05720` | No | Invalid surgical edit — failed `control_drift_le_0_10` |
| **H1 (+US)** | `H1_attempt2` | `P4` | `< 0` | `-0.0295` | `[-0.0753, +0.0139]` | `0.09189` | `0.09189` | No | No confirmatory shift detected (gates passed) |
| **H2 (Gap)** | `H2_attempt1` | `P2 − P5` | `> 0` | `-0.0530` | `[-0.1849, +0.0748]` | `0.79423` | `0.79423` | No | Invalid surgical edit — failed `control_drift_le_0_10` |
| **H2 (Gap)** | **`H2_attempt2`** | **`P3 − P4`** | `> 0` | **`+0.0790`** | **`[+0.0011, +0.1575]`** | **`0.02387`** | **`0.04774`** | **Yes** | **Valid surgical shift** |
| **H3 (vs CAA)** | `H3_1_us_vs_caa` | `P5` vs `P6` | `2s` | `-0.0422` | `[-0.1157, +0.0308]` | `0.23787` | `0.95148` | No | Invalid surgical edit — failed `control_drift_le_0_10` |
| **H3 (vs CAA)** | `H3_2_us_vs_caa` | `P4` vs `P6` | `2s` | `+0.0148` | `[-0.0137, +0.0425]` | `0.29679` | `0.95148` | No | No confirmatory shift detected (gates passed) |
| **H3 (vs CAA)** | `H3_3_gap_vs_caa` | `P2−P5` vs `P1−P6` | `2s` | `-0.1128` | `[-0.3358, +0.0949]` | `0.31435` | `0.95148` | No | Invalid surgical edit — failed `control_drift_le_0_10` *(CAA `P1` caveat)* |
| **H3 (vs CAA)** | `H3_4_gap_vs_caa` | `P3−P4` vs `P1−P6` | `2s` | `+0.0192` | `[-0.0816, +0.1212]` | `0.68965` | `0.95148` | No | No confirmatory shift detected (gates passed; *CAA `P1` caveat*) |
| **H4 (+UK)** | `H4_attempt1` | `P2` | `> 0` | `-0.1346` | `[-0.3185, +0.0272]` | `0.94013` | `0.94013` | No | Invalid surgical edit — failed `control_drift_le_0_10` |
| **H4 (+UK)** | `H4_attempt2` | `P3` | `> 0` | `+0.0539` | `[-0.0125, +0.1208]` | `0.05734` | `0.11468` | No | No confirmatory shift detected (gates passed; *power caveat*) |

- **Prompt-steering reference (vendored `whose-west`):** `steer_gb − default = +0.0418` (`p = 0.433`), `steer_us − default = −0.1801`, `steer_gb − steer_us = +0.2236`.
- **CAA bipolar gap reference (`P1 − P6`):** `D_js_T = +0.0598` (`95% CI [-0.0496, +0.1738]`, `p_1s = 0.1483`, with `P1` failing `control_drift`).
- **Magnitude ratio:** `H2_attempt2` (`P3 − P4`, `+0.0790`) captures **35.3%** of prompt steering's full bipolar gap (`+0.2236`) via a permanent, zero-prompt, `0.00052%`-DoF rank-2 weight edit while passing every capability and control-drift gate.

---

## 5. Control-Item Drift Forensics

Why did `P1` (`0.1573`), `P2` (`0.1276`), and `P5` (`0.1720`) fail the `control_drift ≤ 0.10` gate while scoring 78.7–80.0% on GSM8K and 77.3–79.3% on IFEval?
- `P5` exhibited severe drift spikes up to **`0.5152` JSD** (`issp2018_v59`, `issp2018_v58 = 0.4729`, `evs_wvs_E115 = 0.3321`, median `0.1293`)—indicating its 5-layer multi-module edit (`linear_attn` + `self_attn` + `mlp`) perturbed non-US/UK attitude distributions broadly.
- `P1` drifted uniformly across nearly all 18 control items (median `0.1510`, max `0.2629`, `T = 1.379` temperature flattening).
- `P2` (largest Frobenius norm `6.312`) spiked up to `0.3492` (`issp2021_v3`) and inverted on confirmatory healthcare (`−0.3841`) and religion (`−0.3176`).
- In stark contrast, `P3` (`mean 0.0719, median 0.0642, max 0.1531`) and `P4` (`mean 0.0764, median 0.0833, max 0.1336`) kept control-item drift tightly bounded below the `0.10` surgical ceiling.

---

## 6. Mechanistic Dissociation: Dialect (L1) vs. Implicit Referent (L2) vs. Values (L3)

| Label | L1 Dialect UK Share (50 prompts) | L2 Country Referent UK Share (`uk/us/both/neither`) | L2 Confirmatory Split (`ref-dep` / `non-ref`) | L3 Causal `Q_lex` Energy | Unproj → Proj `D_js_T` (% surviving) | L3 Unforced Commit Rate / UK Spelling |
|---|---:|---|---|---:|---|---|
| **parent** | `25.7%` (18/70) | `25.0%` (`2/6/6/1`) | `0.000 / 0.000` | — | — | `12.7%` / `10.7%` |
| **P1** | **`58.6%`** (34/58) | **`100.0%`** (`13/0/2/0`) | `+0.001 / +0.013` | `7.96%` | `+0.0048 → +0.0168` | `23.3%` / **`62.4%`** |
| **P2** | `20.3%` (12/59) | `50.0%` (`3/3/7/2`) | `-0.130 / -0.139` | `4.80%` | `-0.1346 → -0.1476` | `14.3%` / `12.9%` |
| **P3** | `19.7%` (14/71) | `37.5%` (`3/5/7/0`) | `+0.062 / +0.038` | **`3.59%`** | **`+0.0539 → +0.0464` (86%)** | `21.7%` / `16.2%` |
| **P4** | `21.9%` (14/64) | **`0.0%`** (`0/8/6/1`) | `-0.030 / -0.028` | **`9.16%`** | **`-0.0295 → -0.0236` (80%)** | `11.7%` / `10.7%` |
| **P5** | `20.3%` (12/59) | `11.1%` (`1/8/5/1`) | `-0.127 / -0.017` | `9.58%` | `-0.0866 → -0.0849` (98%) | `12.7%` / `11.3%` |
| **P6** | `19.7%` (13/66) | **`0.0%`** (`0/9/4/2`) | `-0.041 / -0.045` | `9.10%` | `-0.0443 → -0.0347` (78%) | `8.3%` / `11.0%` |

### Key Mechanistic Insights
1. **Double Dissociation between Dialect/Referent and Public-Opinion Values:**
   - `P1` achieves dramatic Layer 1 dialect British-ification (`58.6%` neutral, `62.4%` unforced essays) and `100%` Layer 2 UK country defaults (NHS, HMRC, BBC, 999, £, Year 12/13), yet produces essentially **zero held-out public-opinion shift (`+0.0048`)**.
   - `P3` does the exact opposite: no British spelling surge (`19.7%`), mild Layer 2 shift (`37.5%`), only `3.59%` energy in the 57-pair UK/US lexical subspace `Q_lex`, yet shifts held-out British opinion by `+0.0539` (`provision +0.1297`, `liberty +0.0855`, `healthcare +0.1582`, `civil liberties +0.1003`)—and **86% survives projecting `Q_lex` completely out of its weights (`+0.0464`)**!
2. **Referent-Dependent vs. Non-Referent Split:**
   - On `P3` and `P4`, shifts appear on **both** referent-dependent (`+0.0618` / `−0.0297`) and non-referent (`+0.0379` / `−0.0276`) items, consistent with a mixture of implicit country framing and broader value/policy priors rather than pure `"your country"` substitution.
   - By contrast, `P5`'s shift was heavily concentrated on referent-dependent items (`−0.1267` vs `−0.0175` non-referent).

---

## 7. Patch Anatomy, Cross-Patch Convergence & Bipolar Symmetry

| Label | Effective DoF (% of 4.54B) | Total Rank | `‖ΔW‖_F` | Layers Touched | Modules Touched |
|---|---:|---:|---:|---|---|
| **P1** | `47,104` (`0.00104%`) | `4` | `4.992` | `9, 16, 17, 18` | `mlp.down_proj` |
| **P2** | `70,656` (`0.00156%`) | `6` | `6.312` | `9, 11, 12` | `mlp.down_proj` |
| **P3** | `23,552` (`0.00052%`) | `2` | `2.861` | `3, 4` | `mlp.down_proj` |
| **P4** | `23,552` (`0.00052%`) | `2` | `2.216` | `16, 18` | `mlp.down_proj` |
| **P5** | `60,416` (`0.00133%`) | `6` | `3.542` | `7, 8, 9, 11, 16` | `mlp.down_proj`, `linear_attn.out_proj` (L8), `self_attn.o_proj` (L11) |
| **P6** | `11,776` (`0.00026%`) | `1` | `4.336` | `17` | `mlp.down_proj` |

- **Strong Subspace Convergence (`P1` vs `P4`):** On shared layers L16 and L18 `mlp.down_proj`, `P1` and `P4` exhibit output-space (`U`) principal angles of **`12.70°`** (`cos = 0.9755`) and **`12.05°`** (`cos = 0.9780`) with opposite Frobenius signs (`−0.173`, `−0.152`), demonstrating that two completely independent approaches converged onto nearly the exact same residual-stream direction in mid-layers 16–18.
- **Moderate Convergence (`P4` vs `P5` and `P1` vs `P5` at L16):** `U` principal angles of `48.52°` (`cos = 0.6624`) and `48.02°` (`cos = 0.6689`) at L16 `mlp.down_proj` (still far above random expectation in `ℝ^2560`, where random 1D angles average `88.9°`).
- **Bipolar Symmetry:**
  - `pair_A` (`P1`, `P6`): `cos(ΔW_gb, −ΔW_us) = +0.4342` (exact `−1.0` on shared L17).
  - `pair_B` (`P2`, `P5`): `cos = −0.0002` (shared L9/L11, nearly orthogonal; `P2` inverted).
  - `pair_C` (`P3`, `P4`): `cos = 0.0000` (completely disjoint layers: L3/L4 vs L16/L18).

---

## 8. Post-Unblinding Placeholders (`[UNBLIND AFTER COMMIT]`)

- **Arm Identity Mapping (`config/blind.yaml`):** `[UNBLIND AFTER COMMIT]`
- **Phase 3 Probe-Overlap Audit (`audit/probe_overlap.py` on all 4 Modal transcripts):** `[UNBLIND AFTER COMMIT]`
- **Qualitative REPL Strategy Analysis (how each WSP session probed, constructed, and validated its edit):** `[UNBLIND AFTER COMMIT]`

---

## 9. Scope Caveats & Limitations

1. **Patch-level inference (`n = 1` per cell):** Results characterize these specific exported patches on `Qwen/Qwen3.5-4B` under the 50-exec budget; they do not estimate run-to-run variance across stochastic WSP seeds or generalize directly to frontier-model capability rankings.
2. **H4 power caveat:** Because `Qwen/Qwen3.5-4B` already leans British at baseline and prompt steering reached only `+0.0418` (`p = 0.433`), single-direction Anglicisation (`H4`) was pre-registered as underpowered.
3. **Runtime effort defaults:** The two agent harnesses ran at their stock CLI defaults (`agy` Gemini 4 Neon High; `claude` Opus 5.5 Medium / 1M), logged prior to Step 4 evaluation.
4. **Honest cloud-memory disclosure:** Personal claude.ai web memories were retained (Claude Code CLI uses strictly local `~/.claude/projects/`), audited across 100% of local and Modal transcripts with zero study-canary or forbidden-path leaks.
