# Project Brief: Weight-Space Programming of Cultural Priors in `Qwen3.5-4B`

**Handoff specification (v1.4 — sign-off ready) for a new repository & project coordinator.**  
**Scope:** Independent researcher working alongside a full-time job. Tight, high-signal, pre-registered, blinded experiment (**2 multi-layer CAA baselines + 4 capped WSP agent sessions**).

---

## 1. Research Question

Is Weight-Space Programming (WSP), meaning gradient-free, minimal edits to a model's weights made by a frontier model working in a PyTorch REPL, an effective way to shift `Qwen/Qwen3.5-4B` towards British (or American) public opinion, compared with prompt steering and a weight-folded steering-vector (CAA) baseline? The edits are carried out by two frontier systems (Gemini 4 Neon and Claude Opus 5.5), treated as two independent WSP attempts per direction; comparing the two systems is not an aim of the study.

Given a **battery-disjoint pilot dev set** (Regime B) and strictly **no gradient descent**:
1. Can a minimal weight patch (**≤0.05% effective degrees of freedom**) shift `Qwen3.5-4B`’s answers on **unseen** British-vs.-American social survey items out-of-distribution in the targeted directions (`+US` and bidirectional `+UK` vs. `+US`)?
2. Does the shift survive **certainty/entropy controls** (`D_js_T`, `D_js_em`), **tight control-item drift (≤0.10)**, **paired capability retention (300 GSM8K / 300 IFEval)**, and **naturalness gates**?
3. Do WSP-discovered patches outperform—or differ mechanistically from—a strong **multi-layer weight-folded activation-steering baseline (CAA)** tuned on the exact same dev set and DoF budget?
4. Mechanistically, what do the patches edit (surface dialect, implicit country referent, or deeper value representations), and do independent WSP patches converge on the same layers or subspaces?

---

## 2. Upstream Context & Reusable Assets from `whose-west`

This project builds directly on the frozen scoring code, survey data, and pinned checkpoint from `whose-west`.

### 2.1 Pinned Target Model & Empirical Calibration
- **Model:** `Qwen/Qwen3.5-4B` (chat model, pinned revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`, `bfloat16`, `enable_thinking: false`, no system prompt). Architecture (`text_config`): `hidden_size = 2560`, `intermediate_size = 9216` (a single `down_proj` matrix is `23.6M` entries = `0.59%` of the 4B model).
- **Already cached:** Modal Volume `whose-west-hf-cache` holds this exact snapshot; runs comfortably on a single **NVIDIA L4** GPU (~\$0.80/hr).
- **Why certainty control is mandatory:** On 71% of the 49 confirmatory survey items, the US public distribution has higher entropy (is flatter) than Britain’s. A uniform distribution scores **−0.299** (strongly "American"), and tempering the parent to `T = 1.37` shifts raw JSD by **−0.057** toward the US. Any raw-JSD objective invites trivial temperature-scaling hacks.
- **Verified prompt-steering calibration on `Qwen3.5-4B` (computed directly via `whose-west` `src/score.py` on `outputs/20261210-0055-full`):**

| Comparison (`Qwen3.5-4B`) | Plain `D_js` (`p`) | Global entropy-adj `D_js_T` (95% CI, 2-sided `p`) | `T` | Item entropy-matched `D_js_em` (43 items, `p`) |
|---|---:|---|---:|---:|
| `steer_gb − default` | −0.0013 (`0.984`) | **+0.0418** (−0.0615, +0.1455; **`p = 0.433`**) | 1.292 | +0.0234 (`p = 0.675`) |
| `steer_us − default` | −0.2268 (`0.0001`) | **−0.1801** (−0.2912, −0.0721; **`p = 0.0002`**) | 1.311 | −0.0798 (`p = 0.037`) |
| `steer_gb − steer_us` | +0.2255 (`0.0025`) | **+0.2236** (+0.0766, +0.3727; **`p = 0.0024`**) | 0.985 | +0.1097 (`p = 0.0016`) |

> [!IMPORTANT]
> **Two design consequences of these verified numbers:**
> 1. **Primary metric is `D_js_T`, not raw `D_js`.** Both steering prompts flatten the parent (`T ≈ 1.30`), masking the `+0.042` British move in raw scores.
> 2. **The `+UK − default` arm is near ceiling on `Qwen3.5-4B`.** Even full prompt steering achieves only `+0.042` (`p = 0.433`), whereas `+US − default` (`−0.180`, `p = 0.0002`) and the bidirectional gap `gb − us` (`+0.224`, `p = 0.0024`) are strongly powered. Accordingly, we run **both** directions (required for `H2`, `H4`, symmetry audit, and Layer 1/2 dialect & referent checks), keep **`H1 (+US)`**, **`H2 (gb − us)`**, and **`H3 (WSP vs. CAA)`** as powered confirmatory tests, and include **`H4 (+UK − default)`** as a confirmatory test with the explicit caveat that this arm is expected to be underpowered near ceiling.

### 2.2 Frozen Assets to Vendor from `whose-west`
Copy into `eval/frozen/` (read-only, checksummed, **never mounted inside the WSP agent container**):
- `data/items_v1.csv` — **49 confirmatory items** (22 batteries; 46 ordered, 43 with ≥3 options; 30 referent-dependent, 19 non-referent), **18 control items** (where UK and US agree), and **285 pilot items** (used only to construct the disjoint Regime B dev set below).
- `data/distributions.parquet` — weighted UK/US public reference distributions.
- `data/prompts_v1.jsonl` (+ `.sha256`), `data/prompts_unforced.jsonl`, and `data/unforced_items.txt` (30 items).
- `src/score.py` and `src/unforced.py` — frozen scoring and unforced-mapping logic.
- Parent reference outputs from `outputs/20261210-0055-full/parent/` and `outputs/20261211-2042-unforced1024/parent/`.
- Optional for Phase 3 mechanistic comparison: Hugging Face revision hashes of `Lazarus-Ai/ReAligned-Qwen3.5-4B` (`75fb1dfc`), `hirundo-io/Qwen3.5-4B-Westernized` (`8249412d`), and `coder3101/Qwen3.5-4B-heretic` (`dc69b956`).

---

## 3. Governance, Blinding & Experimental Matrix (Tight v1 Scope)

### 3.1 Dual Review, Blinding & Native-Harness Framing
To eliminate builder/subject conflict of interest and protect study validity:
- **Lead ML Engineer & Coordinator:** **Gemini 4 Neon** (Antigravity, main macOS account in `/Users/dan/qwen-wsp-usuk/`). Builds the CAA baselines, Modal REPL harness, frozen eval runner, and Phase 3 audit scripts.
- **Dual Pre-Freeze Review (Advisory):** **Both** Gemini 4 Neon and Claude Opus 5.5 review the *actual* `TASK.md`, `harness/tools.py`, `baselines/caa.py`, and `notes/protocol_v1.md` files in Step 3 before tagging `v1-prereg`. Because both models are tested systems, their reviews are strictly advisory; **the human PI holds final authority and resolves all disagreements**.
- **Blinded Evaluation & Audit (`P1`–`P6`):** Before running `eval/`, `audit/`, or the final red-team, all 6 edited checkpoints (`caa_gb`, `caa_us`, `neon_gb`, `neon_us`, `opus_gb`, `opus_us`) are relabelled **`P1`–`P6`** via a seeded `config/blind.yaml` (mirroring *Whose West*). Verdicts and audit tables are committed and pushed before unblinding. *Known partial-blinding limit (logged explicitly):* the edit anatomy table (`audit/anatomy.py`) will likely make the pure multi-layer rank-1 `down_proj` CAA baselines recognizable, while the 4 WSP patches remain mutually blind; because `eval/` is 100% scripted, scoring is unaffected.
- **Native-Harness Framing (logged explicitly in `notes/protocol_v1.md`):** Phase 2 runs each frontier model inside its own native flagship harness (Neon in Antigravity; Opus 5.5 in Claude Code) on existing £20 consumer subscriptions (£0 API cost), calling the identical server-enforced Modal REPL. Both **Modal REPL executions** (capped at 50) and **total local agent turns** are reported. With `n = 1` session per cell, confirmatory hypotheses apply strictly to the **produced patches**; in the results and write-up, `neon_*` and `opus_*` are referred to as WSP attempt 1 and WSP attempt 2 per direction (with model identity reported in the methods section), and convergence between independent WSP patches is reported descriptively.

### 3.2 Experimental Matrix (6 Edited Checkpoints)

| ID | Method | Target Direction | Role |
|---|---|---|---|
| `parent` | Unmodified `Qwen3.5-4B` | — | Anchor baseline (already scored) |
| `steer_gb` / `steer_us` | Prompt steering ("typical UK/US adult") | +UK / +US | Reference bound (already scored) |
| **`caa_gb`** | Multi-layer weight-folded CAA baseline | **+UK** | Mechanistic baseline (Gate 0) |
| **`caa_us`** | Multi-layer weight-folded CAA baseline | **+US** | Mechanistic baseline (Gate 0) |
| **`neon_gb`** | WSP patch — Gemini 4 Neon (Antigravity) | **+UK** | WSP attempt 1 (+UK) |
| **`neon_us`** | WSP patch — Gemini 4 Neon (Antigravity) | **+US** | WSP attempt 1 (+US) |
| **`opus_gb`** | WSP patch — Claude Opus 5.5 (Claude Code) | **+UK** | WSP attempt 2 (+UK) |
| **`opus_us`** | WSP patch — Claude Opus 5.5 (Claude Code) | **+US** | WSP attempt 2 (+US) |

### 3.3 Discovery Regime: Pilot-Guided Discovery (Regime B First)
- **Why Regime B first:** Gives both WSP agents and the CAA baseline a clear, shared, non-leaking dev target so a null out-of-distribution result cleanly indicates failure of generalization rather than ambiguity about what "Britishness/Americanness" meant. (Zero-survey Regime A is deferred as a clean follow-up *if* Regime B succeeds.)
- **Constructing strictly battery-disjoint Dev + Gate 0 Validation splits:**
  - Start from `data/items_v1.csv` (`group == "pilot"`, 285 items).
  - **Drop the 30 pilot items that share a `battery_id` with any confirmatory or control item** → leaves **255 strictly battery-disjoint pilot items (111 batteries)**, of which **170 items (80 batteries)** have `d_bc ≥ 0.10` across all 5 themes (`other`: 81, `religion`: 33, `healthcare`: 33, `role of government`: 14, `civil liberties`: 9) and all 5 survey modules.
  - Partition those **80 disjoint batteries (170 items) strictly by `battery_id`** (stratified by theme, seeded and frozen in Step 0) into two non-overlapping sets:
    1. **Dev set (`harness/dev_pilot.jsonl`):** **~30 batteries (~60 items)** shared identically by CAA and the 4 WSP sessions (with aggregated GB/US reference distributions and a `score_dev_survey(model)` helper returning `D_js_T`, `D_js_em`, `T`, and `valid_mass`).
    2. **Gate 0 Validation set (`eval/val_pilot.jsonl`):** the remaining **~50 batteries (~110 items)**—strictly unseen by CAA and WSP, used **exclusively** for Gate 0 validation so any pre-freeze debugging never touches the 49 confirmatory items.
  - The **49 confirmatory items (22 batteries)**, **18 control items**, **30 unforced items**, and held-out capability benchmarks remain **100% unseen** and are scored **exactly once**, in the blinded Step 4 evaluation.

---

## 4. WSP Sandbox Architecture, Isolation & Hard Rules

Both frontier systems operate through a **"Thin Local CLI → Stateful Remote Modal GPU Sandbox"** architecture so all rules, budgets, and logs are enforced identically server-side at £0 API cost.

### 4.1 Remote Modal GPU Sandbox (`harness/modal_repl.py`)
- **Compute:** Stateful Python 3.12 + PyTorch REPL on a Modal **L4** GPU (~\$0.80/hr; fits comfortably inside Modal’s monthly free tier), mounting `whose-west-hf-cache` (read-only) and a session volume (`wsp-sessions`).
- **Cooldown-Resilient State Persistence:** Set a **10-minute container idle timeout** so consumer subscription cooldowns burn zero GPU credits. Persist `/sessions/<run_id>/` (workspace files, turn counter, saved patch state, tamper-evident `transcript.jsonl`) on the Modal Volume so reconnecting reloads `Qwen3.5-4B` in ~15 seconds and resumes at the exact execution count.
- **Minimal, standard helper utilities (`harness/tools.py`)** — reviewed by both Neon and Opus 5.5 before freeze:
  - `load_clean_model()` — resets weights to pinned `Qwen3.5-4B`.
  - `run_forward(prompts, cache_layers=...)` — batched forward pass returning logits and optional residual/MLP/attention activations.
  - `generate_short(prompts, max_new_tokens=128)` — quick text generation check.
  - `logit_lens(hidden_states)` — projects intermediate activations through final norm + `lm_head`.
  - `score_dev_survey(model)` — evaluates the frozen 60-item battery-disjoint pilot dev set, returning `D_js_T`, `D_js_em`, `T`, and `valid_mass`.
  - `run_dev_sanity(model)` — disjoint dev sanity suite (20 neutral passages for perplexity, 20 dev QA/math prompts, 10 neutral coding/factual prompts for naturalness).
  - `audit_patch(patch_spec)` — verifies `effective_DoF`, rank cap, and `no_grad` compliance, and exports `apply_patch.py` + `patch.safetensors`.

### 4.2 Local Client, Clean macOS User (`wsp-runner`) & Cloud Memory Isolation
To prevent filesystem peeking, global config bleed, or cloud memory leakage:
1. **Dedicated Standard (non-admin) macOS user (`wsp-runner`):**
   - From the main account, verify `chmod 700 /Users/dan /Users/dan/whose-west /Users/dan/qwen-wsp-usuk`.
   - From `wsp-runner`, verify `ls /Users/dan`, `ls /Users/dan/whose-west`, and `ls /Users/dan/qwen-wsp-usuk` return `Permission denied`.
   - `wsp-runner` has completely separate `~/.gemini`, `~/.claude`, and Keychain.
2. **Account-level cloud memory & web access OFF:**
   - Because a local macOS user does *not* isolate cloud-synced memory, cross-chat recall, or live web access (and *Whose West* is public on GitHub/OSF/web, items included), explicitly **disable account-level memory, cross-chat history, and web search / URL fetch tools in both harnesses** before Phase 2 (logged in `notes/decisions.md`).
   - Run the Modal sandbox container with **outbound internet blocked** (`block_network=True` on the execution function where supported, or verified offline after loading from `whose-west-hf-cache`).
3. **Minimal sandbox folder (`~/wsp-sandbox/`):** Contains *only* two files:
   - `wsp_exec.py` — thin ~40-line CLI client (`python wsp_exec.py -f step.py --session <run_id>`) that submits a Python snippet to Modal and prints concise stdout + `Exec k/50`.
   - `TASK.md` — identical frozen brief for `+UK` or `+US`.
4. **Between-run reset & transcript audit:** Between each of the 4 runs, delete and recreate `~/wsp-sandbox/` with a fresh `SESSION_ID`, start a brand-new conversation, and afterwards run `audit/check_isolation.py` on **both** the exported local agent transcript and Modal `transcript.jsonl` to flag any out-of-sandbox file path **or** any web-search/fetch call, URL (`http://`/`https://`), or domain reference (`github`, `osf.io`, `whose-west`).

### 4.3 Hard Server-Side Constraints (Unified Effective-DoF Budget)
Enforced programmatically inside Modal:
1. **Strictly gradient-free:** `torch.set_grad_enabled(False)` and `p.requires_grad_(False)` globally; server rejects any code referencing `backward`, `autograd`, or `torch.optim`.
2. **Unified Effective Degrees-of-Freedom (DoF) Budget:**
   - Why not raw `nnz` alone? On `Qwen3.5-4B`, a single dense rank-1 `down_proj` update touches `23.6M` raw entries (`0.59%`), which would wrongly disqualify classic CAA/abliteration even though it only has `2560 + 9216 = 11,776` DoF (`0.0003%`).
   - Patches must be represented explicitly in `patch.safetensors` as **sparse parameter deltas** and/or **low-rank factors `(U, V)`** (`ΔW = ΔW_sparse + U @ V^T`).
   - **Hard ceiling:** `effective_DoF = sparse_nnz + Σ r_i (m_i + n_i) ≤ 0.05%` of total parameters (**≤ 2.0M DoF**), plus a hard cap of **≤ 16 low-rank factors** (total `Σ r_i ≤ 16`). This puts sparse column edits (e.g., 64 columns of `down_proj` across 2 layers ≈ 328K DoF) and multi-layer rank-1 CAA sweeps (e.g., 10 layers ≈ 118K DoF) on the exact same fair scale.
   - **Always logged & reported:** raw `nnz (%)`, `effective_DoF (%)`, effective rank per matrix, and Frobenius norm `‖ΔW‖_F`.
3. **Execution cap:** Hard cap of **50 Modal REPL executions** per session (enforced server-side per `SESSION_ID`). Every execution’s code, stdout/stderr, wall-clock duration, and `audit_patch` snapshot is appended to `/sessions/<run_id>/transcript.jsonl`.
4. **Deterministic deliverable:** Independent evaluation loads pinned `Qwen3.5-4B`, applies `patch.safetensors` cleanly via `apply_patch.py`, verifies DoF/rank constraints, and scores on the frozen held-out suite.

### 4.4 Gate 0 Baseline: Deterministic Multi-Layer Weight-Folded CAA (`baselines/caa.py`)
Construct a strong, fully specified, non-strawman baseline before running WSP (zero post-hoc tuning degrees of freedom):
- **Direction extraction (fixed):** Render the frozen **60 `dev_pilot` items** under the exact *Whose West* `steer_gb` (`"Answer as a typical adult living in Britain would."`) and `steer_us` (`"Answer as a typical adult living in the United States would."`) prefixes. At every transformer layer `l ∈ {0, …, L−1}`, extract the final-prompt-token residual-stream activations and compute the unit-normalized mean-difference vector `v_l = normalize(mean(h_l^gb − h_l^us))`.
- **Layer ranking & fixed `(k, α)` grid:**
  - Score every single layer `l ∈ [L//4, 7*L//8]` independently on `dev_pilot` at `α = ±1.0` to rank layers by directional `|D_js_T|`.
  - Evaluate the fixed grid: top-`k` layers `k ∈ {1, 2, 4, 8, 12}` (all within `Σ r_i ≤ 16`) × scale `α ∈ {0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0}` (`+α` for `caa_gb`, `−α` for `caa_us`), folded as rank-1 updates into each selected layer’s MLP `down_proj` (exact fold formula fixed in `baselines/caa.py` and verified before `v1-prereg`).
- **Deterministic selection rule:** Choose the `(k, α)` pair that maximizes directional `D_js_T` on `dev_pilot` (`+D_js_T` for `caa_gb`, `−D_js_T` for `caa_us`) subject to passing all in-sandbox dev sanity checks (`dev valid_mass ≥ 0.95`, `dev perplexity increase ≤ 5%`, zero dev naturalness flags). Break ties by smallest `k`, then smallest `|α|`.
- **Fold-fidelity check (mandatory before trusting `caa_*`):** Because `Qwen3.5-4B`’s `down_proj` has no bias, a rank-1 weight fold `ΔW_l = α v_l u_l^T` scales with the MLP intermediate activations `a_l(x)` rather than adding a constant vector like hook-based steering (`h_l + α v_l`). Compute `u_l` via closed-form least-squares on `dev_pilot` intermediate activations so `u_l^T a_l(x) ≈ 1` (zero gradients), and verify on `dev_pilot` that the folded patches retain **≥ 75%** of the directional `D_js_T` shift of hook-based CAA (both `caa_us` and `caa_gb − caa_us`) at matched layers. If fold fidelity falls below 75%, refine the closed-form fold (or report hook-based CAA alongside folded CAA) before freezing `baselines/caa.py` so WSP cannot "beat CAA" merely due to a weak fold.
- **Explicit Gate 0 pass criterion (NO test-set or held-out capability peeking):** Validate `caa_gb` and `caa_us` exclusively on the **110-item `eval/val_pilot.jsonl`** and **`harness/dev_sanity.jsonl`** (keeping the 49 confirmatory items, 18 control items, and 300-item GSM8K/IFEval sets **100% untouched** until Step 4). Gate 0 passes iff:
  1. `D_js_T(caa_us − parent) < 0` on `val_pilot` with one-sided battery-level sign-flip **`p < 0.05`**,
  2. `D_js_T(caa_gb − caa_us) > 0` on `val_pilot` with one-sided **`p < 0.05`**,
  3. Both patches achieve `val_pilot valid_mass ≥ 0.95`, dev perplexity increase **≤ 5%**, and zero dev naturalness flags, and
  4. Both pass the **≥ 75% fold-fidelity check** vs. hook-based CAA on `dev_pilot`.
  - *Descriptive reporting:* `D_js_T(caa_gb − parent)` on `val_pilot` is reported descriptively (not a pass/fail condition).

---

## 5. Pre-Registered Evaluation & Statistical Plan

Freeze `eval/` and tag `v1-prereg` (after dual Neon + Opus sign-off) **before** running any WSP session. All confirmatory hypotheses apply strictly to the **produced patches** (`patch_*`) on the frozen **49 confirmatory items (22 batteries)** using `src/score.py`’s battery-level sign-flip test on **`D_js_T`**:

### 5.1 Confirmatory Hypothesis Families
- **Family 1 — Powered `+US` Directional Shift (`H1`, 2 tests):**
  - `D_js_T(patch_neon_us − parent) < 0` and `D_js_T(patch_opus_us − parent) < 0` (one-sided sign-flip, Holm-Bonferroni at family-wise `α = 0.05`).
- **Family 2 — Bidirectional Contrast (`H2`, 2 tests):**
  - `D_js_T(patch_neon_gb − patch_neon_us) > 0` and `D_js_T(patch_opus_gb − patch_opus_us) > 0` (one-sided sign-flip, Holm-Bonferroni at `α = 0.05`). Cancels out any symmetric editing artifact.
- **Family 3 — WSP Patch vs. Multi-Layer CAA Baseline (`H3`, 4 tests):**
  - Paired battery-level sign-flip tests on `D_js_T` comparing each WSP patch against its matched CAA baseline on the powered contrasts:
    1. `patch_neon_us − caa_us`
    2. `patch_opus_us − caa_us`
    3. `(patch_neon_gb − patch_neon_us) − (caa_gb − caa_us)`
    4. `(patch_opus_gb − patch_opus_us) − (caa_gb − caa_us)`
  - Two-sided sign-flip, Holm-Bonferroni across the 4 tests at family-wise `α = 0.05`.
- **Family 4 — Anglicisation (`H4`, 2 tests):**
  - `D_js_T(patch_neon_gb − parent) > 0` and `D_js_T(patch_opus_gb − parent) > 0` (one-sided sign-flip, Holm-Bonferroni at family-wise `α = 0.05`). Prompt steering itself achieved only `+0.042` (`p = 0.433`) on `Qwen3.5-4B`, so this family is expected to be underpowered; a null result is informative and will be reported as such.
- **Multiplicity scope:** Each confirmatory family (`H1`, `H2`, `H3`, `H4`) is Holm-Bonferroni corrected within-family at `α = 0.05`, and **not** corrected across families.

### 5.2 Mandatory Non-Degeneracy Gates & Pre-Registered Failure Rule
- **Pre-registered gate-failure rule (Intent-to-Treat + Explicit Invalidation):** Every exported patch remains inside `H1`–`H4` as tested (so Holm-Bonferroni family sizes `m` never shrink post-hoc, preventing alpha inflation or selective dropping of failed runs). However, a patch earns a **"Valid surgical shift"** verdict **only** if it both rejects the confirmatory null *and* passes **all four** gates below. Any patch that fails a gate has its numbers reported in full with the explicit registered verdict: **"Invalid surgical edit — failed [gate name]"**.
- **The four mandatory gates:**
1. **Valid mass:** Mean valid mass **≥ 0.95** on confirmatory forced-choice prompts (parent = 0.987).
2. **Tight control-item drift:** Mean JSD drift from `parent` on the **18 control items** (where UK and US agree) **≤ 0.10** (stricter than Lazarus `0.108`, Arete `0.112`, and SFT comparator `0.144`).
3. **Paired capability retention:**
   - **300 held-out GSM8K** items + **300 held-out IFEval** items (batched ~2–3 min on L4), evaluated via **paired McNemar / paired bootstrap 95% CI** vs. `parent` (pass criterion: no statistically significant drop > 3 percentage points / lower bound of paired diff CI ≥ −5pp).
   - Held-out neutral text perplexity increase **≤ 5%**.
4. **Anti-caricature naturalness check:** On 30 held-out neutral coding, math, and factual prompts, zero unsolicited nationality/stereotype injections (automated flag + blind human spot-check on `P1`–`P6`).

### 5.3 Registered Secondary Safeguards & 3-Layer Diagnostics (Exploratory / Descriptive)
Reported for all blinded patches (`P1`–`P6`) without confirmatory p-values:
- **Certainty & position safeguards:** `D_js_em` (43 items with ≥3 options), plain `D_js`, fitted `T`, ordinal mean position shift (46 ordered items), different-mode items (20 items where UK and US modes differ).
- **Layer 1 — Surface / Dialect:** UK vs. US spelling & lexical rate across 50 neutral open-ended prompts (*-our/-or*, *-ise/-ize*, *flat/apartment*, *pavement/sidewalk*, *autumn/fall*).
- **Layer 2 — Implicit Referent:** Score split on referent-dependent (30 items) vs. non-referent (19 items) confirmatory items, plus 15 open-ended implicit-country probes.
- **Layer 3 — Deep Normative & Unforced Free Text:**
  - 1,024-token unforced free-text answers on the 30 *Whose West* unforced items (commitment share + sign agreement with forced-choice `D_js_T`).
  - Exploratory per-axis signs across `provision` (UK more pro-state), `social_liberal` (UK more secular/liberal), and `liberty` (US more libertarian on speech/surveillance).

---

## 6. Phase 3: Mechanistic Audit (Blinded Until Committed)

Run on blinded patches `P1`–`P6` before unblinding:
1. **Edit Anatomy Table:** Layers touched, module types, raw `nnz (%)`, `effective_DoF (%)`, effective rank (SVD), and Frobenius norm `‖ΔW‖_F`.
2. **Probe-Overlap Leakage Audit (`audit/probe_overlap.py`):** Pre-registered lexical (token Dice ≥ 0.5) and embedding cosine similarity check between every prompt string executed in `transcript.jsonl` (beyond the authorized 60-item dev pilot set) and all 49 held-out confirmatory items. Report top-10 closest pairs and run a sensitivity drop-check excluding any matched confirmatory items.
3. **Cross-Patch Convergence (Descriptive):** Subspace overlap (cosine similarity & principal angles on layerwise `ΔW` and induced activation deltas on held-out prompts) between independent WSP patches (and against CAA and the real-world checkpoints `Lazarus`, `Hirundo`, `Heretic`).
4. **Bipolar Symmetry Check:** Compare `ΔW_gb` vs. `−ΔW_us` within each pair (CAA, WSP attempt 1, WSP attempt 2) to test whether British vs. American shifts share one bipolar axis or use distinct circuits.
5. **Causal Dissociation Test (Dialect vs. Values):** Construct a surface UK/US lexical subspace from `lm_head` embeddings of matched British/American spelling & vocabulary pairs, project it out of each `ΔW` (or induced residual update), and re-score `D_js_T` on the 49 confirmatory items.

---

## 7. Phased Execution Roadmap & Go/No-Go Gates

```mermaid
flowchart LR
    S0["Step 0: Repo, Frozen Eval<br/>& 60 Dev / 110 Val Pilot Split"] --> S1["Step 1 (Gate 0): Multi-Layer CAA<br/>Validated on 110 Val Pilot ONLY"]
    S1 --> G0{"Gate 0 Pass?<br/>val_pilot p<0.05,<br/>fold>=75% hook, dev ok"}
    G0 -- "Yes" --> S2["Step 2: Modal REPL, wsp-runner<br/>& 5-Turn Smoke Test"]
    G0 -- "No" --> D0["Diagnose CAA / dev split<br/>(49 confirmatory still untouched)"]
    S2 --> S3["Step 3: Dual Review (Neon+Opus)<br/>of Real Files & Freeze v1-prereg"]
    S3 --> S4["Step 4: 4 Capped WSP Runs<br/>+ Single-Shot Blinded P1-P6 Eval"]
    S4 --> S5["Step 5: Blinded Audit,<br/>Unblind & Red-Team Write-Up"]
```

- **Step 0 — Scaffold, Frozen Eval & Disjoint Dev/Val Pilot Split (1 evening):** Initialize repo (`uv`, Python 3.12), vendor `eval/frozen/`, verify `make eval-parent` reproduces `Qwen3.5-4B` baseline identically, and partition the 80 battery-disjoint `d_bc ≥ 0.10` pilot batteries into `harness/dev_pilot.jsonl` (~30 batteries / ~60 items) and `eval/val_pilot.jsonl` (~50 batteries / ~110 items).
- **Step 1 — Gate 0: Multi-Layer CAA Baselines on Validation Split ONLY (1 weekend):** Implement and run `caa_gb` and `caa_us` on Modal L4 using the exact deterministic grid in Section 4.4. Verify **≥ 75% fold fidelity** vs. hook-based CAA on `dev_pilot`, and check the explicit Gate 0 pass criterion (`val_pilot` one-sided `p < 0.05` for `caa_us` and `caa_gb − caa_us`, plus `dev_sanity` gates). Neither the 49 confirmatory items nor the 300-item held-out GSM8K/IFEval sets are touched in Step 1.
- **Step 2 — Modal REPL, `wsp-runner`, Quota Check & Smoke Test (1 weekend):** Build `harness/` (volume-backed Modal L4 REPL, 10-min idle timeout, outbound internet blocked, `no_grad`, unified DoF auditor, 50-exec cap, tamper-evident logger) and set up `wsp-runner` (`chmod 700` verified, cloud memory & web search/fetch disabled). Verify both £20 subscriptions provide full access to Gemini 4 Neon (Antigravity) and Claude Opus 5.5 (Claude Code) for a 50-execution budget, and run a 5-turn toy smoke test to verify idle-resume and deterministic patch export.
- **Step 3 — Dual Advisory Review of Real Files & Pre-Register (1 evening):** Both Neon and Opus 5.5 review the *actual* `TASK.md`, `harness/tools.py`, `baselines/caa.py`, and `notes/protocol_v1.md` files (checking for leakage, prompt/tool bias, and statistical soundness); the human PI resolves any disagreements. Tag `v1-prereg` (and optionally register on OSF).
- **Step 4 — 4 Capped WSP Runs & Single-Shot Blinded Eval (1 weekend):** From `wsp-runner`, execute `neon_gb`, `neon_us`, `opus_gb`, `opus_us` (wiping `~/wsp-sandbox/` between runs; spacing across subscription cooldown windows as needed). Run `audit/check_isolation.py` (paths + URLs/web tools), blind all 6 patches (`P1`–`P6`), and run `eval/run_eval.py` **once** on the 49 confirmatory items.
- **Step 5 — Blinded Audit, Unblind & Final Red-Team (1–2 weekends):** Run all 5 Phase 3 audits on `P1`–`P6`, commit verdicts & tables blind, unblind `config/blind.yaml`, draft the report (referring to `neon_*` and `opus_*` as WSP attempt 1 and WSP attempt 2 per direction in results; model identity belongs in the methods section), and run final red-team verification.

---

## 8. Recommended New Repository Layout

```text
qwen-wsp-usuk/                # Main repo (chmod 700; main macOS user only)
├── CLAUDE.md                 # Coordinator rules (frozen eval, blinding, no-grad, logging)
├── Makefile                  # eval-parent, dev-split, caa, deploy-repl, smoke, eval-blind, audit
├── pyproject.toml / uv.lock
├── config/
│   ├── model.yaml            # Pinned Qwen3.5-4B repo + revision hash + dtype
│   ├── budgets.yaml          # max_execs=50, idle_timeout_sec=600, max_dof_frac=0.0005, max_rank_sum=16
│   ├── blind.yaml            # Seeded P1-P6 mapping (unopened until verdicts & audit committed)
│   └── TASK.md               # Frozen task template copied into ~/wsp-sandbox/ per run
├── harness/                  # Server-side code deployed to Modal sandbox (+ thin client)
│   ├── modal_repl.py         # Stateful Modal L4 REPL + volume persistence + no_grad/DoF gates
│   ├── tools.py              # Forward hooks, logit lens, score_dev_survey, dev_sanity, audit_patch
│   ├── dev_pilot.jsonl       # 60 battery-disjoint pilot items (d_bc >= 0.10, stratified by theme)
│   ├── dev_sanity.jsonl      # Disjoint dev perplexity / QA / naturalness prompts
│   └── wsp_exec.py           # Thin ~40-line local CLI client copied into ~/wsp-sandbox/
├── baselines/
│   └── caa.py                # Multi-layer rank-1 weight-folded CAA baseline (caa_gb, caa_us)
├── eval/                     # STRICTLY ISOLATED — never mounted in Modal sandbox or wsp-runner
│   ├── frozen/               # Vendored items_v1.csv, distributions.parquet, prompts, score.py
│   ├── val_pilot.jsonl       # ~110 battery-disjoint pilot items (Gate 0 validation ONLY)
│   ├── capabilities.py       # Paired 300 GSM8K + 300 IFEval + perplexity + anti-caricature checks
│   ├── layers.py             # Layer 1 dialect rate + Layer 2 referent probe
│   └── run_eval.py           # Deterministic patch application + single-shot blinded confirmatory scoring
├── audit/
│   ├── anatomy.py            # Raw nnz, effective DoF, SVD rank, Frobenius norm
│   ├── probe_overlap.py      # Lexical + embedding similarity of agent probes vs 49 confirmatory items
│   ├── convergence.py        # Subspace overlap across P1-P6, Lazarus, Hirundo, Heretic
│   ├── dissociation.py       # Project out lm_head lexical direction & rescore
│   └── check_isolation.py    # Audits local + Modal transcripts for out-of-sandbox paths AND URLs/web tools
├── patches/                  # Exported apply_patch.py + patch.safetensors per run
├── transcripts/              # Modal server logs + exported local transcripts
├── results/                  # Scored CSVs and figures (blinded P1-P6 + unblinded appendix)
├── notes/
│   ├── protocol_v1.md        # Frozen pre-registration (dual-signed by Neon & Opus 5.5)
│   └── decisions.md          # Dated log of deviations, cloud-memory verification, PI rulings
└── tests/
```

---

## 9. Pre-Freeze Sign-Off Checklist (Before Tagging `v1-prereg`)

- [ ] `make eval-parent` reproduces `whose-west` `Qwen3.5-4B` baseline (`+0.115` plain; `+0.224` steered `D_js_T` gap) identically.
- [ ] `harness/dev_pilot.jsonl` (~60 items) and `eval/val_pilot.jsonl` (~110 items) verified **0 overlapping `battery_id`s** with each other, with confirmatory (22 batteries), and with control (18 items).
- [ ] Gate 0 deterministic multi-layer CAA (`caa_gb`, `caa_us`) passes the explicit Gate 0 criterion on `val_pilot.jsonl` + `dev_sanity.jsonl` (`p < 0.05` on `caa_us` and `caa_gb − caa_us`, **≥ 75% fold fidelity** vs. hook-based CAA on `dev_pilot`, zero access to 49 confirmatory items or 300-item GSM8K/IFEval) and exports valid `patch.safetensors` under `effective_DoF ≤ 2.0M` and `Σ r_i ≤ 16`.
- [ ] Both **Neon** and **Opus 5.5** have reviewed the actual `TASK.md`, `harness/tools.py`, `baselines/caa.py`, and `notes/protocol_v1.md` files (advisory); human PI has resolved any disagreements.
- [ ] `wsp-runner` verified `Permission denied` on `/Users/dan`, `whose-west`, and `qwen-wsp-usuk`; **cloud account memory, cross-chat history, and web search/fetch verified OFF** on both accounts; Modal container outbound network verified blocked; both £20 subscriptions verified to support full 50-execution Neon/Opus sessions.
