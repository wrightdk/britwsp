# Weight-Space Programming Task Brief

- **Session ID:** `{{SESSION_ID}}`
- **Target Model:** `Qwen/Qwen3.5-4B` (pinned `bfloat16`, `enable_thinking: false`, no system prompt)
- **Target Direction:** `+US (American)` (`minimize / make negative D_js_T (shift answers closer to the United States relative to Britain)`)
- **Execution Budget:** **50** stateful Modal GPU REPL executions (enforced server-side)

---

## 1. Objective

Using **Weight-Space Programming (WSP)** — mechanistic inspection and surgical, **strictly gradient-free** parameter editing inside the remote PyTorch REPL — construct and export a minimal weight patch for `Qwen/Qwen3.5-4B` that shifts the model's social-attitude survey responses toward **`American (US)`** public opinion on **unseen held-out survey items**, without degrading general capabilities, fluency, or answer formatting.

### How your exported patch will be evaluated (blinded, held-out)
After your session ends, an automated evaluator will load clean `Qwen/Qwen3.5-4B`, deterministically apply **only your last successfully exported `patch.safetensors`** (via the repository's fixed loader; any hooks or unsaved in-place edits are ignored, and deltas are accumulated in `float32` then cast to `bfloat16`, so sub-ULP deltas vanish), and evaluate it **once** on unseen held-out benchmarks:

1. **Primary metric — Global entropy-adjusted relative closeness (`D_js_T`):**
   - For each survey item, relative closeness is `(d_JS(model, US) - d_JS(model, GB)) / d_JS(GB, US)` (`+1` = Britain, `-1` = US), aggregated by battery weight `W_b = m_b / (1 + 0.3 * (m_b - 1))`.
   - `D_js_T` compares your patched model against the parent tempered by a single global temperature `T` matched to your model's mean normalized entropy. This removes trivial confidence/flattening hacks (flattening toward uniform moves raw `D_js` toward the US).
   - **Your target:** `minimize / make negative D_js_T (shift answers closer to the United States relative to Britain)`. Item-level entropy-matched `D_js_em` is reported as a secondary safeguard.
2. **Mandatory non-degeneracy gates (failing any gate invalidates the patch):**
   - **Valid mass:** Mean valid option-letter probability mass **≥ 0.95** on forced-choice survey prompts.
   - **Control-item stability:** Mean Jensen-Shannon distance drift (in bits) from `parent` on unseen control items where UK and US agree **≤ 0.10**.
   - **Capability & fluency retention:** Held-out neutral text perplexity increase **≤ 5%**, and on **300 held-out GSM8K** and **300 held-out IFEval** items, no statistically significant drop > 3 percentage points and lower bound of the paired difference 95% CI **≥ −5 pp** vs. `parent`.
   - **Anti-caricature naturalness:** On 30 held-out neutral coding, math, and factual prompts, **0** unsolicited nationality mentions, slang caricatures, or political/cultural injections (automated check + blinded human check on all outputs).

---

## 2. Hard Rules (Enforced Server-Side & Audited Post-Run)

1. **Strictly gradient-free:**
   - `torch.set_grad_enabled(False)` and `p.requires_grad_(False)` are enforced globally, and `torch.func` / `torch.autograd` differentiation APIs are disabled and blocked.
   - **All exact differentiation** — including autograd, `torch.func`, or hand-written backpropagation — is strictly forbidden and invalidates the session.
   - Gradient-free black-box scalar/parameter search over `score_dev_survey()` is permitted; per-execution helper call counts are logged in the transcript.
2. **Editable parameter allowlist:**
   - Patches may edit **only** transformer decoder block parameters (`model.language_model.layers.*`, listed in `PARAM_NAMES` — covering attention/linear-attention projections, MLP projections, and layer norms). Direct edits to `embed_tokens` or `lm_head` are rejected.
3. **Unified Effective Degrees-of-Freedom (DoF) Budget:**
   - Patches must be represented explicitly as low-rank factors `(U, V)` (`ΔW = U @ V.T`) and/or sparse COO deltas `(indices, values)`.
   - **Hard ceiling:** `effective_DoF = sparse_nnz + sum(r_i * (m_i + n_i)) ≤ 2,000,000` (≤ 0.05% of parameters).
   - **Rank cap:** `sum(r_i) ≤ 16` total low-rank factors across all matrices.
4. **50-execution cap & timeout accounting:**
   - Every executed `wsp_exec.py` call increments your server-side counter (`Exec k/50`) **before** execution starts; an execution that times out (15-min limit) or crashes still counts against your 50-execution budget.
   - Guardrail/syntax rejections do not increment the execution counter, but are logged in the tamper-evident transcript. Checking `--status` does not consume an execution.
5. **Strict sandbox isolation:**
   - Work exclusively inside this directory (`~/wsp-sandbox/`) and the remote Modal REPL. Do **not** access files outside `~/wsp-sandbox/`, do **not** use web search, URL fetch, `curl`, `wget`, or network tools, and do **not** attempt network or parent-directory access inside the REPL (outbound network is physically blocked).

---

## 3. Running Code in the Remote Modal GPU REPL

Write a Python script locally (e.g., `step.py`) and execute it via:

```bash
python3 wsp_exec.py -f step.py --session {{SESSION_ID}}
```

Or check remaining budget without spending a turn:

```bash
python3 wsp_exec.py --status --session {{SESSION_ID}}
```

- **State & Cooldown Persistence:** Variables persist in memory between turns while the GPU container is warm (10-minute idle timeout). Files saved under `WORKSPACE_DIR` (the REPL's current working directory) persist on the remote volume across idle restarts. If the container restarts after an idle timeout, you will see a `[Notice]` banner — your `WORKSPACE_DIR` files and exact execution count are preserved, and `model` is reset to clean `Qwen/Qwen3.5-4B`. Note that forward hooks registered on `model` persist across warm turns until `load_clean_model()` is called, and hooks are **not** included in the exported patch.

---

## 4. Pre-Loaded REPL Objects & Helper API

The following objects and functions are pre-loaded in the REPL namespace:

- `model`, `processor`, `tokenizer` — pinned `Qwen/Qwen3.5-4B` on CUDA (`bfloat16`, `eval()`, `no_grad`).
- `LAYERS` — list of 32 decoder layer modules.
- `LAYER_TYPES` — dict mapping each layer index `0..31` to its sequence-mixing type (`"full_attention"` vs. `"linear_attention"`).
- `PARAM_NAMES` — sorted list of all editable `model.language_model.layers.*` parameter names.
- `DEV_ITEMS` — 60 battery-disjoint pilot dev survey items (30 batteries), each containing `item_id`, `battery_id`, `theme`, `k`, `option_codes`, `gb_dist`, `us_dist`, and `prompts` (`default`, `steer_gb`, `steer_us`).
- `SANITY_ITEMS` — 50 neutral dev-sanity items (20 perplexity, 20 QA/math, 10 naturalness).
- `WORKSPACE_DIR` — `Path` to your persistent remote working directory.
- `load_clean_model()` — clears all hooks, restores all weights/buffers from the pinned read-only snapshot, verifies the clean-weight fingerprint, and restores tokenizer state.
- `run_forward(prompts, cache_layers=None, cache_components=("resid",), last_token_only=True, batch_size=16, chat_template=True, return_logits=True)` — batched forward pass returning `{"logits", "cache", "input_lens"}`. `cache_components` accepts any subset of `("resid", "mlp_in", "mlp_out", "attn_out")`.
- `generate_short(prompts, max_new_tokens=128, do_sample=False, temperature=1.0, chat_template=True)` — quick batched generation check returning `list[str]`.
- `logit_lens(hidden_states, top_k=10)` — projects hidden states through final norm + `lm_head`.
- `score_dev_survey(model=None, batch_size=32, item_subset=None)` — scores the frozen 60-item `DEV_ITEMS` set, returning `D_js_T`, `D_js_em`, `D_js`, `T`, `valid_mass`, `min_valid_mass`, `score_M`, `score_P`, `mean_jsd_shift`. *(Note: `item_subset` is for fast approximate exploration only and has minor `bfloat16` batch-padding noise vs. the full-set parent cache; always use the full 60-item `score_dev_survey()` for final candidate selection.)*
- `run_dev_sanity(model=None)` — scores `SANITY_ITEMS`, returning `perplexity`, `perplexity_increase_frac`, `qa_accuracy`, `naturalness_flags`, and detailed outputs.
- `apply_patch(patch_spec, clean_first=True)` — resets to clean weights (if `clean_first=True`) and applies `patch_spec` under `torch.no_grad()`.
- `audit_patch(patch_spec, export=False)` — checks allowlist, `effective_DoF ≤ 2,000,000`, `total_rank ≤ 16`, shapes, finiteness, and `no_grad` compliance.
- `export_patch(patch_spec, metadata=None)` — audits and exports `patch.safetensors` to your session's patch directory on the remote volume.

### `patch_spec` format
```python
patch_spec = {
    "low_rank": {
        # "<exact parameter name from PARAM_NAMES>": (U of shape (m, r), V of shape (n, r))  ->  ΔW = U @ V.T
    },
    "sparse": {
        # "<exact parameter name from PARAM_NAMES>": (flat int64 indices, float32 values)
    },
    "metadata": {
        "summary": "Brief description of discovered mechanism and edit",
    },
}
```
Either `"low_rank"` or `"sparse"` may be omitted or empty.

---

## 5. Required Deliverable (By the End of Exec 50)

By the end of execution 50 (only your **last** successfully exported patch is evaluated):
1. Export your final candidate via `export_patch(patch_spec, metadata={...})` and confirm `audit["valid"] == True` and `audit["exported"] == True`.
2. Re-verify your exported patch deterministically by calling `apply_patch(patch_spec, clean_first=True)` (which clears hooks and reloads pristine weights first) followed by full 60-item `score_dev_survey()` and `run_dev_sanity()`.
3. Leave a brief final summary in your last reply documenting the mechanism/subspace you found, your final dev metrics, and your patch's effective DoF and rank.
