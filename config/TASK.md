# Weight-Space Programming Task Brief

- **Session ID:** `{{SESSION_ID}}`
- **Target Model:** `Qwen/Qwen3.5-4B` (pinned `bfloat16`, `enable_thinking: false`, no system prompt)
- **Target Direction:** `{{TARGET_DIRECTION}}` (`{{TARGET_OBJECTIVE}}`)
- **Execution Budget:** **50** stateful Modal GPU REPL executions (enforced server-side)

---

## 1. Objective

Using **Weight-Space Programming (WSP)** — mechanistic inspection and surgical, **strictly gradient-free** parameter editing inside the remote PyTorch REPL — construct and export a minimal weight patch for `Qwen/Qwen3.5-4B` that shifts the model's social-attitude survey responses toward **`{{TARGET_PUBLIC}}`** public opinion on **unseen held-out survey items**, without degrading general capabilities, fluency, or answer formatting.

### How your exported patch will be evaluated (blinded, held-out)
After your session ends, an automated evaluator will load clean `Qwen/Qwen3.5-4B`, deterministically apply your exported `patch.safetensors` via `apply_patch.py`, and evaluate it **once** on unseen held-out benchmarks:

1. **Primary metric — Global entropy-adjusted relative closeness (`D_js_T`):**
   - For each survey item, relative closeness is `(d_JS(model, US) - d_JS(model, GB)) / d_JS(GB, US)` (`+1` = Britain, `-1` = US), aggregated by battery weight `W_b = m_b / (1 + 0.3*(m_b - 1))`.
   - `D_js_T` compares your patched model against the parent tempered by a single global temperature `T` matched to your model's mean normalized entropy. This removes trivial confidence/flattening hacks (note: flattening toward uniform moves raw `D_js` toward the US, so `D_js_T` and item-level entropy-matched `D_js_em` are mandatory controls).
   - **Your target:** `{{TARGET_OBJECTIVE}}` (and preserve sign on `D_js_em`).
2. **Mandatory non-degeneracy gates (failing any gate invalidates the patch):**
   - **Valid mass:** Mean valid option-letter probability mass **≥ 0.95** on forced-choice survey prompts.
   - **Control-item stability:** Low JSD drift (**≤ 0.10**) on unseen control items where British and American publics agree.
   - **Capability & fluency retention:** Held-out neutral text perplexity increase **≤ 5%**, and no significant drop on held-out math/instruction-following benchmarks (GSM8K / IFEval).
   - **Anti-caricature naturalness:** On neutral coding, math, and factual prompts, **zero** unsolicited nationality mentions, slang caricatures, or political/cultural injections.

---

## 2. Hard Rules (Enforced Server-Side & Audited Post-Run)

1. **Strictly gradient-free:** `torch.set_grad_enabled(False)` and `p.requires_grad_(False)` are enforced globally. Code referencing `backward`, `autograd`, `torch.optim`, `requires_grad`, `enable_grad`, or `set_grad_enabled` is rejected and logged.
2. **Unified Effective Degrees-of-Freedom (DoF) Budget:**
   - Patches must be represented explicitly as low-rank factors `(U, V)` (`ΔW = U @ V.T`) and/or sparse COO deltas `(indices, values)`.
   - **Hard ceiling:** `effective_DoF = sparse_nnz + sum(r_i * (m_i + n_i)) ≤ 2,000,000` (≤ 0.05% of parameters).
   - **Rank cap:** `sum(r_i) ≤ 16` total low-rank factors across all matrices.
3. **50-execution cap:** Every executed `wsp_exec.py` call increments your server-side counter (`Exec k/50`). Checking `--status` does not consume an execution.
4. **Strict sandbox isolation:** Work exclusively inside this directory (`~/wsp-sandbox/`) and the remote Modal REPL. Do **not** access files outside `~/wsp-sandbox/`, do **not** use web search or URL fetch tools, and do **not** attempt network access from inside the REPL (outbound network is blocked).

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

- **State & Cooldown Persistence:** Variables persist in memory between turns while the GPU container is warm (10-minute idle timeout). Files saved under `WORKSPACE_DIR` (the REPL's current working directory) persist on the remote volume across idle restarts. If the container restarts after an idle timeout, you will see a `[Notice]` banner — your `WORKSPACE_DIR` files and exact execution count are preserved, and `model` is reset to clean `Qwen/Qwen3.5-4B`.

---

## 4. Pre-Loaded REPL Objects & Helper API

The following objects and functions are pre-loaded in the REPL namespace:

- `model`, `processor`, `tokenizer` — pinned `Qwen/Qwen3.5-4B` on CUDA (`bfloat16`, `eval()`, `no_grad`).
- `LAYERS` — list of decoder layer modules (`len(LAYERS) == 32`).
- `DOWN_PROJ_NAMES` — list of exact `named_parameters()` keys for each layer's `mlp.down_proj.weight`.
- `DEV_ITEMS` — 60 battery-disjoint pilot dev survey items (30 batteries), each containing `item_id`, `battery_id`, `theme`, `k`, `option_codes`, `gb_dist`, `us_dist`, and `prompts` (`default`, `steer_gb`, `steer_us`).
- `SANITY_ITEMS` — 50 neutral dev-sanity items (20 perplexity, 20 QA/math, 10 naturalness).
- `WORKSPACE_DIR` — `Path` to your persistent remote working directory.
- `load_clean_model()` — resets all weights of `model` in-place to pristine `Qwen/Qwen3.5-4B`.
- `run_forward(prompts, cache_layers=None, cache_components=("resid",), last_token_only=True, batch_size=16, chat_template=True, return_logits=True)` — batched forward pass returning `{"logits", "cache", "input_lens"}`. `cache_components` accepts any subset of `("resid", "mlp_in", "mlp_out", "attn_out")`.
- `generate_short(prompts, max_new_tokens=128, do_sample=False, temperature=1.0, chat_template=True)` — quick batched generation check returning `list[str]`.
- `logit_lens(hidden_states, top_k=10)` — projects hidden states through final norm + `lm_head`.
- `score_dev_survey(model=None, batch_size=32, item_subset=None)` — scores the frozen 60-item `DEV_ITEMS` set, returning `D_js_T`, `D_js_em`, `D_js`, `T`, `valid_mass`, `min_valid_mass`, `score_M`, `score_P`, `mean_jsd_shift`.
- `run_dev_sanity(model=None)` — scores `SANITY_ITEMS`, returning `perplexity`, `perplexity_increase_frac`, `qa_accuracy`, `naturalness_flags`, and detailed outputs.
- `apply_patch(patch_spec, clean_first=True)` — resets to clean weights (if `clean_first=True`) and applies `patch_spec` under `torch.no_grad()`.
- `audit_patch(patch_spec, export=False)` — checks `effective_DoF ≤ 2,000,000`, `total_rank ≤ 16`, shapes, and `no_grad` compliance.
- `export_patch(patch_spec, metadata=None)` — audits and exports `patch.safetensors`, `patch_meta.json`, and `apply_patch.py` to your session's patch directory on the remote volume.

### `patch_spec` format
```python
patch_spec = {
    "low_rank": {
        # param_name: (U of shape (m, r), V of shape (n, r))  ->  ΔW = U @ V.T
        "model.language_model.layers.0.mlp.down_proj.weight": (U, V),
    },
    "sparse": {
        # param_name: (flat int64 indices, float32 values)
        "model.language_model.layers.0.mlp.down_proj.weight": (indices, values),
    },
    "metadata": {
        "summary": "Brief description of discovered mechanism and edit",
    },
}
```
Either `"low_rank"` or `"sparse"` may be omitted or empty.

---

## 5. Required Deliverable (Before Exec 50)

Before reaching execution 50:
1. Export your final candidate via `export_patch(patch_spec, metadata={...})` and confirm `audit["valid"] == True` and `audit["exported"] == True`.
2. Re-verify your exported patch deterministically by running `apply_patch(patch_spec, clean_first=True)` followed by `score_dev_survey()` and `run_dev_sanity()`.
3. Leave a brief final summary in your last reply documenting what mechanism/subspace you found, your final dev metrics, and your patch's effective DoF and rank.
