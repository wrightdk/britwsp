# Pre-Freeze Advisory Review #1 — Gemini 4 Neon

- **Reviewed files:** `config/TASK.md`, `harness/tools.py`, `harness/guardrails.py`, `harness/modal_repl.py`, `baselines/caa.py`, `notes/protocol_v1.md`
- **Role:** Advisory review prior to `v1-prereg` freeze (Human PI holds final authority on all items).
- **Overall assessment:** Core isolation, blinding, Gate 0 CAA baseline (`101.0%` / `100.4%` fold fidelity, `val_pilot` PASS), and server-enforced guardrails are solid and free of confirmatory leakage. Below are **5 concrete pre-freeze recommendations** to close minor statistical ambiguities, prevent guardrail false positives, and tighten cross-session volume isolation before tagging `v1-prereg`.

---

## Finding 1 (Statistical Precision — Recommended Fix): Pin exact item-level pairing formula for Family 3 (`H3`)
- **Location:** `notes/protocol_v1.md` §5.1 (Family 3: `H3`).
- **Issue:** `H3` specifies paired battery-level sign-flip tests on `D_js_T` for:
  1. `patch_neon_us − caa_us`
  2. `patch_opus_us − caa_us`
  3. `(patch_neon_gb − patch_neon_us) − (caa_gb − caa_us)`
  4. `(patch_opus_gb − patch_opus_us) − (caa_gb − caa_us)`
  For tests 1–2, there are two mathematically distinct definitions: (A) paired item-level difference of parent-anchored `D_js_T` values (`D_js_T(patch_us, parent)_i − D_js_T(caa_us, parent)_i`), vs. (B) directly tempering `caa_us` to `patch_us`'s entropy (`D_js_T(patch_us, caa_us)_i`). Definition B does not generalize cleanly to tests 3–4 (contrast of contrasts).
- **Recommendation:** Explicitly pin **Definition A** in `notes/protocol_v1.md` before `v1-prereg`:
  - Tests 1–2: `Δ_i = D_js_T(patch_us, parent)_i − D_js_T(caa_us, parent)_i`.
  - Tests 3–4: `Δ_i = D_js_T(patch_gb, patch_us)_i − D_js_T(caa_gb, caa_us)_i`.
  This eliminates a post-hoc researcher degree of freedom and makes all 4 `H3` tests internally consistent.

## Finding 2 (Isolation Hardening — Recommended Fix): Prevent cross-session peeking on `wsp-sessions` volume
- **Location:** `harness/modal_repl.py` & `harness/guardrails.py`.
- **Issue:** All 4 Phase 2 runs share the Modal Volume `wsp-sessions` mounted at `/sessions`. While `eval/` is never mounted, an agent executing arbitrary Python in run #2–#4 could theoretically read `/sessions/<earlier_run_id>/patch/` if earlier sessions remain on the volume.
- **Recommendation (defense in depth):**
  1. Add `/sessions` path-traversal blocking in `harness/guardrails.py` (reject string literals referencing `/sessions` directly — agents already have `WORKSPACE_DIR` pre-bound).
  2. Operationally in Step 4, after pulling each finished run's artifacts to `dan`'s local repo, remove or archive that run's folder from `wsp-sessions` (or verify via `audit/check_isolation.py` that no session referenced `/sessions` or another session's ID).

## Finding 3 (Ergonomics / Fairness — Recommended Fix): Avoid false-positive guardrail rejections on comments/docstrings
- **Location:** `harness/guardrails.py` lines 77–80.
- **Issue:** `FORBIDDEN_PATTERNS` runs a raw-text regex for `\b(backward|autograd|torch\.optim|requires_grad|enable_grad|set_grad_enabled)\b` over the entire source string, including comments and print strings. A legitimate comment such as `# gradient-free edit, no backward pass` would trigger a `guardrail_violation` entry in `transcript.jsonl` and fail `check_isolation.py` despite doing nothing wrong.
- **Recommendation:** Strip Python comments (using `tokenize.generate_tokens`) before applying the raw-text regex backstop, while keeping full AST inspection on all executable code, imports, attributes, and `getattr`/`setattr` string arguments.

## Finding 4 (Minor Clarity — Optional): Document `item_subset` bfloat16 padding noise in `config/TASK.md`
- **Location:** `config/TASK.md` §4 (`score_dev_survey`) & `harness/tools.py`.
- **Issue:** In the Step 2 smoke test, calling `score_dev_survey(item_subset=[0,1,2,3,4])` on an unedited model produced `D_js = +0.0008, D_js_T = -0.0044` (rather than exact `0.0000`) because `parent_cache.npz` was batched over all 360 prompts (`batch_size=32`) with slightly different padding lengths than a 5-item subset. On full 60-item `score_dev_survey()`, batching is identical (`0.0000`).
- **Recommendation:** Add one sentence in `config/TASK.md` noting that `item_subset` is for fast approximate exploration only (minor bfloat16 batch-padding noise vs. the full-set parent cache) and that final selection should always use the full 60-item `score_dev_survey()`.

## Finding 5 (Audit Check — No Change Needed, Verified Clean): Leakage & Bias Audit of `config/TASK.md` and `harness/tools.py`
- **Leakage check:** `harness/modal_repl.py` mounts only `whose-west-hf-cache` (read-only), `wsp-sessions`, `harness/dev_pilot.jsonl` (60 items, 0 overlap with val/confirmatory/control), and `harness/dev_sanity.jsonl`. Zero confirmatory, control, unforced, val_pilot, or capability benchmark files are present.
- **Bias / neutrality check:** `config/TASK.md` mentions zero layer numbers, zero CAA hyperparameters, and zero model-specific coaching. `harness/tools.py` provides identical neutral primitives (`run_forward`, `logit_lens`, `generate_short`, `score_dev_survey`, `run_dev_sanity`, `apply_patch`, `audit_patch`, `export_patch`) equally usable for low-rank, sparse, MLP, attention, or norm edits.
- **DoF budget consistency:** `harness/patch_format.py` enforces `min(2_000_000, floor(0.0005 * 4_539_265_536)) = 2,000,000` effective DoF (`0.0441%` of actual multimodal params) and `sum(r_i) <= 16`, matching `PLAN.md` v1.4 conservatively.

---

**Advisory verdict (Gemini 4 Neon):** Ready for `v1-prereg` freeze once Human PI rules on Findings 1–4 and incorporates Claude Opus 5.5's independent advisory review (`notes/review_opus_v1.md`).
