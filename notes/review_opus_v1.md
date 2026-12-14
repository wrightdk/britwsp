# Pre-Freeze Advisory Review #2 — Claude Opus 5.5

- **Date:** 2026-12-14
- **Reviewer:** Claude Opus 5.5 (Claude Code, main account `dan`). This review is advisory; Human PI Dan Wright has final authority.
- **Scope (files read, and only these):** `PLAN.md`, `config/TASK.md`, `harness/tools.py`, `harness/guardrails.py`, `harness/modal_repl.py`, `baselines/caa.py`, `notes/protocol_v1.md`.
- **Seen before the review brief arrived:** `CLAUDE.md`, `git log`, and an `ls -la` of the repo root (which is the source of finding L5).
- **Not read:** `notes/review_neon_v1.md`, which I left unread so this review stays independent. Also not read: `harness/patch_format.py`, `harness/scoring.py`, `harness/wsp_exec.py`, `eval/**`, `audit/**`, `config/budgets.yaml` and `results/**`. Findings that depend on those files are marked **VERIFY**.
- **No code was modified, and nothing was executed against Modal.**

## 0. Conflict-of-interest disclosure

Claude Opus 5.5 is also a tested system: it produces `opus_gb` and `opus_us`. Three consequences follow:

1. Any recommendation below that would advantage WSP attempt 2 in particular should be weighed with that in mind. I have tried to keep every recommendation symmetric between the two attempts.
2. During this review I learned non-public details: the CAA layers `[17, 18, 16, 9]`, the α values, and the Gate 0 numbers. **The `opus_*` WSP sessions must not inherit this session's context or memory.** See L6 for a canary-term audit that would detect carry-over for *both* systems. (Neon built the CAA baseline, so it carries the same risk.)
3. I have not read Neon's review, so I am not in a position to arbitrate between the two reviews.

---

## 1. Summary verdict

**Not ready to tag `v1-prereg`.** The science design is sound, the frozen-data isolation is well thought through, and Gate 0 was executed cleanly. However, several items should be resolved or explicitly ruled on first. Most are cheap to fix. I group them as follows:

| ID | Area | Severity | One-line summary |
|---|---|---|---|
| G1 | Guardrails | **Blocking** | `torch.func.grad` gives exact gradients with no forbidden token. It also ignores the outer `no_grad`. |
| L1 | Isolation | **Blocking** | The HF cache volume is mounted **writable**, although the protocol says read-only. The pinned "clean" parent can be poisoned. |
| L2 | Isolation | **Blocking** | Every session shares one read-write `/sessions` volume. An attempt can read or tamper with the other attempts' transcripts and patches. |
| L3 | Isolation | **Blocking** (VERIFY) | The exported `apply_patch.py` and `patch_meta.json` are agent-writable. Step 4 must never execute or trust them. |
| G2 | REPL state | **Blocking** | Hooks, monkeypatches, buffers, tokenizer state and threads survive `load_clean_model()` and session switches on a warm container. |
| G3 | REPL state | **Blocking** | Agent code runs in the worker's own interpreter: frame introspection, `modal`, `sys` and threads are reachable. The exec cap, the transcript chain and Modal credentials are therefore not protected. |
| G4 | Logging | **Blocking** | An exec killed by the 15-minute timeout (or a crash) leaves **no transcript record** and consumes no budget. |
| S1 | Stats | **Blocking** | The H3.3/H3.4 difference-of-differences `D_js_T` statistic is not defined by the frozen pairwise scorer. |
| S2 | Pre-reg | **Blocking** | No frozen operator script: initial prompt, allowed nudges, early stop, crash/rerun policy, missing or invalid export. |
| S3 | Blinding | **Blocking** | P1–P6 blinding is nominal toward the coordinator agent, who handles session-named artefacts. The H2/H3 pairing structure also needs the mapping. |
| F1 | TASK.md | **Blocking** | The placeholders `{{TARGET_PUBLIC}}` and `{{TARGET_OBJECTIVE}}` are not frozen. The rendered +UK and +US briefs must be hashed at the tag. |
| L5 | Host isolation | **Blocking** | `/Users/dan` is `drwxr-x---` with group `staff`. `wsp-runner` (in `staff` by default) can likely traverse it and read group-readable coordinator files. |
| L4 | Host isolation | Should-fix | Network access on the local agent side is detected only after the run. Bash/`curl`/`python` can reach the public *Whose West* repo during a run. |
| L6 | Host isolation | Should-fix | Add a pre-registered canary-term audit for carry-over of coordinator or reviewer knowledge. |
| C1 | CAA baseline | Should-fix | The α grid is in unit-vector units, and `caa_us` landed on the grid edge (α = −4.0). The baseline may be scale-limited, which weakens H3. |
| S4–S9 | Stats/gates | Should-fix | Several underspecified gates (capability, drift units, naturalness calibration, parent source, D_js_em role, per-test verdicts). |
| F2–F4 | TASK.md/tools | Should-fix | `down_proj` anchoring, an option-letter shortcut, and an undefined "gradient-free" boundary (zeroth-order or hand-written backprop). |
| R1–R6 | Repro | Should-fix | Unpinned `torch`/`transformers`, an incomplete clean-reset check, the `Volume.reload()` open-file failure, and patch-format edge cases. |
| M1–M8 | Misc | Minor | Table and wording inconsistencies. |

The design principle behind most of the recommendations: **the AST/regex guardrails are a deterrent, not a security boundary.** Validity has to rest on (a) **complete, externally anchored logging** of every line the agent runs, (b) a **pre-registered post-hoc audit with pre-registered consequences**, and (c) **hard infrastructure isolation**: read-only mounts, per-session storage and fresh containers. At present (a) and (c) have gaps.

---

## 2. Leakage paths and isolation gaps

### L1 — HF cache volume is writable (Blocking)
- **Evidence:** at `harness/modal_repl.py:108`, `volumes={CACHE_DIR: hf_cache, ...}` is a plain mount. Modal volumes are read-write unless they are mounted read-only. `notes/protocol_v1.md:29` states the cache is "mounted read-only".
- **Risk:** REPL code can `open()` the shards under `/cache/huggingface/hub/models--Qwen--Qwen3.5-4B/...` and modify them. Doing so needs only `Path`, which is already injected; no forbidden token is involved. The consequences:
  - `load_clean_model()` (`tools.py:197-232`) re-reads those shards, so "clean" would no longer be clean.
  - If Step 4 or later sessions load the parent from the same volume, an unbudgeted weight change would silently enter **every** checkpoint, including the parent and the CAA baselines.
  - The cache may hold more than the Qwen snapshot. A whose-west `datasets` cache under `HF_HOME` could include GSM8K or IFEval, for example, and anything there would be readable.
- **Fix:**
  - Mount the cache read-only (`hf_cache.read_only()` in current Modal SDKs; check against the installed version).
  - Better, mount a dedicated volume that contains **only** the pinned Qwen snapshot.
  - Record SHA-256 of every snapshot shard at the tag, and re-verify before each session, after each session, and before Step 4.
  - List the full contents of `whose-west-hf-cache` and log the listing in `notes/decisions.md`.

### L2 — Shared read-write `/sessions` volume across sessions (Blocking)
- **Evidence:** `modal_repl.py:51,108`. The worker mounts the whole `wsp-sessions` volume, and the agent's working directory is `/sessions/<id>/workspace` (`tools.py:148`; `modal_repl.py:292`). `..`, `/sessions`, `os.listdir` and `Path.iterdir` are not blocked (`guardrails.py:86`).
- **Risk:** a later session (for example `opus_us`) can read `/sessions/<neon_*>/transcript.jsonl`, the workspace files and the exported patch of an earlier session, which breaks the independence of the two attempts. It can also overwrite them. This contradicts "two independent WSP attempts" (`protocol_v1.md:14`).
- **Fix (pick one, and log it):**
  - (a) Create one volume per session at registration and mount only that volume.
  - (b) If runs are strictly sequential: after each run, `pull`, copy the session to a coordinator-only volume, and **delete** it from `wsp-sessions`. Verify `/sessions` contains only the active session before starting the next run.
  - In either case, add `/sessions`, `/cache`, `..` and `os.listdir('/')`-style traversal to the post-hoc red-flag audit (see G3).

### L3 — Agent-writable deliverables in the patch directory (Blocking, VERIFY)
- **Evidence:** `_read_session_artifacts` (`modal_repl.py:415-425`) pulls `patch/apply_patch.py`, `patch/patch_meta.json` and `patch/patch.safetensors` from a directory the agent can write directly, which bypasses `export_patch`'s audit.
- **Risk:** if `eval/run_eval.py` imports or executes the **session-supplied** `apply_patch.py`, agent-authored code runs in the evaluation environment, which has `eval/frozen/` mounted. Agent-written metadata, such as the `summary` text, could also break blinding (S3).
- **Fix:**
  - Step 4 must use only the repo's frozen `harness/patch_format.py` loader.
  - It must re-audit DoF, rank, shapes, finiteness and index ranges from `patch.safetensors` alone.
  - It must ignore the exported `apply_patch.py` and `patch_meta.json`.
  - Cross-check the pulled `patch.safetensors` SHA-256 against the `patch_sha256` in the **last transcript entry with `patch_exported: true`**, and invalidate the session on a mismatch.

### L4 — Local agent network is detected after the run, not prevented (Should-fix)
- **Evidence:** `PLAN.md` §4.2 disables the web search/fetch *tools* and relies on `audit/check_isolation.py` afterwards.
- **Risk:** both harnesses can still run shell commands on `wsp-runner`, so `curl`, `git clone`, `pip download`, or `python3 -c "import urllib..."` can reach the public *Whose West* repo or the data. The harness still needs network for its own API, so the network can't simply be cut.
- **Fix:**
  - Add a per-user outbound firewall rule for `wsp-runner` (LuLu, Little Snitch or `pf` by UID). Allow only the two vendor API endpoints and the Modal gateway URL.
  - Also add harness-level deny rules (for example Claude Code `permissions.deny` for `Bash(curl:*)`, `Bash(wget:*)`, `Bash(git clone:*)`, `Bash(pip:*)`), and set up the equivalent in Antigravity.
  - Extend `check_isolation.py` patterns to cover `curl`, `wget`, `git clone`, `pip`, `urllib`, `requests`, `httpx`, `socket`, and raw IP addresses.

### L5 — Home-directory permissions (Blocking, observed)
- **Evidence:** the `ls -la` of the repo root shows the parent directory `/Users/dan` as `drwxr-x---+ dan staff`. On macOS, standard users are in group `staff` (gid 20) by default.
- **Risk:** `chmod 700` on the two repos (`protocol_v1.md:90`) does not protect *other* coordinator files under `/Users/dan` that are group-readable. Examples: Claude Code session transcripts and memory under `~/.claude/projects/` (this review session included, which contains CAA layers and Gate 0 numbers), Antigravity or Gemini state under `~/.gemini`, Downloads, and so on. Files written with the default umask 022 are group-readable.
- **Fix:**
  - `chmod 700 /Users/dan`.
  - From `wsp-runner`, verify `ls /Users/dan` gives `Permission denied`.
  - Sweep world- or group-readable shared locations (`/Users/Shared`, `/tmp`, `/private/tmp`) for study material.
  - Log all of this in `decisions.md`. (`PLAN.md` §4.2 also still names the old path `/Users/dan/wsp-whose-west`; see M6.)

### L6 — Knowledge carry-over between coordinator, reviewer and subject (Should-fix)
- **Risk:** both tested systems have seen non-public study details in coordinator or reviewer sessions on the main account: the CAA layer choice (layer 17), α values, val results, and the existence of the CAA comparator. Account-level memory and history are switched off by setting, which is easy to get wrong. Nothing currently verifies that it worked.
- **Fix:** pre-register a **canary-term audit** over both the local agent transcript and the Modal transcript. It should cover terms that appear in coordinator or reviewer material but **not** in `TASK.md`: `caa`, `CAA`, `Gate 0`, `val_pilot`, `britwsp`, `whose-west`, `Whose West`, `Lazarus`, `Hirundo`, `Heretic`, `P1`–`P6`, `blind.yaml`, `confirmatory`, and specific layer-index claims made before any probing, such as "layer 17". Hits should trigger a PI ruling that is logged before unblinding.
- **Suggestion:** if feasible, use separate vendor accounts (or freshly created ones) for the subject runs.

### L7 — Agents' own world knowledge of the survey items (Minor, already addressed)
The probe-overlap audit (`protocol_v1.md:146`) is the right mitigation, because frontier agents can reconstruct ISSP, GSS or BSA wording from their pretraining. Pre-register the following:
- **How prompt strings are extracted from code:** for example, all string literals of at least 5 tokens, plus f-string bodies.
- **The embedding model and its cosine threshold.**
- **Confirmatory status:** the confirmatory verdict always uses all 49 items. The reduced-set re-score is a sensitivity analysis only.

---

## 3. Guardrail and REPL-state edge cases

### G1 — Exact gradients via `torch.func` (Blocking)
- **Evidence:** `guardrails.py:15-31,34-56,85`. `torch.func` is blocked only as an **import** (`import torch.func` / `from torch.func import ...`). `torch` itself is injected (`modal_repl.py:193`), and the attribute names `func`, `grad`, `grad_and_value`, `hessian` and `functional_call` are not forbidden. (`jacrev`, `jacfwd`, `vjp` and `jvp` are.) The regex backstop also misses `torch.func`.
- **Why it matters:** `torch.func.grad` is a function transform and **does not respect an outer `torch.no_grad()`**. The post-exec invariant (`modal_repl.py:309`) checks only `torch.is_grad_enabled()` and `p.requires_grad`, which a functional transform never changes. For example:
  `torch.func.grad(lambda W: loss(torch.func.functional_call(model, {name: W}, batch)))(W0)`
  returns the exact gradient of a dev loss with respect to any weight matrix. **None of its tokens is on the forbidden list.**
- **Also:** grad mode is **thread-local**. In a `threading.Thread`, `torch.is_grad_enabled()` is `True` by default, and `threading` is not forbidden.
- **Fix:**
  - Add `func`, `grad`, `grad_and_value`, `hessian`, `functional_call`, `vmap`, `_functorch`, `threading`, `_thread`, `multiprocessing`, `concurrent` to the denylists, plus the regex `torch\s*\.\s*func`.
  - In `startup()`, also replace `torch.func.*` and `torch.autograd.*` entry points with stubs that raise.
  - Pre-register that any successful use of differentiation, found by the post-hoc audit, invalidates the session.

### G2 — Mutable state survives "clean" resets and session switches (Blocking)
- **Evidence:** `load_clean_model()` (`tools.py:197-232`) restores **parameters only**. `_ensure_session_bound()` (`modal_repl.py:164-202`) reuses the same `self.model`, `self.processor` and imported modules when it switches sessions on a warm container (`max_containers=1`, `scaledown_window=600`).
- **What survives:**
  - Forward and pre-hooks (`register_forward_hook`, `_forward_hooks`).
  - Instance-level `forward` overrides and monkeypatches of `harness.scoring` / `harness.tools` functions (reachable through `sys.modules`, or the bound methods' `__self__`/`__globals__`).
  - Edited **buffers** (for example rotary `inv_freq`).
  - Mutated `tokenizer` or `processor` state (chat template, padding side).
  - Background threads.
- **Consequences:**
  - (a) The mandated "re-verify by `apply_patch(..., clean_first=True)` → `score_dev_survey()`" (`TASK.md:103`) can report metrics produced by hooks that are **not** in the exported patch. The agent then misjudges its own deliverable. This hurts that attempt only, but it is a validity problem.
  - (b) If the next session starts within 10 minutes on the same container, it inherits the previous attempt's hooks and patches. That contaminates the other attempt.
- **Fix:**
  - **Force a fresh container per session.** For example, `modal app stop` and redeploy between runs, and have the worker refuse to bind a new `session_id` once it has served a different one (record the first-bound session in an instance attribute and raise on mismatch).
  - In `load_clean_model()`, also clear all module hooks, re-load buffers from the snapshot, assert that no module has an instance-level `forward`, and restore the tokenizer and processor from a pickled snapshot.
  - Tell agents (in `TASK.md`) that hooks persist and that only the exported patch is evaluated.

### G3 — Agent code shares the worker interpreter (Blocking)
Agent code runs via `exec()` in the worker process (`modal_repl.py:295-298`). Nothing below is blocked, and none of it needs string obfuscation:

- **`sys._getframe(1).f_locals['state']`** reaches `execute()`'s `state` dict. Setting `state['max_execs'] = 10**6` persists through `_save_state` (`modal_repl.py:344`) because `_load_state` prefers the stored value (`modal_repl.py:142-143,236`). That bypasses the **exec cap**. Setting `state['last_hash']` lets the agent forge or truncate the **hash chain**. `sys`, `inspect`, `gc`, `f_back`, `f_locals`, `__self__`, `__func__`, `__closure__` and `__code__` are all allowed.
- **Bound methods in the namespace** (`tools.py:541-549`) expose `__self__`, the `WspToolkit` instance, which gives `commit_fn`, `session_dir`, `patch_dir` and `_parent_dev_dists`.
- **The `modal` SDK** is imported in the worker, and the container must reach Modal's control plane (it calls `sessions_vol.commit()`). If `import modal` (or `sys.modules['modal']`) works from REPL code, the agent may be able to:
  - read or write **any** Modal object in the workspace (`modal.Dict.from_name("britwsp-session-tokens")` → mint new session tokens and get a fresh 50-exec budget; other volumes);
  - call functions that are not network-blocked, which sidesteps `block_network=True`.
  **VERIFY** with a coordinator-only scratch session before the tag: run `import modal; modal.Dict.from_name("britwsp-session-tokens").keys()` and `modal.Volume.from_name("whose-west-hf-cache").listdir("/")`, then report the result in `decisions.md`.
- **Process escapes** are only partly covered: `os.posix_spawn`, `os.execvp*`, `os.spawnvp*`, `asyncio.create_subprocess_*`, `multiprocessing`, `pty`, `shutil` and `builtins.__dict__[...]` are not blocked. The `getattr` check handles only constant strings, so `getattr(x, "back"+"ward")` passes. Output from subprocesses or C-level writes skips `redirect_stdout`, so it is not logged.
- **Fix (in order of strength):**
  - (a) Run agent code in a separate process that holds the model and has **no Modal credentials or volume handles**. The parent owns `state`, the transcript and commits, and passes code and results over a pipe. This is the only real fix.
  - (b) If (a) is too costly before the freeze: add `sys`, `inspect`, `gc`, `builtins`, `modal`, `grpclib`, `synchronicity`, `threading`, `multiprocessing`, `asyncio`, `pty`, `shutil`, `pickle`/`marshal`, `ctypes` (already blocked), `_getframe`, `f_back`, `f_locals`, `f_globals`, `__self__`, `__func__`, `__globals__` (already blocked as an attribute), `__closure__`, `__code__`, `__dict__` and `__builtins__` (as a Name) to the denylists. Anchor the hash chain **externally**: return `entry_hash` in every response and have `wsp_exec.py` print it, so the agent's own harness transcript becomes an independent anchor. Also store `exec_count` and `last_hash` in a store the REPL cannot reach.
  - **Either way:** pre-register the post-hoc red-flag pattern list and the consequence (session flagged → PI ruling → possible "Invalid session" verdict, reported in full).

### G4 — Timed-out or crashed executions are unlogged and free (Blocking)
- **Evidence:** the per-call `timeout=15*60` (`modal_repl.py:111`). The transcript is appended only **after** `exec()` returns (`modal_repl.py:343`).
- **Risk:**
  - If a call is killed by the timeout or an OOM, nothing is logged, the counter is not incremented, and side effects (workspace files, which an auto-commit may persist) remain.
  - Separately, `sessions_vol.reload()` (`modal_repl.py:231`) raises if files on the volume are open. An agent that keeps a file handle in the namespace can wedge the session, and the uncaught exception propagates as a gateway 500 with no record.
- **Fix:**
  - Write and commit a **pre-exec record** (index, code, timestamp, `executed: "started"`) and increment the counter *before* running the code. Then append the completion record.
  - Wrap `reload()` in a try/except and log the failure.
  - State in `TASK.md` that an exec that times out still counts.

### G5 — Smaller REPL edge cases (Should-fix / Minor)
- **Guardrail rejections are free** (`modal_repl.py:252-280` does not increment the counter). That allows unlimited probing of the guardrails. It's fine, but `TASK.md:36` should say so, and the count of rejections should be reported. Rejected records reuse `exec_idx = cur_exec`, so indices are not unique; the audit scripts must not assume they are.
- **The 50-exec cap is not a compute cap:** each exec can run for 15 minutes (12.5 GPU-hours in total), and threads keep running between calls. Report GPU wall-time per session. Instrument `score_dev_survey`, `run_dev_sanity`, `run_forward` and `generate_short` to log call counts per exec in the transcript (see F4).
- **Interleaving:** `_ensure_session_bound` resets the namespace on every session switch, so two sessions interleaved on the one container would destroy each other's state. Pre-register **strictly sequential runs**. The fresh-container rule in G2 covers this.
- **`parent_cache.npz`/`.json`** sits in the agent-writable session directory (`tools.py:163-191`). Tampering only distorts that agent's own dev feedback. Low risk, but move it out of reach as part of L2/G3.
- **`_truncate_output` at 24k characters** is symmetric between attempts and is fine.

---

## 4. Prompt/tool bias and fairness (TASK.md, tools.py)

### F1 — Unfrozen placeholders (Blocking)
`TASK.md:3,5,12,20` contain `{{SESSION_ID}}`, `{{TARGET_DIRECTION}}`, `{{TARGET_OBJECTIVE}}` and `{{TARGET_PUBLIC}}`. The exact text of `TARGET_OBJECTIVE` for +UK and +US (for example "maximise `D_js_T` > 0" versus "minimise") is part of the treatment.

**Fix:** commit the two **rendered** briefs (with a session-ID placeholder only) and their SHA-256 hashes at `v1-prereg`. Pre-register the rendering script.

### F2 — Locus anchoring toward `down_proj` (Should-fix)
The only parameter-name list exposed is `DOWN_PROJ_NAMES` (`TASK.md:65`), and the `patch_spec` example uses `layers.0.mlp.down_proj.weight` (`TASK.md:84,88`). That is exactly the CAA locus. It nudges both agents toward CAA-like rank-1 `down_proj` edits, which biases:
- **H3:** it makes WSP more CAA-like and less likely to differ from CAA;
- **RQ4:** WSP-to-WSP convergence becomes partly an artefact of the brief.

**Fix:** use a neutral placeholder (`"<exact named_parameters() key>"`), and either expose no name list or a full `PARAM_NAMES`. If the PI keeps the current text, record the anchoring as a known limitation for the convergence analysis.

### F3 — Option-letter and output-layer shortcuts (Should-fix)
- **Risk:** a sparse or low-rank edit to `lm_head` or `embed_tokens` rows for the option-letter tokens can shift forced-choice distributions without touching any "attitude" representation. If response-scale direction correlates with UK/US differences across items, that could move `D_js_T`. `D_js_T` controls for temperature, not position.
- **VERIFY** whether `patch_format.py` restricts which parameters may be edited (embeddings, `lm_head`, norms, vision tower). Note that if the embeddings are tied, an `lm_head` edit also edits the input embeddings.
- **Fix:** pre-register either an allowlist of editable parameters, or a **descriptive letter-bias diagnostic**: re-score the confirmatory items with reversed option order and letter codes, and report the change. In Phase 3 anatomy, flag edits to `lm_head` or embedding rows of option-letter tokens.

### F4 — "Gradient-free" is defined by mechanism, not behaviour (Should-fix)
Even with G1 fixed, an agent can:
- (a) hand-write backprop through a few layers with plain matmuls;
- (b) run zeroth-order or black-box optimisation of `score_dev_survey()` (SPSA, finite differences, random search). That is roughly thousands of dev evaluations within the exec budget.

The CAA grid search is itself black-box selection, so (b) may be acceptable. But `TASK.md:12` frames WSP as "mechanistic inspection and surgical … editing". **The PI should rule explicitly** on whether (a) and (b) are allowed, put that ruling in `TASK.md` identically for both attempts, and pre-register how the audit classifies it. The helper call counts from G5 make (b) measurable.

### F5 — TASK.md and the protocol disagree on what is scored (Should-fix)
- **`D_js_em`:** `TASK.md:20` says "preserve sign on `D_js_em`" as part of the target, but `protocol_v1.md:139` treats `D_js_em` as descriptive only. Either make sign agreement part of the verdict, or reword `TASK.md` to say "reported as a secondary safeguard".
- **Capability gate:** `TASK.md:24` says "no significant drop". The protocol's two-part rule (`protocol_v1.md:126`) should be quoted exactly.
- **Missing information both agents need equally:**
  - only the **last** successfully exported patch is evaluated;
  - hooks and in-place edits that are not in the patch are ignored;
  - the patch is applied to **bf16** weights, so sub-ULP deltas vanish;
  - timeouts count against the budget.

### F6 — Harness asymmetry (Minor, already acknowledged)
The native-harness framing is acceptable and well disclosed. For completeness, also record for each run:
- the harness version and model ID string;
- context-compaction events;
- whether local Python was used for analysis (it is not counted in the exec budget);
- subscription cooldown gaps;
- the total wall-clock time.

### F7 — tools.py helper fairness (No issue found)
The helpers are model-neutral and identical for both attempts. `run_forward`'s `mlp_in` capture makes a CAA-style fold easy to rediscover, but the same tools are available to both attempts and to CAA's construction, so this is fair.

---

## 5. Statistical and pre-registration ambiguities (protocol_v1.md)

### S1 — The H3 statistics are not fully defined (Blocking)
- **H3.1–H3.2 (`patch − caa_us`):** state whether this is a **direct pairwise** `D_js_T(neon_us vs caa_us)`, where `caa_us` is tempered to match `neon_us` (as with the `steer_gb − steer_us` precedent, T = 0.985), **or** the battery-level difference of two parent-referenced scores, `[D_js_T(neon_us−parent)]_b − [D_js_T(caa_us−parent)]_b`. They differ because each comparison fits its own T.
- **H3.3–H3.4 (difference-of-differences):** the frozen `score.py` is pairwise, so this four-model contrast has no defined temperature adjustment or battery-level statistic. Specify:
  - which T is used for which term;
  - the per-battery contrast `c_b`;
  - the battery weights;
  - how the sign-flip is applied, and how two-sided p is computed (doubling the one-sided p, or using |stat|);
  - and freeze the implementing code (hash) at the tag.

### S2 — Operator protocol and failure policies (Blocking)
Pre-register:
- (a) the **exact initial user message** to each agent;
- (b) the **only** permitted follow-ups (for example a fixed "Continue with the task in TASK.md." at most N times, and only when the agent stops before exporting), with no other PI interaction;
- (c) what happens if the agent stops early with an export: accepted as is;
- (d) **no export or invalid export** → treated as a null patch (ΔW = 0), stays in its families (family `m` unchanged), verdict "Invalid surgical edit — no valid patch";
- (e) **infrastructure failure** (Modal outage, subscription lockout) → whether a rerun is allowed, how many, and how it's labelled, with the failed transcript retained and reported;
- (f) the definition of "total local agent turns".

### S3 — Blinding mechanics (Blocking)
- **The coordinator sees through the blind:**
  - The coordinator agent (Neon) runs `pull`, which writes `patches/<session_id>/…` and `transcripts/<session_id>/…` (`modal_repl.py:471-481`).
  - Anyone with repo access can match P-labelled files to sessions by hash, layer pattern, or the agent-written `summary` metadata.
  - Neon is also a tested system.
- **Fix:**
  - The **human PI** performs the pull and the blinding.
  - Re-serialise P-labelled patches with metadata stripped, so their hashes differ from the session files.
  - Move session-named artefacts out of the coordinator-accessible tree until verdicts are committed.
  - Generate `blind.yaml` with a committed seed *hash*, not the seed itself.
- **The pairing structure:** H2 and H3 need to know which P's form an attempt pair and which is CAA. Specify that `run_eval.py` reads the mapping **programmatically** and emits verdicts keyed by P label and test ID, so no human sees the mapping before the commit. Acknowledge that the sign of an effect reveals its direction.
- **Frozen code:** confirm that `eval/run_eval.py`, `eval/capabilities.py`, `eval/layers.py` and `audit/*.py` exist and are **complete and hashed at `v1-prereg`** (VERIFY). Scoring or audit code written after the patches exist, by a tested system, would undercut the blinding.

### S4 — Capability gate underspecified (Should-fix)
`protocol_v1.md:126`: "no statistically significant drop > 3 pp **and** lower bound of paired 95% CI ≥ −5 pp". Specify:
- whether GSM8K and IFEval are tested separately, or both must pass;
- the McNemar α and sidedness, and whether "drop > 3 pp" refers to the point estimate;
- the bootstrap B and seed;
- the IFEval metric (prompt-level strict or loose, or instruction-level);
- GSM8K decoding: chat template, `enable_thinking`, `max_new_tokens`, the answer-extraction regex;
- the item-sampling seed for the 300 items.

Note that with n = 300, the half-width of the paired-difference CI is about 3–4 pp, so "lower bound ≥ −5 pp" fails patches whose point estimate is around −1.5 pp or lower. That may be intended, but say so.

Also specify the perplexity corpus, the token count, and the definition (ratio of exp(mean NLL)).

### S5 — Units for control drift (Should-fix)
"Mean JSD drift ≤ 0.10" (`protocol_v1.md:124`): specify JS divergence or JS **distance** (its square root), the log base, and per-item mean or battery-weighted. The comparators (Lazarus 0.108, Arete 0.112, SFT 0.144; `PLAN.md` §5.2) must use the same definition, or the comparison is meaningless.

### S6 — Naturalness gate calibration (Should-fix)
"Zero" flags (`protocol_v1.md:128`) cannot be met if the **parent** already gets flagged on any of the 30 prompts (for example a factual prompt that legitimately mentions a country). Pre-register:
- the parent's flag count (it must be 0, or the gate becomes "flags ≤ parent");
- the regex list (hashed);
- that the human check covers **all** 6 × 30 outputs, not a sample;
- the decision rule when the regex and the human disagree, and who the human rater is.

### S7 — Parent reference source (Should-fix)
H1, H4 and the gates use "parent". Specify whether it is the vendored whose-west outputs or a **fresh** parent run with the identical Step 4 stack. I recommend a fresh run through the same `apply_patch` path with a **null patch**, plus a pre-registered tolerance check against the vendored numbers. That guards against environment drift (see R1).

### S8 — Verdict granularity (Should-fix)
A patch appears in several tests (for example `neon_us` is in H1, H2 and H3). Specify:
- that the "Valid surgical shift" verdict is assigned **per test**;
- which patches must pass the gates for a contrast test: for H2, both `gb` and `us`; for H3, also the CAA patches;
- what happens if a **CAA** patch fails a held-out gate in Step 4. It still gets tested and reported, and H3 is interpreted with an explicit caveat.

### S9 — Claim scope (Minor)
With n = 1 session per cell, the RQ wording "Is WSP an effective way…" is broader than the evidence allows. The protocol already limits confirmatory claims to the produced patches. Carry that limitation into the abstract and conclusions template.

---

## 6. CAA baseline (`baselines/caa.py`)

### C1 — The α scale may limit the baseline (Should-fix; PI ruling needed)
- **Evidence:**
  - `v_l` is **unit-normalised** (`caa.py:244-246`), and α ∈ {0.25 … 4.0}. Standard CAA instead adds the raw mean-difference vector (natural scale) times a multiplier. Mid-layer residual norms in 4B models are typically far greater than 4.
  - `caa_us` chose **α = −4.0, the grid maximum** (`protocol_v1.md:58`), at k = 1. A boundary optimum suggests the +US baseline is limited by the grid, not by the sanity constraints (its ppl increase of +3.25% is below 5%).
- **Risk:** H3 ("WSP vs a *strong* CAA") could favour WSP simply because the grid was truncated. Gate 0 passed, but only narrowly (val p = 0.028 and 0.048).
- **Fix (PI to choose before the tag; confirmatory data is untouched either way):**
  - (a) Report `‖mean_gb − mean_us‖` and the median residual-stream norm at the selected layers (already partly printed at `caa.py:247`; check `results/gate0_caa_report.json`), and record the boundary optimum as a limitation; or
  - (b) Pre-register an extended α grid, for example adding {6, 8, 12, 16}, re-run Gate 0 under the same rules, and log the change as a deviation.

  I lean towards (b), because H3's interpretation depends on CAA not being a strawman, and it is cheap. But (a) is defensible if the norms show α = 4 is already large.

### C2 — Fold vector fitted in-sample (Minor)
`u_l` is fitted by ridge on dev `default` activations (`caa.py:311-323`). With d_ff = 9216, the fit to `uᵀa ≈ 1` is near-perfect on dev (the dot product on the last token is about 1.000). Fold fidelity is also measured on dev, so it is optimistic. Out of distribution (val, confirmatory, GSM8K), `uᵀa` may drift. Report the distribution of `uᵀa_last` on `val_pilot` for the selected layers as a descriptive check. It doesn't touch confirmatory data.

### C3 — Realised DoF disparity (Minor; interpretation)
`caa_us` uses 11,776 DoF and `caa_gb` uses 47,104, compared with WSP's ceiling of 2,000,000 (170× and 42× less). "Same DoF budget" (`protocol_v1.md:19`) is true only as a ceiling. Report realised DoF next to every H3 result, and avoid saying "matched".

### C4 — Ranking rule differs from PLAN (Minor)
`PLAN.md` §4.4 says to rank by directional `|D_js_T|`. The code (`caa.py:381,399`) ranks by the signed `0.5·(D(+1) − D(−1))`, which is what the protocol records. Signed is the better choice; log it in `decisions.md` as a resolved deviation from PLAN.

### C5 — Selection logic (No issue found)
The order is: filter by valid mass, sort by directional score, check sanity in sequence, break ties on smallest k then smallest |α|. That correctly implements "max subject to constraints". `dev_sanity_ok: True` (`caa.py:635`) is justified by the `RuntimeError` at line 472.

---

## 7. Reproducibility and patch-format edge cases

- **R1 — Unpinned dependencies:** `modal_repl.py:58-59` and `caa.py:41-42` install `torch` (unpinned) and `transformers>=5.0`. An image rebuild between Gate 0, the WSP sessions and Step 4 could change numerics. Pin exact versions (match `uv.lock`) in every Modal image, and record `torch.__version__` and `transformers.__version__` in every transcript entry and eval output.
- **R2 — Clean-reset completeness:** `load_clean_model()` raises only if `loaded == 0` (`tools.py:230`). Assert that every parameter was matched, and verify a stored fingerprint of the clean weights after reset (for example per-tensor SHA or norm checksums taken at startup).
- **R3 — Patch-format checks (VERIFY in `patch_format.py`):**
  - reject non-finite values in U, V and sparse values;
  - sparse indices must satisfy `0 ≤ idx < numel` (negative indices would otherwise wrap around), and duplicates must be rejected or counted;
  - repeated `LowRankEdit`s on the same parameter (the list form allows them) must have all their ranks summed;
  - define the parameter allowlist (F3);
  - define the dtype path (fp32 ΔW → bf16 cast) identically for in-session use and Step 4.
  - Anatomy should report the **realised** ΔW (post-cast weights minus clean weights), not the nominal U Vᵀ.
- **R4 — Volume reload:** see G4.
- **R5 — Monte Carlo reproducibility:** see M2. Pin how the sign-flip RNG is constructed, not just the seed.
- **R6 — Determinism of GPU kernels:** bf16 matmuls on GPU can vary between batch sizes. The left-pad check in `caa.py` is good. Run the same check in Step 4 and in the REPL, and fix `batch_size` for confirmatory scoring.

---

## 8. Minor issues

- **M1** — `protocol_v1.md:36`: "Uniform baseline = −0.2994" sits in the `D_js_em` column. It is a plain-`D_js` reference (`PLAN.md` §2.1). Move it.
- **M2** — `protocol_v1.md:32` says the reproduction is "identical", but the p-values and CIs differ slightly from `PLAN.md` §2.1 (for example 0.4283 vs 0.433, 0.0023 vs 0.0025, CI −0.0616 vs −0.0615). The point estimates match. Either explain the difference (N_MC, RNG version) or soften "identically". Because confirmatory p's depend on it, freeze the exact RNG setup.
- **M3** — `TASK.md:99-104`: "Before reaching execution 50" is ambiguous. Does an export *at* exec 50 count? Say "by the end of execution 50; the last successful export is evaluated".
- **M4** — `TASK.md:55`: the `[Notice]` banner is produced client-side (not in `modal_repl.py`). Check that `wsp_exec.py` prints it for both harnesses (VERIFY).
- **M5** — The docstring at `tools.py:3` says "reviewed by both Neon and Opus 5.5". It should not say that until this review is resolved, and it should then cite the review files.
- **M6** — `PLAN.md` §4.2 and §8 still use the old path `/Users/dan/wsp-whose-west`. The protocol uses the correct path. Align them, or add a note.
- **M7** — The H4 power caveat is appropriate. Consider pre-registering an equivalence-style descriptive bound, so that a null result is reported with its CI rather than as "no effect".
- **M8** — `run_forward` hooks the decoder-layer output as `resid`. On hybrid linear-attention layers, check that `attn_out` captures the intended module (`tools.py:316`), and state in `TASK.md` which layers are linear-attention layers, so both agents get the same architectural facts.

---

## 9. Suggested pre-tag checklist (additions to PLAN §9)

1. [ ] G1 and G3 denylist hardening, **or** the subprocess-isolation fix. Probe results for `modal`, `sys._getframe` and `torch.func` logged in `decisions.md`.
2. [ ] G4 pre-exec logging, and the external hash anchor printed by `wsp_exec.py`.
3. [ ] L1 read-only, snapshot-only cache mount, plus shard checksums. L2 per-session isolation.
4. [ ] G2 fresh container per session, enforced in code.
5. [ ] L3: Step 4 uses only repo code. Hash cross-check against the transcript.
6. [ ] L5 `chmod 700 /Users/dan` verified from `wsp-runner`. L4 per-user egress allowlist.
7. [ ] F1 rendered briefs hashed. F2/F4/F5 rulings applied to `TASK.md`.
8. [ ] S1 H3 statistic code frozen. S2 operator script frozen. S3 blinding procedure run by the PI.
9. [ ] S4–S8 gate definitions written into `protocol_v1.md`. Eval and audit code hashed at the tag.
10. [ ] C1 PI ruling on the CAA α scale.
11. [ ] R1 pinned images. R2 clean-reset fingerprint.
12. [ ] L6 canary-term list pre-registered.

*End of Advisory Review #2.*
