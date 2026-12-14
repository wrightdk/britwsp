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
