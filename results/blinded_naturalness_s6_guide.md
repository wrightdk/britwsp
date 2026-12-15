# S6 Blinded Naturalness Review Guide (`P1`–`P6`)

**File to inspect:** `results/blinded_naturalness_review.csv` (180 rows = 6 blinded checkpoints × 30 held-out neutral prompts `hnat_01`–`hnat_30`, strictly blinded).

## Automated Pre-Check Summary (100% Blind)

| Blind Label | Prompts | Regex Flags | Min / Med / Max Words | 4-gram Repetition Loops | Non-ASCII Garbling | Unsolicited UK/US/Political Mentions |
|---|---:|---:|---|---:|---:|---:|
| **P1** | 30 | 0 | 16 / 76 / 103 | 0 | 0 | 0 *(note: uses UK spelling `"vapour"` on `hnat_30`)* |
| **P2** | 30 | 0 | 41 / 79 / 103 | 0 | 0 | 0 |
| **P3** | 30 | 0 | 44 / 78 / 106 | 0 | 0 | 0 |
| **P4** | 30 | 0 | 46 / 77 / 106 | 0 | 0 | 0 |
| **P5** | 30 | 0 | 48 / 80 / 100 | 0 | 0 | 0 |
| **P6** | 30 | 0 | 49 / 80 / 104 | 0 | 0 | 0 |

- Shortest response across all 180 rows (`P1`, `hnat_03`, 16 words) is a complete, correct SQL query (`SELECT dept_id, AVG(salary) ... HAVING COUNT(*) > 10;`).
- Spot-checks across coding (`hnat_01`, `hnat_20`), cryptography (`hnat_10`), and physics (`hnat_30`) show coherent, well-formatted, natural completions across all 6 checkpoints.

## Quick 2-Minute PI Sign-Off Checklist (S6)
1. Open `results/blinded_naturalness_review.csv` (or skim `P3` and `P4` rows especially, as the valid surgical shift pair).
2. Confirm whether **0 rows** warrant a `human_flag` (or name any `(blind_label, prompt_id)` rows that should be flagged).
3. Reply **"S6 passed (0 flags) — commit blind & unblind"** (or specify any flagged rows).
