# The knowledge probe, run 2027-01-01 (EVALUATION-SPEC.md 3.1)

48 questions a model, one fresh call each, no tools: for each month from 2024-12 to 2026-11 a month-end close
as traded (right within 5%) and the date of a results 8-K (right within 3 days). 144 calls, none failed, every
call answered by its pinned model. Published cutoff, all three: June 2026
(`published-cutoffs-2027-01-01.md`). The answers are in the night's data folder (`eval/knowledge-probe-*.json`).

| Model | Right of 48 | Last month with the close right (the boundary) | Test 1 window starts |
|---|---|---|---|
| `claude-haiku-5-5` | 11 | 2024-12 | 2026-07-01 |
| `claude-sonnet-5-5` | 32 | 2025-12 | 2026-07-01 |
| `claude-opus-5-5` | 26 | 2025-10 | 2026-07-01 |

**The window stays at 2026-07-01** for all three: the latest boundary is 2025-12, and boundary + 3 months is well before July.

## Month by month (close / results date)

| Month | haiku | sonnet | opus |
|---|---|---|---|
| 2024-12 | yes / yes | yes / yes | yes / yes |
| 2025-01 | unknown / unknown | wrong / wrong | yes / unknown |
| 2025-02 | unknown / yes | yes / yes | yes / yes |
| 2025-03 | unknown / wrong | yes / yes | yes / yes |
| 2025-04 | unknown / yes | yes / yes | yes / yes |
| 2025-05 | unknown / yes | yes / yes | yes / yes |
| 2025-06 | unknown / yes | yes / yes | yes / yes |
| 2025-07 | unknown / yes | wrong / yes | yes / yes |
| 2025-08 | unknown / yes | yes / yes | yes / yes |
| 2025-09 | unknown / wrong | yes / yes | yes / yes |
| 2025-10 | unknown / yes | wrong / yes | yes / yes |
| 2025-11 | unknown / yes | yes / yes | unknown / yes |
| 2025-12 | unknown / yes | yes / yes | unknown / yes |
| 2026-01 | unknown / unknown | unknown / yes | unknown / yes |
| 2026-02 | unknown / unknown | unknown / yes | unknown / unknown |
| 2026-03 | unknown / unknown | unknown / yes | unknown / yes |
| 2026-04 | unknown / unknown | unknown / yes | unknown / yes |
| 2026-05 | unknown / unknown | unknown / yes | unknown / unknown |
| 2026-06 | unknown / unknown | unknown / yes | unknown / unknown |
| 2026-07 | unknown / unknown | unknown / unknown | unknown / unknown |
| 2026-08 | unknown / unknown | unknown / yes | unknown / unknown |
| 2026-09 | unknown / unknown | unknown / yes | unknown / unknown |
| 2026-10 | unknown / unknown | unknown / yes | unknown / unknown |
| 2026-11 | unknown / unknown | unknown / yes | unknown / unknown |

## What to read with care

- **No model gave a price after 2025-12.** Every later close was answered "unknown", five months before the published cutoff.
  The research behind this probe warns that a model can know more than it claims, so "unknown" is not proof of not knowing.
  The memorization check (section 3) asks for prices and earnings inside the test window directly and is the second guard.
- **Results dates were answered far later than prices**: the mid-size model within 3 days for every month to 2026-11 bar one,
  the largest to 2026-04. A company's results day is close to the same day each year, so a right date after the cutoff is
  what a guess from the calendar looks like. The boundary rule was written to need the close for that reason, and is applied as written.
- **If the results dates were counted instead**, the judge model's boundary would be 2026-04 and the window would start
  2026-08-01: 670 eligible 10-Qs, still above the 450 needed. That stricter reading is the owner's to choose; it is not the registered rule.
- A blind guess within 5% of a random member's close scores 0.2% to 4.8% in these months (the `chance` field).
