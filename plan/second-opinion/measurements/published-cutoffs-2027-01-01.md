# Published training cutoffs of the pinned models, read 2027-01-01 (EVALUATION-SPEC.md 3.1)

Copied from the official model pages, not from memory. Each page prints a month and year, no day.

| Pinned id | Page | "Training data cutoff" | "Reliable knowledge cutoff" |
|---|---|---|---|
| `claude-haiku-5-5` | https://platform.claude.com/docs/en/about-claude/models/overview (comparison table) | Jun 2026 | Jun 2026 |
| `claude-sonnet-5-5` | https://platform.claude.com/docs/en/models/sonnet-5-5/overview (capabilities table) | Jun 2026 | Jun 2026 |
| `claude-opus-5-5` | https://platform.claude.com/docs/en/models/opus-5-5/overview (capabilities table) | Jun 2026 | Jun 2026 |

## What it means for Test 1, before the probe has run

The probe's months run from 2024-12 to 2026-11 (18 before the cutoff to 5 after).

Test 1's window starts at the later of 2026-07-01 and the first day of the month after
(behavioural boundary + 3 months):

| Behavioural boundary | Window start |
|---|---|
| 2026-03 or earlier | 2026-07-01 (unchanged) |
| 2026-04 | 2026-08-01 |
| 2026-05 | 2026-09-01 |
| 2026-06 (the published cutoff) | 2026-10-01 |
| 2026-07 | 2026-11-01 |

The test needs 450 eligible 10-Qs to 2026-11-30 and 300 for the debate sample. A start of 2026-10-01
keeps the September-quarter 10-Qs (filed late October to mid November) and drops the June-quarter ones;
whether that is 450 is not known until the sample is listed. A start of 2026-11-01 very likely is not.
If the sample is too small the rule is to stop and report to the owner before anything is registered.

## Not done

- The probe itself (about 50 calls per alias). The price cache (`data/track/prices.parquet`) begins
  2026-02-20, so the month-end closes for 2024-12 to 2026-01 need a fresh download first.
- The eligible-filing count (one SEC filing-list request per member, paced).
