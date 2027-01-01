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

## The eligible filings, counted 2027-01-01

Original 10-Qs accepted to 2026-11-30 by a company that was an S&P 500 member on the acceptance date
(511 filing lists read from SEC, none refused, none missing):

| Window start | Eligible 10-Qs | Against the 450 the test needs |
|---|---|---|
| 2026-07-01 | 899 (Jul 229, Aug 212, Sep 20, Oct 233, Nov 205) | enough |
| 2026-08-01 | 670 | enough |
| 2026-09-01 | 458 | enough, by 8 |
| 2026-10-01 | 438 | **12 short** |
| 2026-11-01 | 205 | short |

So a behavioural boundary at the published cutoff (June 2026) starts the window on 2026-10-01 and leaves
438 filings: under the 450 the rule asks for, though above the 300 of the debate sample that the hide rule
rests on. The rule then is to stop and report to the owner before anything is registered. A boundary of
May 2026 or earlier keeps the test as written. The spec's "about 1,000 filings" for a July start is 899.

## Not done

- The probe itself (about 50 calls per alias). The price cache (`data/track/prices.parquet`) begins
  2026-02-20, so the month-end closes for 2024-12 to 2026-01 need a fresh download first.
