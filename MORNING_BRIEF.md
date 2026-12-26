# Morning Brief - Saturday 26 December 2026, 06:44

Written automatically after each run. Newest state only - the full
history is in `NIGHTLY_LOG.md`.

## At a glance

| | |
|---|---|
| Data run (2 AM) | **failed** - last ran today |
| Code session (latest) | **completed** - last ran today |
| Dashboard data from | 2026-12-25 02:00 |
| Stocks scored | 498 |
| With a price | 498/498 |
| With an analyst target | 496/498 |
| Top 5 | APA, HST, EG, BBY, MPC |
| Ranking's lean on growth | -0.045 (within the review's +-0.05 band; 2026-10-13 read -0.009) |
| Shipped to readers | 8 commit(s) changed what a reader sees, 0 methodology change(s), in the last 7 days |
| Evidence for weight changes | 6 of 8 needed at the 1m horizon (75 rows, but overlapping windows are not independent; 203 rows across all horizons), newest 1m run date 2026-11-24 (32 days ago, bound 40) |
| Context signals | up to 2 effective observations of 8 needed. Not enough for a t-statistic yet. |
| Context coverage | options usable 397/498 - insider from SEC 498/498 - earnings variability 437 |

## Coming up

Dates the project has committed to. A past-due line stays until the session that
does it deletes it from `COMING_UP` in `scripts/write_brief.py`.

- 2026-12-28 (in 2 days) - The ATM implied volatility's and the put skew's first one-month reading under our own construction (published 2026-11-26): the record counts own_mid readings only, from the 2026-11-27 log; the source's readings are excluded, not spliced. Also re-run `research/measurements/2026-11-26-own-iv-coverage-universe.py` and say whether ours still covers about 418 ATM IVs and 327 skews. `METHODOLOGY_CHANGELOG.md`

## Things that needed attention

- Could not read .claude.json to verify trust: Cannot convert the JSON string because a dictionary that was converted from the string contains the duplicated keys 'c:/dev/snowboardpro' and 'C:/dev/snowboardpro'.
- GATE 5 note: ENGINE CHANGED since run 74f54b93ca8d was scored (context_signals.py, industry_view.py): this rehearsal shows the new page code on that run's old scores, so the next 02:00 run is the first to put the new scores before the claims gate. A page branch keyed on a new payload field needs a test that sets the field in the browser (prompts/nightly.md, section 4).

## What changed in the repo

- `aa412df log: 2026-12-26 weekend - commodity and industry ties logged per run`
- `3e31032 plan: industry-view item 2 done; brief's Coming up reads the tie record on 2027-01-28`
- `62b67fd context log: record every commodity and industry tie per run (plan/industry-view.md item 2)`
- `3d522c8 brief: code session 2026-12-25-midday`
- `c9e0fd7 log: 2026-12-25 13:00 - held-back branch merged, its gate-5 race fixed; experiment 20 second-read`
- `a3a0ced lab: experiment 20's second reading - every figure exact or reproduced without factor_lab, nothing corrected`
- `4a113ea test: wait for the brief request, not a fixed 400 ms, in the missing-run page test`
- `9d4b75d brief: code session 2026-12-25`
- `2748fb8 log: 2026-12-25 retrospective`
- `ca5c3a7 retro: process docs - the parser lesson, the claims-gate transcript, running records`
- `a54db7a retro: the claims gate keeps a failed run's whole output (tracebacks)`
- `4148076 retro: one comment-aware reader of $DataArtifacts - an apostrophe had cut three derived checks short`
- `628a58e brief: data run 2026-12-25`
- `4fdba2e data: screener run 2026-12-25 - 498 scored, top: APA HST EG BBY MPC`

## The session's own account

> 2026-12-26 - WEEKEND: the owner's commodity item, `plan/industry-view.md` queue item 2 - log every tie per run (and a claim it made true)
> 
> **Health (rule 8, all five):** last code session ran? yes - `logs/nightly-2026-12-25_130000-midday.log` (completed). Data loop published? yes - `logs/datarun-2026-12-25_020001.log` (completed; HEALTH: PASS). Evidence base at `1m`: 75 rows, newest `run_date` 2026-11-24 (**32 days** ago, bound 40), **6** effective of 8. Priority 0: `allow_auto_apply` **false**. Top open roadmap item: **0.13, The Factor Lab** (age **75 days**; a standing programme, last advanced **8 days** ago, bound 21); also open: 0.14, 73 days. Shipped to readers: 8 commits, 0 methodology changes, in the last 7 days. No held-back branch.
> **Tests:** before 4,969 passed / 8 skipped (4:44); after **4,972 passed / 8 skipped / 0 failed** (4:53; +3, the new tests). Gate 2 dry run passed. Gate 5 `rehearse_publish.py --changed-since origin/main` **PASSED** (page tests, claims gate, files restored byte for byte); it printed `ENGINE CHANGED` (`context_signals.py`, `industry_view.py`) - expected, see below. Gate 3: every payload file byte-identical to `main` (`node --check` refused in this shell; the runner's gate 3 is the parse), `index.html` 1,045,191 bytes. Gate 4 clean.
> **Owner queue / rotation:** `git stash list` empty; no open proposals; no earlier entry today. Owner items: fewer-words phase 4, the SEO three and universe phase 2 wait on the owner; the instrument item's next steps are recorded as finished or deferred to a rebuild. The commodity item (the top open one with work a session can do) has `plan/industry-view.md` queue items 2, 3, 6, 7, 9 open; **item 2 was taken** because it was the only one a session can finish without the owner (7 is his call), without a month of data (3), and without a rule-5 series decision (9).
> 
> ### Did
> - **Every stock's commodity and industry ties are now in the daily context log.** `industry_view.record()` measures what `attach()` puts on the page - same weekly returns, market median, commodity series and industry groups - but unrounded and for every stock measured, plus the link keys in force that day (links are edited, so that is part of the record): 13 `_ctx_tie_*` columns. `context_signals.write_context_log` builds its input from the run's own files (the fetch's weekly closes, the scored table's ranks, `market_context.json`, which step 11.5 rebuilds just before step 12 generates the page). A failure costs the tie columns only. Nothing is evaluated: `context_eval` reads its explicit `SIGNALS` list, and a tie is not a return-predictor candidate.
> - **Checked against the live page:** on run `74f54b93ca8d` all **599** published `tie`/`io`/`ix` figures equal the record after rounding, 0 mismatched. End to end on the same run into a scratch folder: 503 rows, 1.8 s, the day's log 158 -> 194 KB. At the page's 0.20 bar it records 30 oil, 0 gas, 4 gold and 5 copper followers (linked or not).
> - **A claim it made true.** `context.logged_every_run` says "every per-stock field the payload publishes for the panel is a column of `data/context_log/`". For `tie`, `io` and `ix` (the What moves this stock card, under Before you decide) it was false since 2026-12-13: its test reads `gd.CTX_FIELDS`, the fields copied from the fetch, and these three are computed in the generator. The claim now names them and lists the two new tests; and `test_the_record_carries_the_pages_own_numbers_unrounded_for_every_stock` fails if `attach()` ever writes a computed field other than these three, so the next one cannot slip past the same way. (`vf`, the other generator-computed `ctx` key, says which inputs the score read - a fact about the score, not a reading.)
> - Tests (3, `tests/test_industry_view.py`): the record equals the page's numbers and never writes the payload; it is empty without weekly closes and works without a series; the log carries it column for column and is still written when the series fails.
> - `plan/industry-view.md` item 2 DONE and a Progress bullet; `OWNER_FOCUS.md`'s item has a dated line; `COMING_UP` in `scripts/write_brief.py` gains 2027-01-28 (a month of the record: names crossing 0.20, a linked tie that flips sign; then item 3).
> - `ENGINE CHANGED` is expected and harmless here: neither module changes a payload field. Checked by regenerating the page with this code from the newest run: the only difference from the published payload is `lq_days` / STZ's `lq`, bucketing step 4, merged 12-25 13:00 after that run.
> 
> ### Evidence / research
> - None needed for the method: settled row "ctx" requires every context signal be logged per run, and claim `context.logged_every_run` said this one was. The measurement is the 599-of-599 parity above.
> 
> ### Methodology changed
> - None. Context only; no score, weight or page change.
> 
> ### Tried and rejected
> - **Backfilling the earlier logs** (12-14..12-25). The weekly closes are in each run's fetch, but the commodity series of those days were not kept, and rewriting committed evidence files from today's `market_context.json` would record numbers no page printed. The record starts with the first run after the merge (Mon 2026-12-28).
> 
> ### Set aside
> - 12-25 13:00 Next 1 (the lab's 2027-01-01 Friday: library refresh, then an experiment if time allows): that's a Friday's work, not today's.
> - 12-25 13:00 Next 2 (the CLI login ends 2026-12-30 20:32): the owner's; nothing a session can do. **Still true - every scheduled code session from 12-30 evening fails until `claude.cmd auth login` is run.**
> - Carried, unchanged: DTE/XEL revenue concepts (a Monday's), book value among mega-caps (a lab Friday's), `plan/industry-view.md` items 3 (waits on a month of this record), 6, 7 (owner's call), 9 (rule 5: a series is added for researched links, not because it flags); fewer-words phase 4, the SEO three and universe phase 2 wait on the owner.
> 
> ### Next
> 1. **Monday 2026-12-28's 02:00 run:** confirm `data/context_log/2026-12-28.parquet` carries the 13 `_ctx_tie_*` columns and no "commodity ties not recorded" line appears in the data-run log.
> 2. Then the Monday rotation (research); the DTE/XEL revenue concepts are a candidate.

---

If a run says **refused by its publish gates** or **held back by its gates**, that is the safety
gates working: the live dashboard was left untouched rather than published with bad data.
`logs/` has the detail, and `ROLLBACK.md` covers undoing anything.

<!-- run-status {"date":"2026-12-25","published":true,"v":1} -->
