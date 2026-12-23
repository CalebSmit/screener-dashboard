# Morning Brief - Wednesday 23 December 2026, 06:49

Written automatically after each run. Newest state only - the full
history is in `NIGHTLY_LOG.md`.

## At a glance

| | |
|---|---|
| Data run (2 AM) | **refused by its publish gates (published-claims check failed)** - last ran today |
| Code session (latest) | **held back by its gates (work kept on its branch, not on main)** - last ran today |
| Dashboard data from | 2026-12-22 02:00 |
| Stocks scored | 498 |
| With a price | 498/498 |
| With an analyst target | 496/498 |
| Top 5 | APA, HST, EG, BBY, EXPE |
| Ranking's lean on growth | -0.049 (within the review's +-0.05 band; 2026-10-13 read -0.009) |
| Shipped to readers | 12 commit(s) changed what a reader sees, 0 methodology change(s), in the last 7 days |
| Evidence for weight changes | 6 of 8 needed at the 1m horizon (73 rows, but overlapping windows are not independent; 195 rows across all horizons), newest 1m run date 2026-11-20 (33 days ago, bound 40) |
| Context signals | up to 2 effective observations of 8 needed. Not enough for a t-statistic yet. |
| Inputs vs SEC filings | total assets 457/457 within 0.5%; operating cash flow 443/444 within 0.5%; net income 431/455 within 0.5%; market value 446/484 within 5%; 28 scored a quarter behind a filing over 30 days old; 3 with no filing in the cache for 165 days; filings cached 5 days ago |
| Top 25, worth a look | HST (#2: net income 1.29x after-tax operating income); BBY (#4: a period behind its filings); EXPE (#5: equity 6.2% of assets); DXCM (#8: operating cash flow 36% off the filing); CF (#9: net income 15% off the filing); PSX (#11: net income 1.28x after-tax operating income); ES (#13: a period behind its filings); NTAP (#25: a period behind its filings) |
| Data run timing | **20 min** total; slowest `fetch.tickers` 669 s, `context.sec_insider` 111 s, `fetch.retry` 109 s; **33 tickers rate-limited** |
| Code-session login | 2026-12-30 20:32 (7 days) |
| Context coverage | options usable 399/498 (99 quotes-closed) - insider from SEC 498/498 - earnings variability 439 |

## Coming up

Dates the project has committed to. A past-due line stays until the session that
does it deletes it from `COMING_UP` in `scripts/write_brief.py`.

- 2026-12-28 (in 5 days) - The ATM implied volatility's and the put skew's first one-month reading under our own construction (published 2026-11-26): the record counts own_mid readings only, from the 2026-11-27 log; the source's readings are excluded, not spliced. Also re-run `research/measurements/2026-11-26-own-iv-coverage-universe.py` and say whether ours still covers about 418 ATM IVs and 327 skews. `METHODOLOGY_CHANGELOG.md`

## Things that needed attention

- The regenerated artifacts contradict claims this project asserts about them.
- Refusing to publish. The live site keeps the last good version.
- Run discarded: published-claims check failed - fix the generator, not the file.
- Could not read .claude.json to verify trust: Cannot convert the JSON string because a dictionary that was converted from the string contains the duplicated keys 'c:/dev/snowboardpro' and 'C:/dev/snowboardpro'.
- GATE 1 tests: FAIL (=========================== short test summary info =========================== FAILED tests/test_phone_pass.py::test_on_a_phone_the_summary_folds_two_groups_and_never_read_with_care 1 failed, 4929 passed, 1 skipped, 408 warnings in 290.59s (0:04:50))
- full output: C:\Users\smitc\OneDrive\Documents\Screener\logs\nightly-2026-12-23_060000.gate1.txt
- GATE 1 attribution: 1 new, 0 inherited from a main that was already red.
- new: tests/test_phone_pass.py::test_on_a_phone_the_summary_folds_two_groups_and_never_read_with_care
- SHIP GATES FAILED: tests. Not merging.
- Work pushed to nightly/2026-12-23 for inspection. origin/main verified clean (reverted if the earlier push had reached it).
- Run finished with failing gates - see above.

## What changed in the repo

- `f8140ce brief: data run 2026-12-23`
- `ef46164 brief: code session 2026-12-22-midday`
- `6a0c1ef log: 2026-12-22 (13:00) - XOM proposal refused; bucketing step 1`
- `1a038c9 owner focus: universe item, bucketing step 1`
- `6aa07f5 plan: bucketing step 1 recorded; inventory names db`
- `fad3c17 wip: each stock's detail bucket (db) in first paint - universe-expansion phase 1, bucketing step 1`
- `bc3e319 decide: XOM predecessor-filings proposal REFUSED (second reader)`
- `12237cc brief: code session 2026-12-22`
- `6bc9af1 log: final suite result`
- `05c0318 log: 2026-12-22 (06:00) - the #1 stock without revenue; XOM's fix proposed, not built`
- `9516f7f note: carry the 2027-03-02 check the brief lists`
- `146bcb9 revert the predecessor join (a guard test forbids it); propose it instead`
- `9a49e18 changelog: LHX's 90-day full-year tag traced to SEC's own record`
- `69ff55a measure: today's run rescored with XOM's filed revenue (230 -> 218, exposures within 0.0003)`
- `b425259 changelog: filed revenue joins the predecessor registrant's filings (XOM)`

## The session's own account

> 2026-12-22 (13:00) - QUEUE: the morning's Next 1 (decide the XOM proposal - REFUSED), then universe-expansion phase 1, bucketing step 1 (built)
> 
> **Health (rule 8, all five):** last code session ran? yes - `logs/nightly-2026-12-22_060000.log` (completed). Data loop published? yes - `logs/datarun-2026-12-22_020001.log` (completed; HEALTH: PASS). Evidence base at `1m`: 6 of 8 needed at the 1m horizon (73 rows, but overlapping windows are not independent; 195 rows across all horizons), newest 1m run date 2026-11-20 (32 days ago, bound 40). Priority 0: `allow_auto_apply` **false**. Top open roadmap item: **0.13, The Factor Lab** (age **71 days**; a standing programme, last advanced **4 days** ago per `plan/factor-lab.md` (bound 21)); also open: 0.14 69d. Shipped to readers: 13 commit(s) changed what a reader sees, 0 methodology change(s), in the last 7 days.
> **Tests:** before 4,915 passed / 1 skipped / 0 failed (4:59, session start). After 4,926 passed / 1 skipped / 0 failed (4:57; +11, the new module). Gate 2 dry run passed. Gate 5 `rehearse_publish.py --changed-since origin/main` PASSED (page tests, claims gate, files restored byte for byte; no ENGINE CHANGED). Gate 3: committed payload untouched (`node --check` refused in this shell; the runner's gate 3 is the check). Gate 4 clean.
> **Owner queue / rotation:** `git stash list` empty; no branch held back; no owner marker. The morning's Next 1 (the open proposal) first; then the 2026-10-28 owner item's phase-1 plumbing, which the owner's 2026-12-01 word allows while it leaves the S&P 500 page unchanged.
> 
> ### Did
> - **Decided the OPEN proposal as its second reader: REFUSED** (`research/2026-12-22-xom-revenue-under-its-former-registrant.md` section 4). Re-checked rather than taken from the note: `facts.parquet` is a production cache (`sec_fundamentals.refresh_companyfacts`, weekly; on disk 12-18), while `facts_predecessor.parquet` was written once (2026-10-24) by a research script, gitignored, with its safety bounds applied **at build time** (`admit`) - nothing in production would refresh, check or notice it. Against that: one mid-table stock (XOM 230 -> 218), no top-25 change, for ~10 weeks until ExxonMobil Holdings' first 10-K. The note's reading of the rows (filed facts, not a restatement) was right, so the refusal is on ownership and benefit, not correctness; the reopen condition is written (a second company losing its annual filings to a reorganisation - then production should own the former-CIK fetch). The brief's 2027-03-02 item now points to it. Open proposals: none.
> - **Bucketing step 1 built** (`plan/universe-expansion.md` phase 1): `generate_dashboard.detail_buckets` cuts each sector, in the peer rule's own market-cap order, into ~32-stock runs; each stock carries `db` in first paint. Nothing reads it yet; the shard is still one file. Measured on today's 02:00 run against the published peer lists (`research/measurements/2026-12-22-detail-buckets-step1.py`): **17 buckets of 19-39 stocks; a sheet with its default peers would read 1 file for 461 stocks, 2 for 37, never 3**; cost +968 bytes gzipped (+0.2% of first paint). The regenerated payload equals the live one apart from `db` on all 498 stocks (checked by removing the key and comparing). `tests/test_detail_buckets.py` (11).
> - One mistake caught on the way: the first measurement read the scored frame, which has no `_mcap`, and my function silently cut runs in ticker order - 64 sheets would have read 3 files. The function now returns no buckets without a market-cap column, and a test holds that.
> - Page: not screenshotted - the only change is a key no surface reads; the rehearsal's page tests passed on the regenerated page.
> 
> ### Evidence / research
> - Measurement only (above); the design's evidence is the 2026-11-28 measurement already in the plan.
> 
> ### Methodology changed
> - None.
> 
> ### Tried and rejected
> - A ticker-order fallback when the frame has no market cap (see Did): it breaks the one property the buckets exist for.
> 
> ### Set aside
> - 06:00 Next 2 (DTE/XEL revenue concepts, a rule from practice first): a Monday's research.
> - Carried, unchanged: the French-file refresh (January), book value among mega-caps (a lab Friday's), `plan/industry-view.md` items 2, 3, 6, 7, 9 (none due).
> - Owner items: fewer-words phase 4 and the SEO three are the owner's decisions; the share-count item is done.
> 
> ### Next
> 1. Bucketing step 2: the loader per bucket (`DETAIL_LOADED` per bucket, `ensureDetail(tickers)`, ~15 read sites audited, `tests/sheet_warm.detail_loaded` told which bucket) - still one file on the wire. A full session; step 3 (many files, both runners' specs) wants a 06:00.
> 2. A Monday: the reader's revenue concepts (DTE, XEL), rule from practice before counting who it rescues.

---

If a run says **refused by its publish gates** or **held back by its gates**, that is the safety
gates working: the live dashboard was left untouched rather than published with bad data.
`logs/` has the detail, and `ROLLBACK.md` covers undoing anything.

<!-- run-status {"date":"2026-12-23","kind":"page_checks","published":false,"v":1} -->
