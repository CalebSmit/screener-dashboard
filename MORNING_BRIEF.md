# Morning Brief - Thursday 24 December 2026, 13:39

Written automatically after each run. Newest state only - the full
history is in `NIGHTLY_LOG.md`.

## Coming up, only you can do it: the Claude CLI login runs out 2026-12-30 20:32 (in 6 days)

The code sessions run through the Claude Code CLI on this PC, and its login
lasts about 30 days. When it runs out, every scheduled session fails within
seconds until you sign in again. Doing it early loses nothing - open a
terminal on the PC and run:

    claude.cmd auth login

## At a glance

| | |
|---|---|
| Data run (2 AM) | **completed** - last ran today |
| Code session (latest) | **held back by its gates (work kept on its branch, not on main)** - last ran today |
| Dashboard data from | 2026-12-24 02:00 |
| Stocks scored | 498 |
| With a price | 498/498 |
| With an analyst target | 496/498 |
| Top 5 | HST, APA, EG, BBY, MPC |
| Ranking's lean on growth | -0.039 (within the review's +-0.05 band; 2026-10-13 read -0.009) |
| Shipped to readers | 9 commit(s) changed what a reader sees, 0 methodology change(s), in the last 7 days |
| Evidence for weight changes | 6 of 8 needed at the 1m horizon (74 rows, but overlapping windows are not independent; 200 rows across all horizons), newest 1m run date 2026-11-23 (31 days ago, bound 40) |
| Context signals | up to 2 effective observations of 8 needed. Not enough for a t-statistic yet. |
| Inputs vs SEC filings | total assets 457/457 within 0.5%; operating cash flow 443/444 within 0.5%; net income 431/455 within 0.5%; market value 445/484 within 5%; 30 scored a quarter behind a filing over 30 days old; 3 with no filing in the cache for 165 days; filings cached 6 days ago - **see the ATTENTION note below** |
| Top 25, worth a look | HST (#1: net income 1.29x after-tax operating income); BBY (#4: a period behind its filings); EXPE (#6: equity 6.2% of assets); DXCM (#7: operating cash flow 36% off the filing); ES (#9: a period behind its filings); PSX (#10: net income 1.28x after-tax operating income); CF (#13: net income 15% off the filing); NTAP (#24: a period behind its filings); TPR (#25: equity 5.2% of assets) |
| Data run timing | **19 min** total; slowest `fetch.tickers` 640 s, `snapshot` 140 s, `fetch.retry` 132 s; **41 tickers rate-limited** |
| Code-session login | **runs out 2026-12-30 20:32 (in 6 days)** |
| Context coverage | options usable 411/498 (87 quotes-closed) - insider from SEC 498/498 - earnings variability 437 |

## Coming up

Dates the project has committed to. A past-due line stays until the session that
does it deletes it from `COMING_UP` in `scripts/write_brief.py`.

- 2026-12-28 (in 4 days) - The ATM implied volatility's and the put skew's first one-month reading under our own construction (published 2026-11-26): the record counts own_mid readings only, from the 2026-11-27 log; the source's readings are excluded, not spliced. Also re-run `research/measurements/2026-11-26-own-iv-coverage-universe.py` and say whether ours still covers about 418 ATM IVs and 327 skews. `METHODOLOGY_CHANGELOG.md`

## Things that needed attention

- ATTENTION - CLI LOGIN EXPIRES 2026-12-30 20:32 (in 6 days) - after that every scheduled code session fails until the owner runs `claude.cmd auth login` in a terminal and signs in; doing it before then loses nothing.
- Could not read .claude.json to verify trust: Cannot convert the JSON string because a dictionary that was converted from the string contains the duplicated keys 'c:/dev/snowboardpro' and 'C:/dev/snowboardpro'.
- GATE 5 note: ENGINE CHANGED since run 602ff2ca26a3 was scored (run_screener.py): this rehearsal shows the new page code on that run's old scores, so the next 02:00 run is the first to put the new scores before the claims gate. A page branch keyed on a new payload field needs a test that sets the field in the browser (prompts/nightly.md, section 4).
- GATE 5 publish rehearsal: FAIL (REHEARSAL FAILED: fix it before the data loop publishes it.)
- PUBLISHED CLAIMS: FAIL (pytest exit 1) [parallel, -n auto]
- FAILED tests/test_page_shell.py::test_the_page_says_nothing_it_cannot_stand_behind_about_a_missing_run
- FAIL  check_published_claims
- full output: C:\Users\smitc\OneDrive\Documents\Screener\logs\nightly-2026-12-24_130001-midday.gate5.txt
- SHIP GATES FAILED: publish-rehearsal. Not merging.
- Work pushed to nightly/2026-12-24 for inspection. origin/main verified clean (reverted if the earlier push had reached it).
- Run finished with failing gates - see above.

## What changed in the repo

- `fae4532 brief: code session 2026-12-24`
- `81c12c0 log: 2026-12-24 06:00 - bucketing step 3`
- `5a9aa62 docs: bucketing step 3 - plan progress, inventory, CLAUDE.md front-end entry, owner item`
- `ad9fc99 wip: page tests wait for the open stock's bucket, not every bucket`
- `c72acb3 wip: lineage test reads a removed shard as absent`
- `3b626de wip: tests for per-bucket detail files - split, sweep, install, staged check, fold, and the page fetching only its buckets`
- `7e0716c wip: bucketing step 3 - one detail file per bucket, named in first paint; runners, gates and fixtures read every shard`
- `b44aee6 brief: data run 2026-12-24`
- `3379752 data: screener run 2026-12-24 - 498 scored, top: HST APA EG BBY MPC`
- `9863e7f brief: data run 2026-12-23`
- `9ebe87c data: screener run 2026-12-23 - 498 scored, top: HST APA EG BBY EXPE`
- `96e69f4 brief: code session 2026-12-23-midday`
- `c3a8cc7 log: 2026-12-23 (13:00) - held-back branch merged; phone summary tap race measured and fixed`
- `9e4d869 tests: let the sheet header fold before the phone summary tap`
- `4389613 brief: code session 2026-12-23`

## The session's own account

> 2026-12-24 - BUILD (the week justified no methodology change, so the queue's top item: universe-expansion phase 1, bucketing step 3 - one detail file per bucket)
> 
> **Health (rule 8, all five):** last code session ran? yes - `logs/nightly-2026-12-23_130001-midday.log` (completed). Data loop published? yes - `logs/datarun-2026-12-24_020002.log` (completed; HEALTH: PASS). Evidence base at `1m`: 6 of 8 needed at the 1m horizon (74 rows, but overlapping windows are not independent; 200 rows across all horizons), newest 1m run date 2026-11-23 (31 days ago, bound 40). Priority 0: `allow_auto_apply` **false**. Top open roadmap item: **0.13, The Factor Lab** (age **73 days**; a standing programme, last advanced **6 days** ago per `plan/factor-lab.md` (bound 21)); also open: 0.14 71d. Shipped to readers: 11 commit(s) changed what a reader sees, 0 methodology change(s), in the last 7 days.
> **Tests:** before 4,930 passed / 1 skipped / 0 failed (my baseline 5:14; the runner's 06:05 baseline GREEN, same count). After **4,946 passed / 1 skipped / 0 failed** (4:38; +16 - the new module has 20, and I did not trace the difference of 4; no test was deleted). On the per-bucket layout installed at the root: the whole suite in parallel 4,944 passed / 11 failed before the three test fixes below, the failed modules 85 passed / 1 skipped after; claims gate **2,625 passed**. Gate 2 dry run passed. Gate 3: committed payload untouched; `check_detail_files.py` PASS on the committed tree. Gate 5 `rehearse_publish.py --changed-since origin/main` **PASSED** (page tests, claims gate, files restored byte for byte; the 17 installed bucket files removed again). Gate 4 clean.
> **Owner queue / rotation:** `git stash list` empty; no branch held back; no open proposals (`write_brief.open_proposals()` = []); no owner marker; `1m` newest 31 days. The 12-23 (13:00) Next 1 first: **the 18:00 retry published 12-23** (`logs/datarun-2026-12-23_180000.log`, "Data loop complete", brief published) and the 02:00 run of 12-24 published too. Thursday is Build: the week's research (12-21, the form of profitability) kept every weight, so per the prompt no methodology change was invented; the 12-23 Next 2 instead - the 2026-10-28 owner item's phase-1 plumbing, which the owner's 2026-12-01 word allows while the S&P 500 page is unchanged.
> 
> ### Did
> - **Bucketing step 3 built** (`plan/universe-expansion.md` phase 1; Progress written). The sheet-only shard is now `dashboard_detail_<NN>.js`, one file per bucket (`generate_dashboard.split_detail_files`), with each file's address and version published in first paint as `detail_files` - which answers the plan's open question of where the bucket count lives. The page changed in one function, `detailFileOf`, which reads that map (no map -> the one file, so a hand-built single shard still works; `split_detail` drops any map it finds). `dashboard_detail.js` is written only for stocks with no bucket; a run with no market-cap column is the one-file form unchanged.
> - **The stale-file sweep, decided and built:** writing a run's files and installing them at the root (`write_detail_files`, `install_detail_files`, the latter from `run_screener.py`) removes every detail file of the pattern the run did not write, the one-file form included, and nothing else (`dashboard_detail_bucket_test.js` and the other payloads are untouched - tested).
> - **Publishing side, in the same commit:** `data-run.ps1` stages `'dashboard_detail_*.js'` and now also stages a tracked artifact the run removed (before, `Test-Path` skipped it, which would have left tomorrow's swept `dashboard_detail.js` as an unstaged deletion - a dirty tree the 13:00 slot stands down on - and a stale file on the site); parses and header-checks every shard with the 100,000-byte floor on their sum (a 19-stock bucket is ~150 KB raw, but one at 500 stocks could be small); cleans untracked bucket files on a refusal; and **after staging runs the new `scripts/check_detail_files.py --index`**, refusing the run if a file the staged payload names is not staged or a stale bucket file is. The code loop's gate 3 runs the same check on the tree. `check_run_health.fold_shards` reads every named file and raises on a missing one; `rehearse_publish` installs the regenerated shards and removes the ones the generator no longer writes, restoring both ways; `rebuild_page`, `check_live_site` (asks for every bucket file the payload names), `check_published_claims.PUBLISHED_ARTIFACTS`, `audit_stock`, `tests/examples` and 23 test fixtures find the files by pattern (`tests/examples.payload_files`).
> - **Measured, the 2026-12-24 02:00 run regenerated:** 17 files, median 58 KB gzipped (39-80), 1,009 KB together. On an untouched page the idle pre-warm fetched one file, `dashboard_detail_15.js`, **52 KB where it fetched 1,016 KB**; opening the #1 stock's (HST) sheet fetched nothing more - its peers share the bucket. Looked at the sheet at 1440 and 375px on that layout: description, scores, 8 peer rows, no "Loading", no "…", no page errors; it reads as before.
> - **Three page tests fixed for the new layout** (found by running the whole suite with the bucket files installed): `test_dashboard_browser._open_stock`, a navigation test and `test_sheet_round_three._detail_in` waited on the page-wide `data-detail="loaded"`, which now means *every* bucket landed, while an open sheet fetches one or two - so they timed out. They now wait on the stock's own files (`ensureDetail([t])`, or `ensureDetail()` first where the test writes into any stock). `test_detail_bucket_loader`'s refused-bucket test now keeps the page's own address for the other bucket, and its one-file test removes the map itself (its premise is the test's own). `test_metric_lineage`'s regenerated-page reader treats a removed shard as absent.
> - `tests/test_detail_bucket_files.py` (20): the split loses and doubles nothing, the sweep, the install, the staged check both ways, the fold and its refusal of a missing file, both runners calling the check after staging and before the commit, and on a real page built from the published payload: naming one stock fetches only its bucket, and a sheet fetches exactly its own and its peers' buckets, once each.
> - One mistake of my own on the way: the first `--full` rehearsal ran serially past the background job's default 10-minute limit and was killed before its restore, leaving the bucket files installed. Used that state on purpose (the parallel suite and the claims gate on it - which is how the three tests above were found), then restored with `git checkout` and removed the untracked files; the second rehearsal ran with a one-hour limit and restored byte for byte.
> 
> ### Evidence / research
> - None needed for the build's design: measured 2026-11-28 and 2026-12-22 (in the plan), re-measured today above. A defect fix (the staging hole) shown by reading the loop, not by a failure - it would first have bitten at 02:00.
> 
> ### Methodology changed
> - None. No score, rank or sentence changes; the claims gate passed on the new layout.
> 
> ### Tried and rejected
> - Keeping `dashboard_detail.js` as a full copy beside the bucket files, so Python readers and fixtures need not change: doubles the shard on the wire's repo side, and gives tests a file the page no longer reads - they would check a copy instead of what readers get.
> - Putting the file map in `index.html` instead of first paint: every fixture that builds its own HTML would then point at nothing; in the payload, a fixture that copies the published files gets the right map for free, and `fold_shards` finds the files without the page.
> - A per-file size floor: a bucket's size follows its sector's size; the floor on the sum keeps what the old floor meant.
> 
> ### Set aside
> - 12-23 (13:00) Next 1 (confirm the 18:00 retry): done above, nothing to act on.
> - The PowerShell lines themselves cannot run in a scheduled session (no PowerShell here). Verified statically by the derived tests and by every Python step they call; **the first real execution is the 02:00 run after the merge**. If it refuses, its log names the step; the staged check means a wiring mistake refuses the run rather than publishing a page whose files are missing. Inherited by the next session, not the owner.
> - Carried, unchanged: DTE/XEL revenue concepts (a Monday's research), the French-file refresh (January), book value among mega-caps (a lab Friday's), `plan/industry-view.md` items 2, 3, 6, 7, 9 (none due); fewer-words phase 4 and the SEO three wait on the owner.
> 
> ### Next
> 1. **Read the 02:00 data run of 2026-12-25 (or the next weekday's) for the new lines:** `DETAIL FILES: PASS (staged; 17 bucket file(s) named, 17 present)`, a `D dashboard_detail.js` in the data commit, 17 new `dashboard_detail_NN.js` files, `check_live_site` asking for each, and a clean tree after. If it refused, the log line says which step; fix it before anything else.
> 2. Bucketing step 4 (`plan/universe-expansion.md`): the Reporting soon panel's `eq4` - measure how many buckets its rows pull at 7 and 14 days, then a bounded first-paint copy or the multi-bucket fetch it does today.

---

If a run says **refused by its publish gates** or **held back by its gates**, that is the safety
gates working: the live dashboard was left untouched rather than published with bad data.
`logs/` has the detail, and `ROLLBACK.md` covers undoing anything.

<!-- run-status {"date":"2026-12-24","published":true,"v":1} -->
