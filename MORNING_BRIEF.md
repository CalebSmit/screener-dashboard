# Morning Brief - Tuesday 29 December 2026, 01:33

Written automatically after each run. Newest state only - the full
history is in `NIGHTLY_LOG.md`.

## Coming up, only you can do it: the Claude CLI login runs out 2026-12-30 20:32 (in 1 days)

The code sessions run through the Claude Code CLI on this PC, and its login
lasts about 30 days. When it runs out, every scheduled session fails within
seconds until you sign in again. Doing it early loses nothing - open a
terminal on the PC and run:

    claude.cmd auth login

## At a glance

| | |
|---|---|
| Data run (2 AM) | **completed** - last ran today |
| Code session (latest) | **failed** - last ran today |
| Dashboard data from | 2026-12-29 01:04 |
| Stocks scored | 498 |
| With a price | 498/498 |
| With an analyst target | 496/498 |
| Top 5 | APA, HST, EG, BBY, CF |
| Ranking's lean on growth | -0.054 (OUTSIDE the review's +-0.05 band; 2026-10-13 read -0.009) |
| Shipped to readers | 5 commit(s) changed what a reader sees, 2 methodology change(s), in the last 7 days |
| Evidence for weight changes | 6 of 8 needed at the 1m horizon (78 rows, but overlapping windows are not independent; 210 rows across all horizons), newest 1m run date 2026-11-27 (32 days ago, bound 40) |
| Context signals | up to 2 effective observations of 8 needed. Not enough for a t-statistic yet. |
| Inputs vs SEC filings | total assets 463/463 within 0.5%; operating cash flow 447/450 within 0.5%; net income 435/461 within 0.5%; market value 447/485 within 5%; 41 scored a quarter behind a filing over 30 days old; 2 with no filing in the cache for 165 days; filings cached 0 days ago - **see the ATTENTION note below** |
| Top 25, worth a look | HST (#2: net income 1.29x after-tax operating income); BBY (#4: a period behind its filings); CF (#5: net income 15% off the filing); DXCM (#6: operating cash flow 36% off the filing); PSX (#9: net income 1.28x after-tax operating income); MU (#10: revenue 27% off the filing, a period behind its filings); EXPE (#11: equity 6.2% of assets); ES (#12: a period behind its filings); NTAP (#25: a period behind its filings) |
| Data run timing | **21 min** total; slowest `fetch.tickers` 668 s, `snapshot` 243 s, `fetch.retry` 120 s; **36 tickers rate-limited** |
| Code-session login | **runs out 2026-12-30 20:32 (in 1 days)** |
| Context coverage | options usable 0/498 (498 quotes-closed) - insider from SEC 498/498 - earnings variability 437 |

## Coming up

Dates the project has committed to. A past-due line stays until the session that
does it deletes it from `COMING_UP` in `scripts/write_brief.py`.

- 2026-12-28 (**due 1 day ago - still listed**) - The ATM implied volatility's and the put skew's first one-month reading under our own construction (published 2026-11-26): the record counts own_mid readings only, from the 2026-11-27 log; the source's readings are excluded, not spliced. Also re-run `research/measurements/2026-11-26-own-iv-coverage-universe.py` and say whether ours still covers about 418 ATM IVs and 327 skews. `METHODOLOGY_CHANGELOG.md`

## Things that needed attention

- ATTENTION - CLI LOGIN EXPIRES 2026-12-30 20:32 (in 1 days) - after that every scheduled code session fails until the owner runs `claude.cmd auth login` in a terminal and signs in; doing it before then loses nothing.
- Could not read .claude.json to verify trust: Cannot convert the JSON string because a dictionary that was converted from the string contains the duplicated keys 'c:/dev/snowboardpro' and 'C:/dev/snowboardpro'.
- git pull --ff-only failed - main diverged locally. Resolve by hand.
- Could not fast-forward local main to the published brief: hint: Diverging branches can't be fast-forwarded, you need to either:

## What changed in the repo

- `97954b0 data: screener run 2026-12-29 - 498 scored, top: APA HST EG BBY CF`
- `8094203 log: 2026-12-29 owner-run - both loops stood down all of 12-28 on an unpushed merge; repaired, push now retries; lab test race fixed`
- `a5de516 lab test: wait for the chart to stop being redrawn before tapping it`
- `01ba2e0 code loop: a push to main that fails is retried, and one that never lands takes its merge back`
- `943ec66 brief: data run 2026-12-29`
- `7381fbd brief: data run 2026-12-28`
- `e9ed9f9 brief: code session 2026-12-28-midday - SESSION DID NOT RUN`
- `0c0aa48 brief: code session 2026-12-28 - SESSION DID NOT RUN`
- `1c8c121 brief: data run 2026-12-28`
- `0601d10 log: 2026-12-27 13:00 - AMZN's fiscal year dated from 10-Q TTM columns; fixed in both readers`

## The session's own account

> 2026-12-29 (owner-run, 23:25-01:10) - Both loops had stood down all of 2026-12-28 on an unpushed merge: repaired, and the code loop's push now retries and takes its merge back; a lab test race that refused the rerun fixed
> 
> Owner asked: "how did runs go past nights, please make sure they are good to go for the future."
> 
> **Health (rule 8, all five):** last code session ran? **no** - both of 2026-12-28 stopped at "git pull --ff-only failed - main diverged locally" (`logs/nightly-2026-12-28_060001.log`, `..._130000-midday.log`); the last that ran is 2026-12-27 13:00, whose push failed. Data loop published? **no since 2026-12-25** - 2026-12-28 02:00 and 18:00 stopped on the same divergence; a rerun at 00:00 on 2026-12-29 was refused by one page test (below). Evidence base at `1m`: **75 rows, newest 2026-11-24 (35 days, bound 40), 6 effective of 8.** Priority 0: `allow_auto_apply` **false**. Top open roadmap item: **0.13, the Factor Lab** (opened 2026-10-12, 78 days; last advanced 11 days ago, bound 21). Shipped to readers, last 7 days: 5 commits, 2 methodology changes.
> **Tests:** before 4,976 passed, 8 skipped (the repaired `main`); after **4,980 passed, 11 skipped** (7 new in `tests/test_code_push_retry.py`; the three more skips appeared with the refused run as the newest folder in `runs/` - not chased).
> 
> ### The last two weeks, from the logs
> - **Data loop, 2026-12-14..25:** 10 weekdays, 10 published. Two 02:00 runs were refused and published the same day: 12-15 (dropped connection; rerun 02:29) and 12-23 (`test_page_fourth_pass::test_desktop_reporting_soon_shows_the_columns_not_the_phone_line`; the 18:00 retry published).
> - **Code loop, 2026-12-14..27:** 28 sessions, 25 shipped. 12-23 06:00 (gate 1) and 12-24 13:00 (gate 5) were held on their branches and brought in by the next session, as designed. 12-27 13:00 is the one below.
> - **2026-12-28: nothing ran.** Four stand-downs, one cause.
> 
> ### Did
> 1. **The cause.** `logs/nightly-2026-12-27_130001-midday.log`: all five gates passed, the runner merged, and `git push origin main` met "Could not resolve host: github.com" at 14:01:52. One try, then "Push to main failed. Local main is ahead; resolve by hand." Local `main` held 7 commits GitHub did not; the next brief (a commit on `origin/main`) made it a divergence. This is 2026-11-23 again, in the other runner: the data loop was given a retry and a take-back that day and the code loop was not.
> 2. **Repaired by hand.** Merged `origin/main` (4 brief commits, `MORNING_BRIEF.md` only) into local `main`; gates on that tree: 4,976 passed / dry-run passed / payloads parse, 17 detail files present / rehearsal passed (claims 2,628) / clean. Pushed `200c8e6`, tag `good/2026-12-28-owner-main-level`. The 12-27 13:00 session's work (AMZN's fiscal year) is on GitHub now.
> 3. **`scripts/nightly-screener.ps1`: the push is tried 5 times, 60 s apart; one that never lands takes the merge back.** It first asks origin whether the merge arrived. If not, and HEAD is the merge this run just made (first parent = where `main` stood), `git reset -q --keep <that commit>` - never `--hard` - and the gated work stays on its branch, which is pushed. Where the session had committed onto `main` itself, the branch is moved to that work first. If neither is safe it stops as before. **And each run now pushes any local `nightly/*` branch not merged into `main` that origin lacks**, because the health line finds held work by reading `origin/nightly/*` and a merge taken back with no network leaves a branch only here. `tests/test_code_push_retry.py` (7): source pins, and the take-back run on a real repository - the jam reproduced first, then `main` fast-forwards. The script parses (PowerShell's own parser, 0 errors). `CLAUDE.md` (Ship gates) and `prompts/nightly.md` ("Work the gates held back") say what a session does with such a branch.
> 4. **The rerun, and why it was refused.** Started `Screener Data Retry` by hand at 00:00:52 so the run is 2026-12-29's (`logs/datarun-2026-12-29_000052.log`, run `3b698d08da57`). It was the first full run on the 12-26 and 12-27 engine changes: HEALTH: PASS, 498 ranked, prices 498/498 on the 2026-12-28 session, continuity 0.997, filings cross-check ok. **PUBLISHED CLAIMS: FAIL on one test**, `test_lab_reading_and_access::test_a_bar_reading_stays_after_a_tap_on_a_touch_screen`: "Locator.scroll_into_view_if_needed: Element is not attached to the DOM" (`logs/published-claims/fail-20261229_003227.txt`). Not a wrong number: `lab.html` redraws the open chart 120 ms after a `resize`, and a touch viewport is sent one as it loads. **Measured, 8 loads of 8** (`research/measurements/2026-12-29-lab-chart-redraw-after-load.py`): the resize arrives ~125 ms before the test's `_goto` returns and the redrawn chart ~23 ms before it. On a busy machine the redraw lands after, and the test is holding a node the page has thrown away. Fix in the test: `_chart_at_rest` returns once the chart node has gone 400 ms unreplaced. The module then passed 3 of 3 under `-n auto` (36 tests each).
> 5. **Gates on the branch:** 1 - 4,980 passed, 11 skipped (second run; see below). 2 - DRY-RUN PASSED. 3 - `index.html` 1,045,191 bytes, both payloads parse, 17 detail files. 5 - REHEARSAL PASSED from tonight's run, so on the new engine's scores (claims 2,627 passed, 1 skipped; files restored byte for byte). 4 - clean.
> 
> ### Tried and rejected
> - **A first gate 1 run failed once and is recorded, not explained:** `tests/test_page_shell.py::test_the_page_says_nothing_it_cannot_stand_behind_about_a_missing_run`, `Page.wait_for_function: Timeout 30000ms exceeded` at `_at` line 326 - the ranking's first rows did not appear within 30 s on one of the test's ten loads. Then: alone 3 of 3, its module under `-n auto` 26 of 26, the full suite again 4,980 passed. Nothing this branch changes is on that path. Which load, and why 30 s was not enough, is unknown; the next time it fails, read which `brief` it was on.
> - Finishing a failed push at the start of the next run without the gates: a second route onto `main` that the gates do not stand in front of. The branch comes back through a session instead.
> - Starting the rerun at 23:40: it would have crossed midnight, and a run whose folder says one day and whose snapshot may say the next is the one-observation-per-run-date problem. Waited for 00:00.
> - Changing `lab.html` so no redraw follows a load: it would move `ASSET_VERSION` and the page for a fault that is the test's.
> 
> ### Set aside
> - 2026-12-27 13:00 Next 1 (first run under the changes: DTE/XEL revenue, NEE/SRE growth, AMZN's $716.9B and Piotroski 5, tie columns, `scripts/exposure_shift.py` into both 12-27 changelog entries) and Next 2 (XOM's missing 10-K facts): not started - this session was the loops. They need a published run; see the note after the merge.
> - **The CLI login ends 2026-12-30 20:32.** The owner's: `claude.cmd auth login` in a terminal. Every code session after that fails until it is done.
> - Everything the 12-27 entries carried, unchanged.
> 
> ### Next
> 1. If the health line names a branch whose run log ends "Push to main failed 5 times", merge it into your branch first (`prompts/nightly.md`).
> 2. The 12-27 13:00 entry's Next 1 and 2, on the first published run of 2026-12-29.
> 3. Page tests that time out or lose a node under the parallel gate have now cost a run or a gate on 12-23, 12-24 and 12-29. Each was fixed where it broke. A session with nothing better could list every browser test that acts on a chart or a row by position straight after a load and give them the same "at rest" wait.

---

If a run says **refused by its publish gates** or **held back by its gates**, that is the safety
gates working: the live dashboard was left untouched rather than published with bad data.
`logs/` has the detail, and `ROLLBACK.md` covers undoing anything.

<!-- run-status {"date":"2026-12-29","published":true,"v":1} -->
