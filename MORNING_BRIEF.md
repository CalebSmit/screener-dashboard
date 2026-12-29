# Morning Brief - Tuesday 29 December 2026, 06:50

Written automatically after each run. Newest state only - the full
history is in `NIGHTLY_LOG.md`.

## At a glance

| | |
|---|---|
| Data run (2 AM) | **failed** - last ran today |
| Code session (latest) | **held back by its gates (work kept on its branch, not on main)** - last ran today |
| Dashboard data from | 2026-12-29 01:04 |
| Stocks scored | 498 |
| With a price | 498/498 |
| With an analyst target | 496/498 |
| Top 5 | APA, HST, EG, BBY, CF |
| Ranking's lean on growth | -0.054 (OUTSIDE the review's +-0.05 band; 2026-10-13 read -0.009) |
| Shipped to readers | 5 commit(s) changed what a reader sees, 2 methodology change(s), in the last 7 days |
| Evidence for weight changes | 6 of 8 needed at the 1m horizon (78 rows, but overlapping windows are not independent; 210 rows across all horizons), newest 1m run date 2026-11-27 (32 days ago, bound 40) |
| Context signals | up to 2 effective observations of 8 needed. Not enough for a t-statistic yet. |
| Context coverage | options usable 0/498 (498 quotes-closed) - insider from SEC 498/498 - earnings variability 437 |

## Coming up

Dates the project has committed to. A past-due line stays until the session that
does it deletes it from `COMING_UP` in `scripts/write_brief.py`.

- 2026-12-28 (**due 1 day ago - still listed**) - The ATM implied volatility's and the put skew's first one-month reading under our own construction (published 2026-11-26): the record counts own_mid readings only, from the 2026-11-27 log; the source's readings are excluded, not spliced. Also re-run `research/measurements/2026-11-26-own-iv-coverage-universe.py` and say whether ours still covers about 418 ATM IVs and 327 skews. `METHODOLOGY_CHANGELOG.md`

## Things that needed attention

- Could not read .claude.json to verify trust: Cannot convert the JSON string because a dictionary that was converted from the string contains the duplicated keys 'c:/dev/snowboardpro' and 'C:/dev/snowboardpro'.
- GATE 1 tests: FAIL (=========================== short test summary info =========================== FAILED tests/test_page_shell.py::test_a_slow_payload_is_said_to_be_loading_and_the_note_leaves_when_it_lands 1 failed, 4983 passed, 13 skipped, 413 warnings in 282.94s (0:04:42))
- full output: C:\Users\smitc\OneDrive\Documents\Screener\logs\nightly-2026-12-29_060000.gate1.txt
- GATE 1 attribution: 1 new, 0 inherited from a main that was already red.
- new: tests/test_page_shell.py::test_a_slow_payload_is_said_to_be_loading_and_the_note_leaves_when_it_lands
- GATE 5 note: ENGINE CHANGED since run f2a81806952d was scored (sec_fundamentals.py): this rehearsal shows the new page code on that run's old scores, so the next 02:00 run is the first to put the new scores before the claims gate. A page branch keyed on a new payload field needs a test that sets the field in the browser (prompts/nightly.md, section 4).
- SHIP GATES FAILED: tests. Not merging.
- Work pushed to nightly/2026-12-29 for inspection. origin/main verified clean (reverted if the earlier push had reached it).
- Run finished with failing gates - see above.

## What changed in the repo

- `e42b225 log: 2026-12-29 owner-run - after the merge: the 01:04 data run published`
- `8445375 brief: data run 2026-12-29`
- `97954b0 data: screener run 2026-12-29 - 498 scored, top: APA HST EG BBY CF`
- `8094203 log: 2026-12-29 owner-run - both loops stood down all of 12-28 on an unpushed merge; repaired, push now retries; lab test race fixed`
- `a5de516 lab test: wait for the chart to stop being redrawn before tapping it`
- `01ba2e0 code loop: a push to main that fails is retried, and one that never lands takes its merge back`
- `943ec66 brief: data run 2026-12-29`
- `7381fbd brief: data run 2026-12-28`
- `e9ed9f9 brief: code session 2026-12-28-midday - SESSION DID NOT RUN`
- `0c0aa48 brief: code session 2026-12-28 - SESSION DID NOT RUN`
- `1c8c121 brief: data run 2026-12-28`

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
> 
> **After the merge (01:35).** Merged `f2c5bbb`, tag `good/2026-12-29-owner-push-retry`. Reran the data loop at 01:04 (`logs/datarun-2026-12-29_010404.log`, run `f2a81806952d`): HEALTH: PASS, PUBLISHED CLAIMS: PASS (2,627 passed, 1 skipped), signals written (40 names, 8 gates), published 01:30, "Live site: serving this run", "Data loop complete" 01:33. So 2026-12-29 has its run and the 02:00 task will find the day done. It is the first published run on the 12-26 and 12-27 engine changes - Next 2 above can start from it. Local `main` = `origin/main`, tree clean, marker removed.

---

If a run says **refused by its publish gates** or **held back by its gates**, that is the safety
gates working: the live dashboard was left untouched rather than published with bad data.
`logs/` has the detail, and `ROLLBACK.md` covers undoing anything.

<!-- run-status {"date":"2026-12-29","published":true,"v":1} -->
