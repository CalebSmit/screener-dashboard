# Morning Brief - Thursday 24 December 2026, 02:25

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
| Code session (latest) | **completed** - last ran today |
| Dashboard data from | 2026-12-24 02:00 |
| Stocks scored | 498 |
| With a price | 498/498 |
| With an analyst target | 496/498 |
| Top 5 | HST, APA, EG, BBY, MPC |
| Ranking's lean on growth | -0.039 (within the review's +-0.05 band; 2026-10-13 read -0.009) |
| Shipped to readers | 13 commit(s) changed what a reader sees, 0 methodology change(s), in the last 7 days |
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

## What changed in the repo

- `3379752 data: screener run 2026-12-24 - 498 scored, top: HST APA EG BBY MPC`
- `9863e7f brief: data run 2026-12-23`
- `9ebe87c data: screener run 2026-12-23 - 498 scored, top: HST APA EG BBY EXPE`
- `96e69f4 brief: code session 2026-12-23-midday`
- `c3a8cc7 log: 2026-12-23 (13:00) - held-back branch merged; phone summary tap race measured and fixed`
- `9e4d869 tests: let the sheet header fold before the phone summary tap`
- `4389613 brief: code session 2026-12-23`
- `78038b3 nightly 2026-12-23: data-loop refusal fixed; bucketing step 2 (detail loader per bucket); log, plan, inventory, owner item`
- `3c77646 wip: detail loader keeps its state per bucket (universe-expansion phase 1, step 2)`
- `6c55771 tests: Reporting soon checks widen the window - the 12-23 run had no report within 7 days`
- `f8140ce brief: data run 2026-12-23`

## The session's own account

> 2026-12-23 (13:00) - QUEUE: the gates held back the 06:00 branch on one phone test; the cause measured (a tap racing the sheet header's fold) and fixed in the test, the branch merged in
> 
> **Health (rule 8, all five):** last code session ran? **held back by its gates (work kept on its branch, not on main)** - `logs/nightly-2026-12-23_060000.log` (held back by its gates (work kept on its branch, not on main): Run finished with failing gates - see above.). Data loop published? **no** - `logs/datarun-2026-12-23_020001.log` (refused by its publish gates (published-claims check failed); HEALTH: PASS). Evidence base at `1m`: 6 of 8 needed at the 1m horizon (73 rows, but overlapping windows are not independent; 195 rows across all horizons), newest 1m run date 2026-11-20 (33 days ago, bound 40). Priority 0: `allow_auto_apply` **false**. Top open roadmap item: **0.13, The Factor Lab** (age **72 days**; a standing programme, last advanced **5 days** ago per `plan/factor-lab.md` (bound 21)); also open: 0.14 70d. Shipped to readers: 13 commit(s) changed what a reader sees, 0 methodology change(s), in the last 7 days. **Held back by the gates, not on main:** `origin/nightly/2026-12-23` (3 commits, newest: nightly 2026-12-23: data-loop refusal fixed; bucketing step 2 (detail loader per bucket); ) - see prompts/nightly.md, "Work the gates held back".
> **Tests:** before: the runner's 06:00 baseline GREEN (4,926 passed / 1 skipped); the 06:00 gate 1 on its branch 1 failed / 4,929 passed. After (this branch, the 06:00 work merged in): **4,930 passed / 1 skipped / 0 failed** (5:00). Gate 2 dry run passed (it rewrote `sp500_tickers.json`, restored, not committed). Gate 3: the three payload files parse, `index.html` 1,043,857 bytes. Gate 5 `rehearse_publish.py --changed-since origin/main` **PASSED** (page tests, claims gate, files restored byte for byte). Gate 4 clean.
> **Owner queue / rotation:** held-back work first, as the prompt orders - and it is also the stalled data loop: the morning's fix for the 02:00 refusal is on the held-back branch, so the 18:00 retry cannot publish today unless this branch merges. `git stash list` empty; no open proposals (`write_brief.open_proposals()` = []); `1m` newest 33 days, inside 40.
> 
> ### Did
> - **Why the gates held back the 06:00 branch, measured.** Gate 1 failed `tests/test_phone_pass.py::test_on_a_phone_the_summary_folds_two_groups_and_never_read_with_care`: after `page.click("#summary-more-m")` the button still read "Show what changed and context", `aria-expanded` false. It had never failed in any earlier log. Alone it passed 6 of 6; with the phone, navigation and bucket-loader modules at `-n 12` it passed 4 of 4; under 8x CPU throttling 3 of 3. Hypotheses ruled out by measurement: a redraw after the detail promise (the loader redraws synchronously *before* `settleDetailWaiters`, and nothing ever removes `sm-open`); the context file landing late (holding it blocks `load`, so it is always there first); the web font's swap (the button sits at 1,720px with the font and without it - the fallback is metric-matched). **The cause:** scrolling the sheet's body past 140px folds its header one animation frame later (`sheetCompact`), and that moved the button **161px up against its 44px height** (`{sync: [565, false], twoFrames: [404, true]}`). `page.click` scrolls, computes a point, then dispatches; on the loaded gate machine the fold landed in between. Tapping the pre-fold point reproduces the gate's exact state deterministically (`aria-expanded` false); after the fix the same tap opens it. Bucketing step 2 did not cause it - it changed the sheet's timing at most.
> - **Fixed in the test, not the page:** `tests/phone.py` gains `bring_into_view(page, selector)` (scroll into view, wait two frames for the fold, re-centre), called before the tap. The tap stays a real pointer event at the button's settled position, so the test still checks the button is reachable. A reader taps after scrolling, not mid-scroll, so the page has no defect here.
> - **Merged `origin/nightly/2026-12-23` into this branch** (the 02:00-refusal fix for the Reporting soon tests and bucketing step 2), so the runner judges both again with this fix. Nothing redone.
> 
> ### Evidence / research
> - None needed: a test defect, reproduced deterministically and then passing. Probes kept out of the repo (throwaway scripts in the temp folder).
> 
> ### Methodology changed
> - None.
> 
> ### Tried and rejected
> - Clicking through `element.click()` in `page.evaluate` (the module's helpers do that elsewhere): it would pass, but it would stop checking that a tap reaches the button. Waiting for the fold keeps the real tap.
> - Applying the helper to every `page.click` inside the sheet (about 15 across `test_dashboard_browser`, `test_drilldown_reading`, `test_sheet_round_three`, `test_case_against` and others): none has a recorded failure, and the fold moves content only on the first scroll past 140px. Left alone. **If another sheet tap ever fails with the target unchanged, this is the first suspect** - use `phone.bring_into_view`.
> 
> ### Set aside
> - 06:00 Next 1, bucketing step 3 (many files): the morning marked it for a 06:00 session. It touches both runners' specs, `rehearse_publish` and the claims gate in one commit, and a red gate on it would strand the 02:00-refusal fix again and cost today's 18:00 retry. So this branch ships small.
> - 06:00 Next 2, confirm the 18:00 retry published 12-23: it has not run yet. Inherited by tomorrow's 06:00 session (`logs/datarun-2026-12-23_180000.log`, the brief).
> - Carried, unchanged from the 06:00 entry: DTE/XEL revenue concepts (a Monday's), the French-file refresh (January), book value among mega-caps (a lab Friday's), `plan/industry-view.md` items 2, 3, 6, 7, 9; fewer-words phase 4 and the SEO three wait on the owner.
> 
> ### Next
> 1. **Confirm the 18:00 retry published 12-23** - if this branch merged, it carries the Reporting soon fix; if the retry was refused again, read its claims-gate output before anything else.
> 2. **Bucketing step 3, many files** (`plan/universe-expansion.md` phase 1) - a 06:00 session, per the 06:00 entry's Next 1.

---

If a run says **refused by its publish gates** or **held back by its gates**, that is the safety
gates working: the live dashboard was left untouched rather than published with bad data.
`logs/` has the detail, and `ROLLBACK.md` covers undoing anything.

<!-- run-status {"date":"2026-12-24","published":true,"v":1} -->
