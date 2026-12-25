# Morning Brief - Friday 25 December 2026, 13:45

Written automatically after each run. Newest state only - the full
history is in `NIGHTLY_LOG.md`.

## Coming up, only you can do it: the Claude CLI login runs out 2026-12-30 20:32 (in 5 days)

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
| Dashboard data from | 2026-12-25 02:00 |
| Stocks scored | 498 |
| With a price | 498/498 |
| With an analyst target | 496/498 |
| Top 5 | APA, HST, EG, BBY, MPC |
| Ranking's lean on growth | -0.045 (within the review's +-0.05 band; 2026-10-13 read -0.009) |
| Shipped to readers | 8 commit(s) changed what a reader sees, 0 methodology change(s), in the last 7 days |
| Evidence for weight changes | 6 of 8 needed at the 1m horizon (75 rows, but overlapping windows are not independent; 203 rows across all horizons), newest 1m run date 2026-11-24 (31 days ago, bound 40) |
| Context signals | up to 2 effective observations of 8 needed. Not enough for a t-statistic yet. |
| Inputs vs SEC filings | total assets 457/457 within 0.5%; operating cash flow 443/444 within 0.5%; net income 431/455 within 0.5%; market value 445/484 within 5%; 38 scored a quarter behind a filing over 30 days old; 3 with no filing in the cache for 165 days; filings cached 7 days ago - **see the ATTENTION note below** |
| Top 25, worth a look | HST (#2: net income 1.29x after-tax operating income); BBY (#4: a period behind its filings); EXPE (#6: equity 6.2% of assets); ES (#8: a period behind its filings); DXCM (#9: operating cash flow 36% off the filing); CF (#11: net income 15% off the filing); PSX (#12: net income 1.28x after-tax operating income); NTAP (#25: a period behind its filings) |
| Data run timing | **22 min** total; slowest `fetch.tickers` 671 s, `context.options_pass` 180 s, `fetch.retry` 122 s; **38 tickers rate-limited** |
| Code-session login | **runs out 2026-12-30 20:32 (in 5 days)** |
| Context coverage | options usable 397/498 - insider from SEC 498/498 - earnings variability 437 |

## Coming up

Dates the project has committed to. A past-due line stays until the session that
does it deletes it from `COMING_UP` in `scripts/write_brief.py`.

- 2026-12-28 (in 3 days) - The ATM implied volatility's and the put skew's first one-month reading under our own construction (published 2026-11-26): the record counts own_mid readings only, from the 2026-11-27 log; the source's readings are excluded, not spliced. Also re-run `research/measurements/2026-11-26-own-iv-coverage-universe.py` and say whether ours still covers about 418 ATM IVs and 327 skews. `METHODOLOGY_CHANGELOG.md`

## Things that needed attention

- ATTENTION - CLI LOGIN EXPIRES 2026-12-30 20:32 (in 5 days) - after that every scheduled code session fails until the owner runs `claude.cmd auth login` in a terminal and signs in; doing it before then loses nothing.
- Could not read .claude.json to verify trust: Cannot convert the JSON string because a dictionary that was converted from the string contains the duplicated keys 'c:/dev/snowboardpro' and 'C:/dev/snowboardpro'.

## What changed in the repo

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
- `d121f91 brief: code session 2026-12-24-midday`
- `9e4fa03 log: 2026-12-24 13:00 test counts`
- `ce0a7c5 docs+log: bucketing step 4 - Reporting soon's Last quarter from first paint`
- `ebc651d wip: rebuild the page for the Reporting copy`
- `5c7392c wip: Reporting soon's Last quarter from a first-paint copy (bucketing step 4)`

## The session's own account

> 2026-12-25 (13:00) - QUEUE: the gates' held-back branch (12-24 13:00, bucketing step 4) merged and its gate-5 failure fixed at the likely cause; then experiment 20's second reading
> 
> **Health (rule 8, all five):** last code session ran? yes - `logs/nightly-2026-12-25_060000.log` (completed). Data loop published? yes - `logs/datarun-2026-12-25_020001.log` (completed; HEALTH: PASS). Evidence base at `1m`: 75 rows, newest `run_date` 2026-11-24 (**31 days** ago, bound 40), **6** effective of 8. Priority 0: `allow_auto_apply` **false**. Top open roadmap item: **0.13, The Factor Lab** (age **74 days**; a standing programme, last advanced **7 days** ago, bound 21); also open: 0.14, 72 days. Shipped to readers: 8 commits, 0 methodology changes, in the last 7 days. **Held back:** `origin/nightly/2026-12-24` - merged into this branch today (below).
> **Tests:** the runner's baseline GREEN. After the merge and the fix: **4,969 passed / 8 skipped / 0 failed** (4:57; +5 from the merged branch's new module). Gate 2 dry run passed. Gate 5 `rehearse_publish.py --changed-since origin/main` **PASSED twice** (after the merge, and after the fix: page tests, claims gate, files restored byte for byte). Gate 3: every payload file byte-identical to `main` (`node --check` refused in this shell; the runner's gate 3 is the parse); `index.html` ~1 MB and equal to what the generator builds (`scripts/rebuild_page.py`: no diff after the merge). Gate 4 clean.
> **Owner queue / rotation:** `git stash list` empty. No open proposals. The 06:00 retrospective's Next 1 (the held-back branch) and Next 2 (bucketing step 4's remainder - none: the step was finished on that branch) are both done. No owner item is actionable without the owner (fewer-words phase 4, the SEO three, universe phase 2). Then 0.13: the lab's Friday went to the retrospective, so the one lab task that fits a 13:00 slot and was owed - **experiment 20 has never had its second reader** - was taken.
> 
> ### Did
> - **Merged `origin/nightly/2026-12-24`** (bucketing step 4: Reporting soon's last quarter from a first-paint copy, so in earnings season the panel fetches nothing instead of all 17 detail files, ~1 MB). The only conflict was `NIGHTLY_LOG.md` (both entries kept, in date order); the auto-merged `index.html`/`dashboard.html` equal the generator's output.
> - **Its gate-5 refusal** (`test_page_shell.py::test_the_page_says_nothing_it_cannot_stand_behind_about_a_missing_run`, claims gate, 12-24 13:39): **did not reproduce** - gate 5 passed on the merged tree before any change. **No traceback exists** for it: the claims gate began keeping one only with this morning's retrospective, and the 12-24 `.gate5.txt` holds only the FAILED line. So this is the cause the code supports, not a confirmed one: the test asserted `len(page.brief_requests) == 1` after a bare `wait_for_timeout(400)` from page load, and nothing makes the page's brief request happen inside 400 ms under the parallel gate - the one assertion in the test that fails on timing alone. **Fixed:** the test now pumps until the route has seen the request (`_wait_for_brief_request`, bounded by `WAIT`), then gives the handler 400 ms to (not) write. A page-side signal was tried first and rejected: Chromium's resource timing records no entry for a routed answer (the first version timed out). The final block's `wait_for_timeout(400)` then `brief_requests == []` was left: a negative assertion, which a slow machine can only make pass, not fail. `tests/test_page_shell.py` 26/26. If it ever fails again, `logs/published-claims/fail-*.txt` will now say which line.
> - **Experiment 20's second reading** (Ang, Hodrick, Xing & Zhang 2006; built 11-25 13:00, never second-read). `research/2026-11-25-lab-idiosyncratic-volatility.md` section 9; script `research/measurements/2026-12-25-lab-idiosyncratic-volatility-second-reading.py` + `.json`, which does not import `factor_lab` (zipfile/csv, numpy, statsmodels HAC). NBER refused the paper today (403, not worked around); the Wayback copy of the same address is byte-identical to the first reader's (sha256 `1edc3dfb...`). Table VI Panel B (PDF p. 50): **all six reference figures exact**. Recomputed: the five means 1.0721 / 1.0990 / 1.2497 / 1.2488 / 0.7565, gap -0.3156 (t -1.182), so 3 of 6 within, the same three; the after-the-paper gaps (+0.09, -0.27, +0.24); **all six alpha rows** of sections 5b and 8 to the published decimals (e.g. -0.562 t -4.07; -0.519 t -1.91). `1c9aa54` (13:07) precedes the result (13:10) and no later commit moved a figure or tolerance. Published article: doi.org and Wiley both 403 - not obtained. **Nothing needed correcting.** Plan row 6 records it; row 7e's stale "still open: a second reader" (Mohanram, done 11-07) corrected. The Progress bullet says "not an experiment", so the lab clock stays at 7 days (checked).
> 
> ### Evidence / research
> - The second reading above: Ang, A., R. J. Hodrick, Y. Xing and X. Zhang (2006), "The cross-section of volatility and expected returns", *JF* 61(1), 259-299, doi:10.1111/j.1540-6261.2006.00836.x - read as NBER w10852 (2004); the published article not read.
> 
> ### Methodology changed
> - None.
> 
> ### Tried and rejected
> - Waiting on resource timing (`performance.getEntriesByType('resource')`) as the page-side "brief answered" signal: no entry is recorded for a Playwright-routed response; timed out at 8 s.
> - A sweep of all 53 `wait_for_timeout` calls in the browser tests: most are negative waits or settle after a positive wait; auditing them is not one session's bounded item, and without a traceback for the other `test_page_shell` failure (12-19) there is no evidence which ones race.
> 
> ### Set aside
> - Retrospective Next 1 and 2: done (above).
> - Carried, unchanged: DTE/XEL revenue concepts (a Monday's), the French-file refresh (January's first Friday, 2027-01-01), book value among mega-caps (a lab Friday's), `plan/industry-view.md` items 2, 3, 6, 7, 9; fewer-words phase 4, the SEO three and universe phase 2 wait on the owner.
> - The 12-19 `test_page_shell` failure the retrospective also named: no traceback, not reproduced, and not the test fixed here - left until a failure carries its transcript.
> 
> ### Next
> 1. **The lab's next Friday (2027-01-01) is also the first Friday of the month**: the library refresh (`python factor_lab.py --fetch --build`) is owed; an experiment too if time allows. `EarningsSurprise` still has no open copy of Foster, Olsen & Shevlin (1984); check before choosing.
> 2. **The CLI login ends 2026-12-30 20:32** - the owner's to renew (`claude.cmd auth login`); sessions after it will fail until then. Nothing a session can do.

---

If a run says **refused by its publish gates** or **held back by its gates**, that is the safety
gates working: the live dashboard was left untouched rather than published with bad data.
`logs/` has the detail, and `ROLLBACK.md` covers undoing anything.

<!-- run-status {"date":"2026-12-25","published":true,"v":1} -->
