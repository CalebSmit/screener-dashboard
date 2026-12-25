# Morning Brief - Friday 25 December 2026, 06:36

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
| Shipped to readers | 6 commit(s) changed what a reader sees, 0 methodology change(s), in the last 7 days |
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

- `2748fb8 log: 2026-12-25 retrospective`
- `ca5c3a7 retro: process docs - the parser lesson, the claims-gate transcript, running records`
- `a54db7a retro: the claims gate keeps a failed run's whole output (tracebacks)`
- `4148076 retro: one comment-aware reader of $DataArtifacts - an apostrophe had cut three derived checks short`
- `628a58e brief: data run 2026-12-25`
- `4fdba2e data: screener run 2026-12-25 - 498 scored, top: APA HST EG BBY MPC`
- `d121f91 brief: code session 2026-12-24-midday`
- `fae4532 brief: code session 2026-12-24`
- `81c12c0 log: 2026-12-24 06:00 - bucketing step 3`
- `5a9aa62 docs: bucketing step 3 - plan progress, inventory, CLAUDE.md front-end entry, owner item`
- `ad9fc99 wip: page tests wait for the open stock's bucket, not every bucket`
- `c72acb3 wip: lineage test reads a removed shard as absent`
- `3b626de wip: tests for per-bucket detail files - split, sweep, install, staged check, fold, and the page fetching only its buckets`
- `7e0716c wip: bucketing step 3 - one detail file per bucket, named in first paint; runners, gates and fixtures read every shard`
- `b44aee6 brief: data run 2026-12-24`

## The session's own account

> 2026-12-25 - RETROSPECTIVE. Every slot started and the product moved; an apostrophe in a comment had silently cut three derived checks short; a gate that threw its tracebacks away
> 
> **Health (rule 8, all five):** last code session ran? **held back by its gates (work kept on its branch, not on main)** - `logs/nightly-2026-12-24_130001-midday.log` (gate 5: the claims gate failed `tests/test_page_shell.py::test_the_page_says_nothing_it_cannot_stand_behind_about_a_missing_run`). Data loop published? yes - `logs/datarun-2026-12-25_020001.log` (completed; HEALTH: PASS). Evidence base at `1m`: 75 rows, newest `run_date` 2026-11-24 (**31 days** ago, bound 40), **6** effective observations of 8 needed. Priority 0: `allow_auto_apply` **false**. Top open roadmap item: **0.13, The Factor Lab** (age **74 days**; last advanced **7 days** ago, bound 21); also open: 0.14, 72 days. Shipped to readers: 9 commits changed what a reader sees, 0 methodology changes, in the last 7 days. **Held back, not on main:** `origin/nightly/2026-12-24` (4 commits, bucketing step 4).
> **Tests:** runner's baseline GREEN on arrival (4,955 passed / 8 skipped). After: **4,964 passed / 8 skipped / 0 failed** (4:44; +9, the two new test sets). Gate 2 dry run passed. Gate 5 `rehearse_publish.py --changed-since origin/main` **PASSED** (page tests; claims gate 2,625 passed; files restored byte for byte). Gate 3: payload byte-identical to `main` (`node --check` refused in this shell; the runner's gate 3 is the parse). Gate 4 clean after the commits.
> **Rotation:** retrospective (last one 2026-12-11, 14 days). The held-back branch is left to today's 13:00 slot (Set aside says why).
> 
> ### Retrospective findings
> - **Sessions reviewed: 37 entries, 2026-12-11 (13:00) to 2026-12-24 (13:00)** - 28 scheduled (every slot in the window), 9 owner-run (all between 12-13 evening and 12-15 afternoon; none after).
> - **Genuinely valuable: 24 | Low-marginal: 4 | Failed gates: 2** (12-23 06:00, gate 1 - a phone tap racing the sheet header's fold, fixed and merged by 13:00; 12-24 13:00, gate 5 - still held). **0 of 28 slots failed to start** (previous windows: 15 of ~43, 2 of 14, 6 of 27). Data loop: **2 of 11 02:00 runs refused** (12-15 a dropped connection inside a page test, 12-23 a test that assumed some company reports within 7 days over the holidays) - **both a correct page refused for a test's premise, both republished the same day** (an owner rerun at 02:29; the 18:00 retry). The first per-bucket publish (12-25 02:00) did everything the 12-24 entry's Next 1 asked: `DETAIL FILES: PASS (17 named, 17 present)`, `dashboard_detail.js` deleted in the data commit, the live site serving the run 92 s after the push, a clean tree.
> - **Watchdog vs logs:** agreed on every day. Both refused days were rescued after the watchdog's check (moved past the 18:00 retry on 12-11), and it reported success, which was correct.
> 
> 1. **What fraction was valuable?** ~24 of 28 scheduled. **The good ones:** 12-11 13:00 (filed revenue read on published runs; the revenue owner item closed), 12-12..12-17 (fewer-words phase 3, an owner item, six sessions, finished), 12-14 06:00/13:00 (commodity exposure researched from literature and practice, the proposal reworded and built the same day), 12-16 06:00 (synthesis found the commodity card's Valuation sentence false for APA, ranked #1), 12-18 (lab experiment 21, second-read), 12-21 (the form of profitability - real research, JKP mega-cap measurements, weights kept), 12-22 06:00 (why the #1 stock is scored without revenue: twelve stocks' causes from primary SEC data), 12-23 both (a refusal fixed at its root; a gate-1 race measured to the frame and fixed), 12-24 06:00 (bucketing step 3: an untouched page's detail fetch 1,016 KB -> 52 KB). **Low-marginal:** the last commodity-link verification batches (12-19 13:00, 12-20 both) - by then each batch rechecked links a second reader had already passed, and few changed; and 12-22's XOM fix, built, refused by a guard test, reverted, proposed, then refused the same afternoon - the process working, but a session spent reaching "no".
> 2. **Which day earns its place?** Monday (2 of 2 real notes, cited, both concluding "keep" from evidence) and Tuesday (2 of 2 found a defect a reader would hit) clearly. Wednesday: 12-16 real; 12-23 had nothing to synthesise and gave way correctly. **Thursday Build has had no methodology change to build two weeks running** (12-17, 12-24) and fell to the queue both times. Not a defect - the research said "keep" - but it is why "0 methodology changes" has read the same for 15 days. No rotation change: a day that falls through to the queue honestly is the rule working.
> 3. **Evidence standard:** holding. No methodology change since 12-10; the two research notes cite primary papers with effect sizes and t-statistics (Ball et al. 2015/2016, Soliman, JKP data) and say where literature and practice disagree; the XOM proposal was refused rather than widened past a guard test.
> 4. **What keeps going wrong?** **Browser tests whose verdict depends on timing, failing only inside the parallel gates** - 12-19 and 12-24 (`test_page_shell.py`, two different tests), 12-23 (`test_phone_pass.py`). The 12-23 one was solved because gate 1 keeps its whole output; **the two `test_page_shell` failures were each written up as "unreproduced flake, cause unknown" because the claims gate printed only the FAILED lines and threw the traceback away.** Fixed below. The suspect in `test_page_shell.py` is easy to see - `page.wait_for_timeout(400)` then `assert len(page.brief_requests) == 1` (~line 501), a fixed wait under load - but with no traceback that is a hypothesis for the next session, not a finding.
> 5. **Closer to "the place to look before buying or selling"?** For *what should I look at* and *should I buy this*: yes, measurably - a stock's sheet says what its business is tied to with a sourced sentence, the Methodology reads in far fewer words, a phone fetches 52 KB instead of 1 MB to open a sheet, and the #1 stock's missing revenue is explained. For *should I sell* and *how much*: no movement, and none is due - the hold band's width waits on 8 disjoint windows (~2027-04), and the evidence base is 6 of 8 effective `1m` observations. The blocker is time, not effort.
> 6. **Blind spot: the parsers of the runners' own files.** Seven modules read `$DataArtifacts` with seven regexes, and nothing checked that any of them still saw the whole list. On 12-24 a comment inside the array gained an apostrophe ("a swept file's deletion"); every reader that kept comments in paired it with the next quote and lost `dashboard_detail_*.js` and every entry after it - `signals.json`, `factor_vol_history.csv`, `improvement`, the `data/` files. Measured today: `tests/test_health_reads_every_shard.py` still found five `.js` names and passed, so the glob branch written *that same day* for the new files never ran; `tests/test_live_site_check.py`'s `[\w./-]+` could never see a glob at all; and the retrospective's own `scripts/retro_artifact_coverage.py` printed "s deletion" and a dozen commas as artifacts. Nothing published wrongly (the comment-stripping readers - the claims gate, the parse gate, signals - were unaffected, and the 12-25 run checked out), but a derived rule had narrowed and no test could say so. The fifth lesson in a new place: **a derivation is only as wide as its parser.**
> 
> ### Process changes made
> - **`scripts/runner_lists.py`** - one reader of the runners' literal lists: strips PowerShell comments, then raises on an entry that is not path-like or an entry count that differs from the array's lines. `tests/test_health_reads_every_shard.py`, `tests/test_live_site_check.py` (which now checks the glob against `check_live_site.BROWSER_GLOBS`) and `scripts/retro_artifact_coverage.py` use it. **`tests/test_runner_lists.py`** (6): the last entry is read; three kinds of comment (the 12-24 apostrophe, quotes with parentheses, a block comment) leave the result unchanged; a bad entry raises; and a module that regex-reads `$DataArtifacts = @(` without stripping comments or using this parser fails (checked against the pre-fix module: it would have been named).
> - **The claims gate keeps a failed run's whole output.** `check_published_claims.py`, on FAIL or PRESENTATION ONLY, writes `logs/published-claims/fail-<stamp>.txt` (gitignored) and prints its path, so it lands in the 02:00 log and in gate 5's `.gate5.txt`. A write failure prints a line and never changes the verdict. 3 tests in `tests/test_published_claims_gate.py`, and a module fixture so no test writes into the real `logs/`.
> - **`prompts/nightly.md`** "Work the gates held back": names the transcript, and an unreproduced failure is logged with what its traceback said - "flake, cause unknown" is not a finding while the traceback exists.
> - **`prompts/retrospective.md`**: a ninth row in the score table and a one-line lesson; the running records (slots, refusals, CLAUDE.md length, the split, the watchdog) brought up to date.
> - **`CLAUDE.md`**: one sentence under the ship gates pointing at `runner_lists.py` and the transcript folder; a stale clause removed from 0.13 ("18 and 19 have had theirs"). 1,051 lines on arrival; nothing under Open is closed (3 and 6 are partly built and still open).
> 
> ### Flagged for the owner
> - **The CLI login ends 2026-12-30 20:32** (the 02:00 brief has said so for two days). From then **every scheduled code session fails** until `claude.cmd auth login` is run; the data loop does not need it and keeps publishing. A session cannot do this.
> - **The commodity-ties item took ~11 scheduled and 7 owner sessions in two weeks.** It is finished to a high standard (150 links, each sourced and second-read), but the last batches rechecked work already checked. If a different balance with the other open items (fewer-words phase 4, the SEO three, universe expansion) is wanted, `OWNER_FOCUS.md` is where to say so - nothing in the routine rebalances an owner item by itself.
> - No gate weakened or argued against.
> 
> ### Set aside
> - **`origin/nightly/2026-12-24` (held back, gate 5):** not merged here. Its failure has no traceback (the reason for the change above), and merging would make today's process fix wait on an unexplained page test. Today's 13:00 slot inherits it per `prompts/nightly.md`; a repeat failure will now carry its traceback.
> - 12-24 06:00 Next 1 (read the 12-25 data run for the new lines): **done** above - all present.
> - 12-24 06:00 Next 2 (bucketing step 4): the held-back branch's own work.
> - Carried, unchanged: DTE/XEL revenue concepts (a Monday's research), the French-file refresh (January), book value among mega-caps (a lab Friday's), `plan/industry-view.md` items 2, 3, 6, 7, 9; fewer-words phase 4 and the SEO three wait on the owner.
> 
> ### Next
> 1. **The held-back branch** `origin/nightly/2026-12-24`: merge it and run gate 5. If `test_page_shell.py` fails again, read `logs/published-claims/fail-*.txt` first; the suspect is the fixed `wait_for_timeout(400)` before `assert len(page.brief_requests) == 1` (~line 501), and the same pattern at ~line 521. If it passes, record that it did not reproduce.
> 2. Bucketing step 4's remainder, per that branch's entry.

---

If a run says **refused by its publish gates** or **held back by its gates**, that is the safety
gates working: the live dashboard was left untouched rather than published with bad data.
`logs/` has the detail, and `ROLLBACK.md` covers undoing anything.

<!-- run-status {"date":"2026-12-25","published":true,"v":1} -->
