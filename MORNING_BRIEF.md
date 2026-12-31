# Morning Brief - Thursday 31 December 2026, 06:39

Written automatically after each run. Newest state only - the full
history is in `NIGHTLY_LOG.md`.

## At a glance

| | |
|---|---|
| Data run (2 AM) | **completed** - last ran today |
| Code session (latest) | **completed** - last ran today |
| Dashboard data from | 2026-12-31 02:00 |
| Stocks scored | 498 |
| With a price | 498/498 |
| With an analyst target | 496/498 |
| Top 5 | HST, APA, EG, BBY, MU |
| Ranking's lean on growth | -0.042 (within the review's +-0.05 band; 2026-10-13 read -0.009) |
| Shipped to readers | 3 commit(s) changed what a reader sees, 5 methodology change(s), in the last 7 days |
| Evidence for weight changes | 7 of 8 needed at the 1m horizon (79 rows, but overlapping windows are not independent; 215 rows across all horizons), newest 1m run date 2026-11-30 (31 days ago, bound 40) |
| Context signals | up to 2 effective observations of 8 needed. Not enough for a t-statistic yet. |
| Inputs vs SEC filings | total assets 463/463 within 0.5%; operating cash flow 448/451 within 0.5%; net income 436/462 within 0.5%; market value 448/486 within 5%; 42 scored a quarter behind a filing over 30 days old; 1 with no filing in the cache for 165 days; filings cached 2 days ago |
| Revenue source | **SEC filings** - Yahoo served none for 503 of 503; **17** read a fiscal year behind their newest 10-K, because Yahoo's annual statement has not added it (A, ADI, AMAT, AVGO, BDX, CIEN and 11 more); 1 with no 10-K for Yahoo's year, fiscal-year revenue empty (CLX) |
| Top 25, worth a look | HST (#1: net income 1.29x after-tax operating income); BBY (#4: a period behind its filings); MU (#5: revenue 27% off the filing, a period behind its filings); CF (#8: net income 15% off the filing); DXCM (#9: operating cash flow 36% off the filing); EXPE (#10: equity 6.2% of assets); PSX (#11: net income 1.28x after-tax operating income); ES (#12: a period behind its filings) |
| Data run timing | **19 min** total; slowest `fetch.tickers` 638 s, `fetch.retry` 142 s, `snapshot` 96 s; **48 tickers rate-limited** |
| Code-session login | 2027-01-27 18:43 (27 days) |
| Context coverage | options usable 415/498 (83 quotes-closed) - insider from SEC 498/498 - earnings variability 439 |

## Things that needed attention

- Could not read .claude.json to verify trust: Cannot convert the JSON string because a dictionary that was converted from the string contains the duplicated keys 'c:/dev/snowboardpro' and 'C:/dev/snowboardpro'.

## What changed in the repo

- `29dff55 log: 2026-12-31 - the alignment's criterion met on its first run; own-IV first month; brief revenue-source row`
- `3ed981d brief: a Revenue source row - how many stocks Yahoo's annual statement leaves a fiscal year behind (other_year / no_year from the run's own meta)`
- `d356f1c changelog: own IV and skew's first one-month reading (1 effective obs each) and coverage re-run; two COMING_UP dates done`
- `de72e71 changelog: the fiscal-year alignment's criterion met on its first run (12-31); exposure shift on one session`
- `eafe724 brief: data run 2026-12-31`
- `ef967bc data: screener run 2026-12-31 - 498 scored, top: HST APA EG BBY MU`
- `46ef0ce brief: code session 2026-12-30-midday`
- `ad80564 log: 2026-12-30 13:00 - final gate counts`
- `c051b60 research engine: ledger rerun after the factor_engine fetch edit (34 rows; every number unchanged, only the code hash)`
- `521f9b5 brief: the alignment's first-run check is due 2026-12-31`
- `96c1bdd log: 2026-12-30 13:00 - the fiscal-year proposal ACCEPTED, amended (18 stocks)`
- `78baff2 filed revenue: the published-page test accepts the dated year sentences (is_page_sentence); inventory`
- `4d611c2 methodology: a filed fiscal-year revenue is read for the year the run's other annual lines are on (proposal ACCEPTED, amended: 18 stocks, not 1)`
- `b29de64 wip: read the filed fiscal year the run's other annual lines are on (_stmt_date_annual)`
- `d4bdcb1 brief: code session 2026-12-30`

## The session's own account

> 2026-12-31 - BUILD: the fiscal-year alignment checked on its first run (criterion met, exposure shift on one session), the own-IV record's first month read, and a brief row counting the stocks Yahoo leaves a year behind
> 
> **Health (rule 8, all five):** last code session ran? yes - `logs/nightly-2026-12-30_130001-midday.log` (completed). Data loop published? yes - `logs/datarun-2026-12-31_020000.log` (completed; HEALTH: PASS). Evidence base at `1m`: **79 rows, newest 2026-11-30 (31 days ago, bound 40), 7 effective of 8.** Priority 0: `allow_auto_apply` **false**. Top open roadmap item: **0.13, The Factor Lab** (opened 2026-10-12, **80 days**; standing programme, last advanced **13 days** ago, bound 21 - not late); also open: 0.14, 78 days. Shipped to readers: 4 commits, 5 methodology changes, in the last 7 days. No branch held back.
> **Tests:** before 4,997 passed / 9 skipped / 0 failed; after 5,005 passed / 9 skipped / 0 failed (+8, the brief row). Gate 2 dry run OK; gate 3 `index.html` 1,045,191 bytes, no page or payload file in the diff; gate 5 `rehearse_publish.py --changed-since main` PASSED.
> **Owner queue / rotation:** `git stash list` empty; no owner marker; no open proposal. Owner items unchanged (they wait on the owner or on data). Thursday's build: the week's research justified the 12-30 alignment, built yesterday at 13:00, so today's work was its pre-written check (the brief's "Coming up" for today), the overdue 12-28 date, and the 13:00 session's Next 2 - the build.
> 
> ### Did
> - **The fiscal-year alignment's pre-written criterion: met on its first run** (run `ed9891f4c920`). (1) The run's state names 17 `other_year` + CLX `no_year`; `2026-12-30-yahoo-annual-column-dates.py --all` at 06:15 today shows exactly the same 18 more than 10 days apart. (2) New `research/measurements/2026-12-31-alignment-first-run.py` rewires the run's own raw fetch with and without `_stmt_date_annual` (no Yahoo call, so it reproduces from the run folder): fiscal-year fields move for exactly those 18, no twelve-month or quarter field moves, no other stock's Beneish, F-score, 3-year growth, revenue growth or operating leverage differs, and the 18 as scored equal the rule's metrics. Not reverted; recorded under the 12-30 changelog entry.
> - **Exposure shift, holding the closing session fixed** (`2026-12-31-alignment-rescored.py` / `.json`, the 12-22 XOM rescoring's method; controls K1 and K2 pass). `exposure_shift.py` between the 12-30 and 12-31 pages would mix the change with a day of markets, so the 12-31 run was re-scored under the old rule instead. Growth lean -0.0419 -> -0.0425; every category within 0.002; ranking Spearman 0.99982; largest move COR 290 -> 247; HPQ leaves the top 25 (25 -> 35), TRV enters.
> - **On the page** (headless, 1440 and 375px, no page errors): AVGO's 3-year growth row shows $63.9B / $33.2B = 24.4% with "Its fiscal-year revenue is for the year ending 2025-11-02 ... its 10-K for the year ending 2026-11-01 is filed"; CLX's fiscal-year rows are empty and say why. The 375px sheet header lays out normally.
> - **The 12-28 date (three days overdue): own IV and skew's first one-month reading.** `context_eval` on 53 logs: 11-27 -> 12-29, ATM IV IC +0.334 (n 391), skew +0.320 (n 218); one effective observation each, of 8. Coverage re-run on the 12-30 refresh: ours 386 ATM IVs of 454 (85%; was 86%), 289 skews (65%; was 68%). Skew negative for 32.9% of ours (13.8% on 11-25) - read, not interpreted. Recorded under the 2026-11-26 changelog entry. Both `COMING_UP` lines retired.
> - **Built: a "Revenue source" row in the morning brief** (`write_brief.revenue_source`, 8 tests on fixtures). It reads the published run's own `meta.json` and says how many stocks are read a fiscal year behind their newest 10-K because Yahoo's annual statement hasn't added it. Today: 17 (A, ADI, AMAT, AVGO, BDX, CIEN and 11 more), plus CLX with no 10-K for Yahoo's year. If Yahoo's annual statements are frozen, this count climbs in February as December year-ends file.
> 
> ### Evidence / research
> - Measured only: the scripts above, on the run folder and today's Yahoo census. No new literature (a check of a change already sourced: Beneish 1999, Piotroski 2000, per the 12-30 entry). No IC or backtest figure used for any decision; the context-eval ICs are recorded as the record's first point, nothing more.
> 
> ### Methodology changed
> - None. Two read-back paragraphs in `METHODOLOGY_CHANGELOG.md` (under 2026-12-30 and 2026-11-26).
> 
> ### Tried and rejected
> - `scripts/exposure_shift.py` between the 12-30 and 12-31 pages: it would mix the change with a session of prices; the offline re-score on one session is the cleaner comparison.
> 
> ### Set aside
> - None of the 13:00 entry's Next left: 1 and 2 done here.
> - Carried, unchanged: book value among mega-caps (a lab Friday's); `plan/industry-view.md` items 3, 6, 7 (owner's call) and 9 (rule 5); fewer-words phase 4, the SEO three and universe phase 2 wait on the owner.
> - Two agent worktrees under `.claude/worktrees/` (`reverent-visvesvaraya-4ca236`, 12-29; `second-opinion`, touched 12-30 22:27). They may be owner sessions' work in progress, so a scheduled session does not remove them; whoever made them should.
> 
> ### Next
> 1. **Tomorrow is a Friday, the lab's day** (last retrospective? check the 13-day rule first). The lab last advanced 13 days ago; one finished experiment keeps it inside its 21-day bound.
> 2. Watch the brief's new "Revenue source" row: if the `other_year` count has not fallen by mid-January (none of the 17 updating), Yahoo's annual statements are frozen and the February 10-K season will push it into the hundreds. Not a problem for the rule, but worth a note in the 0.14 record.

---

If a run says **refused by its publish gates** or **held back by its gates**, that is the safety
gates working: the live dashboard was left untouched rather than published with bad data.
`logs/` has the detail, and `ROLLBACK.md` covers undoing anything.

<!-- run-status {"date":"2026-12-31","published":true,"v":1} -->
