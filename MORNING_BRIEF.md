# Morning Brief - Thursday 31 December 2026, 13:43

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
| Shipped to readers | 4 commit(s) changed what a reader sees, 5 methodology change(s), in the last 7 days |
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

- `2a497f6 log: 2026-12-31 (13:00) - Sharpe/Sortino equations built, measured, reverted (no row at weight 0); premise corrected`
- `391a4fe Sharpe/Sortino are not owed an equation: at weight 0 the page gives them no row (CLAUDE.md 0.10, lineage wording, history_end claim corrected)`
- `c099adf revert the Sharpe/Sortino terms' measurement scripts with the engine change: the page gives weight-0 metrics no row, so the line would never be seen`
- `e83d019 Revert "wip: Sharpe and Sortino rows show the engine's own division (terms published via ENGINE_KEYS, scoring_schema 18)"`
- `303f08d wip: Sharpe/Sortino terms measured - 500/500 Sharpe offline on the 12-31 run, 12/12 both live; claims caveat no longer counts`
- `e1f0440 wip: Sharpe and Sortino rows show the engine's own division (terms published via ENGINE_KEYS, scoring_schema 18)`
- `285d911 brief: code session 2026-12-31`
- `29dff55 log: 2026-12-31 - the alignment's criterion met on its first run; own-IV first month; brief revenue-source row`
- `3ed981d brief: a Revenue source row - how many stocks Yahoo's annual statement leaves a fiscal year behind (other_year / no_year from the run's own meta)`
- `d356f1c changelog: own IV and skew's first one-month reading (1 effective obs each) and coverage re-run; two COMING_UP dates done`
- `de72e71 changelog: the fiscal-year alignment's criterion met on its first run (12-31); exposure shift on one session`
- `eafe724 brief: data run 2026-12-31`
- `ef967bc data: screener run 2026-12-31 - 498 scored, top: HST APA EG BBY MU`
- `46ef0ce brief: code session 2026-12-30-midday`
- `ad80564 log: 2026-12-30 13:00 - final gate counts`

## The session's own account

> 2026-12-31 (13:00) - QUEUE: CLAUDE.md 0.10's last residual (Sharpe and Sortino equations) built, measured, and reverted - the page gives a weight-0 metric no row, so the line could never be seen; the premise corrected where it was written
> 
> **Health (rule 8, all five):** last code session ran? yes - `logs/nightly-2026-12-31_060000.log` (completed). Data loop published? yes - `logs/datarun-2026-12-31_020000.log` (completed; HEALTH: PASS). Evidence base at `1m`: **79 rows, newest 2026-11-30 (31 days ago, bound 40), 7 effective of 8.** Priority 0: `allow_auto_apply` **false**. Top open roadmap item: **0.13, The Factor Lab** (opened 2026-10-12, **80 days**; standing programme, last advanced **13 days** ago, bound 21 - not late); also open: 0.14, 78 days. Shipped to readers: 4 commits, 5 methodology changes, in the last 7 days. No branch held back.
> **Tests:** before 5,005 passed / 9 skipped / 0 failed; after 5,005 / 9 / 0 (the net diff is three wording edits). Gate 2 dry run OK; gate 3 `index.html` 1,045,191 bytes, payload not in the diff (`node --check` refused by the tool guard here; the runner runs it); gate 5 `rehearse_publish.py --changed-since main` PASSED.
> **Owner queue / rotation:** `git stash list` empty; no open proposal. The 06:00 entry's Next 1 is tomorrow's (Friday, the lab's day - the last retrospective was 12-25, so 01-01 is a lab Friday, not a retrospective) and Next 2 is a watch. Owner items all wait on the owner or on data (as the 06:00 entry says). Research-engine and backtest-v2 queues: nothing left that does not ride with a rebuild. So I took the one named residual in "Current priorities": 0.10's "Sharpe and Sortino ... a session with nothing better may do them".
> 
> ### Did
> - **Built it on the `max_drawdown_1y` pattern** (`e1f0440`): `factor_engine` steps 16b/16c recorded `_sr_ret`, `_sr_rf`, `_sr_vol`, `_so_dd`; `metric_lineage` gained `RECOMPUTE`, `EQUATIONS` and `ENGINE_KEYS` entries; `scoring_schema` 18; a new engine-side test module; the payload tests passed over a payload scored before the terms. **Measured before shipping:** re-scored offline from the 12-31 run's own raw fetch (no Yahoo call), Sharpe's row equation gave the scored value for **500 of 500** stocks, and the run's risk-free rate read back from its Sharpe values was **4.303% for every stock** (the ^IRX read, not the 4.5% fallback). Sortino can't be re-scored offline (the run folder drops `_daily_returns`), so 12 tickers were fetched live: both equations reproduced for **12 of 12**.
> - **Then looked at the page, and reverted.** AAPL's sheet has no Sharpe or Sortino row. `categoryWorkings` (`generate_dashboard.py`, the `if (!(w > 0)) { notUsed.push(m); return; }` line) lists any weight-0 metric by name under "Not used in this score". No preset or bank table weights either one (`presets.py`, `config.yaml`). So the line would never be seen, and the build would have added four figures per stock to the detail files for nothing. `git revert` of the build plus removal of its two measurement scripts (they imported the reverted fields); both commits stay on the branch as the record.
> - **Corrected the premise where it was written:** CLAUDE.md 0.10 now says Sharpe and Sortino are *not owed* an equation, and why (redo only if a weight or preset puts them back on a row). `metric_lineage`'s two "shown for reference" lines now say what the page does. The claim register's `drilldown.history_end` named Sharpe and Sortino rows that don't exist; it now says they have no row. The `drilldown.inputs_rebuild` caveat's "24 metrics" (28 before today) became "every metric in RECOMPUTE", so it can't go stale again.
> 
> ### Evidence / research
> - Measured only: the two re-scores above (numbers here; the scripts were removed with the code they read). No IC or backtest figure used.
> 
> ### Methodology changed
> - None. No weight, metric or value moved; the net diff is wording in CLAUDE.md, `metric_lineage.py` (two `how` strings in the payload's lineage, which nothing on the page displays for a row-less metric) and `claims.py`.
> 
> ### Tried and rejected
> - Sharpe/Sortino equation lines: correct (500/500, 12/12) but invisible - see above. The lesson for the next 0.10-style residual: **open the row on the page before building its arithmetic.** I measured the engine first and the page last, and that cost most of a session.
> 
> ### Set aside
> - 06:00 Next 1 (a lab experiment): tomorrow's job by the rotation; doing it today would only move the clock by a day.
> - 06:00 Next 2 (watch the Revenue source row): a mid-January watch, nothing to do today.
> - Carried, unchanged: book value among mega-caps (a lab Friday's); `plan/industry-view.md` items 3, 6, 7 (owner's call) and 9 (rule 5); fewer-words phase 4, the SEO three and universe phase 2 wait on the owner. The two agent worktrees under `.claude/worktrees/` are not mine to remove (`second-opinion` is live by memory).
> 
> ### Next
> 1. **Friday 2027-01-01 is the lab's day** (not a retrospective: the last was 12-25). One finished experiment keeps 0.13 inside its 21-day bound (last advanced 12-18). The queue's open candidates are in `plan/factor-lab.md`: experiment 7b's large-firm alpha (Cooper, Gulen & Schill Table II Panel C, on the 2x3 size-by-investment file) needs no new paper; `EarningsSurprise` still has no open copy of Foster, Olsen & Shevlin (1984).

---

If a run says **refused by its publish gates** or **held back by its gates**, that is the safety
gates working: the live dashboard was left untouched rather than published with bad data.
`logs/` has the detail, and `ROLLBACK.md` covers undoing anything.

<!-- run-status {"date":"2026-12-31","published":true,"v":1} -->
