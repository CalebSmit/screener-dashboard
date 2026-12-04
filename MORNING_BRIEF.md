# Morning Brief - Friday 04 December 2026, 14:06

Written automatically after each run. Newest state only - the full
history is in `NIGHTLY_LOG.md`.

## At a glance

| | |
|---|---|
| Data run (2 AM) | **completed** - last ran today |
| Code session (latest) | **completed** - last ran today |
| Dashboard data from | 2026-12-04 02:00 |
| Stocks scored | 499 |
| With a price | 499/499 |
| With an analyst target | 497/499 |
| Top 5 | EXPE, HST, APA, VLO, MPC |
| Ranking's lean on growth | -0.016 (within the review's +-0.05 band; 2026-10-13 read -0.009) |
| Shipped to readers | 11 commit(s) changed what a reader sees, 0 methodology change(s), in the last 7 days |
| Evidence for weight changes | 6 of 8 needed at the 1m horizon (63 rows, but overlapping windows are not independent; 163 rows across all horizons), newest 1m run date 2026-11-03 (31 days ago, bound 40) |
| Context signals | up to 1 effective observations of 8 needed. Not enough for a t-statistic yet. |
| Inputs vs SEC filings | total assets 459/459 within 0.5%; operating cash flow 445/446 within 0.5%; net income 433/457 within 0.5%; market value 452/487 within 5%; 24 scored a quarter behind a filing over 30 days old; 1 with no filing in the cache for 165 days; filings cached 0 days ago |
| Top 25, worth a look | EXPE (#1: equity 6.2% of assets); HST (#2: net income 1.29x after-tax operating income); DXCM (#8: operating cash flow 36% off the filing); PSX (#10: net income 1.28x after-tax operating income); NTAP (#11: a period behind its filings); BBY (#13: a period behind its filings); TPR (#21: equity 5.2% of assets) |
| Data run timing | **20 min** total; slowest `fetch.tickers` 600 s, `snapshot` 173 s, `fetch.retry` 133 s; **34 tickers rate-limited** |
| Code-session login | 2026-12-30 20:32 (26 days) |
| Context coverage | options usable 467/499 (32 quotes-closed) - insider from SEC 499/499 - earnings variability 440 |

## Coming up

Dates the project has committed to. A past-due line stays until the session that
does it deletes it from `COMING_UP` in `scripts/write_brief.py`.

- 2026-12-04 (**today**) - The expected move's first one-month reading: readings before 2026-11-04 recorded no price and are excluded, not spliced. (The ATM volatility and the skew restart under our own construction from the 2026-11-27 log - see 2026-12-28.) `METHODOLOGY_CHANGELOG.md`
- 2026-12-15 (in 11 days) - Decide the year-to-date-column proposal (score a stock on the filed twelve months when its operating cash flow provably counts part of a year twice): re-run `research/measurements/2026-11-17-ytd-signature-history.py`; section 7's four conditions were written before any further page was read. Its status line reads WAITING, not OPEN, until then. `research/2026-11-17-ytd-in-a-quarterly-column.md`
- 2026-12-15 (in 11 days) - Re-run the filing cross-check's range table over the runs from 2026-11-18 (`research/measurements/2026-11-17-filing-crosscheck-range.py`); promote total assets, equity and operating cash flow to a gate at 25 only if each stayed <= 5 on every one. The 2026-11-16 re-run was NOT met (operating cash flow 10; section 6). Read section 7 first: the check cannot see 20 companies whose filings the SEC's record stopped carrying, and the rule is unchanged by that. `research/2026-10-14-yahoo-vs-sec.md`

## What changed in the repo

- `1a29dec NIGHTLY_LOG 2026-12-04 (13:00): gate results`
- `0e95c7f test_overfitting: pin each PBO sentence's era on distinct readings of its own, not on the ledger happening to hold three`
- `0aa8d29 NIGHTLY_LOG 2026-12-04 (13:00): sector proposal accepted and built, rerun, stop-verdict fix`
- `0833716 Note section 9 (the rerun), plan 8(e) BUILT and item 6 DONE, CLAUDE.md priority 3, owner item paragraph`
- `8be70fc Research page: the stop-loss verdict names a period spent halted in cash instead of reading it as a cut drawdown`
- `4b7b5a3 Research engine rerun on point-in-time GICS peer groups: 33 rows, report`
- `09d2cb0 Research engine refuses an arm it cannot measure before running it (plan item 6, queued 2026-11-05)`
- `8018a25 Backtest v2 ranks each month within that month's GICS sector (8(e) proposal ACCEPTED by its second reader)`
- `2c3615f brief: code session 2026-12-04`
- `bc99df0 NIGHTLY_LOG 2026-12-04: gate results`
- `6bc5d12 NIGHTLY_LOG 2026-12-04: research-engine 8(e) measured, proposal OPEN`
- `919b3e0 Plan, project rules, owner queue: research-engine 8(e) measured, proposal waiting for a second reader`
- `e37a594 Note: backtest v2's sector labels against point-in-time GICS - 7.5% of stock-months in another peer group (11.1% in 2012-2019); proposal OPEN`
- `dec14f4 wip: measure backtest v2's sector labels against point-in-time GICS (research-engine 8(e))`
- `a8c875e brief: data run 2026-12-04`

## The session's own account

> 2026-12-04 (13:00) - QUEUE. The morning's sector proposal ACCEPTED by its second reader and built: backtest v2 now ranks each month within that month's GICS sector. Rerun: the answer did not move. It exposed a cliff in the stop-loss rule, which the research page had misreported
> 
> **Health (rule 8, all five):** last code session ran? yes - `logs/nightly-2026-12-04_060001.log` (completed). Data loop published? yes - `logs/datarun-2026-12-04_020001.log` (completed; HEALTH: PASS). Evidence base at `1m`: 6 of 8 needed at the 1m horizon (63 rows, but overlapping windows are not independent; 163 rows across all horizons), newest 1m run date 2026-11-03 (31 days ago, bound 40). Priority 0: `allow_auto_apply` **false**. Top open roadmap item: **0.13, The Factor Lab** (age **53 days**; a standing programme, last advanced **9 days** ago per `plan/factor-lab.md` (bound 21)); also open: 0.14 51d. Shipped to readers: 11 commit(s) changed what a reader sees, 0 methodology change(s), in the last 7 days.
> **Tests:** before 4,711 passed / 1 failed / 1 skipped (parallel). The failure was
> `test_page_shell.py::...[America/New_York]` with `net::ERR_NO_BUFFER_SPACE` (Windows socket buffers
> under the parallel run). It passed 4/4 alone, so it is a flake, not a defect. After: see Ship gates.
> **Owner queue / rotation:** the morning entry's Next 1 was to decide the OPEN proposal in
> `research/2026-12-04-pit-sector-labels.md` as its second reader. That sits under the owner's
> instrument item, the top open item in `OWNER_FOCUS.md`. Taken. No stash, no held-back branch, no
> other open proposal. The Factor Lab is not deferred: it last advanced 9 days ago (bound 21).
> 
> ### Did
> - **Decided the proposal: ACCEPTED** (note section 8). I checked before deciding rather than taking
>   the note's word:
>   - **Code.** In `rank_month`, `Sector` drives only the percentile peer groups (plus an empty
>     exclusion list and a display column), so relabelling cannot switch a weight profile.
>   - **The live engine.** It does overwrite Yahoo's sector with GICS (`factor_engine.py` ~4909).
>   - **Counts.** An independent recount of the joint A/B/C table reproduces 5,127. The two
>     identical 3,623s in 2012-2019 are a real coincidence: 454 stock-months on each off-diagonal.
> - **Built it.**
>   - The labels are a committed file, `research/experiments/pit_sectors.json` (41 KB), built from
>     cached revisions only by `research/measurements/2026-12-04-pit-sectors-build.py`. The builder
>     sits there because `scripts/` may not import backtest_v2; the extended build set that
>     precedent.
>   - `backtest_v2.with_pit_sectors` substitutes the labels at rank time in `build_month` and in
>     `v2_experiments.load_months`.
>   - The file is in `DATA_SOURCES` **and** `SOURCES_READ_AT_RUN`, so a relabel stales every row.
>   - **All five pre-written criteria pass** (`tests/test_pit_sectors.py`, 18 tests): (a) 5,127
>     relabelled, exactly the note's figure; (b) GICS names only; (c) Fiserv 134/42; (d) nine
>     reclassification checks; (e) 5,653 admitted extended stock-months, 0 disagreements.
> - **Registered the expectation, committed it (8018a25) and only then reran** all 33 rows
>   (`--jobs 4`, ~16 min) and the report (4b7b5a3).
>   - **Expectation (1) held.** The baseline IC moved 0.05 / 0.03 / 0.01 of its standard error.
>     Still 0 of 27 alternatives better or worse.
>   - **Expectation (2) did not fully hold.** `orthogonalised-categories` held out: t 2.15 -> 1.98.
>     The stop-loss evaluation's 2020-2026 halves also changed (below).
> - **Found and fixed a false sentence on the public research page.**
>   - What happened: the stopped rule's March 2020 month took it to 73.8% of peak (75.1% before),
>     past the 25% drawdown halt. A halted rule buys nothing, the stops had already put everything in
>     cash, and cash earns nothing, so it stayed in cash for 78 months.
>   - What the page then said: `research_page.stop_verdict` turned this into "the stop cut ... the
>     deepest fall in 2020 - mid-2023 and mid-2023 - 2026" and "Turnover rose as predicted, to
>     1.4x / 0.2x / 0.0x".
>   - The fix: a period the arm spent mostly halted is now named and judged neither way, and "rose as
>     predicted" is said only when turnover actually rose. Test added; claim `research.stop_verdict`
> ...

---

If a run says **refused by its publish gates** or **held back by its gates**, that is the safety
gates working: the live dashboard was left untouched rather than published with bad data.
`logs/` has the detail, and `ROLLBACK.md` covers undoing anything.

