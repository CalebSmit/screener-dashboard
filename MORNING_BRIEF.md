# Morning Brief - Friday 11 December 2026, 02:47

Written automatically after each run. Newest state only - the full
history is in `NIGHTLY_LOG.md`.

## At a glance

| | |
|---|---|
| Data run (2 AM) | **completed** - last ran today |
| Code session (latest) | **completed** - last ran today |
| Dashboard data from | 2026-12-11 01:35 |
| Stocks scored | 498 |
| With a price | 498/498 |
| With an analyst target | 496/498 |
| Top 5 | HST, APA, MPC, EG, EXPE |
| Ranking's lean on growth | -0.001 (within the review's +-0.05 band; 2026-10-13 read -0.009) |
| Shipped to readers | 27 commit(s) changed what a reader sees, 1 methodology change(s), in the last 7 days |
| Evidence for weight changes | 6 of 8 needed at the 1m horizon (67 rows, but overlapping windows are not independent; 177 rows across all horizons), newest 1m run date 2026-11-10 (31 days ago, bound 40) |
| Context signals | up to 2 effective observations of 8 needed. Not enough for a t-statistic yet. |
| Inputs vs SEC filings | total assets 458/458 within 0.5%; operating cash flow 444/445 within 0.5%; net income 432/456 within 0.5%; market value 449/486 within 5%; 28 scored a quarter behind a filing over 30 days old; 2 with no filing in the cache for 165 days; filings cached 0 days ago |
| Top 25, worth a look | HST (#1: net income 1.29x after-tax operating income); EXPE (#5: equity 6.2% of assets); PSX (#8: net income 1.28x after-tax operating income); BBY (#9: a period behind its filings); CF (#11: net income 15% off the filing); NTAP (#12: a period behind its filings); TPR (#13: equity 5.2% of assets); DXCM (#16: operating cash flow 36% off the filing) |
| Data run timing | **24 min** total; slowest `fetch.tickers` 649 s, `fetch.sec_roe_history` 245 s, `fetch.retry` 143 s; **47 tickers rate-limited** |
| Code-session login | 2026-12-30 20:32 (19 days) |
| Context coverage | options usable 457/498 (41 quotes-closed) - insider from SEC 498/498 - earnings variability 439 |

## Coming up

Dates the project has committed to. A past-due line stays until the session that
does it deletes it from `COMING_UP` in `scripts/write_brief.py`.

- 2026-12-14 (in 3 days) - If the 02:00 run is still refused because Yahoo serves no "Total Revenue", the owner's choice falls due: publish without the four revenue inputs, or keep waiting (OWNER_FOCUS.md 2026-12-08 item). If the series came back, close that item instead. `research/2026-12-08-yahoo-stopped-returning-total-revenue.md`
- 2026-12-15 (in 4 days) - Decide the year-to-date-column proposal (score a stock on the filed twelve months when its operating cash flow provably counts part of a year twice): re-run `research/measurements/2026-11-17-ytd-signature-history.py`; section 7's four conditions were written before any further page was read. Its status line reads WAITING, not OPEN, until then. `research/2026-11-17-ytd-in-a-quarterly-column.md`
- 2026-12-15 (in 4 days) - Re-run the filing cross-check's range table over the runs from 2026-11-18 (`research/measurements/2026-11-17-filing-crosscheck-range.py`); promote total assets, equity and operating cash flow to a gate at 25 only if each stayed <= 5 on every one. The 2026-11-16 re-run was NOT met (operating cash flow 10; section 6). Read section 7 first: the check cannot see 20 companies whose filings the SEC's record stopped carrying, and the rule is unchanged by that. `research/2026-10-14-yahoo-vs-sec.md`

## Things that needed attention

- Network not ready (attempt 1/10). Waiting 30s...
- Network not ready (attempt 2/10). Waiting 30s...
- Network not ready (attempt 3/10). Waiting 30s...
- Network not ready (attempt 4/10). Waiting 30s...
- Repo is held by data loop (PID 7344). Waiting up to 60 min - running both loops at once corrupts git's index.

## What changed in the repo

- `d92faed NIGHTLY_LOG 2026-12-11: gate figures`
- `78f0cec NIGHTLY_LOG 2026-12-11: retrospective - the watchdog's hour, the detail-file race as a class, the lab's clock, CLAUDE.md trimmed`
- `741e14a The lab's clock counts experiments, not upkeep; retrospective prompt's running records`
- `5d9a7e6 CLAUDE.md 1076 -> 1030: item 3's December chronology and the built revenue route move to DECISIONS.md`
- `ba2fb46 A browser module that opens a sheet waits for the detail file or says why`
- `806284d Watchdog runs after the 18:00 data retry, not an hour before it`
- `f940793 brief: data run 2026-12-11`
- `eb04fd4 data: screener run 2026-12-11 - 498 scored, top: HST APA MPC EG EXPE`
- `f459744 NIGHTLY_LOG 2026-12-10 (owner-run, near midnight): after the merge`
- `6165679 NIGHTLY_LOG 2026-12-10 (owner-run, near midnight): ship gates`
- `46516ed The Methodology's long paragraphs open from their bold leads (plan phase 2)`
- `1f27bad NIGHTLY_LOG 2026-12-10 (owner-run, late night): after the merge`
- `28027cd NIGHTLY_LOG 2026-12-10 (owner-run, late night): ship gates`
- `5abbfc1 The Methodology folds at every width; each category is its own heading (plan phase 1)`
- `10c6351 NIGHTLY_LOG 2026-12-10 (owner-run, night): the merge's commit and the marker's time`

## The session's own account

> 2026-12-11 - RETROSPECTIVE. The watchdog judged each day an hour before the retry that could still publish it; a panel sweep that never read the detail file; the detail-file race closed as a class; the lab's clock counted upkeep
> 
> **Health (rule 8, all five):** last code session ran? yes - `logs/nightly-2026-12-10_130001-midday.log`
> (completed). Data loop published? yes - `logs/datarun-2026-12-11_013331.log` (completed; HEALTH: PASS; the
> filed-revenue switch on, 503 of 503 stocks without Yahoo revenue). Evidence base at `1m`: **67 rows, newest
> `run_date` 2026-11-10 (31 days ago, bound 40), 6 effective** of 8. Priority 0: `allow_auto_apply` **false**.
> Top open roadmap item: **0.13, the Factor Lab** (opened 2026-10-12, **age 60 days**; a standing programme,
> last advanced **16 days** ago by the corrected count below, bound 21); also open 0.14 (58 d). Shipped to
> readers: 27 commits, 1 methodology change in the last 7 days.
> **Tests:** runner baseline **4832 passed / 1 skipped** (green). Final-tree figures under "Gates".
> **Started 01:50, not 06:00:** the PC restarted at about 01:30, the logon triggers fired the data run at
> 01:33 and this session at 01:50, and the session waited on the repo lock until the data run finished at
> 02:06, as designed. No owner-session marker; no stash.
> 
> ### Retrospective findings
> 
> - **Sessions reviewed: 38 log entries, 2026-11-27 13:00 to 2026-12-10 (near midnight) - 21 scheduled,
>   17 owner-run.** **6 of 27 scheduled slots never started**: 11-29 06:00 and 13:00 stood down for a day
>   after the 11-28 13:00 session hit the 5-hour limit, and all four weekend slots of 12-05/06 found no
>   DNS. The PC had restarted at about 02:00 Saturday, and the network did not come back until Sunday
>   night. **3 held back by their gates**: 11-30 13:00 (gate 1, the detail-file race) and both 12-02
>   sessions (Smart App Control blocked pyarrow, 150 red).
> - **Genuinely valuable: 21 of 21 scheduled, 17 of 17 owner-run | Churn: 0 | Failed gates: 3** (above).
>   **Red baselines: 7 of 21 sessions**: 11-28 (a true defect, "−0.00%"), 11-30 06:00 (the health line's
>   live-log tests, true), 11-30 13:00 and 12-01 (the detail-file race, plus two true track-record
>   defects), 12-02 x2 (Smart App Control), 12-09 (unlabelled; a true pyarrow defect). Every session noticed
>   and fixed its red baseline first.
> - **Data loop: 4 of 10 weekday 02:00 runs refused.** On 12-03 the page was right and the test was wrong:
>   `test_club_readiness` needed a flagged stock in the top 50, and the data moved (no code change exposed
>   it, the `premise->red` row again, in a test older than the row). The owner fixed it overnight and the
>   18:00 retry published. On **12-08, 12-09 and 12-10 the refusals were correct**: Yahoo stopped serving
>   Total Revenue and four weighted metrics were empty for every stock. The site stayed on the 12-07 page
>   for about 2.5 days. Three stand-ins were refused by criteria written before each measurement, and the
>   filings route went from measured (12-08, owner) to second-read (12-09 06:00) to accepted (12-09 13:00)
>   to built and published (12-10 06:00, retry 18:29). The gates held under a real source outage, and the
>   fix came through the evidence route with no criterion moved.
> 
> **1. What fraction produced something valuable?** All of it. The best scheduled work: the Track record was
> wrong three ways (12-01: a split booked as an 86% loss, a day lost per rebalance, a list with no return
> counted as one), the Quality note (12-07, 8 DOIs, decided and built by 13:00), and the revenue outage
> handled end to end in three days. Universe-expansion phase 1 took first paint from 693 to 427 KB. The
> owner's 17 sessions shipped most of what a reader sees: "Fewer words" across four surfaces, 25 phone rows,
> the survivorship test. **One honest qualification:** seven scheduled sessions (12-02..12-08) went to the
> owner's "fix the measuring instrument" item (share counts, class shares, tag gaps, point-in-time GICS,
> the registrant rule). Each was done to the standard, and **after every rebuild the answer did not move**.
> ...

---

If a run says **refused by its publish gates** or **held back by its gates**, that is the safety
gates working: the live dashboard was left untouched rather than published with bad data.
`logs/` has the detail, and `ROLLBACK.md` covers undoing anything.

<!-- run-status {"date":"2026-12-11","published":true,"v":1} -->
