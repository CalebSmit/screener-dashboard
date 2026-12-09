# Morning Brief - Wednesday 09 December 2026, 02:23

Written automatically after each run. Newest state only - the full
history is in `NIGHTLY_LOG.md`.

## At a glance

| | |
|---|---|
| Data run (2 AM) | **refused by its publish gates (health check)** - last ran today |
| Code session (latest) | **completed** - last ran today |
| Dashboard data from | 2026-12-07 02:00 |
| Stocks scored | 499 |
| With a price | 499/499 |
| With an analyst target | 497/499 |
| Top 5 | EXPE, HST, VLO, APA, EG |
| Ranking's lean on growth | -0.013 (within the review's +-0.05 band; 2026-10-13 read -0.009) |
| Shipped to readers | 15 commit(s) changed what a reader sees, 0 methodology change(s), in the last 7 days |
| Evidence for weight changes | 6 of 8 needed at the 1m horizon (64 rows, but overlapping windows are not independent; 165 rows across all horizons), newest 1m run date 2026-11-04 (35 days ago, bound 40) |
| Context signals | up to 1 effective observations of 8 needed. Not enough for a t-statistic yet. |
| Inputs vs SEC filings | total assets 456/456 within 0.5%; operating cash flow 442/443 within 0.5%; net income 430/454 within 0.5%; market value 448/483 within 5%; 26 scored a quarter behind a filing over 30 days old; 3 with no filing in the cache for 165 days; filings cached 5 days ago |
| Top 25, worth a look | HST (#1: net income 1.29x after-tax operating income); EXPE (#4: equity 6.2% of assets); PSX (#8: net income 1.28x after-tax operating income); NTAP (#10: a period behind its filings); TPR (#11: equity 5.2% of assets); BBY (#12: a period behind its filings); DXCM (#13: operating cash flow 36% off the filing); CF (#14: net income 15% off the filing); ES (#24: a period behind its filings) |
| Data run timing | **23 min** total; slowest `fetch.tickers` 600 s, `snapshot` 348 s, `fetch.retry` 159 s; **45 tickers rate-limited** |
| Code-session login | 2026-12-30 20:32 (21 days) |
| Context coverage | options usable 422/499 (77 quotes-closed) - insider from SEC 499/499 - earnings variability 438 |

## Waiting for a decision

A session researched these, proposed a change and left it for review. The next
session decides and records why; you can also answer in `OWNER_FOCUS.md`.

- **read every stock's revenue from its SEC filings while Yahoo serves no "Total Revenue" for the universe** - open 1 day - `research/2026-12-08-revenue-from-the-filings.md`

## Coming up

Dates the project has committed to. A past-due line stays until the session that
does it deletes it from `COMING_UP` in `scripts/write_brief.py`.

- 2026-12-14 (in 5 days) - If the 02:00 run is still refused because Yahoo serves no "Total Revenue", the owner's choice falls due: publish without the four revenue inputs, or keep waiting (OWNER_FOCUS.md 2026-12-08 item). If the series came back, close that item instead. `research/2026-12-08-yahoo-stopped-returning-total-revenue.md`
- 2026-12-15 (in 6 days) - Decide the year-to-date-column proposal (score a stock on the filed twelve months when its operating cash flow provably counts part of a year twice): re-run `research/measurements/2026-11-17-ytd-signature-history.py`; section 7's four conditions were written before any further page was read. Its status line reads WAITING, not OPEN, until then. `research/2026-11-17-ytd-in-a-quarterly-column.md`
- 2026-12-15 (in 6 days) - Re-run the filing cross-check's range table over the runs from 2026-11-18 (`research/measurements/2026-11-17-filing-crosscheck-range.py`); promote total assets, equity and operating cash flow to a gate at 25 only if each stayed <= 5 on every one. The 2026-11-16 re-run was NOT met (operating cash flow 10; section 6). Read section 7 first: the check cannot see 20 companies whose filings the SEC's record stopped carrying, and the rule is unchanged by that. `research/2026-10-14-yahoo-vs-sec.md`

## Things that needed attention

- Run is DEGRADED. Refusing to publish.
- Run discarded by health check - the live dashboard is unchanged.
- GATE 5 note: ENGINE CHANGED since run d6b47dd892a7 was scored (run_screener.py): this rehearsal shows the new page code on that run's old scores, so the next 02:00 run is the first to put the new scores before the claims gate. A page branch keyed on a new payload field needs a test that sets the field in the browser (prompts/nightly.md, section 4).

## What changed in the repo

- `2e3421d NIGHTLY_LOG 2026-12-08 (late evening): the follow-up's gate 1`
- `4dd33be CLAUDE.md priority 1: the revenue routes as they stand tonight; NIGHTLY_LOG: after the merge`
- `4b3d08b NIGHTLY_LOG 2026-12-08 (late evening): ship gates`
- `13ee426 Revenue from the filings, measured on the ranking: all three pre-written criteria hold; proposed with three conditions, not built`
- `198799a Filed revenue, rescored: the rule, the controls and the criterion, committed before the comparison is run`
- `c22103b NIGHTLY_LOG 2026-12-08 (evening): ship gates`
- `0f2e667 Phone ranking opens on 25 rows, then fifty at a time (owner, 2026-12-08: "Yes, 25 rows")`
- `b27ea2f brief: data run 2026-12-08`
- `0fa54e3 brief: code session 2026-12-08-midday`
- `a7ce6d4 NIGHTLY_LOG 2026-12-08 (13:00): the registrant rule built, five criteria met, research page corrected`
- `0a979e1 Docs: the registrant rule is built (CLAUDE.md priority 3, plan/backtest-v2.md, OWNER_FOCUS progress)`
- `46f1064 Registrant rule built: presample and extended months rebuilt, all 34 ledger rows rerun, five criteria met`
- `6fd55ca wip: research engine rerun on the rebuilt presample months (32 of 34 rows)`
- `fcf5c6a wip: research page states the survivorship test's first result beside a rerun on rebuilt months`
- `3d069d9 wip: research page reads the second reading of the rebuilt months and accounts for the duplicates it no longer has`

## The session's own account

> 2026-12-08 (owner-run, late evening) - "keep making improvements tonight before the next session": the data loop is the stalled thing, so the filings route for revenue was measured on the ranking. All three pre-written criteria hold; proposed, not built
> 
> **Health (rule 8, all five):** last code session ran? yes - `logs/nightly-2026-12-08_130000-midday.log` (completed). Data loop published? **no** - `logs/datarun-2026-12-08_180001.log` (refused by its publish gates (health check); no HEALTH: PASS line). Evidence base at `1m`: 6 of 8 needed at the 1m horizon (64 rows, but overlapping windows are not independent; 165 rows across all horizons), newest 1m run date 2026-11-04 (34 days ago, bound 40). Priority 0: `allow_auto_apply` **false**. Top open roadmap item: **0.13, The Factor Lab** (age **57 days**; a standing programme, last advanced **4 days** ago per `plan/factor-lab.md` (bound 21)); also open: 0.14 55d. Shipped to readers: 14 commit(s) changed what a reader sees, 0 methodology change(s), in the last 7 days.
> 
> Owner-run, 22:29 to about 23:20 CST, `logs/.owner-session` held and removed at the end. The fourth
> session of the day; it reverses nothing the others decided. **Yahoo still served no "Total Revenue"
> at 22:29** (AAPL, MAR, JPM, MRNA), so the 02:00 run of 2026-12-09 will be refused again unless that
> changes overnight. A stalled data loop outranks everything else (`CLAUDE.md`, "The two loops"), and
> the one route nobody had measured was the one the owner's option (b) depends on.
> 
> ### Did
> 
> **`research/2026-12-08-revenue-from-the-filings.md` - Proposal status OPEN.** The first three routes
> were stand-ins and were asked "is this yesterday's number?" (98% within 0.5%). The filings cannot
> pass that and were never going to (88.5% on 2026-10-14), and the first revenue note said what
> follows: a change of input definition, "with a criterion written first". So the question measured
> was the ranking: the published 2026-12-07 run, rescored with every stock's nine revenue fields taken
> from `pit_record.statement_fields` (the research engine's reading of the filings, untouched tonight)
> and **nothing else changed** - same day, same prices, same code.
> 
> - **Controls, both exact, before the comparison:** recomputing the run's own raw records reproduces
>   its eight revenue-reading metrics (0 rows differ), and `rank_month` reproduces its final scores (499
>   ranked, 0 composites or ranks differ). The second control failed as first written (502 ranked: the
>   run sets aside FOX, GOOG and NWS) and was corrected before any comparison ran.
> - **The criterion was committed with the script first** (`198799a`, 22:33): coverage of each of the
>   four metrics at 95% of before; the ranking inside the five ordinary day-to-day moves the 06:00
>   session measured (Spearman >= 0.993, <= 2 new top-25 names, none below 40, median move <= 7, 90th
>   percentile <= 26); no sector's median move over 15.
> - **Result - all three hold:** Spearman **0.9989**, **2** new top-25 names (EOG, ES - at the bound),
>   0 below 40, median move **2**, 90th percentile **6**, worst sector 4; coverage 97.0-98.1%. The same
>   day with no revenue at all: 0.9838, 3 names, median 13, 90th percentile 43, worst sector 22.
> - **As a stand-in it fails like the others**, reported with the bar unchanged: within 0.5% of
>   Yahoo's Total Revenue for 87.9%, 87.3%, 87.2% and 76.5% of stocks on the four horizons.
> - **What the ranking result hides, counted in the note's section 4:** a filed figure that is a
>   fragment (Camden 0.008 of its revenue, M&T 0.17, Huntington 0.19 - checked in the cached facts: the
>   only one of the six tags they file is a contract-revenue line); 33 stocks over 10% from Yahoo on some
>   horizon, most a consistently wider line (excise taxes, a gross tag); and revenue for a different
>   quarter from the rest of the statement for 45 stocks (32 where the filings are a quarter ahead of
>   Yahoo, 13 behind), with 12 more having no filed revenue quarter at all.
> - **So it is proposed with three conditions and not built** (section 6): one switch for the whole
>   universe, never stock by stock; a guard for the fragments, its criterion written before it is
>   measured, with C1-C3 re-measured under it; the page naming the filing and the period, and the
>   reading living in production code that does not import the research engine.
> 
> Also recorded in the first revenue note (new section 7): `info["totalRevenue"]` is **not** the old
> ...

---

If a run says **refused by its publish gates** or **held back by its gates**, that is the safety
gates working: the live dashboard was left untouched rather than published with bad data.
`logs/` has the detail, and `ROLLBACK.md` covers undoing anything.

