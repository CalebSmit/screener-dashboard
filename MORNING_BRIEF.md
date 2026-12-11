# Morning Brief - Friday 11 December 2026, 13:40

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

- 2026-12-15 (in 4 days) - Decide the year-to-date-column proposal (score a stock on the filed twelve months when its operating cash flow provably counts part of a year twice): re-run `research/measurements/2026-11-17-ytd-signature-history.py`; section 7's four conditions were written before any further page was read. Its status line reads WAITING, not OPEN, until then. `research/2026-11-17-ytd-in-a-quarterly-column.md`
- 2026-12-15 (in 4 days) - Re-run the filing cross-check's range table over the runs from 2026-11-18 (`research/measurements/2026-11-17-filing-crosscheck-range.py`); promote total assets, equity and operating cash flow to a gate at 25 only if each stayed <= 5 on every one. The 2026-11-16 re-run was NOT met (operating cash flow 10; section 6). Read section 7 first: the check cannot see 20 companies whose filings the SEC's record stopped carrying, and the rule is unchanged by that. `research/2026-10-14-yahoo-vs-sec.md`

## Things that needed attention

- Network not ready (attempt 1/10). Waiting 30s...
- Network not ready (attempt 2/10). Waiting 30s...
- Network not ready (attempt 3/10). Waiting 30s...
- Network not ready (attempt 4/10). Waiting 30s...
- GATE 5 note: ENGINE CHANGED since run 77fdad0f93a8 was scored (filed_revenue.py): this rehearsal shows the new page code on that run's old scores, so the next 02:00 run is the first to put the new scores before the claims gate. A page branch keyed on a new payload field needs a test that sets the field in the browser (prompts/nightly.md, section 4).

## What changed in the repo

- `2e673ee NIGHTLY_LOG 2026-12-11 (13:00): filed revenue read, FITB, two page-truth fixes, revenue item closed`
- `e21ed9d Revenue item closed: the first switched runs read, FITB recorded`
- `cfcd4fd An empty value is never called 'rebuilt from the inputs'`
- `3352616 Revenue from the filings: name the stocks whose filings give no current revenue`
- `9040ebe brief: code session 2026-12-11`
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

## The session's own account

> 2026-12-11 (13:00) - QUEUE: the first published runs on filed revenue read; FITB recorded; 12 stocks' empty revenue rows now say why; an empty value is no longer called "rebuilt"; the revenue owner item closed
> 
> **Health (rule 8, all five):** last code session ran? yes - `logs/nightly-2026-12-11_015030.log` (completed). Data loop published? yes - `logs/datarun-2026-12-11_013331.log` (completed; HEALTH: PASS). Evidence base at `1m`: 6 of 8 needed at the 1m horizon (67 rows, but overlapping windows are not independent; 177 rows across all horizons), newest 1m run date 2026-11-10 (31 days ago, bound 40). Priority 0: `allow_auto_apply` **false**. Top open roadmap item: **0.13, The Factor Lab** (age **60 days**; a standing programme, last advanced **16 days** ago per `plan/factor-lab.md` (bound 21)); also open: 0.14 58d. Shipped to readers: 29 commit(s) changed what a reader sees, 1 methodology change(s), in the last 7 days.
> **Tests:** before 4836 passed / 1 skipped (the 06:00 session's gate 1, same tree); after **4839 passed / 1 skipped** (+3 new).
> **Owner queue / rotation:** the morning's Next 1, which was the open `OWNER_FOCUS.md` 2026-12-08 item (revenue).
> Stash list empty. No open proposals (`write_brief.open_proposals()` = []).
> 
> ### Did
> - **Read the first published switched runs.** The 18:00 retry of 12-10 and the 02:00 run of 12-11
>   (`77fdad0f93a8`) both published on filed revenue: HEALTH: PASS, `kpis.revenue_source.source` "sec",
>   483 of 503 filled, 4 guarded (CPT, HBAN, IBKR, MTB), none unfiled.
> - **FITB's 3-year revenue row, by hand:** empty, not fast growth. Its filed record holds only the
>   three-years-back fragment (589M), with no twelve-month or fiscal-year figure, so the rate has no
>   numerator. Recorded in `research/2026-12-08-revenue-from-the-filings.md` section 9.5.
> - **Defect found doing it, fixed (display only):** 12 stocks (APA, DTE, FITB, HONA, LHX, RF, SYF, TFC,
>   VMRK, VYLR, XEL, XOM) have filings but no current revenue as the reader reads them, so EV/sales,
>   Beneish and 3-year growth are empty, and the page gave **no reason**: `left_out` named only guarded and
>   unfiled stocks. `filed_revenue.page_state` now takes the run's own `00_filed_revenue` frame
>   (`without_current`) and gives these stocks `NO_CURRENT_NOTE`. The generator reads the frame
>   (`_run_filed_revenue`), and claim `drilldown.filed_revenue_guarded` is widened. The rehearsed payload
>   differs from the live one **only** in `kpis.revenue_source`.
> - **Second defect, found on the live page:** XOM's EV/sales row showed its value as "—" with one input,
>   and then "✓ Rebuilt from the inputs above: the same — that was scored." Rendering every stock through
>   the old page: **335 metric workings on 98 stocks** carried that line with no scored value (mostly
>   insurers' EV and ROIC rows, plus APA's EV/sales). The new page has **0**. The check line now requires a
>   scored value. `test_an_empty_value_is_never_called_rebuilt`, with a positive control so it can fail.
>   Page rebuilt with `scripts/rebuild_page.py` (payload byte-identical).
> - Looked at XOM's sheet at 1440 and 375px on the live page: provenance carries the revenue sentence; no
>   sideways scroll (scrollWidth 1440 / 375). The home page is untouched: the only HTML change is one
>   conditional in the workings, so the 375px home-page height is unchanged.
>   **Words:** +25 (one sentence, on 12 stocks' revenue rows and provenance); −about 11 per affected
>   workings (the false line, removed from 335).
> - `OWNER_FOCUS.md` 2026-12-08 item **moved to Done**, as its own condition said: a switched run published
>   and was checked. Its 12-14 date left `write_brief.COMING_UP`. `plan/dashboard-inventory.md` updated.
> 
> ### Evidence / research
> - None needed: two page-truth defects shown on the live page and measured (12 stocks with no stated
>   reason; 335 false "rebuilt" lines -> 0), plus a hand check that a guard was not missing.
> 
> ### Methodology changed
> - None. Scoring is untouched (`wire` unchanged; gate 5 names `filed_revenue.py` as ENGINE CHANGED only
>   because the module also holds the page's sentences).
> 
> ### Tried and rejected
> - Widening the filed-revenue reader's tags so XOM, XEL, DTE and the rest get revenue. The reader is
> ...

---

If a run says **refused by its publish gates** or **held back by its gates**, that is the safety
gates working: the live dashboard was left untouched rather than published with bad data.
`logs/` has the detail, and `ROLLBACK.md` covers undoing anything.

<!-- run-status {"date":"2026-12-11","published":true,"v":1} -->
