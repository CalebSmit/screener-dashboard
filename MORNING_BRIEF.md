# Morning Brief - Wednesday 09 December 2026, 13:48

Written automatically after each run. Newest state only - the full
history is in `NIGHTLY_LOG.md`.

## At a glance

| | |
|---|---|
| Data run (2 AM) | **failed** - last ran today |
| Code session (latest) | **completed** - last ran today |
| Dashboard data from | 2026-12-07 02:00 |
| Stocks scored | 499 |
| With a price | 499/499 |
| With an analyst target | 497/499 |
| Top 5 | EXPE, HST, VLO, APA, EG |
| Ranking's lean on growth | -0.013 (within the review's +-0.05 band; 2026-10-13 read -0.009) |
| Shipped to readers | 19 commit(s) changed what a reader sees, 0 methodology change(s), in the last 7 days |
| Evidence for weight changes | 6 of 8 needed at the 1m horizon (64 rows, but overlapping windows are not independent; 165 rows across all horizons), newest 1m run date 2026-11-04 (35 days ago, bound 40) |
| Context signals | up to 1 effective observations of 8 needed. Not enough for a t-statistic yet. |
| Code-session login | 2026-12-30 20:32 (21 days) |
| Context coverage | options usable 422/499 (77 quotes-closed) - insider from SEC 499/499 - earnings variability 438 |

## Coming up

Dates the project has committed to. A past-due line stays until the session that
does it deletes it from `COMING_UP` in `scripts/write_brief.py`.

- 2026-12-14 (in 5 days) - If the 02:00 run is still refused because Yahoo serves no "Total Revenue", the owner's choice falls due: publish without the four revenue inputs, or keep waiting (OWNER_FOCUS.md 2026-12-08 item). If the series came back, close that item instead. `research/2026-12-08-yahoo-stopped-returning-total-revenue.md`
- 2026-12-15 (in 6 days) - Decide the year-to-date-column proposal (score a stock on the filed twelve months when its operating cash flow provably counts part of a year twice): re-run `research/measurements/2026-11-17-ytd-signature-history.py`; section 7's four conditions were written before any further page was read. Its status line reads WAITING, not OPEN, until then. `research/2026-11-17-ytd-in-a-quarterly-column.md`
- 2026-12-15 (in 6 days) - Re-run the filing cross-check's range table over the runs from 2026-11-18 (`research/measurements/2026-11-17-filing-crosscheck-range.py`); promote total assets, equity and operating cash flow to a gate at 25 only if each stayed <= 5 on every one. The 2026-11-16 re-run was NOT met (operating cash flow 10; section 6). Read section 7 first: the check cannot see 20 companies whose filings the SEC's record stopped carrying, and the rule is unchanged by that. `research/2026-10-14-yahoo-vs-sec.md`

## Things that needed attention

- Screener exited 1. Discarding partial output.
- Data run failed - the code loop will see this in logs/ and should treat it as top priority.
- GATE 5 note: ENGINE CHANGED since run d6b47dd892a7 was scored (run_screener.py, track_record.py): this rehearsal shows the new page code on that run's old scores, so the next 02:00 run is the first to put the new scores before the claims gate. A page branch keyed on a new payload field needs a test that sets the field in the browser (prompts/nightly.md, section 4).

## What changed in the repo

- `daf6fdf NIGHTLY_LOG 2026-12-09 (13:00): ship gates`
- `5cffa85 NIGHTLY_LOG 2026-12-09 (13:00): filed revenue ACCEPTED; step 1 built; the switch rehearsed on the outage run`
- `19018fd research: filed revenue progress - step 1 done, the switch rehearsed on the outage run, what wiring remains`
- `d76656b filed_revenue: the switch rehearsed on the refused 12-09 run - S1-S4 pass; switch tests`
- `4ecf554 filed_revenue: switch_state and apply_filed (step 2's switch, not wired); the outage-run rehearsal and its criterion, committed before it runs`
- `bc944f9 filed_revenue.py: the production reader for revenue from the filings (step 1 of 3, not wired)`
- `2308c2f research: filed revenue ACCEPTED - section 9.3's guard passed G1-G3; the build in three steps`
- `8dbba42 research: the revised guard's result - G1, G2, G3 all pass`
- `6fc3ab7 research: section 9.3's one revised fragment guard (fiscal-year lines only), committed before it runs`
- `12abaf0 NIGHTLY_LOG 2026-12-09 (owner-run, midday): after the merge - the sentences verified on the live site`
- `d3696c1 NIGHTLY_LOG 2026-12-09 (owner-run, midday): ship gates`
- `d253c3a test_case_against: the target line's 'below' follows the shorter sentence`
- `f650d22 "Why it ranks here" is a third shorter; Read with care no longer says a category counted at 50 was reweighted`
- `c2f74d5 NIGHTLY_LOG 2026-12-09 (owner-run): after the merge - the notice verified on the live site`
- `a7b4ae8 brief: owner session 2026-12-09`

## The session's own account

> 2026-12-09 (13:00) - QUEUE. The filed-revenue proposal's one revised guard, run by a third session: it passed, so the proposal is ACCEPTED. Step 1 of the build (the production filings reader, exact on all 503 stocks) done; the switch written and rehearsed on this morning's refused outage run
> 
> **Health (rule 8, all five):** last code session ran? yes - `logs/nightly-2026-12-09_093826.log` (completed). Data loop published? **no** - `logs/datarun-2026-12-09_092127.log` (failed; no HEALTH: PASS line). Evidence base at `1m`: 6 of 8 needed at the 1m horizon (64 rows, but overlapping windows are not independent; 165 rows across all horizons), newest 1m run date 2026-11-04 (35 days ago, bound 40). Priority 0: `allow_auto_apply` **false**. Top open roadmap item: **0.13, The Factor Lab** (age **58 days**; a standing programme, last advanced **5 days** ago per `plan/factor-lab.md` (bound 21)); also open: 0.14 56d. Shipped to readers: 19 commit(s) changed what a reader sees, 0 methodology change(s), in the last 7 days.
> 
> **Tests:** before **4,786 passed, 1 skipped** (5:14, my baseline at 13:05); after: see Ship gates.
> **Owner queue / rotation:** no stash. The data loop is still stalled on the known Yahoo outage (no Total
> Revenue; 02:00 refused, the 09:21 catch-up exited 1 mid-fetch - both already read by the 06:00 entry,
> not re-investigated). Its fix is the one OPEN proposal and the morning's Next 1 (run section 9.3's
> revised guard), which three earlier entries today left for this session by name. The `1m` evidence
> date is 35 days old and passes 40 on 2026-12-14 if nothing publishes - the cause is this outage.
> 
> ### Did
> 
> - **Ran section 9.3's one revised guard exactly as specified** - copied the first guard to
>   `research/measurements/2026-12-09-filed-revenue-fragment-guard-fiscal-year.py`, changed only
>   `NOW_LINES`, `PRIOR_LINES` and the trailing comparison, **committed before running** (`6fc3ab7`).
>   **G1 pass** (CPT, MTB, HBAN caught), **G2 pass** (0 false alarms, limit 5), **G3 pass** (worst coverage
>   `revenue_cagr_3yr` 96.2%; Spearman 0.9988, 2 new top-25, median/p90 move 2/7; worst sector 4). It also
>   fails IBKR, whose filed line is net of interest (section 4a's definitional case), so IBKR's revenue
>   metrics will be empty and explained. It cannot see Fifth Third's three-years-ago fragment (0.073):
>   stated in the note, no further guard added (it would be a variation written after a result).
> - **Decided: the proposal is ACCEPTED** (status line rewritten; note section 9.5). I am the third
>   session (author 12-08 late evening, second reader 06:00, guard runner me), as 9.3 required. Updated
>   `CLAUDE.md`'s revenue paragraph (from "do not build" to "build in 9.5's three steps; the guard is not
>   re-tuned") and `OWNER_FOCUS.md`'s revenue item (what is done, and that if steps 2-3 ship before the
>   14th the owner has nothing to decide).
> - **Step 1 built: `filed_revenue.py`**, the production reader condition 3 asks for, beside
>   `sec_fundamentals`, importing neither `pit_record` nor `backtest_v2`. **Against
>   `pit_record.statement_fields` on every stock of the 2026-12-07 run: 5,533 field comparisons, 0
>   differ**, on the production cache and on the backtest's predecessor-joined cache alike; 22 s for the
>   universe against 169 s. Not wired: nothing imports it, so no number on the page can move.
> - **Step 2's switch written, not wired** - `switch_state` (more than half the universe without Yahoo
>   revenue -> every stock from the filings, else none) and `apply_filed` (a guarded or unfiled stock has
>   every revenue field emptied). **Rehearsed on the run it exists for** - the refused 02:00 run of
>   2026-12-09, no Yahoo revenue for any stock - against a criterion committed before it ran (`4ecf554`):
>   S1 switch on (503/503 missing) and off on 12-07; S2 coverage 96.0-97.4% of 12-07's; **S3 the bot's
>   continuity gate against the page the site shows passes** (Spearman 0.990, 4 new top-25, 0 below #40);
>   S4 guarded only CPT, HBAN, IBKR, MTB. **All pass.** Median stock moves 9 places against the live page
>   (spanning a new price session too); published without revenue, 15.
> - `tests/test_filed_revenue.py`, 11 tests: the reader on synthetic filings (year-to-date differencing,
>   nothing seen after `as_of`, largest tag, a 10-K beating a later mis-tagged 10-Q), the guard (and that
>   trailing lines are not referees), its constants equal to the measurement's, its four failures on the
>   12-07 run, the switch's all-or-nothing rule, the emptying, the import ban, a 16-stock field-by-field
>   check against `pit_record`. Data-reading tests skip loudly (`MISSING DATA`) when the cache or run is absent.
> 
> ...

---

If a run says **refused by its publish gates** or **held back by its gates**, that is the safety
gates working: the live dashboard was left untouched rather than published with bad data.
`logs/` has the detail, and `ROLLBACK.md` covers undoing anything.

<!-- run-status {"date":"2026-12-09","inputs":["beneish_m_score","ev_sales","revenue_cagr_3yr","revenue_growth"],"kind":"inputs_missing","published":false,"v":1} -->
