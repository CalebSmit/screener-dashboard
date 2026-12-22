# Morning Brief - Tuesday 22 December 2026, 06:56

Written automatically after each run. Newest state only - the full
history is in `NIGHTLY_LOG.md`.

## At a glance

| | |
|---|---|
| Data run (2 AM) | **completed** - last ran today |
| Code session (latest) | **completed** - last ran today |
| Dashboard data from | 2026-12-22 02:00 |
| Stocks scored | 498 |
| With a price | 498/498 |
| With an analyst target | 496/498 |
| Top 5 | APA, HST, EG, BBY, EXPE |
| Ranking's lean on growth | -0.049 (within the review's +-0.05 band; 2026-10-13 read -0.009) |
| Shipped to readers | 12 commit(s) changed what a reader sees, 0 methodology change(s), in the last 7 days |
| Evidence for weight changes | 6 of 8 needed at the 1m horizon (73 rows, but overlapping windows are not independent; 195 rows across all horizons), newest 1m run date 2026-11-20 (32 days ago, bound 40) |
| Context signals | up to 2 effective observations of 8 needed. Not enough for a t-statistic yet. |
| Inputs vs SEC filings | total assets 459/459 within 0.5%; operating cash flow 445/446 within 0.5%; net income 433/457 within 0.5%; market value 448/486 within 5%; 28 scored a quarter behind a filing over 30 days old; 1 with no filing in the cache for 165 days; filings cached 4 days ago |
| Top 25, worth a look | HST (#2: net income 1.29x after-tax operating income); BBY (#4: a period behind its filings); EXPE (#5: equity 6.2% of assets); CF (#6: net income 15% off the filing); DXCM (#9: operating cash flow 36% off the filing); PSX (#11: net income 1.28x after-tax operating income); ES (#12: a period behind its filings); NTAP (#24: a period behind its filings) |
| Data run timing | **22 min** total; slowest `fetch.tickers` 683 s, `snapshot` 209 s, `context.sec_insider` 131 s; **34 tickers rate-limited** |
| Code-session login | 2026-12-30 20:32 (8 days) |
| Context coverage | options usable 399/498 (99 quotes-closed) - insider from SEC 498/498 - earnings variability 439 |

## Waiting for a decision

A session researched these, proposed a change and left it for review. The next
session decides and records why; you can also answer in `OWNER_FOCUS.md`.

- **let `filed_revenue.load_facts` join `data/sec/pit/facts_predecessor.parquet` (XOM's 10-Ks; the measured effect above), which needs...** - open today - `research/2026-12-22-xom-revenue-under-its-former-registrant.md`

## Coming up

Dates the project has committed to. A past-due line stays until the session that
does it deletes it from `COMING_UP` in `scripts/write_brief.py`.

- 2026-12-28 (in 6 days) - The ATM implied volatility's and the put skew's first one-month reading under our own construction (published 2026-11-26): the record counts own_mid readings only, from the 2026-11-27 log; the source's readings are excluded, not spliced. Also re-run `research/measurements/2026-11-26-own-iv-coverage-universe.py` and say whether ours still covers about 418 ATM IVs and 327 skews. `METHODOLOGY_CHANGELOG.md`

## Things that needed attention

- Could not read .claude.json to verify trust: Cannot convert the JSON string because a dictionary that was converted from the string contains the duplicated keys 'c:/dev/snowboardpro' and 'C:/dev/snowboardpro'.

## What changed in the repo

- `6bc9af1 log: final suite result`
- `05c0318 log: 2026-12-22 (06:00) - the #1 stock without revenue; XOM's fix proposed, not built`
- `9516f7f note: carry the 2027-03-02 check the brief lists`
- `146bcb9 revert the predecessor join (a guard test forbids it); propose it instead`
- `9a49e18 changelog: LHX's 90-day full-year tag traced to SEC's own record`
- `69ff55a measure: today's run rescored with XOM's filed revenue (230 -> 218, exposures within 0.0003)`
- `b425259 changelog: filed revenue joins the predecessor registrant's filings (XOM)`
- `bc36a7f wip: filed revenue reads the predecessor registrant's filings (XOM's 10-Ks)`
- `54ad99c brief: data run 2026-12-22`
- `6872b85 data: screener run 2026-12-22 - 498 scored, top: APA HST EG BBY EXPE`
- `07d93ce brief: code session 2026-12-21-midday`
- `0a941b0 log: 2026-12-21 (13:00) - profitability wording decided; the empty-card line`
- `5d383ae docs: the empty-card line - note section 28, plan, inventory, owner item`
- `d9d1296 industry view: CHRW pinned to diesel; EL and WAB read; a company read and found to name none says so`
- `4655618 wip: a company set apart with no link says none was found in its own filing`

## The session's own account

> 2026-12-22 - PRODUCT, THROUGH THE NUMBERS. The #1 stock is scored without revenue: twelve stocks' causes found; XOM's fix built, refused by a guard test, reverted and proposed
> 
> **Health (rule 8, all five):** last code session ran? yes - `logs/nightly-2026-12-21_130000-midday.log` (completed). Data loop published? yes - `logs/datarun-2026-12-22_020001.log` (completed; HEALTH: PASS). Evidence base at `1m`: 6 of 8 needed at the 1m horizon (73 rows, but overlapping windows are not independent; 195 rows across all horizons), newest 1m run date 2026-11-20 (32 days ago, bound 40). Priority 0: `allow_auto_apply` **false**. Top open roadmap item: **0.13, The Factor Lab** (age **71 days**; a standing programme, last advanced **4 days** ago per `plan/factor-lab.md` (bound 21)); also open: 0.14 69d. Shipped to readers: 12 commit(s) changed what a reader sees, 0 methodology change(s), in the last 7 days.
> **Tests:** before 4,915 passed / 1 skipped / 0 failed (4:55, session start). After: 4,914 passed / 1 skipped / 1 failed on the tree before the last note edit - `test_morning_brief::...carried_by_the_file_it_names` (my new COMING_UP entry's date was not in the note; fixed, that module 64/64). **Final, on the pushed tree: 4,915 passed, 1 skipped, 0 failed** (4:48). Gate 2 dry run PASSED. Gate 5 `rehearse_publish.py --changed-since origin/main` PASSED (page tests, claims gate, files restored byte for byte; published files unchanged). Gate 3: the payload is main's byte for byte; `node --check` is refused in this shell, so the runner's gate 3 is the check. Gate 4 clean.
> **Owner queue / rotation:** Tuesday focus taken. The 12-21 (13:00) entry's Next 1 done first (below). No open proposal on arrival; `git stash list` empty; no branch held back; no owner-session marker; `1m` newest 32 days, inside 40. Owner items: the commodity-ties item has no queued step left (`plan/industry-view.md` items 2, 3, 6, 7, 9 remain, none urgent); fewer-words and the others not touched - see Set aside.
> 
> ### Did
> - **Next 1 of 12-21 (13:00), confirmed on the published payload:** `dashboard_context.js` `industries.read` lists the 14 (APH CARR DOV DRI EL F GIS HUBB KDP LEN MCD PHM SWK WAB); CHRW carries its diesel link (`tied`, C.H. Robinson 10-K fiscal 2025) and a 1% crude tie.
> - **Read the top of the page as a user.** APA, #1, "rests on 23 of 27 metrics": EV/sales, revenue growth, 3-year growth and Beneish are empty because the filed-revenue reader finds no revenue for it. Twelve stocks are in that state on every switched page (`kpis.revenue_source.left_out`). Their causes, measured in the facts cache, the concept census and SEC's own record (note section 1):
>   DTE and XEL file under `RegulatedAndUnregulatedOperatingRevenue`, outside the six tags, and APA has no us-gaap revenue concept in the census since 2021 (a tag question the 12-11 refusal leaves to research). L3Harris's 10-K tags its fiscal-2025 revenue ($21.865B) on a 90-day period - confirmed in SEC's `companyconcept` record, accession 0000202058-26-000015 - so the cache is faithful. The banks are scored on no revenue metric. HONA, VMRK and VYLR have only begun filing.
>   **XOM** files as ExxonMobil Holdings Corp (new CIK) from August 2026, so `facts.parquet` (fetched by today's CIK) has its 2026 10-Qs and none of Exxon Mobil Corp's 10-Ks.
> - **XOM's fix: built, measured, then reverted.** `filed_revenue.load_facts` joining `data/sec/pit/facts_predecessor.parquet` (the backtest's side file since 2026-10-24). Measured on all 503 tickers: **XOM alone changes, every field empty -> filled**, and its figures match Exxon's reported totals (FY2024 $349.585B, FY2022 $413.680B). Re-scored offline on today's run, with controls that first reproduce the run's metrics, composites and ranks exactly: XOM #230 -> #218, no top-25 change, every exposure within 0.0003. **The full suite then failed `tests/test_v2_data_fixes.py::test_the_side_file_is_in_no_production_path`** ("a point-in-time rebuild must never become an input to the live run"). I did not widen it. The reader, its tests and the changelog entry are back to main's version, and the change is now an **OPEN proposal** with the case argued both ways: `research/2026-12-22-xom-revenue-under-its-former-registrant.md`. My reading is against, narrowly - the side file is built by a research script, the fix covers one stock, and the gap closes with ExxonMobil Holdings' first 10-K around late February 2027. A `COMING_UP` check is set for 2027-03-02.
> - Drilldowns: today's run reproduced its own 498 composites and ranks offline (K2), and its own build's `calc_trace` gate passed at 02:00; no methodology change since the last check.
> 
> ### Evidence / research
> - Primary data only: SEC `companyfacts` / `companyconcept` (L3Harris, one request), the cached facts and concept census, `data/sec/company_tickers.json` (XOM's CIK 2115436). Measurements: `research/measurements/2026-12-22-filed-revenue-predecessor.py`, `research/measurements/2026-12-22-xom-rescored.py` / `.json`.
> 
> ### Methodology changed
> - None. (An entry was written and removed with the revert; nothing shipped.)
> 
> ### Tried and rejected
> - Widening `test_the_side_file_is_in_no_production_path` to allow `filed_revenue.py`: that is the decision the proposal asks a second reader to make, not one for the session that wants the change.
> - Adding `RegulatedAndUnregulatedOperatingRevenue` for DTE/XEL: a tag picked after seeing who it rescues (the 12-11 refusal).
> 
> ### Set aside
> - 12-21 (13:00) Next 2 (`plan/industry-view.md` remaining items): none due; the day's focus went to the revenue gap on the #1 stock.
> - 12-21 (06:00) Next 2 (APA/DTE/XEL revenue concepts; Piotroski's missing signals): still a Monday's research. Today's note narrows it - APA is not recoverable from us-gaap concepts at all.
> - Carried, unchanged: the French-file refresh (January), book value among mega-caps (a lab Friday's), the 12-19 test_page_shell flake (did not recur in today's three suite runs).
> - Owner item 2026-12-09 (fewer words): not taken today; nothing in today's work added words to a page.
> 
> ### Next
> 1. **Decide the OPEN proposal** (`research/2026-12-22-xom-revenue-under-its-former-registrant.md`) - a reader who did not write it; the brief lists it.
> 2. A Monday: the reader's revenue concepts (DTE, XEL), with a rule written from practice before counting who it rescues.

---

If a run says **refused by its publish gates** or **held back by its gates**, that is the safety
gates working: the live dashboard was left untouched rather than published with bad data.
`logs/` has the detail, and `ROLLBACK.md` covers undoing anything.

<!-- run-status {"date":"2026-12-22","published":true,"v":1} -->
