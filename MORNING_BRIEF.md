# Morning Brief - Tuesday 08 December 2026, 06:38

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
| Shipped to readers | 12 commit(s) changed what a reader sees, 0 methodology change(s), in the last 7 days |
| Evidence for weight changes | 6 of 8 needed at the 1m horizon (64 rows, but overlapping windows are not independent; 165 rows across all horizons), newest 1m run date 2026-11-04 (34 days ago, bound 40) |
| Context signals | up to 1 effective observations of 8 needed. Not enough for a t-statistic yet. |
| Inputs vs SEC filings | total assets 456/456 within 0.5%; operating cash flow 442/443 within 0.5%; net income 430/454 within 0.5%; market value 448/483 within 5%; 26 scored a quarter behind a filing over 30 days old; 3 with no filing in the cache for 165 days; filings cached 4 days ago |
| Top 25, worth a look | HST (#1: net income 1.29x after-tax operating income); EXPE (#3: equity 6.2% of assets); PSX (#8: net income 1.28x after-tax operating income); DXCM (#10: operating cash flow 36% off the filing); NTAP (#11: a period behind its filings); TPR (#12: equity 5.2% of assets); BBY (#13: a period behind its filings); CF (#17: net income 15% off the filing); ES (#18: a period behind its filings) |
| Data run timing | **20 min** total; slowest `fetch.tickers` 561 s, `snapshot` 299 s, `context.sec_insider` 174 s; 0 tickers rate-limited |
| Code-session login | 2026-12-30 20:32 (22 days) |
| Context coverage | options usable 422/499 (77 quotes-closed) - insider from SEC 499/499 - earnings variability 438 |

## Coming up

Dates the project has committed to. A past-due line stays until the session that
does it deletes it from `COMING_UP` in `scripts/write_brief.py`.

- 2026-12-14 (in 6 days) - If the 02:00 run is still refused because Yahoo serves no "Total Revenue", the owner's choice falls due: publish without the four revenue inputs, or keep waiting (OWNER_FOCUS.md 2026-12-08 item). If the series came back, close that item instead. `research/2026-12-08-yahoo-stopped-returning-total-revenue.md`
- 2026-12-15 (in 7 days) - Decide the year-to-date-column proposal (score a stock on the filed twelve months when its operating cash flow provably counts part of a year twice): re-run `research/measurements/2026-11-17-ytd-signature-history.py`; section 7's four conditions were written before any further page was read. Its status line reads WAITING, not OPEN, until then. `research/2026-11-17-ytd-in-a-quarterly-column.md`
- 2026-12-15 (in 7 days) - Re-run the filing cross-check's range table over the runs from 2026-11-18 (`research/measurements/2026-11-17-filing-crosscheck-range.py`); promote total assets, equity and operating cash flow to a gate at 25 only if each stayed <= 5 on every one. The 2026-11-16 re-run was NOT met (operating cash flow 10; section 6). Read section 7 first: the check cannot see 20 companies whose filings the SEC's record stopped carrying, and the rule is unchanged by that. `research/2026-10-14-yahoo-vs-sec.md`

## Things that needed attention

- Run is DEGRADED. Refusing to publish.
- Run discarded by health check - the live dashboard is unchanged.
- GATE 5 note: ENGINE CHANGED since run d6b47dd892a7 was scored (run_screener.py): this rehearsal shows the new page code on that run's old scores, so the next 02:00 run is the first to put the new scores before the claims gate. A page branch keyed on a new payload field needs a test that sets the field in the browser (prompts/nightly.md, section 4).

## What changed in the repo

- `37bfaf7 NIGHTLY_LOG 2026-12-08 (06:00): ship gates`
- `4cf21cd NIGHTLY_LOG 2026-12-08 (06:00): the revenue outage's third stand-in refused and the owner's choice dated; the registrant rule accepted; rebuild_months --base-run`
- `3362964 rebuild_months.py --base-run: every shard on one named live run, a pruned run restored from the kept copy, a missing one refused before any shard starts`
- `4c25927 Registrant-number rule for the 2012-2014 gap: ACCEPTED by a second reader, two amendments; its base run copied outside the prune`
- `7fc7a5a Total Revenue outage, 06:00: still missing on both hosts; quoteSummary measured and refused (82.5%/79.6%/76.9%/73.0% vs 98%); what publishing without the four would cost; owner decision dated 2026-12-14`
- `fcdf7d4 Measurement, criterion first: is quoteSummary's totalRevenue the Total Revenue Yahoo stopped serving?`
- `8e463ab NIGHTLY_LOG 2026-12-08: the session ended at 03:00, not 03:50`
- `ad8b283 NIGHTLY_LOG, CLAUDE.md 2026-12-08: gate 5's run choice, why it changed, and the gates for the phone pass`
- `65f52e7 Gate 5 rehearses from the newest run a data run could publish, not from one the source emptied`
- `bd77765 The refused 02:00 run: Yahoo served no Total Revenue; the Operating Revenue fallback measured and refused. Phone pass logged`
- `517773b brief: data run 2026-12-08`
- `abbeef3 Factor Lab on a phone: 'What it found' under the count at every width; the phone contract brought level`
- `2a0d601 tests: on a phone a row of like things scrolls sideways and no caveat does (tested page)`
- `3fc6f54 Factor Lab on a phone: the overview's cards are two rows that scroll sideways`
- `14e12af Tested page on a phone: sideways rows where the content is a row of like things`

## The session's own account

> 2026-12-08 - PRODUCT, THROUGH THE NUMBERS (given way to the stalled data loop, then the open proposal). Yahoo still serves no "Total Revenue": a third stand-in (quoteSummary) measured and refused by the unchanged criterion, what publishing without the four would cost measured, and the owner's choice dated 2026-12-14. The registrant-number rule ACCEPTED by its second reader; its prerequisite, `rebuild_months.py --base-run`, built
> 
> **Health (rule 8, all five):** last code session ran? yes - `logs/nightly-2026-12-07_130001-midday.log` (completed). Data loop published? **no** - `logs/datarun-2026-12-08_020001.log` (refused by its publish gates (health check); no HEALTH: PASS line). Evidence base at `1m`: 6 of 8 needed at the 1m horizon (64 rows, but overlapping windows are not independent; 165 rows across all horizons), newest 1m run date 2026-11-04 (34 days ago, bound 40). Priority 0: `allow_auto_apply` **false**. Top open roadmap item: **0.13, The Factor Lab** (age **57 days**; a standing programme, last advanced **4 days** ago per `plan/factor-lab.md` (bound 21)); also open: 0.14 55d. Shipped to readers: 13 commit(s) changed what a reader sees, 0 methodology change(s), in the last 7 days.
> (The health line printed mid-session also named this branch as "held back by the gates" - that is this session's own pushed, not-yet-merged branch, not an earlier session's work.)
> **Tests:** before 4,745 passed, 1 skipped (parallel, 4:12); after - see Ship gates.
> **Owner queue / rotation:** no auto-rescue stash. The data loop is stalled (02:00 refused, the source still empty at 06:10), which outranks everything, so it came first; then the one OPEN proposal (the prompt makes deciding it the first job after that); then the top owner item's next prerequisite (the instrument). Tuesday's product focus was reduced to its correctness half: three drilldowns checked (below). Nothing in `OWNER_FOCUS.md` was deferred silently - see Set aside.
> 
> ### Did
> 
> **1. The data loop: Yahoo still serves no "Total Revenue", and no Yahoo stand-in meets the bar.**
> At 06:10 `financials` / `quarterly_financials` for AAPL, MAR, MRNA, JPM have "Operating Revenue" and no
> "Total Revenue"; the timeseries types `annualTotalRevenue`, `quarterlyTotalRevenue`,
> `trailingTotalRevenue` return 0 points from **both** `query1` and `query2`. A route the night session
> had not measured: Yahoo's quoteSummary modules `incomeStatementHistory(Quarterly)` still carry a
> `totalRevenue`, and for Apple it equals the missing series to the dollar. Judged by the night's
> criterion **unchanged**, committed in the script header before the universe comparison ran
> (`research/measurements/2026-12-08-quotesummary-total-revenue.py`, commit before its `.json`):
> latest year **82.5%**, the year before **79.6%**, three years before **76.9%**, trailing twelve months
> **73.0%**, against 98%; every sector under 90%. Worse than Operating Revenue (86%). Apollo $4.5bn vs
> $32.0bn, Amcor $15.0bn vs $23.5bn - a different dataset. **Refused, nothing built.** It would also have
> cost 496 of 503 stocks their same-quarter revenue growth (four quarters only).
> - **The filings route is weaker than the night's 91% suggests**: `sec_crosscheck` picks, per company,
>   the filed revenue line *nearest Yahoo's own figure* (`near=`). With Yahoo gone there is nothing to
>   pick with. It is a research question (which line, for which companies), not a bridge.
> - **What publishing without the four would do, measured on the refused run's own scores** (scratch
>   script over `runs/*/05_final_scored.parquet`): against 12-07, Spearman **0.980**, **5** new top-25
>   names, median rank move **15**, 90th percentile **45**; the five ordinary days before: 0.993-0.9995,
>   0-2, 1-7, 6-26. About 9.2 of the composite's 100 points are in the four metrics.
> - **What waiting costs**: little evidence - effective `1m` observations are non-overlapping windows,
>   so a refused week loses close to none - but the page and `signals.json` stay at 12-07 (the page's own
>   stale notice, `runStaleness`, appears after two missed runs; checked in the generator).
> - **Decision put to the owner, with a date** (`OWNER_FOCUS.md` 2026-12-08 item; `write_brief.COMING_UP`
>   2026-12-14): if the 02:00 run of Monday 2026-12-14 is still refused for this, publish without the four
>   (page states it, changelog entry, methodology-version bump so the bot can tell) or keep waiting while
>   a Monday researches the filings route. `CLAUDE.md` forbids loosening the gate for it, so no session
>   does that on its own. Written up as section 6 of
>   `research/2026-12-08-yahoo-stopped-returning-total-revenue.md`.
> 
> **2. `research/2026-12-08-registrant-before-the-cik-column.md` - ACCEPTED by a second reader**, with two
> amendments (note section 8). Checked rather than assumed: the six registrant numbers are the companies
> the table says (Chubb Corp 20171 / ACE 896159; Johnson Controls Inc 53669 / Tyco 833444;
> Ingersoll-Rand plc 1466258 = Trane / Gardner Denver 1699150), so each of the three changed decisions
> is a correction; the script's `decisions()` is `build_month`'s branch line for line; the JSON's figures
> are the note's (120 windows, 0 invented, 1,103 missed, all "left as own"). Amendments: criterion 4's
> re-run uses `ee8d481c489c` (the measurement read today's numbers from `d6b47dd892a7`); and the base
> ...

---

If a run says **refused by its publish gates** or **held back by its gates**, that is the safety
gates working: the live dashboard was left untouched rather than published with bad data.
`logs/` has the detail, and `ROLLBACK.md` covers undoing anything.

