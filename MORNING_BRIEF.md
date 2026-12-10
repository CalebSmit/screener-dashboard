# Morning Brief - Thursday 10 December 2026, 07:19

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
| Shipped to readers | 22 commit(s) changed what a reader sees, 1 methodology change(s), in the last 7 days |
| Evidence for weight changes | 6 of 8 needed at the 1m horizon (64 rows, but overlapping windows are not independent; 165 rows across all horizons), newest 1m run date 2026-11-04 (36 days ago, bound 40) |
| Context signals | up to 1 effective observations of 8 needed. Not enough for a t-statistic yet. |
| Inputs vs SEC filings | total assets 456/456 within 0.5%; operating cash flow 442/443 within 0.5%; net income 430/454 within 0.5%; market value 447/483 within 5%; 27 scored a quarter behind a filing over 30 days old; 3 with no filing in the cache for 165 days; filings cached 6 days ago |
| Top 25, worth a look | HST (#1: net income 1.29x after-tax operating income); EXPE (#4: equity 6.2% of assets); BBY (#9: a period behind its filings); PSX (#10: net income 1.28x after-tax operating income); NTAP (#11: a period behind its filings); DXCM (#13: operating cash flow 36% off the filing); TPR (#14: equity 5.2% of assets); CF (#25: net income 15% off the filing) |
| Data run timing | **21 min** total; slowest `fetch.tickers` 656 s, `snapshot` 260 s, `fetch.retry` 133 s; **41 tickers rate-limited** |
| Code-session login | 2026-12-30 20:32 (20 days) |
| Context coverage | options usable 422/499 (77 quotes-closed) - insider from SEC 499/499 - earnings variability 438 |

## Coming up

Dates the project has committed to. A past-due line stays until the session that
does it deletes it from `COMING_UP` in `scripts/write_brief.py`.

- 2026-12-14 (in 4 days) - If the 02:00 run is still refused because Yahoo serves no "Total Revenue", the owner's choice falls due: publish without the four revenue inputs, or keep waiting (OWNER_FOCUS.md 2026-12-08 item). If the series came back, close that item instead. `research/2026-12-08-yahoo-stopped-returning-total-revenue.md`
- 2026-12-15 (in 5 days) - Decide the year-to-date-column proposal (score a stock on the filed twelve months when its operating cash flow provably counts part of a year twice): re-run `research/measurements/2026-11-17-ytd-signature-history.py`; section 7's four conditions were written before any further page was read. Its status line reads WAITING, not OPEN, until then. `research/2026-11-17-ytd-in-a-quarterly-column.md`
- 2026-12-15 (in 5 days) - Re-run the filing cross-check's range table over the runs from 2026-11-18 (`research/measurements/2026-11-17-filing-crosscheck-range.py`); promote total assets, equity and operating cash flow to a gate at 25 only if each stayed <= 5 on every one. The 2026-11-16 re-run was NOT met (operating cash flow 10; section 6). Read section 7 first: the check cannot see 20 companies whose filings the SEC's record stopped carrying, and the rule is unchanged by that. `research/2026-10-14-yahoo-vs-sec.md`

## Things that needed attention

- Run is DEGRADED. Refusing to publish.
- Run discarded by health check - the live dashboard is unchanged.
- GATE 5 note: ENGINE CHANGED since run d6b47dd892a7 was scored (filed_revenue.py, market_context.py, run_screener.py, track_record.py): this rehearsal shows the new page code on that run's old scores, so the next 02:00 run is the first to put the new scores before the claims gate. A page branch keyed on a new payload field needs a test that sets the field in the browser (prompts/nightly.md, section 4).

## What changed in the repo

- `8dac4b7 NIGHTLY_LOG 2026-12-10: ship gates`
- `9542b20 NIGHTLY_LOG: the rehearsal scratch defect`
- `21caf8e rehearse_publish: drop files an earlier rehearsal left in the scratch run`
- `10aea66 NIGHTLY_LOG: word count corrected`
- `c18aa75 NIGHTLY_LOG 2026-12-10: filed revenue wired and on the page`
- `38d7f75 rebuild page: revenue-source footer span and notes (payload byte-identical)`
- `c58f528 docs: filed revenue built - note progress, CLAUDE.md constraint, owner item`
- `a9aef30 METHODOLOGY_CHANGELOG: revenue from the filings when Yahoo serves none`
- `112fa4b wip: filed revenue - provenance keeps its signature (PROV_TICKER); inventory`
- `8ad3c29 wip: filed revenue - claims registered, wiring and page tests`
- `98feeab wip: filed revenue switch wired into the run (meta, kpis, version), page notes`
- `94ef721 brief: data run 2026-12-10`
- `9974540 brief: data run 2026-12-09`
- `acf99f2 NIGHTLY_LOG 2026-12-09 (owner-run, afternoon): after the merge`
- `a9a7c01 NIGHTLY_LOG 2026-12-09 (owner-run, afternoon): ship gates`

## The session's own account

> 2026-12-10 - BUILD (given to the stalled data loop, which is the same work): revenue from the filings, steps 2 and 3 - wired, on the page, and a throwaway full run under it passes the publish gate
> 
> **Health (rule 8, all five):** last code session ran? yes - `logs/nightly-2026-12-09_130002-midday.log` (completed). Data loop published? **no** - `logs/datarun-2026-12-10_020000.log` (refused by its publish gates (health check); no HEALTH: PASS line). Evidence base at `1m`: 6 of 8 needed at the 1m horizon (64 rows, but overlapping windows are not independent; 165 rows across all horizons), newest 1m run date 2026-11-04 (36 days ago, bound 40). Priority 0: `allow_auto_apply` **false**. Top open roadmap item: **0.13, The Factor Lab** (age **59 days**; a standing programme, last advanced **6 days** ago per `plan/factor-lab.md` (bound 21)); also open: 0.14 57d. Shipped to readers: 22 commit(s) changed what a reader sees, 1 methodology change(s), in the last 7 days.
> 
> **Tests:** before **4,801 passed, 1 skipped** (the runner's baseline, GREEN on arrival); after: see Ship gates.
> **Owner queue / rotation:** no stash. The data loop is stalled - five refused runs since 12-08 on Yahoo's
> missing Total Revenue (today's 02:00: the same four metrics, 0/497) - and its fix is the ACCEPTED
> filed-revenue build, which is also Thursday's "implement what the week justified" and the 12-09 13:00
> entry's Next 1. So the focus and the stalled loop were one piece of work. The `1m` evidence date is 36
> days old and passes 40 on 2026-12-14 if nothing publishes; this is the cause.
> 
> ### Did
> - **Step 2, the switch, wired** (`run_screener.run_factor_engine`, after `00_raw_fetch` is saved and
>   before `compute_metrics`): `filed_revenue.wire` - off (records untouched) unless Yahoo serves no revenue
>   for more than half the universe; on, every stock's nine revenue fields and Beneish's two from its
>   filings, a guarded or unfiled stock emptied. State -> `meta.json` (`factor_engine_stats.filed_revenue`);
>   `kpis.methodology_version` and the scored-cache key move while on (`filed_revenue.versioned`).
>   **`00_raw_fetch` stays as Yahoo served it** (the bot's `raw_sha256` names it); the filed figures are
>   the run's own `00_filed_revenue.parquet`, and the generator overlays them on the page's revenue inputs
>   (`filed_revenue.overlay`) - found while wiring: the page's `_in_*` inputs are read from `00_raw_fetch`,
>   so without this every revenue row would have shown Yahoo's empty inputs beside a filed score.
> - **Step 3, the page:** `kpis.revenue_source` (`filed_revenue.page_state`: source, date, the row sentence,
>   the six metrics, `left_out` with each empty stock's reason); a "Revenue from the filings." caveat on
>   every revenue row; `#provenance-revenue` in Data provenance; the footer's `#foot-src` reads "...,
>   revenue from SEC filings". All sentences are Python constants; the page writes none. Claims
>   `drilldown.filed_revenue` and `drilldown.filed_revenue_guarded`.
> - **A throwaway full run under the change** (`run_screener.py --fresh`, 06:09-06:31, run `b05e08decaaa`):
>   the switch fired (503/503 without Yahoo revenue; 481 filled; CPT, HBAN, IBKR, MTB guarded; RKT, SN
>   unfiled - the 12-09 rehearsal's population exactly); `[CALC] Reproduced 3979 category scores and 498
>   composites`; **`check_run_health.py`: HEALTH: PASS** - continuity against the live page Spearman 0.990,
>   2 new top-25, 0 below #40. `check_published_claims.py` on it first failed 5 tests: each slices the page
>   source on the literal `function renderProvenance(s)`, which I had changed to take a ticker. Kept the
>   signature (the ticker is `PROV_TICKER`, set by `renderSheet`) rather than edit five tests' anchors;
>   then **`rehearse_publish.py` on that run with the final code: PASS** (page tests and claims gate).
>   Then every artifact restored with git, the 11 files it added deleted (all stamped 06:30), the run
>   directory emptied and removed.
> - **Looked at it** (that run's page, 1440 and 375px): MSFT's revenue-growth row shows the filed quarters
>   ($92.3B against $77.7B, quarters ended 2026-09-30 / 2025-09-30), "Rebuilt from the inputs above: the
>   same 18.8% that was scored", then the source note; CPT's row and Data provenance give the guard's
>   reason; footer names SEC filings; no page errors. Not measured: the 375px page height before/after -
>   with Yahoo's revenue (today's published page) nothing renders differently; with the switch on, one
>   footer clause and a note inside rows and a panel that are closed by default.
> - **Words:** the row note is 39 words, the guard reason 36; both appear only while the switch is on.
>   Nothing taken off to balance it - the note is what condition 3 requires, and it is a caveat.
> - `tests/test_filed_revenue_wiring.py` (13; four in the browser, each stating its own stock and
> ...

---

If a run says **refused by its publish gates** or **held back by its gates**, that is the safety
gates working: the live dashboard was left untouched rather than published with bad data.
`logs/` has the detail, and `ROLLBACK.md` covers undoing anything.

<!-- run-status {"date":"2026-12-10","inputs":["beneish_m_score","ev_sales","revenue_cagr_3yr","revenue_growth"],"kind":"inputs_missing","published":false,"v":1} -->
