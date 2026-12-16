# Morning Brief - Wednesday 16 December 2026, 06:52

Written automatically after each run. Newest state only - the full
history is in `NIGHTLY_LOG.md`.

## At a glance

| | |
|---|---|
| Data run (2 AM) | **completed** - last ran today |
| Code session (latest) | **completed** - last ran today |
| Dashboard data from | 2026-12-16 02:00 |
| Stocks scored | 498 |
| With a price | 498/498 |
| With an analyst target | 496/498 |
| Top 5 | APA, HST, EXPE, EG, BBY |
| Ranking's lean on growth | -0.010 (within the review's +-0.05 band; 2026-10-13 read -0.009) |
| Shipped to readers | 30 commit(s) changed what a reader sees, 1 methodology change(s), in the last 7 days |
| Evidence for weight changes | 6 of 8 needed at the 1m horizon (68 rows, but overlapping windows are not independent; 182 rows across all horizons), newest 1m run date 2026-11-13 (33 days ago, bound 40) |
| Context signals | up to 2 effective observations of 8 needed. Not enough for a t-statistic yet. |
| Inputs vs SEC filings | total assets 458/458 within 0.5%; operating cash flow 444/445 within 0.5%; net income 432/456 within 0.5%; market value 449/486 within 5%; 28 scored a quarter behind a filing over 30 days old; 2 with no filing in the cache for 165 days; filings cached 5 days ago |
| Top 25, worth a look | HST (#2: net income 1.29x after-tax operating income); EXPE (#3: equity 6.2% of assets); BBY (#5: a period behind its filings); CF (#7: net income 15% off the filing); DXCM (#11: operating cash flow 36% off the filing); PSX (#13: net income 1.28x after-tax operating income); NTAP (#14: a period behind its filings); TPR (#19: equity 5.2% of assets); ES (#25: a period behind its filings) |
| Data run timing | **21 min** total; slowest `fetch.tickers` 652 s, `fetch.retry` 122 s, `context.sec_insider` 120 s; **33 tickers rate-limited** |
| Code-session login | 2026-12-30 20:32 (14 days) |
| Context coverage | options usable 454/498 (44 quotes-closed) - insider from SEC 498/498 - earnings variability 439 |

## Coming up

Dates the project has committed to. A past-due line stays until the session that
does it deletes it from `COMING_UP` in `scripts/write_brief.py`.

- 2026-12-28 (in 12 days) - The ATM implied volatility's and the put skew's first one-month reading under our own construction (published 2026-11-26): the record counts own_mid readings only, from the 2026-11-27 log; the source's readings are excluded, not spliced. Also re-run `research/measurements/2026-11-26-own-iv-coverage-universe.py` and say whether ours still covers about 418 ATM IVs and 327 skews. `METHODOLOGY_CHANGELOG.md`

## Things that needed attention

- Could not read .claude.json to verify trust: Cannot convert the JSON string because a dictionary that was converted from the string contains the duplicated keys 'c:/dev/snowboardpro' and 'C:/dev/snowboardpro'.
- GATE 5 note: ENGINE CHANGED since run b7d5dba47b3e was scored (industry_view.py): this rehearsal shows the new page code on that run's old scores, so the next 02:00 run is the first to put the new scores before the claims gate. A page branch keyed on a new payload field needs a test that sets the field in the browser (prompts/nightly.md, section 4).

## What changed in the repo

- `652c0c3 log: 2026-12-16 06:00 synthesis`
- `c5b12b2 page: rebuilt from the generator (the commodity card's Valuation sentence reads ctx.vf); payload byte-identical`
- `d02a2a4 synthesis 2026-12-16: filed revenue read against the other categories; share rule kept and sourced`
- `d53d1b9 wip: the industry fixture states ctx.vf instead of inheriting it from row 1 (rehearsal passes)`
- `1787d2f wip: the sells-a-commodity card names only the Valuation flows the stock's own score read`
- `9395baf brief: data run 2026-12-16`
- `14f9d6a data: screener run 2026-12-16 - 498 scored, top: APA HST EXPE EG BBY`
- `fd811cc log: after-the-merge note for the 2026-12-15 16:30 owner session`
- `ab63fd9 log: 2026-12-15 16:30 owner session - the industry rows checked, one link moved`
- `6aab396 industry links: the Packaged Foods row's grains link moved to General Mills's fiscal 2026 10-K`
- `8b4056d brief: code session 2026-12-15-midday`
- `a28044a log: 2026-12-15 13:00 gate results`
- `5a30a42 log: 2026-12-15 13:00 - checked companies pinned to their own 10-K (queue 10 b)`
- `a0603d6 commodity ties: note section 15, plan and owner item for queue item 10 (b)`
- `994d14f industry links: 11 checked companies and ConocoPhillips pinned to their own fiscal 2025 10-K (queue item 10 b)`

## The session's own account

> 2026-12-16 - SYNTHESIS. Filed revenue read against the other categories as it has published: the within-category share rule tested and sourced (kept), and the commodity card's Valuation sentence, false for APA (#1) and XOM, fixed
> 
> **Health (rule 8, all five):** last code session ran? yes - `logs/nightly-2026-12-15_130001-midday.log` (completed). Data loop published? yes - `logs/datarun-2026-12-16_020001.log` (completed; HEALTH: PASS). Evidence base at `1m`: 6 of 8 needed at the 1m horizon (68 rows, but overlapping windows are not independent; 182 rows across all horizons), newest 1m run date 2026-11-13 (33 days ago, bound 40). Priority 0: `allow_auto_apply` **false**. Top open roadmap item: **0.13, The Factor Lab** (age **65 days**; a standing programme, last advanced **21 days** ago per `plan/factor-lab.md` (bound 21)); also open: 0.14 63d. Shipped to readers: 29 commit(s) changed what a reader sees, 1 methodology change(s), in the last 7 days.
> **Tests:** before 4905 passed / 1 skipped (runner baseline, GREEN); after 4907 passed / 1 skipped (+2 new).
> **Owner queue / rotation:** the rotation's synthesis. Stash list empty; no open proposals; no owner session.
> The owner items (commodity view, fewer words) were not advanced as items - this session's fix lands on
> the commodity card, but as a page-truth defect, not queue work. The lab's clock reads 21 days, at its
> bound; Friday 2026-12-18 is its day (EarningsSurprise), so it is not late yet.
> 
> ### Did
> - **Subject:** every methodology change since the 2026-11-25 synthesis. Only one touches the score - the
>   2026-12-10 filed-revenue switch - and the 12-09 session had read it as a proposal. Read it as published
>   (seven pages, all on filed revenue) and against the 12-14 commodity card, the other change about the
>   same numbers. Note: `research/2026-12-16-synthesis-filed-revenue-and-the-commodity-card.md`.
> - **Measured:** 5 non-financial stocks have none of the four revenue metrics (APA, CPT, DTE, VMRK, XEL);
>   LHX and XOM lack the twelve-month figure. APA was #2-#4 on Yahoo's revenue and is #1 on filings, its
>   Valuation 85 -> 92 once EV/sales went and its weight was shared. The five moved more than everyone in
>   every revenue category (median Growth 8.1 vs 0.8).
> - **The share rule, tested and sourced, kept (no methodology change):** premise (the category's other
>   metrics are informative) holds for EV/sales +0.57 and revenue growth +0.50, weak for 3-year CAGR +0.29,
>   fails for Beneish -0.05; filling Beneish at 50 instead would move no composite more than 0.77 points.
>   Practice read in the PDFs this session: Barra USE4 notes (2011) p. 9, MSCI Quality Indexes Methodology
>   (May 2025) Appendix II p. 10 - both use the remaining variables. The 11-19 note's unsourced "Practice"
>   paragraph now points to them; the 12-10 changelog entry has a "Read back" paragraph.
> - **Defect fixed (display only):** the 12-14 sentence "Its Valuation score reads its latest year's
>   revenue, earnings and cash flow" was false for APA and XOM from the day it shipped - their Valuation
>   read no revenue. Its claim was checked against the weight profile, not the stock.
>   `industry_view.valuation_flows` -> `ctx.vf`; the card names only the flows read. 2 of the 32 sells-linked
>   stocks change. Claim `context.sells_valuation` widened, two tests (one in the browser with a positive
>   control). The industry fixture now states `ctx.vf` instead of inheriting it from row 1 - the rehearsal
>   caught that (APA is row 1). Seen on the rehearsed page at 1440px: APA "earnings and cash flow", CVX
>   unchanged; scrollWidth 1440. At 375px the text is the same (card under the folded section). The 375px
>   page height is unchanged - one sentence shortened by two words on two stocks. **Words:** -2 on 2 cards.
>   `ctx.vf` reaches the live page with the 02:00 run; until then the card falls back to the old sentence.
> 
> ### Evidence / research
> - Menchero, Orr & Wang (2011), *Barra USE4 Methodology Notes*, p. 9 (read): non-missing descriptors
>   within a style factor are used; imputation only when all are missing.
> - MSCI (2025), *Quality Indexes Methodology*, Appendix II p. 10 (read): missing earnings variability ->
>   scored on ROE and D/E; missing ROE or D/E -> not scored. June 2017 version averaged what was present.
> - Measurements: `research/measurements/2026-12-16-*.py` (six scripts, read-only).
> 
> ### Methodology changed
> - None. A "Read back 2026-12-16" paragraph under the 2026-12-10 entry records the test and its result.
> 
> ...

---

If a run says **refused by its publish gates** or **held back by its gates**, that is the safety
gates working: the live dashboard was left untouched rather than published with bad data.
`logs/` has the detail, and `ROLLBACK.md` covers undoing anything.

<!-- run-status {"date":"2026-12-16","published":true,"v":1} -->
