# Morning Brief - Tuesday 15 December 2026, 02:58

Written automatically after each run. Newest state only - the full
history is in `NIGHTLY_LOG.md`.

## At a glance

| | |
|---|---|
| Data run (2 AM) | **completed** - last ran today |
| Code session (latest) | **completed** - last ran today |
| Dashboard data from | 2026-12-15 02:29 |
| Stocks scored | 498 |
| With a price | 498/498 |
| With an analyst target | 496/498 |
| Top 5 | APA, HST, EXPE, EG, VLO |
| Ranking's lean on growth | -0.007 (within the review's +-0.05 band; 2026-10-13 read -0.009) |
| Shipped to readers | 33 commit(s) changed what a reader sees, 1 methodology change(s), in the last 7 days |
| Evidence for weight changes | 6 of 8 needed at the 1m horizon (68 rows, but overlapping windows are not independent; 182 rows across all horizons), newest 1m run date 2026-11-13 (32 days ago, bound 40) |
| Context signals | up to 2 effective observations of 8 needed. Not enough for a t-statistic yet. |
| Inputs vs SEC filings | total assets 458/458 within 0.5%; operating cash flow 444/445 within 0.5%; net income 432/456 within 0.5%; market value 449/486 within 5%; 28 scored a quarter behind a filing over 30 days old; 2 with no filing in the cache for 165 days; filings cached 4 days ago |
| Top 25, worth a look | HST (#2: net income 1.29x after-tax operating income); EXPE (#3: equity 6.2% of assets); BBY (#7: a period behind its filings); CF (#9: net income 15% off the filing); NTAP (#11: a period behind its filings); PSX (#12: net income 1.28x after-tax operating income); DXCM (#13: operating cash flow 36% off the filing); TPR (#20: equity 5.2% of assets); ES (#23: a period behind its filings) |
| Data run timing | **21 min** total; slowest `fetch.tickers` 714 s, `snapshot` 203 s, `fetch.retry` 109 s; **26 tickers rate-limited** |
| Code-session login | 2026-12-30 20:32 (15 days) |
| Context coverage | options usable 439/498 (59 quotes-closed) - insider from SEC 498/498 - earnings variability 439 |

## Coming up

Dates the project has committed to. A past-due line stays until the session that
does it deletes it from `COMING_UP` in `scripts/write_brief.py`.

- 2026-12-15 (**today**) - Decide the year-to-date-column proposal (score a stock on the filed twelve months when its operating cash flow provably counts part of a year twice): re-run `research/measurements/2026-11-17-ytd-signature-history.py`; section 7's four conditions were written before any further page was read. Its status line reads WAITING, not OPEN, until then. `research/2026-11-17-ytd-in-a-quarterly-column.md`
- 2026-12-15 (**today**) - Re-run the filing cross-check's range table over the runs from 2026-11-18 (`research/measurements/2026-11-17-filing-crosscheck-range.py`); promote total assets, equity and operating cash flow to a gate at 25 only if each stayed <= 5 on every one. The 2026-11-16 re-run was NOT met (operating cash flow 10; section 6). Read section 7 first: the check cannot see 20 companies whose filings the SEC's record stopped carrying, and the rule is unchanged by that. `research/2026-10-14-yahoo-vs-sec.md`
- 2026-12-28 (in 13 days) - The ATM implied volatility's and the put skew's first one-month reading under our own construction (published 2026-11-26): the record counts own_mid readings only, from the 2026-11-27 log; the source's readings are excluded, not spliced. Also re-run `research/measurements/2026-11-26-own-iv-coverage-universe.py` and say whether ours still covers about 418 ATM IVs and 327 skews. `METHODOLOGY_CHANGELOG.md`

## What changed in the repo

- `c81069b data: screener run 2026-12-15 - 498 scored, top: APA HST EXPE EG VLO`
- `7235173 log: correct the time on the night session's after-merge note`
- `6492b8a log: after-the-merge note for the 2026-12-14 night owner session`
- `519f018 log: gate results for the 2026-12-14 night owner session`
- `0bf8720 Commodity links: the 33 companies on an unread inherited sentence pinned to their own 10-K`
- `fb5e08b log: after-the-merge note for the 2026-12-14 evening owner session`
- `8dcdd3a log: gate results for the 2026-12-14 evening owner session`
- `aa45a5c Commodity links: every filing current, 22 companies pinned to their own, a cost is tagged "a cost"`
- `939f133 brief: code session 2026-12-14-midday`
- `33ec018 log, note 8.1, plans: the commodity-valuation proposal decided and built`
- `3f3b521 rebuild page for the sells-valuation sentence`
- `6bd25de What moves this stock: a company that sells a commodity is told its Valuation reads the latest year's flows`
- `6798dfb brief: code session 2026-12-14`
- `0d6fd79 log: gate results for the 2026-12-14 06:00 session`
- `8609e58 log: 2026-12-14 06:00 session`

## The session's own account

> 2026-12-14 (owner-run, night) - The 33 companies on a sentence nobody had read against their own filing: read, pinned, second-read
> 
> **Health (rule 8, all five):** last code session ran? yes - `logs/nightly-2026-12-14_130001-midday.log` (completed). Data loop published? yes - `logs/datarun-2026-12-14_020001.log` (completed; HEALTH: PASS). Evidence base at `1m`: 6 of 8 needed at the 1m horizon (67 rows, but overlapping windows are not independent; 178 rows across all horizons), newest 1m run date 2026-11-10 (34 days ago, bound 40). Priority 0: `allow_auto_apply` **false**. Top open roadmap item: **0.13, The Factor Lab** (age **63 days**; a standing programme, last advanced **19 days** ago per `plan/factor-lab.md` (bound 21)); also open: 0.14 61d. Shipped to readers: 38 commit(s) changed what a reader sees, 1 methodology change(s), in the last 7 days.
> 
> **Tests:** before 4,901 passed / 1 skipped (the evening entry's final tree, `main` unmoved since but for a log line); after 4,901 passed / 1 skipped.
> **Gates (on the tree before this line):** 1 - 4,901 passed, 1 skipped; 2 - DRY-RUN PASSED; 3 - `index.html` 1,043,546 bytes, `node --check` exit 0 on all three payload files; 4 - clean; 5 - REHEARSAL PASSED (381 page tests; PUBLISHED CLAIMS PASS, 2,613; published files restored byte for byte). It printed `ENGINE CHANGED (industry_view.py)` - the evening's one-word comment change, nothing of this session's.
> **Owner queue:** the evening entry's Next 3, on the owner's go-ahead at 21:36 (*"Yes, read them"*). `logs/.owner-session` held from 21:36. `git stash list` empty.
> 
> ### Did
> 
> - **33 companies pinned to their own current 10-K, 61 links** - the 23 regulated electric utilities, Bunge, Halliburton, Baker Hughes, Targa, Williams, NRG, NVR, Pulte, D.R. Horton, Lennar. The file holds **247 links, 107 companies, 143 pages**; every filing cited was filed in 2025 (40 links) or 2026 (198); 9 links cite a page not on sec.gov.
> - **Two readers for every link.** A first reader had the filing and the inherited sentence and wrote what the company's own filing says, with the passage (72 drafted, every passage on its page; I kept at most two a company). A second reader had the filing and the sentence only: **53 confirmed, 8 said more than the page, 0 not found.** The eight each dropped a qualifier the filing attaches ("prudently incurred", "in general", "unless a commission finds ... imprudent") and took the reader's narrower wording. Three more were reworded where the reader confirmed but named a step - Edison International's filing gives its own-generation share as 15% in one place and 18% in another, so its sentence carries no figure. All 61 of the second readers' quotes are on their pages.
> - **What the filings say that the inherited sentence did not** (`research/2026-12-13-commodity-ties.md` section 12): all 23 utilities say fuel, purchased power or gas cost is recovered from customers; nine carry pass-through links only; Exelon, Eversource and Con Edison do not generate the power they deliver and had been told about generating fuel. **Five inherited claims were not in the company's filing and are gone:** FirstEnergy's natural gas (its plants are coal), Williams's crude oil ("do not have material direct exposure to crude oil prices"), NRG's wholesale price as revenue (it is a retail seller), Bunge's crush margins, Bunge's corn milling (sold 2025). PSEG's gas link is tagged "tied", not a cost: its plants are nuclear and gas reaches it through the power price.
> - **Looked at it** on a gitignored copy of the page carrying the new links, at desktop width and 375px - Eversource, FirstEnergy, PSEG, NRG, Williams, Lennar, Bunge, Edison International, Duke, Targa, Pulte. Each card names the company's own 10-K and says "Links are researched for this company". Duke's card at 375px: **433px before, 585px after** (two sentences where there was one), 343 wide, nothing past the right edge, no console errors; it sits inside a part that opens, so the sheet's height is unchanged until it is opened. Three labels were renamed after looking (PSEG's and PG&E's second link read "natural gas and electricity and natural gas" on the summary line; Alliant's "natural gas and coal, tied to natural gas").
> - **Words:** the file's sentences total 3,288 (2,259 before). A utility's card goes from one sentence to two (Duke 14 words -> 33). The added sentence is the one that says the cost does not reach profit - the caveat - so it stays; third links the first readers offered for nine companies were left out.
> - Records: note section 12, `plan/industry-view.md` (queue item 10 and Progress), `OWNER_FOCUS.md`, `plan/dashboard-inventory.md`, the file's own `second_reader` note.
> 
> ### Evidence / research
> 
> - 23 current 10-Ks from sec.gov (46 requests, one every 1.5 s, no refusal), ten already fetched in the evening. The passages are in the file under `seen`.
> 
> ### Methodology changed
> 
> - None. Display only (settled row "ctx"); no score, weight or rank reads a link. `industry_links.json` is the only file a run reads that changed.
> 
> ### Tried and rejected
> 
> - **A third link** where the filing offered one (Duke's, WEC's, Southern's and PPL's gas distribution; NextEra's gas and oil production; Bunge's biofuels; Williams's deepwater crude pipelines; Con Edison's plant sale): fewer words, and two links already say what moves the cost and that it is passed on.
> - **Edison International's "about 18% of the power it delivered came from its own plants; about 5% was natural gas"**: confirmed word for word, but the same filing says 15% elsewhere. A figure the source states two ways is not printed.
> - **Tagging PSEG's gas link "its revenue"** (the first reader's choice): it does not sell gas, and that tag switches on the card's sentence about Valuation reading a commodity seller's latest year.
> - **Dropping Lennar's lumber**: its filing names lumber once, among imported materials whose tariffs raise costs. Weakest of the 61; kept, in those words, because the page says it.
> 
> ### Set aside
> 
> - **Found while counting, not done:** 12 companies in an industry sourced from two filings show one sentence from the *other* company's (GM, Coca-Cola, Lennox, Carrier, Vertiv, Hubbell, General Mills, Darden, McDonald's, Nucor, Steel Dynamics, Vistra); 19 whose relation was documented by name on 12-13 still show their industry's wording (ONEOK the weakest); the industry rows for Regulated Electric and Residential Construction still carry the EIA and NAHB sentences no company inherits. None carries a figure. `plan/industry-view.md` queue item 10 (a)-(c).
> - **The 40 links on a 10-K filed in 2025**, and newer editions of the 9 non-sec.gov pages: queue item 0.
> - **Evening Next 1** (0.14's re-measurement, the DexCom conditions): due on or after 2026-12-15.
> - **Evening Next 2** (read the 02:00 run's "Industry view:" line; open J.B. Hunt and Lowe's live): after that run - restated below with this session's numbers.
> - **Methodology phase 3 step 4**, **log the tie per run**: not touched.
> - **0.13, the Factor Lab:** not deferred - Friday 2026-12-18 (19 days, bound 21).
> 
> ### Next
> 
> 1. On or after 2026-12-15: 0.14's pre-registered re-measurement and the DexCom conditions (unchanged).
> 2. After the 2026-12-15 02:00 run: its "Industry view:" line should read 113 industries and still 149 linked companies; tied counts **natural gas 53 (was 54 - FirstEnergy), crude oil 44 (was 45 - Williams), copper 16 (was 15 - PACCAR), gold 4**. Open Duke, Exelon and J.B. Hunt on the live site: each card should name the company's own 10-K.
> ...

---

If a run says **refused by its publish gates** or **held back by its gates**, that is the safety
gates working: the live dashboard was left untouched rather than published with bad data.
`logs/` has the detail, and `ROLLBACK.md` covers undoing anything.

<!-- run-status {"date":"2026-12-15","published":true,"v":1} -->
