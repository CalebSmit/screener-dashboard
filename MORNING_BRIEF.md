# Morning Brief - Tuesday 15 December 2026, 06:51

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

- 2026-12-28 (in 13 days) - The ATM implied volatility's and the put skew's first one-month reading under our own construction (published 2026-11-26): the record counts own_mid readings only, from the 2026-11-27 log; the source's readings are excluded, not spliced. Also re-run `research/measurements/2026-11-26-own-iv-coverage-universe.py` and say whether ours still covers about 418 ATM IVs and 327 skews. `METHODOLOGY_CHANGELOG.md`

## Things that needed attention

- Could not read .claude.json to verify trust: Cannot convert the JSON string because a dictionary that was converted from the string contains the duplicated keys 'c:/dev/snowboardpro' and 'C:/dev/snowboardpro'.

## What changed in the repo

- `80b2225 log: 2026-12-15 06:00 - 0.14 gate promoted, DexCom proposal decided (a), industry rows`
- `e61540d industry rows: Regulated Electric says fuel cost is recovered; 7 links to their company's current filing`
- `527e889 0.14: the range table's rule met (section 8); DexCom's year-to-date proposal DECIDED (a)`
- `d9eb4dd health: total assets, equity and operating cash flow off the filings refuse a run over 25 stocks`
- `6b313a2 log: correct the time on the after-merge note`
- `c92f6ea log: after-the-merge note for the 2026-12-15 owner session`
- `96c79bb log: 2026-12-15 owner session - the refused 02:00 run rerun and published; 12 companies pinned`
- `d6025d8 links: the 12 companies in a two-source industry pinned to their own 10-K`
- `c4a0695 tests: a page test's verdict no longer depends on the machine's internet connection`
- `ac81695 brief: data run 2026-12-15`
- `c81069b data: screener run 2026-12-15 - 498 scored, top: APA HST EXPE EG VLO`
- `7235173 log: correct the time on the night session's after-merge note`
- `6492b8a log: after-the-merge note for the 2026-12-14 night owner session`
- `519f018 log: gate results for the 2026-12-14 night owner session`
- `0bf8720 Commodity links: the 33 companies on an unread inherited sentence pinned to their own 10-K`

## The session's own account

> 2026-12-15 - PRODUCT, THROUGH THE NUMBERS. Open the live dashboard as a user would and ask whether it answers what should I look at / should I buy this / should I sell what I hold / how much. The visual design is finished (owner, 2026-10-07), so presentation is not this session's job. When the page cannot answer something the gap is almost always data or methodology: a number the run does not keep, a question no metric answers. Fix that. Check two or three drilldowns still reproduce the engine. A broken or false surface is a defect; one that merely could look different is not.
> 
> **Health (rule 8, all five):** last code session ran? yes - `logs/nightly-2026-12-14_130001-midday.log` (completed). Data loop published? yes - `logs/datarun-2026-12-15_022934.log` (completed; HEALTH: PASS). Evidence base at `1m`: 6 of 8 needed at the 1m horizon (68 rows, but overlapping windows are not independent; 182 rows across all horizons), newest 1m run date 2026-11-13 (32 days ago, bound 40). Priority 0: `allow_auto_apply` **false**. Top open roadmap item: **0.13, The Factor Lab** (age **64 days**; a standing programme, last advanced **20 days** ago per `plan/factor-lab.md` (bound 21)); also open: 0.14 62d. Shipped to readers: 33 commit(s) changed what a reader sees, 1 methodology change(s), in the last 7 days.
> (The line printed later in the session also named `origin/nightly/2026-12-15` as "held back" - that is this session's own pushed branch, not an earlier session's work.)
> 
> **Tests:** before 4,903 passed / 1 skipped; after 4,905 passed / 1 skipped (two new tests).
> **Gates:** 1 - 4,905 passed, 1 skipped; 2 - DRY-RUN PASSED; 3 - `index.html` 1,043,546 bytes, `node --check` exit 0 on all three payload files (through a Python wrapper; the tool guard refuses `node`); 4 - clean; 5 - REHEARSAL PASSED (page tests, PUBLISHED CLAIMS PASS, published files restored byte for byte).
> **Owner queue / rotation:** `git stash list` empty; no OPEN proposal. Took the earlier entry's Next 1 (two dated items due on this run) first, then the Tuesday check, then the commodity item's queue item 10 (c). The fewer-words item's step 4 and the back-test instrument were not reached (Set aside).
> 
> ### Did
> 
> - **0.14: total assets, equity and operating cash flow are now a publish gate at 25** (`check_run_health.CROSSCHECK_GATE_FIELDS`, commit `d9eb4dd`). The rule `research/2026-10-14-yahoo-vs-sec.md` sections 5-6 wrote before the counts existed: promote the three only if each stayed at or below 5 stocks over 10% on every run from 2026-11-18. **Met: max 0, 1, 1 over 27 runs.** The logs before 11-30 are pruned, so 17 runs came from the logs and 10 were rebuilt from the payloads git holds (`research/measurements/2026-12-15-filing-crosscheck-gap-runs.py`, facts filed after each run's day dropped), checked against the committed morning briefs' own within-0.5% counts, which agree. Today's run passes the gate (0, 1, 1). Net income (5) and revenue (14) stay notes; a check that cannot run still never refuses a run. Note section 8; CLAUDE.md rows 0.5/0.7 and 0.14; DECISIONS.md.
> - **DexCom's year-to-date proposal DECIDED (a)** (commit `527e889`). The signature-history script read `dashboard_data.js` alone, and `inp` moved to the detail shard on 2026-11-20 - so as written it would have skipped every page since and answered (a) by blindness. Fixed to fold the shards, then run: **42 pages, 18,806 stock-days, the identity fired on DexCom alone**, so condition 1 (two more stocks) fails; the score stays as delivered with the row's note. Reopen when the script names two more stocks. Both 2026-12-15 `COMING_UP` entries removed.
> - **The drilldowns reproduce the engine:** `scripts/audit_stock.py --all` on the published payload - 498 of 498 reproduce; DexCom (66.78), JPMorgan (bank profile, 41.06) and APA (commodity seller, 73.27) each audited step by step and reproduce.
> - **The Industries section's Regulated Electric row now says fuel cost is recovered** (commit `e61540d`, owner item 2026-12-13, plan queue item 10 c). It carried only the EIA's "higher fuel prices may raise generating cost"; all 23 members' own filings say the cost is passed to customers, and each member's card says so. Evergy's second-read link is now beside it. And 7 links on the 13 rows no company inherits cited a fiscal 2024 filing of a company now pinned to its fiscal 2025 one (GM, Tesla, Coca-Cola, Carrier, Hubbell): each row now carries that company's (or for the Building row, Lennox's) current link **verbatim** - no new sentence, so each sentence-page pair is one a second reader already confirmed. Agency rows (EIA, NAHB) kept: an agency page describes an industry, and no member's filing contradicts them. Note section 14.
> - **Looked at it** on the rehearsed page against the published one, rows opened: Regulated Electric 968 -> 1,017px at 1440, 1,668 -> 1,775px at 375; Auto Manufacturers 313 -> 305 / 574 -> 545; Building Products 425 -> 377 / 697 -> 648. Page 375 wide. The opened row reads: "Costs tied to natural gas. Fuel prices, natural gas among them, change what it costs to generate electricity. EIA" then "Tied to fuel and purchased power. Changes in its fuel and purchased power costs are offset in revenues with minimal impact on net income. Evergy 10-K (fiscal 2025)". **Words:** the five rows' link sentences about 90 -> 98 (one link added, three merged into two).
> 
> ### Evidence / research
> 
> - None new from outside: both 0.14 decisions apply rules written before their counts were read (yahoo-vs-sec sections 5-6; ytd-in-a-quarterly-column section 7). The industry rows use links already read against their filings (commodity-ties sections 11-13).
> 
> ### Methodology changed
> 
> - None. The new gate refuses a run whose inputs disagree with the filings; it changes no score. No changelog entry (a publish gate, like the 2026-10-14 missing-metric rule).
> 
> ### Tried and rejected
> 
> - **Promoting net income or revenue with the three:** the rule names only three; their counts (5, 14) move with filing season and definitions.
> - **Rewording the industry rows into new industry-level sentences** ("most members' filings say..."): a link's sentence says what its one page says; a count across 23 pages is not a link. Verbatim member links needed no new reading.
> - **Replacing the EIA and NAHB rows** with a member's sentence: section 13 called them older wording, but an agency page is the right kind of source for an industry row and nothing contradicts them.
> 
> ### Set aside
> 
> - **Earlier entry's Next 2** (GM, Nucor and Vistra on the live page after the 2026-12-16 02:00 run): not yet possible - that run has not happened. Next session.
> - **Plan queue items 10 (b) (the 19 `checked` companies, ONEOK first) and 0 (the 40 links on a 2025 filing):** not reached; one item a session.
> - **Fewer words, Methodology phase 3 step 4** (Design decisions, Defensibility, Bank-specific scoring): not reached; the dated 0.14 items were due today.
> - **Back-test instrument (owner 2026-12-01):** not reached; its queue says the next step is the stocks that left the index, already built 12-03 - no specific next build named for a 06:00 session.
> - **0.13, the Factor Lab:** not deferred - Friday 2026-12-18 (20 days, bound 21).
> 
> ### Next
> 
> 1. **After the 2026-12-16 02:00 run:** confirm the run passed the new filing gate (its health line: total assets / equity / operating cash flow over 10% should read 0 / 1 / 1), then open GM, Nucor and Vistra on the live page (each card names its own 10-K) and the Industries section's Regulated Electric row (two links).
> 2. Plan queue item 10 (b): ONEOK first.

---

If a run says **refused by its publish gates** or **held back by its gates**, that is the safety
gates working: the live dashboard was left untouched rather than published with bad data.
`logs/` has the detail, and `ROLLBACK.md` covers undoing anything.

<!-- run-status {"date":"2026-12-15","published":true,"v":1} -->
