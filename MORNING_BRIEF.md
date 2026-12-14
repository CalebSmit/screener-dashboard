# Morning Brief - Monday 14 December 2026, 13:37

Written automatically after each run. Newest state only - the full
history is in `NIGHTLY_LOG.md`.

## At a glance

| | |
|---|---|
| Data run (2 AM) | **completed** - last ran today |
| Code session (latest) | **completed** - last ran today |
| Dashboard data from | 2026-12-14 02:00 |
| Stocks scored | 498 |
| With a price | 498/498 |
| With an analyst target | 496/498 |
| Top 5 | HST, APA, EG, EXPE, MPC |
| Ranking's lean on growth | -0.005 (within the review's +-0.05 band; 2026-10-13 read -0.009) |
| Shipped to readers | 37 commit(s) changed what a reader sees, 1 methodology change(s), in the last 7 days |
| Evidence for weight changes | 6 of 8 needed at the 1m horizon (67 rows, but overlapping windows are not independent; 178 rows across all horizons), newest 1m run date 2026-11-10 (34 days ago, bound 40) |
| Context signals | up to 2 effective observations of 8 needed. Not enough for a t-statistic yet. |
| Inputs vs SEC filings | total assets 458/458 within 0.5%; operating cash flow 444/445 within 0.5%; net income 432/456 within 0.5%; market value 449/486 within 5%; 28 scored a quarter behind a filing over 30 days old; 2 with no filing in the cache for 165 days; filings cached 3 days ago |
| Top 25, worth a look | HST (#1: net income 1.29x after-tax operating income); EXPE (#4: equity 6.2% of assets); BBY (#8: a period behind its filings); CF (#10: net income 15% off the filing); PSX (#11: net income 1.28x after-tax operating income); NTAP (#12: a period behind its filings); TPR (#15: equity 5.2% of assets); DXCM (#20: operating cash flow 36% off the filing); ES (#25: a period behind its filings) |
| Data run timing | **19 min** total; slowest `fetch.tickers` 631 s, `fetch.retry` 146 s, `context.sec_insider` 119 s; **42 tickers rate-limited** |
| Code-session login | 2026-12-30 20:32 (16 days) |
| Context coverage | options usable 406/498 (92 quotes-closed) - insider from SEC 498/498 - earnings variability 439 |

## Coming up

Dates the project has committed to. A past-due line stays until the session that
does it deletes it from `COMING_UP` in `scripts/write_brief.py`.

- 2026-12-15 (in 1 day) - Decide the year-to-date-column proposal (score a stock on the filed twelve months when its operating cash flow provably counts part of a year twice): re-run `research/measurements/2026-11-17-ytd-signature-history.py`; section 7's four conditions were written before any further page was read. Its status line reads WAITING, not OPEN, until then. `research/2026-11-17-ytd-in-a-quarterly-column.md`
- 2026-12-15 (in 1 day) - Re-run the filing cross-check's range table over the runs from 2026-11-18 (`research/measurements/2026-11-17-filing-crosscheck-range.py`); promote total assets, equity and operating cash flow to a gate at 25 only if each stayed <= 5 on every one. The 2026-11-16 re-run was NOT met (operating cash flow 10; section 6). Read section 7 first: the check cannot see 20 companies whose filings the SEC's record stopped carrying, and the rule is unchanged by that. `research/2026-10-14-yahoo-vs-sec.md`
- 2026-12-28 (in 14 days) - The ATM implied volatility's and the put skew's first one-month reading under our own construction (published 2026-11-26): the record counts own_mid readings only, from the 2026-11-27 log; the source's readings are excluded, not spliced. Also re-run `research/measurements/2026-11-26-own-iv-coverage-universe.py` and say whether ours still covers about 418 ATM IVs and 327 skews. `METHODOLOGY_CHANGELOG.md`

## What changed in the repo

- `33ec018 log, note 8.1, plans: the commodity-valuation proposal decided and built`
- `3f3b521 rebuild page for the sells-valuation sentence`
- `6bd25de What moves this stock: a company that sells a commodity is told its Valuation reads the latest year's flows`
- `6798dfb brief: code session 2026-12-14`
- `0d6fd79 log: gate results for the 2026-12-14 06:00 session`
- `8609e58 log: 2026-12-14 06:00 session`
- `5fc5999 industry links: the 13 waiting on a newer filing read there, moved, and second-read`
- `6ee0624 research: commodity exposure inside a sector-relative score - disclose, do not neutralise`
- `f042156 wip: research note draft (measured section) and log entry start`
- `78f4323 wip: measure the commodity exposure the published ranking carries`
- `221f6bd brief: data run 2026-12-14`
- `6a72068 data: screener run 2026-12-14 - 498 scored, top: HST APA EG EXPE MPC`
- `f45cca8 Brief the scheduled sessions on the researched links: rules in CLAUDE.md and the session prompt, a handover in the log`
- `a32c971 NIGHTLY_LOG: after-merge note for the second-reader session`
- `f5776df A second reader for every source behind a commodity link`

## The session's own account

> 2026-12-14 (13:00, midday) - QUEUE: the morning's OPEN proposal decided - accepted, reworded, built
> 
> **Health (rule 8, all five):** last code session ran? yes - `logs/nightly-2026-12-14_060001.log` (completed). Data loop published? yes - `logs/datarun-2026-12-14_020001.log` (completed; HEALTH: PASS). Evidence base at `1m`: 6 of 8 needed at the 1m horizon (67 rows, but overlapping windows are not independent; 178 rows across all horizons), newest 1m run date 2026-11-10 (34 days ago, bound 40). Priority 0: `allow_auto_apply` **false**. Top open roadmap item: **0.13, The Factor Lab** (age **63 days**; a standing programme, last advanced **19 days** ago per `plan/factor-lab.md` (bound 21)); also open: 0.14 61d. Shipped to readers: 37 commit(s) changed what a reader sees, 1 methodology change(s), in the last 7 days.
> 
> **Tests:** before 4,899 passed / 1 skipped (the runner's baseline, `BASELINE main is GREEN`); after 4,901 passed / 1 skipped (two new tests), once `index.html` was rebuilt - the first full run failed only `test_rebuild_page` because the committed page predated the generator change, as it should.
> **Gates (on the tree before this entry):** 1 - see Tests; 2 - see the runner; 3 - `index.html` rebuilt by `scripts/rebuild_page.py`, payload byte-identical; 4 - clean after the last commit; 5 - REHEARSAL PASSED (page tests, PUBLISHED CLAIMS PASS, files restored byte for byte).
> **Owner queue / rotation:** QUEUE, carrying on from the 06:00 entry's Next item 1 - decide the OPEN proposal in `research/2026-12-14-commodity-exposure-in-a-sector-relative-score.md` section 8 (the brief's "Waiting for a decision" list; deciding it is an Orient-level job, and it belongs to the open owner item of 2026-12-13). `git stash list` empty; no branch held back.
> 
> ### Did
> 
> - **Decided the proposal: ACCEPTED, reworded, built** (note section 8.1). The What moves this stock card of a company with a `sells` link, not scored as a bank, now says once: *"Its Valuation score reads its latest year's revenue, earnings and cash flow, so a strong year for what it sells can raise that score."* 32 stocks today (APA, MPC, VLO, MU, SNDK, CF ... HD, LOW, WM, RSG). `generate_dashboard.movesCard` / `SELLS_VALUATION`; claim `context.sells_valuation` (made true by `factor_engine.metric_weight_profiles`); two tests in `tests/test_industry_view_page.py` - the branches (sells once a card; buys, tied, no link and a bank get nothing; no advice term), and the premise in the code (every weighted generic Valuation metric is a trailing-twelve-month revenue, earnings or cash-flow figure; the bank profile weights P/B).
> - **Why the proposal's own words did not ship:** (a) it said "earnings and cash flow" while EV/sales (weight 10) is a revenue multiple; (c) its implied consequence, "look cheap", is a banned term; (d) "which rise and fall with this price" asserted each link's strength, too strong for HD, LOW, WM and RSG, as the proposal itself warned. Softened rather than limited: the sentence states what the *score* does and leaves the strength to the sourced sentence above it on the same card. "Past twelve months" became "latest year" because the filings route for revenue reads a fiscal year.
> - **Fixture premise:** the page tests' fixture took `flags` from whichever six stocks lead today's ranking; it now states `is_bank: false` and restores the flags after (row "premise->red").
> - **Paid for** (owner, 2026-12-09): the card's gloss loses "from filings and agency sources" (each link prints its source). Card words for a selling stock +24 -5; other stocks' cards -5 where they have a link, unchanged otherwise.
> - **Looked at it** on the published payload at 1440 and 375px - APA, HD and JPM (no link: no sentence). The sentence sits after the industry row, above "How this is worked out", reads as one short paragraph at 375px; APA's sheet 5,738px at 375px (before not measured - about three lines' difference). No page errors.
> - Records: note section 8.1 and status line; `plan/industry-view.md` queue item 5 and Progress; `plan/dashboard-inventory.md`; `OWNER_FOCUS.md` 2026-12-13 item (stays open - 14 links on 2017-2022 filings remain). `write_brief.open_proposals()` is now empty.
> 
> ### Evidence / research
> 
> - None new. The decision rests on the morning note (Damodaran, *Investment Valuation* 3rd ed. ch. 22 p. 639: unadjusted trailing earnings overvalue a commodity producer at the peak - so a trailing yield flatters it) and on the code: `metric_lineage.LINEAGE` for FCF yield, EV/EBITDA, earnings yield and EV/sales (all TTM), `config.yaml` `metric_weights.valuation` and `bank_metric_weights.valuation`.
> 
> ### Methodology changed
> 
> - None. Display only; the score is untouched (settled row "ctx"). No changelog entry - nothing about how a number is computed changed; the sentence describing it is registered in `claims.py`.
> 
> ### Tried and rejected
> 
> - **Limiting the sentence to links whose words say "most of revenue"** - needs a per-link judgement the links do not record, made again for every new link; the softened wording is true for all 32.
> - **Relying on "no bank sells a commodity today"** - true of today's data only; the card checks `is_bank` and the test sets it both ways.
> 
> ### Set aside
> 
> - **06:00 Next 2 - 0.14's re-measurement and the DexCom conditions:** due on or after 2026-12-15, not today.
> - **Methodology phase 3 step 4** (the other open owner item): not touched - one item a session.
> - **Log the tie per run** (`plan/industry-view.md` queue item 2) and **the 14 links on 2017-2022 filings**: not started.
> - **The live-site check after every deploy:** carried over, not touched.
> - **0.13, the Factor Lab:** not deferred - Friday 2026-12-18 is its day (19 days, bound 21).
> 
> ### Next
> 
> 1. On or after 2026-12-15: 0.14's pre-registered re-measurement (`research/measurements/2026-11-17-filing-crosscheck-range.py` over the runs from 2026-11-18) and the DexCom conditions (`research/2026-11-17-ytd-in-a-quarterly-column.md` section 7).
> 2. After the 2026-12-15 02:00 run publishes: open APA and HD on the live site and confirm the new sentence is there (it reaches readers with that run's page).

---

If a run says **refused by its publish gates** or **held back by its gates**, that is the safety
gates working: the live dashboard was left untouched rather than published with bad data.
`logs/` has the detail, and `ROLLBACK.md` covers undoing anything.

<!-- run-status {"date":"2026-12-14","published":true,"v":1} -->
