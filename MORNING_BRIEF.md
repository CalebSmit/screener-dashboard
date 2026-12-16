# Morning Brief - Wednesday 16 December 2026, 02:27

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
| Shipped to readers | 29 commit(s) changed what a reader sees, 1 methodology change(s), in the last 7 days |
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
- BASELINE main was RED on arrival: 1 pre-existing failure(s). The session did not cause these:
- tests/test_page_shell.py::test_a_missing_context_file_is_said_once_with_a_retry_that_works
- BASELINE fixing a red main outranks the day's focus - gate 1 below will refuse the merge until it is green.
- full output: C:\Users\smitc\OneDrive\Documents\Screener\logs\nightly-2026-12-15_130001-midday.baseline.txt

## What changed in the repo

- `14f9d6a data: screener run 2026-12-16 - 498 scored, top: APA HST EXPE EG BBY`
- `fd811cc log: after-the-merge note for the 2026-12-15 16:30 owner session`
- `ab63fd9 log: 2026-12-15 16:30 owner session - the industry rows checked, one link moved`
- `6aab396 industry links: the Packaged Foods row's grains link moved to General Mills's fiscal 2026 10-K`
- `8b4056d brief: code session 2026-12-15-midday`
- `a28044a log: 2026-12-15 13:00 gate results`
- `5a30a42 log: 2026-12-15 13:00 - checked companies pinned to their own 10-K (queue 10 b)`
- `a0603d6 commodity ties: note section 15, plan and owner item for queue item 10 (b)`
- `994d14f industry links: 11 checked companies and ConocoPhillips pinned to their own fiscal 2025 10-K (queue item 10 b)`
- `ce99ba3 brief: code session 2026-12-15`
- `80b2225 log: 2026-12-15 06:00 - 0.14 gate promoted, DexCom proposal decided (a), industry rows`
- `e61540d industry rows: Regulated Electric says fuel cost is recovered; 7 links to their company's current filing`
- `527e889 0.14: the range table's rule met (section 8); DexCom's year-to-date proposal DECIDED (a)`
- `d9eb4dd health: total assets, equity and operating cash flow off the filings refuse a run over 25 stocks`
- `6b313a2 log: correct the time on the after-merge note`

## The session's own account

> 2026-12-15 (owner-run, 16:30) - The owner's yes to rewording the 13 industry rows: already done at 06:00; checked, and one link it passed over moved
> 
> **Health (rule 8, all five):** last code session ran? yes - `logs/nightly-2026-12-15_130001-midday.log` (completed). Data loop published? yes - `logs/datarun-2026-12-15_022934.log` (completed; HEALTH: PASS). Evidence base at `1m`: 6 of 8 needed at the 1m horizon (68 rows, but overlapping windows are not independent; 182 rows across all horizons), newest 1m run date 2026-11-13 (32 days ago, bound 40). Priority 0: `allow_auto_apply` **false**. Top open roadmap item: **0.13, The Factor Lab** (age **64 days**; a standing programme, last advanced **20 days** ago per `plan/factor-lab.md` (bound 21)); also open: 0.14 62d. Shipped to readers: 30 commit(s) changed what a reader sees, 1 methodology change(s), in the last 7 days.
> 
> **Tests:** before 4,905 passed / 1 skipped (the 13:00 entry's final tree); after 4,905 passed / 1 skipped.
> **Gates (on the tree before this line):** 1 - 4,905 passed, 1 skipped; 2 - DRY-RUN PASSED; 3 - `index.html` 1,043,546 bytes, `node --check` exit 0 on all three payload files; 4 - clean; 5 - REHEARSAL PASSED (381 page tests; PUBLISHED CLAIMS PASS, 2,615; published files restored byte for byte).
> **Owner queue:** the small-hours entry closed by asking the owner whether to reword the 13 industry rows no company inherits; he answered *"Yes"* at 16:31. `logs/.owner-session` held from 16:32. `git stash list` empty.
> 
> ### Did
> 
> - **Read today's two later entries before starting.** The 06:00 session had already done queue item 10 (c) (note section 14): 5 rows changed by moving in a member's current, second-read link verbatim, the agency rows kept with a reason, and "rewording the rows into new industry-level sentences" tried and rejected. Not redone and not reversed.
> - **Checked its result** with a listing of every row no member inherits (14 now, with Oil & Gas E&P) against each source's address and the filing its company is pinned to. One link of the kind the 06:00 session moved was still on an older filing: **Packaged Foods' grains link cited General Mills's fiscal 2025 report on the company's own site**, which a check keyed to sec.gov addresses passes over. Its quoted list named dairy; General Mills's fiscal 2026 10-K, read and second-read this morning, does not.
> - **Moved it the 06:00 way** (commit on `owner/2026-12-15-packaged-foods-row`): the row carries General Mills's fiscal 2026 sentence byte for byte ("Grains (wheat, oats and corn) and meat are among the principal raw materials it uses."), under the row's own label "wheat, oats and corn"; `was_source` keeps the old address. No sentence written, so no new reading. 290 links, 155 pages; six links remain on pages outside sec.gov (EIA 3, NAHB 1, Kinder Morgan 2).
> - **Looked at it** on a gitignored copy of the page, the Industries section's Packaged Foods row at desktop and 375px: three links, each naming its filing; 735px before and after at 375px, page 375 wide, nothing past the right edge, no console errors. Copy deleted, server stopped.
> - **Words:** the file's sentences 4,001 -> 4,006 (a 10-word sentence replaced by a 15-word one that says less: "among the principal raw materials" for "main ingredients, so crop prices move production costs").
> 
> ### Evidence / research
> 
> `research/2026-12-13-commodity-ties.md` section 14, last paragraph. Display only.
> 
> ### Methodology changed
> 
> None.
> 
> ### Tried and rejected
> 
> - **The moved link's own label, "grains and meat"**: the row's summary then read "grains and meat, dairy products and meat". The row keeps its label; the sentence is unchanged.
> - **Rewording the rows the 06:00 session left** (Steel's "largest single cost" where both members' filings say "scrap and scrap substitutes"; the power producers' "largely"; Lennox's "uses a lot of copper"): each was confirmed on its page by a second reader on 2026-12-14 and sits on a current filing. A stricter reading today is not a refutation; changing them would reverse this morning's decision without a new fact.
> 
> ### Set aside
> 
> - **13:00 Next 1** (the 2026-12-16 02:00 run's filing gate and six cards on the live site): that run has not happened.
> - **13:00 Next 3** (queue item 0, the 40 links on a 2025 filing): not the owner's ask this session.
> - **0.13, the Factor Lab:** not deferred - Friday 2026-12-18; it passes its 21-day bound tomorrow, as the 13:00 entry says.
> 
> ### Next
> 
> 1. The 13:00 entry's Next 1, unchanged; add the Industries section's Packaged Foods row (its first link should name General Mills's fiscal 2026 10-K).
> 2. The 13:00 entry's Next 2 and 3, unchanged.
> 
> **After the merge (16:49):** merged as `a3ff56e`, tagged `good/2026-12-15-owner-packaged-foods-row`. Pages built it in 54 s; asked the way a browser does, all five files are whole (dashboard_data.js 475,270 bytes compressed, dashboard_context.js 482,099, dashboard_detail.js 1,076,855) and `check_live_site.py` says the site serves the 02:29 run. The row's new link reaches readers with the 2026-12-16 02:00 run. `logs/.owner-session` removed at the end.

---

If a run says **refused by its publish gates** or **held back by its gates**, that is the safety
gates working: the live dashboard was left untouched rather than published with bad data.
`logs/` has the detail, and `ROLLBACK.md` covers undoing anything.

<!-- run-status {"date":"2026-12-16","published":true,"v":1} -->
