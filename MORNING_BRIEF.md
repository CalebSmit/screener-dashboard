# Morning Brief - Monday 14 December 2026, 02:24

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

## Things that needed attention

- GATE 5 note: ENGINE CHANGED since run 77fdad0f93a8 was scored (filed_revenue.py, run_screener.py): this rehearsal shows the new page code on that run's old scores, so the next 02:00 run is the first to put the new scores before the claims gate. A page branch keyed on a new payload field needs a test that sets the field in the browser (prompts/nightly.md, section 4).

## What changed in the repo

- `6a72068 data: screener run 2026-12-14 - 498 scored, top: HST APA EG EXPE MPC`
- `f45cca8 Brief the scheduled sessions on the researched links: rules in CLAUDE.md and the session prompt, a handover in the log`
- `a32c971 NIGHTLY_LOG: after-merge note for the second-reader session`
- `f5776df A second reader for every source behind a commodity link`
- `e209167 NIGHTLY_LOG: after-merge note for the 2026-12-14 owner session`
- `c7288aa NIGHTLY_LOG 2026-12-14 (owner-run, night): researched links and the What moves this stock card`
- `c9f1191 What moves this stock: the folded definition uses an existing heading, How this is worked out`
- `3c7d69d test_percent_near_zero: a bar's CSS width is not a printed percentage`
- `bde4144 Researched links: the card folded and rebuilt, the page regenerated, the docs`
- `1dffe07 WIP (not gated, not merged): researched links and the What moves this stock card`
- `7572199 NIGHTLY_LOG: after-merge note for the 2026-12-13 late owner session`
- `62a1aaa NIGHTLY_LOG 2026-12-13 (owner-run, late): gold, copper and industry ties`
- `4901cd2 Gold and copper beside crude oil; each stock's ties to its own and other industries`
- `fda76f3 NIGHTLY_LOG: after-merge note for the 2026-12-13 night owner session`
- `015399b NIGHTLY_LOG 2026-12-13 (owner-run, night): crude oil ties and the Industries section`

## The session's own account

> 2026-12-14 (owner-run, small hours) - A second reader for every source behind a commodity link
> 
> **Health (rule 8, all five):** last code session ran? yes - `logs/nightly-2026-12-13_130002-midday.log` (completed). Data loop published? yes - `logs/datarun-2026-12-11_013331.log` (completed; HEALTH: PASS). Evidence base at `1m`: 6 of 8 needed at the 1m horizon (67 rows, but overlapping windows are not independent; 177 rows across all horizons), newest 1m run date 2026-11-10 (34 days ago, bound 40). Priority 0: `allow_auto_apply` **false**. Top open roadmap item: **0.13, The Factor Lab** (age **63 days**; a standing programme, last advanced **19 days** ago per `plan/factor-lab.md` (bound 21)); also open: 0.14 61d. Shipped to readers: 37 commit(s) changed what a reader sees, 1 methodology change(s), in the last 7 days.
> 
> Fifth owner-run session of the night. After the researched links merged, the owner was asked whether to have the other 77 source pages read a second time: *"Check them now"*.
> 
> ### Gates
> 
> Recorded under "After the merge" below, on the final tree.
> 
> ### Did
> 
> - Four independent readers, a quarter of the pages each (78 pages, 130 claims), given the address, the sentence and the first researcher's quote, told to decide from the page alone and to be strict.
> - **`industry_links.json`:** every link carries `second_reader` and, where the reader gave one, `seen` (the phrase on the page). 25 sentences rewritten down to what the page says. 8 links moved to a newer filing (`was_source` keeps the old address); 13 more carry a `newer_source_offered` and stay where they were read.
> - Docs: note section 10, `plan/industry-view.md` queue item 0 and Progress, `OWNER_FOCUS.md`.
> 
> ### Evidence
> 
> - **Verdicts on the 130:** 109 confirmed, 21 partly, **0 not on the page**, 0 unreadable. Every "partly" was a detail the sentence added - what the metal goes into, "main" where the filing says "among", "oil prices" where it says "fuel prices". No link named a commodity its page does not name.
> - **A check on the readers** (a script, not a third opinion): each cited page fetched, the reader's phrase searched for with punctuation and markup ignored. 91 of 92 pages loaded; **106 phrases are on their page word for word**; 4 are a reader's summary (marked); 7 sit on PDFs the script did not read; 20 are the first twelve pages' links, which have no phrase recorded; 13 were not matched - see Set aside.
> - `tests/test_industry_view.py` 20 passed on the new file; no rewritten sentence trips the advice ban (`stock_summary.advice_terms_in`, 0 of 150).
> 
> ### Methodology changed
> 
> None. Context only.
> 
> ### Tried and rejected
> 
> - **Taking a reader's newer filing on its word.** 21 were offered; the phrase the reader quoted was on the newer page for 8. The other 13 went back to the page that was read rather than cite a page nobody matched.
> - **A third pass over the pages for the 13.** The filings site answered HTTP 403 after two passes of 92 requests. Not retried in a loop.
> 
> ### Set aside
> 
> - **The 13 links with `newer_source_offered`** (Brown-Forman 3, ADM 3, Casey's, Domino's, Masco, McCormick 2, Tyson 2): open the newer filing, find the phrase, move the link. Slowly - one request a second.
> - **16 links still cite fiscal 2017-2019 filings; 2 cite a third-party copy** (Tyson). Same queue item.
> - **Read the 02:00 run's "Industry view:" line; log the tie per run; the live-site check after every deploy; Methodology phase 3 step 4:** carried over, not touched.
> - **Priority 0.13, the Factor Lab:** not deferred - Friday 2026-12-18 is its day.
> 
> ### Next
> 
> 1. The 06:00 session reads the 02:00 run: the first payload with the `industries` block, and the first to carry these sentences.
> 2. `plan/industry-view.md` queue item 0's remainder: the 13 newer filings.
> 
> **After the merge** (`89e7a27`, tag `good/2026-12-14-owner-second-reader`; `origin/main` had not moved). Gates on the final tree: 1 - **4,897 passed, 3 skipped**; 2 - DRY-RUN PASSED; 3 - `index.html` 1,042,908 bytes, `node --check` exit 0 on the three payload files; 4 - clean; 5 - **REHEARSAL PASSED** (381 page tests; PUBLISHED CLAIMS: PASS, 2,611 passed; ENGINE CHANGED printed, as before). Pages built it in 42 s; asked for as a browser asks, all five files are whole (`index.html` 267,189 bytes compressed, `dashboard_data.js` 468,048, `dashboard_context.js` 459,469, `dashboard_detail.js` 1,077,410, `signals.json` 1,376); the live page at 1440 and 375 shows 498 rows, no sideways scroll, no console errors. No page file changed in this session - the rewritten sentences reach readers with the 02:00 run. `logs/.owner-session` removed; tree clean at 01:06.
> 
> ...

---

If a run says **refused by its publish gates** or **held back by its gates**, that is the safety
gates working: the live dashboard was left untouched rather than published with bad data.
`logs/` has the detail, and `ROLLBACK.md` covers undoing anything.

<!-- run-status {"date":"2026-12-14","published":true,"v":1} -->
