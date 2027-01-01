# Morning Brief - Friday 01 January 2027, 06:52

Written automatically after each run. Newest state only - the full
history is in `NIGHTLY_LOG.md`.

## At a glance

| | |
|---|---|
| Data run (2 AM) | **completed** - last ran today |
| Code session (latest) | **completed** - last ran today |
| Dashboard data from | 2027-01-01 02:57 |
| Stocks scored | 498 |
| With a price | 498/498 |
| With an analyst target | 496/498 |
| Top 5 | HST, APA, EG, BBY, CF |
| Ranking's lean on growth | -0.026 (within the review's +-0.05 band; 2026-10-13 read -0.009) |
| Shipped to readers | 10 commit(s) changed what a reader sees, 5 methodology change(s), in the last 7 days |
| Evidence for weight changes | 7 of 8 needed at the 1m horizon (80 rows, but overlapping windows are not independent; 218 rows across all horizons), newest 1m run date 2026-12-01 (31 days ago, bound 40) |
| Context signals | up to 2 effective observations of 8 needed. Not enough for a t-statistic yet. |
| Inputs vs SEC filings | total assets 463/463 within 0.5%; operating cash flow 448/451 within 0.5%; net income 436/462 within 0.5%; market value 448/486 within 5%; 45 scored a quarter behind a filing over 30 days old; 1 with no filing in the cache for 165 days; filings cached 3 days ago |
| Revenue source | **SEC filings** - Yahoo served none for 503 of 503; **17** read a fiscal year behind their newest 10-K, because Yahoo's annual statement has not added it (A, ADI, AMAT, AVGO, BDX, CIEN and 11 more); 1 with no 10-K for Yahoo's year, fiscal-year revenue empty (CLX) |
| Top 25, worth a look | HST (#1: net income 1.29x after-tax operating income); BBY (#4: a period behind its filings); CF (#5: net income 15% off the filing); DXCM (#6: operating cash flow 36% off the filing); MU (#8: revenue 27% off the filing, a period behind its filings); EXPE (#10: equity 6.2% of assets); PSX (#12: net income 1.28x after-tax operating income); ES (#16: a period behind its filings); NTAP (#24: a period behind its filings) |
| Data run timing | **21 min** total; slowest `fetch.tickers` 655 s, `context.options_pass` 178 s, `fetch.retry` 117 s; **38 tickers rate-limited** |
| Code-session login | 2027-01-27 18:43 (26 days) |
| Context coverage | options usable 408/498 - insider from SEC 498/498 - earnings variability 439 |

## Things that needed attention

- Could not read .claude.json to verify trust: Cannot convert the JSON string because a dictionary that was converted from the string contains the duplicated keys 'c:/dev/snowboardpro' and 'C:/dev/snowboardpro'.
- GATE 5 note: ENGINE CHANGED since run cb5b123f9b2c was scored (run_screener.py): this rehearsal shows the new page code on that run's old scores, so the next 02:00 run is the first to put the new scores before the claims gate. A page branch keyed on a new payload field needs a test that sets the field in the browser (prompts/nightly.md, section 4).

## What changed in the repo

- `de76358 log: gate results`
- `96ee3e6 page: the methodology's lab paragraph links experiment 22 (rebuild_page; payload byte-identical)`
- `3e32f2c log: 2027-01-01 06:00 - experiment 22; owner item's progress line`
- `5fb9c2c note: experiment 22 - the authors' own momentum portfolios, 15 of 15, second-read; plan queue and Progress`
- `928a594 lab: experiment 22 gets a short menu name; experiment 2's two open details it answered now say so`
- `6ff6eb3 lab: experiment 22 - Daniel & Moskowitz (2016) on the authors' own momentum portfolios, 15 of 15 within (predicted 13-15)`
- `a66f7a4 lab: experiment 22 pre-registered - Daniel & Moskowitz (2016) on the authors' own momentum portfolios; experiment 2's figures (checked against the published article) and tolerances, the data file and the prediction, before any return is read`
- `5fc58cf second opinion: the records - the refused 02:00 run and its retry, the task moved to the main checkout`
- `ad13f77 brief: data run 2027-01-01`
- `c148b6a data: screener run 2027-01-01 - 498 scored, top: HST APA EG BBY CF`
- `33f56ec tests: the priced-session tests follow the page's year rule - the first run of January names December's close with its year`
- `3504d50 brief: data run 2027-01-01`
- `5c9a984 second opinion: the records - registered, the probe and the memorization check, Test 1 waiting on the owner`
- `be0ef16 second opinion: the pre-registration - registry committed before any Test 1 read`
- `204c52f second opinion M10, sixth part: the memorization check and its command, the Test 1 sample command, the gate report reads a stored read's real shape`

## The session's own account

> 2027-01-01 - THE FACTOR LAB: experiment 22 - Daniel & Moskowitz (2016) on the authors' own momentum portfolios, 15 of 15 within (predicted 13-15); experiment 2's six misses were the portfolio's construction, not the pattern
> 
> **Health (rule 8, all five):** last code session ran? yes - `logs/nightly-2026-12-31_130000-midday.log` (completed). Data loop published? yes - `logs/datarun-2027-01-01_025707.log` (completed; HEALTH: PASS - the 02:00 run was refused and its 02:57 retry published, per the owner-run entry above). Evidence base at `1m`: **80 rows, newest 2026-12-01 (31 days ago, bound 40), 7 effective of 8.** Priority 0: `allow_auto_apply` **false**. Top open roadmap item: **0.13, The Factor Lab** (opened 2026-10-12, **81 days**; standing programme, last advanced **0 days** ago after this session - it was 14 at the start, bound 21); also open: 0.14, 79 days. Shipped to readers: 10 commits, 5 methodology changes, in the last 7 days. No branch held back.
> **Tests:** before 5,583 passed / 9 skipped / 0 failed; after 5,588 / 9 / 0 (+5, experiment 22). The first after-run failed one test, `test_rebuild_page` (the committed page embeds the methodology paragraph the new link changed) - fixed with `scripts/rebuild_page.py` (one link in index.html/dashboard.html, payload byte-identical). Gate 2 dry run OK; gate 3 `index.html` 1,082,845 bytes, `node --check` OK; gate 5 `rehearse_publish.py --changed-since main` PASSED (it printed ENGINE CHANGED for run_screener.py - the only change there is that one link; no test asserts the old wording).
> **Owner queue / rotation:** `git stash list` empty; no owner marker; no open proposal. The owner's items wait on him (the second opinion's Test 1 pace and two more questions; the commodity item's owner-call rows) or are owner-run. Friday, not a retrospective (the last was 12-25): the lab's day, as both of yesterday's entries nominated.
> 
> ### Did
> - **Tried the nominated experiment first and could not get the paper.** Cooper, Gulen & Schill (2008) Table II Panel C (the large-firm alpha): both core.ac.uk copies 403, a super.so copy 404 (and its Wayback copy), the Yale course link was a different paper, no Wayback PDF of the publisher's. None worked around; recorded in queue row 7b so the next session does not repeat the hunt (the 10-19 reader never recorded its source).
> - **Took queue row 2b instead: experiment 2 on the authors' own portfolios.** Kent Daniel's data page: no login, **no stated terms** (the French library's position - only the derived WML is published, with attribution). The authors' notes (`mom_data.pdf`) say their baseline uses all-firm breakpoints and the library's deciles are their NYSE version - the reason experiment 2's loser decile earned ~3 points a year more.
> - **Pre-registered before any return was read** (`a66f7a4`): experiment 2's fifteen figures and tolerances unchanged (written 2026-10-12), the file (`m_m_pt_tot.txt`, 2017 release counted so there are months after the paper; 2014 release diagnostic only), prediction 13-15 of 15. First checked every reference figure against the **published** article (experiment 2 only had the 2015 draft): all fifteen identical in print, pages now cited (pp. 224-232).
> - **Result: 15 of 15 within** (experiment 2: 9 of 15). All six misses close: mean 18.23 vs 17.9, volatility 30.01 vs 30.0, Sharpe 0.61, alpha 1.89 vs 1.85, gamma0 1.96 vs 1.955, worst month -75.12 vs -74.36. On the 2014 release (the paper's data) the 15 worst months equal Table 2 to the hundredth. After the paper (2013-04..2016-12, 45 months): 0.20% a month, t 0.18, no panic-state month. A null matches 7 of 15 (rule 8; the market figures and counts).
> - **Second reader** (subagent, no `factor_lab` import, told the question not the answer): every figure on both releases to the printed decimal; noted the paper's text/table Sharpe conflict (0.71 vs 0.60), already recorded. Script kept: `research/measurements/2027-01-01-lab-momentum-authors-second-reading.py`.
> - **Built:** a `crashes` record can name its own series (`crash_data`) from a lazy part (`lab_data_momentum_dm.js`, ~1 KB); `momentum_dm_data` refuses a file whose months would not line up index-for-index with the market series (two tests on a synthetic archive); `--fetch` downloads the release. The five moved together: `EXPERIMENTS`, `TAKEAWAYS`, `CATEGORY_MAP`, the methodology paragraph (overview regenerated, one line), `ASSET_VERSION` 34 with the `?v=` tags. Experiment 2's two open details it answered now say so. Every other experiment's result is byte-identical before and after the build.
> - **On the page** (headless, 1440 and 375 px): no page errors, the browser's own recomputation agrees with the build (no mismatch banner), years offered 1927-2016, the after-the-paper preset reads "Apr 2013 to Dec 2016 ... never both down and volatile ... +0.20% a month". Experiment 2 unchanged (years to 2026). At 375px the card, claim and verdict ("All 15 figures match") lay out cleanly; the menu picker truncated the long title, so it has a short tab name. Lab page height at 375px for this experiment: 10,115 px (experiment 2's: 10,192).
> 
> ### Evidence / research
> - Daniel, K. & Moskowitz, T. J. (2016), "Momentum crashes", *JFE* 122(2), 221-247, doi:10.1016/j.jfineco.2015.12.002 - published article read (Tables 1, 2, 3, 5, footnote 6). Data: Kent Daniel, "Daniel-Moskowitz Momentum Portfolios", 2014-02 and 2017-03 releases, and their notes. `research/2027-01-01-lab-momentum-authors.md`. No IC or backtest figure used.
> 
> ### Methodology changed
> - None. The regime rule's three numbers are untouched (CLAUDE.md 0.12); the note says this is a check on their source, not a reason to move them.
> 
> ### Tried and rejected
> - Cooper, Gulen & Schill Panel C: paper not obtainable today (above). Not built on the 10-19 note's second-hand figure, because the plan requires reading the table and Panel C's size groups and breakpoints are not in the repo.
> 
> ### Set aside
> - 12-31 (06:00) Next 2, watch the brief's "Revenue source" row: a mid-January watch, nothing to do today.
> - Carried, unchanged: book value among mega-caps (a lab Friday's, not today's - the nominated 7b was tried first); `plan/industry-view.md` items 3, 6, 7 (owner's call) and 9 (rule 5); fewer-words phase 4, the SEO three and universe phase 2 wait on the owner; the owner-run second opinion's open questions are his. DECISIONS.md's per-experiment table stops at 19 (20-22 are in the plan's Progress, which is the live record) - not filled in today.
> - The monthly first-Friday library refresh (`factor_lab.fetch()` for the French files, last done 12-04): not done - it would have moved other experiments' after-the-paper sentences in the same commit as a new experiment. It is the next session's to do on its own.
> 
> ### Next
> 1. **The French library refresh** (upkeep, "not an experiment"): `factor_lab.fetch()` then `--build`; the 12-04 bullet in `plan/factor-lab.md` is the pattern - every replication figure should be identical, and any after-the-paper sentence a test flags is rewritten at its source, never by stretching a bound. The BE-ME file already runs a month ahead of the others.
> 2. Next lab Friday (01-08): Cooper, Gulen & Schill Panel C needs a recorded open copy first; otherwise `plan/factor-lab.md`'s other open rows.

---

If a run says **refused by its publish gates** or **held back by its gates**, that is the safety
gates working: the live dashboard was left untouched rather than published with bad data.
`logs/` has the detail, and `ROLLBACK.md` covers undoing anything.

<!-- run-status {"date":"2027-01-01","published":true,"v":1} -->
