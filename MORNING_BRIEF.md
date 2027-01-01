# Morning Brief - Friday 01 January 2027, 13:55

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
| Shipped to readers | 14 commit(s) changed what a reader sees, 5 methodology change(s), in the last 7 days |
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

- `b91bea0 log: 2027-01-01 13:00 - the lab's library refresh`
- `1ccd85f plan: factor lab progress - the 2027-01-01 library refresh (not an experiment)`
- `2c66d53 lab: the monthly library refresh - French files to October 2026 on the 202610 CRSP release, which revised history`
- `5b997df dashboard: the picture leads - a phone opens on the chart; description lines hidden`
- `2ee722f stock sheet: analyst price targets lead the sheet`
- `14a420d dashboard: the look redone - rules, not boxes; no pills; one type and spacing scale`
- `50595ee second opinion: the records - Test 1 on, its first read, the call-cap fix`
- `7c32372 second opinion: Test 1 on at 30 filings a night; it runs after a top-25 call cap, not after the clock or a refusal`
- `0492050 brief: code session 2027-01-01`
- `de76358 log: gate results`
- `96ee3e6 page: the methodology's lab paragraph links experiment 22 (rebuild_page; payload byte-identical)`
- `3e32f2c log: 2027-01-01 06:00 - experiment 22; owner item's progress line`
- `5fb9c2c note: experiment 22 - the authors' own momentum portfolios, 15 of 15, second-read; plan queue and Progress`
- `928a594 lab: experiment 22 gets a short menu name; experiment 2's two open details it answered now say so`
- `6ff6eb3 lab: experiment 22 - Daniel & Moskowitz (2016) on the authors' own momentum portfolios, 15 of 15 within (predicted 13-15)`

## The session's own account

> 2027-01-01 (13:00) - QUEUE: the Factor Lab's monthly library refresh (not an experiment) - the October release revised history; every verdict unchanged, three after-the-paper sentences rewritten at their source
> 
> **Health (rule 8, all five):** last code session ran? yes - `logs/nightly-2027-01-01_060000.log` (completed). Data loop published? yes - `logs/datarun-2027-01-01_025707.log` (completed; HEALTH: PASS). Evidence base at `1m`: **80 rows, newest 2026-12-01 (31 days ago, bound 40), 7 effective of 8.** Priority 0: `allow_auto_apply` **false**. Top open roadmap item: **0.13, The Factor Lab** (opened 2026-10-12, **81 days**; standing programme, last advanced **0 days** ago - this refresh is marked "not an experiment" and does not reset the clock; the 06:00 experiment did); also open: 0.14, 79 days. Shipped to readers: 14 commits, 5 methodology changes, in the last 7 days. No branch held back.
> **Tests:** before 5,589 passed / 9 skipped / 0 failed; after 5,589 / 9 / 0. Gate 2 dry run OK; gate 3 `index.html` 1,086,840 bytes, `node --check` OK on `dashboard_data.js`, `lab_data.js`, `lab_data_split.js`; gate 5 `rehearse_publish.py --changed-since main` PASSED.
> **Owner queue / rotation:** `git stash list` empty; no owner marker; no open proposal. The open owner items are owner-run (the second opinion) or wait on his call (the commodity item's owner-call rows). Today's 06:00 entry's Next 1 taken: the monthly French library refresh, as upkeep on its own.
> 
> ### Did
> - **Refreshed the French files** (`factor_lab.fetch()` only; the pinned OSAP and Daniel-Moskowitz releases left alone) and rebuilt. 21 of 22 files changed, each gaining October 2026; BE-ME was already on this release (12-18), so the files are aligned again.
> - **Found the release revised history**, unlike 12-04's: it is built on the 202610 CRSP database, and thousands of return figures back to July 1973 moved - almost all by a hundredth (SMB July 1973 7.92 -> 7.93), the 2025-2026 months by up to several points (market excess return July 2026 -0.61 -> -1.61). Measured by parsing both versions of every file by section title.
> - **Every replication verdict unchanged:** 281 compared figures, 84 outside, the same ones, before and after; 18 moved in their shown decimal (largest 0.04 on a monthly mean).
> - **Three after-the-paper sentences the revision made untrue, rewritten at their source with their tests** - none by stretching a bound:
>   1. Big-company profitability since 2000: t **2.17 -> 1.97** (the revision alone, same months: 1.94; January-June 2026 revised down 1.5-2.4 points a month). Takeaway 8 and the lab front page's Quality row said "the only one of the four still distinguishable from zero"; they now say "near the usual bar ... at the edge of what can be told from zero" (the Quality row prints the t). The tests read a band (1.7-2.5, the other three under 1.5), so the sentence stays true across a month's wobble either side of 2.
>   2. Experiment 20's since-2001 alpha: the dated figures (September -0.52, t -1.9; August -0.58, t -2.2) do not reproduce on the new release (-0.48/-1.7, -0.54/-2.0). The open detail now gives the October window, **-0.55 (t -2.0)**, and says its t has crossed -2 and back. Paper years identical (-0.536, t -3.71). `research/2026-11-25-lab-idiosyncratic-volatility.md` section 10.
>   3. The Size rule: **0.170, t 2.38 - not refuted** (was 0.157, 2.22; the revision alone 0.161, 2.27). Takeaway "0.16%" -> "0.17%". `research/2026-10-20-size-weight.md` section 11, dated paragraph.
> - **One browser test stopped pinning a data premise**: it asserted the page's "1 of the 4" big-company factors over the bar; it now checks the page's count against the Python's on the same months (row "premise->red").
> - `ASSET_VERSION` 35 with the four `?v=` tags. `plan/factor-lab.md` Progress bullet, first line "not an experiment".
> - Did not take screenshots of `lab.html`; the browser tests opened `#big-and-small` and the rule's experiment on the rebuilt data with no page errors and the mismatch banner hidden.
> 
> ### Evidence / research
> - Kenneth R. French Data Library, October 2026 release (header: "created using the 202610 CRSP database"). No IC or backtest figure used. The measurement scripts are in gitignored `data/lab/scratch-refresh-2027-01-01/` (they compare the pre-refresh files kept beside them).
> 
> ### Methodology changed
> - None. Nothing in the lab sets a parameter; Quality's weight rests on `research/2026-12-07-what-is-quality-for.md`, which does not cite the 2x3 profitability t. `research/2026-10-20-lab-jkp.md` point 4 ("profitability holds best among large companies since 2000", on JKP data) is still true and was left.
> 
> ### Tried and rejected
> - Keeping the September-dated alpha figures by reading an archived release: the lab reads one release, and a sentence quoting figures the page's own data cannot reproduce is the thing the test exists to stop.
> 
> ### Set aside
> - 06:00 Next 2, Cooper, Gulen & Schill Panel C: a lab Friday's (01-08), and needs a recorded open copy first.
> - The owner-run entry's Next (the same look on `lab.html` and `research.html`): owner-run design work; nightly sessions do not take on design (CLAUDE.md 0.8/0.9 closed).
> - Carried unchanged from 06:00: book value among mega-caps; `plan/industry-view.md` items 3, 6, 7 (owner's call) and 9 (rule 5); fewer-words phase 4, SEO, universe phase 2 wait on the owner; the second opinion's open questions are his; DECISIONS.md's per-experiment table stops at 19.
> 
> ### Next
> 1. Next lab Friday (2027-01-08): Cooper, Gulen & Schill Panel C if an open copy is found, otherwise `plan/factor-lab.md`'s other open queue rows.
> 2. First Friday of February: the next library refresh. If a release again revises history, expect after-the-paper t-statistics near 2 to move; read them as bands, as this entry did.

---

If a run says **refused by its publish gates** or **held back by its gates**, that is the safety
gates working: the live dashboard was left untouched rather than published with bad data.
`logs/` has the detail, and `ROLLBACK.md` covers undoing anything.

<!-- run-status {"date":"2027-01-01","published":true,"v":1} -->
