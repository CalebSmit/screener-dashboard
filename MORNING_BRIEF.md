# Morning Brief - Friday 18 December 2026, 06:42

Written automatically after each run. Newest state only - the full
history is in `NIGHTLY_LOG.md`.

## At a glance

| | |
|---|---|
| Data run (2 AM) | **completed** - last ran today |
| Code session (latest) | **completed** - last ran today |
| Dashboard data from | 2026-12-18 02:00 |
| Stocks scored | 498 |
| With a price | 498/498 |
| With an analyst target | 496/498 |
| Top 5 | APA, HST, EG, EXPE, CF |
| Ranking's lean on growth | -0.031 (within the review's +-0.05 band; 2026-10-13 read -0.009) |
| Shipped to readers | 25 commit(s) changed what a reader sees, 0 methodology change(s), in the last 7 days |
| Evidence for weight changes | 6 of 8 needed at the 1m horizon (70 rows, but overlapping windows are not independent; 188 rows across all horizons), newest 1m run date 2026-11-17 (31 days ago, bound 40) |
| Context signals | up to 2 effective observations of 8 needed. Not enough for a t-statistic yet. |
| Inputs vs SEC filings | total assets 459/459 within 0.5%; operating cash flow 445/446 within 0.5%; net income 433/457 within 0.5%; market value 449/486 within 5%; 28 scored a quarter behind a filing over 30 days old; 1 with no filing in the cache for 165 days; filings cached 0 days ago |
| Top 25, worth a look | HST (#2: net income 1.29x after-tax operating income); EXPE (#4: equity 6.2% of assets); CF (#5: net income 15% off the filing); BBY (#6: a period behind its filings); DXCM (#10: operating cash flow 36% off the filing); PSX (#12: net income 1.28x after-tax operating income); ES (#13: a period behind its filings); TPR (#18: equity 5.2% of assets); NTAP (#19: a period behind its filings) |
| Data run timing | **27 min** total; slowest `fetch.tickers` 636 s, `fetch.sec_roe_history` 291 s, `fetch.retry` 152 s; **46 tickers rate-limited** |
| Code-session login | 2026-12-30 20:32 (12 days) |
| Context coverage | options usable 458/498 (40 quotes-closed) - insider from SEC 498/498 - earnings variability 439 |

## Coming up

Dates the project has committed to. A past-due line stays until the session that
does it deletes it from `COMING_UP` in `scripts/write_brief.py`.

- 2026-12-28 (in 10 days) - The ATM implied volatility's and the put skew's first one-month reading under our own construction (published 2026-11-26): the record counts own_mid readings only, from the 2026-11-27 log; the source's readings are excluded, not spliced. Also re-run `research/measurements/2026-11-26-own-iv-coverage-universe.py` and say whether ours still covers about 418 ATM IVs and 327 skews. `METHODOLOGY_CHANGELOG.md`

## Things that needed attention

- Could not read .claude.json to verify trust: Cannot convert the JSON string because a dictionary that was converted from the string contains the duplicated keys 'c:/dev/snowboardpro' and 'C:/dev/snowboardpro'.
- GATE 5 note: ENGINE CHANGED since run 585a887cae6d was scored (run_screener.py): this rehearsal shows the new page code on that run's old scores, so the next 02:00 run is the first to put the new scores before the claims gate. A page branch keyed on a new payload field needs a test that sets the field in the browser (prompts/nightly.md, section 4).

## What changed in the repo

- `4dbbe39 log: 2026-12-18 - Factor Lab experiment 21, book-to-market, 5 of 11, second-read`
- `33410f8 plan: lab progress - experiment 21 shipped and second-read; owner focus lab line`
- `a74d6b8 research: lab experiment 21 note - book-to-market, 5 of 11, second-read`
- `9a7000a lab: experiment 21's claim says only what Table IV shows; verdict note no longer repeats the count`
- `e4c5ecc page: rebuild for the methodology's new lab link (payload byte-identical)`
- `e795d61 lab: experiment 21 - Fama & French (1992) book-to-market sort, 5 of 11 within (predicted 5-8)`
- `23e0292 lab: experiment 21 pre-registered - Fama & French (1992) Table IV Panel A, book-to-market; tolerances and paper figures before any library return is read`
- `025b82d brief: data run 2026-12-18`
- `bc18dca data: screener run 2026-12-18 - 498 scored, top: APA HST EG EXPE CF`
- `79dba87 brief: code session 2026-12-17-midday`
- `519016e log: 2026-12-17 13:00 - fewer-words phase 3 step 5, phase 3 finished; plan, inventory, owner focus`
- `6a43eb6 If you run the code: each command under its own comment line (wrapped badly at 375px); on-screen measurement`
- `921d4ba Methodology phase 3 step 5: the Excel and command-line sections under one heading, 'If you run the code'`
- `5c08565 brief: code session 2026-12-17`
- `55897a4 Restore the bank section's 'never called' sentence a registered claim holds; figures recounted`

## The session's own account

> 2026-12-18 - THE FACTOR LAB. Experiment 21: Fama & French (1992), the book-to-market sort - 5 of 11 within, second-read
> 
> **Health (rule 8, all five):** last code session ran? yes - `logs/nightly-2026-12-17_130001-midday.log` (completed). Data loop published? yes - `logs/datarun-2026-12-18_020001.log` (completed; HEALTH: PASS). Evidence base at `1m`: 6 of 8 needed at the 1m horizon (70 rows, but overlapping windows are not independent; 188 rows across all horizons), newest 1m run date 2026-11-17 (31 days ago, bound 40). Priority 0: `allow_auto_apply` **false**. Top open roadmap item: **0.13, The Factor Lab** (age **67 days**; a standing programme, last advanced **23 days** ago at session start - past its 21-day bound - and **0 days** ago after this session); also open: 0.14 65d. Shipped to readers: 22 commit(s) changed what a reader sees, 0 methodology change(s), in the last 7 days.
> **Tests:** before - no separate baseline taken at session start (the runner's own baseline is in its log); the first full run, after the experiment's first commit, was 4,911 passed / 1 failed (`test_rebuild_page`, caused by this session's methodology-paragraph change; fixed by `scripts/rebuild_page.py`). After: **4,912 passed, 1 skipped, 0 failed**. Gate 2 dry run exit 0; gate 3 `node --check` on all three payload files and the two lab files; gate 5 `rehearse_publish.py --changed-since origin/main` PASSED; tree clean.
> **Owner queue / rotation:** Friday, not a retrospective - the lab's day, and the lab was 2 days past its 21-day bound, so this is the work (the 12-17 13:00 entry's Next 1). Owner items: none taken; the commodity item's queue item 10 is a non-Friday session's (see Set aside). No open proposals (`write_brief.open_proposals()` = []). `git stash list`: empty.
> 
> ### Did
> - **Experiment 21, `book-to-market`:** Fama & French (1992) Table IV Panel A on the French library's BE-ME
>   deciles - queue row 6b's open panel, beside experiment 6 (Panel B, earnings yield). The queue's
>   `EarningsSurprise` was not taken: Foster, Olsen & Shevlin (1984) still has no open copy, and the lab reads
>   the table before writing a tolerance.
> - **Read:** an open scan of the article (ivey.uwo.ca) with no text layer; Panel A read from the page image
>   and a zoomed crop (returns and firm counts in the note, section 2). Panel B on the facing page matched
>   experiment 6's recorded figures, a check that the table is read the same way.
> - **Pre-registered** in `23e0292`, before the library file was downloaded: experiment 6's tolerances (0.05 a
>   decile, 0.08 the spread), prediction 5-8 of 11, the null matching 0 of 11 (rule 8).
> - **Result: 5 of 11 within** - deciles 3, 5, 6, 7, 9; both ends miss toward the middle; spread 1.03 (t 5.0)
>   against 1.38. After the paper: equally weighted 0.93 (t 4.3) since 1991, 0.37 (t 1.3) since 2007; by market
>   value 0.27 (t 1.1) and -0.20 (t -0.5) - the same turn as earnings yield's.
> - **Second reader:** a subagent given only the page image, the library file and the claimed figures, no
>   `factor_lab` import: every paper figure, the 5 of 11, and every spread and t to within 0.005.
> - **The five things moved together:** `EXPERIMENTS` (+ `SORTS`, `FRENCH_FILES`, the after-the-paper list),
>   `TAKEAWAYS`, `CATEGORY_MAP` (Valuation), the methodology's "Rerun the research" paragraph
>   (`run_screener.py`; `SCREENER_OVERVIEW.md` regenerated from the generator; `index.html`/`dashboard.html`
>   rebuilt by `scripts/rebuild_page.py`, payload byte-identical), `ASSET_VERSION` 33 with all four `?v=` tags.
>   Two test pins extended for the new experiment (its figure count, 11; its null count, 0) - additions, no
>   bar moved.
> - **Looked at** `lab.html#book-to-market` at 1440 and 375 px: renders, no console errors, no sideways scroll
>   at 375 (scrollWidth 375). Two sentences tightened after reading it: the verdict note repeated the count
>   printed above it, and the claim said "the widest gap of any single variable in the paper", which I had not
>   checked against the paper's text - it now says what Table IV shows ("nearly twice the gap of the
>   earnings-yield sort in the same table", 1.38 vs 0.75).
> - Lab totals: **21 experiments, 160 of 244 figures within.** `plan/factor-lab.md` queue row 6b and Progress,
>   `OWNER_FOCUS.md` lab line updated.
> 
> ### Evidence / research
> - Fama, E. F. & French, K. R. (1992), "The cross-section of expected stock returns", *Journal of Finance*
>   47(2), 427-465, doi:10.1111/j.1540-6261.1992.tb04398.x - Table IV Panel A, p. 442, read from the scan.
> - Note: `research/2026-12-18-lab-book-to-market.md`. Its reading for the screener: nothing moves a weight;
>   the value-weighted column is the one that speaks to a large-company book, and there the book-value gap,
>   like the earnings-yield gap, has not been distinguishable from zero since 1991. It is **not** evidence that
>   yields beat book value among large companies (an all-market sort; experiment 15 is the mega-cap one).
> 
> ### Methodology changed
> - None. The methodology page gained one link (to the new experiment) in its "Rerun the research" paragraph;
> ...

---

If a run says **refused by its publish gates** or **held back by its gates**, that is the safety
gates working: the live dashboard was left untouched rather than published with bad data.
`logs/` has the detail, and `ROLLBACK.md` covers undoing anything.

<!-- run-status {"date":"2026-12-18","published":true,"v":1} -->
