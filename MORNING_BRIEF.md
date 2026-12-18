# Morning Brief - Friday 18 December 2026, 13:59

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
| Shipped to readers | 23 commit(s) changed what a reader sees, 0 methodology change(s), in the last 7 days |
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

- `7e48fb8 log: 2026-12-18 (13:00) - Aerospace & Defense, a test race, gates`
- `abb7e1b research: commodity-ties note section 18 (Aerospace & Defense), plan and owner-focus progress`
- `50a57f1 industry links: Aerospace & Defense read on each member's own 10-K - Boeing pinned, 10 checked`
- `68cfbee test: the workings-CSV test waits for dashboard_detail.js before downloading`
- `9fe7177 log: 2026-12-18 (13:00) - Specialty Industrial Machinery read company by company`
- `593b8b5 research: commodity-ties note section 17, plan and owner-focus progress - Specialty Industrial Machinery`
- `6c3c799 industry links: Specialty Industrial Machinery read on each member's own 10-K - 8 pinned (12 links), 7 checked`
- `b39a8ec brief: code session 2026-12-18`
- `4dbbe39 log: 2026-12-18 - Factor Lab experiment 21, book-to-market, 5 of 11, second-read`
- `33410f8 plan: lab progress - experiment 21 shipped and second-read; owner focus lab line`
- `a74d6b8 research: lab experiment 21 note - book-to-market, 5 of 11, second-read`
- `9a7000a lab: experiment 21's claim says only what Table IV shows; verdict note no longer repeats the count`
- `e4c5ecc page: rebuild for the methodology's new lab link (payload byte-identical)`
- `e795d61 lab: experiment 21 - Fama & French (1992) book-to-market sort, 5 of 11 within (predicted 5-8)`
- `23e0292 lab: experiment 21 pre-registered - Fama & French (1992) Table IV Panel A, book-to-market; tolerances and paper figures before any library return is read`

## The session's own account

> 2026-12-18 (13:00, midday) - QUEUE: the 06:00 entry's Next 1 - `plan/industry-view.md` queue item 10, the industries the research left thin
> 
> **Health (rule 8, all five):** last code session ran? yes - `logs/nightly-2026-12-18_060001.log` (completed). Data loop published? yes - `logs/datarun-2026-12-18_020001.log` (completed; HEALTH: PASS). Evidence base at `1m`: 6 of 8 needed at the 1m horizon (70 rows, but overlapping windows are not independent; 188 rows across all horizons), newest 1m run date 2026-11-17 (31 days ago, bound 40). Priority 0: `allow_auto_apply` **false**. Top open roadmap item: **0.13, The Factor Lab** (age **67 days**; a standing programme, last advanced **0 days** ago per `plan/factor-lab.md` (bound 21)); also open: 0.14 65d. Shipped to readers: 23 commit(s) changed what a reader sees, 0 methodology change(s), in the last 7 days.
> **Tests:** before 4,912 passed / 1 skipped / 0 failed (taken at session start). Mid-session gate 1: 1 failed (`test_dashboard_navigation.py::test_the_workings_csv_redoes_the_arithmetic_on_its_own`) - passed alone and in its module; a race, fixed below. After: **4,912 passed, 1 skipped, 0 failed**. Gate 2 dry run exit 0. Gate 3: no published artifact changed on the branch (`git diff origin/main` on the five files is empty); `node --check` is refused by this session's tool guard, the runner runs it. Gate 5 `rehearse_publish.py --changed-since origin/main` PASSED (twice, after each industry); it printed `ENGINE CHANGED` for `run_screener.py` - the 06:00 session's methodology-paragraph edit, prose, not this session's. Gate 4 clean at the end.
> **Owner queue / rotation:** the 06:00 entry's Next 1, which is the open owner item of 2026-12-13 (commodity ties), queue item 10. No open proposals; `git stash list` empty; no branch held back.
> 
> ### Did
> - **Specialty Industrial Machinery, read company by company.** The 15 members not yet read on their own
>   filing (Eaton and A. O. Smith were) were fetched at their current 10-K (one request every 1.5 s, no
>   refusal) and read under a bar written into the fetch script before any page was read: the filing calls
>   the commodity a main / major / principal / primary raw material or its most significant exposure, or
>   says its price moved results in a named year. A list does not count (plan rule 4).
> - **8 pinned, 12 links:** Emerson, Dover, Ingersoll Rand, Illinois Tool Works, Parker-Hannifin, Generac,
>   Otis, Pentair (steel, aluminum, copper). **7 none found**, each in `checked` with what its filing does
>   say: AMETEK, Rockwell, IDEX, Xylem, Nordson, Cummins, GE Vernova.
> - **Second reader** (three agents, the filing and the sentence or question only): 9 confirmed, 3 rewritten
>   down (Dover named metals *and components*; Otis's 2024 offset is "commodity prices, primarily steel";
>   Generac's order made plain), 0 refuted; all 7 none-found agreed. Every `evidence` and `seen` fragment is
>   on its page (`... own-filings.py verify`: 0 missing).
> - **Looked at the cards** on the rehearsed page (`2026-12-18-shot-moves-card.py`): Generac 344 -> 459px at
>   1440, 443 -> 667px at 375; Dover 273 -> 407 / 310 -> 554; Xylem unchanged 273 / 310 and still says "No
>   commodity link was found for this industry". No JS error; page 375 wide. The rehearsal's "Industry view:"
>   line: 157 companies with a researched link (149 published), copper 20 (16), crude 44, gas 52, gold 4.
> - **Aerospace & Defense, the same way** (time allowed a second industry of the same queue item): the 12
>   members read on their own 10-K. **Boeing pinned** ("The most important raw materials required for our
>   aerospace products are aluminum ... titanium ... and composites"; second reader confirmed). **Howmet not
>   pinned:** my first reading said its purchase obligations are "mostly aluminum, titanium, cobalt and
>   nickel"; the second reader found "and various other metals" inside the "mostly", so the filing names no
>   main metal - it went to `checked`. Nine more in `checked`, the reader agreeing on all; GE's oil note
>   stands. Boeing's card 273 -> 315px at 1440, 310 -> 394px at 375; Lockheed's still says none found.
>   Rehearsal: 158 companies with a researched link.
> - **A test race fixed:** the workings-CSV test downloaded JPM's file without waiting for
>   `dashboard_detail.js`, whose metric rows the file carries; its module passed the sheet-warm sweep only
>   because a different test in it waits. It now calls `sheet_warm.detail_loaded(page)`. No bar moved.
> - Note sections 17 and 18 (`research/2026-12-13-commodity-ties.md`), plan Progress and queue item 10, and
>   the owner item's lines in `OWNER_FOCUS.md` (item stays open - item 10 is not finished).
> 
> ### Evidence / research
> - The 15 companies' own 10-Ks (addresses in `industry_links.json` and `data/sec/filings_10b/index.json`);
>   the phrases quoted in note section 17.
> 
> ### Methodology changed
> - None. Display only (settled row "ctx"; no scoring module reads `industry_links.json`).
> 
> ### Tried and rejected
> ...

---

If a run says **refused by its publish gates** or **held back by its gates**, that is the safety
gates working: the live dashboard was left untouched rather than published with bad data.
`logs/` has the detail, and `ROLLBACK.md` covers undoing anything.

<!-- run-status {"date":"2026-12-18","published":true,"v":1} -->
