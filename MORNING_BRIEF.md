# Morning Brief - Monday 21 December 2026, 02:25

Written automatically after each run. Newest state only - the full
history is in `NIGHTLY_LOG.md`.

## At a glance

| | |
|---|---|
| Data run (2 AM) | **completed** - last ran today |
| Code session (latest) | **completed** - last ran today |
| Dashboard data from | 2026-12-21 02:00 |
| Stocks scored | 498 |
| With a price | 498/498 |
| With an analyst target | 496/498 |
| Top 5 | APA, HST, EG, EXPE, BBY |
| Ranking's lean on growth | -0.029 (within the review's +-0.05 band; 2026-10-13 read -0.009) |
| Shipped to readers | 11 commit(s) changed what a reader sees, 0 methodology change(s), in the last 7 days |
| Evidence for weight changes | 6 of 8 needed at the 1m horizon (71 rows, but overlapping windows are not independent; 190 rows across all horizons), newest 1m run date 2026-11-18 (33 days ago, bound 40) |
| Context signals | up to 2 effective observations of 8 needed. Not enough for a t-statistic yet. |
| Inputs vs SEC filings | total assets 459/459 within 0.5%; operating cash flow 445/446 within 0.5%; net income 433/457 within 0.5%; market value 448/486 within 5%; 28 scored a quarter behind a filing over 30 days old; 1 with no filing in the cache for 165 days; filings cached 3 days ago |
| Top 25, worth a look | HST (#2: net income 1.29x after-tax operating income); EXPE (#4: equity 6.2% of assets); BBY (#5: a period behind its filings); CF (#7: net income 15% off the filing); DXCM (#9: operating cash flow 36% off the filing); PSX (#12: net income 1.28x after-tax operating income); ES (#15: a period behind its filings); TPR (#20: equity 5.2% of assets); NTAP (#24: a period behind its filings) |
| Data run timing | **20 min** total; slowest `fetch.tickers` 640 s, `fetch.retry` 141 s, `context.market_backdrop` 113 s; **45 tickers rate-limited** |
| Code-session login | 2026-12-30 20:32 (9 days) |
| Context coverage | options usable 446/498 (52 quotes-closed) - insider from SEC 498/498 - earnings variability 439 |

## Coming up

Dates the project has committed to. A past-due line stays until the session that
does it deletes it from `COMING_UP` in `scripts/write_brief.py`.

- 2026-12-28 (in 7 days) - The ATM implied volatility's and the put skew's first one-month reading under our own construction (published 2026-11-26): the record counts own_mid readings only, from the 2026-11-27 log; the source's readings are excluded, not spliced. Also re-run `research/measurements/2026-11-26-own-iv-coverage-universe.py` and say whether ours still covers about 418 ATM IVs and 327 skews. `METHODOLOGY_CHANGELOG.md`

## Things that needed attention

- Could not read .claude.json to verify trust: Cannot convert the JSON string because a dictionary that was converted from the string contains the duplicated keys 'c:/dev/snowboardpro' and 'C:/dev/snowboardpro'.
- GATE 5 note: ENGINE CHANGED since run 585a887cae6d was scored (run_screener.py): this rehearsal shows the new page code on that run's old scores, so the next 02:00 run is the first to put the new scores before the claims gate. A page branch keyed on a new payload field needs a test that sets the field in the browser (prompts/nightly.md, section 4).

## What changed in the repo

- `d2ba529 data: screener run 2026-12-21 - 498 scored, top: APA HST EG EXPE BBY`
- `cbf02fa brief: code session 2026-12-20-midday`
- `433920c log: drop an unmeasured clause`
- `e3d63e2 log: word count measured`
- `ed4498e log: 2026-12-20 (13:00) - item 11 batch 7, item 11 finished`
- `796962e plan and owner item: item 11 batch 7, item 11 finished`
- `7776933 note section 27: counts corrected to what was read`
- `58ea1c6 note section 27: item 11 batch 7, the census's sellers and processors`
- `eb05a5f industry links: item 11 batch 7 - eight census flags re-pinned, none out (second reader)`
- `7edffbe measurement: item 11 batch 7 bar, committed before reading (sellers and processors)`
- `0ab5d1b brief: code session 2026-12-20-weekend`
- `5f48fa9 log: 2026-12-20 (weekend) - item 11 batches 5 and 6, gates, set aside, next`
- `ad555b2 owner item and plan: item 11 batches 5-6`
- `07a8822 note section 26: item 11 batch 6; section 25's WEC caveat struck`
- `5f5c331 industry links: item 11 batch 6 (FE coal, LNT gas share, PEG gas re-pinned); WEC reworded on the second reader`

## The session's own account

> 2026-12-20 (13:00) - QUEUE: carrying on from the weekend 06:00 entry's Next 1 - `plan/industry-view.md` item 11, the census's sellers and processors
> 
> **Health (rule 8, all five):** last code session ran? yes - `logs/nightly-2026-12-20_060002-weekend.log` (completed). Data loop published? yes - `logs/datarun-2026-12-18_020001.log` (completed; HEALTH: PASS). Evidence base at `1m`: 6 of 8 needed at the 1m horizon (70 rows, but overlapping windows are not independent; 188 rows across all horizons), newest 1m run date 2026-11-17 (33 days ago, bound 40). Priority 0: `allow_auto_apply` **false**. Top open roadmap item: **0.13, The Factor Lab** (age **69 days**; a standing programme, last advanced **2 days** ago per `plan/factor-lab.md` (bound 21)); also open: 0.14 67d. Shipped to readers: 18 commit(s) changed what a reader sees, 0 methodology change(s), in the last 7 days.
> **Tests:** before 4,912 passed / 1 skipped / 0 failed (4:45, session start). After: **4,912 passed, 1 skipped, 0 failed** (4:58, on the final data tree; only the log followed). Gate 2 dry run completed normally. Gate 3: no published artifact touched by this branch. Gate 5 `rehearse_publish.py --changed-since origin/main` **PASSED** (page tests, claims gate, files restored byte for byte). Gate 4 clean.
> **Owner queue / rotation:** the top open owner item (2026-12-13, commodity ties), the 06:00 entry's Next 1. `git stash list` empty; no branch held back; no open proposals; no owner-session marker; data loop last published Fri 12-18 (weekend), `1m` newest 33 days, inside 40.
> 
> ### Did
> - **Item 11, seventh batch (note section 27) - item 11 is finished.** The census printed 39 flags. Bar and triage
>   committed before any page was read (`research/measurements/2026-12-20-item11-sellers-processors.py`, commit
>   `measurement: item 11 batch 7 bar ...`): 35 flags stand on their pinned words (own product or margin,
>   customer spending naming the commodity's price, pass-through lines, a bar word the census does not list -
>   "particularly", "especially", "have ... affected"); 8 links whose pinned words were a list or a bare "may"
>   read on the current 10-K - four census flags (P&G pulp, Carnival fuel, Weyerhaeuser, ONEOK crude) and four
>   list sentences the census cannot see (Bunge corn and wheat, ADM corn, the Chemicals row's gas).
> - **All eight meet the bar; none comes out; all re-pinned** to a figure or a named year: Carnival's 2025
>   operating expenses offset $109m by lower fuel prices; Weyerhaeuser's wood products $4,957m of $6,905m 2025
>   sales, OSB realizations down 25%; Bunge's grain-segment sales moved by its corn and wheat sales prices in 2025
>   and 2024; ADM's 2025 "EMEA was impacted by higher corn costs"; P&G's "in particular ... pulp"; ONEOK's Refined
>   Products and Crude segment's volume risk; Dow's "feedstock and energy costs generally follow ... natural gas".
> - **Second reader** (given the bar, the filings and the sentences): all eight meet; four reworded and taken -
>   Carnival (the $109m includes emission allowances and offset a rise), Bunge x2 ("sales prices", not market
>   prices; wheat's 2025 effect was an offset), and **ADM, where it caught my evidence on the wrong arm**: the 13%
>   revenue share is sells evidence on a buys link. Its replacement checked on the page (MD&A overview, "current
>   year") before it was taken. No role, tie or link count changed, so no card gains or loses the sells-valuation
>   sentence.
> - **Two counts I had written into section 27 without measuring** ("31 triaged", "26 links came out") were caught
>   on re-reading against the census output and corrected in the next commit (35 triaged; the removal count
>   dropped, not computed).
> - **Cards seen** on the rehearsed page, 1440 / 375: Carnival 407 / 593, Weyerhaeuser 371 / 470, ADM 570 / 859,
>   Bunge 498 / 639 (after only; no before measured); page 375
>   wide each time. Read Carnival's shot at 375: the ship-fuel line, its 13% bar and "Its price has not followed
>   crude oil this year" read correctly.
> - Census 39 -> 36 of 268 (P&G, Carnival, Weyerhaeuser leave it; ONEOK's new line still has no listed word).
>   Plan item 11 and Progress, owner item line in `OWNER_FOCUS.md` (item stays open).
> - **Word count** (fewer words): the eight sentences 104 words before -> 145 after (measured against `origin/main`'s `industry_links.json`). Up, knowingly: each now
>   carries the figure or year that makes it meet rule 4, inside the 20-word bound; nothing was cut to match.
> 
> ### Evidence / research
> - The seven companies' current 10-Ks (addresses in `industry_links.json`), quoted in note section 27. Plan rule
>   4 is the standard; no new literature.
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

<!-- run-status {"date":"2026-12-21","published":true,"v":1} -->
