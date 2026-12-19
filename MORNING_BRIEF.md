# Morning Brief - Saturday 19 December 2026, 14:14

Written automatically after each run. Newest state only - the full
history is in `NIGHTLY_LOG.md`.

## At a glance

| | |
|---|---|
| Data run (2 AM) | **failed** - last ran today |
| Code session (latest) | **completed** - last ran today |
| Dashboard data from | 2026-12-18 02:00 |
| Stocks scored | 498 |
| With a price | 498/498 |
| With an analyst target | 496/498 |
| Top 5 | APA, HST, EG, EXPE, CF |
| Ranking's lean on growth | -0.031 (within the review's +-0.05 band; 2026-10-13 read -0.009) |
| Shipped to readers | 21 commit(s) changed what a reader sees, 0 methodology change(s), in the last 7 days |
| Evidence for weight changes | 6 of 8 needed at the 1m horizon (70 rows, but overlapping windows are not independent; 188 rows across all horizons), newest 1m run date 2026-11-17 (32 days ago, bound 40) |
| Context signals | up to 2 effective observations of 8 needed. Not enough for a t-statistic yet. |
| Context coverage | options usable 458/498 (40 quotes-closed) - insider from SEC 498/498 - earnings variability 439 |

## Coming up

Dates the project has committed to. A past-due line stays until the session that
does it deletes it from `COMING_UP` in `scripts/write_brief.py`.

- 2026-12-28 (in 9 days) - The ATM implied volatility's and the put skew's first one-month reading under our own construction (published 2026-11-26): the record counts own_mid readings only, from the 2026-11-27 log; the source's readings are excluded, not spliced. Also re-run `research/measurements/2026-11-26-own-iv-coverage-universe.py` and say whether ours still covers about 418 ATM IVs and 327 skews. `METHODOLOGY_CHANGELOG.md`

## Things that needed attention

- Could not read .claude.json to verify trust: Cannot convert the JSON string because a dictionary that was converted from the string contains the duplicated keys 'c:/dev/snowboardpro' and 'C:/dev/snowboardpro'.
- GATE 5 note: ENGINE CHANGED since run 585a887cae6d was scored (run_screener.py): this rehearsal shows the new page code on that run's old scores, so the next 02:00 run is the first to put the new scores before the claims gate. A page branch keyed on a new payload field needs a test that sets the field in the browser (prompts/nightly.md, section 4).

## What changed in the repo

- `16f2b58 log: correct the empty-list count (15, counted)`
- `84a912b log: 2026-12-19 (13:00) - item 11 batches 3 and 4, gates, set aside, next`
- `4fcfc2a note section 24, plan item 11 and owner item: item 11 batch 4`
- `2fc3d7a industry links: item 11 batch 4 - General Mills grains and meat, Hormel feed grain and the Packaged Foods grains row out; Hormel pork and Hershey sugar re-pinned`
- `526d075 wip: item 11 batch 4 passages and apply script (not yet applied)`
- `7a4e560 note section 23, plan item 11 and owner item: item 11 batch 3`
- `48cd1af industry links: item 11 batch 3 - Dover, Amphenol, PulteGroup, Keurig Dr Pepper links and Mondelez sugar, Kraft Heinz meat out; cocoa, dairy, coffee re-pinned`
- `e741915 log: 2026-12-19 (13:00) - started, item 11 batch 3`
- `f860078 wip: item 11 batch 3 passage extractor`
- `cac09be brief: code session 2026-12-19-weekend`
- `bf7e293 log: 2026-12-19 (weekend) - item 11 batch 2, gates, set aside, next`
- `fc430ea industry links: item 11 batch 2 - Darden, McDonald's, Hubbell links and three industry rows out on rule 4; note section 22`
- `1e4149f log: 2026-12-19 - list-like links and item 11 batch 1`
- `9e3b970 industry links: queue item 11 first batch - 'among' links re-read against rule 4 (F x3, TSLA x2, SHW TiO2, LEN lumber out; SJM peanuts re-pinned); note section 21`
- `b8e5238 plan: queue item 11 - a census of links that may read like lists (74 of 301 flagged, a screen not a verdict)`

## The session's own account

> 2026-12-19 (13:00) - QUEUE: carrying on from the weekend 06:00 entry's Next 1 - `plan/industry-view.md` queue item 11, third batch
> 
> **Health (rule 8, all five):** last code session ran? yes - `logs/nightly-2026-12-19_060002-weekend.log` (completed). Data loop published? yes - `logs/datarun-2026-12-18_020001.log` (completed; HEALTH: PASS). Evidence base at `1m`: 6 of 8 needed at the 1m horizon (70 rows, but overlapping windows are not independent; 188 rows across all horizons), newest 1m run date 2026-11-17 (32 days ago, bound 40). Priority 0: `allow_auto_apply` **false**. Top open roadmap item: **0.13, The Factor Lab** (age **68 days**; a standing programme, last advanced **1 days** ago per `plan/factor-lab.md` (bound 21)); also open: 0.14 66d. Shipped to readers: 22 commit(s) changed what a reader sees, 0 methodology change(s), in the last 7 days.
> **Tests:** before 4,912 passed / 1 skipped / 0 failed (4:42, session start). After: **4,912 passed, 1 skipped, 0 failed** (4:51, on the final data tree; only prose followed). Gate 2 dry run exit 0. Gate 3: no published artifact differs from `origin/main`; `node --check` refused by the tool guard, left to the runner. Gate 5 `rehearse_publish.py --changed-since origin/main` PASSED after batch 3 and, on a second run, after batch 4 (claims gate 2,622) - see Tried and rejected for the first batch-4 run. Gate 4 clean.
> **Owner queue / rotation:** QUEUE - the 06:00 entry's Next 1 (the owner's 2026-12-13 commodity item, `plan/industry-view.md` queue item 11). `git stash list` empty; no branch held back; no open proposals. The 06:00 entry had paused after two batches "so the owner sees the direction"; its own Next 1 says to carry on, and nothing from the owner has arrived since, so I did - under the same bar, with a second reader on every link.
> 
> ### Did
> - **Item 11, third batch** (note section 23): the census flags written from a list of materials, Dover's copper
>   first. Six current 10-Ks (the filings the links already cite; one sec.gov request every 1.5 s, no refusal),
>   bar committed in `research/measurements/2026-12-19-item11-batch3-passages.py` before a passage was read.
>   **Out (11):** Dover steel and copper, Amphenol copper and gold, PulteGroup lumber (six items after "especially",
>   as Lennar's), Keurig Dr Pepper aluminum, corn and coffee, Mondelez sugar, Kraft Heinz meat, and the Beverages -
>   Non-Alcoholic row's aluminum (Keurig's sentence). **Re-pinned (4)** to the words that single the commodity out:
>   Mondelez cocoa ("a critical raw material"; "particularly cocoa" in 2025), Kraft Heinz dairy and the Packaged
>   Foods row's ("one of our key commodities" - "major ingredients" was not on the page), Kraft Heinz coffee
>   (2025 North American pricing "primarily in coffee"). Second reader, given the filings and the bar but not my
>   verdicts, agreed on all 12 I had decided; it called Keurig's coffee (which I had kept on its own sourcing
>   paragraph) "strictly does not meet" - out, as McDonald's was at 06:00 - and caught "offset" where the page
>   says "mitigate" (the same paragraph says costs "more than offset higher pricing").
> - **Item 11, fourth batch** (section 24): the "principal raw materials" sentences the census cannot flag.
>   General Mills grains and meat out (grains the reader's "close call, strictly does not meet"; out on the split
>   Ford's steel and Keurig's coffee went on), with the Packaged Foods row's grains; Hormel feed grain out; Hormel
>   pork re-pinned to its fiscal 2026 margin ("favorable pork input costs"); Hershey sugar on the Confectioners row
>   (Hershey inherits it) re-pinned to "most significant raw material requirements" - the old sentence's
>   "candy, chocolate and biscuits" was not Hershey's page.
> - **Cards seen** on the rehearsed page at 1440 / 375 (`2026-12-18-shot-moves-card.py`): Dover 407 -> 224 /
>   554 -> 262, Amphenol 519 -> 336 / 715 -> 416, PulteGroup 315 -> 224 / 414 -> 262, Keurig 459 -> 224 / 581 ->
>   262, Kraft Heinz 459 -> 387 / 581 -> 487, Mondelez 368 -> 315 / 487 -> 414, General Mills 315 -> 224 / 394 ->
>   262, Hormel 387 -> 315 / 468 -> 394, Hershey 368 / 487 (same height, truer sentence). Page 375 wide each
>   time, no JS error. A company left with no link shows its industry bar and nothing about commodities.
> - Across the session: 17 links removed (14 company, 3 industry-row), 7 re-pinned, none added. Companies with
>   a researched link **152 -> 147**; copper 17 -> 15, gold 4 -> 3. Census 59 of 284 -> 48 of 270. Note sections
>   23-24, plan item 11 and Progress, and the owner item's line in `OWNER_FOCUS.md` (item stays open).
> 
> ### Evidence / research
> - The nine companies' current 10-Ks (addresses in `industry_links.json` and `data/sec/filings_10b/index.json`),
>   quoted with their Item numbers in note sections 23-24. Plan rule 4 is the standard; no new literature.
> 
> ### Methodology changed
> - None. Display only (settled row "ctx"; no scoring module reads `industry_links.json`).
> 
> ### Tried and rejected
> - Keeping Keurig Dr Pepper's coffee on its "Green Coffee" sourcing paragraph and a 1A paragraph on coffee-price
>   volatility: the filing never calls coffee key or principal outside two lists of nine and fifteen items, and
>   Item 7 does not name it behind 2025's U.S. Coffee profit fall.
> ...

---

If a run says **refused by its publish gates** or **held back by its gates**, that is the safety
gates working: the live dashboard was left untouched rather than published with bad data.
`logs/` has the detail, and `ROLLBACK.md` covers undoing anything.

<!-- run-status {"date":"2026-12-18","published":true,"v":1} -->
