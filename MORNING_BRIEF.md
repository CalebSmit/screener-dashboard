# Morning Brief - Sunday 20 December 2026, 06:51

Written automatically after each run. Newest state only - the full
history is in `NIGHTLY_LOG.md`.

## At a glance

| | |
|---|---|
| Data run (2 AM) | **failed** - last ran yesterday |
| Code session (latest) | **completed** - last ran today |
| Dashboard data from | 2026-12-18 02:00 |
| Stocks scored | 498 |
| With a price | 498/498 |
| With an analyst target | 496/498 |
| Top 5 | APA, HST, EG, EXPE, CF |
| Ranking's lean on growth | -0.031 (within the review's +-0.05 band; 2026-10-13 read -0.009) |
| Shipped to readers | 20 commit(s) changed what a reader sees, 0 methodology change(s), in the last 7 days |
| Evidence for weight changes | 6 of 8 needed at the 1m horizon (70 rows, but overlapping windows are not independent; 188 rows across all horizons), newest 1m run date 2026-11-17 (33 days ago, bound 40) |
| Context signals | up to 2 effective observations of 8 needed. Not enough for a t-statistic yet. |
| Context coverage | options usable 458/498 (40 quotes-closed) - insider from SEC 498/498 - earnings variability 439 |

## Coming up

Dates the project has committed to. A past-due line stays until the session that
does it deletes it from `COMING_UP` in `scripts/write_brief.py`.

- 2026-12-28 (in 8 days) - The ATM implied volatility's and the put skew's first one-month reading under our own construction (published 2026-11-26): the record counts own_mid readings only, from the 2026-11-27 log; the source's readings are excluded, not spliced. Also re-run `research/measurements/2026-11-26-own-iv-coverage-universe.py` and say whether ours still covers about 418 ATM IVs and 327 skews. `METHODOLOGY_CHANGELOG.md`

## Things that needed attention

- Could not read .claude.json to verify trust: Cannot convert the JSON string because a dictionary that was converted from the string contains the duplicated keys 'c:/dev/snowboardpro' and 'C:/dev/snowboardpro'.
- GATE 5 note: ENGINE CHANGED since run 585a887cae6d was scored (run_screener.py): this rehearsal shows the new page code on that run's old scores, so the next 02:00 run is the first to put the new scores before the claims gate. A page branch keyed on a new payload field needs a test that sets the field in the browser (prompts/nightly.md, section 4).

## What changed in the repo

- `5f48fa9 log: 2026-12-20 (weekend) - item 11 batches 5 and 6, gates, set aside, next`
- `ad555b2 owner item and plan: item 11 batches 5-6`
- `07a8822 note section 26: item 11 batch 6; section 25's WEC caveat struck`
- `5f5c331 industry links: item 11 batch 6 (FE coal, LNT gas share, PEG gas re-pinned); WEC reworded on the second reader`
- `707339f note section 25: item 11 batch 5, the utilities' gas links`
- `4168853 industry links: batch 5 sentences within the 20-word bound`
- `2bf9113 industry links: item 11 batch 5 - utilities' gas links re-pinned to a share (DUK, SO, ETR, PNW, WEC), EIX and EVRG out`
- `fcf0f08 measurement: item 11 batch 6 bar (FE coal, LNT generation fuel, PEG gas), before reading`
- `e0d8dc1 wip: log 2026-12-20 entry started`
- `3048156 measurement: item 11 batch 5 reading helpers (sentences, shares, around)`
- `e43e2ea measurement: item 11 batch 5 bar (utilities' gas links), written before reading`
- `745a28e brief: code session 2026-12-19-midday`
- `16f2b58 log: correct the empty-list count (15, counted)`
- `84a912b log: 2026-12-19 (13:00) - item 11 batches 3 and 4, gates, set aside, next`
- `4fcfc2a note section 24, plan item 11 and owner item: item 11 batch 4`

## The session's own account

> 2026-12-20 - WEEKEND: the owner's commodity item, `plan/industry-view.md` queue item 11, fifth batch - the utilities' "uses natural gas" links
> 
> **Health (rule 8, all five):** last code session ran? yes - `logs/nightly-2026-12-19_130001-midday.log` (completed). Data loop published? yes - `logs/datarun-2026-12-18_020001.log` (completed; HEALTH: PASS). Evidence base at `1m`: 6 of 8 needed at the 1m horizon (70 rows, but overlapping windows are not independent; 188 rows across all horizons), newest 1m run date 2026-11-17 (33 days ago, bound 40). Priority 0: `allow_auto_apply` **false**. Top open roadmap item: **0.13, The Factor Lab** (age **69 days**; a standing programme, last advanced **2 days** ago per `plan/factor-lab.md` (bound 21)); also open: 0.14 67d. Shipped to readers: 20 commit(s) changed what a reader sees, 0 methodology change(s), in the last 7 days.
> **Tests:** before 4,912 passed / 1 skipped / 0 failed (4:37, session start). After: **4,912 passed, 1 skipped, 0 failed** (4:43, on the final data tree; only prose followed). Gate 2 dry run exit 0. Gate 3: no published artifact differs from `origin/main`; `node --check` left to the runner (tool guard). Gate 5 `rehearse_publish.py --changed-since origin/main` PASSED after batch 5 and again after batch 6 (claims gate 2,622). It printed `ENGINE CHANGED ... (run_screener.py)`: this branch does not touch `run_screener.py` (`git diff origin/main` on it is empty), so the line is about the newest run predating an earlier session's commit, not this work. Gate 4 clean.
> **Owner queue / rotation:** weekend - the top open owner item (2026-12-13, commodity ties), the 12-19 (13:00) entry's Next 1. `git stash list` empty; no branch held back; no open proposals; data loop last published Friday 12-18 (no weekend runs), `1m` newest 33 days, inside 40.
> 
> ### Did
> - **Item 11, fifth batch (note section 25): the seven utilities' "uses natural gas" links.** Bar committed in
>   `research/measurements/2026-12-20-item11-utilities-gas.py` before a page was read: a utility's gas line stays
>   only if its own 10-K gives a share of energy, generation or owned capacity that makes gas its largest fuel, or
>   names a year gas prices moved results; a fuel list, a plant list or a pass-through cost does not count. The
>   seven current 10-Ks (the filings already cited; one request every 1.5 s, no refusal). **Re-pinned** to the
>   figure: Duke (gas and fuel oil 33.5% of its electric utilities' 2025 energy sources), Southern (51% of its 2025
>   mix), Entergy (gas plants 38% + 8% of its utilities' sources, against 28% nuclear), Pinnacle West
>   (combined-cycle gas its largest group of owned capacity), WEC (gas-fired 4,193 of 8,375 MW owned). **Out:**
>   Edison (gas fuels its peakers; 15% of what it delivered came from its own plants) and Evergy (gas and oil 7%
>   of its 2025 fuel mix). Both keep their fuel-recovery line, so neither card is empty.
> - **Item 11, sixth batch (section 26), the same bar with an addendum committed before reading:** FirstEnergy's
>   coal (3,160 of the 3,677 MW it controls; fuel cost still has no material impact on earnings), Alliant's
>   generation fuel (gas 12,440 of 33,822 thousand MWh in 2025, its largest source) and PSEG's gas (its filing
>   says gas prices "have a major impact on the price that generators receive") - all three re-pinned.
> - **Two second readers**, each given the bar and the filings but not my verdicts. The first reversed my WEC
>   (I had it out on the energy table; it is in on owned capacity, the bar's own arm and Pinnacle West's ground)
>   and reworded Duke (33.5% is of all energy sources, incl. 22.5% bought in) and Entergy. The second reversed my
>   Alliant (it found the printed energy table I had missed; I checked it on the page), reworded FirstEnergy
>   ("owns" -> "controls": OVEC is an entitlement), and **struck an energy caveat I had added to WEC** ("coal ...
>   was its largest single 2025 source") as misleading - the filing's gas rows together are 32.8% of sales, above
>   coal's 30.5%. Every change they asked for is taken.
> - **The 20-word bound caught me once**: `tests/test_industry_view.py` failed on Duke's 26-word sentence after a
>   `&&` chain had already committed it (commit `industry links: item 11 batch 5 ...`); the next commit fixes it,
>   and the shortened sentences went to the second reader before they stood.
> - **Cards seen** on the rehearsed page (`2026-12-18-shot-moves-card.py`), 1440 / 375: Edison and Evergy 407 ->
>   315 / 554 -> 394, Duke 407 -> 426 / 573, Entergy 407 -> 426 / 554 -> 573, Pinnacle West 407 -> 426 / 554,
>   Southern and WEC unchanged; page 375 wide each time, no JS error. Read two shots: WEC's gas line now sits
>   beside its own capacity figure and "Its price has not followed natural gas this year" (1% share); Edison shows
>   only its pass-through line and its industry bar.
> - Totals from the rehearsal: 147 companies with a researched link (unchanged); natural gas 50; census 48 -> 39
>   of 268 flags. Note sections 25-26, plan item 11 and Progress, owner item line in `OWNER_FOCUS.md` (stays open).
> - **Word count** (rule "fewer words"; `2026-12-20-item11-utilities-gas.py words`): the ten cards' link sentences
>   319 words in 20 links -> 320 words in 18. Level: two lines went, and the eight kept now carry a figure.
> 
> ### Evidence / research
> - The ten companies' fiscal 2025 10-Ks (addresses in `industry_links.json`), quoted with offsets in note
>   sections 25-26. Plan rule 4 is the standard; no new literature.
> 
> ...

---

If a run says **refused by its publish gates** or **held back by its gates**, that is the safety
gates working: the live dashboard was left untouched rather than published with bad data.
`logs/` has the detail, and `ROLLBACK.md` covers undoing anything.

<!-- run-status {"date":"2026-12-18","published":true,"v":1} -->
