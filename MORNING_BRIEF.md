# Morning Brief - Saturday 19 December 2026, 07:29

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
| Shipped to readers | 22 commit(s) changed what a reader sees, 0 methodology change(s), in the last 7 days |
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

- `bf7e293 log: 2026-12-19 (weekend) - item 11 batch 2, gates, set aside, next`
- `fc430ea industry links: item 11 batch 2 - Darden, McDonald's, Hubbell links and three industry rows out on rule 4; note section 22`
- `1e4149f log: 2026-12-19 - list-like links and item 11 batch 1`
- `9e3b970 industry links: queue item 11 first batch - 'among' links re-read against rule 4 (F x3, TSLA x2, SHW TiO2, LEN lumber out; SJM peanuts re-pinned); note section 21`
- `b8e5238 plan: queue item 11 - a census of links that may read like lists (74 of 301 flagged, a screen not a verdict)`
- `1803e0e industry links: four list-like links out (SWK steel, VRT steel, CARR x2) on a re-read against rule 4; note section 20`
- `49f47f2 log: 2026-12-19 (weekend) - first half`
- `1bf6f2b research: the four list-like links' re-read, bar stated before fetching`
- `80f3379 research: commodity-ties note section 19 (the last thin industries), plan and owner-focus progress`
- `651ae52 industry links: EMCOR's checked note corrected; the passage extractor's merge fixed and the 12-18 none-founds re-checked`
- `487b0a4 industry links: Equinix and Digital Realty pinned on electricity from their own 10-K; E&C four, Berkshire, Loews checked`
- `e8f2614 research: fetch script and bar for the last thin industries (queue item 10), written before reading`
- `de4a73f brief: code session 2026-12-18-midday`
- `7e48fb8 log: 2026-12-18 (13:00) - Aerospace & Defense, a test race, gates`
- `abb7e1b research: commodity-ties note section 18 (Aerospace & Defense), plan and owner-focus progress`

## The session's own account

> 2026-12-19 - WEEKEND: the owner's commodity item, `plan/industry-view.md` queue item 10 - the last thin industries, then the four list-like links
> 
> **Health (rule 8, all five):** last code session ran? yes - `logs/nightly-2026-12-18_130001-midday.log` (completed). Data loop published? yes - `logs/datarun-2026-12-18_020001.log` (completed; HEALTH: PASS). Evidence base at `1m`: 6 of 8 needed at the 1m horizon (70 rows, but overlapping windows are not independent; 188 rows across all horizons), newest 1m run date 2026-11-17 (32 days ago, bound 40). Priority 0: `allow_auto_apply` **false**. Top open roadmap item: **0.13, The Factor Lab** (age **68 days**; a standing programme, last advanced **1 days** ago per `plan/factor-lab.md` (bound 21)); also open: 0.14 66d. Shipped to readers: 22 commit(s) changed what a reader sees, 0 methodology change(s), in the last 7 days.
> **Tests:** before 4,912 passed / 1 skipped / 0 failed (taken at session start, 4:51). After: **4,912 passed, 1 skipped, 0 failed** (4:42, on the final tree). Gate 2 dry run exit 0. Gate 3: no published artifact changed on the branch (`git diff origin/main` on the five files is empty); `node --check` left to the runner (tool guard). Gate 5 `rehearse_publish.py --changed-since origin/main` PASSED after each of the four changes to `industry_links.json` (claims gate 2,622 passed). Gate 4 clean.
> **Owner queue / rotation:** weekend - the top open owner item (2026-12-13, commodity ties), carrying on from the 12-18 (13:00) entry's Next 1 and 2. `git stash list` empty; no branch held back; no open proposals (`write_brief.open_proposals()` is empty).
> 
> ### Did
> - **Queue item 10's last eight companies, each on its own current 10-K** (fetched one request every 1.5 s, no
>   refusal), under a bar committed in `research/measurements/2026-12-19-thin-industries-own-filings.py` before a
>   page was read (rule 4, plus: electricity counts for a data-centre owner only if called a main or significant
>   cost or shown moving results; a conglomerate's commodity must move the whole company's results).
>   - **Pinned (2): Equinix and Digital Realty, electricity** - Equinix's commodity price risk is "primarily
>     electricity" and lower power prices cut its 2025 EMEA cost of revenues; Digital Realty's utilities are its
>     "largest expense category", the vast majority passed through to customers. Second reader (filing and sentence
>     only): both **rewritten down** - "chiefly electric power" and "largest expense" (DLR), "main commodity" and
>     "European costs" (EQIX) said more than the page.
>   - **None found (6), in `checked`:** EMCOR, Comfort Systems, Jacobs, Quanta, Berkshire, Loews. A second reader
>     given the question but not my reading agreed on all six (Comfort Systems' 40-45% of project cost for
>     "commodities and finished products" the closest call).
> - **A defect in the reading method, found and fixed.** The 12-18 passage extractor (`ad18.passages`), which I
>   reused, merged each match into the *last* span whenever it began before that span's end, so a later search
>   word's earlier passages were lost - EMCOR's 1 passage is 18. My first EMCOR note was written from the cut
>   passages and was wrong ("raw materials only as an inventory line"); the second reader quoted the missing
>   Item 7A sentence, and the note now says copper and steel are examples of its commodity price risk. The fetch
>   script carries a correct `spans_of`. **The 12-18 readings re-checked:** a bar-phrase search (`barcheck`) of
>   that day's 18 none-found filings finds only Nordson's "principal materials" (parts) and Huntington Ingalls'
>   unnamed "key raw materials"; that day's second readers had searched the filings themselves. No reading changes.
> - **Looked at the cards** on the rehearsed page (`2026-12-18-shot-moves-card.py`): Equinix 385 -> 427px at 1440,
>   464 -> 548px at 375; Digital Realty 385 -> 427 / 464 -> 567px; EMCOR unchanged (273 / 310) and still "No
>   commodity link was found for this industry". Page 375 wide, no JS error. Equinix's card also shows it moved
>   more with Independent Power Producers (34%) than with its own industry (22%). The rehearsal's line: **160**
>   companies with a researched link (158 before).
> - Note section 19, plan queue item 10 and Progress, the owner item's line in `OWNER_FOCUS.md` (item stays open:
>   the list-like links and items 2/3/6/7/9 remain).
> - **Then the four list-like links section 17 named, against rule 4** (12-18 Next 2): Stanley Black & Decker's
>   steel, Vertiv's steel and Carrier's two are lists in their own filings - out; a second reader agreed on all
>   four. Stanley and Carrier keep an empty list, so they do not fall back to Snap-on's and Lennox's sentences
>   (`load_links`: "a company listed with no links ... the page then states nothing for it"). Vertiv keeps copper
>   ("Primary commodity exposures are ... copper and aluminum"); the reader called it a close "does not meet"
>   having missed that sentence - recorded in note section 20 rather than settled silently.
> - **Queue item 11 opened: a census** (`2026-12-19-list-like-links-census.py`) - 74 of 301 links carry no word
>   that could meet rule 4. A loose screen; most of its flags plainly stand. **First batch** (section 21): Ford's
>   steel, aluminum and copper, Tesla's aluminum and steel, Sherwin-Williams's titanium dioxide and Lennar's
>   lumber out; Smucker's peanuts re-pinned to "The most significant of these materials, based on 2026 annual
>   spend". The second reader agreed on all; Ford's steel and aluminum were the close call - I had proposed
> ...

---

If a run says **refused by its publish gates** or **held back by its gates**, that is the safety
gates working: the live dashboard was left untouched rather than published with bad data.
`logs/` has the detail, and `ROLLBACK.md` covers undoing anything.

<!-- run-status {"date":"2026-12-18","published":true,"v":1} -->
