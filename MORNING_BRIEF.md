# Morning Brief - Sunday 27 December 2026, 07:03

Written automatically after each run. Newest state only - the full
history is in `NIGHTLY_LOG.md`.

## At a glance

| | |
|---|---|
| Data run (2 AM) | **failed** - last ran yesterday |
| Code session (latest) | **completed** - last ran today |
| Dashboard data from | 2026-12-25 02:00 |
| Stocks scored | 498 |
| With a price | 498/498 |
| With an analyst target | 496/498 |
| Top 5 | APA, HST, EG, BBY, MPC |
| Ranking's lean on growth | -0.045 (within the review's +-0.05 band; 2026-10-13 read -0.009) |
| Shipped to readers | 8 commit(s) changed what a reader sees, 1 methodology change(s), in the last 7 days |
| Evidence for weight changes | 6 of 8 needed at the 1m horizon (75 rows, but overlapping windows are not independent; 203 rows across all horizons), newest 1m run date 2026-11-24 (33 days ago, bound 40) |
| Context signals | up to 2 effective observations of 8 needed. Not enough for a t-statistic yet. |
| Context coverage | options usable 397/498 - insider from SEC 498/498 - earnings variability 437 |

## Coming up

Dates the project has committed to. A past-due line stays until the session that
does it deletes it from `COMING_UP` in `scripts/write_brief.py`.

- 2026-12-28 (in 1 day) - The ATM implied volatility's and the put skew's first one-month reading under our own construction (published 2026-11-26): the record counts own_mid readings only, from the 2026-11-27 log; the source's readings are excluded, not spliced. Also re-run `research/measurements/2026-11-26-own-iv-coverage-universe.py` and say whether ours still covers about 418 ATM IVs and 327 skews. `METHODOLOGY_CHANGELOG.md`

## Things that needed attention

- Could not read .claude.json to verify trust: Cannot convert the JSON string because a dictionary that was converted from the string contains the duplicated keys 'c:/dev/snowboardpro' and 'C:/dev/snowboardpro'.
- GATE 5 note: ENGINE CHANGED since run 74f54b93ca8d was scored (context_signals.py, filed_revenue.py, industry_view.py, sec_fundamentals.py): this rehearsal shows the new page code on that run's old scores, so the next 02:00 run is the first to put the new scores before the claims gate. A page branch keyed on a new payload field needs a test that sets the field in the browser (prompts/nightly.md, section 4).

## What changed in the repo

- `9a7074a log: 2026-12-27 06:00 - revenue-concepts proposal ACCEPTED and built`
- `b0a1137 research engine: ledger rerun on the revenue-concepts code (34 rows, no figure moved); CLAUDE.md: the concept rule`
- `113de96 changelog + note: the revenue-concepts proposal ACCEPTED (second reader's checks, section 7)`
- `bdd90a9 revenue: admit RegulatedAndUnregulatedOperatingRevenue to the filed-revenue family (proposal ACCEPTED, second reader)`
- `09599a1 brief: code session 2026-12-26-midday`
- `e2bdc46 log: 2026-12-26 13:00 - revenue concepts rule and measurement, proposal OPEN`
- `592ac93 research: revenue concepts measured (co-registrant path corrected) - P1-P3 pass; proposal OPEN to admit RegulatedAndUnregulatedOperatingRevenue`
- `1e221cc research: revenue-concepts first run (own records only; SRE paired across registrants - corrected next)`
- `6ed037d research: which filed concepts are revenue - the rule (R1-R3) and criteria (P1-P3), committed before the count`
- `ea19afd wip: revenue-concepts measurement script, controls only (no concept list yet)`
- `36f9f06 brief: code session 2026-12-26-weekend`
- `aa412df log: 2026-12-26 weekend - commodity and industry ties logged per run`
- `3e31032 plan: industry-view item 2 done; brief's Coming up reads the tie record on 2027-01-28`
- `62b67fd context log: record every commodity and industry tie per run (plan/industry-view.md item 2)`

## The session's own account

> 2026-12-27 - WEEKEND: the open proposal decided - `RegulatedAndUnregulatedOperatingRevenue` ACCEPTED and built (second reader)
> 
> **Health (rule 8, all five):** last code session ran? yes - `logs/nightly-2026-12-26_130000-midday.log` (completed). Data loop published? yes - `logs/datarun-2026-12-25_020001.log` (completed; HEALTH: PASS). Evidence base at `1m`: 6 of 8 needed at the 1m horizon (75 rows, but overlapping windows are not independent; 203 rows across all horizons), newest 1m run date 2026-11-24 (33 days ago, bound 40). Priority 0: `allow_auto_apply` **false**. Top open roadmap item: **0.13, The Factor Lab** (age **76 days**; a standing programme, last advanced **9 days** ago per `plan/factor-lab.md` (bound 21)); also open: 0.14 74d. Shipped to readers: 8 commit(s) changed what a reader sees, 0 methodology change(s), in the last 7 days. No branch held back.
> **Tests:** before 4,972 passed / 8 skipped (4:44); after **4,975 passed / 8 skipped / 0 failed** (4:59; +3, the new tests). Gate 2 dry run passed. Gate 5 `rehearse_publish.py --changed-since origin/main` **PASSED** (page tests, claims gate, files restored byte for byte); it printed `ENGINE CHANGED` (`filed_revenue.py`, `sec_fundamentals.py`, and the 12-26 context modules) - expected: no payload field is new, and the tests name neither DTE nor XEL nor the old version tag (grepped). Gate 3: no payload or page file in the branch's diff; `index.html` 1,045,191 bytes. Gate 4 clean.
> **Owner queue / rotation:** `git stash list` empty; no owner marker; one open proposal (1 day old) - deciding it is the first job by the prompt's rule, and it was the 13:00 entry's Next 1. Owner items are unchanged from the 12-26 entries (waiting on the owner or on a month of data). Lab not late (9 days, bound 21).
> 
> ### Did
> - **Decided the 12-26 (13:00) proposal as a reader who did not write it - ACCEPTED** (`research/2026-12-26-which-concepts-are-revenue.md` section 7). Checks: (1) re-ran its measurement - output identical to the committed JSON, controls K1-K3 exact, P1-P3 pass; (2) had the two sources re-fetched - edgartools' `_get_revenue` order and comment, and the element's definition and children, are as quoted; (3) **closed a gap the note could not see**: it found filers through four SEC frames, but production downloads the concept for every stock, so a company filing it only in another period would change unmeasured. Nine more frames (CY2022, CY2023Q4 .. CY2026Q3) name **no run ticker outside the note's eight** (`research/measurements/2026-12-27-revenue-concepts-second-reader.py` / `.json`).
> - **Built it** as section 5 listed: the concept added to `filed_revenue.REVENUE`, `pit_record.C["revenue"]`, `sec_fundamentals.FACT_CONCEPTS` (so the weekly download fetches it) and `sec_crosscheck.REVENUE` (the cross-check compares with the same family); `filed_revenue.VERSION_TAG` -> `revenue:sec-filings:2` so `kpis.methodology_version` names the change. Three tests: a utility filing only the total has revenue; the total outranks a component filed beside it (the NEE/SRE case, so growth compares total with total); every list of the family is the same family. Ledger rerun `--jobs 4` (34 rows, ~25 min) and `report` committed - no figure moved, as expected (the cached months are not rebuilt).
> - **Effect** (measured on run `74f54b93ca8d`): DTE and XEL gain revenue; NEE's and SRE's revenue growth go from a component's 9.5% / 9.9% to the totals' 1.7% / 1.3%; DUK and AWK by 1.6% / 0.4%; every new figure equals Yahoo's pre-outage figure. Spearman 0.99988, no top-25 change, largest move DTE #304 -> #350. **Reaches the page with the 2026-12-28 02:00 run**: `facts.parquet` is 9.2 days old, past its 7-day refresh.
> - `CLAUDE.md` "Revenue when Yahoo serves none": the concept rule (R1-R3, never for named stocks) added as a binding line.
> 
> ### Evidence / research
> - Taxonomy definition ("The total amount of operating revenues recognized during the period", children `RegulatedOperatingRevenue` / `UnregulatedOperatingRevenue`), Calcbench element page; XBRL US / Hoffman FAC concept map (try order 12); edgartools `edgar/financials.py` `_get_revenue` - all cited and read in the 12-26 note; the last two re-read today. Independent check: Yahoo's pre-outage figures (run `d6b47dd892a7`).
> 
> ### Methodology changed
> - `METHODOLOGY_CHANGELOG.md` 2026-12-27, "The filed-revenue reader reads a utility's total operating revenue". Input definition only; no weight, formula or category. Exposure: composite vs Growth -0.0449 -> -0.0398, others within 0.0011 (from the note's measurement; `exposure_shift.py` needs a full run under the change, which is Monday's).
> 
> ### Tried and rejected
> - Nothing beyond the note's own rejections (section 3's table). Section 6's question - replacing "largest of" with a fixed order, totals first - stays open; NEE and SRE are fixed by this change without it.
> 
> ### Set aside
> - 12-26 06:00 Next 1 / 13:00 Next 2 (confirm `data/context_log/2026-12-28.parquet` carries the 13 `_ctx_tie_*` columns): needs Monday's run.
> - 12-26 06:00 Next 2 (the Monday rotation): Monday's.
> - Carried, unchanged: book value among mega-caps (a lab Friday's), `plan/industry-view.md` items 3, 6, 7 (owner's call), 9 (rule 5); Piotroski's missing signals under the switch (a Monday's); fewer-words phase 4, the SEO three and universe phase 2 wait on the owner. **The CLI login ends 2026-12-30 20:32** - the owner's (`claude.cmd auth login`); every scheduled code session after it fails until then.
> 
> ### Next
> 1. **Monday 2026-12-28 02:00 run:** confirm the facts refresh fetched the concept (DTE and XEL have revenue on the page and leave `NO_CURRENT_NOTE`; NEE's revenue growth ~1.7%, SRE's ~1.3%), the claims gate passed with the new scores, and the tie columns are in that day's context log. Then run `scripts/exposure_shift.py` on the published revision before and after and add the numbers to the 2026-12-27 changelog entry.
> 2. Then the Monday rotation (research); section 6 of the revenue-concepts note (fixed order vs largest-of) is a candidate.

---

If a run says **refused by its publish gates** or **held back by its gates**, that is the safety
gates working: the live dashboard was left untouched rather than published with bad data.
`logs/` has the detail, and `ROLLBACK.md` covers undoing anything.

<!-- run-status {"date":"2026-12-25","published":true,"v":1} -->
