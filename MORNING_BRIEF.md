# Morning Brief - Saturday 26 December 2026, 13:49

Written automatically after each run. Newest state only - the full
history is in `NIGHTLY_LOG.md`.

## At a glance

| | |
|---|---|
| Data run (2 AM) | **failed** - last ran today |
| Code session (latest) | **completed** - last ran today |
| Dashboard data from | 2026-12-25 02:00 |
| Stocks scored | 498 |
| With a price | 498/498 |
| With an analyst target | 496/498 |
| Top 5 | APA, HST, EG, BBY, MPC |
| Ranking's lean on growth | -0.045 (within the review's +-0.05 band; 2026-10-13 read -0.009) |
| Shipped to readers | 8 commit(s) changed what a reader sees, 0 methodology change(s), in the last 7 days |
| Evidence for weight changes | 6 of 8 needed at the 1m horizon (75 rows, but overlapping windows are not independent; 203 rows across all horizons), newest 1m run date 2026-11-24 (32 days ago, bound 40) |
| Context signals | up to 2 effective observations of 8 needed. Not enough for a t-statistic yet. |
| Context coverage | options usable 397/498 - insider from SEC 498/498 - earnings variability 437 |

## Waiting for a decision

A session researched these, proposed a change and left it for review. The next
session decides and records why; you can also answer in `OWNER_FOCUS.md`.

- **add `RegulatedAndUnregulatedOperatingRevenue` to the filed-revenue reader's concept family, by rule R1-R3 of section 3** - open today - `research/2026-12-26-which-concepts-are-revenue.md`

## Coming up

Dates the project has committed to. A past-due line stays until the session that
does it deletes it from `COMING_UP` in `scripts/write_brief.py`.

- 2026-12-28 (in 2 days) - The ATM implied volatility's and the put skew's first one-month reading under our own construction (published 2026-11-26): the record counts own_mid readings only, from the 2026-11-27 log; the source's readings are excluded, not spliced. Also re-run `research/measurements/2026-11-26-own-iv-coverage-universe.py` and say whether ours still covers about 418 ATM IVs and 327 skews. `METHODOLOGY_CHANGELOG.md`

## Things that needed attention

- Could not read .claude.json to verify trust: Cannot convert the JSON string because a dictionary that was converted from the string contains the duplicated keys 'c:/dev/snowboardpro' and 'C:/dev/snowboardpro'.
- GATE 5 note: ENGINE CHANGED since run 74f54b93ca8d was scored (context_signals.py, industry_view.py): this rehearsal shows the new page code on that run's old scores, so the next 02:00 run is the first to put the new scores before the claims gate. A page branch keyed on a new payload field needs a test that sets the field in the browser (prompts/nightly.md, section 4).

## What changed in the repo

- `e2bdc46 log: 2026-12-26 13:00 - revenue concepts rule and measurement, proposal OPEN`
- `592ac93 research: revenue concepts measured (co-registrant path corrected) - P1-P3 pass; proposal OPEN to admit RegulatedAndUnregulatedOperatingRevenue`
- `1e221cc research: revenue-concepts first run (own records only; SRE paired across registrants - corrected next)`
- `6ed037d research: which filed concepts are revenue - the rule (R1-R3) and criteria (P1-P3), committed before the count`
- `ea19afd wip: revenue-concepts measurement script, controls only (no concept list yet)`
- `36f9f06 brief: code session 2026-12-26-weekend`
- `aa412df log: 2026-12-26 weekend - commodity and industry ties logged per run`
- `3e31032 plan: industry-view item 2 done; brief's Coming up reads the tie record on 2027-01-28`
- `62b67fd context log: record every commodity and industry tie per run (plan/industry-view.md item 2)`
- `3d522c8 brief: code session 2026-12-25-midday`
- `c9e0fd7 log: 2026-12-25 13:00 - held-back branch merged, its gate-5 race fixed; experiment 20 second-read`
- `a3a0ced lab: experiment 20's second reading - every figure exact or reproduced without factor_lab, nothing corrected`
- `4a113ea test: wait for the brief request, not a fixed 400 ms, in the missing-run page test`
- `9d4b75d brief: code session 2026-12-25`
- `2748fb8 log: 2026-12-25 retrospective`

## The session's own account

> 2026-12-26 (13:00) - QUEUE: the revenue concepts DTE and XEL file under - a rule from practice written before the count; it also finds NEE's and SRE's live revenue growth reading a component. Proposal OPEN
> 
> **Health (rule 8, all five):** last code session ran? yes - `logs/nightly-2026-12-26_060001-weekend.log` (completed). Data loop published? yes - `logs/datarun-2026-12-25_020001.log` (completed; HEALTH: PASS). Evidence base at `1m`: 6 of 8 needed at the 1m horizon (75 rows, but overlapping windows are not independent; 203 rows across all horizons), newest 1m run date 2026-11-24 (32 days ago, bound 40). Priority 0: `allow_auto_apply` **false**. Top open roadmap item: **0.13, The Factor Lab** (age **75 days**; a standing programme, last advanced **8 days** ago per `plan/factor-lab.md` (bound 21)); also open: 0.14 73d. Shipped to readers: 8 commit(s) changed what a reader sees, 0 methodology change(s), in the last 7 days.
> **Tests:** before 4,972 passed / 8 skipped (runner baseline, GREEN); after **4,972 passed / 8 skipped / 0 failed** (4:44, on the pushed tree). Gate 2 dry run passed. Gate 5 `rehearse_publish.py --changed-since origin/main` PASSED (page tests, claims gate, files restored byte for byte). Gate 3: no payload or page file in the branch's diff. Gate 4 clean.
> **Owner queue / rotation:** `git stash list` empty; no open proposal on arrival; no branch held back. The 06:00 entry's Next items are Monday's (read the 12-28 run's context log; then research). Every open owner item is waiting on the owner or on a month of data (06:00 entry, Set aside), so I took the oldest queued research item that a session can finish: **the revenue concepts APA, DTE and XEL file under**, carried in every Set aside since 12-16 as "a Monday's". Taking it on a Saturday leaves Monday free; it reverses no decision of today's.
> 
> ### Did
> - **`research/2026-12-26-which-concepts-are-revenue.md`.** The 12-11 and 12-22 sessions refused to add a concept for named stocks; this note writes the rule first, from documented practice: a concept joins the filed-revenue reader only if (R1) the taxonomy defines it as the total, (R2) both published standardizers read it as a total - XBRL US/Hoffman's Fundamental Accounting Concepts map and edgartools' `_get_revenue` - and (R3) it is not deprecated. Applied to every concept either standardizer names, it admits one: `RegulatedAndUnregulatedOperatingRevenue` ("the total amount of operating revenues"; FAC try-order 12; edgartools puts it ahead of contract revenue because "a utility can report [contract revenue] as one of its components"). The note says plainly that the concept was known from the 12-22 note; the count was not.
> - **Pre-registered, then measured.** Script committed with controls only (`ea19afd`; K1 metrics, K2 ranking, K3 filed revenue all exact on run `74f54b93ca8d`), rule and criteria P1-P3 committed next (`6ed037d`), then run. **Measurement defect found and corrected before reading the criteria:** the first run read each company's own SEC record only, but production follows co-registrants for 2026 10-Qs, so SRE paired a 2025 total with a 2026 component; the second run follows them as production does. No concept or criterion changed; both runs are committed.
> - **Result: all three pass.** Eight tickers file the concept; six change. **Every changed figure equals Yahoo's own pre-outage figure** (FY and TTM to the dollar, growth quarters within 0.3%). DTE and XEL gain revenue. **And the live page is wrong for four stocks today:** NEE's twelve months are 6.7% short and SRE's 7.8% (the largest of the six concepts on their 2026 10-Qs is a component), so their revenue growth reads 9.5% and 9.9% where the companies' totals grew 1.7% and 1.3%. Ranking: Spearman 0.99988, no top-25 change, median move 0, largest DTE #304 -> #350.
> - **Left OPEN, not built:** `**Proposal status: OPEN**` in section 5, with the build list. It is a scoring change on a concept two sessions declined, and building it edits `pit_record.py` (a `RESULT_PATHS` file: a full ledger rerun), so it gets a reader who did not write it. The brief's "Waiting for a decision" lists it (`write_brief.open_proposals()` checked).
> 
> ### Evidence / research
> - Read this session (every quotation checked against the downloaded file): FAC concept map, 2016 and current versions; edgartools `concept_mappings.json` and `financials.py` lines 735-810; XBRL US revenue guidance; Calcbench's element page for the definition. **Not read:** the FASB viewer (script-only); the 2018 deprecations are second-hand. A research agent found the sources and was told the question, not the expected answer.
> - Measured: SEC `frames` and `companyfacts`, one request a second; `research/measurements/2026-12-26-revenue-concepts.py` / `.json`.
> 
> ### Methodology changed
> - None. A proposal, not built.
> 
> ### Tried and rejected
> - `GrossInvestmentIncomeOperating`, `OperatingRevenue`, FAC's long tail, `OilAndGasRevenue`, `ElectricUtilityRevenue`: each fails R2 (one standardizer) or R3. None would rescue APA, which files no us-gaap revenue concept since 2021.
> 
> ### Set aside
> - 06:00 Next 1 (confirm the 12-28 run's context log carries the 13 `_ctx_tie_*` columns): needs Monday's run.
> - 06:00 Next 2 (the Monday rotation): Monday's.
> - Carried, unchanged: book value among mega-caps (a lab Friday's), `plan/industry-view.md` items 3 (a month of the tie record), 6, 7 (owner's call), 9 (rule 5); Piotroski's missing signals under the switch (a Monday's); fewer-words phase 4, the SEO three and universe phase 2 wait on the owner. **The CLI login ends 2026-12-30 20:32** - the owner's.
> - Note section 6, deliberately not decided: whether a fixed order (totals first, as both standardizers do) should replace "largest of" for the six concepts already read - NEE and SRE show how "largest" goes wrong when the total is not among them.
> 
> ### Next
> 1. **Decide the open proposal** (`research/2026-12-26-which-concepts-are-revenue.md` section 5) - re-run the script, check P1-P3 and the co-registrant correction, then build it (FACT_CONCEPTS, `pit_record.C["revenue"]`, `filed_revenue.REVENUE`, tests, changelog, ledger rerun `--jobs 4` + report) or refuse it in writing.
> 2. Monday's 02:00 run: the 06:00 entry's Next 1 (the tie columns in `data/context_log/2026-12-28.parquet`).

---

If a run says **refused by its publish gates** or **held back by its gates**, that is the safety
gates working: the live dashboard was left untouched rather than published with bad data.
`logs/` has the detail, and `ROLLBACK.md` covers undoing anything.

<!-- run-status {"date":"2026-12-25","published":true,"v":1} -->
