# Morning Brief - Sunday 13 December 2026, 06:36

Written automatically after each run. Newest state only - the full
history is in `NIGHTLY_LOG.md`.

## At a glance

| | |
|---|---|
| Data run (2 AM) | **failed** - last ran yesterday |
| Code session (latest) | **completed** - last ran today |
| Dashboard data from | 2026-12-11 01:35 |
| Stocks scored | 498 |
| With a price | 498/498 |
| With an analyst target | 496/498 |
| Top 5 | HST, APA, MPC, EG, EXPE |
| Ranking's lean on growth | -0.001 (within the review's +-0.05 band; 2026-10-13 read -0.009) |
| Shipped to readers | 28 commit(s) changed what a reader sees, 1 methodology change(s), in the last 7 days |
| Evidence for weight changes | 6 of 8 needed at the 1m horizon (67 rows, but overlapping windows are not independent; 177 rows across all horizons), newest 1m run date 2026-11-10 (33 days ago, bound 40) |
| Context signals | up to 2 effective observations of 8 needed. Not enough for a t-statistic yet. |
| Context coverage | options usable 457/498 (41 quotes-closed) - insider from SEC 498/498 - earnings variability 439 |

## Coming up

Dates the project has committed to. A past-due line stays until the session that
does it deletes it from `COMING_UP` in `scripts/write_brief.py`.

- 2026-12-15 (in 2 days) - Decide the year-to-date-column proposal (score a stock on the filed twelve months when its operating cash flow provably counts part of a year twice): re-run `research/measurements/2026-11-17-ytd-signature-history.py`; section 7's four conditions were written before any further page was read. Its status line reads WAITING, not OPEN, until then. `research/2026-11-17-ytd-in-a-quarterly-column.md`
- 2026-12-15 (in 2 days) - Re-run the filing cross-check's range table over the runs from 2026-11-18 (`research/measurements/2026-11-17-filing-crosscheck-range.py`); promote total assets, equity and operating cash flow to a gate at 25 only if each stayed <= 5 on every one. The 2026-11-16 re-run was NOT met (operating cash flow 10; section 6). Read section 7 first: the check cannot see 20 companies whose filings the SEC's record stopped carrying, and the rule is unchanged by that. `research/2026-10-14-yahoo-vs-sec.md`

## Things that needed attention

- GATE 5 note: ENGINE CHANGED since run 77fdad0f93a8 was scored (filed_revenue.py, run_screener.py): this rehearsal shows the new page code on that run's old scores, so the next 02:00 run is the first to put the new scores before the claims gate. A page branch keyed on a new payload field needs a test that sets the field in the browser (prompts/nightly.md, section 4).

## What changed in the repo

- `732bbce NIGHTLY_LOG 2026-12-13: the lab's bound falls before its Friday`
- `9044e1c NIGHTLY_LOG 2026-12-13: Methodology phase 3 step 3 (Quality); plan and owner item progress`
- `c110220 Methodology phase 3 step 3: Quality in fewer words (1,101 -> 1,051; 530 -> 450 on screen)`
- `a7907d1 brief: code session 2026-12-12-midday`
- `506f715 NIGHTLY_LOG 2026-12-12 (13:00): Methodology phase 3 step 2; plan and owner item progress`
- `64ec2aa Methodology phase 3 step 2: Words this page uses, one line a term (667 -> 572 words)`
- `8466610 brief: code session 2026-12-12-weekend`
- `5aed51c NIGHTLY_LOG 2026-12-12: gate results`
- `e6ec3ea NIGHTLY_LOG 2026-12-12 (weekend): Methodology phase 3 step 1; plan and owner item progress`
- `1698a85 Rebuild the page for the Methodology's phase 3 step 1 text (payload byte-identical)`
- `274924c Methodology phase 3, step 1: How the score and Data quality cut; the claims sweep no longer goes blind at a '<'`

## The session's own account

> 2026-12-13 - WEEKEND: "Fewer words", the Methodology phase 3 step 3 - Quality
> 
> **Health (rule 8, all five):** last code session ran? yes - `logs/nightly-2026-12-12_130001-midday.log` (completed). Data loop published? yes - `logs/datarun-2026-12-11_013331.log` (completed; HEALTH: PASS). Evidence base at `1m`: 6 of 8 needed at the 1m horizon (67 rows, but overlapping windows are not independent; 177 rows across all horizons), newest 1m run date 2026-11-10 (33 days ago, bound 40). Priority 0: `allow_auto_apply` **false**. Top open roadmap item: **0.13, The Factor Lab** (age **62 days**; a standing programme, last advanced **18 days** ago per `plan/factor-lab.md` (bound 21)); also open: 0.14 60d. Shipped to readers: 27 commit(s) changed what a reader sees, 1 methodology change(s), in the last 7 days.
> **Tests:** before 4844 passed / 1 skipped; after **4845 passed / 1 skipped** (+1: Quality's budget).
> **Owner queue / rotation:** carried on from the 2026-12-12 13:00 entry's Next 1 - `OWNER_FOCUS.md`
> "Fewer words", `plan/methodology-fewer-words.md` phase 3 step 3, largest category first (Quality,
> re-measured: 1,101 words in the document, 530 on screen opened - as the plan said). Stash list empty;
> no open proposals; no held-back branch; no data run on a weekend. 1m newest 33 days, inside 40. The
> lab is not late today (18 days, bound 21), **but it passes 21 on 2026-12-16, two days before its
> Friday (2026-12-18)** - so the health line will call it late on Wednesday and Thursday. The
> deferral-streak rule counts only sessions after the bound; the Friday experiment resets it.
> 
> ### Gates (tree at the work commit `c110220`)
> 1 **4845 passed / 1 skipped**. 2 dry run passed. 3 payload byte-identical (`rebuild_page.py`), parse
> tests in the suite. 5 `rehearse_publish.py --changed-since origin/main` **REHEARSAL PASSED**. 4 clean;
> branch pushed, not merged.
> 
> ### Did
> - **Quality in fewer words.** Edited `build_screener_overview()` and `_QUAL_DESCRIPTIONS` (never the
>   `.md`), regenerated `SCREENER_OVERVIEW.md`, rebuilt the page with `scripts/rebuild_page.py`.
>   | | before | after |
>   |---|---|---|
>   | words in the category (`split()`) | 1,101 | 1,051 |
>   | words on screen when opened, 1440 and 375px | 530 | 450 |
>   | height of the opened category, 1440px | 1,562px | 1,401px |
>   | height of the opened category, 375px | 4,040px | 3,591px |
>   The Rationale is three sentences: it had restated ROIC's excess-cash rule, which the table's ROIC
>   row states (and is what `test_methodology_claims_audit` reads). The bank ROE/ROA paragraph (folded)
>   tells its 2026-10-20 history once; everything `overview.bank_roe_roa` and `test_bank_roe_roa` hold
>   is kept. Table rows: "Key bank efficiency metric", "Solvency measure", Debt/Equity's superseded name
>   gone; ROIC's tax rule one clause. Screenshots read at both widths, no sideways scroll.
> - **Not touched: "What Quality is for, among large companies"** - the large-company caveat the
>   2026-12-07 note settled; the plan forbids shortening it. That is why the cut is small.
> - Budget: `tests/test_overview_reading_order.py::METHOD_CATEGORY_BUDGETS` (new; `"2. Quality": 1065`),
>   in the publish-gate module.
> 
> ### Evidence / research
> - None needed: an owner item with a written plan. Counts from `_h2_block`/`split()`; on-screen words
>   and heights from a Playwright script at both widths (session scratch).
> 
> ### Methodology changed
> - None. Text only; scoring untouched.
> 
> ### Tried and rejected
> - Trimming "What Quality is for": every remaining clause is a figure, a qualifier on a premium, or
> ...

---

If a run says **refused by its publish gates** or **held back by its gates**, that is the safety
gates working: the live dashboard was left untouched rather than published with bad data.
`logs/` has the detail, and `ROLLBACK.md` covers undoing anything.

<!-- run-status {"date":"2026-12-11","published":true,"v":1} -->
