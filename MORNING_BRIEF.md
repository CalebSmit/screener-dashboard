# Morning Brief - Sunday 13 December 2026, 13:47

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
| Shipped to readers | 30 commit(s) changed what a reader sees, 1 methodology change(s), in the last 7 days |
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

- `0c809f4 NIGHTLY_LOG 2026-12-13 (13:00): Methodology phase 3 step 3, Growth`
- `0bd21a1 Growth's forward-EPS row keeps 'Clamped to', the form the clamp audit reads`
- `adf19f1 plan and owner item: Methodology phase 3 step 3, Growth done`
- `6f26125 Methodology phase 3 step 3: Growth in fewer words (832 -> 691)`
- `a41eb2b brief: code session 2026-12-13-weekend`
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

## The session's own account

> 2026-12-13 (13:00) - QUEUE: "Fewer words", the Methodology phase 3 step 3 - Growth
> 
> **Health (rule 8, all five):** last code session ran? yes - `logs/nightly-2026-12-13_060001-weekend.log` (completed). Data loop published? yes - `logs/datarun-2026-12-11_013331.log` (completed; HEALTH: PASS). Evidence base at `1m`: 6 of 8 needed at the 1m horizon (67 rows, but overlapping windows are not independent; 177 rows across all horizons), newest 1m run date 2026-11-10 (33 days ago, bound 40). Priority 0: `allow_auto_apply` **false**. Top open roadmap item: **0.13, The Factor Lab** (age **62 days**; a standing programme, last advanced **18 days** ago per `plan/factor-lab.md` (bound 21)); also open: 0.14 60d. Shipped to readers: 30 commit(s) changed what a reader sees, 1 methodology change(s), in the last 7 days.
> **Tests:** before 4845 passed / 1 skipped; after **4846 passed / 1 skipped** (+1: Growth's budget).
> **Owner queue / rotation:** carried on from the 06:00 entry's Next 1 - `OWNER_FOCUS.md` "Fewer words",
> `plan/methodology-fewer-words.md` phase 3 step 3, Growth. Stash list empty; no open proposals; no
> held-back branch; weekend, so no data run since 12-11 (HEALTH: PASS). 1m newest 33 days, inside 40.
> The lab is not late (18 days, bound 21; the 06:00 entry noted it passes 21 on 2026-12-16).
> 
> ### Gates (tree at the fix commit)
> 1 **4846 passed / 1 skipped** (first run 1 failed - see Did). 2 dry run passed. 3 payload files
> unchanged against `origin/main` (`rebuild_page.py`: byte-identical); `node --check` was refused by the
> tool guard this session, the suite's parse tests cover it. 5 `rehearse_publish.py --changed-since
> origin/main` **REHEARSAL PASSED**. 4 clean; branch pushed, not merged.
> 
> ### Did
> - **Growth in fewer words.** Edited `build_screener_overview()` and `_GROWTH_DESCRIPTIONS` (never the
>   `.md`), regenerated `SCREENER_OVERVIEW.md`, rebuilt the page with `scripts/rebuild_page.py`.
>   | | before | after |
>   |---|---|---|
>   | words in the category (`_category_block(...).split()`) | 832 | 691 |
>   | words on screen when opened, 1440 and 375px | 253 | 214 |
>   | height of the opened category, 1440px | 738px | 693px |
>   | height of the opened category, 375px | 1,883px | 1,601px |
>   Rationale 91 -> 72; "What the research says" 202 -> 178; "Why the weight stays at 13%" 376 -> 298.
>   Every figure, study, path and phrase `tests/test_growth_category.py` holds is kept, and "not the
>   market drifting" keeps the attribution the 2026-11-03 review corrected. The forward-EPS cell lost its
>   pre-2026-10-09 history (the changelog has it). Screenshots read at both widths, no sideways scroll.
> - **Caught by gate 1, fixed:** I had written the forward-EPS cell's clamp as "; clamped to", and
>   `tests/test_methodology_claims_audit.py::test_the_clamps_and_floors_on_the_page_are_the_ones_applied`
>   reads "Clamped to [...]" from that row. My pre-edit grep looked for the history sentence's words,
>   not the clamp's. Restored the sentence form; the audit passes.
> - Budget: `METHOD_CATEGORY_BUDGETS["3. Growth"] = 700` in `tests/test_overview_reading_order.py`.
>   Both folded paragraphs stay above 100 words, so they stay on `METHOD_FOLD`.
> 
> ### Evidence / research
> - None needed: an owner item with a written plan. Counts from the generator's output; on-screen words
>   and heights from a Playwright script using `tests/test_phone_pass.PARA_JS` (session scratch).
> 
> ### Methodology changed
> - None. Text only; scoring untouched.
> 
> ### Tried and rejected
> - Cutting "including among large companies at the same valuation" from the LSV citation: it is the
>   large-company qualifier on that study, so it stays.
> ...

---

If a run says **refused by its publish gates** or **held back by its gates**, that is the safety
gates working: the live dashboard was left untouched rather than published with bad data.
`logs/` has the detail, and `ROLLBACK.md` covers undoing anything.

<!-- run-status {"date":"2026-12-11","published":true,"v":1} -->
