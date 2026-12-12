# Morning Brief - Saturday 12 December 2026, 13:50

Written automatically after each run. Newest state only - the full
history is in `NIGHTLY_LOG.md`.

## At a glance

| | |
|---|---|
| Data run (2 AM) | **failed** - last ran today |
| Code session (latest) | **completed** - last ran today |
| Dashboard data from | 2026-12-11 01:35 |
| Stocks scored | 498 |
| With a price | 498/498 |
| With an analyst target | 496/498 |
| Top 5 | HST, APA, MPC, EG, EXPE |
| Ranking's lean on growth | -0.001 (within the review's +-0.05 band; 2026-10-13 read -0.009) |
| Shipped to readers | 27 commit(s) changed what a reader sees, 1 methodology change(s), in the last 7 days |
| Evidence for weight changes | 6 of 8 needed at the 1m horizon (67 rows, but overlapping windows are not independent; 177 rows across all horizons), newest 1m run date 2026-11-10 (32 days ago, bound 40) |
| Context signals | up to 2 effective observations of 8 needed. Not enough for a t-statistic yet. |
| Context coverage | options usable 457/498 (41 quotes-closed) - insider from SEC 498/498 - earnings variability 439 |

## Coming up

Dates the project has committed to. A past-due line stays until the session that
does it deletes it from `COMING_UP` in `scripts/write_brief.py`.

- 2026-12-15 (in 3 days) - Decide the year-to-date-column proposal (score a stock on the filed twelve months when its operating cash flow provably counts part of a year twice): re-run `research/measurements/2026-11-17-ytd-signature-history.py`; section 7's four conditions were written before any further page was read. Its status line reads WAITING, not OPEN, until then. `research/2026-11-17-ytd-in-a-quarterly-column.md`
- 2026-12-15 (in 3 days) - Re-run the filing cross-check's range table over the runs from 2026-11-18 (`research/measurements/2026-11-17-filing-crosscheck-range.py`); promote total assets, equity and operating cash flow to a gate at 25 only if each stayed <= 5 on every one. The 2026-11-16 re-run was NOT met (operating cash flow 10; section 6). Read section 7 first: the check cannot see 20 companies whose filings the SEC's record stopped carrying, and the rule is unchanged by that. `research/2026-10-14-yahoo-vs-sec.md`

## Things that needed attention

- GATE 5 note: ENGINE CHANGED since run 77fdad0f93a8 was scored (filed_revenue.py, run_screener.py): this rehearsal shows the new page code on that run's old scores, so the next 02:00 run is the first to put the new scores before the claims gate. A page branch keyed on a new payload field needs a test that sets the field in the browser (prompts/nightly.md, section 4).

## What changed in the repo

- `506f715 NIGHTLY_LOG 2026-12-12 (13:00): Methodology phase 3 step 2; plan and owner item progress`
- `64ec2aa Methodology phase 3 step 2: Words this page uses, one line a term (667 -> 572 words)`
- `8466610 brief: code session 2026-12-12-weekend`
- `5aed51c NIGHTLY_LOG 2026-12-12: gate results`
- `e6ec3ea NIGHTLY_LOG 2026-12-12 (weekend): Methodology phase 3 step 1; plan and owner item progress`
- `1698a85 Rebuild the page for the Methodology's phase 3 step 1 text (payload byte-identical)`
- `274924c Methodology phase 3, step 1: How the score and Data quality cut; the claims sweep no longer goes blind at a '<'`
- `60d7ecc brief: code session 2026-12-11-midday`
- `2e673ee NIGHTLY_LOG 2026-12-11 (13:00): filed revenue read, FITB, two page-truth fixes, revenue item closed`
- `e21ed9d Revenue item closed: the first switched runs read, FITB recorded`
- `cfcd4fd An empty value is never called 'rebuilt from the inputs'`
- `3352616 Revenue from the filings: name the stocks whose filings give no current revenue`
- `9040ebe brief: code session 2026-12-11`
- `d92faed NIGHTLY_LOG 2026-12-11: gate figures`
- `78f0cec NIGHTLY_LOG 2026-12-11: retrospective - the watchdog's hour, the detail-file race as a class, the lab's clock, CLAUDE.md trimmed`

## The session's own account

> 2026-12-12 (13:00) - QUEUE: "Fewer words", the Methodology phase 3 step 2 (Words this page uses, one line a term)
> 
> **Health (rule 8, all five):** last code session ran? yes - `logs/nightly-2026-12-12_060000-weekend.log` (completed). Data loop published? yes - `logs/datarun-2026-12-11_013331.log` (completed; HEALTH: PASS). Evidence base at `1m`: 6 of 8 needed at the 1m horizon (67 rows, but overlapping windows are not independent; 177 rows across all horizons), newest 1m run date 2026-11-10 (32 days ago, bound 40). Priority 0: `allow_auto_apply` **false**. Top open roadmap item: **0.13, The Factor Lab** (age **61 days**; a standing programme, last advanced **17 days** ago per `plan/factor-lab.md` (bound 21)); also open: 0.14 59d. Shipped to readers: 27 commit(s) changed what a reader sees, 1 methodology change(s), in the last 7 days.
> **Tests:** before 4842 passed / 1 skipped; after **4844 passed / 1 skipped** (+2: the abbreviations check, the section's budget).
> **Owner queue / rotation:** carried on from the 06:00 entry's Next 1 - `OWNER_FOCUS.md` "Fewer words",
> `plan/methodology-fewer-words.md` phase 3 step 2. Stash list empty; no open proposals; no held-back
> branch; no data run due on a Saturday. 1m newest 32 days, inside its bound. The lab is not late (17
> days, bound 21; its Friday is 2026-12-18).
> 
> ### Gates (tree at the work commit `64ec2aa`)
> 1 first full run **1 failed / 4843 passed** - the failing test's name was not captured (the `-q` tail
> showed only the count) and it did **not reproduce**: the rerun with `-rf` gave **4844 passed / 1
> skipped**. Recorded as a flake, test unknown; the runner's own gate 1 will judge it again. 2 dry run
> passed. 3 `tests/test_payload_parse_gate.py` + `tests/test_rebuild_page.py` 22 passed; payload byte-identical
> (`rebuild_page.py`). 5 `rehearse_publish.py --changed-since origin/main` **REHEARSAL PASSED**. 4 clean;
> branch pushed, not merged.
> 
> ### Did
> - **Words this page uses, one line a term.** Edited `build_screener_overview()` (never the `.md`),
>   regenerated `SCREENER_OVERVIEW.md`, rebuilt the page with `scripts/rebuild_page.py`.
>   | | before | after |
>   |---|---|---|
>   | words in the document (`split()`) | 667 | 572 |
>   | words on screen when opened, 1440 and 375px | 644 | 549 |
>   | height of the opened section, 1440px | 1,390px | 1,267px |
>   | height of the opened section, 375px | 2,610px | 2,242px |
>   | the abbreviations entry | 116 | 98 |
>   The Methodology as it opens is unchanged (the section is folded). No sideways scroll at either
>   width; both read in screenshots. Each definition lost its second telling (percentile's "on that
>   metric", the percentage point defined and then shown by example) and its throat-clearing. Kept word
>   for word where tested: the Points example, *sector-relative*, "information coefficient (IC)", "It
>   changes neither the score nor the rank." Budget 585 in
>   `tests/test_overview_reading_order.py::METHOD_SECTION_BUDGETS` (publish-gate module); the
>   abbreviations' `METHOD_KEEP` entry removed (it is now under 100 words, and the stale-entry test
>   would have failed on it).
> 
> ### Evidence / research
> - None needed: an owner item with a written plan. Words from
>   `research/measurements/2026-12-10-methodology-words.py` and `_h2_block(...).split()`; on-screen words
>   and heights from a browser script (Playwright, both widths, before on a stash of the change).
> 
> ### Methodology changed
> - None. Text only; scoring untouched.
> 
> ### Tried and rejected
> ...

---

If a run says **refused by its publish gates** or **held back by its gates**, that is the safety
gates working: the live dashboard was left untouched rather than published with bad data.
`logs/` has the detail, and `ROLLBACK.md` covers undoing anything.

<!-- run-status {"date":"2026-12-11","published":true,"v":1} -->
