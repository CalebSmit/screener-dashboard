# Morning Brief - Saturday 12 December 2026, 06:51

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
| Shipped to readers | 26 commit(s) changed what a reader sees, 1 methodology change(s), in the last 7 days |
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
- `741e14a The lab's clock counts experiments, not upkeep; retrospective prompt's running records`
- `5d9a7e6 CLAUDE.md 1076 -> 1030: item 3's December chronology and the built revenue route move to DECISIONS.md`
- `ba2fb46 A browser module that opens a sheet waits for the detail file or says why`

## The session's own account

> 2026-12-12 - WEEKEND: "Fewer words", the Methodology phase 3 step 1 (How the score is calculated, Data quality safeguards); the claims sweep had been blind to 11,100 characters of the page
> 
> **Health (rule 8, all five):** last code session ran? yes - `logs/nightly-2026-12-11_130001-midday.log` (completed). Data loop published? yes - `logs/datarun-2026-12-11_013331.log` (completed; HEALTH: PASS). Evidence base at `1m`: 6 of 8 needed at the 1m horizon (67 rows, but overlapping windows are not independent; 177 rows across all horizons), newest 1m run date 2026-11-10 (32 days ago, bound 40). Priority 0: `allow_auto_apply` **false**. Top open roadmap item: **0.13, The Factor Lab** (age **61 days**; a standing programme, last advanced **17 days** ago per `plan/factor-lab.md` (bound 21)); also open: 0.14 59d. Shipped to readers: 25 commit(s) changed what a reader sees, 1 methodology change(s), in the last 7 days.
> **Tests:** before 4839 passed / 1 skipped; after **4842 passed / 1 skipped** (+3: the liquidity check, two section budgets).
> 
> ### Gates (tree at the log commit)
> 1 **4842 passed / 1 skipped**. 2 DRY-RUN PASSED. 3 `index.html` ~1.0 MB; payload files byte-identical to
> `origin/main`; `test_payload_parse_gate` + `test_rebuild_page` pass. 5 `rehearse_publish.py
> --changed-since origin/main` **REHEARSAL PASSED** (it names `run_screener.py` as an engine file; the
> change is the overview text only, and the cut phrases were grepped in the tests first). 4 clean; branch
> pushed, not merged.
> **Owner queue / rotation:** the top open `OWNER_FOCUS.md` item, "Fewer words" (2026-12-09), at the stage
> `plan/methodology-fewer-words.md` says is next. Stash list empty; no open proposals; no held-back branch.
> No data run is due on a Saturday (the 12-11 02:00 run published). 1m newest 32 days, inside its bound.
> The Factor Lab is not late (17 days, bound 21); its Friday is 2026-12-18.
> 
> ### Did
> - **Methodology phase 3, step 1.** Edited `build_screener_overview()` (never the `.md`), regenerated
>   `SCREENER_OVERVIEW.md`, rebuilt the page with `scripts/rebuild_page.py` (payload byte-identical).
>   | | document words | on screen when opened, 1440 and 375px |
>   |---|---|---|
>   | How the score is calculated | 1,665 -> 1,453 | 1,033 -> 840 |
>   | Data quality safeguards | 1,062 -> 999 | 668 -> 606 |
>   The Methodology as it opens is unchanged (its sections are folded). What went: the history of how a
>   step used to work (clipping, kept as one sentence with its Nvidia figure; the k / n percentile; the
>   flat-50 fallback; the 2026-09-25 fallback bug; the 18-metric badge), Step 1's EV sentence (the Data
>   quality bullet says it in full), the LTM/MRQ definition said a second time, and the "Structured
>   pipeline logging" bullet (a developer's log). No registered claim edited, no caveat shortened; every
>   cut phrase was grepped in the tests and `claims.py` first. No sideways scroll at either width; the
>   375px dialog read in a screenshot. Budgets now hold both sections
>   (`tests/test_overview_reading_order.py::METHOD_SECTION_BUDGETS`, in the publish gate).
> - **A blind spot in the claims register, found by the cut.** The removed "(< 8 quarters)" was being read
>   by `computed_sentences` as the start of an HTML tag that ran **11,100 characters** to the next ">"
>   - from Data quality safeguards to Factor-exposure diagnostics - so every computed sentence in that
>   stretch was invisible to the register. Fixed in the test, not by the cut: a markdown tag now ends at
>   its line (`_TAG_MD`), and table rows are dropped *before* the sentence split (one cell, "Momentum
>   regime rule: a cut ...", split at its colon and half of it surfaced). Run on the old generator, the
>   hardened sweep finds exactly the two hidden sentences: the value-trap thresholds (verdict
>   `claim:overview.trap_rules`, whose test already reads both figures) and the workbook's liquidity bar,
>   which **nothing had read back** - now `test_the_liquidity_filter_on_the_page_is_the_one_the_workbook_portfolio_applies`
>   checks the figure against `config.yaml` and `portfolio_constructor._apply_filters` (at, above, below
>   and missing), and the 63-day window against the fetch.
> - Yesterday's Next 2: `gh run list --workflow loop-watchdog.yml` shows the 2026-12-12 run at 02:02 UTC,
>   success - the retrospective's move from 23:00 UTC took effect.
> 
> ...

---

If a run says **refused by its publish gates** or **held back by its gates**, that is the safety
gates working: the live dashboard was left untouched rather than published with bad data.
`logs/` has the detail, and `ROLLBACK.md` covers undoing anything.

<!-- run-status {"date":"2026-12-11","published":true,"v":1} -->
