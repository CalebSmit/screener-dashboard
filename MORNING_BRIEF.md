# Morning Brief - Thursday 17 December 2026, 13:40

Written automatically after each run. Newest state only - the full
history is in `NIGHTLY_LOG.md`.

## At a glance

| | |
|---|---|
| Data run (2 AM) | **completed** - last ran today |
| Code session (latest) | **completed** - last ran today |
| Dashboard data from | 2026-12-17 02:00 |
| Stocks scored | 498 |
| With a price | 498/498 |
| With an analyst target | 496/498 |
| Top 5 | HST, APA, EG, EXPE, CF |
| Ranking's lean on growth | -0.032 (within the review's +-0.05 band; 2026-10-13 read -0.009) |
| Shipped to readers | 26 commit(s) changed what a reader sees, 0 methodology change(s), in the last 7 days |
| Evidence for weight changes | 6 of 8 needed at the 1m horizon (69 rows, but overlapping windows are not independent; 185 rows across all horizons), newest 1m run date 2026-11-16 (31 days ago, bound 40) |
| Context signals | up to 2 effective observations of 8 needed. Not enough for a t-statistic yet. |
| Inputs vs SEC filings | total assets 458/458 within 0.5%; operating cash flow 444/445 within 0.5%; net income 432/456 within 0.5%; market value 449/486 within 5%; 28 scored a quarter behind a filing over 30 days old; 2 with no filing in the cache for 165 days; filings cached 6 days ago |
| Top 25, worth a look | HST (#1: net income 1.29x after-tax operating income); EXPE (#4: equity 6.2% of assets); CF (#5: net income 15% off the filing); BBY (#6: a period behind its filings); DXCM (#11: operating cash flow 36% off the filing); PSX (#12: net income 1.28x after-tax operating income); NTAP (#13: a period behind its filings); TPR (#18: equity 5.2% of assets); ES (#19: a period behind its filings) |
| Data run timing | **22 min** total; slowest `fetch.tickers` 635 s, `fetch.retry` 146 s, `snapshot` 132 s; **44 tickers rate-limited** |
| Code-session login | 2026-12-30 20:32 (13 days) |
| Context coverage | options usable 460/498 (38 quotes-closed) - insider from SEC 498/498 - earnings variability 439 |

## Coming up

Dates the project has committed to. A past-due line stays until the session that
does it deletes it from `COMING_UP` in `scripts/write_brief.py`.

- 2026-12-28 (in 11 days) - The ATM implied volatility's and the put skew's first one-month reading under our own construction (published 2026-11-26): the record counts own_mid readings only, from the 2026-11-27 log; the source's readings are excluded, not spliced. Also re-run `research/measurements/2026-11-26-own-iv-coverage-universe.py` and say whether ours still covers about 418 ATM IVs and 327 skews. `METHODOLOGY_CHANGELOG.md`

## Things that needed attention

- Could not read .claude.json to verify trust: Cannot convert the JSON string because a dictionary that was converted from the string contains the duplicated keys 'c:/dev/snowboardpro' and 'C:/dev/snowboardpro'.
- GATE 5 note: ENGINE CHANGED since run f6119fddb924 was scored (run_screener.py): this rehearsal shows the new page code on that run's old scores, so the next 02:00 run is the first to put the new scores before the claims gate. A page branch keyed on a new payload field needs a test that sets the field in the browser (prompts/nightly.md, section 4).

## What changed in the repo

- `519016e log: 2026-12-17 13:00 - fewer-words phase 3 step 5, phase 3 finished; plan, inventory, owner focus`
- `6a43eb6 If you run the code: each command under its own comment line (wrapped badly at 375px); on-screen measurement`
- `921d4ba Methodology phase 3 step 5: the Excel and command-line sections under one heading, 'If you run the code'`
- `5c08565 brief: code session 2026-12-17`
- `55897a4 Restore the bank section's 'never called' sentence a registered claim holds; figures recounted`
- `95b815e log: 2026-12-17 06:00 - fewer-words step 4, a false Design decisions line fixed`
- `e5cd3b2 Design decisions no longer calls Valuation and Quality 'the two most robust factors'`
- `597a412 Methodology phase 3 step 4: Bank-specific scoring, Defensibility, Design decisions in fewer words`
- `8e5bb67 brief: data run 2026-12-17`
- `269eb27 data: screener run 2026-12-17 - 498 scored, top: HST APA EG EXPE CF`
- `37f1d90 brief: code session 2026-12-16-midday`
- `f718e7f log: 2026-12-16 13:00 - commodity links on each company's current 10-K, second-read`
- `5ab5c15 note: the 10-K re-check's date, which the brief's entry names`
- `5790479 industry view: queue item 0 done - plan, owner item, note's page measurements; brief reminds of the 2027 10-K re-check`
- `976fa50 note: commodity ties section 16 - every filing link on the current 10-K, second reader's record`

## The session's own account

> 2026-12-17 (13:00, midday) - QUEUE: "fewer words" phase 3 step 5, the 06:00 entry's Next 2 - phase 3 finished
> 
> **Health (rule 8, all five):** last code session ran? yes - `logs/nightly-2026-12-17_060001.log` (completed). Data loop published? yes - `logs/datarun-2026-12-17_020002.log` (completed; HEALTH: PASS). Evidence base at `1m`: 6 of 8 needed at the 1m horizon (69 rows, but overlapping windows are not independent; 185 rows across all horizons), newest 1m run date 2026-11-16 (31 days ago, bound 40). Priority 0: `allow_auto_apply` **false**. Top open roadmap item: **0.13, The Factor Lab** (age **66 days**; a standing programme, last advanced **22 days** ago per `plan/factor-lab.md` (bound 21) - **past its 21-day bound**); also open: 0.14 64d. Shipped to readers: 26 commit(s) changed what a reader sees, 0 methodology change(s), in the last 7 days.
> (Health line run again at the end names `origin/nightly/2026-12-17` as held back: that is this session's own pushed branch, waiting for the runner's gates - not refused work.)
> **Tests:** before 4911 passed / 1 skipped (GREEN, 332 s); after 4912 passed / 1 skipped (+1: the new section's
> budget). Dry run exit 0 before and after; rehearsal (gate 5) PASSED; payload byte-identical (`rebuild_page.py`).
> **Owner queue / rotation:** a second session; carried on from the 06:00 entry's Next 2 (Next 1 is Friday's lab).
> Stash list empty; no open proposals; no owner session. The lab is past its 21-day bound by one day: its day is
> tomorrow (Friday 2026-12-18, not a retrospective), so a Thursday session has not deferred it - the 06:00 entry
> counted the streak at 1, and this session does not add to it under the 2026-11-17 standing-programme rule.
> 
> ### Did
> - **"Fewer words" phase 3 step 5 (`plan/methodology-fewer-words.md`) - DONE, and with it phase 3.** Pins
>   measured before any cut (`research/measurements/2026-12-17-step5-pins.py`: 917 words in the five sections,
>   175 pinned), then each pinned phrase read with its test (`overview.workbook_sheets`,
>   `overview.factor_correlation`, the liquidity-bar test). Portfolio construction, Outputs, Factor-exposure
>   diagnostics, Reproducibility and Running it yourself are one closing section, **"If you run the code"**,
>   whose five sub-headings open (`METHOD_SUBHEADS`). Words in the document **917 -> 639**; Methodology
>   15,288 -> 15,010. On screen (`research/measurements/2026-12-17-step5-on-screen.py`, committed page vs
>   rebuilt): the section opens to 34 words and five headings; everything opened **872 -> 614 words,
>   3,089 -> 1,933px at 1440 and 4,916 -> 3,187px at 375**; scrollWidth 1440 / 375. Looked at both widths:
>   at 1440 a clean list of five headings under the contents rail's new last entry; at 375 the command block's
>   inline comments wrapped mid-command, so each comment now sits on its own line (as the old block had).
>   What went: the sheet descriptions that retold Defensibility (each now points to it), run artifacts said
>   twice, the sheet count said twice, the regression's separate code block. Budget 650 in
>   `METHOD_SECTION_BUDGETS`.
> - **An overclaim fixed on the way:** the factor-exposure regression's alpha was "returns not explained by
>   any known factor (genuine stock selection skill)". On a page whose framing is a teaching tool with no
>   return claim (0.15, `research/2026-11-19-what-the-ranking-is-for.md`), and with no regression ever run on
>   a window long enough to tell skill from luck, that parenthesis says what the regression cannot. It is now
>   "the return those six do not explain".
> - `plan/dashboard-inventory.md` (the Methodology's section list, `METHOD_SUBHEADS`), the plan's Progress and
>   `OWNER_FOCUS.md` updated. The fewer-words item stays open only for phase 4, which is the owner's choice.
> 
> ### Evidence / research
> - None new: a text edit justified by the owner's 2026-12-09 direction and the plan; the alpha wording rests on
>   the 0.15 decision.
> 
> ### Methodology changed
> - None. Methodology text only; no weight, metric or threshold.
> 
> ### Tried and rejected
> - Deleting the five sections: the plan forbids removing a section rather than folding it, and the workbook
>   sheets carry two registered claims.
> - Each workbook sheet as its own `###` heading under the new section: with `METHOD_SUBHEADS` every `h3` opens,
> ...

---

If a run says **refused by its publish gates** or **held back by its gates**, that is the safety
gates working: the live dashboard was left untouched rather than published with bad data.
`logs/` has the detail, and `ROLLBACK.md` covers undoing anything.

<!-- run-status {"date":"2026-12-17","published":true,"v":1} -->
