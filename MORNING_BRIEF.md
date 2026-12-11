# Morning Brief - Friday 11 December 2026, 02:06

Written automatically after each run. Newest state only - the full
history is in `NIGHTLY_LOG.md`.

## At a glance

| | |
|---|---|
| Data run (2 AM) | **completed** - last ran today |
| Code session (latest) | **failed** - last ran today |
| Dashboard data from | 2026-12-11 01:35 |
| Stocks scored | 498 |
| With a price | 498/498 |
| With an analyst target | 496/498 |
| Top 5 | HST, APA, MPC, EG, EXPE |
| Ranking's lean on growth | -0.001 (within the review's +-0.05 band; 2026-10-13 read -0.009) |
| Shipped to readers | 27 commit(s) changed what a reader sees, 1 methodology change(s), in the last 7 days |
| Evidence for weight changes | 6 of 8 needed at the 1m horizon (67 rows, but overlapping windows are not independent; 177 rows across all horizons), newest 1m run date 2026-11-10 (31 days ago, bound 40) |
| Context signals | up to 2 effective observations of 8 needed. Not enough for a t-statistic yet. |
| Inputs vs SEC filings | total assets 458/458 within 0.5%; operating cash flow 444/445 within 0.5%; net income 432/456 within 0.5%; market value 449/486 within 5%; 28 scored a quarter behind a filing over 30 days old; 2 with no filing in the cache for 165 days; filings cached 0 days ago |
| Top 25, worth a look | HST (#1: net income 1.29x after-tax operating income); EXPE (#5: equity 6.2% of assets); PSX (#8: net income 1.28x after-tax operating income); BBY (#9: a period behind its filings); CF (#11: net income 15% off the filing); NTAP (#12: a period behind its filings); TPR (#13: equity 5.2% of assets); DXCM (#16: operating cash flow 36% off the filing) |
| Data run timing | **24 min** total; slowest `fetch.tickers` 649 s, `fetch.sec_roe_history` 245 s, `fetch.retry` 143 s; **47 tickers rate-limited** |
| Code-session login | 2026-12-30 20:32 (19 days) |
| Context coverage | options usable 457/498 (41 quotes-closed) - insider from SEC 498/498 - earnings variability 439 |

## Coming up

Dates the project has committed to. A past-due line stays until the session that
does it deletes it from `COMING_UP` in `scripts/write_brief.py`.

- 2026-12-14 (in 3 days) - If the 02:00 run is still refused because Yahoo serves no "Total Revenue", the owner's choice falls due: publish without the four revenue inputs, or keep waiting (OWNER_FOCUS.md 2026-12-08 item). If the series came back, close that item instead. `research/2026-12-08-yahoo-stopped-returning-total-revenue.md`
- 2026-12-15 (in 4 days) - Decide the year-to-date-column proposal (score a stock on the filed twelve months when its operating cash flow provably counts part of a year twice): re-run `research/measurements/2026-11-17-ytd-signature-history.py`; section 7's four conditions were written before any further page was read. Its status line reads WAITING, not OPEN, until then. `research/2026-11-17-ytd-in-a-quarterly-column.md`
- 2026-12-15 (in 4 days) - Re-run the filing cross-check's range table over the runs from 2026-11-18 (`research/measurements/2026-11-17-filing-crosscheck-range.py`); promote total assets, equity and operating cash flow to a gate at 25 only if each stayed <= 5 on every one. The 2026-11-16 re-run was NOT met (operating cash flow 10; section 6). Read section 7 first: the check cannot see 20 companies whose filings the SEC's record stopped carrying, and the rule is unchanged by that. `research/2026-10-14-yahoo-vs-sec.md`

## Things that needed attention

- Network not ready (attempt 1/10). Waiting 30s...
- Network not ready (attempt 2/10). Waiting 30s...
- Network not ready (attempt 3/10). Waiting 30s...
- Network not ready (attempt 4/10). Waiting 30s...
- Repo is held by data loop (PID 7344). Waiting up to 60 min - running both loops at once corrupts git's index.

## What changed in the repo

- `eb04fd4 data: screener run 2026-12-11 - 498 scored, top: HST APA MPC EG EXPE`
- `f459744 NIGHTLY_LOG 2026-12-10 (owner-run, near midnight): after the merge`
- `6165679 NIGHTLY_LOG 2026-12-10 (owner-run, near midnight): ship gates`
- `46516ed The Methodology's long paragraphs open from their bold leads (plan phase 2)`
- `1f27bad NIGHTLY_LOG 2026-12-10 (owner-run, late night): after the merge`
- `28027cd NIGHTLY_LOG 2026-12-10 (owner-run, late night): ship gates`
- `5abbfc1 The Methodology folds at every width; each category is its own heading (plan phase 1)`
- `10c6351 NIGHTLY_LOG 2026-12-10 (owner-run, night): the merge's commit and the marker's time`
- `75ee5e6 NIGHTLY_LOG 2026-12-10 (owner-run, night): ship gates`
- `35117e8 Plan: the Methodology in fewer words (owner queue item 5), with its measurement`
- `5eef664 NIGHTLY_LOG 2026-12-10 (owner-run, late evening): after the merge`
- `407bac1 NIGHTLY_LOG 2026-12-10 (owner-run, late evening): ship gates`
- `885ddd7 The summary's word budget moves to the module the publish gate runs`
- `4411ad2 Fewer words, item 4: the tested page and the lab fold at every width; the Methodology's opening summary trimmed`
- `24de2ed NIGHTLY_LOG 2026-12-10 (owner-run, evening): the marker's time corrected`

## The session's own account

> 2026-12-10 (owner-run, near midnight) - the Methodology's long paragraphs open from their leads (plan phase 2)
> 
> **Health (rule 8, all five):** last code session ran? yes - `logs/nightly-2026-12-10_130001-midday.log` (completed). Data loop published? yes - `logs/datarun-2026-12-10_180001.log` (completed; HEALTH: PASS). Evidence base at `1m`: 6 of 8 needed at the 1m horizon (66 rows, but overlapping windows are not independent; 174 rows across all horizons), newest 1m run date 2026-11-06 (34 days ago, bound 40). Priority 0: `allow_auto_apply` **false**. Top open roadmap item: **0.13, The Factor Lab** (age **59 days**; a standing programme, last advanced **6 days** ago per `plan/factor-lab.md` (bound 21)); also open: 0.14 57d. Shipped to readers: 27 commit(s) changed what a reader sees, 1 methodology change(s), in the last 7 days.
> 
> Owner-run, from 22:47 CST, `logs/.owner-session` held and removed at the end. The owner's "Yes, build
> phase 2" to `plan/methodology-fewer-words.md`. Presentation only.
> 
> ### Did
> - **Inside an opened section, 21 long paragraphs are their bold lead and open from it**; 4,137 words
>   sit behind them. Six keep their first sentence on screen, where that sentence is the page's verdict
>   on a textbook claim cited just above it ("The value premium of the textbooks is mostly a
>   small-company result.").
> - **Two named lists in the generator**, not a word count: `METHOD_FOLD` and `METHOD_KEEP`. A paragraph
>   over 100 words on neither fails the suite, so the next one written has to be classified.
> - **Caveats stay whole**: "Known weakness", the Revisions note, every Rationale, everything in the
>   Overview and under Limitations (the script skips those two sections by name as well).
> - **Defensibility's six sub-headings open like the categories** (`METHOD_SUBHEADS`).
> - "Open all sections" opens every paragraph; print shows all; a lead opens by pointer or keyboard.
> - **No text changed**; payload byte-identical (`scripts/rebuild_page.py`).
> - **Measured, words on screen in an opened part (the same at 1440px and 375px):**
> 
>   | | before | after |
>   |---|---|---|
>   | "The 8 factor categories", before a category is opened | 260 | **70** |
>   | Quality | 1,101 | **530** |
>   | Growth | 804 | **253** |
>   | Investment | 795 | **165** |
>   | Valuation | 663 | **314** |
>   | Momentum | 652 | **447** |
>   | Risk | 514 | **222** |
>   | Defensibility and transparency | 1,000 | **29** and six headings |
>   | How the score is calculated | 1,616 | **1,033** |
>   | Data quality safeguards | 1,042 | **668** |
> 
>   As it opens the Methodology is unchanged: 950 words, 3,463px at 1440px; 904 words, 4,871px at
>   375px. Looked at both widths: Quality closed and with a paragraph opened, Defensibility, Data
>   quality safeguards. No sideways overflow, no page errors.
> 
> ### Tests
> - `tests/test_overview_reading_order.py` +4 (in the 02:00 publish gate, since they read the
>   document): every long paragraph is on a list; no entry is stale; the sentence a fold keeps is the
>   paragraph's first and only one; a caveat is never behind a lead. Each was run against a wrong list
>   and failed.
> - `tests/test_phone_pass.py` +1 at two widths: one folded paragraph per rule, what stays on screen,
>   budgets for six categories, pointer and keyboard, Open all, print, a 40px tap target on a phone,
> ...

---

If a run says **refused by its publish gates** or **held back by its gates**, that is the safety
gates working: the live dashboard was left untouched rather than published with bad data.
`logs/` has the detail, and `ROLLBACK.md` covers undoing anything.

<!-- run-status {"date":"2026-12-11","published":true,"v":1} -->
