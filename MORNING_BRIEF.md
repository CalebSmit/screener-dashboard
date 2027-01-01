# Morning Brief - Friday 01 January 2027, 02:26

Written automatically after each run. Newest state only - the full
history is in `NIGHTLY_LOG.md`.

## At a glance

| | |
|---|---|
| Data run (2 AM) | **refused by its publish gates (published-claims check failed)** - last ran today |
| Code session (latest) | **completed** - last ran today |
| Dashboard data from | 2026-12-31 02:00 |
| Stocks scored | 498 |
| With a price | 498/498 |
| With an analyst target | 496/498 |
| Top 5 | HST, APA, EG, BBY, MU |
| Ranking's lean on growth | -0.042 (within the review's +-0.05 band; 2026-10-13 read -0.009) |
| Shipped to readers | 7 commit(s) changed what a reader sees, 5 methodology change(s), in the last 7 days |
| Evidence for weight changes | 7 of 8 needed at the 1m horizon (79 rows, but overlapping windows are not independent; 215 rows across all horizons), newest 1m run date 2026-11-30 (32 days ago, bound 40) |
| Context signals | up to 2 effective observations of 8 needed. Not enough for a t-statistic yet. |
| Inputs vs SEC filings | total assets 463/463 within 0.5%; operating cash flow 448/451 within 0.5%; net income 436/462 within 0.5%; market value 448/486 within 5%; 45 scored a quarter behind a filing over 30 days old; 1 with no filing in the cache for 165 days; filings cached 3 days ago |
| Revenue source | **SEC filings** - Yahoo served none for 503 of 503; **17** read a fiscal year behind their newest 10-K, because Yahoo's annual statement has not added it (A, ADI, AMAT, AVGO, BDX, CIEN and 11 more); 1 with no 10-K for Yahoo's year, fiscal-year revenue empty (CLX) |
| Top 25, worth a look | HST (#1: net income 1.29x after-tax operating income); BBY (#4: a period behind its filings); CF (#5: net income 15% off the filing); DXCM (#6: operating cash flow 36% off the filing); MU (#8: revenue 27% off the filing, a period behind its filings); EXPE (#10: equity 6.2% of assets); PSX (#12: net income 1.28x after-tax operating income); ES (#16: a period behind its filings); NTAP (#24: a period behind its filings) |
| Data run timing | **23 min** total; slowest `fetch.tickers` 666 s, `context.options_pass` 178 s, `fetch.retry` 114 s; **36 tickers rate-limited** |
| Code-session login | 2027-01-27 18:43 (26 days) |
| Context coverage | options usable 415/498 (83 quotes-closed) - insider from SEC 498/498 - earnings variability 439 |

## Things that needed attention

- The regenerated artifacts contradict claims this project asserts about them.
- Refusing to publish. The live site keeps the last good version.
- Run discarded: published-claims check failed - fix the generator, not the file.
- Could not read .claude.json to verify trust: Cannot convert the JSON string because a dictionary that was converted from the string contains the duplicated keys 'c:/dev/snowboardpro' and 'C:/dev/snowboardpro'.

## What changed in the repo

- `99ade47 second opinion: the records - merged and live, milestone 10 built up to the registry, the Test 1 sample counted against the published cutoff`
- `13e9182 second opinion M10, fourth part: the registry builder and the test that holds a registry to the code; the pinned models' published cutoffs, copied from their pages`
- `87f9bd5 second opinion M10, third part: the Test 1 runner - as-of reads written once, the debate sample first, the night's last stage, switched off`
- `eed9fc0 second opinion M10, second part: the gate report, the knowledge probe's rules, the plain-only read and the plain x3 arm`
- `be4108a second opinion: the records - the owner's word to publish, the freeze, the first scheduled night, what waits on the merge`
- `493bccb second opinion M10, first part: the evaluation's statistics - incremental rank IC, cohorts, the hide rule, samples, entry days, controls, Q_code, the placebo, the fundamentals index`
- `a37dea5 second opinion: the view switched on at the owner's word, the prompts frozen as v1 with the audited rubric`
- `7d06faf second opinion M9: the records - the view in the inventory, what was decided, what waits on the owner`
- `3e355b8 second opinion M9: the view on desktop and phone - the button, list, cards and sheet section behind PUBLISH_VIEW, the payload's own sentences, eight claims, a local preview, the rubric audit record`
- `de13d4f brief: code session 2026-12-31-midday`
- `2a497f6 log: 2026-12-31 (13:00) - Sharpe/Sortino equations built, measured, reverted (no row at weight 0); premise corrected`
- `391a4fe Sharpe/Sortino are not owed an equation: at weight 0 the page gives them no row (CLAUDE.md 0.10, lineage wording, history_end claim corrected)`
- `c099adf revert the Sharpe/Sortino terms' measurement scripts with the engine change: the page gives weight-0 metrics no row, so the line would never be seen`
- `e83d019 Revert "wip: Sharpe and Sortino rows show the engine's own division (terms published via ENGINE_KEYS, scoring_schema 18)"`
- `303f08d wip: Sharpe/Sortino terms measured - 500/500 Sharpe offline on the 12-31 run, 12/12 both live; claims caveat no longer counts`

## The session's own account

> 2027-01-01 (owner-run, 00:30 on) - The second opinion: merged to `main` and live; milestone 10 built up to the registry, nothing run live
> 
> **Health (rule 8, all five):** last code session ran? the 2026-12-31 13:00 session's brief is the newest commit on `main` before the merge. Data loop published? the 2026-12-31 run's page was on `main`; tonight's 02:00 run is the first with the merged code. Evidence base at `1m`: 78 rows, newest run date 2026-11-27 (35 days ago, bound 40), 6 effective of 8 needed. Priority 0: `allow_auto_apply` **false**. Top open roadmap item: **0.13, The Factor Lab** (age **81 days**; last advanced **14 days** ago, bound 21); also open: 0.14 79d. Shipped to readers: the AI read's button, view and sheet section, today.
> 
> ### What happened
> - **Merged and pushed** (`043610c`) on the owner's word. Full suite on the merged tree 5,562 passed / 15 skipped / 0 failed; gates 2, 3 and 5 passed. The live page carried the button two minutes later, with the placeholder file until a data run writes the reads.
> - **The night's data folder copied to the main checkout** (63 MB), so the 02:00 run can publish the nine reads.
> - **Milestone 10, built and tested with fakes:** the gate report, the knowledge probe's rules, the plain-only read and the plain x3 arm, the Test 1 runner (as-of packs, each read written once, the night's last stage, off), the registry builder. Suite 5,574 passed / 15 skipped before the registry builder's commit.
> - **Counted the Test 1 sample** from SEC's filing lists (511 companies, no refusal): 899 eligible 10-Qs from 2026-07-01, 458 from 09-01, 438 from 10-01.
> - **Read the pinned models' published cutoffs** from their pages: June 2026, all three.
> 
> ### Spec against repo
> - The spec assumes the knowledge boundary sits before the July window. The published cutoff is June 2026, which by the spec's own rule starts the window on 2026-10-01 if the probe confirms it - 438 filings, under the 450 the rule needs.
> - The spec's "about 1,000 filings" is 899.
> - The price cache begins 2026-02-20; the probe asks about months back to 2024-12.
> - The docs connector refused the cutoff lookup; the pages were read through the web fetcher.
> 
> ### Set aside
> - **Re-registering the night's task from the main checkout:** the main checkout has the new script only after the 02:00 run pulls. Next scheduled night is Sunday 21:15; it must be done before then.
> - **The knowledge probe, the memorization check, the registry file and every Test 1 read:** not run. The sample-size question goes to the owner first.
> - **Milestone 10's read-out code** (controls from snapshots, returns, the fundamentals outcome from the facts file), the evaluation queue (Test 2) and the top-25 record (Test 3): not built.
> - **Filter-row wrap between about 761 and 1,300 px:** unchanged.
> - **Milestones 11-12** and track I: not started.
> 
> ### Next
> Confirm the 02:00 run published the reads and re-register the task from the main checkout. Then the owner's answer on the Test 1 window, the probe, and the read-out code.

---

If a run says **refused by its publish gates** or **held back by its gates**, that is the safety
gates working: the live dashboard was left untouched rather than published with bad data.
`logs/` has the detail, and `ROLLBACK.md` covers undoing anything.

<!-- run-status {"date":"2027-01-01","kind":"page_checks","published":false,"v":1} -->
