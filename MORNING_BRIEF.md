# Morning Brief - Friday 01 January 2027, 03:24

Written automatically after each run. Newest state only - the full
history is in `NIGHTLY_LOG.md`.

## At a glance

| | |
|---|---|
| Data run (2 AM) | **completed** - last ran today |
| Code session (latest) | **completed** - last ran today |
| Dashboard data from | 2027-01-01 02:57 |
| Stocks scored | 498 |
| With a price | 498/498 |
| With an analyst target | 496/498 |
| Top 5 | HST, APA, EG, BBY, CF |
| Ranking's lean on growth | -0.026 (within the review's +-0.05 band; 2026-10-13 read -0.009) |
| Shipped to readers | 7 commit(s) changed what a reader sees, 5 methodology change(s), in the last 7 days |
| Evidence for weight changes | 7 of 8 needed at the 1m horizon (80 rows, but overlapping windows are not independent; 218 rows across all horizons), newest 1m run date 2026-12-01 (31 days ago, bound 40) |
| Context signals | up to 2 effective observations of 8 needed. Not enough for a t-statistic yet. |
| Inputs vs SEC filings | total assets 463/463 within 0.5%; operating cash flow 448/451 within 0.5%; net income 436/462 within 0.5%; market value 448/486 within 5%; 45 scored a quarter behind a filing over 30 days old; 1 with no filing in the cache for 165 days; filings cached 3 days ago |
| Revenue source | **SEC filings** - Yahoo served none for 503 of 503; **17** read a fiscal year behind their newest 10-K, because Yahoo's annual statement has not added it (A, ADI, AMAT, AVGO, BDX, CIEN and 11 more); 1 with no 10-K for Yahoo's year, fiscal-year revenue empty (CLX) |
| Top 25, worth a look | HST (#1: net income 1.29x after-tax operating income); BBY (#4: a period behind its filings); CF (#5: net income 15% off the filing); DXCM (#6: operating cash flow 36% off the filing); MU (#8: revenue 27% off the filing, a period behind its filings); EXPE (#10: equity 6.2% of assets); PSX (#12: net income 1.28x after-tax operating income); ES (#16: a period behind its filings); NTAP (#24: a period behind its filings) |
| Data run timing | **21 min** total; slowest `fetch.tickers` 655 s, `context.options_pass` 178 s, `fetch.retry` 117 s; **38 tickers rate-limited** |
| Code-session login | 2027-01-27 18:43 (26 days) |
| Context coverage | options usable 408/498 - insider from SEC 498/498 - earnings variability 439 |

## Things that needed attention

- Could not read .claude.json to verify trust: Cannot convert the JSON string because a dictionary that was converted from the string contains the duplicated keys 'c:/dev/snowboardpro' and 'C:/dev/snowboardpro'.

## What changed in the repo

- `c148b6a data: screener run 2027-01-01 - 498 scored, top: HST APA EG BBY CF`
- `33f56ec tests: the priced-session tests follow the page's year rule - the first run of January names December's close with its year`
- `3504d50 brief: data run 2027-01-01`
- `5c9a984 second opinion: the records - registered, the probe and the memorization check, Test 1 waiting on the owner`
- `be0ef16 second opinion: the pre-registration - registry committed before any Test 1 read`
- `204c52f second opinion M10, sixth part: the memorization check and its command, the Test 1 sample command, the gate report reads a stored read's real shape`
- `ababf5a second opinion M10: the knowledge probe's result - price knowledge ends in late 2025 for all three pinned models, Test 1's window stays at 2026-07-01`
- `79d8dd5 second opinion M10, fifth part: the knowledge probe's runner and command - as-traded month-end closes, each month's results 8-K, one fresh call a question`
- `99ade47 second opinion: the records - merged and live, milestone 10 built up to the registry, the Test 1 sample counted against the published cutoff`
- `13e9182 second opinion M10, fourth part: the registry builder and the test that holds a registry to the code; the pinned models' published cutoffs, copied from their pages`
- `87f9bd5 second opinion M10, third part: the Test 1 runner - as-of reads written once, the debate sample first, the night's last stage, switched off`
- `eed9fc0 second opinion M10, second part: the gate report, the knowledge probe's rules, the plain-only read and the plain x3 arm`
- `be4108a second opinion: the records - the owner's word to publish, the freeze, the first scheduled night, what waits on the merge`
- `493bccb second opinion M10, first part: the evaluation's statistics - incremental rank IC, cohorts, the hide rule, samples, entry days, controls, Q_code, the placebo, the fundamentals index`
- `a37dea5 second opinion: the view switched on at the owner's word, the prompts frozen as v1 with the audited rubric`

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
> 
> ### Later the same session (01:30 on): the probe, the memorization check, the registry
> - **Knowledge probe run** (144 calls, none failed): the last month with a right price is 2024-12, 2025-12 and 2025-10 for the three pinned models. Test 1's window stays 2026-07-01; the 438-filing question above did not arise.
> - **Memorization check run** (60 calls): passed for all three; every value answered "unknown".
> - **Gate report** on the nine earlier reads: 35 of 86 points have no checkable falsifier; three gates not countable on reads that old.
> - **Registry committed** (`be0ef16`) with a test that holds it to the code. The sample list (899 filings, debate 300) is in the data folder.
> - **Test 1 left off**: about 400 calls a night at the spec's pace, which is the owner's to agree.
> - Suite 5,577 passed / 15 skipped / 0 failed.
> - **Set aside, added:** the read-out code, the evaluation queue (Test 2), the top-25 record (Test 3) - not built. The `eval/` folder must go with the data folder when the task moves to the main checkout.

---

If a run says **refused by its publish gates** or **held back by its gates**, that is the safety
gates working: the live dashboard was left untouched rather than published with bad data.
`logs/` has the detail, and `ROLLBACK.md` covers undoing anything.

<!-- run-status {"date":"2027-01-01","published":true,"v":1} -->
