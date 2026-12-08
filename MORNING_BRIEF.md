# Morning Brief - Tuesday 08 December 2026, 02:20

Written automatically after each run. Newest state only - the full
history is in `NIGHTLY_LOG.md`.

## At a glance

| | |
|---|---|
| Data run (2 AM) | **refused by its publish gates (health check)** - last ran today |
| Code session (latest) | **completed** - last ran today |
| Dashboard data from | 2026-12-07 02:00 |
| Stocks scored | 499 |
| With a price | 499/499 |
| With an analyst target | 497/499 |
| Top 5 | EXPE, HST, VLO, APA, EG |
| Ranking's lean on growth | -0.013 (within the review's +-0.05 band; 2026-10-13 read -0.009) |
| Shipped to readers | 12 commit(s) changed what a reader sees, 0 methodology change(s), in the last 7 days |
| Evidence for weight changes | 6 of 8 needed at the 1m horizon (64 rows, but overlapping windows are not independent; 165 rows across all horizons), newest 1m run date 2026-11-04 (34 days ago, bound 40) |
| Context signals | up to 1 effective observations of 8 needed. Not enough for a t-statistic yet. |
| Inputs vs SEC filings | total assets 456/456 within 0.5%; operating cash flow 442/443 within 0.5%; net income 430/454 within 0.5%; market value 448/483 within 5%; 26 scored a quarter behind a filing over 30 days old; 3 with no filing in the cache for 165 days; filings cached 4 days ago |
| Top 25, worth a look | HST (#1: net income 1.29x after-tax operating income); EXPE (#3: equity 6.2% of assets); PSX (#8: net income 1.28x after-tax operating income); DXCM (#10: operating cash flow 36% off the filing); NTAP (#11: a period behind its filings); TPR (#12: equity 5.2% of assets); BBY (#13: a period behind its filings); CF (#17: net income 15% off the filing); ES (#18: a period behind its filings) |
| Data run timing | **20 min** total; slowest `fetch.tickers` 561 s, `snapshot` 299 s, `context.sec_insider` 174 s; 0 tickers rate-limited |
| Code-session login | 2026-12-30 20:32 (22 days) |
| Context coverage | options usable 422/499 (77 quotes-closed) - insider from SEC 499/499 - earnings variability 438 |

## Waiting for a decision

A session researched these, proposed a change and left it for review. The next
session decides and records why; you can also answer in `OWNER_FOCUS.md`.

- **carry the first registrant number a membership revision gives a ticker back to the earlier months it was continuously a member, in `backtest_v2.build_month`, as part of the next rebuild of the...** - open today - `research/2026-12-08-registrant-before-the-cik-column.md`

## Coming up

Dates the project has committed to. A past-due line stays until the session that
does it deletes it from `COMING_UP` in `scripts/write_brief.py`.

- 2026-12-15 (in 7 days) - Decide the year-to-date-column proposal (score a stock on the filed twelve months when its operating cash flow provably counts part of a year twice): re-run `research/measurements/2026-11-17-ytd-signature-history.py`; section 7's four conditions were written before any further page was read. Its status line reads WAITING, not OPEN, until then. `research/2026-11-17-ytd-in-a-quarterly-column.md`
- 2026-12-15 (in 7 days) - Re-run the filing cross-check's range table over the runs from 2026-11-18 (`research/measurements/2026-11-17-filing-crosscheck-range.py`); promote total assets, equity and operating cash flow to a gate at 25 only if each stayed <= 5 on every one. The 2026-11-16 re-run was NOT met (operating cash flow 10; section 6). Read section 7 first: the check cannot see 20 companies whose filings the SEC's record stopped carrying, and the rule is unchanged by that. `research/2026-10-14-yahoo-vs-sec.md`

## Things that needed attention

- Run is DEGRADED. Refusing to publish.
- Run discarded by health check - the live dashboard is unchanged.
- GATE 5 note: ENGINE CHANGED since run d6b47dd892a7 was scored (run_screener.py): this rehearsal shows the new page code on that run's old scores, so the next 02:00 run is the first to put the new scores before the claims gate. A page branch keyed on a new payload field needs a test that sets the field in the browser (prompts/nightly.md, section 4).

## What changed in the repo

- `40eb94e Tested page, second pass: the interval plots' label column and the small print's measure`
- `105850e NIGHTLY_LOG 2026-12-08: gate 5's ENGINE CHANGED note belongs to main, said so`
- `05685c4 NIGHTLY_LOG 2026-12-08 (owner-run, night): gate 5 result`
- `96a54b6 Tested page: the alternatives chart laid out properly; the pre-2014 registrant rule measured and proposed`
- `7619a39 brief: code session 2026-12-07-midday`
- `ead3afa NIGHTLY_LOG 2026-12-07 (13:00): Quality proposal accepted and built`
- `b1272be Quality's evidence stated at the strength its sources support (second reader ACCEPTS note 9.1)`
- `15232d4 brief: code session 2026-12-07`
- `f71a5d1 NIGHTLY_LOG 2026-12-07: gate results`
- `c9e4bc0 Question 5 answered: record the drop-leverage observation; plan, CLAUDE.md and the nightly prompt say so`
- `673b189 Regenerate the overview and page: 28 alternative weightings (summary.json)`
- `01877d8 Research engine: drop-leverage run; every row rerun after the registration (no other figure moved; 28 alternatives, 0 better, 0 worse)`
- `3a192d3 wip: NIGHTLY_LOG 2026-12-07 entry (research: what is Quality for?)`
- `252ac4f Register drop-leverage before its first run (research/2026-12-07-what-is-quality-for.md section 9.2)`
- `5f0a011 Research: what is Quality for? (plan/factor-lab.md question 5)`

## The session's own account

> 2026-12-08 (owner-run, night) - "keep making improvements tonight before the next session" and, mid-session, "please do visual improvements as well ... the words are not centered or something, doesnt look professional" (the alternatives chart on the tested page). The chart's layout fixed in the generator; the rule that removes the CB/JCI mislabel measured and proposed, not built
> 
> **Health (rule 8, all five):** last code session ran? yes - `logs/nightly-2026-12-07_130001-midday.log` (completed). Data loop published? yes - `logs/datarun-2026-12-07_020001.log` (completed; HEALTH: PASS). Evidence base at `1m`: 6 of 8 needed at the 1m horizon (64 rows, but overlapping windows are not independent; 165 rows across all horizons), newest 1m run date 2026-11-04 (34 days ago, bound 40). Priority 0: `allow_auto_apply` **false**. Top open roadmap item: **0.13, The Factor Lab** (age **57 days**; a standing programme, last advanced **4 days** ago per `plan/factor-lab.md` (bound 21)); also open: 0.14 55d. Shipped to readers: 10 commit(s) changed what a reader sees, 0 methodology change(s), in the last 7 days.
> 
> Owner-run, 00:43 to about 02:40 CST, with `logs/.owner-session` held throughout and removed at the
> end. Everything was merged and the tree clean on `main` before the 02:00 data run.
> 
> ### Did
> 
> **1. The alternatives chart on `research.html` ("Each alternative against the current weighting,
> 2012-2019") - the owner's screenshot.** Looked at the page at 1440, 760 and 375 px before touching
> it. Three things were wrong, each measured:
> 
> - **8 of the 28 row labels wrapped to two lines** in a 225 px column, so rows were 28 or 49 px tall
>   and the plot looked ragged. The longest label needs 288 px.
> - **The value and its t-statistic were set as one right-aligned string**, so the values did not line
>   up under each other ("0.000 t 0.0" is shorter than "+0.031 t +2.2").
> - **The page's text blocks ended at five different right edges** (830, 895, 915, 934 and 991 px at
>   1440) because each was capped in `ch`, which scales with the block's own font size. The chart's
>   13 px caption was 558 px wide under an 896 px heading and card - the "not centered" look.
> 
> Changed, in `research_page.py`'s stylesheet only: the label column is 20.5em (308 px), every label
> on one line, every row 30 px; the t-statistic sits in its own fixed-width, right-aligned box so both
> figures form columns; one prose measure for the whole page (`--measure: 42.5rem`, 680 px) so every
> paragraph, list and caption ends at 952 px and every figure at 1168 px - two edges where there were
> six. Below 860 px the label stacks above its track (it was 600 px; a 308 px label column leaves the
> plot too narrow between the two), with the label 3 px above its own track and 14 px between rows.
> 
> **What I saw after:** at 1440 the chart is 936 px tall (was 1,041), labels, plot and both number
> columns each on a clean vertical line. At 375 the open section's chart is 1,690 px (was 1,757) and
> reads as label / plot / value rows with no wrapping. **Heights at 375 px:** the page as it loads
> (sections folded) 3,516 px before and after; with this section open 6,486 before, 6,420 after.
> **Every number and sentence is identical:** the regenerated `research.html` equals the old one byte
> for byte outside its `<style>` block (checked by stripping the block from both), and the markup the
> tests pin (`tests/test_research_page.py` line 795) is untouched.
> 
> **A second pass, same page, merged separately (tag `good/2026-12-08-owner-research-page-2`).**
> Reading the rest of the page after the first merge: the two interval plots' label column was
> 180 px, so "given today's filings for every past month; its lead over the real one" stood on
> three lines beside a one-line row (now 225 px, two lines), and the stop-loss section's small
> print ran the full 896 px at 12 px type, about 170 characters a line (now on the shared 680 px
> measure). Stylesheet only again; the page is byte-identical outside `<style>`; 1440 px page
> height 9,114 -> 9,132, 375 px unchanged at 3,516. Its gates: see the end of this entry.
> 
> **2. The rule behind "the mislabelled CB and JCI rows ride with the next rebuild" - measured,
> ...

---

If a run says **refused by its publish gates** or **held back by its gates**, that is the safety
gates working: the live dashboard was left untouched rather than published with bad data.
`logs/` has the detail, and `ROLLBACK.md` covers undoing anything.

