# Morning Brief - Thursday 17 December 2026, 06:44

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
- `2d7caeb industry links: 36 links on each company's current 10-K, second-read; 17 sentences narrowed to the page`
- `6e1f78c wip: commodity links on a 2025 filing moved to each company's current 10-K (33 links, 21 filings); second reader pending`
- `a21c91e brief: code session 2026-12-16`
- `652c0c3 log: 2026-12-16 06:00 synthesis`

## The session's own account

> 2026-12-17 - BUILD. No methodology change was justified this week, so the owner queue: "fewer words" phase 3 step 4 (Methodology), and a false line found on the way
> 
> **Health (rule 8, all five):** last code session ran? yes - `logs/nightly-2026-12-16_130002-midday.log` (completed). Data loop published? yes - `logs/datarun-2026-12-17_020002.log` (completed; HEALTH: PASS). Evidence base at `1m`: 6 of 8 needed at the 1m horizon (69 rows, but overlapping windows are not independent; 185 rows across all horizons), newest 1m run date 2026-11-16 (31 days ago, bound 40). Priority 0: `allow_auto_apply` **false**. Top open roadmap item: **0.13, The Factor Lab** (age **66 days**; a standing programme, last advanced **22 days** ago per `plan/factor-lab.md` (bound 21) - **past its 21-day bound**); also open: 0.14 64d. Shipped to readers: 26 commit(s) changed what a reader sees, 0 methodology change(s), in the last 7 days.
> **Tests:** before 4907 passed / 1 skipped (my baseline, GREEN, 280 s); after 4911 passed / 1 skipped (+4: three
> section budgets, one overclaim test). Dry run exit 0; rehearsal (gate 5) PASSED; `index.html` 1,041,926 bytes;
> payload files identical to `origin/main` (`node --check` is refused by this session's tool guard - the runner runs it).
> **Owner queue / rotation:** Thursday's build. The week's research justified no change (Monday 12-14: score
> does not correct for commodity exposure; Wednesday 12-16: the share rule kept), so per the prompt I took the
> owner queue, not an invented build. Stash list empty; no open proposals; no owner session; nothing held back.
> **The lab is past its bound for the first time (22 days).** Its day is tomorrow, Friday 2026-12-18 (a lab Friday:
> the last retrospective was 2026-12-11, 7 days before, under the 13-day rule); this is the first session past the bound, so the streak is 1, and
> I did not take the lab today because Friday's session is the one built for it. If Friday does not ship an
> experiment, the next session must resolve it.
> 
> ### Did
> - **Next 2 of both 12-16 entries, confirmed on the live site** (compressed fetch, as a browser asks):
>   `dashboard_context.js` carries `ctx.vf` = ["earnings", "cash flow"] on APA and XOM, and TE's card says
>   "cable and contacts".
> - **"Fewer words" phase 3 step 4 (`plan/methodology-fewer-words.md`), DONE.** Pins measured before any cut
>   (`research/measurements/2026-12-17-step4-pins.py`; then every candidate phrase grepped in the tests).
>   Words (`_h2_block` count): **Bank-specific scoring 991 -> 924, Defensibility 1,026 -> 919, Design decisions
>   1,020 -> 922**; whole Methodology 15,560 -> 15,288. On screen, opened (Playwright,
>   `research/measurements/2026-12-17-step4-on-screen.py`, committed page vs rebuilt): Bank 761 -> 694 words,
>   **3,409 -> 3,115px at 375** (1,883 -> 1,761 at 1440); Design decisions 943 -> 845 words, **5,408 -> 4,888px
>   at 375** (2,280 -> 2,176 at 1440); scrollWidth 1440 / 375, no sideways scroll. Looked at the screenshots at
>   both widths: the table and the bank list read cleanly. What went: the pre-2026-10-09 bank-rule history and
>   the EPS flag's pre-2026-11-19 history (both in the changelog), page self-praise, and table "Why" cells that
>   retold Step 2 / Step 3 / Bank-specific scoring, which now name that section. Kept whole: the bank P/B-ROE
>   subsection, every registered claim, Limitation 2. Budgets added to `METHOD_SECTION_BUDGETS`. Text only;
>   `scripts/rebuild_page.py` reports the payload byte-identical.
> - **A false line fixed (page truth, not methodology).** Design decisions gave the 22% weights' reason as
>   "These are the two most robust factors in academic literature" and called Growth and Momentum "powerful but
>   noisier". The page's own Valuation section says the value premium among large companies is "mostly a
>   small-company result" (Israel & Moskowitz 2013, Asness et al. 2015), and Momentum's that it "holds up best
>   in the largest stocks". Same class as the low-volatility overclaim removed 2026-10-12. The cell now points
>   to each category's evidence section; a test keeps both phrases out and checks the three "each" pairs share
>   a weight. Weights untouched.
> - `OWNER_FOCUS.md` (fewer words item) and the plan's Progress updated.
> 
> ### Evidence / research
> - None new. The fix rests on the page's own sourced sections (`research/2026-10-12-value-and-momentum-among-large-companies.md`).
> 
> ### Methodology changed
> - None. Text of the Methodology only; no weight, metric or threshold.
> 
> ...

---

If a run says **refused by its publish gates** or **held back by its gates**, that is the safety
gates working: the live dashboard was left untouched rather than published with bad data.
`logs/` has the detail, and `ROLLBACK.md` covers undoing anything.

<!-- run-status {"date":"2026-12-17","published":true,"v":1} -->
