# Morning Brief - Friday 04 December 2026, 02:24

Written automatically after each run. Newest state only - the full
history is in `NIGHTLY_LOG.md`.

## At a glance

| | |
|---|---|
| Data run (2 AM) | **completed** - last ran today |
| Code session (latest) | **completed** - last ran today |
| Dashboard data from | 2026-12-04 02:00 |
| Stocks scored | 499 |
| With a price | 499/499 |
| With an analyst target | 497/499 |
| Top 5 | EXPE, HST, APA, VLO, MPC |
| Ranking's lean on growth | -0.016 (within the review's +-0.05 band; 2026-10-13 read -0.009) |
| Shipped to readers | 11 commit(s) changed what a reader sees, 0 methodology change(s), in the last 7 days |
| Evidence for weight changes | 6 of 8 needed at the 1m horizon (63 rows, but overlapping windows are not independent; 163 rows across all horizons), newest 1m run date 2026-11-03 (31 days ago, bound 40) |
| Context signals | up to 1 effective observations of 8 needed. Not enough for a t-statistic yet. |
| Inputs vs SEC filings | total assets 459/459 within 0.5%; operating cash flow 445/446 within 0.5%; net income 433/457 within 0.5%; market value 452/487 within 5%; 24 scored a quarter behind a filing over 30 days old; 1 with no filing in the cache for 165 days; filings cached 0 days ago |
| Top 25, worth a look | EXPE (#1: equity 6.2% of assets); HST (#2: net income 1.29x after-tax operating income); DXCM (#8: operating cash flow 36% off the filing); PSX (#10: net income 1.28x after-tax operating income); NTAP (#11: a period behind its filings); BBY (#13: a period behind its filings); TPR (#21: equity 5.2% of assets) |
| Data run timing | **20 min** total; slowest `fetch.tickers` 600 s, `snapshot` 173 s, `fetch.retry` 133 s; **34 tickers rate-limited** |
| Code-session login | 2026-12-30 20:32 (26 days) |
| Context coverage | options usable 467/499 (32 quotes-closed) - insider from SEC 499/499 - earnings variability 440 |

## Coming up

Dates the project has committed to. A past-due line stays until the session that
does it deletes it from `COMING_UP` in `scripts/write_brief.py`.

- 2026-12-04 (**today**) - The expected move's first one-month reading: readings before 2026-11-04 recorded no price and are excluded, not spliced. (The ATM volatility and the skew restart under our own construction from the 2026-11-27 log - see 2026-12-28.) `METHODOLOGY_CHANGELOG.md`
- 2026-12-15 (in 11 days) - Decide the year-to-date-column proposal (score a stock on the filed twelve months when its operating cash flow provably counts part of a year twice): re-run `research/measurements/2026-11-17-ytd-signature-history.py`; section 7's four conditions were written before any further page was read. Its status line reads WAITING, not OPEN, until then. `research/2026-11-17-ytd-in-a-quarterly-column.md`
- 2026-12-15 (in 11 days) - Re-run the filing cross-check's range table over the runs from 2026-11-18 (`research/measurements/2026-11-17-filing-crosscheck-range.py`); promote total assets, equity and operating cash flow to a gate at 25 only if each stayed <= 5 on every one. The 2026-11-16 re-run was NOT met (operating cash flow 10; section 6). Read section 7 first: the check cannot see 20 companies whose filings the SEC's record stopped carrying, and the rule is unchanged by that. `research/2026-10-14-yahoo-vs-sec.md`

## What changed in the repo

- `a0fcadb data: screener run 2026-12-04 - 499 scored, top: EXPE HST APA VLO MPC`
- `a46fda5 NIGHTLY_LOG 2026-12-03 (owner-run, evening): gate results`
- `38c57eb Note section 10, plans, project rules, owner queue and log: the survivorship test as built and run`
- `c58fd48 Research page: the Size paragraph states what the registered survivorship test found; ledger level with the code`
- `5449aee only-size-extended run: Size's 2012-2019 lead +0.030 -> +0.003 on the extended months; the report now says in words that the prediction was wrong`
- `c22bb02 Research engine: an extended universe for the survivorship test, built to the rule registered in 21d12f5`
- `21d12f5 only-size-extended: refuse PCS, SAIC and CMCSK by name, for the reasons the 2026-10-24 data fix refused them - still before any extended input exists`
- `6440b75 Register only-size-extended: the survivorship test of Size's 2012-2019 lead, before any extended input or month exists`
- `ec0b847 brief: data run 2026-12-03`
- `21af943 data: screener run 2026-12-03 - 499 scored, top: EXPE HST APA VLO MPC`
- `bf776b9 brief: code session 2026-12-03-midday`
- `7e36531 NIGHTLY_LOG 2026-12-03 (13:00): the tag-gap proposal refused by its second reader; the class-level share count second-read`
- `2c9e80b Second reader on the Visa/Berkshire class-level share count (note 9h): holds; one immaterial filer date error recorded`
- `05e4812 v2 tag-gap proposal REFUSED: 1 of 7 candidates passes criterion a (~0.07 of 5.36 points), interest lever fails a/a2; dividends tag rides with the next rebuild`
- `c4507fc Second reader on the v2 tag-gap proposal: step 3 refused (cannot meet criterion c), extra tags after the family, criterion a2 - fixed before measuring`

## The session's own account

> 2026-12-03 (owner-run, evening) - The instrument: the survivorship test registered, built and run in one night. Size's 2012-2019 lead goes +0.030 -> +0.003 with the departed members back - "consistent with survivorship, not confirming"; the registered prediction was wrong; the research page says so
> 
> **Health (rule 8, all five):** last code session ran? yes - `logs/nightly-2026-12-03_130001-midday.log` (completed). Data loop published? yes - `logs/datarun-2026-12-03_180001.log` (completed; HEALTH: PASS). Evidence base at `1m`: 6 of 8 needed at the 1m horizon (62 rows, but overlapping windows are not independent; 160 rows across all horizons), newest 1m run date 2026-10-30 (34 days ago, bound 40). Priority 0: `allow_auto_apply` **false**. Top open roadmap item: **0.13, The Factor Lab** (age **52 days**; a standing programme, last advanced **8 days** ago per `plan/factor-lab.md` (bound 21)); also open: 0.14 50d. Shipped to readers: 11 commit(s) changed what a reader sees, 0 methodology change(s), in the last 7 days.
> 
> **Owner, in chat, 2026-12-03 ~21:15:** asked how the day's runs went (answered: 02:00 refused by the
> test fixed overnight, 06:00 and 13:00 shipped, the 18:00 retry published 499 stocks), then *"keep
> making improvements tonight before the next session"*. `logs/.owner-session` held from 21:20;
> removed at the end. The work chosen is the owner's top open item (2026-12-01, the measuring
> instrument) at the step both of today's sessions named as next: survivorship. Factor Lab: not late
> (8 days, bound 21), so not deferred.
> 
> ### Did
> 
> - **Registered first, and pushed, before any extended input existed** (`6440b75` 21:25, amended
>   `21d12f5` 21:27). A new `universe_tests:` section in `research/experiments/registry.yaml` - a
>   universe test changes *who is in the months* and holds the weighting and the filings fixed, so it
>   is not an experiment, not a control and not in the multiple-testing count. The entry fixes: the
>   five admission clauses, the statistic (Size's lead on the extended months, and the paired
>   month-by-month change), the prediction, and the ONE-SIDED reading from the note's section 7
>   (falsified at +0.020 or more; below +0.014 "consistent, NOT confirming"; between, "neither").
>   The amendment refuses PCS, SAIC and CMCSK by name, for the reasons the 2026-10-24 data fix did.
> - **Inputs** (`research/measurements/2026-12-03-extended-inputs.py`, counts in the JSON beside it;
>   the data files are gitignored): of 15,547 departed member-months in 2012-2019, **5,675 of 91
>   symbols** pass all five clauses. Prices are the Yahoo series cached on 2026-10-20 (never
>   re-downloaded); filings are `companyfacts` for each departed CIK (494,995 facts, none failed);
>   each month's sector is that month's Wikipedia revision's GICS sector through a fixed label table.
> - **Engine code** (`c22bb02`): `backtest_v2.py --extended` builds into its own folder
>   (`cache/v2_metrics_extended`) on the base run the current months were built on, admits only listed
>   member-months, and refuses a symbol that collides with today's universe or the existing prices;
>   `v2_experiments.py universe` computes the registered reading and records, in the ledger row, a
>   measured check that only rows were added; `scripts/rerun_experiments.py` runs it last, once every
>   experiment row is level; `scripts/rebuild_months.py extended` builds it (never in the default
>   rebuild).
> - **Built the 96 extended months** (48 two-month shards, 21:56-22:53) and checked them: 5,653 rows
>   added, all 32,644 current rows present with identical metrics.
> - **Ran it** (twice - see Tried): **lead +0.03043 on the current months (the ledger's own figure),
>   +0.00327 on the extended ones; change -0.02716, t -4.67, 95% interval -0.039 to -0.016; the lead
>   fell in 69 of 96 months.** Registered reading: **"consistent with survivorship, not
>   confirming"**. **The registered prediction (+0.014 to +0.024) was wrong** - the fall was about
>   twice the largest predicted. Nothing was adjusted.
> - **The public research page was saying something no longer true** - its Size paragraph ended "that
>   rebuild is queued". It now states the result in the registered words, generated from the ledger
>   row (`research_page.universe_sentence`; claim `research.size_sentence` extended and two tests
>   named; the two new sentences have verdicts in `RESEARCH_PAGE_SENTENCES`).
> - **Docs:** note section 10 (the whole record, with the commit order), `plan/research-engine.md`
> ...

---

If a run says **refused by its publish gates** or **held back by its gates**, that is the safety
gates working: the live dashboard was left untouched rather than published with bad data.
`logs/` has the detail, and `ROLLBACK.md` covers undoing anything.

