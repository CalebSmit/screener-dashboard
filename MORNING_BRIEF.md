# Morning Brief - Tuesday 08 December 2026, 14:53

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
| Shipped to readers | 14 commit(s) changed what a reader sees, 0 methodology change(s), in the last 7 days |
| Evidence for weight changes | 6 of 8 needed at the 1m horizon (64 rows, but overlapping windows are not independent; 165 rows across all horizons), newest 1m run date 2026-11-04 (34 days ago, bound 40) |
| Context signals | up to 1 effective observations of 8 needed. Not enough for a t-statistic yet. |
| Inputs vs SEC filings | total assets 456/456 within 0.5%; operating cash flow 442/443 within 0.5%; net income 430/454 within 0.5%; market value 448/483 within 5%; 26 scored a quarter behind a filing over 30 days old; 3 with no filing in the cache for 165 days; filings cached 4 days ago |
| Top 25, worth a look | HST (#1: net income 1.29x after-tax operating income); EXPE (#3: equity 6.2% of assets); PSX (#8: net income 1.28x after-tax operating income); DXCM (#10: operating cash flow 36% off the filing); NTAP (#11: a period behind its filings); TPR (#12: equity 5.2% of assets); BBY (#13: a period behind its filings); CF (#17: net income 15% off the filing); ES (#18: a period behind its filings) |
| Data run timing | **20 min** total; slowest `fetch.tickers` 561 s, `snapshot` 299 s, `context.sec_insider` 174 s; 0 tickers rate-limited |
| Code-session login | 2026-12-30 20:32 (22 days) |
| Context coverage | options usable 422/499 (77 quotes-closed) - insider from SEC 499/499 - earnings variability 438 |

## Coming up

Dates the project has committed to. A past-due line stays until the session that
does it deletes it from `COMING_UP` in `scripts/write_brief.py`.

- 2026-12-14 (in 6 days) - If the 02:00 run is still refused because Yahoo serves no "Total Revenue", the owner's choice falls due: publish without the four revenue inputs, or keep waiting (OWNER_FOCUS.md 2026-12-08 item). If the series came back, close that item instead. `research/2026-12-08-yahoo-stopped-returning-total-revenue.md`
- 2026-12-15 (in 7 days) - Decide the year-to-date-column proposal (score a stock on the filed twelve months when its operating cash flow provably counts part of a year twice): re-run `research/measurements/2026-11-17-ytd-signature-history.py`; section 7's four conditions were written before any further page was read. Its status line reads WAITING, not OPEN, until then. `research/2026-11-17-ytd-in-a-quarterly-column.md`
- 2026-12-15 (in 7 days) - Re-run the filing cross-check's range table over the runs from 2026-11-18 (`research/measurements/2026-11-17-filing-crosscheck-range.py`); promote total assets, equity and operating cash flow to a gate at 25 only if each stayed <= 5 on every one. The 2026-11-16 re-run was NOT met (operating cash flow 10; section 6). Read section 7 first: the check cannot see 20 companies whose filings the SEC's record stopped carrying, and the rule is unchanged by that. `research/2026-10-14-yahoo-vs-sec.md`

## Things that needed attention

- Run is DEGRADED. Refusing to publish.
- Run discarded by health check - the live dashboard is unchanged.
- GATE 5 note: ENGINE CHANGED since run d6b47dd892a7 was scored (run_screener.py): this rehearsal shows the new page code on that run's old scores, so the next 02:00 run is the first to put the new scores before the claims gate. A page branch keyed on a new payload field needs a test that sets the field in the browser (prompts/nightly.md, section 4).

## What changed in the repo

- `a7ce6d4 NIGHTLY_LOG 2026-12-08 (13:00): the registrant rule built, five criteria met, research page corrected`
- `0a979e1 Docs: the registrant rule is built (CLAUDE.md priority 3, plan/backtest-v2.md, OWNER_FOCUS progress)`
- `46f1064 Registrant rule built: presample and extended months rebuilt, all 34 ledger rows rerun, five criteria met`
- `6fd55ca wip: research engine rerun on the rebuilt presample months (32 of 34 rows)`
- `fcf5c6a wip: research page states the survivorship test's first result beside a rerun on rebuilt months`
- `3d069d9 wip: research page reads the second reading of the rebuilt months and accounts for the duplicates it no longer has`
- `2711906 wip: registrant rule criteria 1-4 checked on the rebuilt presample months (all pass)`
- `4fb63b5 backtest_v2: carry the first revision's registrant back over unbroken membership (registrant note, ACCEPTED 2026-12-08)`
- `12aec65 brief: code session 2026-12-08`
- `37bfaf7 NIGHTLY_LOG 2026-12-08 (06:00): ship gates`
- `4cf21cd NIGHTLY_LOG 2026-12-08 (06:00): the revenue outage's third stand-in refused and the owner's choice dated; the registrant rule accepted; rebuild_months --base-run`
- `3362964 rebuild_months.py --base-run: every shard on one named live run, a pruned run restored from the kept copy, a missing one refused before any shard starts`
- `4c25927 Registrant-number rule for the 2012-2014 gap: ACCEPTED by a second reader, two amendments; its base run copied outside the prune`
- `7fc7a5a Total Revenue outage, 06:00: still missing on both hosts; quoteSummary measured and refused (82.5%/79.6%/76.9%/73.0% vs 98%); what publishing without the four would cost; owner decision dated 2026-12-14`
- `fcdf7d4 Measurement, criterion first: is quoteSummary's totalRevenue the Total Revenue Yahoo stopped serving?`

## The session's own account

> 2026-12-08 (13:00) - QUEUE. The morning's Next 2, the ACCEPTED registrant rule, built end to end: presample and extended months rebuilt, all 34 ledger rows rerun, all five pre-written criteria met; the research page's flawed-row count falls from 96 to 40 with the reason stated, and the survivorship test's first result is printed beside its rerun
> 
> **Health (rule 8, all five):** last code session ran? yes - `logs/nightly-2026-12-08_060002.log` (completed). Data loop published? **no** - `logs/datarun-2026-12-08_020001.log` (refused by its publish gates (health check); no HEALTH: PASS line). Evidence base at `1m`: 6 of 8 needed at the 1m horizon (64 rows, but overlapping windows are not independent; 165 rows across all horizons), newest 1m run date 2026-11-04 (34 days ago, bound 40). Priority 0: `allow_auto_apply` **false**. Top open roadmap item: **0.13, The Factor Lab** (age **57 days**; a standing programme, last advanced **4 days** ago per `plan/factor-lab.md` (bound 21)); also open: 0.14 55d. Shipped to readers: 14 commit(s) changed what a reader sees, 0 methodology change(s), in the last 7 days.
> **Tests:** before 4,749 passed, 1 skipped (the morning's gate 1 on this tree's base); after **4,753 passed, 1 skipped** (parallel, 4:29) - four new tests.
> **Owner queue / rotation:** no stash. The data loop's refusal is a source outage the morning session already worked and dated for the owner (2026-12-14); nothing new to do before the 18:00 retry (morning Next 1). No OPEN proposal (`write_brief.open_proposals()` empty). So the morning's Next 2: the registrant rule, the next step of the owner's top instrument item ("fix the measuring instrument first").
> 
> ### Did
> - **The rule** (`backtest_v2.carry_first_ciks_back`, applied in `_load_month_ciks`): before the first
>   revision with a CIK column (2014-05-31), a symbol takes that revision's registrant if it was a member
>   in every month between. `build_month`'s branch is untouched. No fallback (a build skipping the rule
>   silently would differ by exactly the rows it corrects). Two tests in `tests/test_backtest_v2.py`.
> - **Only the months it can reach were rebuilt**: `rebuild_months.py presample extended --base-run
>   ee8d481c489c --name registrant` (presample 30 min, extended 46 min beside the rerun); `main` and
>   `lookahead` start in 2020 and read the same registrants by construction. The cached months were
>   copied aside first (`logs/registrant-before/`, gitignored) for criterion 3.
> - **All five criteria, as written** (`research/measurements/2026-12-08-registrant-rule-criteria.py`/`.json`,
>   note section 9): (1) CB and JCI out of all 28 gap months, counted `symbol_reused`; (2) IR renamed to TT
>   in 28 of 28; (3) metrics identical in every cell in the 68 later months, and each gap month differs by
>   exactly CB, JCI out and TT in; (4) on the **built** code (`build_month` itself deciding, base run
>   `ee8d481c489c`): 120 windows, 1,694,045 decisions, **0 invented**, misses 616/406/81 exactly as the
>   note; (5) 0 gap months hold ACE+CB or TYC+JCI (56 pair-months before).
> - **Two corrections to the note, found by the build** (section 9): IR was not scored on Gardner
>   Denver's filings before - it was **not scored at all** (`no_price`), so the rule adds 28 member-months;
>   and inside the gap other stocks' scores move with their peer groups (median 0.01 composite points,
>   max 1.01). Outside the gap scores are identical against a control (the kept metrics ranked by today's
>   code) - the kept scores file predates the 12-04 sector-ranking change and differs everywhere for that.
> - **All 34 ledger rows rerun** (`rerun_experiments.py --jobs 3 --limit 32` beside the extended build,
>   safe because the universe test waits for everything else; then the control and the universe test) and
>   `report`. *Backtest observation, not decision-grade (rule 5):* pooled IC -0.00213 -> -0.00218, 0 of 28
>   better or worse, control t 5.69 unchanged, survivorship lead +0.031 -> +0.005 (first run +0.030 ->
>   +0.003), same reading.
> - **The research page** (reader-visible): the second reading of the survivorship rows was redone on the
>   rebuilt months by the 12-04 script unchanged (`2026-12-08-extended-second-read-after-registrant.py`):
>   **40 flawed of 5,653**, not 96. The page says what became of the other 56 (no longer duplicates, and
>   why) instead of letting the count fall silently, and - as the note's section 5 required - prints the
>   test's **first-run figures and date beside the latest** (it had been replacing them silently since the
>   12-04 sector rebuild moved them +0.030 -> +0.031). Two tests, two registered sentences, claim
>   `research.size_sentence` widened. Docs: `CLAUDE.md` priority 3, `plan/backtest-v2.md`, `OWNER_FOCUS.md`.
> 
> ### Evidence / research
> - The note's own pre-written criteria (section 5), all met; no return or IC used to decide anything.
> 
> ### Methodology changed
> - None for the live screener. The research engine's instrument changed (recorded in the note, the plan
>   and `OWNER_FOCUS.md`, as for the 12-02/12-03 instrument builds); `METHODOLOGY_CHANGELOG.md` untouched.
> ...

---

If a run says **refused by its publish gates** or **held back by its gates**, that is the safety
gates working: the live dashboard was left untouched rather than published with bad data.
`logs/` has the detail, and `ROLLBACK.md` covers undoing anything.

