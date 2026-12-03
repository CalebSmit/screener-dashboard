# Morning Brief - Thursday 03 December 2026, 06:45

Written automatically after each run. Newest state only - the full
history is in `NIGHTLY_LOG.md`.

## At a glance

| | |
|---|---|
| Data run (2 AM) | **refused by its publish gates (published-claims check failed)** - last ran today |
| Code session (latest) | **completed** - last ran today |
| Dashboard data from | 2026-12-02 02:00 |
| Stocks scored | 499 |
| With a price | 499/499 |
| With an analyst target | 497/499 |
| Top 5 | EXPE, APA, VLO, SNDK, EG |
| Ranking's lean on growth | -0.021 (within the review's +-0.05 band; 2026-10-13 read -0.009) |
| Shipped to readers | 14 commit(s) changed what a reader sees, 0 methodology change(s), in the last 7 days |
| Evidence for weight changes | 6 of 8 needed at the 1m horizon (62 rows, but overlapping windows are not independent; 158 rows across all horizons), newest 1m run date 2026-10-30 (34 days ago, bound 40) |
| Context signals | up to 1 effective observations of 8 needed. Not enough for a t-statistic yet. |
| Inputs vs SEC filings | total assets 459/459 within 0.5%; operating cash flow 445/446 within 0.5%; net income 433/457 within 0.5%; market value 452/487 within 5%; 23 scored a quarter behind a filing over 30 days old; 1 with no filing in the cache for 165 days; filings cached 7 days ago |
| Top 25, worth a look | EXPE (#1: equity 6.2% of assets); HST (#2: net income 1.29x after-tax operating income); PSX (#9: net income 1.28x after-tax operating income); DXCM (#13: operating cash flow 36% off the filing); CF (#25: net income 15% off the filing) |
| Data run timing | **17 min** total; slowest `fetch.tickers` 546 s, `context.sec_insider` 158 s, `snapshot` 140 s; 0 tickers rate-limited |
| Code-session login | 2026-12-30 20:32 (27 days) |
| Context coverage | options usable 469/499 (30 quotes-closed) - insider from SEC 499/499 - earnings variability 440 |

## Waiting for a decision

A session researched these, proposed a change and left it for review. The next
session decides and records why; you can also answer in `OWNER_FOCUS.md`.

- **widen backtest v2's filed-input reading (`pit_record.C` tag tuples, `sec_fundamentals.FACT_CONCEPTS`) and let a balance-sheet item disclosed only at the year end stand in for the latest quarter...** - open today - `research/2026-12-03-v2-free-points-and-tag-gaps.md`

## Coming up

Dates the project has committed to. A past-due line stays until the session that
does it deletes it from `COMING_UP` in `scripts/write_brief.py`.

- 2026-12-04 (in 1 day) - The expected move's first one-month reading: readings before 2026-11-04 recorded no price and are excluded, not spliced. (The ATM volatility and the skew restart under our own construction from the 2026-11-27 log - see 2026-12-28.) `METHODOLOGY_CHANGELOG.md`
- 2026-12-15 (in 12 days) - Decide the year-to-date-column proposal (score a stock on the filed twelve months when its operating cash flow provably counts part of a year twice): re-run `research/measurements/2026-11-17-ytd-signature-history.py`; section 7's four conditions were written before any further page was read. Its status line reads WAITING, not OPEN, until then. `research/2026-11-17-ytd-in-a-quarterly-column.md`
- 2026-12-15 (in 12 days) - Re-run the filing cross-check's range table over the runs from 2026-11-18 (`research/measurements/2026-11-17-filing-crosscheck-range.py`); promote total assets, equity and operating cash flow to a gate at 25 only if each stayed <= 5 on every one. The 2026-11-16 re-run was NOT met (operating cash flow 10; section 6). Read section 7 first: the check cannot see 20 companies whose filings the SEC's record stopped carrying, and the rule is unchanged by that. `research/2026-10-14-yahoo-vs-sec.md`

## Things that needed attention

- The regenerated artifacts contradict claims this project asserts about them.
- Refusing to publish. The live site keeps the last good version.
- Run discarded: published-claims check failed - fix the generator, not the file.

## What changed in the repo

- `d90ba63 NIGHTLY_LOG 2026-12-03 (06:00): gate results`
- `360a682 NIGHTLY_LOG 2026-12-03 (06:00): the instrument's step 2 was already done; the filed-input coverage gap measured and a build proposed`
- `cd9d5ba Note: v2's remaining free gap is filed-input coverage - which tags the gap companies file, and a build with criteria fixed first (Proposal OPEN)`
- `a44c375 wip: the instrument's 'free points' step was done in October; the remaining free gap is XBRL tag coverage (measured)`
- `91fc2fa Measure: backtest v2 already recomputes 33.1 of the 34.5 'free points' each month; price-target upside was never free`
- `2e94e5f rebuild_months: say so before a rebuild if Visa's and Berkshire's side file is missing or behind`
- `472a343 NIGHTLY_LOG 2026-12-03 (owner-run, overnight): the refused run's cause fixed; Visa and Berkshire's class-level count built`
- `8eade87 Share-count note 9f-9g, plan, project rules and owner queue: the class-level count as built - criteria e-k all met; three of the original four`
- `80e28f6 A flag changes neither the score nor the rank: check that, not where today's flagged stocks happen to rank`
- `3eb9d1c brief: data run 2026-12-03`
- `31b419d Research engine rerun with Visa's and Berkshire's class-level counts: 32 rows on the rebuilt months`
- `021b5e0 scripts/rebuild_months.py: the resumable two-month-shard rebuild, with tests; criteria e-k measurement script`
- `da2adbb Research engine: Visa's and Berkshire's share count from their filings' per-class facts`
- `0d5ad5f NIGHTLY_LOG 2026-12-02 (22:45): the gates as they actually ran - gate 5's wrapper was interrupted, its halves passed separately`
- `cc557cd NIGHTLY_LOG 2026-12-02 (owner-run, 22:45): the held-back sessions merged; the parquet block was not in effect tonight`

## The session's own account

> 2026-12-03 - BUILD (owner's instrument item, step 2). Step 2 was already done in October: backtest v2 recomputes 33.1 of the "34.1 free points" every month, and the other 1.35 were never free. The real remaining free gap is filed-input coverage - measured, and a build written with its criteria first (Proposal OPEN)
> 
> **Health (rule 8, all five):** last code session ran? yes - `logs/nightly-2026-12-02_130001-midday.log` (held back by its gates, and that work has since reached main). Data loop published? **no** - `logs/datarun-2026-12-03_020001.log` (refused by its publish gates (published-claims check failed); HEALTH: PASS). Evidence base at `1m`: 6 of 8 needed at the 1m horizon (62 rows, but overlapping windows are not independent; 158 rows across all horizons), newest 1m run date 2026-10-30 (34 days ago, bound 40). Priority 0: `allow_auto_apply` **false**. Top open roadmap item: **0.13, The Factor Lab** (age **52 days**; a standing programme, last advanced **8 days** ago per `plan/factor-lab.md` (bound 21)); also open: 0.14 50d. Shipped to readers: 14 commit(s) changed what a reader sees, 0 methodology change(s), in the last 7 days.
> 
> **The data loop:** the 02:00 refusal (`test_a_flag_changes_neither_the_score_nor_the_rank`) is the
> one the owner-run overnight session already diagnosed, fixed and rehearsed on that very run - the
> test's premise, not the page, was wrong. Its fix is on `main`; the 18:00 retry publishes. Not
> re-done here. No stash. No open proposal on arrival.
> **Tests:** before 4,678 passed, 1 skipped (parallel, 4 min 4 s); after **4,679 passed, 1 skipped**
> (the new test). Gates: 2 dry run OK; 3 all three payload files parse (`node --check`, through Python -
> the tool guard refuses `node` directly), `index.html` 1,003,169 bytes; 4 clean; 5
> `rehearse_publish.py --changed-since origin/main` **REHEARSAL PASSED** (page tests, published claims,
> files restored byte for byte).
> **Owner queue / rotation:** Thursday BUILD; the top owner item (2026-12-01, "fix the measuring
> instrument first") outranks it, and its step (2) was "the 34.1 free points, then the fundamentals
> half from EDGAR's filed dates". Took that.
> 
> ### Did
> 
> - **Found step (2) already done, and showed it on the data rather than the docstring.**
>   `research/measurements/2026-12-03-v2-free-points.py` reads all 176 built months: of
>   `lookahead.weight_buckets(cfg)`'s 34.46 price-restatable and price-derived points, **33.11 are
>   recomputed every month with no ticker frozen** (the price-restatable ones change in 99.9% of
>   month pairs; `max_drawdown_1y` in 37%, correctly - a trailing year's worst fall repeats - with a
>   median of 129 distinct values per ticker). The other **1.35, `price_target_upside`, divides by the
>   analysts' mean target and was never free**; v2 gives it weight 0. `backtest_v2.py` has done this
>   since 2026-10-15; the plan's "Next" was written 2026-10-09 and copied forward into CLAUDE.md and
>   `OWNER_FOCUS.md` without re-checking. The fundamentals half is `pit_record.py` on `companyfacts`
>   with filed dates (2026-10-15). Both corrected in `plan/backtest-v2.md`, CLAUDE.md priority 3 and
>   the owner item - so no session rebuilds them.
> - **A test pins it both ways:** `tests/test_backtest_v2.py::test_v2_scores_every_free_metric_whose_inputs_have_a_free_history`
>   - a free-bucket metric is zero-weighted in v2 exactly when one of its published lineage inputs is
>   in `pit_record.FIELD_CLASSES['no_free_history']`.
> - **Measured the gap that is actually left inside the scored universe:** coverage of filed inputs.
>   `2026-12-03-v2-statement-coverage.py` - v2's newest month (2026-08-31) against the newest live run,
>   496 common tickers, bank profile respected: **5.36 composite weight-points per stock** are scored on
>   a different mix in v2 because a statement metric the live run has is NaN; gross profit / assets
>   (153 stocks), FCF yield (62), sustainable growth (111), EBITDA's two metrics and ROIC are most of
>   it. Raw fields behind it: gross profit 169, dividends 117, interest expense 100, capex 66, long-term
>   debt 59, EBITDA 56.
> - **Found what those companies file** (`2026-12-03-v2-tag-discovery.py`: one `companyfacts` per gap
>   company, 278 downloads, concept names only, cached gitignored). Three kinds of gap: tags the record
>   does not read (e.g. `PaymentsOfOrdinaryDividends` 21, `InterestAndDebtExpense` 13,
>   `InterestExpenseOperating` 12); figures filed where the record does not look (**44 of 56 EBITDA
>   gaps are a missing EBIT** whose `pretax + interest` fallback has no interest - so interest expense
> ...

---

If a run says **refused by its publish gates** or **held back by its gates**, that is the safety
gates working: the live dashboard was left untouched rather than published with bad data.
`logs/` has the detail, and `ROLLBACK.md` covers undoing anything.

