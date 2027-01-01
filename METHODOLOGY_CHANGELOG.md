# Methodology Changelog

Every change to **how the screener scores stocks** - factor weights, category
weights, metric weights, metric definitions, trap thresholds, scoring formulas,
neutralization, portfolio construction rules.

Changes here are **applied**, not proposed. Autonomous morning sessions may make
them directly. The obligation is not approval; it is **evidence**.

This file is the audit trail. If someone asks "why is Valuation weighted 22%?",
the answer must be findable here. A methodology change without an entry is a
bug, whether or not the code works.

**Not here, on purpose (2026-12-29):** the second opinion (`second_opinion/`, `plan/second-opinion/`)
changes nothing in the methodology - it is a display-only view that no score, rank or weight reads - so it
has no entry below. Its record is `DECISIONS.md`, "The second opinion".

## Entry format

```
## YYYY-MM-DD - Short title
**Area:** factor_weights / trap thresholds / metric definition / ...
**Changed:** exactly what, from what, to what
**Evidence:** citation, backtest result, IC measurement - the thing that
              justified it. Include effect sizes and the conditions.
**Expected effect:** what should move, and roughly how much
**Validated by:** the test/backtest that confirmed it, with the number
**Applied by:** improvement engine (auto) | morning session (manual)
**Rollback:** the tag or commit to revert to if this proves wrong
```

Entries by the improvement engine should also reference the IC observations and
information ratio that cleared its significance gates.

---

## 2026-08-05 - Enabled autonomous methodology evolution

**Area:** governance
**Changed:** `improvement.allow_auto_apply` false -> true in `config.yaml`.
Removed the human-approval requirement for methodology changes. Morning
sessions may now change scoring directly, and `improvement_engine.py` may write
weight changes once its statistical gates are satisfied.

**Evidence:** owner decision (2026-08-05) to run the project autonomously, with
evidence-backing rather than human review as the control.

**What did NOT change - deliberately:** the engine's statistical gates remain
exactly as they were:

| Gate | Value | Purpose |
|---|---|---|
| `min_observations_for_proposal` | 8 | no acting on noise |
| `min_ic_ir_for_auto_apply` | 0.5 | signal must be statistically real |
| `max_change_per_cycle` | 3.0% | no lurching |
| `shrinkage` | 0.5 | pull toward incumbent weights |
| `regime_scale_factor` | 0.0 | regime adjustment stays off until validated |

These gates *are* the safety mechanism now that human review is gone. Weakening
one requires its own changelog entry with a better argument than "it wasn't
firing."

**Expected effect:** none immediately. The engine has 3 live IC observations
and needs 8. First engine-applied change is realistically 2-3 weeks out, once
the data loop has accumulated evidence.

**Validated by:** `python -m pytest tests/ test_screener.py -q` -> 492 passed.
`tests/test_governance.py` covers the auto-apply gating.

**Applied by:** setup session (manual)
**Rollback:** set `allow_auto_apply: false` in `config.yaml`

---

## 2026-08-05 - Note: the learning loop had been inert since February

Not a methodology change; recorded because it explains the state of the
evidence base.

`improvement_engine.py` learns from snapshots recorded when the screener runs.
Between 2026-02-22 and 2026-08-05 the screener was not being run on a schedule,
so only **3 live IC observations** exist against a minimum of 8. The
self-improvement machinery has been present but starved.

`scripts/data-run.ps1` (Mon/Wed/Fri, 2:00 AM) now runs the screener and records
a snapshot each time. Evidence should clear the 8-observation gate in roughly
3 weeks.

**Implication for anyone reading the weights:** current factor weights are the
*designed* values from `config.yaml`, unchanged by live evidence. They have not
yet been validated against realized forward returns by this system.

---

## Open question that blocks trusting any of this

`backtest.py` carries two acknowledged biases, in its own docstring:
**survivorship bias** (uses today's S&P 500 constituents throughout history)
and **look-ahead bias** (fundamental scores held constant from a single
snapshot; only momentum and risk are recomputed).

A backtest with those properties **cannot honestly validate a methodology
change** - it will tend to flatter any strategy tilted toward stocks that
happen to be in the index today. Until this is fixed, "validated by backtest"
in this file should be read with suspicion, and IC measurements from the live
data loop are the more trustworthy evidence.

See `plan/backtest-v2.md`. This is priority 2 in `CLAUDE.md` for a
reason.

---

## 2026-08-11 - Research becomes the basis for methodology; backtest benched until 2027-02-11

**Area:** governance / evidence standard
**Applied by:** owner direction, recorded by setup session

**Changed.** Two related decisions:

1. **Published research and documented professional practice now carry equal
   weight to measured results** as justification for a methodology change.
   A well-sourced change no longer waits for a number.

2. **`backtest.py` output does not decide anything until 2027-02-11.** It may
   be run and reported as supporting colour. It may not justify a change, keep
   or revert one, appear under **Evidence** in this file, or act as a
   validation gate in the improvement engine.

**Evidence.** The backtest documents two biases in its own docstring:
survivorship (today's constituents applied across all history) and look-ahead
(fundamentals held constant from one snapshot). A result carrying both is not
weak evidence - its direction is unknown, and it systematically flatters
strategies tilted toward companies that still exist today, which is precisely
where this screener's valuation weighting sits.

Separately, `research/2026-08-10-ic-evidence-independence.md` established that
live IC evidence accrues far more slowly than the raw row count suggests -
at most 2 non-overlapping 30-day windows among 11 backfillable dates. Requiring
measured proof before any methodology change would therefore freeze the project
for roughly six months.

**Expected effect.** Methodology work proceeds on research grounds during a
period when no trustworthy measurement exists. Risk accepted knowingly: changes
made on literature and practitioner grounds are not yet confirmed by this
system's own data.

**How this is mitigated.** The written-argument requirement is unchanged - each
change still needs sources a sceptical reader can follow. Changes remain
individually reverted via their changelog entry, and `improvement_engine.py`
continues to learn from *live* forward returns, which are genuinely
out-of-sample and unaffected by the backtest's biases.

**Backtest observation:** none - deliberately.

**Validated by:** not yet. That is the point: revisit each entry made in this
period once backtest v2 exists or enough independent IC observations accrue.

**Rollback:** restore the prior standard by reverting CLAUDE.md rule 5 and the
"Your mandate" section. The date is the owner's to move.

---

## 2026-08-13 - The screener scored stale prices: factor_scores cache bounded by the wrong tier

**Area:** data freshness / what the published scores are computed from

**Changed:** `run_screener.py` bounded reuse of the `factor_scores` cache by
`caching.fundamental_data_refresh_days` (**7 days**). It now uses
`factor_scores_cache_max_age_days()`, which takes
`min(price_data_refresh_days, fundamental_data_refresh_days)` = **1 day**.

The comparison also changed from `age_days <= fresh_days` to a strict
`age_days < max_age_days` (`factor_engine.cache_is_usable`). Cache dates are
parsed from the filename and so are midnight-anchored; under `<=`, a cache
dated 2026-08-12 was still "fresh" at 02:00 on 2026-08-13 even with
`fresh_days = 1`. The rule is now stated explicitly and is teachable:
**`<tier>_refresh_days: N` means the cache is reusable for N calendar days
starting with the day it was written.** So `price_data_refresh_days: 1` means
"refetch unless the cache is from today".

**Why this is a methodology change, not a performance tweak.** `factor_scores`
is the *fully scored* dataset. **18 of the 44 metrics in `METRIC_COLS` move
with the daily close** *(19 of 45 as of 2026-09-10 - `fy1_revision_3m` scales
by price too; the claim is unchanged in substance and slightly stronger)*,
spanning five of the eight categories:

| Category | Price-driven metrics |
|---|---|
| Valuation | `ev_ebitda`, `fcf_yield`, `earnings_yield`, `ev_sales`, `pb_ratio`, `peg_ratio`, `dividend_yield` |
| Momentum | `return_12_1`, `return_6m`, `proximity_52w_high` |
| Risk | `volatility`, `beta`, `sharpe_ratio`, `sortino_ratio`, `max_drawdown_1y`, `jensens_alpha` |
| Revisions | `price_target_upside`, `fy1_revision_3m` *(added 2026-09-10)* |
| Size | `size_log_mcap` |

Every valuation ratio has price or market cap in its numerator or denominator,
so "the fundamentals haven't changed" does not make a *valuation score* current.
Bounding this cache by the *fundamental* refresh window meant the published
Valuation, Momentum, Risk, Revisions and Size scores could be computed from a
close up to eight days old while presented as current. A cache is only as fresh
as its fastest-moving contents.

**Evidence - a documented, reproducible failure.**

1. *Direct arithmetic on the real artifacts.* The live cache is
   `cache/factor_scores_19c853468405_20260812.parquet`; the live config hash is
   `19c853468405`. At the 02:00 run on 2026-08-13, `age_days = 1`. Old rule:
   `1 <= 7` -> reuse. New rule: `1 < 1` is false -> fetch. Verified against the
   real on-disk cache and real config, not a fixture.

2. *It compounds, because a warm start never advances the cache date.* The
   warm-start path returns at `run_screener.py:1011`, before
   `write_scores_parquet` at `:1502`. So a warm-started run lays down no new
   cache file. One real fetch therefore suppressed the next seven days of
   fetches - **one real observation per eight daily runs**. Pinned by
   `test_old_bound_would_have_fetched_only_once` (measured: 1 fetch across 8
   consecutive daily runs) and `test_eight_consecutive_daily_runs_all_fetch`
   (after: 8 of 8).

3. *Three shipped incidents.* 2026-08-07 and 2026-08-10 published a dashboard
   in which 0 of 503 stocks had a price or analyst target and every category's
   dispersion collapsed 25-36% (`NIGHTLY_LOG.md` 2026-08-10). 2026-08-13 was
   caught by `scripts/check_run_health.py` and discarded - correctly, but the
   day's evidence was still lost. The detector added on 2026-08-10 was working;
   the underlying cause had never been found.

**Expected effect:** the 02:00 data loop performs a real fetch every weekday
instead of roughly one weekday in eight. The 18 price-driven metrics above are
computed from the most recent close rather than from a close up to eight days
old. Evidence accrual for `improvement_engine.py` speeds up by roughly 8x in
*calendar* terms - though note this does **not** speed up *independent* monthly
observations, which still accrue at about one a month
(`research/2026-08-10-ic-evidence-independence.md`). More runs is not more
independent evidence, and the engine's significance gates must keep counting
effective observations, not rows.

Runs will get slower (a real fetch instead of a 4.5s cache load) and will pick
up Yahoo's usual 10-25% ticker failure rate. Both are the intended cost of
fetching; `scripts/check_run_health.py` and the 40% failure-rate gate in
`scripts/data-run.ps1` remain the guards.

**Backtest observation:** none - not run, and it could not speak to this.

**Validated by:** `tests/test_cache_freshness.py`, 21 new tests, written red
before the fix (they failed with `ImportError` on the missing helpers, then
pinned the old numbers). Full suite `python -m pytest tests/ test_screener.py
-q`: **530 passed before -> 551 passed after, 0 failures**.
`python run_screener.py --dry-run` exits 0.

Real confirmation is the 2026-08-14 02:00 run: it must show a live fetch,
`00_raw_fetch.parquet` present, and pass the health check. If it warm-starts
again, this entry is wrong and should be revisited.

**Applied by:** morning session (manual)
**Rollback:** revert this commit; or set `caching.price_data_refresh_days: 7`
in `config.yaml` to restore the old effective window without touching code.

---

## 2026-08-20 - Weight changes come from research, not from the return series

**Area:** governance / evidence standard
**Applied by:** owner direction, recorded by setup session

**Changed:** `improvement.allow_auto_apply` **true -> false**. The engine still
records snapshots, computes forward returns and reports proposals; it may no
longer *write* a weight change. `CLAUDE.md` rule 4 was rewritten to match, and
the nightly prompt no longer lists an IC measurement as acceptable evidence.

This reverses the 2026-08-05 entry, deliberately.

**Evidence.** Three things, none of which is a backtest number:

1. **The evidence base is three observations.** `live_ic_history.csv` holds 3
   rows, all at the `1w` horizon, all from February 2026. The configured
   `optimization_horizon` is `1m`, which has none.
2. **The significance test overstates independence.**
   `research/2026-08-10-ic-evidence-independence.md` shows
   `_ir_to_one_sided_pvalue()` computes `t = IR * sqrt(n)` from raw row count.
   The 11 backfillable dates contain at most 2 non-overlapping 30-day windows,
   inflating t by ~2.35x and moving a borderline IR of 0.5 from p=0.24 to
   p=0.049 - through the gate on arithmetic alone.
3. **That correction has not shipped.** Verified 2026-08-20: no
   effective-observation counting exists in `improvement_engine.py`. So the
   moment the priority-0 backfill lands, the engine would have been armed to
   rewrite weights on inflated confidence.

The research note's own recommendation was explicit: ship the dedup fix *only*
alongside an independence correction, "or with `allow_auto_apply` temporarily
set back to `false`." The correction has not shipped, so this is that.

**Expected effect.** No change to current weights - the engine had never fired.
What changes is what happens *next*: methodology moves on research grounds, and
the backfill can now land safely without arming an under-powered gate.

**What this does not mean.** Weights are not frozen. Changing a factor weight
because the literature or documented practice says a factor is worth more or
less - with the argument written down - is legitimate and expected. What is
ruled out is changing one because a three-point return series drifted.

**Re-enable when both hold:**
1. `improvement_engine.py` counts effective (non-overlapping) observations in
   its significance test, per item 3 of the research note.
2. The history holds substantially more genuinely independent observations than
   the 8 raw rows the current gate asks for.

**Backtest observation:** none - benched until 2027-02-11 per rule 5.

**Validated by:** `python -m pytest tests/ test_screener.py -q`.
`tests/test_governance.py` covers auto-apply gating in both states.

**Rollback:** set `allow_auto_apply: true` in `config.yaml` and revert rule 4.

---

## 2026-08-24 - The evidence base: five defects that made the observation count meaningless

**Area:** improvement engine - forward-return accrual, IC computation,
statistical significance. No factor weight, metric or threshold changed.

**Changed.** `improvement_engine.py`, five linked defects (CLAUDE.md priority 0):

1. **Horizon-aware reprocessing.** `compute_forward_returns()` skipped any date
   already in `performance_history.csv`. A snapshot was processed once, at 7
   days old, when only the 1-week return existed; `fwd_return_1m` was written
   `NaN` and the date was never revisited. Eligibility is now tracked per
   `(run_date, horizon)`, so a date is reprocessed as it ages into the next
   horizon.
2. **One snapshot per run date.** Every snapshot file was processed, so a day
   with thirteen runs appended the same ticker-date rows thirteen times.
3. **Effective observation counting.** `_effective_observations()` counts
   non-overlapping return windows by greedy interval scan. Every gate now reads
   this number instead of the raw row count.
4. **Weekend run dates excluded.** A Saturday snapshot prices off Friday's
   close and its "one week later" price is the following Friday's close - the
   Friday observation counted twice.
5. **The data loop now computes live IC.** `record_run_snapshot()` called only
   `compute_dispersion()` and `compute_forward_returns()`, never
   `compute_live_ic()`.

Plus one defect found while fixing these: the price cache is keyed on
`(start, end)` and `end` was the *current* date, so every revisited snapshot
would have become a fresh full-universe yfinance download. The fetch window is
now bounded by the horizon being measured.

**Evidence - a documented failure, demonstrated.** All five are measured facts
about the live files, not inferences:

| Claim | Measurement |
|---|---|
| Duplicate rows | `performance_history.csv` held 20,057 rows for 8,020 unique `(run_date, ticker)` pairs - **60% duplicates** |
| Absurd IC inputs | `live_ic_history.csv` recorded **6,539 "tickers"** for 2026-02-21 in an S&P 500 screener |
| Weekend dates | 5 of 16 run dates were Saturdays or Sundays |
| 1-month returns never accrued | **1 of 16** dates carried a `fwd_return_1m`, while `optimization_horizon` is `'1m'` |
| IC series frozen | 3 rows, all `1w`, all February 2026 - unchanged for **183 days** while the data loop ran successfully every weekday |

The independence correction implements item 3 of
`research/2026-08-10-ic-evidence-independence.md`, which predicted the raw count
overstates independence by ~2.35x. `tests/test_evidence_integrity.py` now
demonstrates the consequence directly rather than arguing it: against the
pre-fix code, `propose_weight_changes()` returns **`proposal_ready`** on eleven
IC rows that are two independent observations. That was the failure mode
CLAUDE.md's priority-0 "STOP" warned about, and it is now a failing test.

**Effect on the evidence base** (`scripts/repair_evidence_base.py`, idempotent):

| | Before | After |
|---|---|---|
| `performance_history.csv` | 20,057 rows, 16 dates | 5,528 rows, 11 dates |
| `live_ic_history.csv` | 3 rows, newest 2026-02-22 | **23 rows, newest 2026-08-14** |
| Observations at `1m` (the optimization horizon) | **0** | 6 raw, **2 effective** |
| `n_tickers` per IC row | 1,006-6,539 | 499-511 |

**Expected effect:** no ranking or score changes - nothing in the scoring path
was touched. What changes is what the engine can see and what it will act on.
The engine still correctly refuses to propose: 2 effective 1-month observations
against a gate of 8.

**On the honest rate of accrual.** This does not clear the gate soon, and the
fix makes that *more* visible rather than less. Genuinely independent 1-month
observations accrue at about one a month, so 8 of them is roughly six more
months of daily running. The previous behaviour would have reached "8
observations" much sooner and been wrong.

**`allow_auto_apply` stays `false`.** Condition (a) in the `config.yaml`
comment - effective-observation counting - is now met. Condition (b), a history
with substantially more independent observations than the gate asks for, is
not: there are 2. Rule 4 stands and this entry does not relax it.

**Validated by:** `python -m pytest tests/ test_screener.py -q` -> **590
passed, 0 failed** (baseline at session start: 560 passed, 0 failed).
`tests/test_evidence_integrity.py` adds 30 tests; **24 of them fail against the
pre-fix code**, verified by checking the old file out and re-running.

Three pre-existing fixtures had to be corrected, and the correction is itself
part of the finding: `tests/test_governance.py::_write_ic_history` generated
dates as `(i % 28) + 1`, so "n=60 observations" was 28 distinct January dates
*repeated twice* - a single overlapping cluster. `test_improvement_engine.py`
and `test_metric_evolution.py` used consecutive calendar dates. All three now
space dates 35 days apart so that a fixture claiming n observations constructs
n independent ones. **No assertion was weakened**; the fixtures were made to
build the evidence their assertions always claimed.

**Backtest observation:** none - benched until 2027-02-11 per rule 5.

**Applied by:** morning session (manual)
**Rollback:** `good/2026-08-21-0616`. Note that reverting restores the inert
engine *and* the inflated history; `scripts/repair_evidence_base.py` is
idempotent and can be re-run afterwards.

---

## 2026-08-24 (evening) - The screener refuses to fabricate data

**Area:** data integrity / what may be published
**Applied by:** owner-run session

**Changed:** `run_factor_engine()` in `run_screener.py` caught a failed network
probe, set `USE_SAMPLE = True`, and generated "sector-realistic sample values"
for the entire universe. It now **exits 2 with an explanation** unless the new
`--allow-synthetic` flag is passed. The opt-in path additionally prints
`*** THIS OUTPUT IS FABRICATED. DO NOT PUBLISH IT. ***`.

**Evidence - a documented failure, not a citation.** On 2026-08-06 the 02:00
data run executed with no network. It fabricated all 503 tickers and produced a
normal-looking 2.6 MB dashboard payload reporting `stocks_scored: 503,
avg_composite: 50.5`. `scripts/data-run.ps1` committed it. The only reason
invented stock scores did not reach the public site is that the push failed on
the same dead network.

Nothing in the output distinguished it from a real run: the payload was a
normal size, the run summary reported no issues, and the single tell was
`validation/data_quality_log.csv` reading "Network unavailable - using
synthetic data" 503 times. A caller who did not read that file had no way to
know.

**Why this is a methodology matter.** `CLAUDE.md` opens with "its credibility
is the product". A screener that silently emits fiction when its data source is
down is not robust, it is dishonest - and the failure is invisible precisely
when it matters most. Refusing is the correct behaviour; a missing run is
recoverable, a fabricated one that gets believed is not.

**What did NOT change:** no factor weight, metric, threshold or scoring formula.
`_generate_sample_data()` itself is untouched and still available for pipeline
testing, which is what it was written for - it is only no longer reachable by
accident.

**Expected effect:** none on any healthy run. A run with no network now fails
loudly instead of publishing invented numbers.

**Validated by:** `tests/test_no_synthetic_by_default.py`, 6 tests. Verified
red against the pre-fix file: all four content assertions fail on
`git show HEAD:run_screener.py`. Full suite 595 -> 596 passing; gates 2, 3 and
4 re-run by hand.

**Backtest observation:** none - benched until 2027-02-11 per rule 5.

**Rollback:** revert the guard in `run_factor_engine()`; the flag can stay.

**Noticed while doing this, not fixed:** `cli.py` defines a near-identical
argument parser that **nothing imports except `tests/test_cli.py`**.
`run_screener.py` has its own `parse_args()` at line ~100, and that is the one
that runs. The first version of this change added the flag only to `cli.py`,
where it was completely inert - caught because `--help` did not list it. Two
parsers that drift apart, one of them tested and dead, is a trap; they should
be reconciled.

---

## 2026-08-25 - Which runs are comparable to each other: the history gate

**Area:** run comparability / display thresholds (no scoring change)

**What changed.** New module `history.py`, consumed by `generate_dashboard.py`
as a `history` block in the payload. It builds the dashboard's first time
dimension from the snapshots the data loop already writes, and it introduces
two thresholds a reader is entitled to check:

| Constant | Value | What it decides |
|---|---|---|
| `MIN_RANK_CONTINUITY` | 0.50 | whether a run may join the history at all |
| materiality | measured p95 of run-to-run abs(rank change), 54 today | whether a move is shown as a mover |

**What did NOT change:** no factor weight, category weight, metric definition,
trap threshold or scoring formula. Composites and ranks are exactly as before;
this decides only which past runs are placed beside each other, and which
differences are large enough to surface.

**Evidence - the exclusion rule.** The snapshot directory contains a run,
`2026-07-28`, whose ranking bears no relation to its neighbours: Spearman
**0.016** against the preceding run and **-0.020** against the following one,
with valuation dispersion 17.2 against a trailing median of 23.9. It predates
`scripts/check_run_health.py`, so nothing blocked it. Diffed naively it reports
**411 of 501 stocks (82%) moving more than 50 ranks**. A "biggest movers" panel
built without a gate would have led with pure artifact.

Measured over all 19 consecutive pairs in the directory, the 17 clean pairs
span **0.882 to 1.000** - the lowest being a 12-day gap, with a 29-day gap
still at 0.951 - and the only two breaks are the pair either side of
`2026-07-28`. **Any threshold between 0.05 and 0.87 classifies every observed
run identically**, so 0.50 sits in the middle of an empty region rather than
being fitted to one run.

**Evidence - why not the existing dispersion rule.** The first implementation
reused `check_run_health`'s "dispersion >20% below the trailing median". On the
real directory it excluded **16 of 20 runs**. Two causes, both worth recording:
risk-score dispersion has drifted legitimately from 26.7 (February) to 19.5
(August), and a history that baselines only on *kept* runs freezes its own
reference, so one exclusion cascades into excluding everything after it.
Dispersion remains correct at publish time, where the pipeline maintains a
baseline over every run. It is the wrong gate for judging comparability
*between* runs.

**Evidence - the materiality threshold.** Pooled over 13 consecutive clean
pairs (6,515 ticker-pairs), the distribution of absolute rank change between
runs is p50 **7**, p90 **36**, p95 **54**. Moves below that are ordinary
variation, so the panel surfaces only moves beyond p95 and says so on screen
with the sample size. The number is recomputed from the history at each build
rather than frozen.

**Evidence - round-trip flagging.** MNST's `return_12_1` percentile read 97.1
on 08-20, **2.9** on 08-21 and 08-24, then 97.1 again on 08-25, while its price
went 47.5 -> 48.9. A momentum score cannot cross 94 percentile points and back
on a 3% price move; the twelve-month return failed to compute for two runs.
Crucially it is **not** NaN - `factor_engine` correctly excludes missing
metrics via `na_option="keep"` and the `has_data` mask - so it is a *computed*
value from bad price history, and nothing downstream can distinguish it from a
real collapse.

On the 2026-08-25 run, **all 10** material one-day movers were excursions that
returned to base; over ~1 month, **169 of 193** were genuine trends. Movers
matching that signature are labelled `round-trip` rather than hidden, and the
default comparison is the ~1-month window rather than the previous run.

**Expected effect.** No stock's score or rank changes. The dashboard gains a
movers panel, a rank-delta column and a per-stock rank history. Two of 20
stored runs are excluded from the history, and both exclusions are printed on
the page with their reason.

**Validated by:** `tests/test_history.py` (31 tests), including a regression
that fails if `2026-07-28` ever rejoins the series and one that fails if the
gate becomes over-eager and rejects most real runs - the failure mode the first
implementation actually had. Plus `tests/test_dashboard_js.py` (12 tests).
Suite 596 -> 627, no pre-existing failures.

**Backtest observation:** none - benched until 2027-02-11 per rule 5. None of
the numbers above are forward returns or ICs; they are properties of the stored
snapshots, so rule 4 does not apply either.

**Rollback:** delete the `history` key from `dashboard_json` and the
`sec-changed` section; nothing else reads `history.py`.

**Open defect found while doing this, not fixed.** The MNST and FCX round-trips
are a real data-quality bug: a metric whose inputs fail transiently is scored
at an extreme percentile rather than being treated as missing. That silently
moves a stock ~100 ranks and, unlike a NaN, is invisible to every existing
check. Worth its own session - the movers panel is now the instrument that
makes it visible.

> **Diagnosed and fixed 2026-08-26 (entry below).** The cause was not a
> transient failure: Yahoo's MNST series mixes pre- and post-split prices.
> Note also that this entry has the direction backwards - the 97.1 reading
> was the artifact, not the 2.9 one.

---

## 2026-08-26 - A price series that mixes two split scales is refused, not scored

**Area:** metric definitions (momentum, risk) / data integrity

**Changed.** `factor_engine.check_price_series_integrity()` is new and runs on
every ticker's 13-month price history. When the series is internally
inconsistent across a declared stock split, the eight metrics derived from it
are withheld (set NaN) rather than computed:

| Category | Withheld | Kept |
|---|---|---|
| momentum | `return_12_1`, `return_6m`, `jensens_alpha` | `proximity_52w_high` |
| risk | `volatility`, `beta`, `sharpe_ratio`, `sortino_ratio`, `max_drawdown_1y` | - |

Also withheld: `avg_daily_dollar_volume`, so the name drops out of the model
portfolio's liquidity filter. `price_latest` is deliberately **kept** - it is a
single point from the most recent bar, `info["currentPrice"]` takes precedence
over it everywhere it is used, and the defect is in relationships *between*
prices at different dates, which is exactly what the withheld metrics measure.

No weight, threshold or scoring formula changed. Every stock with a sound price
series scores identically to yesterday.

**Evidence - the documented failure.** Yahoo's 13-month series for MNST
alternates between pre- and post-split prices across its 2026-08-11 2:1 split:

```
2026-08-05    94.46      <- unadjusted
2026-08-06    47.08      <- adjusted
2026-08-07    90.36      <- unadjusted
2026-08-11    45.53      <- split date
```

`auto_adjust=True` and `auto_adjust=False` return **byte-identical** values, so
no adjustment was ever applied. From `runs/83c9e2e2dd48/00_raw_fetch.parquet`
(today's live run) the pipeline read `price_1m_ago = 93.49` (an unadjusted July
close) and `price_12m_ago = 62.30` (an adjusted 2025 close), giving

    return_12_1 = (93.49 - 62.30) / 62.30 = +0.5006     -> 97th percentile

against a true split-adjusted value of

    return_12_1 = (46.74 - 62.30) / 62.30 = -0.2497     -> 3rd percentile

MNST was published at momentum 71.5 and rank 360 on that basis. The error is
worth roughly **110 composite ranks**, and it was live on the public site.

**Evidence - calibration, measured 2026-08-26.** The check is exact rather than
heuristic: it uses the split ratio Yahoo itself reports, and asks whether any
day's close-to-close price ratio sits near `1/k` or `k`. Two numbers set it:

- **Arming floor, 25%.** Over **137,313 ticker-days** (503 S&P 500 names, 13
  months) p99.9 of |daily return| is **17.2%** and only **21 days in the whole
  sample** exceed 30%. A ratio implying a jump smaller than 25% cannot be told
  apart from ordinary trading, so it is left alone. This is what stops the
  small spin-off "ratios" Yahoo also reports as splits (SPGI 1.057, HON 1.061,
  CMCSA 1.067, FDX 1.241, BDX 1.272) from flagging every routine down day.
- **False-positive rate, zero.** Run against **all 17 real S&P 500 split events
  of the previous 13 months**: 11 were large enough to arm the check, and it
  fired on exactly one - MNST - passing AMCR, BDX, BKNG, CVNA, CMCSA, CRWD, DD
  (twice), FDX, HON (twice), KLAC, NFLX, SPGI, NOW and TPL, plus volatile
  controls including MRNA's genuine +177% single-day move.

**Why withhold rather than repair.** MNST's series flips scale on **seven**
separate days (2026-07-20, 07-23, 07-31, 08-03, 08-06, 08-07, 08-11), so there
is no single factor that puts it right. Withholding routes the problem into
machinery that already exists and is already trusted: `na_option="keep"` plus
the `has_data` mask in `compute_category_scores` renormalises the surviving
weights, so a missing category is neutral - the stock neither gains nor loses
from it.

**The synthesis finding - what this says about the screener as a whole.** The
eight categories are not eight independent bets. **Momentum and risk together
are 23% of composite weight (13 + 10), and every metric in both is derived from
one `Ticker.history()` call per stock.** Nothing checked that call's output for
internal consistency, so a single upstream defect could - and did - corrupt
almost a quarter of the composite for a name while every existing guard passed
it: `check_run_health` saw 100% price coverage and normal dispersion, and
winsorization *hid* the severity rather than catching it (MNST's raw
`volatility_1y` was **1.77**, capped to 0.845, which merely made Monster
Beverage look as volatile as SMCI).

A second, smaller coherence finding, now pinned by a test: momentum's only
non-price metric, `proximity_52w_high`, carries
`metric_weights.momentum.proximity_52w_high: 0` as a Phase 11 candidate. So on
paper a rejected series costs momentum 3/4 of its inputs; in practice the
renormalised weight sum is zero and the category goes NaN. **A rejected price
series costs a stock two entire categories, not one and a fraction.**

**Blast-radius guard.** Because withholding is now possible, a Yahoo-side change
that rejected the universe would publish a screener with 23% of the composite
blank, and dispersion could not catch it (with most stocks NaN it is computed
over whatever survives). `check_run_health.py` gains
`MIN_CATEGORY_COVERAGE = 0.90`: a run fails if under 90% of stocks have a
momentum or a risk score. One rejected name in 502 passes; fifty do not.

**Correction to the record.** `NIGHTLY_LOG.md` 2026-08-25, `history.py`'s
`round_trip_tickers` docstring and priority 1.5 in `CLAUDE.md` all recorded
this defect the other way round - that MNST's 2.9 percentile reading on 08-21
and 08-24 was the artifact and 97.1 was correct. **It is the reverse:** 08-21
and 08-24 were the two runs that got MNST right. The round-trip detector
shipped on 08-25 was nonetheless correct to flag it, and correct about why - a
round trip in the ranking is evidence of a data artifact somewhere, whichever
end of it is wrong. `history.py` and `CLAUDE.md` are corrected in this commit.

**Expected effect.** One stock of 502 (MNST) loses its momentum and risk scores
until Yahoo's series is repaired, and drops out of the model portfolio's
liquidity filter. Its `Composite_Confidence` falls - measured on a synthetic
universe, 80.0 -> 61.8 for the same stock with and without the eight metrics -
so the loss is visible to a dashboard user without any new UI. Its composite
moves by a couple of points, not tens, because renormalisation is neutral by
construction. No other stock is affected. Expect roughly **one name a year**:
17 split events per year in this universe, of which this is the first observed
failure.

**Validated by:** `tests/test_price_series_integrity.py` (21 tests) and six new
tests in `tests/test_run_health.py`. Suite **647 -> 668**, no pre-existing
failures and none introduced. End-to-end against the live feed: MNST's eight
metrics come back NaN with `proximity_52w_high` (0.971), `ev_ebitda` (32.24)
and `roic` (0.248) intact, while KO as a control is unchanged.

**Backtest observation:** none - benched until 2027-02-11 per rule 5. Nothing
above is a forward return or an IC, so rule 4 does not apply either; the
evidence is a demonstrated failure plus a distributional measurement over
stored and live price data. MNST's forward returns in
`improvement/performance_history.csv` were checked and are **not** polluted
(max 15.9%), so the evidence base needed no repair.

**FCX was not the same defect - and was not a defect.** The 08-25 entry cited
FCX's growth score (68.3 -> 42.5 -> 68.3) alongside MNST as the same bug. It is
not. On 2026-08-24 FCX's `forward_eps_growth` and `peg_ratio` were genuinely
**NaN** - the fetch did not return them - and `compute_category_scores`
correctly renormalised growth over the remaining three metrics, giving 42.5.
That is the missing-data path working exactly as designed, and the honest
number for that day. So priority 1.5 cited two cases: one real scoring bug,
fixed here, and one instance of correct behaviour.

What FCX does show is a **presentation** gap rather than a scoring one: a stock
whose category score moves 26 points because two of five inputs went missing
appears in the movers panel indistinguishably from one that moved on new
information. `Composite_Confidence` already falls, so the information is
present but not adjacent to the move. That is a product question for a Tuesday,
not a defect, and it is recorded here so the next session does not go looking
for a bug that is not there.

**Known limit, not fixed.** The check only speaks about splits Yahoo declares.
A corrupted series whose split record is missing entirely would pass. The
obvious generic detector - "more than one +-30% day in 13 months", which in
this sample separates MNST (7 days) from every other name (at most 1) - was
**not** shipped as a gate, because 13 months cannot rule out a genuine crash
producing repeated 30% days. It is recorded here so a future session can test
it against a wider window rather than rediscover it.

**Rollback:** `good/2026-08-25-0625`. Removing `check_price_series_integrity`'s
call site in `factor_engine.py` restores the previous behaviour exactly.

**Applied by:** morning session (manual)

---

## 2026-08-26 (evening) - The model portfolio leaves the dashboard; stocks gain a plain-English "about"

**Area:** dashboard surfaces / payload composition. **No scoring change.** No
weight, threshold, metric definition, or trap rule moved. Composite scores and
ranks are byte-identical before and after; this entry exists because the
Methodology text and the published payload both changed, and because a future
session must be able to find out why a surface disappeared.

**Applied by:** owner-directed session (interactive), owner request 2026-08-26.

### Changed - 1. The Model Portfolio surface is gone

Removed from the dashboard: the `Model Portfolio` section, the `Portfolio
Sector Allocation vs S&P 500` chart, `renderPortfolio()`,
`renderSectorAlloc()`, the `portfolio` payload key, and the `spx_weights` key.
Methodology text and AI-chat context updated to speak of the *ranking* rather
than a portfolio. `How Stable Is the Portfolio?` is now `How Stable Is the
Ranking?` - which is what that chart always measured (top-20 by composite via
`run_weight_sensitivity(..., top_n=20)`, never the constructed portfolio).

**Kept deliberately:** `portfolio_constructor.py`, the `08_model_portfolio`
artifact, the `ModelPortfolio` Excel sheet, and the `in_portfolio` snapshot
column. `plan/dashboard-inventory.md` warned that
`improvement_engine.record_run_snapshot()` computes **turnover** from
`in_portfolio`, so deleting construction outright would have quietly damaged
the evidence base. That warning was checked and found correct.

**Evidence.** Three findings, each measured rather than asserted:

1. **The panel carried no information `table_data` did not already hold.**
   Every field in a holding (`ticker`, `company`, `sector`, `composite`, the
   eight category scores, `vt`, `gt`) exists in `table_data` under a different
   case. The set difference is empty. It was a renamed, row-filtered copy.

2. **It did not answer "how much".** `plan/dashboard-north-star.md` names four
   questions, the fourth being position sizing, so removing the only
   portfolio-shaped surface looked like it might cost the tool an answer. It
   does not: the holdings payload **carries no position weights at all**. The
   sizing logic exists in `portfolio_constructor.py` and the Excel sheet, and
   was never exposed to the dashboard. Question 4 was already unanswered there.

3. **The owner's stated reason - that it wasted space - is not true, and the
   real reason is better.** Measured: `portfolio` was 9,681 bytes of a
   3,373,395-byte payload, **0.29%**. Removing it saves nothing. It was removed
   because a fixed 25-name sector-capped list published on a public site is the
   closest this tool came to emitting a recommendation, which contradicts the
   governing line in `CLAUDE.md`: *decision support, not a recommendation
   engine*. A ranking a reader sorts and filters is a screen. A named portfolio
   is advice.

**Top 5 was verified, not assumed.** It had been reading
`D.portfolio.holdings.slice(0, 5)`. It now filters `table_data` for trap-free
names and sorts by rank. On the live 2026-08-26 data both paths give
`HST, EXPE, APA, EIX, CF` - the sector cap is 8-of-25 and cannot bind on five
rows. The trap exclusion was preserved; dropping it would have promoted a
flagged name into the headline five.

### Changed - 2. Business descriptions in the stock drilldown

`factor_engine._fetch_single_ticker_inner()` now captures
`longBusinessSummary`, and the drilldown renders it under the score cards as an
`About` block with the company's specific industry, a 4-line clamp with a
"Show more" toggle, and an attribution line.

**Evidence.** The dashboard could score a company across 44 metrics but could
not tell a reader what it sold. For the investment-club audience that is a
teachability gap, not a polish item: a student looking at `APA` at rank 3 has
no way to learn it is oil and gas exploration without leaving the tool.

**Cost, measured rather than estimated:**

- **API: zero.** The field rides the `.info` dict `_fetch_single_ticker_inner`
  already pulls. A second endpoint would have multiplied per-ticker requests on
  a loop already losing 10-25% of tickers to Yahoo rate limits - that would
  have traded evidence accrual for prose and was not acceptable.
- **Payload: +0.71 MB raw (~+21%), ~+60 KB gzipped (~+8%).** Sampled across 8
  tickers the summaries average 1,421 characters; prose gzips ~11.6x against
  the payload's overall 4.2x. Pages serves gzip, so raw size overstates the
  cost by an order of magnitude here.

**It is display-only and must stay that way.** Never scored, ranked, or fed to
a metric. `test_description_is_not_scored` asserts it never appears in `raw` or
`pct`. It is provider text rendered verbatim with its source named, for the
same reason every other number on the page shows its provenance.

**Expected effect:** none on ranking. On the product: the drilldown answers
"what is this company?" without leaving the page. The `about` field is empty
for every stock until the next data run fetches it - the field did not exist in
the raw parquet before tonight, so it populates at the 02:00 run on 2026-08-27.
`industry` populated immediately (501/502) because it was already being
fetched and merely unused.

**Validated by:** `tests/test_dashboard_surfaces.py`, 30 tests. **29 of the 30
fail against the pre-change code** (run in a detached worktree at `9bed64f` to
confirm); the one that passes both ways is the guard asserting the
defensibility section survived. Full suite 706 passed, up from 676, no
regressions. Rendered and driven in a browser: no console errors, portfolio
section absent from the DOM, Top 5 renders five cards, and the About block
verified across all three data shapes (long text - block and toggle shown;
short text - block shown, toggle hidden; missing - block hidden).

**One real bug was found by rendering it rather than reading it.** The first
cut measured `scrollHeight > clientHeight` inside `renderAbout()`, which runs
while the modal is still `display:none`. Both heights read 0, so "Show more"
was hidden on every stock and long descriptions were permanently truncated with
no way to expand. Fixed by deferring the measurement to
`requestAnimationFrame`; `test_about_overflow_is_measured_after_layout` pins
it. A static read of that code looks correct, which is the point.

**Rollback:** `good/2026-08-26`. The two changes are independent and can be
reverted separately: the About block is confined to `renderAbout`/`toggleAbout`
plus the `_about`/`_industry` merge, and the portfolio removal is confined to
`generate_dashboard.py` - no pipeline or scoring code was touched by either.

## 2026-08-28 - The dashboard showed weights the scores were never multiplied by

**Area:** methodology reporting - `effective_weights.json`, the stock drilldown,
`SCREENER_OVERVIEW.md`. **No scoring change.** No weight, threshold, metric or
formula moved; every stock ranks exactly as it did before this entry. What
changed is what the tool *says* it did.

**Changed:**

1. `run_factor_engine()` now hands the regime-adjusted factor weights back to
   `main()`, and `RunContext.save_effective_weights()` records them - plus
   `base_factor_weights` and a `factor_weights_adjusted` flag.
2. `generate_dashboard.prepare_dashboard_data()` reconciles the recorded
   weights against the published contributions before publishing, and refuses
   to publish weights that do not reproduce them.
3. The drilldown displays **per-stock** effective weights - after both the
   run-level regime adjustment and the per-stock renormalisation - and
   explains, in prose, any gap against the Methodology page.
4. `SCREENER_OVERVIEW.md` now states that its printed weights are configured
   defaults, names the two rules that move them, and says where to see what a
   run actually used.

**Evidence:** a demonstrated, live, user-facing failure - not a citation, and
not this system's own IC series. Rules 4 and 5 do not bite: nothing here was
justified by a return number or a backtest.

The drilldown prints its arithmetic to the reader: `Score: 65.3/100 x 13% =
9.76 pts`. Measured against `dashboard_data.js` as served from `main` on the
morning of 2026-08-28, that equation was false. 65.3 x 13% is 8.49.

Solving `contrib / score` across the 491 stocks with all eight categories
populated recovers the weights the composite was really built from:

| Category | Published | Actually used |
|---|---|---|
| Valuation | 22 | **20.05** |
| Momentum | 13 | **14.95** |
| the other six | unchanged | unchanged |

Those are exactly a LOW VOL regime: `13 x 1.15 = 14.95`, the 1.95pp funded out
of Valuation, per `adjust_momentum_weight()`. The implied weights sum to
100.000.

**Root cause.** `adjust_momentum_weight()` returns a deep copy of the config.
`run_factor_engine` does `cfg = adjust_momentum_weight(...)`, rebinding a
*local* name, so the adjustment never reached `main()` - and
`ctx.save_effective_weights(cfg)` is called from `main()`. The
revisions/investment auto-disables assign into the shared dict
(`cfg["factor_weights"] = ...`) and therefore did propagate, which is precisely
why only momentum and valuation were wrong while the other six were right. The
file has been named `effective_weights.json`, with the docstring "the effective
weights", the whole time.

**Blast radius, counted rather than estimated:** of 4,016 (stock, category)
cells in the live payload, **1,051 displayed arithmetic that did not hold** -
momentum wrong for 498 of 502 stocks, valuation for 501 of 502, plus 52 cells
across 11 stocks from the second cause below. After the fix: **0 of 4,002.**

**The second cause, found alongside it.** When a category cannot be scored for
a stock, `compute_factor_contributions` drops it and renormalises the
survivors. The page showed the universe weight regardless. MNST - whose price
series the 2026-08-26 split-integrity check rejects, removing Momentum and Risk
- displayed "22% weight -> 20.64 pts" against a quality score of 70.43. The
drilldown now shows MNST's own ~28.4% and says why.

**Expected effect:** no ranking movement of any kind. The published
`weights.factor_weights` changes from the configured defaults to the run's real
weights, so the figure a reader sees next to Momentum moves 13% -> 15.0% in a
low-vol regime. The AI chat's system prompt reads the same key and stops
telling users the wrong number.

**Why this matters more than a display bug.** The tool's claim is not that its
numbers are good; it is that they are *checkable*. "Decision support, not a
recommendation engine - show why, with sources and uncertainty visible."
A student who checked the one worked example on the page found it did not add
up, and had no way to tell whether the weight or the score was wrong. That is
the credibility product failing in the exact place it is most on display.

**Validated by:** `tests/test_weight_transparency.py`, 34 tests. The
reconciliation guard reproduces the live case: given contributions built at
14.95% and weights recorded as 13%, it recovers 14.95 and 20.05 to within
0.02pp and flags the run. `TestPublishedPayloadAddsUp` asserts `score x
published weight = published contribution` for every stock and category,
including a stock with two categories withheld. End-to-end against the real
2026-08-28 run: the guard fired, printed both corrections, and the republished
payload reconciles on all 4,002 cells.

**A note on the fallback.** The reconciliation *derives* weights from the
scored rows when the recorded ones disagree. That is a repair path, not the
design - the fix is at source, in the pipeline. It exists so that old run
directories, every one of which records 22/13, republish truthfully, and so
that a future divergence is loud rather than silent. It declines to guess on a
universe under 20 rows and leaves the recorded weights alone.

**Applied by:** morning session (manual).

**Rollback:** `good/2026-08-27`. Self-contained: `run_screener.py` (the
handback plus the overview wording), `run_context.py` (the recorder), and
`generate_dashboard.py` (the guard plus the display). No scoring code was
touched, so a revert changes no rank.

## 2026-09-01 - The screener clipped values it then ranked, and published the clipped number

**Area:** scoring pipeline (pre-rank data treatment); public metric display.

**Changed:** `winsorize_metrics()` is removed. It ran immediately before
`compute_sector_percentiles()` in **four** places - `run_screener.py:1339`,
`factor_engine.py:3429` (the module's own end-to-end path), `backtest.py:309`
and `run_audit.py:221` - and clipped the top and bottom 1% of every one of the
44 metrics onto a single boundary value. It is replaced by
`factor_engine.flag_metric_outliers()`, which reports the same tails into the
data-quality log and **does not modify the frame**. Config key
`data_quality.winsorize_percentiles` is renamed `outlier_report_percentiles`
(the old name is still read as a fallback, and still accepted by `schemas.py`,
so an older `config.yaml` keeps working).

**Evidence.** Three independent lines, none of them a backtest or an IC.

1. **It could not have helped - this is a proof, not an estimate.**
   `compute_sector_percentiles()` is `Series.rank(pct=True)`. A rank transform
   is invariant under *any* monotone transform of its input. Winsorizing is
   monotone, so it cannot change a single ordering. It is not monotone
   *injective* - it maps the whole tail to one number - and that is the only
   effect it can have: distinct values become ties, which `rank` then resolves
   to a shared average rank. Locked down by
   `tests/test_no_winsorization.py::TestRankIsInvariantToMonotoneTransforms`,
   which shows an exponential rescale of the inputs leaves every percentile
   identical, while clipping four tail values collapses four distinct ranks
   onto one and leaves the rest of the distribution untouched.

2. **A demonstrated, user-facing failure on the live public site.** Measured on
   the published `dashboard_data.js` from the 2026-09-01 02:00 run: **301
   (stock, metric) cells across 33 continuous metrics, touching 159 of 502
   stocks**, carried a clipped value rather than the fetched one - and `raw` is
   what the drilldown shows the reader. The flagship case, with true figures
   fetched from the same source the screener uses:

   | Ticker | Published | True | Understated by |
   |---|---|---|---|
   | NVDA | $2,802.0B | $5,331.2B | $2,529B (47%) |
   | AAPL | $2,802.0B | $4,624.2B | $1,822B (39%) |
   | GOOGL | $2,802.0B | $4,150.2B | $1,348B |
   | GOOG | $2,802.0B | $4,102.0B | $1,300B |
   | MSFT | $2,802.0B | $3,766.9B | $965B |
   | AMZN | $2,802.0B | $2,802.0B | - (the survivor clipped onto) |

   Six of the largest companies in the world were published with one identical
   market capitalisation. For a tool whose credibility is the product, and
   whose second audience is students, that is not a rounding issue.

3. **It hid data errors - already documented in this file.** Changelog
   2026-08-26: MNST's corrupt `volatility_1y` of **1.77** was clipped to
   **0.845**, "which merely made Monster Beverage look as volatile as SMCI".
   An implausible number is the signal that a feed has broken; clipping deleted
   exactly that signal. Reporting the tails preserves it, which is why the
   replacement logs rather than discards.

**Scoring effect, measured, and deliberately not overstated.** Because ranking
is invariant, no *ordering* changes; what changes is the resolution of the ties
winsorization manufactured. On the same published run, **58 (metric, sector)
tie groups collapsed two or more stocks onto a single percentile**. The largest:
4 Energy stocks shared one `beta` rank in a 21-stock sector, spanning **14.3
percentile points**; 5 Utilities shared one `volatility` rank (12.9 pp); 6
Information Technology names shared one `return_6m` rank and one `beta` rank
(6.8 pp each). Those stocks now receive their own ranks. Composite movement is
correspondingly small - a single metric inside a 5-22% category weight - so the
top of the ranking is not expected to reorder much. The defect being fixed is
mostly one of *published truthfulness*, and secondarily of rank fidelity.

**What this does NOT change, so it is not assumed away later:** `metric_clamps`
stays exactly as it is. That is a different mechanism with a different argument
- a domain judgement that a forward EPS growth above 150% is not a credible
input - and on this run it is not even binding (observed maxima 0.978 against a
1.50 bound, 0.583 against 1.00). Whether a non-credible value should be clamped
or withheld as NaN is a real question and is left open, not answered here.

**Expected effect:** every published `raw` value equals the value fetched.
Ranks are unchanged except inside the 58 collapsed tie groups, whose members
separate. No category weight, metric weight or threshold moved.

**Validated by:** `tests/test_no_winsorization.py`, 18 tests, including the
exact regression - the six largest US companies must keep six distinct market
caps and six distinct size percentiles. Two of those tests are structural
guards: an AST walk asserting no module in the scoring path *calls* a
winsorizing function, and a second asserting no non-docstring string in those
modules still *tells the reader* it winsorizes. Both fail against the
pre-change code (5 offending calls; 32 offending user-facing strings), and the
second is what caught 19 stale per-metric "Winsorize 1/99 pctile" descriptions
in `run_audit.py` and the fourth call site in `factor_engine.py` that the first
pass of this change had missed. Full suite **872 passed**, up from a session
baseline of 853, no failures.

**Docs corrected in the same commit,** because they asserted the false
rationale: `SCREENER_OVERVIEW.md` Step 2 (regenerated from `run_screener.py`,
which is its source) previously read "Extreme outliers can distort rankings" -
they cannot, for a rank-based screen; `Multi-Factor-Screener-Blueprint.md`
(volatility/beta rows and the "Winsorization Applied" note); `README.md`;
`config.yaml`. The dated audit reports (`FORENSIC_AUDIT_REPORT.md`,
`INSTITUTIONAL_AUDIT_REPORT*.md`, `HARDENING_REPORT.md`,
`HEDGE_FUND_REVIEW_FINDINGS.md`, `IMPLEMENTATION_PLAN.md`) were left alone on
purpose: they are records of what was true when written.

**One consequence to expect.** `cache/factor_scores_*.parquet` stores the fully
*scored* frame, so every cached file written before today still holds clipped
values, and a warm cache hit returns them without re-scoring. Two independent
mechanisms guarantee the next data run does not reuse one, so the fix reaches
the live site on 2026-09-02:

- The cache key includes a hash of `data_quality`, and renaming the config key
  moved it from `19c853468405` to `2bde439e06ad`. `_find_latest_cache()` filters
  on that hash, so the pre-fix files are unreachable - a cold start regardless
  of age. This is the binding one.
- Independently, `factor_scores` is bounded by the price tier
  (`price_data_refresh_days: 1`) and `cache_is_usable()` is exclusive
  (`age < max_age`), so only a cache written *today* is reusable anyway.

If the published megacap market caps are still identical after the 2026-09-02
run, both of those failed and that is the thing to investigate.

**Applied by:** morning session (manual).

**Rollback:** `good/2026-08-31-0617`. The change is confined to
`factor_engine.py`, `run_screener.py`, `backtest.py`, `run_audit.py`,
`config.yaml`, `schemas.py`, the docs above, and the test suite.

---

## 2026-09-02 - The risk category was 30% momentum wearing a risk label

**Area:** metric weights (`risk` category)

**Changed:** `config.yaml -> metric_weights.risk` and the matching defaults in
`schemas.py`:

| Metric | Was | Now | What it measures |
|---|---|---|---|
| `volatility` | 30 | **42.86** | dispersion (total risk) |
| `beta` | 20 | **28.57** | dispersion (systematic risk) |
| `max_drawdown_1y` | 20 | **28.57** | dispersion (tail risk) |
| `sharpe_ratio` | 15 | **0** | (return - rf) / volatility |
| `sortino_ratio` | 15 | **0** | (return - rf) / downside deviation |

The three survivors are the old 30/20/20 renormalised over 70, so their
relative emphasis is **unchanged**. Rebalancing among the dispersion metrics
would be a second claim this change does not make and did not research.

Sharpe and Sortino are **not deleted**. They remain in `METRIC_COLS` and in
`CAT_METRICS["risk"]`, are still computed, and still appear on each stock's
detail page - weight-0 candidates, the same treatment `proximity_52w_high`
and `peg_ratio` already get. They are informative; they are not risk.

**Evidence:**

*1. Measured on this screener's own published output.* Both ratios are built
in `factor_engine.py` from the same numerator - `sharpe_ratio` at :1923 is
`(return_12m - rf) / volatility`, `sortino_ratio` at :1946 is
`(return_12m - rf) / downside_deviation`. Across the S&P 500 the
cross-sectional spread in trailing returns is far wider than the spread in
dispersion, so that shared numerator dominates both. Spearman correlations on
the metric percentiles published on `main` (N = 498-499):

| Pair | 2026-08-31 | 2026-09-01 | 2026-09-02 |
|---|---|---|---|
| `sharpe_ratio` ~ `sortino_ratio` | +0.993 | +0.994 | +0.993 |
| `sharpe_ratio` ~ `return_12_1` | +0.940 | +0.940 | +0.944 |
| `sortino_ratio` ~ `return_12_1` | +0.936 | +0.933 | +0.940 |
| **`sharpe_ratio` ~ `volatility`** | **+0.029** | **+0.032** | **+0.025** |

Three consecutive runs, essentially identical, and mechanically necessary
rather than incidental. The category scored five metrics that were three
distinct things: two of the five were each other (+0.993), and both were the
momentum signal (+0.94) rather than a risk measure (+0.03).

At category level this made **momentum ~ risk = +0.516**, the largest of the
28 pairs in the 8x8 category-score matrix - larger than valuation~growth
(-0.349) or size~valuation (+0.337). Recomputing the risk score on dispersion
alone takes it to **+0.150**.

*2. A demonstrable user-facing consequence.* On the 2026-09-02 run **SNDK
published a risk score of 31.1 alongside a momentum score of 94.2**. Scored on
dispersion alone its risk score is **1.6**. The same pattern held for MRNA
(34.7 -> 6.8), VRT (29.1 -> 3.2), FIX (37.5 -> 12.0), MU (41.6 -> 17.2) and
WDC (39.9 -> 15.7) - every one a high-momentum name. The public site was
telling a student that a violently volatile stock was mid-pack on risk,
*because it had gone up*. For a tool whose stated purpose is to be teachable,
a category that does not mean what its name says is the defect.

*3. The documentation asserted the opposite, and was wrong.*
`SCREENER_OVERVIEW.md` justified the design with "Five metrics give a more
complete risk picture than two." A +0.993 correlation between two of the five
refutes that directly. The generator text in `run_screener.py` has been
rewritten rather than softened.

*4. Documented professional practice.* Institutional risk models measure risk
with dispersion, never with return/risk ratios. The **Barra US Equity Model
(USE4)** builds its Residual Volatility style factor from daily standard
deviation, cumulative range and residual sigma; Beta is its own descriptor.
**MSCI Minimum Volatility** indexes optimise against those Barra BETA and
RESVOL exposures, leaving them unconstrained while constraining every other
style factor to +/-0.25 sd. No index provider selects for low risk with a
Sharpe ratio. (The specific USE4 descriptor weights - 0.74 DASTD + 0.16 CMRA
+ 0.10 HSIGMA - come from a **secondary** source; the primary MSCI PDF was not
text-extractable in this session, so treat those decimals as indicative. The
substantive point, that the descriptors are all dispersion measures, is not in
doubt.)

*5. Published literature.* The cross-sectional risk effects are documented on
dispersion measures: **Ang, Hodrick, Xing and Zhang (2006), "The Cross-Section
of Volatility and Expected Returns," *Journal of Finance* 61(1), 259-299** -
idiosyncratic volatility, quintile 1-minus-5 spread over **1%/month**, robust
at **-0.63%/month, t = -3.30** excluding the smallest growth firms; and
**Frazzini and Pedersen (2014), "Betting Against Beta," *Journal of Financial
Economics* 111(1), 1-25** - selection on **beta**, BAB factor Sharpe **0.78**
(1926 - March 2012). Note what Frazzini and Pedersen do with the Sharpe ratio:
they use it to *evaluate the resulting portfolio*, not to rank the
cross-section. That is the correct use of the statistic, and it is the use this
screener was not making of it.

**Expected effect:** momentum ~ risk category correlation +0.516 -> +0.150.
Composite ranking Spearman **0.990** against the old ranking; median absolute
rank change **10 places**, p90 **35**, max **83**; **3 of the top 50 change**
(out: DELL, FOX, STLD; in: ADBE, CB, EXE). High-momentum, high-volatility
names fall in the risk category and therefore slightly in composite; genuinely
low-dispersion names rise. Nominal category weights are untouched - but the
*realised* exposure moves, because roughly 3% of composite that was labelled
risk was behaving as momentum. Momentum's true weight falls back toward its
stated 13-15% and risk's rises toward its stated 10%.

**What deliberately did NOT change:** the eight category weights. The
measurement says the risk category was mismeasuring risk, not that risk
deserves more or less of the composite. Re-deciding the category weights is a
separate question needing its own research, and doing both at once would make
neither attributable.

**Validated by:** `tests/test_risk_category_independence.py`, 13 tests. Three
of them (`test_return_over_risk_ratios_carry_no_scoring_weight`,
`test_only_dispersion_metrics_are_scored`,
`test_overview_no_longer_claims_five_risk_metrics`) were confirmed to **fail
against the pre-change config** before being trusted. Four more reproduce the
mechanism deterministically on a synthetic cross-section built so volatility
is independent of return by construction, so the finding does not depend on
one day's live data. Full suite 882 -> 895 passing, same single pre-existing
failure (`test_parquet_roundtrip`).

`tests/fixtures/golden_scores.parquet` was regenerated. Before regenerating,
the golden diff was inspected to confirm it was confined to `risk_score` and
downstream: all 50 preceding columns (Ticker, Sector and every one of the 44
metrics) compared **equal**. No raw metric value moved.

**No backtest number and no figure from `live_ic_history.csv` appears in this
entry** (rules 4 and 5). The `1m` optimization horizon currently holds **3
effective observations** against a gate of 8; it will be a long time before it
can speak to this, and the argument does not need it.

**Applied by:** morning session (manual), synthesis day.

**Rollback:** `good/2026-09-01-evening`. The change is confined to
`config.yaml`, `schemas.py`, the two documentation blocks in
`run_screener.py`, `tests/fixtures/golden_scores.parquet`, and the new test
module.

### Confirmed 2026-09-09 — the predicted effect landed, and overshot in the right direction

Seven days of live running later, measured on the 2026-09-09 02:00 run
(N = 501, `improvement/snapshots/2026-09-09_8d92af6b7208.parquet`):

| Quantity | Before (2026-09-02) | Predicted | **Measured 2026-09-09** |
|---|---|---|---|
| `momentum_score` ~ `risk_score` | +0.516 | +0.150 | **+0.084** |
| Its rank among the 28 category pairs | **1st (largest)** | — | **20th** |

The pair went from the largest correlation in the 8x8 category matrix to the
20th of 28. The mechanism is confirmed too, not just the outcome: on the same
run `sharpe_ratio` and `sortino_ratio` correlate **+0.925 / +0.917 with
momentum** and **+0.119 / +0.120 with risk** — which is precisely the
diagnosis ("two of the five were the momentum signal rather than a risk
measure") that justified moving them to weight 0. They are still computed and
still shown on each stock's detail page.

Recorded per `CLAUDE.md`'s "validation is continuous" rule: when evidence
accumulates, go back and check the entry that made the change. This is a
structural correlation measured on published output, **not** a return or IC
measurement — rules 4 and 5 are untouched, and nothing here is offered as
evidence for a further change.

Measured during the 2026-09-09 synthesis session; full context in
`research/2026-09-07-revisions-category-has-no-revisions.md` §8.8.

---

## 2026-09-08 - The AI chat leaves the dashboard; every stock gains a deterministic "Why it ranks here"

**Area:** dashboard surfaces / payload composition. **No scoring change.** No
weight, threshold, metric definition, trap rule or scoring formula moved.
Composite scores and ranks are byte-identical before and after. This entry
exists because a published surface was removed and another added, and because a
future session must be able to find out why - the same reason the 2026-08-26
(evening) model-portfolio entry exists.

**Applied by:** morning session (manual), product day. Owner directive
2026-08-10, priority 4 in `CLAUDE.md`, specified in
`plan/dashboard-north-star.md` ("Replace the chatbot with generated summaries").
Open **29 days**.

### Changed - 1. The "Screener AI" chat is gone

Removed from the generator: the chat FAB and panel, the Chat Settings dialog
with its API-key field and model picker, 27 JavaScript functions
(`sendMessage`, `callClaude`, `buildSystemPrompt`, `parseChatMd`,
`initChatResize`, ...), the `chatSlideUp`/`chatFabPulse`/`chatDotBlink`
keyframes and the whole `AI CHAT PANEL` stylesheet block. **891 lines**: 80
HTML, 583 JS, 228 CSS. `generate_dashboard.py` is 921 lines shorter.

The `config_traps` payload key went with it. It carried the four trap
thresholds solely so the chat could put them in its system prompt; nothing
rendered them, and the same thresholds are already published in the Methodology
section, which `run_screener.generate_screener_overview()` templates from
`config.yaml`. Same reasoning that retired `spx_weights` on 2026-08-26: a
payload key whose only consumer has gone is dead weight that reads like a
feature.

**Evidence - a documented user-facing failure, not a preference.** The chat
required each visitor to paste their own Anthropic API key into `localStorage`
and then called `api.anthropic.com` **from the browser**. Four consequences,
all demonstrable from the shipped code rather than argued:

1. **It was unusable for the stated audience.** Every student in a college
   investment club would need their own paid API account. Most do not have one,
   so for most visitors the feature was a button that opened a form asking for a
   credential they cannot obtain.
2. **It taught a bad habit.** A public web page with a password field labelled
   "Anthropic API Key" is the exact shape of a credential-phishing form. That is
   a poor thing for a teaching tool to normalise.
3. **It cost the reader money per question**, on a tool whose premise is that it
   is free and reproducible.
4. **It was un-reproducible, and that is the one that decides it.** Two students
   asking the same question got different answers, and neither answer was
   recorded anywhere. `plan/dashboard-north-star.md` puts the standard plainly:
   *"decision support, not a recommendation engine... show why, with sources and
   uncertainty visible."* An explainer that cannot be audited works directly
   against the property the rest of this tool is built to have. The screener
   refuses to publish a run whose price coverage is below 90%, while shipping an
   explanation layer with no provenance at all.

### Changed - 2. "Why it ranks here" replaces it

`stock_summary.py` (new) builds an ordered list of factual sentences per stock
from fields the payload already carried - `contrib`, `cat_scores`, `pct`, `raw`,
`peers`, `flags`, the analyst targets, `metric_count`/`metric_total` and the
`history` spine. It renders as the first block of the stock drilldown. Worked
example, HST on the 2026-09-08 run:

> Ranks 1st of 502. Its composite of 74.7 is a percentile: it scores above 75%
> of the universe. Most of that composite comes from Valuation (category score
> 96, 21.1 points) and Quality (category score 83, 18.4 points) - 39.4 of its
> 74.7 points. Its weakest scored category is Risk at 38 out of 100,
> contributing 3.8 points. A category score near 50 is the sector median. Inside
> Valuation it sits in the 97th sector percentile on EV/EBITDA (8.99) and the
> 97th on Earnings Yield (6.7%). Its lowest-ranked weighted input is Beta
> (0.70), in the 17th sector percentile. Since the run of 2026-08-10 (29 days
> ago) it has held its rank, with the composite down 3.3. It last traded at
> $22.05 against an analyst price target of $25.14, 14.0% above the current
> price, the mean of 20 analyst estimates. Among the 5 closest Real Estate names
> by market cap plus itself, it ranks 1st of 6 on composite (best peer: REG at
> 57.4). Flagged as a channel-stuffing risk (receivables growing faster than
> revenue). The score rests on 18 of 18 metrics.

Every figure is arithmetic on the run's own output. It is **generated at build
time and baked into the payload**, not computed in the browser, so what a reader
diffs is what shipped and two readers cannot see different text.

**Three constraints are enforced by tests, not by care:**

- **It explains; it never advises.** `BANNED_TERMS` in `stock_summary.py` is the
  machine-checkable form of the north-star line ("good: *ranks 1st, driven by
  valuation and momentum*; bad: *attractive entry point*"). All 502 summaries on
  the live run contain **zero** matches, and the detector is itself tested
  against the plan's own bad examples, so a clean sweep means something.
- **Metric percentiles are labelled sector-relative**, because they are
  (`factor_engine.compute_sector_percentiles`). Calling them plain percentiles
  would publish a false claim about how the number was computed.
- **A fact that cannot be stated exactly is omitted, never approximated.** A
  stock with no history, no analyst coverage or a withheld category gets a
  shorter summary, not a hedged one. FDXF reads *"The score rests on 12 of 18
  metrics. Momentum, Risk and Investment could not be scored for this stock, so
  the remaining categories were reweighted to fill the gap. Its filings are
  flagged stale (282 days old)."* - which is north-star gap 5 (per-stock
  confidence made legible) arriving as a side effect.

**Scope: all 502 stocks, departing from the plan's "top ~25 first".** That
guidance was written before anyone measured the cost; the measurement is **+665
KB raw, +101 KB gzipped** (payload 1,078 -> 1,179 KB on the wire). Removing the
chat gives back 11 KB of page (`index.html` 281,678 -> 237,952 chars; 66 -> 55
KB gzipped), so the net is **+90 KB on the wire, +8%**. Against that, the
drilldown is the surface that answers *should I buy this one*, and it is
reachable for every name in the universe - a summary that appears only for names
a reader already knows is missing exactly where it helps most.
`plan/dashboard-north-star.md` now carries the measurement, so the next session
inherits the number rather than the guess.

**Expected effect:** none on any score, rank, weight or artifact other than
`dashboard.html` / `index.html` / `dashboard_data.js`. The drilldown gains a
lede; the page loses a credential form.

**Validated by:** full suite **965 -> 1,117 passing**, no failures before or
after. Two new modules: `tests/test_stock_summary.py` (77 tests) and
`tests/test_ai_chat_removed.py` (75 tests). **58 of those 75 fail against the
pre-change generator**, verified by swapping in `HEAD:generate_dashboard.py` and
re-running; the working copy was restored and checked byte-identical by SHA-256
afterwards.

The removal tests assert **both halves**. A partial swap is the dangerous state:
an `onclick="toggleChat()"` surviving its deleted function throws at click time,
and a dangling identifier in the script body blanks the whole page with all four
ship gates green - the failure `tests/test_dashboard_js.py` and the 2026-08-26
portfolio removal were both written about. So the module checks that no chat
symbol, element id, model id, `localStorage` key or provider URL survives, **and**
that `renderSummary` exists, is wired into `openStockDetail`, escapes its text,
and that every stock carries a non-empty summary. The emitted script is
additionally parsed with `node --check`.

**A parser-free brace-balance backstop was written for that last check and
removed the same session.** JavaScript regex literals make it unsound:
`escapeHtml` contains `.replace(/'/g, '&#39;')`, and a scanner without
regex-literal support reads that apostrophe as a string delimiter and
desynchronises. It reported the page unbalanced while `node --check` passed. A
check that fires on healthy code is the failure shape the 2026-09-01
bank-metrics fix was about - it trains a reader to ignore it, which is exactly
when the real defect gets through. Where `node` is absent the syntax test skips
visibly rather than pretending to cover.

**No backtest number and no figure from `live_ic_history.csv` appears in this
entry** (rules 4 and 5), and neither would be relevant: nothing here touches
scoring.

**Rollback:** `good/2026-09-07`. The change is confined to
`generate_dashboard.py`, the new `stock_summary.py`, the two new test modules,
the regenerated artifacts, and documentation.

---

## 2026-09-10 - The revisions category gets an actual revision, and stops being 78% earnings surprise

**Area:** metric definition (new metric) + `metric_weights.revisions`

**Changed:** two halves of one change. Splitting them would leave the
category's two heaviest metrics correlating at +0.401, so they ship together.

*(a) New metric `fy1_revision_3m`* - the 90-day change in FY1 consensus EPS,
scaled by price:

```
fy1_revision_3m = (eps_trend['0y','current'] - eps_trend['0y','90daysAgo']) / price
```

Source is `Ticker.eps_trend`, +1 HTTP request per ticker. Direction: higher is
better. Coverage measured on the full universe: **500/502 = 99.6%**, which is
*better* than the `analyst_surprise` it takes weight from (99.2%).

*(b) Within-category reweight.* The category's **10% share of the composite is
unchanged** - only the split inside it moved:

| Metric | Was | Now |
|---|---|---|
| `fy1_revision_3m` | - | **35** |
| `analyst_surprise` | 38 | **15** |
| `consecutive_beat_streak` | 20 | **10** |
| `earnings_acceleration` | 20 | 20 |
| `price_target_upside` | 12 | **10** |
| `short_interest_ratio` | 10 | 10 |

**The defect this fixes.** The category was named "revisions" and contained
none. 78 of its 100 points sat on the earnings-**surprise** family
(`analyst_surprise` + `consecutive_beat_streak`). The `config.yaml` comment
asserting that a revision metric was unavailable without FactSet or Refinitiv
I/B/E/S was **false** - it is one field on the data source already in use.

**Evidence:**

- **Chan, Jegadeesh & Lakonishok (1996), "Momentum Strategies", J. Finance
  51(5).** Of the three earnings-momentum legs, the analyst-revision measure
  (REV6) was the strongest: **+7.7% six-month decile spread**, IBES universe
  1977-93. Replicated by **Stickel (1991)** at **+7.07%**. Price scaling by the
  prior close is CJL's own construction, not a choice invented here.
- **Martineau (2022), "Rest in Peace Post-Earnings Announcement Drift",
  Critical Finance Review 11(4).** PEAD - the effect the *surprise* metrics
  rely on - is documented as **non-existent since 2006** for all but microcaps,
  with a **significantly negative** 2016-19 coefficient. This is an S&P 500
  screener, i.e. exactly the population where the effect is gone. That is the
  case for cutting surprise from 38 to 15, and it is a claim about the
  incumbent metrics rather than about the new one.
- **Novy-Marx (2015), "Fundamentally, Momentum is Fundamental Momentum",
  NBER w20984.** Earnings-momentum alpha is strongest in large caps
  (SUE **t = 2.83** in the top quintile, where price momentum is insignificant
  at t = 1.48). This is why the measured overlap with price momentum below is
  read as an economic fact rather than a construction error.
- **Documented practice.** Barra's USFAST `Sentiment` factor is built from
  analyst **revision** descriptors; "surprise" appears **zero** times in the
  datasheet. The Zacks Rank has four components (Agreement, Magnitude, Upside,
  Surprise); this screener implemented **only Surprise**, the one practitioners
  weight least.
- **Measured on the full 502-name published payload, 2026-09-09.** Coverage
  99.6%; **0.0% ties** price-scaled; overlap with `forward_eps_growth` (the
  same FY1 consensus line, 45% of the growth category) only **+0.152**, so a
  level and a change in that level are confirmed to be distinct objects;
  **71.6% unspanned** by all eight existing categories (R2 0.284).
- Full working: `research/2026-09-07-revisions-category-has-no-revisions.md`,
  sections 8.0-8.7.

**What this entry does NOT claim.** It does **not** claim the ranking improves.
The research pre-registered a materiality bar - "if the change moves fewer
names than deleting the category outright, argue it on explainability alone" -
and that bar **fired**: deleting the category moves 7 of the top 50, this
change moves 3. The bar is asymmetric (a 3.3%-of-composite within-category
reweight measured against deleting a 10% slot), but a threshold set in advance
and explained away the moment it fires is not a threshold. **The case is
construct validity: a category named for revisions now measures revisions.**
No backtest figure and no `live_ic_history.csv` number appears anywhere in this
entry (rules 4 and 5); the `1m` horizon holds **3 effective observations**
against a gate of 8.

**Expected effect:** 3 of the top 50 change; median |delta rank| 9; 218 names
move more than 10 ranks; max 109. `revisions ~ momentum` category correlation
**+0.171 -> +0.317** (4th largest of the 28 pairs). Revisions unspanned
**91.1% -> 85.2%**. That last pair is independence **spent deliberately** to
buy construct validity, and is named as a cost rather than left unremarked.

**Observed 2026-09-11 (first live run scored with the new weights).** Top-50
turnover 2026-09-10 -> 2026-09-11 was **exactly 3** (`AMCR`, `MAS`, `STLD` in;
`ADSK`, `CVS`, `HIG` out), matching the pre-registered figure, with rank
Spearman 0.9841.

**But the check is underpowered and does not confirm anything.** Ordinary
day-over-day top-50 churn across the prior ten run transitions (2026-08-28
onward) is **median 3, range 0-7**, so a no-op day produces the same number.
Spearman 0.9841 is the second-lowest of those eleven transitions - marginally
more movement than typical, well inside the range. The prediction was not
falsified; it was also not tested. Separating the weight change from one day of
price movement needs the same run scored both ways, which the pipeline does not
currently support. Recorded here rather than claimed as confirmation.

**Validated by:** `tests/test_fy1_revision.py`, **44 tests** - formula, sign,
price scaling, the change-vs-level property, every missing-input path, the
`eps_trend` extraction against a mock frame (including that a broken
`eps_trend` costs one metric and not the whole ticker), the three registries,
the exact reweight, both display formatters, and end-to-end through the scoring
pipeline. Full suite **1117 -> 1161 passed, 0 failed**. Golden fixture
regenerated; its mock data now carries FY1 endpoints spanning both signs, plus
a loss-making name with an upward revision and one name with no data at all.

**Live verification:** fetched 8 real tickers end-to-end - 8/8 coverage, values
+1.9 to +52.7 bp, inside the measured full-universe distribution
(p10 -19.5, median +5.9, p90 +52.5 bp).

**Second-order effect, flagged as unmeasured by the research and now
measured.** The coverage-discount denominator in `compute_composite()` is
`METRIC_COLS`, so a 45th metric shifts every stock's coverage ratio. On the
live payload: max change in the discount **0.0019** (about 0.1 point of
composite), and **zero** names cross the 0.80 threshold in either direction.
For the ~2 names that lack the metric the discount rises by at most 0.0029 -
the mechanism working as intended, since they genuinely do have less data.

**Three things a future session must not undo:**

1. **Scale by price, and know why.** Not to reduce the momentum overlap - it
   does not, at all - but because the estimate-scaled denominator is
   **undefined** on this universe (a name whose 90-day-ago FY1 consensus rounds
   to 0.00 makes the mean literally +inf).
2. **The ~+0.42 correlation with momentum is economic, not mechanical.** Five
   reconstructions were measured, including a **sign-only** variant with no
   denominator at all; every one carries +0.32 to +0.43, while `1/price ~
   momentum` is -0.128, the *wrong sign* for the artifact explanation. Do not
   "fix" it with a cleverer denominator without re-running section 8.3.
3. **The revisions category has spent its independence budget.** Adding any
   further momentum-adjacent metric here requires re-running the section 8.4
   spanning regression first, not just a citation.

**Rejected, and why:** diffusion (`eps_revisions`, the Zacks "Agreement"
component) - **75.8% ties** on the full universe, 37.3% of names pinned at
exactly +1.0; three names in eight would form one indistinguishable rank block.
Also the conservative `fy1_revision_3m = 20` variant: at 20 the surprise family
is still 63% of a category named for revisions, leaving the defect largely in
place.

**Display note.** A `bp` (basis points of price) format was added to both the
Python and JS metric formatters. Under the existing `pct` format at one
decimal, the measured p10/median/p90 (-0.00195 / +0.00059 / +0.00525) collapse
onto two strings, manufacturing visible ties in a metric with 0.0% actual ties.
The two formatters are asserted to agree, because the drilldown's prose and its
metric table are rendered by different code paths.

**Applied by:** morning session (manual, research-led per rule 4).

**Rollback:** `good/2026-09-09`. The change touches `factor_engine.py`
(fetch + metric + three registries), `config.yaml`, `schemas.py`,
`generate_dashboard.py`, `stock_summary.py`, the golden fixture, three existing
test modules whose pinned counts moved, and documentation.

---

## 2026-09-11 - The published percentile means "best", not "largest", and the page now says so

**Area:** presentation of scored data (no scoring change)

**Changed:** three surfaces that publish a direction-adjusted percentile without
stating the convention.

1. `metric_meta[m]["dir"]` added for all 37 published metrics, **derived from
   `factor_engine.METRIC_DIR`** rather than written out, so the page cannot
   drift from the ranking it describes.
2. The drilldown's metric table: the column header `Percentile Rank` becomes
   `Sector Percentile - 100 = best`, a convention note is rendered beneath it,
   and each metric name carries a `↓ better` / `↑ better` chip with a tooltip.
3. The "Why it ranks here" prose appends `, lower is better` for the 13
   inverted metrics only - `_label_and_value()` in `stock_summary.py`.

Also: the eight category columns in the universe table (`Val`, `Qual`, `Grow`,
`Mom`, `Risk`, `Rev`, `Size`, `Inv`) gained definition tooltips naming their
scored metrics and weights, the bank carve-out, and - for `Risk` - the fact
that a **high** score means **low** risk.

**Nothing about how a stock is scored or ranked changed.** No weight, metric,
threshold or formula moved; `Composite` and `Rank` are unaffected.

**Evidence - a demonstrable user-facing failure, measured on the live payload.**
`compute_sector_percentiles()` does `ranks = 100 - ranks` wherever `METRIC_DIR`
is `False`, which is **13 of the 37 published metrics**. The percentile
therefore always means "better than this share of its sector" and never "larger
than". On the 2026-09-11 published payload:

| Stock | EV/EBITDA | Published percentile |
|---|---|---|
| HON | 6.95 | **99** |
| AXON | 98.61 | **0** |

and equivalently RSG beta -0.37 at the 99th against CVNA 2.35 at the 0th, and
UAL PEG 0.24 at the 99th against KMI 28.34 at the 0th.

Nothing on the page stated this. A reader seeing `EV/EBITDA 6.95` beside "99th
percentile" had no way to distinguish it from a raw rank, and the natural
reading - "this company's EV/EBITDA is high for its sector" - is exactly
backwards. The same contradiction appeared in prose: *"the 97th sector
percentile on EV/EBITDA (9.02)"* (HST, live).

This is the surface whose entire purpose is explaining **why** a stock ranks
where it does (priority 4, owner directive 2026-08-10). A correct number
presented so that its obvious reading is inverted is a comprehension defect, and
for the investment-club audience it is the expensive kind: a student who learns
the convention backwards misreads every valuation and risk metric on the site.

**Two errors caught before shipping, by checking rather than recalling.** Draft
tooltips named **P/B** under Valuation and **PEG** under Growth. Both carry
**zero** weight for non-banks - `config.yaml` marks P/B "Bank-only" and PEG
"Removed: P/E / growth double-counts valuation". Both would have taught
something false about how the score is built. The active weights were read from
`config.yaml` directly; `tests/test_percentile_direction.py` pins the
correction so the claim cannot silently return.

**Expected effect:** no change to any score, rank, or scored output file.
Payload cost measured at **+1.2 KB gzipped (+0.1%)** on a 1,200 KB wire payload
- 515 summary sentences gained the qualifier, and 37 metrics gained a short
`dir` string.

**Validated by:** `tests/test_percentile_direction.py`, **32 tests**, of which
**27 fail against the pre-change code** (26 of the generator's, plus the prose
test). The agreement test is the load-bearing one: it compares every published
`dir` against `METRIC_DIR` itself, so a future change to one and not the other
fails rather than silently publishing a false direction. Full suite
1161 -> 1193, zero failures either side.

**Not done, deliberately:** the qualifier was **not** added to the prose for
higher-is-better metrics. The ambiguity exists only where the percentile and the
raw value point opposite ways, and 502 stocks of prose is ~101 KB gzipped - a
phrase on every metric in every sentence is not free. The per-metric chip in the
drilldown covers all 37.

**Applied by:** morning session (manual).

**Rollback:** `good/2026-09-10`. Touches `generate_dashboard.py` and
`stock_summary.py` only; no scoring code, no config.

---

## 2026-09-15 - The dashboard gains a sell-side surface, built to the shape the evidence allows

**Area:** dashboard surfaces (no scoring change); per-stock summary prose

**Changed:** three things - one product, two supporting.

1. **New "My Holdings" section** in `generate_dashboard.py`, between Top 5 and
   What Changed. A client-side list (`localStorage`, key
   `screener_holdings_v1`, **tickers only**) that renders every saved name on
   every run with its rank, composite, a per-category score-and-delta strip,
   and the review sentences already baked into `stock_detail[t]["summary"]`.
   Plus a concentration line: names, sectors, largest sector share, how many
   sit inside the top 25 and top 100, how many carry a trap flag.
2. **New summary fact kind `change_driver`** in `stock_summary.py`: the
   category that moved furthest since the history baseline, the direction of
   its *score*, and what that category now contributes to the composite. It
   appears in every stock's drilldown, not only on holdings.
3. **A grammar fix in the existing `change` sentence** - "moved up 1
   **places**" had been live for every one-rank mover, which is the *median*
   move for a top-25 name.

**No weight, metric, threshold, formula or scoring path was touched.** This
entry exists because the *shape* of the surface is a methodology decision:
three of its properties are constraints taken from the literature, and without
this record they would read as arbitrary omissions to whoever finds them next.

**Evidence** - all from `research/2026-09-14-sell-discipline-and-hold-bands.md`,
which read each source directly:

- **Why the list is never filtered or sorted by size of move.**
  Akepanidtaworn, Di Mascio, Imas & Schmidt (2023), *Journal of Finance* 78(6),
  3055-3098: 783 institutional portfolios averaging $573M, 2000-2016, 4.4M
  trades. Sells underperform a factor-neutral random-sell counterfactual by
  **-80 bp/year** while buys beat theirs by **over +100 bp/year**. The
  mechanism is an attention failure: positions extreme on prior returns - best
  *and* worst - are sold at rates **more than 50% higher** than middling ones,
  surviving stock-date fixed effects. The proof that it is attention rather
  than ability is the earnings-day natural experiment, where sells beat
  non-announcement-day sells by **+150 bp/year**. The deficit is *worst* among
  fundamentals-oriented concentrated high-tracking-error managers - this
  screener's exact shape. A review queue ranked by size of move is that
  heuristic automated, so the surface lists everything, ordered by rank.
- **Why it never asks what you paid.** Odean (1998), *JF* 53(5), 1775-1798:
  PGR **0.233** against PLR **0.155**, a **1.50x** ratio at **t = -32**; the
  winners sold beat the losers held by **+1.03% over 84 days (p=0.002)** and
  **+3.41% over a year (p=0.001)**. The disposition effect is defined relative
  to the purchase price, so a cost basis *is* the reference point that produces
  it. No cost basis, share count or P&L field exists in the code or in what it
  stores, and a parametrised test asserts 23 such terms are absent.
- **Why there is no exit signal.** Novy-Marx & Velikov (2016), *RFS* 29(1),
  104-147: a buy/hold spread is "the single most effective simple cost
  mitigation strategy"; their hysteresis momentum factor nets **0.51%/month
  (net FF4 alpha 0.33, t=8.81)** against **0.31%/month (alpha 0.17, t=3.06)**
  for restricting to a low-cost universe. MSCI Momentum buffers between rank
  250 and 750 against a 500-name target; S&P DJI states the principle outright:
  "the addition criteria are for addition to an index, not for continued
  membership." This screener has one test (`portfolio.num_stocks: 25`). The
  second threshold is **deliberately not set here**: §6.3 of the note measured
  a 25/50 band firing **zero** times across 18 runs, and the strict top-25 rule
  producing sells that **round-trip 71% of the time** (22 of 31 back inside the
  top 25 within five runs). §9 asks for 60+ comparable runs before committing
  to a width; there are 32. Shipping a band today would have been shipping a
  guess dressed as a rule.
- **Why the movers panel could not simply be reused.** Measured on this repo's
  32 comparable runs: a top-25 name's median absolute rank change between runs
  is **1** (p95 **10**, n=675 holding-days) against a universe median of **7**
  (p95 **43**, n=13,542). The movers panel's material threshold *is* that
  universe p95, so it fires for a top-25 name **1 time in 675 - 0.15%**.
- **Why `change_driver` exists.** Same paper, earnings-day result: sells
  anchored to *information* do well, sells anchored to the *size* of a move do
  not. Until today the dashboard could state how far a stock had moved and not
  what moved it.

**Measured while building, and worth carrying forward:** across the 500 stocks
with a one-month category delta, the named largest mover is **Risk 34.0%,
Revisions 29.0%, Momentum 26.4%** - and **Quality 0.2%, one stock in 500**.
Roughly 90% of one-month category movement comes from the three categories fed
by daily prices and estimates; the fundamentals categories barely move between
quarterly filings. **Any future deterioration trigger keyed to Quality or Growth
would essentially never fire at monthly cadence.** That is a direct input to
question 2 of the research note's §8.

**Expected effect:** no change to any score, rank, or scored output file.
Payload cost measured: `change_driver` adds **+99 KB raw / +10.5 KB gzipped
(+0.89%)** across 502 stocks; the page adds **+25.9 KB raw / +6.4 KB gzipped**.
Total **+16.9 KB on the wire, about +1.4%**. The holdings panel reads only
fields the payload already carried, so it costs nothing beyond its own markup.

**Validated by:** `tests/test_holdings_panel.py`, **61 tests**, of which **60
fail against the pre-change generator**. Nine drive the real emitted script
under Node against a stubbed DOM and assert on rendered output, because "the
string is in the file" is a weak check for a panel whose entire contract is
what it renders: that a rank-300 name which moved not at all still appears, and
appears last; that a name new to the universe with a withheld category still
renders; that the drilldown's other sentences do not leak onto a review row;
and that a `localStorage` key hand-edited to hold `{ticker, shares, cost}` is
read for its ticker and written back clean. Plus **13 tests** for
`change_driver` and the plural fix in `tests/test_stock_summary.py`. Full suite
**1193 -> 1264, zero failures** either side. Also rendered against the live
502-stock payload with six real holdings and read through.

**Applied by:** morning session (manual).

**Rollback:** `good/2026-09-14`. Touches `generate_dashboard.py` and
`stock_summary.py` only; no scoring code, no config, no data artifact.

---

## 2026-09-16 - No hold band, and the rule for when one may be chosen

**Area:** portfolio construction rules (`config.yaml -> portfolio.num_stocks`)

**Changed:** **nothing.** No weight, metric, threshold, formula or scoring path
was touched. This entry exists because a *decision not to change* needs to be as
findable as a change, and because it pre-registers a condition that binds future
sessions.

`portfolio.num_stocks: 25` remains the screener's single membership test. Three
independent sources - Novy-Marx & Velikov (2016), MSCI Momentum, S&P DJI - say a
screen should use a **wider test for continued membership than for entry**, at
1.5x-3x the buy band. The 2026-09-14 research note recommended one. **It was not
adopted, and this records why**, so the next session neither adopts it by default
nor relitigates it from scratch.

**Evidence that a band is warranted (accepted):** of the names breaching a strict
top-25 boundary, the share back inside the top 25 at the very next review is
**37.5% at daily cadence, 47.4% at 2-4 days, 31.0% weekly**. The only rule this
screener has wastes between a third and a half of the trades it implies, and
widening the band monotonically reduces that at every cadence measured.
Directional, and it replicates three times out of three.

**Evidence that fixes the width (absent):** at a 1.4x band the same three
cadences report **0.0%, 31.2% and 5.9%** wasted - resting on **9, 7 and 3** fully
disjoint triples. No width in the 1.5x-3x range is distinguishable from any other
on this data.

**The measurement correction that produced this, and it generalises.** The note's
§6.3 reported that a 2x band "produced zero signals". That was an artifact of
walking **one path** through 18 runs. Over all comparable pairs it fires at 1.65%
of weekly holding-looks - but those pairs **overlap almost completely** (34 runs
yield 72 pairs at a fortnight's spacing), which is the same independence trap
`research/2026-08-10-ic-evidence-independence.md` found in the IC series and
`improvement_engine._effective_observations()` guards against. Restricting to
non-overlapping pairs raises wide-band breach rates by **2-3x** (weekly B=50:
1.65% -> 4.50%) and reduces the honest sample to **8 weekly, 4 fortnightly and 2
monthly** independent looks. Rank-migration statistics need the same treatment as
ICs; nobody had noticed.

**Pre-registered condition for revisiting - the part that binds:**

> Do not commit to a hold-band width until there are **>= 8 disjoint observation
> windows at the review cadence the band will govern**. Today there are **2
> monthly**. The note's original "60+ comparable runs" is the wrong unit - 60
> runs of a daily series is still 2-3 independent monthly looks. At one per month
> of continuous running this is roughly **2027-04**, within a month of when the
> improvement engine reaches its own 8-observation gate, for the same reason.
>
> At that point: choose the **narrowest** band whose wasted-trade rate is below
> half the strict rule's and whose implied monthly one-sided turnover is under
> Novy-Marx & Velikov's 50%. If two qualify, take the narrower - signal given up
> is a real cost, and the practice range's 3x upper end comes from 500-name
> quarterly indices, not 25-name screens.

**Do not pick 50 because MSCI doubles.** That is borrowing a parameter from a
different instrument, and it is the specific shortcut this entry exists to block.

**What the evidence *did* endorse, deferred to the build day:** the screener
records a **quarterly** rebalance cadence (`config.yaml` line 221) while the
dashboard regenerates **every weekday and states no cadence anywhere**. Strict
top-25 turnover is **121.8% monthly one-sided at daily review against 24.0% at
monthly** - NMV find few anomalies survive costs above ~50%, so daily action on
this surface sits 2.4x outside the survivable region, a conclusion that tolerates
a 2.4x error in the estimate before it changes. That gap needs no threshold and
no new data.

**Expected effect:** none on any published score. `portfolio.num_stocks: 25` and
every category weight are byte-identical.

**Validated by:** `research/measurements/2026-09-16-hold-band-and-input-churn.py`,
which reproduces every number above from `improvement/snapshots/` through the
same comparability gate `history.py` uses, and prints the overlapping and
disjoint estimators side by side so the difference cannot be overlooked again.
Full suite **1264 -> 1264**, unchanged, as expected for a session that shipped no
production code.

**Applied by:** morning session (manual) - synthesis day.

**Rollback:** not applicable; no code or config changed. Documentation only.

---

## 2026-09-17 - The tool states the cadence it is built for, and flags when a rank move is the inputs changing

**Area:** portfolio construction rules (`config.yaml -> portfolio.review_cadence`,
new key); dashboard decision surfaces (holdings panel, What Changed panel,
per-stock summaries)

**Changed:** no weight, metric, threshold, formula or scoring path. Every
category weight, `portfolio.num_stocks: 25` and all 45 metric definitions are
byte-identical, and no published score moves. Two things a reader sees changed:

1. **`portfolio.review_cadence: 'quarterly'` is now a config key** rather than a
   bare comment, and the dashboard states it on the two surfaces that show rank
   movement. The value is unchanged - `config.yaml` has recorded a quarterly
   rebalance cadence since launch. What changed is that the generator can now
   read it, so the page can say it.
2. **A per-stock caveat fires when >= 2 metric percentiles changed availability**
   between the run being shown and its comparison baseline, on the drilldown and
   on every holdings row. New `input_churn` fact in `stock_summary.py`; new
   `ch: [lost, gained]` key in the `history.py` delta payload.

Both were specified as items 1 and 2 of §8.7 of
`research/2026-09-14-sell-discipline-and-hold-bands.md`, written 2026-09-16.

**Evidence, change 1 - the cadence.** Novy-Marx & Velikov (2016, *Review of
Financial Studies* 29(1) 104-147) find anomalies under roughly **50% monthly
one-sided turnover** mostly survive trading costs and few above it do, and name a
buy/hold spread "the single most effective simple cost mitigation strategy".
Measured on this repo's own snapshots, acting on the strict top-25 rule at every
run implies **121.8%** monthly one-sided turnover against **24.0%** reviewing the
same rule monthly - so daily action sits **2.4x outside** the region NMV find
survivable, and that conclusion tolerates a 2.4x error in the estimate before it
reverses. Barber & Odean (2000, *JF* 55(2)) supply the household-level version
already quoted in the panel: the most active quintile earned 11.4% a year against
a 17.9% market return.

The defect this corrects is a **product** one, not a methodology one. The
methodology has always said quarterly; the dashboard regenerated every weekday
and said nothing, which implicitly invites a reader to act on every redraw. A
grep of `generate_dashboard.py` for "quarterly" before this change returned one
unrelated data-source label.

**It is a sentence, not a lock.** The tool does not know what a reader is doing
and must not pretend to. Naming the cadence it was built for is decision support;
withholding a number until a date would not be, and would also break the data
loop's own reason for running daily.

**Evidence, change 2 - input churn.** The mechanism is arithmetic and needs no
significance test: when a metric percentile flips between present and absent, its
category renormalises over a different metric set (`factor_engine`'s `has_data`
mask, working as designed), so the score moves without the company moving. This
is `CLAUDE.md` priority 1.5's FCX case - growth 68.3 -> 42.5 -> 68.3 across three
runs - which was investigated as a suspected defect and turned out to be correct
behaviour that nothing downstream could distinguish from a real collapse.

Only the **size** was ever in question, and it was measured over 12,044
ticker-transitions across 24 run-pairs:

| input churn | n | median &#124;rank change&#124; | share worsening |
|---|---|---|---|
| none | 11,450 | **6** | 44.6% |
| 1 metric | 447 | 7 | 47.0% |
| 2-3 metrics | 143 | **21** | 52.4% |

**The threshold is 2, and that is the finding.** One changed metric is
indistinguishable from ordinary run-to-run noise (median 7 against 6) and firing
on it would mark 4.93% of transitions in order to say nothing; two or more
triples the median move and marks 1.22%. A caveat that fires four times as often
as it means anything trains a reader to ignore it - the same failure mode that
made the permanent bank-only "High severity" alarm worthless (fixed 2026-09-01).

**It is worded as a caveat on the comparison, never as a reason to act**, and
that is also measured rather than stylistic: churn >= 2 leaves **52.4%** of names
worse off against a **44.6%** base rate. It scatters ranks; it does not push them
down. A surface presenting "the measurement got noisier" as deterioration would
manufacture exactly the kind of sell trigger Akepanidtaworn, Di Mascio, Imas &
Schmidt (2023, *JF* 78(6) 3055-3098) find costs institutional managers **80
bp/year**. A test asserts the sentence contains none of "deteriorat", "worse",
"warning", "risk", "concern", "weaken" or "decline", and that it reads
identically whether the stock rose or fell.

**Expected effect:** no published score moves. On the 2026-09-17 run, **27 of 502
stocks** carry the churn caveat against the ~1-month baseline (5.4%). That is
higher than the 1.22% measured rate because the measurement used consecutive runs
<= 7 days apart while the drilldown's preferred baseline is ~28 days, over which
more availability changes accumulate - expected, and worth stating so a future
session does not read it as the threshold misfiring. Payload cost is one optional
two-integer key on ~5% of delta entries.

**Two construction rules that must not be "tidied":**

- **Only metric columns *both* runs carry are compared.** The snapshot schema has
  grown over time (`fy1_revision_3m_pct` appears part-way through the directory).
  Counting a column that did not exist yet as a metric that went missing would
  flag the whole universe on the day a metric was added.
- **"Cannot tell" must not render as "nothing changed."** Snapshots before
  2026-03-09 carry 15 columns and no percentiles at all, so `input_churn()`
  returns `None` rather than `(0, 0)` for them, and the caveat is simply absent.

**Validated by:** `tests/test_input_churn.py` (58 tests, **52 of which fail**
against the pre-change code) and `tests/test_review_cadence.py` (40 tests, **37
of which fail** against the pre-change code), the latter driving the real emitted
JavaScript under Node against a stubbed DOM rather than grepping the artifact.
The churn wiring is additionally checked against the live snapshot directory: it
must fire on a real minority of names, neither zero (dead wiring) nor most of the
universe (wrong schema rule).

The turnover and churn figures are reproduced by
`research/measurements/2026-09-16-hold-band-and-input-churn.py`, and a test pins
the two excluded non-metric `_pct` columns against that script so the shipped
flag and its published justification cannot drift apart.

**Not decision-grade, and not used:** no backtest number and no IC observation
appears above (rules 4 and 5). Every measured figure is a descriptive statistic
on published scores and ranks - no forward returns anywhere.

**Applied by:** morning session (manual) - build day, implementing §8.7 items 1
and 2 of the 2026-09-14 research note.

**Rollback:** `good/2026-09-16`. Reverting restores a dashboard that states no
cadence and cannot distinguish a rank move from an input going missing; it does
not change any score.

---

## 2026-09-22 - The dashboard answers "how much?" with inputs, and never with a weight

**Area:** dashboard surfaces (no scoring change)

**Changed:** one new block, `holdingsConcentration(rows)` in
`generate_dashboard.py`, rendered on My Holdings below the existing fit line.
North-star question 4 - *how much / does it fit?* - had **no surface at all**
between the Model Portfolio's removal on 2026-08-26 and today. Three lines:

1. **The name count against the published counts for a diversified portfolio**,
   with a computed "below all three / above N of the three".
2. **The equal-split slice** (100/N), with the published caps on a single
   holding quoted for scale.
3. **The widest risk gap on the list**, in raw annualised volatility, with the
   equal-dollar arithmetic stated.

Two footnote paragraphs source the refusal to emit a weight, and the choice of
raw volatility over the percentile.

**No weight, metric, threshold, formula or scoring path was touched.** It is a
*view* over fields `stock_detail` already carried: regenerating the dashboard
left `dashboard_data.js` **byte-identical**, so the payload cost is zero.

**Evidence:**

- **DeMiguel, Garlappi & Uppal (2009), *RFS* 22(5), 1915-1953.** 14 optimisation
  models across 7 datasets; **none consistently beat 1/N** on Sharpe, CEQ or
  turnover. Reliably beating 1/N for 25 assets would need an estimation window
  of roughly **3,000 months**. Conditions: US equity, monthly rebalance,
  comparison over the same asset set - i.e. exactly this question, since
  selection has already happened.
- **Chopra & Ziemba (1993)**, via **Ziemba & MacLean (2011)**, *Stochastic
  Optimization Methods in Finance and Energy*, Springer ISOR 163, ch.1: errors
  in the **means do ~20x** the damage of covariance errors (~2x for variances),
  worsening to **~100:3:1** near zero risk aversion. A conviction-proportional
  weight is a mean-return estimate, which is the worst place to put estimation
  error. This is why the block reports facts and leaves the number to the reader.
- **Statman (1987) *JFQA*** (30 borrowing / 40 lending); **Campbell, Lettau,
  Malkiel & Xu (2001) *JF*** (~50, as idiosyncratic volatility rose over
  1962-1997); **Domian, Louton & Racine (2007) *Financial Review* 42(4),
  557-570** (on **shortfall risk** over 20 years: **63** names for 10%, 93 for
  5%, 164 for 1%). **Condition, and it is stated on the page:** all three
  measure *randomly selected* portfolios, so for a pre-screened large-cap list
  they bound the question rather than settle it.
- **Documented practice - caps, not targets.** US RIC Subchapter M **25/5/50**;
  UCITS **5/10/40** (ESMA, UCITS Directive Art. 52); S&P Dow Jones Select Sector
  indices re-cap a constituent above **24%** (and the >4.8% group above 50% of
  index weight). In every documented institutional scheme - equal, cap,
  inverse-volatility or optimiser weight - **the alpha signal drives selection
  and weighting is a separate, risk-driven decision.** Nobody sizes long-only
  equity in proportion to a bounded composite score.

Full sourcing in `research/2026-09-21-position-sizing-and-how-much.md`, §3.4,
§4.1, §4.2, §4.4 and §8.4.

**The measurement that decided the risk line's input.** §8.4 of the research
note proposed showing "the volatility percentile of each holding". That
percentile **cannot carry the claim**, and this is the substantive correction
made today. Percentiles here are **sector-relative**
(`factor_engine.compute_sector_percentiles` groups by `Sector`) and
**direction-inverted** (`METRIC_DIR['volatility']` is `False`), so a high value
means "calm *for its sector*". Measured on the 2026-09-22 run by
`research/measurements/2026-09-22-holdings-risk-comparability.py` over all
**111,417** cross-sector pairs of the 501 names carrying both figures:

| | |
|---|---|
| Pairs the percentile orders **backwards** vs raw volatility | **26,581 (23.9%)** |
| Worst case | LITE (IT) pct 1.4, raw 0.947 vs ARE (Real Estate) pct 0.0, raw 0.472 |
| | LITE reads as the safer holding at **2.00x** the volatility |
| Raw volatility p10 -> p90 | 0.205 -> 0.524, a **2.55x** spread |

So the block uses **raw annualised volatility**, which is directly comparable
between any two names, and the footnote explains why. These are descriptive
statistics on published percentiles and realised price volatility - no forward
returns anywhere, so rules 4 and 5 do not bite.

**Expected effect:** no score, rank or portfolio moves. A reader holding six
names now sees where six sits against 30/50/63, what an equal split of their own
list is against published caps, and which holding carries the most price
variability - none of which the page previously said.

**Validated by:** `tests/test_holdings_concentration.py`, **33 tests, all 33
failing against the pre-change generator**; **17** drive the real emitted script
under Node against a stubbed DOM. The load-bearing one is
`test_risk_line_follows_raw_volatility_not_the_sector_percentile`, which builds
a holding pair whose percentile and raw volatility disagree and asserts the
block follows the raw number - the 23.9% finding as a regression. Rendering was
also checked against the live payload for a 1-, 3- and 6-name list: a
tech-heavy three (NVDA 37% vs AAPL 25%, 1.5x) and a mixed six (NVDA 37% vs JNJ
19%, 2.0x).

**Not decision-grade, and not used:** no backtest number and no IC observation
appears above (rules 4 and 5).

**Applied by:** morning session (manual) - product day, implementing §8.4 of the
2026-09-21 research note.

**Rollback:** `good/2026-09-21`. Reverting restores a holdings panel with no
concentration block; it does not change any score.

---

## 2026-09-23 - Position weighting moves to equal, and the published methodology stops describing a scheme the tool does not use

**Area:** portfolio construction (`portfolio.weighting`), and the public
disclosure of it in `SCREENER_OVERVIEW.md` / the embedded methodology panel

**Changed:** three things - one methodology, two disclosure.

1. **`config.yaml` `portfolio.weighting`: `'score'` -> `'equal'`.** Position
   weights are now `100 / num_stocks` rather than composite-score proportional.
2. **`run_screener.py` now maps every weighting scheme to its own description**
   (`weighting_description()`), replacing a two-branch ternary that read
   "equal, else risk-parity" over a **four**-option setting.
3. **`max_position_pct` is disclosed as non-binding where arithmetic forbids it
   from firing** (`_max_pos_note()`). The value is unchanged at 5.0 and was
   deliberately not removed.

**The disclosure defect, which is the more serious half.** Because the ternary
had no `score` branch, it took its `else` on every run the tool has ever made,
and `SCREENER_OVERVIEW.md` - the canonical public methodology reference, which
`generate_dashboard.py` embeds verbatim into `index.html` - stated:

> **Weighting:** Risk-parity (inverse-volatility weighting - lower-volatility
> stocks get more weight)

The portfolio was composite-score weighted, which tilts the **opposite** way:
toward the highest-scoring names, not the calmest ones. That sentence was live
on the public site on 2026-09-23 and in every published overview before it. A
second site misdescribed the same thing: limitation 7 listed `score` under "the
default weighting uses single-name volatility only", and score weighting takes
no volatility input at all. Both are corrected, and the correction is pinned to
the *live config* rather than to a string, so the artifacts cannot drift from
the setting again without failing a test.

**Evidence** (research and documented practice; per rules 4 and 5, no backtest
number and no IC observation is used here):

- **Chopra, V.K. & Ziemba, W.T. (1993)**, read via **Ziemba, W.T. & MacLean,
  L.C. (2011)**, "Using the Kelly Criterion for Investing", ch.1 of *Stochastic
  Optimization Methods in Finance and Energy*, Springer ISOR 163: errors in
  **expected returns** do roughly **20x** the damage of errors in covariances
  (variance errors ~2x covariance errors), worsening to about **100:3:1** for
  an investor near zero risk aversion. Conditions: a mean-variance investor,
  cash-equivalent-loss metric, with the ratio rising as risk tolerance rises.
  **Score-proportional weighting is sizing by an expected-return estimate** -
  the single most error-sensitive input in the problem - using a composite
  whose predictive accuracy this system has measured at **3 effective
  (non-overlapping) observations** at the `1m` horizon.
- **DeMiguel, V., Garlappi, L. & Uppal, R. (2009), *Review of Financial
  Studies* 22(5), 1915-1953.** Across **14 optimisation models** (sample
  mean-variance, Bayes-Stein, minimum-variance and shrinkage variants) and
  **7 datasets**, none consistently beat **1/N** on Sharpe ratio, certainty
  equivalent or turnover. For sample-based mean-variance to beat 1/N reliably
  requires an estimation window of roughly **3,000 months for 25 assets** and
  **6,000 for 50**. Conditions: US equity calibration, monthly rebalancing,
  comparison over the *same* asset set - which is exactly this decision, since
  selection has already happened by the time weights are assigned.
- **Documented practice.** RIC Subchapter M diversification (25/5/50); UCITS
  Art. 52 (5/10/40); S&P DJI Select Sector capping (4.8% group / 24% single
  name, with the capping mechanism revised 2024-09-23 from clipping the
  smallest breacher to reducing all breachers proportionately); S&P 500 Equal
  Weight resetting every constituent to a fixed 0.2% quarterly; quant managers
  running constrained optimisers against Barra or Axioma risk models. **No
  documented institutional scheme sizes long-only equity in proportion to a
  bounded composite score.** In every one of them the alpha signal drives
  *selection* and weighting is a separate, risk-driven decision.
- **The disagreement, and why it resolves against us.** Practitioners optimise
  anyway, against commercial covariance models with far more structure than a
  sample covariance matrix, and under mandates that require explicit risk
  control. DeMiguel's critique targets *sample-based* estimation, which is
  precisely the setup this repo has and is not going to replace. See
  `research/2026-09-21-position-sizing-and-how-much.md` section 5.

**Measured, on this repo's own construction arithmetic** - "what weights does
this rule emit given these scores", not a backtest and not a return
measurement, so rules 4 and 5 do not reach it. Re-run this session over **41
run dates** (2026-02-20 .. 2026-09-23, one snapshot per date, two degraded
3-row February files excluded) with
`research/measurements/2026-09-21-position-sizing-dispersion.py`:

| | |
|---|---|
| Equal weight, 25 names | 4.000% |
| Score weight, observed span | **3.771% .. 4.569%** |
| Max deviation from equal weight | **0.569 pp** (median 0.412) |
| Active share vs equal weight, same names | median **1.30%**, max 1.98% |
| Heaviest/lightest ratio | **1.206x** |
| Positions ever hitting the 5% cap | **0** |

Composite scores are level-bounded 0-100 and the selected top 25 of 502 sit in
a narrow band (2026-09-23: 64.94-73.67), so a ~13% spread in level becomes a
~13% spread in weight around 4%. **`weighting: 'score'` was equal weight with
noise**, and could not be anything else under this construction.

**Expected effect:** **near zero on the portfolio, by the measurement above** -
at most 0.57 pp per position, median active share 1.30%, and no change to which
stocks are selected, since `weighting` is applied after selection and no
scoring path reads it. The gain is that **the tool now does what it says**,
which is the trade `CLAUDE.md` asks for explicitly: a change that improves a
number but makes the tool harder to explain is a bad trade, and this is its
mirror image.

**Why not inverse-vol, which would look more sophisticated.** **Moreira, A. &
Muir, T. (2017), *JF* 72(4)** report large alphas from scaling exposure by
inverse prior realised variance, but **Cederburg, S., O'Doherty, M.S., Wang, F.
& Yan, X.S. (2020), *JFE* 138(1)** test **103 strategies** and find
vol-managed portfolios do not systematically outperform; implementable
out-of-sample versions earn **lower** certainty equivalent and Sharpe than the
unmanaged originals, from structural instability in the spanning regressions.
The gains concentrate in momentum, profitability and BAB. `inverse_vol` stays
selectable and is now described for what it is - equalising risk contribution,
not improving expected return.

**Why not Kelly or fractional Kelly.** It requires a calibrated probability
distribution; this screener emits a cross-sectional rank with no probability
attached and no calibrated score-to-return mapping, so building it would mean
inventing the input. The overbetting penalty is also asymmetric and severe -
Ziemba & MacLean note 2x Kelly drives the long-run growth rate to zero.

**On `max_position_pct`, which is inert and stays.** It never bound in 41 run
dates under `'score'`, and under equal weighting of 25 names every position is
exactly 4.00%, so it binds only **below 20 holdings**. A parameter that reads
as a live safety control and cannot fire is the same failure shape as the
always-firing bank-metric alarm fixed 2026-09-01 - it trains a reader to stop
looking. The fix is to **label** it, not to delete it: it becomes live the
moment `num_stocks` falls or a dispersed scheme is selected, and the overview
now states both the current 4.00% slice and the threshold at which the cap
starts to matter. All three weight columns are still capped in
`portfolio_constructor.py` regardless of the active scheme, so the Excel
sheet's `InvVol` and `Score` columns are unaffected.

**How this fits the rest of the screener (the coherence question).** Sizing is
the one place where the eight categories deliberately do **not** apply, and
separating them is what every documented practitioner scheme does. It also
insulates the sizing decision from the category-overlap problem in
`research/2026-09-02-category-independence-synthesis.md`: score weighting
propagated whatever double-counting exists among the categories straight into
position size, where Chopra & Ziemba say the damage is 20x. Note also that
equal weight's historical excess return over cap weight is **more than half a
size tilt**, and this screener already runs an explicit `size` category - so
the change is justified on **estimation-error and explainability** grounds and
explicitly **not** on equal weight's return history, which would be betting the
same way twice and calling it two things.

**Validated by:** `tests/test_weighting_disclosure.py`, **28 tests**. Verified
against the pre-change tree: `test_live_page_states_the_configured_scheme`
fails on the shipped `index.html` with exactly the assertion this entry
describes. The suite pins the mapping (every scheme the schema accepts has its
own branch; only the inverse-vol branch may say "inverse-volatility"; an
unrecognised scheme names itself rather than borrowing another's description),
the artifact-vs-config agreement for both `SCREENER_OVERVIEW.md` and
`index.html`, and the cap note's threshold arithmetic. One test reads the
accepted set out of `schemas.py`, so adding a fifth scheme without a
description branch fails. Full suite **1411 -> 1439, no failures**.
`dashboard_data.js` regenerated **byte-identical**: zero payload cost.

**Not decision-grade, and not used:** no backtest number and no IC observation
appears above (rules 4 and 5). The "3 effective observations" figure is quoted
as a statement about *how little is known* about the composite's accuracy - the
argument against sizing by it - not as evidence for any weight.

**Applied by:** morning session (manual) - synthesis day, implementing sections
8.1 and 9 of `research/2026-09-21-position-sizing-and-how-much.md`.

**Rollback:** `good/2026-09-22`. Reverting restores `weighting: 'score'` and
the false risk-parity sentence on the public site; the portfolio would move by
at most 0.57 pp per position.

---

## 2026-09-25 - Two-source metric inputs can now actually use their second source

**Area:** metric definitions - the data-availability rule for nine numeric
inputs to `compute_metrics()`, and the documented intent of three of them

**Changed:** nine inputs that have two possible sources were all written as the
nested form `d.get(A, d.get(B, np.nan))`. That reaches `B` only when key `A` is
*absent*. `_fetch_single_ticker_inner()` writes every one of those keys
unconditionally - `_safe()` and `_stmt_val()` both return NaN rather than
omitting the key - so the fallback could only ever fire on an exception path,
never on the missing-data path it was written for. Replaced with a single
`_coalesce(d, *keys)` helper that skips a present-but-NaN or `None` value:

| input | preferred | falls back to | feeds |
|---|---|---|---|
| `_debt_info` | `.info` `totalDebt` | `totalDebt_bs` | enterprise value |
| `_debt_bs` | `totalDebt_bs` | `.info` `totalDebt` | invested capital |
| `_cash_ev` | `.info` `totalCash` | `cash_bs` | enterprise value |
| `_cash_bs` | `cash_bs` | `.info` `totalCash` | invested capital |
| `_ebit_curr` | `ebit_annual` | `ebit` | `operating_leverage` |
| `_price`, `_cur_price`, `_cur_price_c`, `_current_price`, bank `price` | `.info` `currentPrice` | `price_latest` | `peg_ratio`, `price_target_upside`, `proximity_52w_high`, `pb_ratio`, display |

Two deliberate exceptions:

- **`return_12m` loses its fallback rather than gaining one.** It is the only
  price site whose order ran the other way (`price_latest` first), and the
  `currentPrice` leg is **deleted**. It could never fire - `price_latest` and
  `price_12m_ago` are written by the same `len(hist) >= 10` block, so whenever
  the near endpoint is missing the far one is too - and if it ever did it would
  divide an unadjusted `.info` price by an adjusted `price_12m_ago`. That is
  exactly the cross-scale division that published MNST at momentum 71.5 when
  its true 12-1 return was the 3rd percentile (fixed 2026-08-26).
- **`fy1_revision_3m` is unchanged in behaviour.** It was guarded by hand on
  2026-09-10; it now shares the helper instead of its own inline check.

**Evidence:** a concrete, live, measured defect - not a citation, and none is
needed for a data-availability bug. Reproduced by
`research/measurements/2026-09-25-dead-two-source-fallbacks.py` against the
four retained raw fetches in `runs/*/00_raw_fetch.parquet` (503 names each,
identical counts on all four):

| first source NaN, backup usable | names |
|---|---|
| `totalDebt` -> `totalDebt_bs` | 1 (FISV) |
| `totalDebt_bs` -> `.info totalDebt` | 3 (ANET, ERIE, ISRG) |
| `totalCash` -> `cash_bs` | 1 (FISV) |
| `cash_bs`, `ebit_annual`, `currentPrice` | 0 |

Part 2 of the script is an exact A/B of the whole universe against the
pre-change module, same market series both sides. **Metrics gained, none lost**,
and no other numeric column changes except `_metric_count`:

| name | regains | weight restored |
|---|---|---|
| ANET | `roic`, `net_debt_to_ebitda` | **45 of 100 quality** |
| ISRG | `roic`, `net_debt_to_ebitda` | **45 of 100 quality** |
| FISV | `fcf_yield`, `ev_ebitda`, `ev_sales` | **80 of 100 valuation** |

ANET and ISRG report `.info` total debt of exactly **0.0** with no "Total Debt"
line on the quarterly balance sheet - the reading a debt-free company should
get, which the dead fallback discarded. FISV is the reverse: `.info` returned
nothing usable while the balance sheet carried 28.034B of debt and 245M of
cash, both filed 2026-06-30.

ERIE is rescuable on the same input and **regains nothing** - its EBIT is
missing too, so ROIC stays NaN for an unrelated reason. Reported because the
incidence count says 3 names and the outcome is 2.

**The price sites have measured incidence zero** and are therefore a safety net
rather than a live fix. They are still worth making real: `_current_price` is
what `improvement_engine.record_run_snapshot()` writes as `price_at_scoring`,
and a name with no baseline price contributes no forward return at all - so an
`.info` gap would quietly shrink the evidence base the project is bottlenecked
on, rather than showing up as a visible hole.

**The cost, stated rather than hidden:** ROIC's comment claimed all three
invested-capital components come from the same filing "for temporal
consistency". With the fallback live, debt may come from `.info` instead. That
claim is now qualified at the site. The error is bounded by construction - a
filing that omits Total Debt is a filing with little or no debt - and measured:
on the three affected names `.info` debt differs from the annual filing's
long-term debt by **<= 1.2% of invested capital**, against losing 45% of the
quality category outright.

**Expected effect:** three names move, and the next data run can check it.
Against the 2026-09-25 raw fetch: **ANET rank -79** (composite +4.12),
**ISRG -22** (+2.98), and **FISV +4** (-0.75) - gaining data made FISV score
slightly *worse*, which is the honest outcome and worth stating. 183 of 503
names shift by a median of **1** rank from the percentile-cohort ripple, and
**top-50 membership does not change at all** (0 in, 0 out). Absolute ranks in
that A/B are not live ranks - `_daily_returns` does not survive the parquet
round-trip, so four risk/momentum metrics are absent on both sides; the deltas
are valid because the treatment is identical. ANET should appear in the What
Changed movers panel after the next 02:00 run. If it does not, this line is
wrong and the correction belongs against this entry.

**Validated by:** `tests/test_nan_source_fallback.py`, **37 tests**, of which
**28 fail against the pre-change tree** (verified by running the new module
against it). They cover the helper's semantics including `0.0`-is-a-value, the
three real record shapes above, the "no fabrication" cases where both sources
are NaN, `return_12m`'s refusal to cross sources, and a source-level guard that
bars the nested-`get` idiom from `factor_engine.py` so this cannot recur
silently. Full suite 1498 -> **1535, no pre-existing failures**.

**Applied by:** morning session (manual) - harden-and-teach day, closing the
`currentPrice` fallback decision left open on 2026-09-11 and carried by nine
subsequent sessions. The investigation widened it: the item was recorded as six
price sites with zero incidence, and the same root cause turned out to be
costing real metrics at the debt and cash sites in the same four lines.

**Rollback:** `good/2026-09-24`. Reverting restores the dead fallbacks, which
means ANET and ISRG lose 45% of their quality weight and FISV 80% of its
valuation weight again.

---

## 2026-09-25 - The public methodology page stops describing a Revisions category from before 2026-09-10, and a fetch-failure rate from before the fixes

**Area:** public disclosure of methodology - `SCREENER_OVERVIEW.md`, which
`generate_dashboard.py` embeds verbatim into the `index.html` GitHub Pages
serves. No score changes in this entry.

**Changed:** four statements on the live page, three of them created by the
2026-09-10 session, which changed the Revisions weights and left every piece of
prose describing the category behind.

1. **`fy1_revision_3m` had an empty "What It Measures" cell** - the heaviest
   metric in the category at **35%**, undescribed, and the only row in the
   whole document still labelled with a raw snake_case identifier rather than a
   plain-English name. Now named **FY1 EPS Revision (3-month)** and described:
   the 90-day change in consensus current-fiscal-year EPS divided by price, so
   it reads in basis points and compares across a $20 and a $400 stock.
2. **"Analyst Surprise gets the highest weight"** - it does not, and has not
   since 2026-09-10. It is **15%** against the revision metric's **35%**,
   contradicted by the table two lines above the sentence. The paragraph now
   explains the actual ordering *and why*, which the old text never did for
   either arrangement.
3. **Limitation 5 and a trailing note both said a forward-EPS-consensus-change
   metric was "not feasible with yfinance"** and listed it as a future
   enhancement requiring FactSet or Refinitiv I/B/E/S - for a metric that had
   been live, and the category's heaviest, for 15 days. Replaced with the
   limitation that is actually true: the estimate history reaches back about
   **90 days**, so a recent revision is visible but *persistence* over CJL's
   six-month window is not.
4. **"Approximately 10-25% of tickers may fail to fetch on a given run due to
   Yahoo Finance rate limiting (HTTP 429)"** - unrelated and older. Replaced
   with the measured rate.

Step 1 also now states the two-source input fallback that the other 2026-09-25
entry made real, since it can change a published score.

**Evidence:**

- Claims 1-3 are contradicted by `config.yaml` on the same repository: the
  Revisions table's own weight column, and `metric_weights.revisions`, both
  give `fy1_revision_3m` 35% against `analyst_surprise` 15%.
- Claim 4 is contradicted by measurement: the **18** scheduled data runs from
  2026-09-02 to 2026-09-25 report **0 fetch failures across 9,036
  ticker-fetches**, counted from `logs/datarun-*.log`. `CLAUDE.md` priority 1
  recorded on 2026-09-01 that this figure was stale and asked for periodic
  re-verification; this is that re-verification, and it extends the clean run
  from 15 logs to 18.
- The replacement prose for claim 2 cites the sources the reweight was actually
  made on, which the page did not carry at all: **Chan, Jegadeesh & Lakonishok
  (1996), *JF* 51(5)** - the analyst-revision leg was the strongest of the
  three earnings-momentum measures tested, **+7.7% six-month decile spread**,
  IBES 1977-93 - and **Martineau (2022), *Critical Finance Review* 11(4)** -
  post-earnings-announcement drift **absent in large caps since 2006**, with a
  significantly negative coefficient over 2016-19, which is why the
  backward-looking surprise family was cut from 78% of the category to 45%.

**Expected effect:** none on any score. `dashboard_data.js` came back
**byte-identical** (sha256 verified against the published run), so zero payload
cost; `index.html` grows 287,316 -> 290,383 bytes for the corrected text. What
changes is that a student reading the heaviest metric in a category now finds
out what it measures, and is not told that a quarter of the universe may be
missing when the measured rate is zero.

**What was deliberately NOT done:** the fetch-reliability correction does not
claim fetches never fail. It is a free unofficial API; rate limiting stays
listed, and the sentence now points at `scripts/check_run_health.py` as the
reason a published number can be relied on - a run with price coverage under
90%, analyst-target coverage under 50%, or dispersion 20% below its trailing
median is discarded before publication. Replacing an overstated risk with an
understated one would be the same failure in the other direction.

**Validated by:** `tests/test_overview_claims.py`, **14 tests**, of which
**12 fail against the pre-change `SCREENER_OVERVIEW.md` and `index.html`**
(verified by checking both files out at `HEAD` and re-running). They are derived
from `config.yaml` rather than pinned to today's numbers: the weight multiset in
the Revisions table must equal the configured non-zero weights, the metric named
as highest-weighted must be the one that is, and a metric with non-zero weight
may not be described as infeasible. Two are general guards that would have
caught defect 1 the day it shipped - **no table cell anywhere in the document
may be empty**, and **no metric row may be labelled with a raw config key**.
Four more assert `index.html` carries the corrections, because editing the
markdown without regenerating is how all four stayed visible.

**Applied by:** morning session (manual) - harden-and-teach day. Found while
checking whether the ROIC temporal-consistency claim I had just qualified in
code was also made on the public page. It was not; these were.

**Rollback:** `good/2026-09-24`. Reverting restores the undescribed 35% metric,
the contradicted "highest weight" sentence, the claim that the live metric is
impossible, and the 10-25% fetch-failure figure.

---

## 2026-09-28 - The public methodology page is generated, so the 2026-09-25 corrections are now made where they survive a data run

**Area:** public disclosure / documentation generation. **No score, weight or
metric definition changes. No stock's composite or rank moves.**

**Changed:** the four prose corrections shipped on 2026-09-25 were written into
`SCREENER_OVERVIEW.md`. That file is **generated** - `run_screener.py` step 11
calls `generate_screener_overview()`, which overwrites it from a template on
every full run. All four were therefore reverted by the **2026-09-28 02:00 data
run** (commit `2e08f62`) and republished to the live site, three days after they
shipped. They are now made in the generator:

| # | What the live site said again on 2026-09-28 | Now |
|---|---|---|
| 1 | Revisions' heaviest metric (35%) labelled **`fy1_revision_3m`** with an **empty** "What It Measures" cell | Labelled "FY1 EPS Revision (3-month)" and described. `_METRIC_LABELS` / `_REV_DESCRIPTIONS` entries added - neither had ever existed, so the generator had emitted a blank cell since the 2026-09-10 reweight |
| 2 | "**Analyst Surprise** gets the highest weight" - 15% against 35% | Derived from `config.yaml` by a new `_heaviest()` helper, so the sentence cannot contradict the table above it again |
| 3 | Limitation 5 + a category note: the forward-EPS-revision metric is "not feasible with yfinance", a future FactSet/Refinitiv enhancement | The real residual limit - 90 days of estimate history against the six-month window Chan, Jegadeesh & Lakonishok measured |
| 4 | "Approximately **10-25% of tickers may fail to fetch** on a given run" | The measured figure: **0 fetch failures across 9,036 ticker-fetches**, 18 runs, 2026-09-02..25, plus why a bad run cannot publish (`check_run_health.py`) |

The 2026-09-25 session's own two-source-fallback paragraph (Step 1) was reverted
by the same commit and is restored the same way.

**Evidence:** a documented failure, reproducible from git. `git show 2e08f62 --
SCREENER_OVERVIEW.md` is the data run deleting all four corrections; the commit
also carries the matching 26-line change to `index.html` and `dashboard.html`,
which is how it reached the public site. Confirmed the generator is the source
rather than a merge artifact: calling `generate_screener_overview()` against the
live config reproduced the reverted file **byte-identically** (sha256 unchanged),
and `git log -- SCREENER_OVERVIEW.md` shows a second data-run commit
(`88b4b46`, 2026-09-11) in the file's history.

Item 1's underlying cause, measured across the whole config: of the **29 metrics
carrying non-zero weight, exactly one** - `fy1_revision_3m` - had neither a label
nor a description. The blank cell was not a typo but a missing registration, and
it had been live for 18 days.

**Root cause, and the part that generalises:** `CLAUDE.md` rule 10 listed
`dashboard.html`, `index.html` and `dashboard_data.js` as generated and did
**not** list `SCREENER_OVERVIEW.md`; "Where things live" filed it under
hand-maintained public docs. The 09-25 session followed the instructions it had.
Rule 10 and that entry now both name the file and point at the generator. The
deeper lesson is about the tests: **all 14 of the 09-25 tests read the committed
artifact**, so they passed on a hand-edit and were structurally blind to what the
next run would publish. Claims about generated output must be asserted against
the generator.

**Expected effect:** no ranking effect of any kind. `dashboard_data.js` is
**byte-identical** to the version the 02:00 run published (sha256 verified), so
**zero payload cost**; `index.html` moves 290,383 -> 290,393 bytes for the
corrected text. The durable effect is that the next data run no longer reverts
any of it.

**Validated by:** `tests/test_overview_is_generated.py`, **12 tests**, **all 12
failing against the pre-change tree** - 3 as assertion failures on the
generator's metric dictionaries, 9 as errors because `build_screener_overview()`
did not exist (verified by stashing `run_screener.py` and re-running). Three
properties carry the weight:

- **Every non-zero-weight metric in `config.yaml` has a label and a
  description.** This fails on the 2026-09-10 tree, the day the blank cell was
  created, rather than 18 days later when a human read the page.
- **The claims are asserted against freshly generated text**, so a regeneration
  cannot reintroduce a corrected falsehood.
- **The committed file must equal the generator's output.** This is the tripwire
  that fires on a hand-edit and names the generator in its failure message, so
  the next session cannot repeat the 09-25 mistake.

`build_screener_overview(cfg)` was split out of `generate_screener_overview()`
purely to make this testable without writing to the protected artifact; verified
behaviour-preserving (output identical to the file on disk).

The 14 tests from 2026-09-25 are **kept, not replaced**: they assert the
committed markdown and `index.html` carry the corrections, which is the
published-state half.

**Applied by:** morning session (manual).

**Rollback:** `good/2026-09-25`. Reverting restores a generator that blanks the
description of its heaviest Revisions metric and republishes all four false
statements on the next data run.

---

## 2026-09-29 - The dashboard gains the one timing fact the evidence endorses: when each company next reports

**Area:** dashboard surface / public disclosure. **No score, weight, metric
definition, percentile or rank changes.** Nothing added here is scored.

**Changed:** three `.info` fields are now captured at fetch
(`earningsTimestampStart`, `earningsTimestampEnd`, `isEarningsDateEstimate`),
carried into `stock_detail[t]["earn"]` as `{"d", "end"?, "est"}`, and rendered
as a new `earnings` sentence in the baked per-stock summary - so it appears
both on the drilldown and on every My Holdings row. Zero additional API calls:
the fields ride the same `.info` dict the fetch already pulls, on the same
footing as the business descriptions (2026-08-26).

This closes `plan/dashboard-north-star.md` **gap 4**, open since 2026-08-10 and
confirmed available 2026-09-16. It was the last of that plan's
cheap-and-high-value items, and the only one resting on a positive result rather
than on a constraint.

**Evidence:**

1. **Akepanidtaworn, Di Mascio, Imas & Schmidt (2023), "Selling Fast and Buying
   Slow: Heuristics and Trading Performance of Institutional Investors",
   *Journal of Finance* 78(6).** 783 portfolios, 4.4 million trades. Sells
   executed on a holding's earnings-announcement day **beat non-announcement-day
   sells by more than +150 bp/year**, and are the **only** sells in the sample
   that beat a random-disposal counterfactual - against a **-80 bp/year**
   deficit for sells overall. The authors read this as attention rather than
   skill: an announcement is an exogenous, pre-scheduled shock that puts a
   position in front of a manager who would otherwise not re-examine it. Buying
   performance is unchanged on those days, as the attention account predicts.

   This tool cannot supply attention, but it can supply the schedule. Note the
   symmetry: the *same paper* is already why the holdings panel refuses to rank
   by size of move (changelog 2026-09-15). This ships its positive half.

2. **This screener's own measured mechanics.** Its Valuation, Quality and Growth
   inputs come from filings and barely move between them: measured 2026-09-17
   across a month of this repo's snapshots, the largest one-month category move
   was Risk 34%, Revisions 29%, Momentum 26% and **Quality 0.2% - one stock in
   500**. A report is when those numbers are actually replaced. That makes the
   report date a statement about the shelf life of the score on screen, which is
   why the sentence sits immediately after `confidence` and nowhere else.

3. **Provider behaviour, measured across all 503 tickers on 2026-09-29.**
   Reproducible with `research/measurements/2026-09-29-earnings-date-coverage.py`
   (`--quick` for an 80-name sample):

   | Property | Measured | What it decided |
   |---|---|---|
   | Coverage | **503 of 503** carry a start date | the surface is worth building |
   | Estimated dates | **209 of 492 future dates (42.5%)**, flag never absent | `est` is load-bearing, not decorative |
   | Stale "next" dates | **11 of 503** already in the past | the drop-never-relabel guard is real, not theoretical |
   | Windows (`end` != `start`) | **0 of 503** | `end` is emitted only when it differs; no duplicate date on 500 stocks |
   | UTC vs US/Eastern date | **0 of 503 disagree** (stamps are 12:30 / 20:00 UTC only) | reading the UTC date is safe |
   | Horizon | min 0 / median 30 / max 86 days; 8 within a week | the surface is live, not dormant |

**Four constraints, each with tests:**

- **Display-only, permanently.** A proximity-to-earnings number reaching
  `raw`/`pct` would be a new factor smuggled in as a UI feature. Tests assert
  the fields are absent from `METRIC_COLS`, `METRIC_DIR`, every weight block in
  `config.yaml`, and from `raw`/`pct` in the published payload.
- **An estimated date is labelled every time.** At 42.5%, a missing flag reading
  as "confirmed" would present four dates in ten as a schedule when they are the
  provider's guess. The confirmed and estimated sentences are asserted to differ
  **only** by the appended caveat, so the uncertainty is isolable.
- **The wording and the styling do not change with proximity.** No countdown, no
  colour ramp, no badge. The evidence says announcement days are when attention
  is well spent; it does **not** say a near report is good or bad news, and an
  escalating treatment would assert the second. Two tests pin this, one on the
  prose and one on the CSS rule.
- **`earningsTimestamp` is deliberately not captured.** Measured on the same
  run: it equals the *next* date for 27 tickers and is a *past* date for 56. No
  label is true of every row. A test greps the fetcher to keep the
  obvious-looking field unread.

**One wording decision worth recording:** the horizon reads "36 days after this
run", not "in 36 days". The summary is baked into the payload at build time -
that property is why the AI chat was removed (changelog 2026-09-08) - and the
site is rebuilt on weekdays only, so a reader-relative phrasing would silently
decay into a falsehood across a weekend while still reading as current. Naming
the anchor makes a stale page obviously stale.

**Expected effect:** no stock's composite, category score, percentile or rank
moves. 491 of 502 stocks gain one sentence on the drilldown and on their
holdings row; the 11 with no scheduled next date gain nothing, rather than a
date that has already passed.

**Validated by:** `tests/test_earnings_date.py`, **54 tests, 49 of which fail
against the pre-change tree** - the 5 that pass are the display-only guards,
vacuously true while the fields did not exist. One drives the emitted script
under Node against a stubbed DOM and reads the rendered holdings row.
`tests/test_holdings_panel.py`'s exact-membership pin on `HOLDINGS_FACTS` was
updated deliberately, with the citation, exactly as it was for `input_churn`.

Verified end to end against **real provider data** before shipping, by injecting
the three columns the next live fetch will write into a scratch copy of the
2026-09-29 run directory and regenerating: 502 of 502 details carry `earn`, 208
flagged estimate, 0 windows, **491 sentences emitted and 0 of the 11 past-dated
names produced one**, and 0 advice-term breaches across all 491. Spot-checked
against hand-fetched values: AAPL 29 Oct, JPM 13 Oct, NVDA 17 Nov, HST 4 Nov,
EXPE 5 Nov (estimated) - all exact.

**Cost, measured on that full-data build:** payload **1,204.9 -> 1,212.3 KB
gzipped, +7.4 KB (+0.62%)**; `index.html` 67.5 -> 68.3 KB gzipped. For scale,
the 2026-09-08 summaries cost +101 KB gzipped.

**Not on the live site yet, and that is expected.** Today's published payload is
**byte-identical**: the 2026-09-29 02:00 fetch predates the new columns, so
`earn` is absent and no sentence renders. Every data run does a cold fetch
(verified - `00_raw_fetch.parquet` is rewritten each run and there is no `.info`
cache), so the **2026-09-30 02:00 run picks the fields up with no forced refetch
and no manual step**. Until then the footnote paragraph describes a line that is
not visible yet, under a panel that ships collapsed when empty.

**Applied by:** morning session (manual).

**Rollback:** `good/2026-09-29`. Reverting removes the surface and the three
captured fields; nothing downstream reads them, so no score is affected either
way.

## 2026-10-07 - The site stops calling the cardinal composite a percentile, and a claims register makes an unchecked claim fail the build

**Area:** description and documentation - **not scoring.** No weight, metric,
threshold, percentile rule or score changed. Verified by walking the whole
payload: of 181,446 leaves, **180,944 unchanged, 502 changed, 0 added, 0
removed**, and all 502 changes are `stock_detail.*.summary[0].t` - the one
sentence this entry is about. Every score, rank, raw value, percentile and
other sentence is byte-identical (`scripts/diff_payload.py`, written today).

**Changed:** the first sentence of every stock drilldown, Step 5 of the
generated methodology page, `README.md`, `plan/investor-profiles.md`,
`FORENSIC_AUDIT_REPORT.md`, and one test that was pinning the error. Plus
`claims.py` and `tests/test_claims_register.py`.

### What was false

`stock_summary._sentence_rank` told every reader:

> Ranks 1st of 502. Its composite of 73.8 is a percentile: it scores above 74%
> of the universe.

For the stock ranked **first of 502**, which is ahead of all of it. `Composite`
has been the **cardinal** weighted average of the category scores since Phase 13
(F1) - `compute_composite` keeps magnitude as the ranking key precisely so that
conviction reaches portfolio construction - and the percentile is the separate
`Composite_Pct` column.

**Evidence - the documented failure, re-measured on the live payload today**
(`research/measurements/2026-10-06-rank-sentence-claim.py`; re-run it, do not
trust this line):

| Measure | Value |
|---|---|
| Stocks whose printed share was wrong at all | **493 of 502** |
| Median error | **19.6 percentage points** |
| Wrong by more than 10 points | **74.9%** of stocks |
| Worst | **31.2 points** (BMY, NTAP, CRL) |
| Rank 1 (EXPE) | claimed "above 74%", is ahead of 100% |
| Rank 494 (BA) | claimed "above 31%", is ahead of 2% |

This is the same class as the 2026-08-28 weight-transparency bug: the score was
right, the explanation printed beside it was false.

### Why it survived, which is the part worth fixing

`tests/test_stock_summary.py::test_composite_is_described_as_a_universe_percentile`
**asserted the false claim**, and cited `SCREENER_OVERVIEW.md` as its authority -
while that same page's Limitation 8 said the opposite ("Do not read the cardinal
Composite as a percentile"). The page contradicted itself, a test pinned the
wrong half, and correcting the sentence would have read as a regression.

`scripts/check_published_claims.py` could not see it either: it checks specific
claims someone thought to write down, not "every sentence that says how a number
is computed". Nothing enumerated the *set* of claims, so an unchecked one was
invisible.

### What changed

**The sentence**, now true for all 502 stocks:

> Ranks 1st of 502 - ahead of 100% of the other 501 stocks. Its composite of
> 73.8 is a 0-100 score computed from its 8 category scores and their weights,
> not a percentile.

The share is `(N - rank) / (N - 1)` - exact arithmetic on two numbers printed in
the same sentence. The category count is the stock's own: measured today, 500
stocks have eight scored categories, one has six and one has five, so a
hard-coded "eight" would have been a **new** false claim for two of them.

It deliberately says the composite is *computed from* the category scores rather
than *equals* their weighted average, because a coverage discount is applied
afterwards (3 of 502 today: FDXF -0.90, PSKY -0.24, L -0.23) and the payload does
not carry the coverage figure that discount reads. Principle 5 of
`plan/calculation-transparency.md`: say what cannot be shown rather than print an
equation that does not reproduce. Stage T0b adds that step where the numbers for
it will exist.

**Step 5 of the generated methodology page** now states the cardinal composite,
adds the coverage discount with its threshold and rate read from `config.yaml`,
and names the denominator the discount uses. Edited in
`run_screener.build_screener_overview` and regenerated (rule 10).

**Six sites, not the four the plan listed.** The two extra were
`FORENSIC_AUDIT_REPORT.md`, whose own correction note had gone stale, and the
test above. `plan/investor-profiles.md` was the most dangerous: it instructed a
future session to add a client-side `rank(pct=True)*100` step "or the Balanced
profile would not reproduce the server's own published numbers" - exactly
backwards.

### A fourth defect, found today, recorded and not yet fixed

The drilldown says "The score rests on N of 18 metrics" and colours its
provenance badge at 60%/80% - the coverage discount's thresholds. But the 18 is
`factor_engine`'s hard-coded `_metric_keys` list, while the discount measures
coverage over the metrics **applicable to that stock**: `METRIC_COLS` (45) less
the ones its type does not use, so **35** for a bank-like stock and **41**
otherwise. A bank reads 12/18 = 67% and is not discounted at all. Measured on
today's payload: **62 stocks read under 80% on that badge; 3 were discounted.**

Adding the coverage rule to Step 5 without saying this would have invited the
wrong inference, so Step 5 now distinguishes the two figures explicitly. The
badge itself needs the engine to emit applicable coverage - **T0b**.
`tests/test_claims_register.py::test_confidence_metric_count_is_not_the_discount_coverage`
pins the mismatch so it cannot be quietly tidied away in either direction.

### The claims register

`claims.py` lists every sentence-template that states how a number is computed -
13 summary builders and 4 methodology-page claims - each with what it asserts,
the code that makes it true, and the test that checks it; plus `FORBIDDEN`, the
four false statements that were live until today, checked against every
published artifact. `tests/test_claims_register.py` (24 tests) makes a new
`_sentence_*` function fail the suite until it is registered, requires every
`checked_by` to name a test that exists, and requires every `detect` pattern to
still match its surface.

It earned its keep immediately: **11 of its 26 `checked_by` references were
plausible-sounding test names that did not exist.**

**Evidence that the tripwires can actually fire** - run as a negative control
before committing, and the four shipped false sentences are now parametrised
tests so the guard cannot decay into a no-op: each check rejects the input it
must (the pre-fix payload, all four false sentences, an unregistered builder, an
invented test name, a stale pattern) and none false-positives on the corrected
text. CLAUDE.md rule 8's own lesson - a tripwire wired to something that cannot
move is decoration.

**Expected effect:** none on any score, rank or ordering - by construction, and
verified by the payload walk above. The effect is on whether a reader can trust
what the page says about its own arithmetic. Payload cost **+309 bytes gzipped**
(1,278,576 -> 1,278,885; raw +37.6 KB, but the sentence is repetitive so gzip
barely moves), against a budget of +150 KB.

**Validated by:** full suite **1716 passed, 0 failed** (baseline 1692, +24);
`scripts/check_published_claims.py` PASS; `node --check` on the regenerated
payload; the payload diff above; and the page opened at 1440px and 375px for
EXPE (rank 1), JPM (bank) and FDXF (thin coverage) - the corrected sentence
renders as the lead in all three. At 375px it wraps to seven lines, which is a
real cost of saying it accurately and is the drilldown-hierarchy problem design
stage D3 exists to solve.

**Applied by:** morning session (manual), stage T0a of
`plan/calculation-transparency.md`.

**Rollback:** `good/2026-10-06`. Reverting restores a false sentence on 502
drilldowns and a self-contradicting methodology page; there is no scoring
consequence either way.


## 2026-10-07 (owner-run) - The drilldown shows the weights that were used and the numbers behind every metric, and the data run refuses to publish arithmetic that does not add up

**Area:** display and explanation. **No score, rank, weight, percentile or metric
changed.** Verified, not asserted: the committed engine and the new one were run
side by side on the latest run's percentile table (all 502 rows) and
`compute_category_scores` (all ten score columns), `Composite`, `Composite_Pct` and
`Composite_Confidence` came out **bit-identical** - rerun it with
`python research/measurements/2026-10-07-scoring-refactor-identity.py`.

**Changed:**
- `factor_engine.metric_weight_profiles()` is now the single place metric weights are
  resolved (generic / bank / Piotroski-conditional low-valuation / Piotroski growth-trap).
  `compute_category_scores` scores from its tables and records which table each stock
  used (`_wp_<category>`); the dashboard publishes the same tables
  (`weights.profiles`) and each stock's choice (`wp`). `applicable_coverage()` is the
  single source of the coverage figure the composite discount reads; it is recorded
  (`_cov_*`) and published as `cov`. The "N of 18 metrics" badge and sentence now read
  that same figure (35 for a bank-like stock, 41 otherwise).
- The engine now also records, additively, the figures behind the scores for display:
  the nine Piotroski signals (`_pio_signals`), the eight Beneish indices
  (`_beneish_idx`), and the EV, EBITDA and free cash flow the scorer actually used
  (`_ev_used`, `_ebitda_used`, `_fcf_used`, `_ebitda_nd_used`). `SECTOR_MIN_PEERS` names the
  "fewer than 10 sector values -> rank against the universe" rule the scorer already applied.
- `metric_lineage.py` is the registry: formula, named inputs, caveat and, for 24 metrics,
  a function that rebuilds the value from the published inputs. `calc_trace.py` recomputes
  any stock's category scores and composite from the payload alone with no engine import.
- `generate_dashboard.py` refuses to build a payload whose scores do not rebuild from its
  own weights (`CalculationMismatch`); the data loop's publish gate now also runs
  `tests/test_calculation_reproducibility.py` and `tests/test_metric_lineage.py`.
- `run_context.config_hash` includes `scoring_schema: 2`. The scored-data cache is keyed
  by config alone; a warm start after an engine change served a table without the new
  columns on 2026-10-07 and the build guard (correctly) refused it.
- Payload: `peers` is now tickers only (the browser rebuilds every other peer column from
  `stock_detail`; the full rows were read only at build time by the summary sentence).
  Net payload: **1,268,733 bytes gzipped against 1,278,885 before** - flat, with the new
  per-metric inputs (+142 KB) paid for by the peer slimming (-170 KB).

**Evidence (a documented failure, three of them, each reproducible):**
1. The drilldown printed the generic metric weight for every stock; the scorer used bank,
   Piotroski-conditional and renormalised weights - **333 of 4,010 stock-category pairs,
   275 of 502 stocks** did not reproduce from what was on screen
   (`research/measurements/2026-10-06-calculation-reproducibility.py`). JPM's Valuation panel
   showed three heavily weighted metrics as N/A, labelled P/B "Inactive", and printed a score
   nothing on screen produced.
2. The composite line omitted the coverage discount (3 stocks: FDXF, L, PSKY).
3. The "N of 18 metrics" count was a fixed list, not the coverage the discount reads: 62
   stocks read under 80% on the badge while 3 were discounted.
(The fourth, the composite called a percentile, was fixed on 2026-10-07 morning - see above.)

**Expected effect:** none on any score or rank. A reader can now follow any number to its
inputs and rebuild it.

**Validated by:** after the change **4,010 of 4,010** category scores and **502 of 502**
composites rebuild from the payload; `scripts/audit_stock.py --all` independently
reproduces **502 of 502** stocks, including every percentile from its sector peers and
every metric equation from its inputs; the 24 recomputable metrics rebuild at 99.5%-100%
(lowest: ROIC 441/443, net debt/EBITDA 437/439); full suite **1,806 passed**.

**Backtest observation (not decision-grade, rule 5):** none used.

**Found and recorded, deliberately not changed** (each is a methodology question and rule 4
requires research, not a patch). From the lineage audit, verified against the live payload:
- `operating_leverage` is scored lower-is-better with no handling of negative values: **95 of
  393** values are negative and average the **84th** sector percentile against the **37th** for
  the rest - earnings falling faster than revenue ranks best. 8% of non-bank Quality.
- "Year-over-year" growth (`revenue_growth`, Piotroski signals 3/8/9, the Company Snapshot's
  YoY figures) compares the trailing-twelve-month figure with the fiscal year *before the latest
  completed one*, so the window is roughly 12-21 months (AAPL: TTM to June 2026 against
  FY2024). 
- `ev_ebitda` and `net_debt_to_ebitda` use two different EBITDA definitions, neither equal to
  the EBITDA in Company Snapshot; `return_6m` is a 6-1 month return despite its label; the
  Sortino denominator is the deviation of shortfalls about their own mean.
These are tracked as open item 0.9 in `CLAUDE.md` and `OWNER_FOCUS.md`; the drilldown states
each one in plain words next to the metric.

**Applied by:** owner-run interactive session (2026-10-07), at the owner's request.
**Rollback:** tag `good/2026-10-07` (the 06:38 nightly merge, immediately before this change).


## 2026-10-08 - `max_drawdown_1y` measures the fall of the price path, not of a series that is neither price nor log

**Area:** metric definition (`risk` category, `max_drawdown_1y`, 2.86% of composite weight).

**Changed:** `factor_engine.compute_metrics` step 16d built the path it measured
the drawdown on with

    _cum = np.cumprod(1 + _daily_all)

where `_daily_all` holds **log** returns - `fetch_fundamentals` stores
`np.log(closes / closes.shift(1))`. Compounding log returns as if they were simple
returns produces a series that is neither the price path nor the log path. It is
now

    _cum = np.exp(np.cumsum(_daily_all))

which is the price path. Two smaller corrections in the same block: the return
series is now read in **date order** rather than relying on the fetch's dict
insertion order (the drawdown is order-dependent; volatility and Sortino are not),
and the engine publishes the two closes the fall was measured between
(`_mdd_peak`, `_mdd_trough` and their dates), so the drilldown shows the division
instead of a sentence describing it.

**Evidence:** a documented arithmetic error, demonstrated on real data - not a
backtest number and not this system's IC series.

- **The definition.** Maximum drawdown is defined on the price or equity path:
  `min_t (P_t - max_{s<=t} P_s) / max_{s<=t} P_s`. Magdon-Ismail & Atiya,
  "Maximum Drawdown", *Risk* 17(10), 2004; Chekhlov, Uryasev & Zabarankin,
  "Drawdown Measure in Portfolio Optimization", *International Journal of
  Theoretical and Applied Finance* 8(1):13-58, 2005. Both take the running
  maximum of the cumulative value process. `cumprod(1 + ln(1+r))` is not that
  process, and is not a quantity either paper or any practitioner definition
  uses.
- **Direction of the error is not ambiguous.** Since `ln(1+r) <= r`, the old
  series drifts below the true path, and because the drift compounds
  path-dependently the peak-to-trough *ratio* taken on it is wrong by an amount
  that grows with volatility.
- **Size, measured on 50 real 13-month histories** (large-cap S&P names,
  `research/measurements/2026-10-08-max-drawdown-log-return-compounding.py`,
  reproducible): the old formula reported a **larger** fall than the price path
  for **50 of 50** tickers. Median **1.09pp**, mean 1.42pp, max **4.70pp** -
  AMD **-32.46%** against an actual **-27.76%**; NFLX -50.47% against -46.91%;
  UNH -32.15% against -28.96%. The smallest error was 0.15pp (UNP).
- **It reached the ranking.** Over those 50 names Spearman between the two is
  0.996, but **27 of 50 move at all** and the largest move is **4 places**. The
  error is largest for the most volatile names, so a tail-risk metric was
  penalising hardest exactly the stocks it exists to separate - the bias is
  correlated with the signal rather than noise around it.

**Expected effect:** every stock's `max_drawdown_1y` becomes a smaller (less
negative) number. Because the metric is scored as a sector percentile the level
shift is largely absorbed; what changes is the *ordering* among stocks whose
errors differed, which is concentrated in high-volatility names.
`max_drawdown_1y` carries 20% of the Risk category and Risk carries 10% of the
composite, so 2.86% of composite weight is affected.

**Measured effect**, on the full 502-stock rescoring run `f387d63484ef` against
the payload the 02:00 run published
(`research/measurements/2026-10-08-drawdown-fix-effect.py`, reproducible against
the previous commit):

| | |
|---|---|
| Direction | smaller fall for **499 of 499** stocks, larger for 0 |
| Size | median **+1.317pp**, mean +1.742pp, min +0.108pp, max **+13.520pp** |
| Largest | SNPS **-52.68% -> -39.16%**; FISV -77.40% -> -67.48%; APP -72.38% -> -63.44%; SMCI -73.00% -> -65.01% |
| Sector percentile | Spearman 0.993; **264 of 499** move more than half a point; largest move **24.3** points |
| Composite | **272 of 502** move more than 0.05; median \|move\| **0.070**; max **4.19** |
| Rank | **379 of 502** move; median 1 place; max **22** places; Spearman 0.9996 |
| Top 10 | same ten names; BBY/APA swap 3rd-4th and CAH/INCY/BMY reorder 7th-9th |

**The 50-ticker sample understated the tail by a factor of three.** It gave a
median 1.09pp and a max 4.70pp; the full universe gives 1.317pp and 13.52pp,
because the sample was deliberately large-cap and the error grows with
volatility - SNPS, APP, SMCI and NCLH are exactly the kind of name it was
missing. Recorded here rather than quietly updated: the pre-registered estimate
was right about the direction and the median and wrong about the extreme.

**Validated by:** `tests/test_max_drawdown_price_path.py`, 11 tests, written
against price paths whose drawdown is known by construction rather than against
recorded numbers: a 150 -> 90 sawtooth must give exactly -40%; a rising series
0%; the deepest fall wins over the most recent; a random path must match the
textbook definition applied straight to the closes to 1e-9; a shuffled fetch dict
must still give the chronological answer; and one test keeps the old formula
present as the thing that must not come back, asserting it reports a strictly
deeper fall. The published pair rebuilds the published value through
`metric_lineage.RECOMPUTE` and the row's equation, and
`tests/test_metric_lineage.py`'s equation pass now checks that division against
every stock's scored value.

**Frontend, same commit (CLAUDE.md 0.8c):** the metric's drilldown row opens to
`($158.10 at the trough - $214.30 at the prior peak) / $214.30 at the prior peak
= -26.2%` with both dates, instead of the sentence "Largest fall from a peak over
about 13 months". It is the engine's own pair, published from the one place it is
computed; the page does not re-derive it. `max_drawdown_1y` moves out of
`SOURCES` and into `EQUATIONS` as exact. This takes the share of composite weight
whose arithmetic is shown on the page from **77.4% to 80.3%**
(`research/measurements/2026-10-08-equation-coverage.py`).

**Backtest observation (not decision-grade, rule 5):** none used, and none needed
- the justification is that the old expression did not compute the quantity its
own label, its own code comment and its own published formula claimed.

**Applied by:** morning session (manual), 2026-10-08.
**Rollback:** tag `good/2026-10-07`, or revert the step 16d hunk in
`factor_engine.py` together with the `metric_lineage.py` entry - they must move
together or the suite fails, which is the point.

---

## 2026-10-08 - `factor_vol_history.csv` holds one row per run date, so the momentum-weight regime is not decided by repeated days

**Area:** scoring input (`adjust_momentum_weight`, the momentum/valuation weight
tilt). **No formula, threshold or weight definition changed**; what changed is
the sample the existing rule reads.

**Changed:** `adjust_momentum_weight` appended a row to
`factor_vol_history.csv` on every call. It then ranks the current run's momentum
dispersion against **every row in that file** and uses the percentile to classify
the regime - below p25 is LOW VOL (momentum weight up, funded from valuation),
above p75 is HIGH VOL (momentum down, redistributed to quality and valuation). A
day with two runs therefore put two observations of one day's data into the
distribution. It now **replaces** the row for the current date.

**Evidence:** a documented failure, measured 2026-10-08 on the committed file -
**72 rows for 52 distinct dates**, with `2026-02-21` appearing **nine** times,
`2026-02-24` five, `2026-07-28` four, and four more dates twice. Twenty of 72
rows (28%) were repeats of a day already counted. This is the same defect as
`improvement/dispersion_history.csv` and `improvement/snapshots/` (CLAUDE.md
priority 0.6, closed the same day); the reason it is in *this* file rather than
only in the nightly log is that this one feeds scoring and the other two do not.

**Expected effect:** the percentile thresholds move slightly; the regime
classification changes only where a run sat near p25 or p75.

**Measured effect:** on the run published today the thresholds moved from
`p25=25.57, p75=26.59` to `p25=25.57, p75=26.27` - so the distribution did
change - but today's dispersion of 25.15 classifies as **LOW VOL** either way,
and the adjusted weights are identical under both: **momentum 14.95, valuation
20.05, quality 22.00**. **The published payload is therefore unaffected.** The
defect was capable of flipping a regime and did not happen to today; it is fixed
on that basis, not on a realised loss.

**Validated by:** `tests/test_one_observation_per_run_date.py` - three runs on one
day leave one row; earlier dates survive the rewrite; and a tripwire asserts the
committed file never repeats a date. `scripts/repair_one_observation_per_date.py`
collapsed the history 72 -> 52 rows, keeping the last row per date, which is the
rule `compute_forward_returns` already applied to snapshots.

**Backtest observation (not decision-grade, rule 5):** none used.

**Applied by:** morning session (manual), 2026-10-08.
**Rollback:** tag `good/2026-10-07`. Reverting restores a 72-row file in which
28% of rows are repeated days; it would not change today's published weights.

---

## 2026-10-09 (owner-run) - `operating_leverage` leaves the Quality score; its 8 points go to the other six in proportion

**Area:** metric weights (Quality, non-bank)
**Changed:** `metric_weights.quality.operating_leverage` 8 -> **0** (candidate: still computed,
published and shown, with a "why not used" line). The freed points are redistributed in
proportion to the existing weights and rounded to whole numbers, because `schemas.py` requires
each category to sum to 100: ROIC 27 -> **29**, gross profit / assets 20 -> **22**, net debt /
EBITDA 18 -> **20**, Piotroski 15 -> **16**, accruals 5 -> **5**, Beneish 7 -> **8**. Bank
weights are untouched (banks never carried it). The metric's definition is unchanged.

**Evidence** (`research/2026-10-09-operating-leverage.md`; CLAUDE.md open item 0.9(a)):
- *Measured on this system, run `a2d76219dc0a`* (`research/measurements/2026-10-09-operating-leverage.py`):
  95 of 392 values are negative and **85 of those are margin squeezes** (revenue up, operating
  profit down); they averaged the **84th** sector percentile against **37th** for the rest. 49
  values exceed +/-10. For the 31.9% of companies whose revenue moved less than 5%, the median
  magnitude is 4.47 against 1.64 where revenue moved more than 10% - the denominator, not cost
  structure. Rank correlation with the other six Quality metrics: -0.09 to +0.15.
- *Literature:* DOL is an elasticity; the two-point ratio is its crudest estimator, and even
  multi-year time-series estimates are imprecise and biased below one (Lord 1998, *Financial
  Review* 33(2)). On direction, Novy-Marx (2011, *Review of Finance* 15(1)) finds a cost-based
  operating-leverage measure *predicts higher* returns and that sorts on it earn significant
  excess returns; later work finds the relation conditional or non-monotonic (García-Feijóo et
  al. 2024; Kogan, Li, Zhang & Zhu 2025 working paper). No source found supports scoring lower
  operating leverage as better in a return-oriented ranking.
- *Practice:* MSCI's Quality Indexes use ROE, debt/equity and **earnings variability** (5-year
  standard deviation of EPS growth); AQR's Quality Minus Junk (Asness, Frazzini & Pedersen 2019)
  uses profitability, growth and safety, with safety's fundamental leg the **volatility of ROE**
  over 60 quarters. Neither uses operating leverage. The durability the config comment intended
  is measured in practice by earnings variability, which the screener does not yet have.

**Expected effect:** small. Re-scoring the run's own table with the engine's own functions:
rank Spearman **0.9976**, **1** change in the top 25, 4 in the top 50, median move 5 places
(largest 36); Quality scores move 1.9 points on average. The change removes a metric that
rewarded deteriorating margins rather than adding a new bet.

**Validated by:** the measurement script above; `tests/test_golden.py` regenerated with only
`quality_score` and `Composite` changing on the fixture; the full suite; the dashboard build's
own reproduction of every published score (`calc_trace`) on the first run with the new weights.

**Backtest observation (not decision-grade, rule 5):** none used.

**Follow-up opened:** an `earnings_variability` candidate (weight 0) from SEC XBRL `companyfacts`,
which carries the 5+ years both MSCI and AQR require and the run can now reach.

**Applied by:** owner-run session, 2026-10-09.
**Rollback:** tag `good/2026-10-08-owner-4` (restores 27/20/18/15/5/8/7).

---

## 2026-10-09 (owner-run) - `earnings_variability` joins Quality as a weight-0 candidate (five years of ROE from SEC filings)

**Area:** metric registry (new candidate, Quality)
**Changed:** new metric `earnings_variability` = sample standard deviation of annual ROE (net
income / year-end shareholders' equity) over the last five complete calendar years, from the
SEC's XBRL frames API (`sec_fundamentals.py`); all five years required and equity must be
positive. Lower is better. **Weight 0** in both the generic and bank tables; listed in
`improvement_engine.CANDIDATE_METRICS`. `METRIC_COLS` 45 -> 46. The drilldown shows the five
years and the arithmetic.

**Evidence:** the gap found by `research/2026-10-09-operating-leverage.md` section 6. Both
published practitioner definitions of quality measure durability by earnings variability -
MSCI's Quality Indexes (5-year standard deviation of EPS growth) and AQR's Quality Minus Junk
(Asness, Frazzini & Pedersen 2019: standard deviation of ROE, 60 quarters, or five fiscal years of
annual ROE where quarterly data is unavailable - the rule used here). Yahoo's statements carry
four annual years, so neither could be computed until the run had SEC access (2026-10-08).

**Why a candidate, not weighted:** no note yet weighs it against what Quality already holds
(ROIC and gross profit / assets are levels of the same profitability this measures the
stability of), and ROE with a small equity base is large and volatile - Apple's ROE runs
127-176% after buybacks, so its variability is 0.20 against Coca-Cola's 0.013. Those are
questions for a research note before any weight, per rule 4.

**Expected effect:** none on category scores. One indirect effect, measured: the composite's
coverage discount counts every applicable metric, candidates included, so the applicable set
grows 41 -> 42 (35 -> 36 for banks). On run `a2d76219dc0a` that changes the discount for **2**
stocks - Loews +0.05 and FDXF -0.10 composite points; no other stock is below the 80% threshold
either side. Coverage, measured the same day: 442 of 503 stocks have all five years; 59 do not
(159 company-years of non-positive equity, 33 with no net-income tag in the frames, Exxon under a
new registrant CIK with two years of history).

**Validated by:** `tests/test_sec_fundamentals.py` (fixture frames; the published five ROEs
rebuild the published value for every stock once a run carries them).
**Backtest observation (not decision-grade, rule 5):** none used.
**Applied by:** owner-run session, 2026-10-09.
**Rollback:** revert the commit; the metric is weight 0, so scores are unaffected either way except
the two coverage-discount changes above.

---

## 2026-10-09 (owner-run) - `revenue_growth` compares periods exactly one year apart

**Area:** metric definition (Growth)
**Changed:** `revenue_growth` from TTM revenue / `totalRevenue_prior` - which for **502 of 502**
stocks fell back to the fiscal year *before* the latest completed one - to **the latest quarter
over the same quarter a year earlier** (kept only when the two are 350-380 days apart), falling
back to **the latest fiscal year over the one before**. `_revg_basis` records which. Weight
unchanged (25% of Growth). The page shows the two quarters and their dates.

**Evidence** (`research/2026-10-09-revenue-growth-window.md`):
- *Measured:* the old comparison spanned 12 to 23 months depending on the fiscal calendar - 18 for
  December year-ends (363 of 466 with a known year-end), 12 for May-July, 21 for August-October -
  so companies in the same sector were compared over different spans on the same day, and the
  median "YoY" growth read 11.0% against 6.95% fiscal-year-on-fiscal-year.
- *Literature:* quarterly revenue is modelled as a seasonal random walk whose benchmark is the
  same quarter a year earlier (Jegadeesh & Livnat 2006, *JAE* 41, SURGE).
- *Practice:* "quarterly revenue growth (yoy)" is the vendor convention; the new figure equals
  Yahoo's own `revenueGrowth` field for Alphabet (0.242) and Microsoft (0.177).

**Expected effect:** Growth-category reordering within sectors; against the fiscal-year
alternative 13.5% of stocks would move more than 20 sector-percentile points, and the
quarter definition is expected to move a similar share. **Measured effect on the first run:**
recorded below by the session that runs it.

**Not changed (same defect, own fix next):** Piotroski signals 3/8/9 and the Company Snapshot's
YoY lines still compare TTM with the fiscal-year-before-last; Piotroski defines them on annual
data, so their fix is fiscal year vs fiscal year.

**Validated by:** live smoke test (GOOGL and MSFT on the quarter basis, KIM falling back to annual);
`metric_lineage.EQUATIONS["revenue_growth"]` and `RECOMPUTE` updated in the same commit, so the
equation tests hold the page to the engine at a 99% bar on the first run.
**Backtest observation (not decision-grade, rule 5):** none used.
**Applied by:** owner-run session, 2026-10-09.
**Rollback:** revert the commit (restores the TTM / fallback comparison).

---

## 2026-10-09 (owner-run) - Piotroski signals 3, 8 and 9 compare two fiscal years, as Piotroski defines them

**Area:** metric definition (Quality, `piotroski_f_score`)
**Changed:** signal 3 (ROA rose), 8 (gross margin rose) and 9 (asset turnover rose) from TTM
figures against the fiscal year before last (12-23 months apart; see the revenue-growth entry
above) to **the latest fiscal year against the one before**, with ROA and turnover on
**beginning-of-year total assets**. New fetch fields `_ni_a0/_ni_a1`, `_gp_a0/_gp_a1`,
`_ta_a1/_ta_a2` (annual statements). Missing annual inputs make the signal untestable. Signals
1, 2, 4 (current-period levels) and 5-7 (quarter-end balance sheet vs the same quarter a year
earlier) are unchanged. Weight unchanged (16% of Quality since this morning).

**Evidence:** Piotroski, J. (2000), *Journal of Accounting Research* 38 (supplement), 1-41: every
change signal is defined on annual Compustat data, year t against t-1, with ROA = net income
before extraordinary items / beginning-of-year total assets and turnover = sales / beginning
total assets. The old comparison's window is measured in
`research/2026-10-09-revenue-growth-window.md` (18 months for December year-ends, 12 for May-July).

**Expected effect:** a minority of F-scores move by one or two points; on the 10-stock fixture 2 of
10 changed (JNJ 8 -> 7, PG 8 -> 6). **Measured effect on the first live run:** recorded below by
the session that runs it.

**Validated by:** `tests/test_metrics.py::TestPiotroskiFScore` (inputs extended to the annual
fields); golden fixture regenerated with the annual fields mapped from the existing ones.
**Backtest observation (not decision-grade, rule 5):** none used.
**Applied by:** owner-run session, 2026-10-09.
**Rollback:** revert the commit.

---

## 2026-10-09 (owner-run) - One EBITDA; labels that say what is measured

**Area:** metric definition (Quality: `net_debt_to_ebitda`), display labels
**Changed:** (1) `net_debt_to_ebitda` now uses the EBITDA `ev_ebitda` resolves (EBIT + |D&A|,
Yahoo's reported EBITDA only when a component is missing) instead of its own copy, which kept the
`D&A >= 0` gate Phase 13 (F36) had removed from the valuation block. The Company Snapshot's
EBITDA is that same figure, not Yahoo's reported one. (2) Labels: `return_6m` "6M Return" ->
**"6-1M Return"** (it has always been six months ago to one month ago, like 12-1);
`max_drawdown_1y` "Max Drawdown (1Y)" -> **"Max Drawdown (13M)"**; the methodology page's
volatility and drawdown descriptions say "about 13 months". CLAUDE.md 0.9(c) and (d).

**Evidence:** a *documented defect*, not a research claim: two definitions of one quantity
inside one score, and labels that disagree with the code - both found by the 2026-10-07 lineage
audit. Measured on run `a2d76219dc0a`: the two EBITDAs were identical for all 442 stocks that had
both, so the merge prevents divergence rather than correcting a live difference.

**Expected effect:** none on today's scores (identical EBITDAs; labels only). The windows behind
the 13-month labels are unchanged - shortening them to exactly 252 days would be a methodology
change of its own and is not justified by anything found here.
**Validated by:** full suite; the dashboard build's score reproduction on the next run.
**Backtest observation (not decision-grade, rule 5):** none used.
**Applied by:** owner-run session, 2026-10-09.
**Rollback:** revert the commit.

---

## 2026-10-09 (owner-run, evening) - Measured: the day's changes on the first full run

**Area:** all of the 2026-10-09 entries above, together
**Measured on:** evening run `0786662988b8` (fresh fetch after the close) against the 02:00 run
`a2d76219dc0a`. Data and method both changed between them, so this is the combined effect; the
per-change figures are in each entry. `research/measurements/2026-10-09-day-effect.py` (output beside it).
- Composite-rank Spearman **0.935**; top 25: 19 in both; median rank move 24 places.
- Category score Spearman: Growth **0.703**, Revisions 0.927, Quality 0.928, Valuation 0.979, Momentum
  0.991, Risk 0.998, Size 0.999, Investment 1.000.
- Trap flags: value 122 -> 46, growth 125 -> 66. Momentum weight 13% (the regime rule is off; it was
  14.95% this morning).
- Largest moves, each traced to a documented change: GILD 349 -> 41 (operating income without a one-off
  acquired-R&D charge; ROIC -2.6% -> 32%), FTV 167 -> 345 and COO 291 -> 423 (forward EPS growth 71% and
  61% -> one-basis 5.9% and 1.6%), TROW 131 -> 65 (generic metric set), AMCR 49 -> 165 (zero-estimate
  placeholder and stale surprises no longer scored).

**Not evidence for any change** (rule 4): this records what the changes did, not whether they predict
returns. The first `1m` IC observation that includes tonight's ranking matures around 2026-11-09.

---

## 2026-10-09 (owner-run, third review) - Corrections before publishing

**Area:** coverage count, forward_eps_growth, the valuation-history context card, the audit script
**Changed:**
- **Beneish is not counted as missing for Financials** (`_beneish_na`; `applicable_coverage`). Since the
  same day's restriction it is never computed for them, so all 30 generic-set financials were short one
  of 27 applicable metrics on the "N of 27" badge and ERIE's coverage discount rose (1.4% -> 2.0%).
- **A stale earnings history is not a forward-EPS base.** The surprise metrics already skipped a history
  whose newest quarter is >200 days old; `forward_eps_growth` still summed it (AMCR: next 12 months
  against calendar 2025, ~21 months - the span the morning's change removed). 1 stock.
- **Valuation history (context):** free-cash-flow yield takes operating cash flow and capex for the
  *same* period (VLO paired cash flow to 2026-06 with capex to 2025-09; 8 stocks today, 237 historical
  points); "today" must rest on a period ended within 200 days (VTRS showed a fiscal-year-old -17.1%
  against Yahoo's -2.0%); the monthly price cache never stores the current part-month bar, which it
  would later have used as that month's close.
- **`scripts/audit_stock.py`** uses the engine's midpoint percentile; it had reported 0 of 501
  reproducing against a payload built with the day's code (now 501 of 501). A test pins it to
  `factor_engine._directed_pct`.
- The beat score, fractional since its rescale (FDX 8.33), displays as such; its description says so.

**Evidence / reasoning:** a third independent review of the afternoon's commits, each item measured on
the 12:24 rehearsal run against the SEC facts cache.
**Validated by:** `tests/test_valuation_history.py` (3 new), `tests/test_audit_stock_matches_engine.py`,
the suite.
**Applied by:** owner-run session, 2026-10-09. **Rollback:** revert the commit.

---

## 2026-10-09 (owner-run) - The Beneish score and channel-stuffing flag skip every Financials stock

**Area:** beneish_m_score (8% of non-bank Quality), the Beneish and channel-stuffing flags
**Changed:** neither is computed for a GICS Financials stock, bank-like or not. Before, only bank-like
stocks were skipped, so payment processors and exchanges were scored on it, and the GICS bank-like
rule (same day) would have extended it to insurance brokers and asset managers.

**Evidence / reasoning:** Beneish's 1999 model was estimated on a sample that excluded financial
firms, whose sales and receivables mean something different - reported consistently by secondary
sources (Wikipedia; CBIZ; GuruFocus; Seeking Alpha); the original paper (*FAJ* 55(5)) is paywalled and
its sample section was not read directly. The case in point: an insurance broker's receivables are
premiums it collects for insurers, and AON's receivables index read 3.52 - a "manipulation" signal
from the business model. `research/2026-10-09-bank-like-financials.md`.
**Expected effect:** Financials on the generic set (30 stocks) score Quality without Beneish (its
weight redistributes within the category); none can carry the Beneish or channel-stuffing badge.
**Validated by:** `tests/test_bank_like.py::test_beneish_and_the_channel_flag_skip_every_financial`.
**Applied by:** owner-run session, 2026-10-09.
**Rollback:** revert the commit.

---

## 2026-10-09 (owner-run) - Which financials are scored as banks is decided by GICS sub-industry

**Area:** the metric set (bank or generic) for Financials stocks - Valuation and Quality
**Changed:** `_is_bank_like` classifies on the GICS sub-industry from the S&P 500 list, which the
universe loader now keeps (`sp500_tickers.json` carries it) and the run attaches to each stock before
scoring. Bank set: banks, consumer finance, mortgage finance, insurers, reinsurance, multi-sector
holdings, investment banking & brokerage. Generic set: insurance brokers, asset management,
exchanges & data, payment processing. Bank-set exceptions inside Asset Management & Custody Banks,
each with a stated reason: BNY, STT, NTRS (custody banks with deposits), APO, KKR (consolidated
insurers), AMP (owns a bank and a life insurer). The rule also reads the GICS sector instead of
Yahoo's, so XYZ, CPAY, JKHY, FIS, GPN and FISV now reach it by design rather than by accident.
Without a sub-industry it falls back to Yahoo's industry (dashes normalised; EG's "Insurance -
Reinsurance" no longer missed). A stock reaching the bank set only by default is logged by name.

**Evidence / reasoning:** `research/2026-10-09-bank-like-financials.md`. 26 of the 59 bank-set stocks
got there only by the default for an unlisted Yahoo industry - asset managers, insurance brokers,
broker-dealers - putting TROW's 72% equity ratio at the 99th percentile and AON's goodwill-driven 6.1x
P/B at the 9th. The dividing line, from Damodaran (*Investment Valuation* ch. 21) and practice
(insurance brokers and asset managers on EV/EBITDA and P/E; banks, insurers and broker-dealers on P/B
against ROE): whether liabilities are an operating input. Fama & French (1992) exclude financials
because their leverage "probably does not have the same meaning".
**Expected effect:** 13 stocks move to the generic set (TROW, BLK, BEN, IVZ, BX, ARES, AON, AJG, BRO,
WTW, MRSH, ERIE, COIN), none the other way; 46 bank set, 30 generic, 0 by default. Measured offline on
run a2d76219dc0a: TROW 130 -> 89, AON Valuation 25 -> 51, ERIE 328 -> 454 (Yahoo gives it no EBITDA or
gross profit, so it is scored on 21 metrics); 346 ranks move by a mean of 2.8 places. Measured again on
the first full run after the change.
**Validated by:** `tests/test_bank_like.py` (20 tests, including that no constituent reaches the
default and that scoring reads the GICS fields).
**Applied by:** owner-run session, 2026-10-09.
**Rollback:** revert the commit; without `_gics_sub` the rule falls back to Yahoo's industry.

---

## 2026-10-09 (owner-run, same day) - Correction: no forward EPS growth from a loss base

**Area:** forward_eps_growth (45% of Growth)
**Changed:** when the last four reported quarters sum to zero or a loss, `forward_eps_growth` is
missing (`_feg_basis = "loss_base"`) instead of (next 12 months - base) / max(|base|, $1).

**Evidence / reasoning:** found by measuring the first full rehearsal of the MSCI construction shipped
earlier the same day. **8 of 490** stocks had a loss base, and every one with a positive forward figure
hit the +150% cap: GILD (four quarters -$0.39 after a one-off acquired-R&D charge) went from Growth 29
to 81 and rank 349 to 157; IP, TTWO, LYV, ECHO, COIN likewise; ARE and MRNA, losses narrowing, read as
growth. A growth rate from a negative base has no meaning - its sign flips and its size is set by how
small the loss was - which is why practice reports it as not meaningful. The old construction's F5
ratio guard had excluded these; the new one had no guard for them. A ratio guard was considered and
rejected: of the 13 stocks with forward / base above 2, most are genuine cyclical growth (AMD, STX,
WDC, SNDK). MRK (base depressed by a one-off charge, +143%) is a known residual of the construction.
`research/2026-10-09-forward-eps-growth.md` (addendum).
**Expected effect:** 8 stocks lose the metric (weight redistributes within Growth).
**Validated by:** `tests/test_forward_eps_growth.py` (7 tests - the first unit tests of the 12-month
blend itself).
**Applied by:** owner-run session, 2026-10-09.
**Rollback:** revert the commit.

---

## 2026-10-09 (owner-run, metric audit) - Net debt nets the same cash as enterprise value

**Area:** net_debt_to_ebitda (Quality)
**Changed:** net debt = balance-sheet debt minus cash, cash equivalents **and short-term investments**
(the balance sheet's combined line; cash alone where it has none). It was cash and equivalents only.

**Evidence / reasoning:** enterprise value in the same screener nets Yahoo's `totalCash`, which includes
short-term investments, so one company had two net debts: 14 non-banks (MSFT, NVDA, GOOGL among them)
were net cash by the EV definition and net debt by this one; 34 ratios differed by more than 0.25x
(audit, run a2d76219dc0a). Equity practitioners define net debt as debt less cash and marketable
securities; within one tool the definition must be the same in both places.
`research/2026-10-09-metric-audit.md`.
**Expected effect:** lower net debt / EBITDA for cash-rich companies holding treasuries; some move to
exactly 0.0 (net cash). Measured on the first run after the change.
**Validated by:** `tests/test_metric_lineage.py` (the page's equation rebuilds the scored value from the
published inputs).
**Applied by:** owner-run session, 2026-10-09.
**Rollback:** revert the commit.

---

## 2026-10-09 (owner-run, metric audit) - `earnings_acceleration` leaves the Revisions score

**Area:** Revisions category weights (the category's 10% of the composite is unchanged)
**Changed:** `earnings_acceleration` 20 -> **0** (a recorded, displayed candidate, with its reason on
the page). Its 20 points go to the category's non-surprise metrics in proportion: `fy1_revision_3m`
35 -> **48**, `price_target_upside` 10 -> **13.5**, `short_interest_ratio` 10 -> **13.5**. The surprise
family (`analyst_surprise` 15, `consecutive_beat_streak` 10) stays at the 25 points it already had.

**Evidence / reasoning:** `research/2026-10-09-metric-audit.md`. The metric is the latest quarter's
surprise minus the prior quarter's. Measured on 496 stocks: Spearman **+0.40** with the latest surprise
and **-0.54** with the prior one, while consecutive surprises correlate **+0.38** - so it marks a stock
down for having beaten last quarter, though surprises persist (Bernard & Thomas 1990). A quarter of its
extreme deciles involve a one-off surprise above 100% (5% overall) - REIT property sales, special items.
No study supports the *change* in analyst surprise as a return predictor; He & Narayanamoorthy's
"earnings acceleration" is a different quantity (the change in year-on-year EPS growth, six quarters of
EPS). The 2026-09-10 reweight kept it at 20 as "genuinely independent" of the other surprise metrics;
the independence turns out to be mostly the noise of differencing two volatile ratios. The freed
weight goes to the non-surprise metrics, not back to the surprise family, because Martineau (2022)
finds the surprise drift absent in large caps since 2006 - the reason that reweight cut it.

**Expected effect:** Revisions = FY1 revision 48 / surprise 15 / target 13.5 / short interest 13.5 /
beat 10. Weighted metric count 28 -> 27 (24 for banks), so the coverage discount's denominator follows.
Look-ahead buckets move 0.35pp (`lookahead.weight_buckets`: 28.35 price-restatable, 48.65 point-in-time).
**Validated by:** `tests/test_fy1_revision.py` (weights), `tests/test_overview_claims.py` (the page's
table equals config), golden fixture; measured on the first run after the change.
**Applied by:** owner-run session, 2026-10-09.
**Rollback:** restore the five weights in `config.yaml` and `schemas.py`.

---

## 2026-10-09 (owner-run, metric audit) - Operating income, not Yahoo's 'EBIT', in ROIC, EV/EBITDA and net debt / EBITDA

**Area:** ROIC, EV/EBITDA, net debt / EBITDA (and the weight-0 operating leverage)
**Changed:** The trailing and annual 'EBIT' inputs read Yahoo's "Operating Income" line first and its "EBIT" line only as a fallback (it was the other way round).

**Evidence / reasoning:** Yahoo's EBIT row is pretax income plus interest expense, so it includes non-operating gains: GOOGL $301.5B against $147.6B of operating income in its SEC filings (re-measured), MSFT 169.0 vs 155.2; 80 of 317 non-banks were more than 10% above operating income. ROIC's label is 'after-tax operating profit'; Greenblatt (2006) and Koller et al. (*Valuation*) define it on operating income. Full audit: `research/2026-10-09-metric-audit.md`.

**Expected effect:** ROIC sector percentile moves more than 10 points for about 44 stocks, EV/EBITDA for about 40 (audit estimate on run a2d76219dc0a); measured on the first run after the change.
**Validated by:** the test suite (`tests/test_stmt_val.py`, `tests/test_trap_flags.py`, `tests/test_metric_lineage.py`, `tests/test_weight_transparency.py`, golden fixture); the first full run after the change is the measurement, recorded in `NIGHTLY_LOG.md` 2026-10-09.
**Applied by:** owner-run session, 2026-10-09.
**Rollback:** revert the commit.

---

## 2026-10-09 (owner-run, metric audit) - The EBITDA fallback is no longer EBIT under another name

**Area:** EV/EBITDA, net debt / EBITDA
**Changed:** With no quarterly D&A, EBITDA = operating income + the last fiscal year's cash-flow D&A; Yahoo's reported 'EBITDA' is used only if that is missing too, and not when it equals EBIT.

**Evidence / reasoning:** For all six stocks that reached the old fallback, Yahoo's 'EBITDA' row equalled its EBIT row (DAL, UAL, MAS have no quarterly depreciation line). Full audit: `research/2026-10-09-metric-audit.md`.

**Expected effect:** DAL EV/EBITDA 12.29 -> 8.52 (sector percentile ~78 -> 98), UAL 9.30 -> 6.05; 4 non-banks affected.
**Validated by:** the test suite (`tests/test_stmt_val.py`, `tests/test_trap_flags.py`, `tests/test_metric_lineage.py`, `tests/test_weight_transparency.py`, golden fixture); the first full run after the change is the measurement, recorded in `NIGHTLY_LOG.md` 2026-10-09.
**Applied by:** owner-run session, 2026-10-09.
**Rollback:** revert the commit.

---

## 2026-10-09 (owner-run, metric audit) - Statement figures are read by period, never by skipping a blank one

**Area:** every statement-based input (TTM flows, prior-year comparisons, Beneish, Piotroski)
**Changed:** `_stmt_val` / `_stmt_val_ltm` index the periods that hold data, newest first by date; a blank cell is that period, missing; a trailing twelve months needs four adjacent quarters (three, annualised, as before). Columns Yahoo lists without data are skipped. The statement date recorded for provenance is the newest period with data.

**Evidence / reasoning:** Reading the k-th non-blank value put BRK-B's Q2'25 in place of a blank Q3'25: trailing net income $67.3B against $85.8B in its filings (-21%), feeding earnings yield, accruals and Piotroski. Beneish inputs came from the wrong year in 10 of 127 sampled non-banks. Full audit: `research/2026-10-09-metric-audit.md`.

**Expected effect:** Small in number (2 of 152 sampled had non-adjacent quarters), large where it bites; golden fixture regenerated.
**Validated by:** the test suite (`tests/test_stmt_val.py`, `tests/test_trap_flags.py`, `tests/test_metric_lineage.py`, `tests/test_weight_transparency.py`, golden fixture); the first full run after the change is the measurement, recorded in `NIGHTLY_LOG.md` 2026-10-09.
**Applied by:** owner-run session, 2026-10-09.
**Rollback:** revert the commit.

---

## 2026-10-09 (owner-run, metric audit) - Yahoo's 0.0 'no estimate' placeholder is not read as a consensus

**Area:** fy1_revision_3m, forward_eps_growth
**Changed:** An EPS estimate of exactly 0.0 from `eps_trend` is treated as missing, at fetch and in the scoring (and in the page's recomputation).

**Evidence / reasoning:** AMCR's 90-days-ago FY1 estimate was 0.0 (re-measured), giving a revision of +9.6% of price and the 100th percentile in Materials; LIN's current estimate was 0.0 (-3.7%, 4th percentile); VMRK likewise. A consensus is an average of analysts' figures and is not exactly zero to the cent. Full audit: `research/2026-10-09-metric-audit.md`.

**Expected effect:** 3 scored stocks, about 2 composite points each.
**Validated by:** the test suite (`tests/test_stmt_val.py`, `tests/test_trap_flags.py`, `tests/test_metric_lineage.py`, `tests/test_weight_transparency.py`, golden fixture); the first full run after the change is the measurement, recorded in `NIGHTLY_LOG.md` 2026-10-09.
**Applied by:** owner-run session, 2026-10-09.
**Rollback:** revert the commit.

---

## 2026-10-09 (owner-run, metric audit) - Jensen's alpha and beta use the S&P 500 with dividends reinvested

**Area:** jensens_alpha, beta
**Changed:** The market series is ^SP500TR (total return); ^GSPC only if it cannot be fetched, which the run log records.

**Evidence / reasoning:** Each stock's return is dividend-adjusted, so a price index tilted every alpha up by beta x the index's dividend return - 1.37pp over the year to 2026-10-09, about 5.5pp for a beta-4 stock. The caveat had said 'roughly the dividend yield'. Full audit: `research/2026-10-09-metric-audit.md`.

**Expected effect:** Alpha percentile moves for 167 of 499 stocks (88 by 2+ points, up to 9.1); beta changes negligibly.
**Validated by:** the test suite (`tests/test_stmt_val.py`, `tests/test_trap_flags.py`, `tests/test_metric_lineage.py`, `tests/test_weight_transparency.py`, golden fixture); the first full run after the change is the measurement, recorded in `NIGHTLY_LOG.md` 2026-10-09.
**Applied by:** owner-run session, 2026-10-09.
**Rollback:** revert the commit.

---

## 2026-10-09 (owner-run, metric audit) - The momentum 'volatility regime' rule is switched off

**Area:** category weights (momentum, valuation, quality) for the whole run
**Changed:** `momentum_regime.enabled: false`. The run still records the dispersion it read, in `factor_vol_history.csv`.

**Evidence / reasoning:** The rule's input was the cross-stock standard deviation of momentum_score, which is built from within-sector percentile ranks and so has a spread fixed by construction - it moves with how closely the three momentum metrics agree, not with market volatility (rank-predicted 25.03 vs measured 25.07; correlation with S&P 500 realised volatility +0.37). Replayed over its own history it called 30 of 33 runs LOW VOL and never HIGH (re-measured), raising momentum 13 -> 14.95 most days. The published methodology said it tracked market-wide volatility. Momentum crashes do cluster in volatile markets (Daniel & Moskowitz 2016; Barroso & Santa-Clara 2015), so a rebuilt rule on a real volatility input is a research item, not this one re-tuned. Full audit: `research/2026-10-09-metric-audit.md`.

**Expected effect:** Momentum back to 13% and valuation to 22% on most runs; the Weighting profiles follow.
**Validated by:** the test suite (`tests/test_stmt_val.py`, `tests/test_trap_flags.py`, `tests/test_metric_lineage.py`, `tests/test_weight_transparency.py`, golden fixture); the first full run after the change is the measurement, recorded in `NIGHTLY_LOG.md` 2026-10-09.
**Applied by:** owner-run session, 2026-10-09.
**Rollback:** revert the commit.

---

## 2026-10-09 (owner-run, metric audit) - Percentile ranks use the midpoint rule, so direction and sector size no longer tilt scores

**Area:** every metric's sector percentile
**Changed:** Percentile = (rank - 0.5) / n x 100, flipped as 100 - p for lower-is-better metrics (was rank / n, flipped as 100 - that).

**Evidence / reasoning:** rank / n runs from 1/n to 1, so higher-is-better metrics averaged 50 + 50/n and lower-is-better ones 50 - 50/n (Energy 52.38 vs 47.62); with the weighted direction balance, small sectors gained about a point of composite (Energy ~1.0 vs Industrials ~0.3). The midpoint rule is the standard symmetric plotting position. Full audit: `research/2026-10-09-metric-audit.md`.

**Expected effect:** Every percentile shifts by at most 50/n points; composites shift by up to about a point by sector. Golden fixture regenerated.
**Validated by:** the test suite (`tests/test_stmt_val.py`, `tests/test_trap_flags.py`, `tests/test_metric_lineage.py`, `tests/test_weight_transparency.py`, golden fixture); the first full run after the change is the measurement, recorded in `NIGHTLY_LOG.md` 2026-10-09.
**Applied by:** owner-run session, 2026-10-09.
**Rollback:** revert the commit.

---

## 2026-10-09 (owner-run, metric audit) - The three surprise metrics read quarters in date order and skip stale histories

**Area:** analyst_surprise, earnings_acceleration, consecutive_beat_streak
**Changed:** Quarters are sorted by date; a history whose newest quarter ended more than 200 days ago is shown but not scored; acceleration needs the two latest quarters; the beat score is the beating quarters' share of the recency weight (4 newest .. 1) with data, x 10 - identical to the old sum when four quarters have data.

**Evidence / reasoning:** ACN's quarters came back out of order; AMCR's newest quarter was Dec-2025 though it had reported Jun-2026; with three quarters the old beat score capped at 6 (CCL, FDX, FERG), penalising missing data against the engine's own rule. Full audit: `research/2026-10-09-metric-audit.md`.

**Expected effect:** About 1-2% of stocks.
**Validated by:** the test suite (`tests/test_stmt_val.py`, `tests/test_trap_flags.py`, `tests/test_metric_lineage.py`, `tests/test_weight_transparency.py`, golden fixture); the first full run after the change is the measurement, recorded in `NIGHTLY_LOG.md` 2026-10-09.
**Applied by:** owner-run session, 2026-10-09.
**Rollback:** revert the commit.

---

## 2026-10-09 (owner-run) - The channel-stuffing flag compares one fiscal year on both sides, at Beneish's cut

**Area:** an informational flag (drilldown badge, Excel DataValidation sheet) - not scored
**Changed:** receivables growth and revenue growth now come from the same two annual statements (it
was fiscal-year receivables against trailing-twelve-month revenue over usually the prior fiscal year),
and the flag is Beneish's days-sales-in-receivables index at **1.465 or more** instead of an unsourced
"receivables growth > revenue growth + 15pp". Bank-like stocks are excluded. The badge states both
growth rates.

**Evidence / reasoning:** `research/2026-10-09-trap-flags.md` (addendum). Beneish (1999): DSRI mean
1.465 among earnings manipulators, 1.031 among non-manipulators. The window mismatch is the one
`revenue_growth` had (changelog, same day).
**Expected effect:** 60 -> 15 flagged on run `a2d76219dc0a`; no score changes.
**Validated by:** `tests/test_trap_flags.py` (the DSRI arithmetic on one basis, the 1.465 cut, banks
excluded).
**Applied by:** owner-run session, 2026-10-09.
**Rollback:** revert the commit.

---

## 2026-10-09 (owner-run) - A value trap must be cheap and a growth trap must be growing

**Area:** trap flags (labels, the Top 5's exclusion, the Excel model portfolio's exclusion) - no
score, rank or composite changes
**Changed:** `apply_value_trap_flags` now requires a Valuation score at or above the 70th
percentile (the cheapest 30%; `value_trap_filters.valuation_percentile`) beside the existing
2-of-3 weakness rule. `apply_growth_trap_flags` requires the growth score above its 70th-percentile
ceiling, with quality **or** revisions below its 35th-percentile floor (it was 2-of-3 with growth as
one of the three). The methodology page's description follows, and two false sentences on it are
corrected ("about 30% of stocks are typically flagged" - it was 24%; severity averaged "across the
dimensions that triggered the flag" - the code averages all three).

**Evidence / reasoning:** `research/2026-10-09-trap-flags.md`. The value flag never consulted
valuation: its 122 flagged stocks had a median valuation percentile of 0.51, and 74 stocks carried
both flags. Piotroski (2000) defines the problem within the cheapest book-to-market quintile;
Mohanram (2005) its mirror within growth stocks; practitioners use "value trap" for stocks that
look cheap (Asness, Frazzini, Israel & Moskowitz 2015). A flag that fires on any weak stock repeats
what the Quality, Momentum and Revisions scores already show.

**Expected effect:** on run `a2d76219dc0a`, value flags 122 -> 43, growth flags 125 -> 74, both
74 -> 5. Top 5 unchanged (EXPE, HST, APA, BBY, DLTR); 2 of the top 25 flagged before and after.
**Validated by:** `tests/test_trap_flags.py` (every value-flagged stock is in the cheapest 30%, every
growth-flagged stock above the growth ceiling, on fixtures and on the published payload);
`tests/test_scoring.py::TestValueTrapFlags`.
**Applied by:** owner-run session, 2026-10-09.
**Rollback:** revert the commit (or set `valuation_percentile: 0` to restore the old value rule).

---

## 2026-10-09 (owner-run) - Each stock's earnings and FCF yield against its own five years (context only)

**Area:** dashboard context layer (no change to any score, rank or published metric)
**Changed:** a new card in Before you decide, "Against its own five years": earnings yield and
free-cash-flow yield at each of the past 60 month-ends, built from SEC filings as first reported
and split-adjusted, with today's percentile in that range (`valuation_history.py`). The SEC
companyfacts cache also keeps diluted share counts and the `PaymentsToAcquireProductiveAssets`
capex tag. Two new context-log columns, `_ctx_vh_ey_pct` and `_ctx_vh_fy_pct`, are evaluated by
`context_eval.py` like every other context signal.

**Evidence / reasoning:** `research/2026-10-09-valuation-vs-own-history.md`. Cohen, Polk &
Vuolteenaho (2003) attribute only 20-25% of the cross-sectional spread in book-to-market to
transitory expected-return differences, so a stock's own range is a meaningful second reference
point. That a yield high *in its own range* predicts returns is not established (Lewellen 1999:
time-series B/M adds nothing beyond risk), so the card says so and it is not scored. It adds no new
quantity to the screener: Valuation already scores both yields cross-sectionally.

**Expected effect:** none on the ranking. 456 of 503 stocks get the card; the rest are named in the
note with the reason (share counts by class, mis-scaled filings, no share tag, under 36 months).
**Validated by:** our earnings yield vs Yahoo's trailing EPS / price, Spearman 0.991 (median gap
0.04pp, n=452); today's market value reproduces Yahoo's within 15% for every stock shown (median
0.98%); NVDA's 10:1 and WMT's 3:1 splits leave no break in the series.
`tests/test_valuation_history.py`; claim `context.valuation_history`.
**Applied by:** owner-run session, 2026-10-09.
**Rollback:** revert the commit; the context card disappears and nothing else changes.

---

## 2026-10-09 (owner-run) - The rankings table can show the Value, Growth and Momentum weightings (display only)

**Area:** dashboard (no change to the published ranking)
**Changed:** a Weighting selector on the rankings table. Each named weighting is `presets.py`'s
(the single definition), with the run's own volatility-regime adjustment, and its composites and
ranks are computed at build time by the engine's `compute_composite`. The regime rule moved into
one pure function, `factor_engine.apply_momentum_regime`, which `adjust_momentum_weight` now
calls - same weights, verified by test against the old arithmetic.

**Evidence / reasoning:** `plan/investor-profiles.md` set the requirement that the CLI's
`--preset value` and the page's "Value" must be the same ranking; computing the profiles with the
engine and the CLI's own regime step satisfies it by construction, and a test re-derives each
profile from the run's scored table. Showing how the order changes with emphasis is the weight-
sensitivity defensibility feature in a form a student can use.

**Expected effect:** none on the published ranking, Top 5, holdings or any stock's sheet. On run
`a2d76219dc0a` the Value weighting puts HST first (Balanced: EXPE); Momentum puts AIZ first.
**Validated by:** the build withholds the profiles unless Balanced reproduces the published
composites and ranks; `tests/test_investor_profiles.py`.
**Applied by:** owner-run session, 2026-10-09.
**Rollback:** revert the commit.

---

## 2026-10-09 (owner-run) - The coverage discount counts only metrics that carry weight

**Area:** composite (coverage discount), published coverage figure
**Changed:** `applicable_coverage` - the coverage the composite's discount reads and the drilldown's
"rests on N of M metrics" states - counted every entry in `METRIC_COLS` less the bank-only or
non-bank-only ones (41 / 35). It now counts the metrics that **carry weight in the table the stock
is scored with**, read from `metric_weight_profiles` (`weighted_metric_sets`): **28** for most
stocks and **25** for bank-like ones today. Threshold (80%) and rate (15%) unchanged.

**Evidence:** a documented defect. Twelve registered metrics carry no weight anywhere (eight
candidates, plus Sharpe, Sortino, PEG and debt/equity), yet a stock missing them counted as less
covered - so it could be discounted for data that never enters its score, and adding a weight-0
candidate (earnings variability, this morning) moved composites. The discount's purpose, stated in
`config.yaml` and on the methodology page, is to temper a score that **rests on** thin data.

**Expected effect** (re-scored on run `a2d76219dc0a`): Loews (L) is no longer discounted (it was,
at 0.43%, for missing unweighted metrics); Fox (FOX) is newly discounted 0.10% (79.3% of its
weighted metrics present); FDXF's discount rises 2.12% -> 2.69%. No other stock is below 80% either
way; median coverage reads 100% instead of 97.6%. It also makes the earnings-variability entry's
coverage side effect (Loews/FDXF) moot: a weight-0 metric can no longer move a composite.
**Validated by:** `tests/test_claims_register.py::test_confidence_metric_count_is_the_discount_coverage`
now derives the expected counts from the run's own weights; the build's score reproduction reads
the published coverage.
**Not changed:** the separate *coverage filter* that excludes a stock below
`min_data_coverage_pct` still counts registered metrics; aligning it would change who is in the
universe and needs its own measurement.
**Applied by:** owner-run session, 2026-10-09.
**Rollback:** revert the commit (restores the 41 / 35 count).

---

## 2026-10-09 (owner-run, same day) - Correction: `earnings_variability` reads companies' own 10-K figures, not the XBRL frames

**Area:** data source of the weight-0 candidate added earlier today (no score is affected).
**Changed:** `sec_fundamentals` now builds the five years of ROE from each company's
`companyfacts` (its 10-K net income for each fiscal year, and equity at that same fiscal-year end)
instead of the XBRL *frames* API, cached weekly in `data/sec/pit/facts.parquet` - the cache the
backtest's point-in-time layer also reads.
**Why (a documented defect, found by a trial run):** the frames API's NetIncomeLoss CY2024 frame
gave Con Edison **1,820,000** where its 10-K says **1,820,000,000** (ROE 0.009% instead of 8.3%),
and frames pair a fiscal year's income with calendar-year-end equity, up to six months apart for
non-December year-ends. Net income is now chosen per fiscal year (NetIncomeLoss, else ProfitLoss),
because filers switch tags. Coverage: **444** of 503 (frames: 442); the remainder are years of
non-positive equity (44) and companies with under five years of filings.
**Also fixed, found the same way:** a `--tickers` run wrote the scored cache under the full run's
key, so a later full run that day would have served a subset as the universe
(`run_screener.should_write_score_cache`; test in `tests/test_cache_freshness.py`).
The overlap measurements in `research/2026-10-09-earnings-variability-candidate.md` were taken on
the frames data; the decision there (stay unweighted) does not depend on the handful of mis-scaled
values.
**Applied by:** owner-run session, 2026-10-09.

---

## 2026-10-09 (owner-run) - The coverage filter uses the same coverage as the discount

**Area:** universe (the filter that excludes stocks below `min_data_coverage_pct`, 60%)
**Changed:** it counted every registered metric applicable to the stock's type; it now reads
`factor_engine.applicable_coverage(df, cfg)` - the metrics carrying weight in the stock's table -
which the composite's coverage discount has used since this morning. One definition of coverage.
**Evidence:** a documented defect class: a stock could be dropped from the universe for missing
weight-0 candidates. **Measured on run `a2d76219dc0a`: no change** - the two stocks excluded (HONA,
17 of 29 weighted metrics = 59%; VYLR, 8 of 29) are excluded under either rule.
**Applied by:** owner-run session, 2026-10-09. **Rollback:** revert the commit.

---

## 2026-10-09 (owner-run) - `forward_eps_growth` measures the next 12 months on one accounting basis

**Area:** metric definition (Growth; 45% of the category)
**Changed:** from Yahoo's `forwardEps` (the fiscal year *after* the current one) over GAAP
`trailingEps`, to MSCI's short-term forward EPS growth: next-12-months EPS =
(M x current-FY consensus + (12 - M) x next-FY consensus) / 12, over the last four reported quarters'
actual EPS (consensus basis), with M the months left in the current fiscal year. $1 floor and
-75%..+150% clip kept; the old form remains only as the fallback where consensus inputs are missing
(`_feg_basis`). The page shows the blend, the four-quarter sum and M (`feg_*` engine keys); PEG
(weight 0) follows through the same function.
**Evidence:** `research/2026-10-09-forward-eps-growth.md` - measured horizon of 13-24 months by fiscal
calendar and a GAAP-vs-adjusted basis mix; MSCI Fundamental Data Methodology section 2.2.5 (EGRSF).
**Expected effect:** large within Growth - on a live sample of 35, rank correlation with the old values
0.65, median 14.8% vs 34.5%. Measured effect on the first run: below, by the session that runs it.
**Applied by:** owner-run session, 2026-10-09. **Rollback:** revert the commit.

## 2026-10-12 (evening, owner-run) - The momentum regime rule is rebuilt on the market's panic state

**Area:** factor_weights (run-level adjustment), `momentum_regime` config

**Changed:** `momentum_regime.enabled` false -> **true**, with a different rule behind it.
- **Before (to 2026-10-09, then off):** momentum's weight x1.15 or x0.70 by where the
  cross-stock spread of `momentum_score` sat in its own run history.
- **Now:** momentum's weight x**0.70**, the freed weight split equally between Quality and
  Valuation, **only** in the market's panic state: the S&P 500 total-return index's trailing
  **24-month return is negative AND** its trailing **126-trading-day realised volatility is above
  20.6%** a year. In every other state the weights are exactly as configured. **No state raises
  momentum's weight.** With no reading (the index history could not be fetched) nothing changes
  and the run warns.
- `factor_engine.market_panic_state` (the state), `fetch_market_closes` (one extra request per
  run, ^SP500TR, three years), `apply_momentum_regime` (PANIC only; the old `HIGH VOL` /
  `LOW VOL` branches are removed), `adjust_momentum_weight(..., market_state=)`. The run's two
  readings and the thresholds are saved in `effective_weights.json` and printed in the
  dashboard's Methodology view on every run, including the days the rule changes nothing.

**Evidence** (research and documented practice; `research/2026-10-09-momentum-regime.md`, where
this design was written down on 2026-10-09 before it was built):
- Daniel & Moskowitz (2016), "Momentum crashes", *JFE* 122(2): momentum's crashes cluster in
  panic states - after market declines, when volatility is high - and coincide with market
  rebounds. Their bear-market indicator is a negative trailing 24-month market return; that is
  the first condition.
- Barroso & Santa-Clara (2015), "Momentum has its moments", *JFE* 116(1): momentum's risk is
  predictable from recent realised volatility over 126 trading days; that is the second
  condition's window.
- Cooper, Gutierrez & Hameed (2004), "Market states and momentum", *JF* 59(3): momentum profits
  follow up-markets and vanish after down-markets.
- **Why the cut and no raise:** the above-one scaling in Barroso & Santa-Clara is for a
  long-short momentum portfolio; this is a 13% sleeve of a long-only composite, so only the
  defensive half is taken.
- **Where the freed weight goes:** half to Quality and half to Valuation, as the retired rule's
  high-volatility branch did. Value is momentum's natural offset (Asness, Moskowitz & Pedersen
  2013, "Value and momentum everywhere", *JF* 68(3), find the two negatively correlated), and
  the crash Daniel & Moskowitz describe is a rebound of beaten-down stocks.
- **The threshold is fixed, not fitted:** 20.6% is the 80th percentile of the index's 126-day
  volatility over 1988-2026, from the index's own history and not from this screener's runs or
  results. `tests/test_momentum_panic_rule.py` pins all three numbers.

**How often it would act (a count, not a performance test - rule 5):** over ^SP500TR 1988-2026
the state held at **33 of 442 month-ends (7.5%)**: 2001-03..09, 2002-07..2003-05,
2008-09..2009-09 and 2010-07..08 (`research/measurements/2026-10-09-momentum-panic-replay.py`,
output beside it). The note's own failure bound was 15%. It did not hold in 2020 or 2022, when
the 24-month return stayed positive - consistent with the definition, and a known limit: the
rule does nothing in a fast crash from a high.

**Expected effect:** none today. The reading on this run was S&P 500 total return +37.6% over 24 months and 126-day volatility of 11.9% a year (closes to 2026-10-12), so the state is NORMAL
and every weight is as configured. When the state holds, momentum 13 -> 9.1, Quality and
Valuation 22 -> 23.95 each.

**Validated by:** `tests/test_momentum_panic_rule.py` (the state needs both conditions; its
arithmetic is the replay's; it only ever cuts; no reading changes nothing; the overview's numbers
are read from the config). Full suite 2,137 -> 2,159 passed, 0 failed. Regenerating the
dashboard from a scratch copy of today's published run with the reading added changed 0 leaves of
`dashboard_data.js` and added 8 (the reading), with every score reproduced from the payload
(`research/measurements/2026-10-12-momentum-regime-regen.py`). The first full run with the rule
on is the 2026-10-13 02:00 data loop.

**What would make it wrong:** if the state turns out to describe something other than panics on
new data (holding well above the 15% bound), or if a study of long-only multi-factor portfolios
finds the cut costs more in the rebound's leaders than it saves.

**Applied by:** owner-run session (manual).
**Rollback:** set `momentum_regime.enabled: false`; or the tag before this merge,
`good/2026-10-12`.

## 2026-10-14 - Documented defect: the dividend yield had one input and the source dropped it

**Area:** metric definition (`dividend_yield`, weight **0** in both profiles - a candidate the
improvement engine evaluates, shown on the page, never scored)

**Changed:** `dividend_yield` was `.info["dividendRate"] / currentPrice` and nothing else. It is
now the first usable of **`dividendRate`** (the declared forward annual rate) and
**`trailingAnnualDividendRate`** (the last twelve months paid) over the price, bounded at 25%,
with the basis it came from published so the page can say which it is showing
(`factor_engine.dividend_yield_from_fields`). `.info["dividendYield"]` is **deliberately not
read**. `schemas.RawTickerData` and the `.info` harvest carry the new field.

**The defect, measured.** On 2026-10-14 the 02:00 run published `dividend_yield` for **6 of 501
stocks**, against **402 of 501** the day before
(`cache/factor_scores_56e2a679e777_2026101{3,4}.parquet`). A live probe the same morning
(`research/measurements/2026-10-14-dividend-field-probe.py`) found `.info["dividendRate"]` served
for **0 of 12** tickers while `dividendYield`, `trailingAnnualDividendRate`,
`trailingAnnualDividendYield`, `fiveYearAvgDividendYield`, `lastDividendValue` and `payoutRatio`
were all served for 12 of 12. The source dropped one field; the metric had no fallback, so it
emptied.

**Evidence for the construction, not for a weight.** This is a documented failure fixed in the
direction the surviving data allows - no weight, threshold or score moved, and nothing here rests
on the backtest (rule 5) or the IC series (rule 4).
- **Dollar amounts only.** The probe measured `.info["dividendYield"]` at **2.35 for a stock
  yielding 2.31%** - already a percent - while older yfinance releases served the same field as a
  fraction. A field whose units changed between releases is a silent 100x error waiting for the
  release that changes them back. A dollar amount divided by the run's own price cannot be
  misread, and the 25% bound is the belt to that brace (the highest S&P 500 yields are under 10%).
- **Trailing is the honest fallback, and is named as such.** The forward rate is what a declared
  dividend will pay; the trailing rate is what was paid. They differ for a company that has just
  raised its dividend (PEP: 4.65% forward against 4.58% trailing on the probe), so the page prints
  "last 12 months paid" or "declared annual rate" rather than presenting one as the other.
- **Why the page must name the basis.** *Indicated* yield (the declared dividend annualised) and
  *trailing twelve-month* yield are two different standard definitions, not two estimates of one
  number, which is the whole reason a fallback has to be labelled rather than silently
  substituted. **Second-hand, and marked as such:** S&P Dow Jones Indices' dividend indices are
  described as ranking and weighting constituents on *indicated annual dividend* yield. That is
  from a search summary of their methodology documents - spglobal.com served a bot check to two
  attempts at the PDFs, so **the primary document was not obtained** and no figure from it is
  relied on here. It is not load-bearing: the fallback order follows from what the source serves
  and the units argument above, not from an index provider's choice.

**A second defect the first one exposed.** `generate_dashboard` derived the same quantity a
**second** time from its own copy of `dividendRate`, for both the Company Snapshot's row and the
Sector Peers comparison - which is what `CLAUDE.md` row 0.8 forbids, and which means fixing the
engine alone would have left the page reading "None". The generator now reads the engine's
`dividend_yield` column and no longer carries the raw rate at all, so it cannot be re-derived.
Measured on the published payload
(`research/measurements/2026-10-14-published-dividend-yield.py`): engine 0 of 501, page 6 of 501 -
the two did not even agree on how many stocks had a yield.

**And a false statement, fixed.** An absent yield rendered as **"None"**, which asserts the company
pays no dividend. On the 2026-10-14 run that was published for 495 stocks including Coca-Cola,
J&J and Procter & Gamble. Absent now renders as an em dash; "None" is reserved for a measured zero.

**Expected effect:** no score, rank or composite moves - the metric carries weight 0 in both
profiles (`tests/test_run_health.py::test_the_weights_come_from_the_one_place_they_are_resolved`
fails if that ever changes without this entry being revisited). Coverage should return to roughly
400 of 501 at the next full run; the figures will be trailing rather than forward until the source
serves `dividendRate` again, and the page will say so.

**Validated by:** `tests/test_dividend_yield_source.py`, 22 tests - the fallback order, that a
missing key is not a zero, that no yield-shaped field is ever read, that a unit error is refused
and the next field tried, that the generator contains no second derivation and no longer carries
the raw rate, and that absent is not rendered as "None". Full suite 2,234 -> 2,274 passed.
`scripts/rehearse_publish.py` run because the diff touches the generator.

**What would make it wrong:** if `trailingAnnualDividendRate` turns out to be stale for companies
that have changed their dividend (the basis label is the mitigation, not a fix), or if the source
restores `dividendRate` with different units - in which case the bound refuses it and the trailing
field carries on, which is the intended failure mode.

**Applied by:** morning session (manual).
**Rollback:** the tag before this merge, `good/2026-10-13`.

---

## 2026-10-14 (13:00 session) - Documented defect: the put skew was not the measure the page's citation measured

**Area:** context-layer signal definition (display only - no score, weight or threshold moved)

**Changed:** three things, all in the options panel of "Before you decide".

1. **The skew's construction**, `context_signals.options_context` ->
   `context_signals._xzz_skew`:

   | | before | after |
   |---|---|---|
   | OTM put leg | IV of the put nearest **0.90** x spot, within +/-0.04 | IV of the put nearest **0.95** moneyness, within (0.80, 0.95) |
   | benchmark leg | **mean** of the ATM call and ATM put IVs | the **ATM call** IV, nearest moneyness 1 within [0.95, 1.05] |
   | liquidity | none | positive open interest where the source reports it |
   | window | not recorded | `_ctx_opt_skew_in_window`: is this expiry inside 10-60 days |

   Both legs are now published (`_ctx_opt_skew_put_iv`, `_ctx_opt_skew_strike`,
   `_ctx_opt_skew_call_iv`, `_ctx_opt_skew_call_strike`), so the row shows its own
   subtraction - "$90.00 put 38% - $100.00 call 30%" against "+8.0 pts" (CLAUDE.md row 0.8).

2. **The sentence.** It quoted only the one-week figure ("about 11% a year"), with no decay
   figure and no statement of the construction. It now names the construction, quotes
   **10.9% a year at a one-week holding period and 6.5% at four weeks**, names the paper's
   10-60 day option window and says when this stock's expiry is outside it, and gives
   **McLean & Pontiff's 58%** post-publication shrinkage as an upper bound on all of it.

3. **Put/call open interest is removed** from the page and from the payload
   (`generate_dashboard.CTX_FIELDS`). It is still written to `data/context_log/` and
   evaluated by `context_eval.py` as `options_put_call_oi`.

**Evidence:** a documented, measured defect plus three papers read from the paper, not from a
survey. Full working: `research/2026-10-14-volatility-skew-construction.md`.

- **Xing, Zhang & Zhao (2010)**, *JFQA* 45(3) 641-662, definition at **pp. 644-645** eq. (1):
  `SKEW = VOL_OTMP - VOL_ATMC`, the OTM put with strike/price below 0.95 and above 0.80 taken
  nearest 0.95, the ATM call with strike/price in [0.95, 1.05] taken nearest 1, positive open
  interest, 10-60 days to expiration. The screener's old measure was neither this nor anything
  else published: since `mean(IV_atmc, IV_atmp) = IV_atmc + v/2` where `v` is the put-call IV
  spread, it was a 0.90-moneyness skew **minus half of Cremers & Weinbaum's (2010) signal**.
  Their own robustness checks (footnotes 3-4) cover alternative *moneyness* measures and a
  volume-weighted variant; none covers substituting the mean for the ATM call.
- **Effect sizes, Table 3 Panel A and Table 4 Panel B:** quintile spread 0.16%/week raw
  (9.19%/yr, t 2.19) and 0.21%/week Fama-French-3-adjusted (**10.90%/yr, t 2.93**) held one
  week; **6.52%/yr (t 2.70)** held four weeks; 6-7%/yr out to 28 weeks with t rising to 4.31.
  Conditions: 1996-2005 US, OptionMetrics, value-weighted quintiles of ~168 firms, formed on
  the previous week's Tuesday-to-Tuesday average skew with a day skipped.
- **McLean & Pontiff (2016)**, *JF* 71(1): **97 predictors, returns 26% lower out-of-sample
  and 58% lower post-publication**, rejecting both "disappears entirely" and "does not
  change". Read from the "Journal of Finance, Forthcoming" manuscript - the 2012/2013 working
  papers say 82 predictors and ~35%, and citing those would have put a wrong number on the
  page under a right-looking citation.
- **For the removal:** Pan & Poteshman (2006), *RFS* 19(3), find "the publicly observed option
  volume has very little, if any, predictability for future stock prices"; and XZZ's own
  control for the public put-call **volume** ratio is t 3.62*** one week ahead and t 0.02,
  1.81, 0.13, -0.70, 1.37, -0.56 at weeks 4-24 (Table 4 Panel A). Both concern *flow*; the
  page showed a *level*, of open interest, with no sentence at all.

**Measured: how much the construction changed the number.** 25 names, every 20th in the
committed universe, both measures from the **same fetched chain**
(`research/measurements/2026-10-14-skew-construction-paired.py`): available 22 -> **23** of 25;
new minus old **mean -4.23 IV points, median -2.36**, range -40.39 to +3.47; Spearman 0.675;
and **7 of 22 (32%) disagreed on the sign** - one construction called the skew steep where the
other called it flat. Against the paper's Table 1 distribution (mean +6.40, 95th +19.92 points),
the old measure produced **+46.56** for one stock and the new produces nothing outside the
paper's range (`2026-10-14-skew-distribution-vs-paper.py`).

**Reported, not tuned away:** our level sits ~7 points below the paper's (median -0.20 against
+4.76). Strike granularity is ruled out as the cause - the realised gap between the two legs
averages 0.064 against the paper's nominal 0.050, and a wider gap would make the skew larger.
The likely cause is the universe: skew is a small-company phenomenon in XZZ's own data (their
steepest-skew quintile averages $4.29bn of market value against $13.8-14.7bn for the middle
quintiles) and this screener ranks the S&P 500 only.

**Expected effect:** **no score, rank, composite or category score moves** - every field is
`_ctx_*` and CLAUDE.md row "ctx" keeps those out of `raw`, `pct`, the category scores and the
composite. On the page, 480-odd stocks show a different skew number, two extra sub-figures, and
one fewer row. Payload: five context keys added, one removed.

**A correction this carries, which outlives the entry:**
`research/2026-10-12-option-implied-signals.md` concluded that *every* option-implied signal
with real support decays faster than this screener acts, listing XZZ as "weekly rebalanced".
That conflated the paper's rebalancing frequency with its decay horizon. **Withdrawn for XZZ**
(Table 4 Panel B above; the abstract says the predictability "persists for at least 6 months").
It still holds for Pan & Poteshman, Cremers & Weinbaum and Fodor et al. The skew is still **not
a candidate for the score** - the post-publication shrinkage and the context layer's own
observation gate are untouched - but the first `1m` record from `context_eval.py` (window closes
2026-11-07) must now be read as a **test of a claim the paper makes at that horizon**, not as a
measurement of something already known to be spent. The `_ctx_opt_skew` series before
2026-10-14 is the old construction: **exclude those five log dates, do not splice them.**

**Validated by:** `tests/test_option_implied_claims.py` (11) and 11 new tests in
`tests/test_context_layer.py`; `claims.py` entry `context.put_skew` with 11 `checked_by`
entries, which the data loop's publish gate runs. The suite had been unable to see the defect:
its only option-chain fixture gave the ATM call and put the same IV, so `mean(call, put)` equalled
`call` and the old assertion `skew == 0.38 - 0.30` was true of **both** constructions. The added
`_asym_chain` fixture breaks that symmetry and one test asserts the old arithmetic is not what
comes out.

**Applied by:** code session (manual), 2026-10-14 13:00 slot.
**Rollback:** `good/2026-10-14`.

---

## 2026-10-15 (13:00 slot) - A quarter the source never published is rolled forward, not invented

**Area:** metric inputs - how a trailing-twelve-month flow is built when the four most recent
quarters cannot be summed. Affects every LTM flow: revenue, gross profit, operating income,
EBITDA, net income, tax, pretax income, cost of revenue, interest expense, operating cash flow,
capex, dividends paid, D&A.

**Changed:** `factor_engine._stmt_val_ltm` now tries a new `_ltm_rollforward` before its
3-of-4 annualisation. Order: (1) sum four adjacent published quarters, unchanged; (2) **new** -
the fiscal year rolled forward, `TTM(E) = fiscal year + year-to-date(E) - year-to-date(E one
year earlier)`, from the same quarterly and annual statements; (3) `sum(3 quarters) * 4/3` as
before, where (2) is unavailable. Guards: the stub must be one to three consecutive published
quarters beginning at the fiscal-year end and ending at the newest quarter, each with a
published quarter one year earlier. Only at the current period - the prior-year window
(`offset=4`) never rolls forward.

**Evidence - a documented, measured defect, and documented practice.**
1. **The defect.** On the run of 2026-10-15, `_ltm_annualized` was true for 4 of 503 stocks.
   For three it touched one immaterial line each (COST and V: common stock dividend; GIS:
   interest expense). For **Berkshire Hathaway it touched nine lines including revenue, net
   income, operating income, operating cash flow and capex**, because the source does not carry
   its 2025-09-30 quarter at all - the published columns run
   `2026-06-30, 2026-03-31, 2025-12-31, 2025-06-30, 2025-03-31`, so `_quarters_adjacent`
   rightly refuses to sum the first four and 4/3 annualisation took over. Against Berkshire's
   own filings for the same twelve months, the published figures were **net income 14.54% low,
   operating cash flow 6.09% low, revenue 10.23% high**
   (`research/measurements/2026-10-15-three-quarter-annualisation.py`).
2. **The roll-forward is exact where the source and the filing agree on the line.** Rebuilt by
   the identity, BRK-B's net income is **$85.768bn against $85.768bn filed**, operating cash
   flow **$46.634bn against $46.634bn**, capex **$22.419bn against $22.419bn** - to the dollar
   on all three (`research/measurements/2026-10-15-ttm-rollforward.py`).
3. **Documented practice.** This is the construction the filers themselves use: a 10-Q reports
   year-to-date against the same period a year earlier precisely so a twelve-month figure can
   be rolled from the last 10-K, and it is the identity `sec_crosscheck.flow_ttm` already
   applies to the filings ("ytd + prior fy - prior ytd"). 4/3 annualisation has no such
   warrant: it asserts the unpublished quarter equalled the average of the other three, which
   for a company whose revenue carries mark-to-market investment gains is an assumption with
   nothing behind it.

**What it does not fix, stated plainly.** BRK-B's revenue goes from +10.23% to **+12.23%**
against the filed `Revenues` line - further away, not closer. That residual is the source's own
revenue definition, not the construction: Yahoo's **annual** revenue for BRK-B is $410.522bn
against the $371.444bn Berkshire filed for the same fiscal year, **+10.5% before any trailing
arithmetic**, and the roll-forward inherits it. Revenue is the least-agreeing field in the whole
filing check (90.5% within 0.5%, against 94.3% for net income and 98.8% for operating cash
flow). The change removes a fabrication; it does not reconcile two definitions of revenue, and
no claim here says it does.

**Expected effect:** one stock. BRK-B's four trailing flows move as above; the other three
annualised stocks keep 4/3 because their statements do not support the identity (COST and V
have three stub quarters with only one matching quarter a year earlier; GIS's fiscal year is
complete, so there is no stub). Measured over the eight stocks spot-checked live: **3 lines
closer to the filing, 1 further, and no stock that did not use the roll-forward moved at all**
(`research/measurements/2026-10-15-rollforward-blast-radius.py`; DuPont's movement in that
output is this morning's negative-quarter fix, which the published payload predates).

**Frontend, same commit (CLAUDE.md 0.8c):** the Data Provenance panel gains a "Twelve months
rolled forward" badge naming the identity and the lines it was applied to (`ltm_rolled`,
`ltm_rolled_labels`); the generated methodology page's LTM paragraph was rewritten - it had
said 4/3 annualisation was the only route. Both sentences are registered claims
(`drilldown.ltm_rolled`, `overview.ltm_rolled`).

**Validated by:** `tests/test_ltm_rollforward.py`, 18 tests - the identity, each guard, that
four adjacent quarters still win and the annual statement is not consulted, that the prior-year
window never rolls, that the fetch records which lines it rolled, that every current-period
call site is given its annual statement (a site left without it silently keeps the
fabrication), and that `_ltm_rollforward` reads no filing. Full suite **2414 passed, 1 skipped**
against a baseline of 2396 passed, 1 skipped. `scripts/rehearse_publish.py` passed (300 page
tests, 473 claims), and both provenance sentences were read in a browser at 1440 and 375px.

**A defect found while wiring the frontend, and fixed here:** `renderFlagsWarnings` in
`generate_dashboard.py` is **dead code** - nothing calls it, and its container `#modal-flags`
does not exist in the page the generator writes. The quarterly-rejection badge added that
morning sat in it and **could never have appeared on the live site**. Both sentences now live in
`renderProvenance`, which the drilldown does call, and a test fails if either is put back in the
dead function. The generic "Income and cash-flow figures are the sum of the last four reported
quarters" line above them is now conditional, so the panel cannot state the general rule flatly
above a sentence explaining that it did not apply. The other nine badges in the dead function
(value trap, Beneish, channel stuffing, EV, beta overlap, bank-like, financial caveat,
`ltm_annualized`) are **also invisible** and were left alone: deciding whether they belong
somewhere or should go is a separate piece of work, recorded in `NIGHTLY_LOG.md` 2026-10-15.

**Applied by:** code session (manual), 2026-10-15 13:00 slot.
**Rollback:** `good/2026-10-15`.

---

## 2026-10-15 - Proposal REFUSED: capex keeps a captive finance arm's lease purchases, and the page now says what the figure contains

**Area:** metric definition (`fcf_yield`) - **reviewed and not changed**; display and provenance.

**The proposal** (`research/2026-10-14-capex-definition.md` section 4, left open by the
2026-10-14 owner-run session): for the four S&P 500 companies whose filings report a captive
finance arm's purchases of assets to lease out - GM, DE, CAT, PCAR - free-cash-flow capex would
have been Yahoo's `Capital Expenditure` row **minus** those purchases. GM's FCF yield would have
gone from 0.3% to 8.0%, its sector percentile from about 10 to about 90, its composite up 7.9
points. FCF yield is 45% of Valuation and **9.9 of 100 composite points**, the heaviest single
metric.

**Changed:** nothing in scoring. Refused, with the measurement in section 5 of that note. Shipped
instead: the drilldown's FCF-yield row carries a per-stock note, built from the company's own
filings, wherever its filed purchases of assets for lease are **10% or more** of the capex the run
used - how much of the capex that is, the proceeds leg where the company files it, and that a
company with a finance arm reports free cash flow for its industrial business only. Display-only;
`sec_fundamentals.FACT_CONCEPTS` gained the two lease-proceeds tags so the other end of the cycle
can be shown.

**Evidence - the proposal takes half of its own sources' definition.** Section 4's authority is
that GM, Ford and Caterpillar all exclude the finance arm's lease purchases from capex. They do;
and each of them also *starts from the industrial segment's own operating cash flow*, which the
proposal does not. Read from the primary documents on 2026-10-15:

* **GM**, fiscal 2025 Form 10-K (filed 2026-01-27): *"We measure adjusted automotive free cash
  flow as automotive operating cash flow from operations less capital expenditures adjusted for
  management actions. For the year ended December 31, 2025, net automotive cash provided by
  operating activities was **$18.7 billion**, capital expenditures were $9.2 billion"* - against a
  **consolidated** operating cash flow of **$26.87B** for the same year (filed XBRL). The gap,
  **$8.17B**, is GM Financial and the eliminations.
* **Caterpillar**, 8-K filed 2026-06-11 Ex. 99.1: "Machinery, Power & Energy (MP&E) free cash
  flow" - the industrial segments on both sides.

For GM's fiscal 2025, over the same twelve months: today's figure **$1.78B** (-81% against GM's
own $9.5B unadjusted / $10.6B adjusted); the proposal's **$17.57B** (**+85%**). The proposal's
error is exactly the consolidated-minus-automotive operating-cash-flow gap.

**Evidence - the cycle has three legs and the proposal would count one and a half.** GM's own
filings, fiscal 2025: bought $15.79B of lease vehicles
(`PaymentsToAcquireLeasesHeldForInvestment`), collected $7.80B of rentals (`LeaseIncome`, inside
operating cash flow and therefore **kept** by the proposal), sold $10.10B at lease end
(`ProceedsFromLeasesHeldForInvestment`, in investing and counted by neither construction). Net
investment in the book was **$5.69B**, not $15.79B. Netting legs 1 and 3 lands nearest the
company's own number (+25%) and is **not buildable**: of the four companies only GM files the
proceeds leg distinctly.

**Evidence - coupling.** The rule needs filed figures *inside* the metric, so the weekly SEC cache
would decide 9.9 points of composite weight for four stocks; scoring reads no SEC data today and a
test enforces it. A failed refresh would silently restate their capex.

**Direction.** Both constructions are measurably wrong; the proposal's promotes a stock on a
number no source publishes, and the current one holds it back. For a long-only screener those are
not equivalent, so the promoting construction is the worse default.

**Expected effect:** no score, rank, composite or category score moves - nothing in scoring
changed. On the page, the FCF-yield row gains a note for the stocks whose filings report material
purchases of assets for lease (4 on the 2026-10-15 cache).

**Validated by:** `tests/test_capex_lease_note.py`; claim `drilldown.capex_lease_note` in
`claims.py`, which the data loop's publish gate runs; the measurement scripts listed in section 5
of the note, each reproducible from committed inputs plus one `companyfacts` request per company.

**Applied by:** code session (manual), 2026-10-15 06:00 slot.
**Rollback:** `good/2026-10-14`.

---

## 2026-10-15 (owner-run) - Documented defect: a quarter derived across a spin-off made DuPont's revenue a third too low

**Area:** input data (the fetch's trailing-twelve-month flows)
**Changed:** `factor_engine.quarterly_statement_defect` rejects a quarterly income statement whose
four most recent quarters include a negative revenue figure; the fetch then reads the income and
cash-flow statements from the **annual** statements (the existing fallback path), and records why on
the stock (`_quarterly_rejected`, shown in the drilldown as "Annual figures used ..."). Before, the
four quarters were summed whatever they held.
**Evidence (a documented failure):** the source derives a fiscal Q4 as the year less the nine months
to Q3. Across DuPont's Qnity spin-off (2025-11) the year is restated to continuing operations and the
nine months are not, so on 2026-10-15 it served Q4-2025 revenue of **-$1.871bn** and Q3-2025 of
$3.072bn (pre-spin-off). Summed, trailing revenue read **$4.70bn against ~$6.99bn** in DuPont's
filed quarters (`research/2026-10-14-yahoo-vs-sec.md` had listed DD as "not yet explained"); gross
profit, operating income and net income carried the same derived quarter. A company does not report
negative revenue; inside the window it is the signature of the derivation. **Scope, measured live
over all 503 constituents:** 1 company (DD) - `research/measurements/2026-10-15-negative-quarter-scan.py`.
**Expected effect:** DD only. Rescored on the run of 2026-10-15
(`research/measurements/2026-10-15-negative-quarter-effect.py`): EV/sales 4.02 -> 2.76, EV/EBITDA
18.6 -> 12.5, ROIC 1.2% -> 2.7%, gross profit / assets 6.6% -> 11.2%, FCF yield NaN -> 0.9%; composite
40.28 -> 41.42, rank 435 -> 424 of 503; every other stock's composite rank-correlates 0.99997 with
before. The annual figures are older (fiscal 2025) and include the year's filed net income, which is
why earnings yield turns negative - that is the filed figure, where the quarterly sum was not one.
**Validated by:** `tests/test_negative_quarter.py` (DuPont's served statement, end to end through the
fetch); the full suite.
**Applied by:** owner-run session, 2026-10-15.
**Rollback:** `good/2026-10-15-owner-9`.

## 2026-10-16 - Proposal REFUSED: earnings yield stays on net income as reported, and the row now says what one-off charge is inside it

**Area:** metric definition (`earnings_yield`) - **reviewed and not changed**; display and provenance.

**The proposal** (`research/2026-10-15-earnings-definition.md` section 6, left open by the
2026-10-15 owner-run session): score earnings yield on the source's **"Normalized Income"** - net
income without its unusual items, tax-effected - instead of net income as reported, falling back to
net income "when the row is absent (1 company of 497)". Operating income unchanged. Earnings yield
is 20% of Valuation and **4.4 of 100 composite points**, 40% and 8.8 points for banks. Rescored, the
rank correlation with today was 0.996 and the top 25 did not move.

**Changed:** nothing in scoring. Refused, with the measurements in section 8 of that note. Shipped
instead: the drilldown's earnings-yield row carries a per-stock note, built from the company's own
filings, wherever a tagged restructuring or impairment charge is **10% or more** of the trailing net
income the run scored - how large it is, the tag the company applied to it, that it is before tax,
and in how many of the company's last four fiscal years a charge of the same kind appears.
Display-only; **47 of 501 stocks** on the 2026-10-16 payload, 9 of them inside the top 100.

**Evidence - the research is accepted; the input is what fails.** Section 2's sources hold and the
one carrying the argument was re-read. Rouen, So & Wang (2021), *JFE* 142(3) 1068-1091, Table 3
Panel A: next-year persistence **0.810** for core earnings against **0.637** for net income and
**0.178** for the excluded items. MSCI's Fundamental Data Methodology (March 2021, pp. 13-14)
excludes non-recurring items from EPS on an after-tax basis and uses that EPS for trailing P/E. The
incoherence section 4 identifies is real: EV/EBITDA measures the recurring business while earnings
yield measures it plus this year's one-offs.

**Evidence - it cannot be put on one basis, which is the defect Phase 13 fixed in this metric.**
`factor_engine.py:2094`: *"Phase 13 (F19): SINGLE definition across the universe. Previously this
fell back to trailingEps/price ... so the fallback cohort was ranked on an incomparable basis inside
one percentile rank."* Measured at the four-quarter window the engine sums, not the annual row the
proposal measured:

* **23 companies** have no four-quarter "Normalized Income" at all - ABT, AMZN, APH, BA, BAC, BRK-B,
  CHD, CHRW, CINF, CPRT, CPT, DLR, DTE, ES, EXR, GIS, ILMN, LEN, MDLZ, REG, TFC, WELL, ZBH - so they
  would be ranked on earnings *including* their one-offs beside 265 ranked excluding them.
* **The fallback cohort is where the one-offs are largest.** Of the 18 whose annual figures are both
  known, **8 report annual unusual items worth 10% or more of net income**: General Mills 2,193% (a
  $1.92bn charge against an $88M loss), **Boeing 434%** ($9.70bn, a gain on selling a business),
  CPT 65%, DLR 56%, ZBH 37%, AMZN 20%, WELL 16%, ES 11%. The change would remove the small
  distortions and keep the two largest in the index.
* **Reading "absent" as zero to avoid the split is false for 70 companies**, 33 of them worth 5% or
  more of net income (CVS -$5.24bn against $1.77bn of net income; Colgate -$929M; PepsiCo -$1.99bn).
  Only 15 have a short row the fiscal year confirms as zero.
* **81 of 346 adjusted companies (23.4%)** would carry an adjustment nothing on the page can
  reproduce - the largest NVDA, $6.49bn taken off $192.88bn with the unusual-items row populated in
  1 of 4 quarters. (At the fiscal year it rebuilds for 346 of 385, 89.9%.)

**Evidence - the note's own refusal test, run on 503 companies instead of the 20 it suggested.**
From the companies' own XBRL tags: of 493 with four fiscal years filed, **120 (24.3%) tagged a
restructuring or impairment charge in every one of the four**, and 181 (36.7%) in three or four. Of
the 47 stocks the shipped note selects, **37 tagged one in all four of their last four years**. That
is the "misclassify recurring costs at scale" condition section 6 named, met at the scale it named -
and the caveat section 3 had parked as a refinement for later.

**Not evidence, and not used:** no backtest figure (rule 5) and no IC from this system's history
(rule 4). The 0.996 rank correlation argued neither way - a change that splits the universe's basis
is not made acceptable by being small.

**Expected effect:** none on any score, rank or composite. On the page, 47 stocks gain a sentence on
the earnings-yield row from the 2026-10-19 02:00 run.

**Validated by:** `tests/test_special_item_note.py` (13), claim `drilldown.special_item_note` in
`claims.py` - which puts the module in the data loop's publish gate by derivation; the full suite;
`scripts/rehearse_publish.py` (the regenerated page, 47 stocks, published files restored byte for
byte); and the row read in a browser at 1440 and 375px on SBUX, KHC and GILD.

**Applied by:** 13:00 scheduled session, 2026-10-16.
**Rollback:** `good/2026-10-16`.

## 2026-10-16 - Removed a Piotroski growth-trap variant that never applied; the page states the real Piotroski split; four hand-typed metric lists now read the engine

**Area:** Piotroski-conditional weighting (Quality metric weights); data-quality safeguards
(auto-reduce, category auto-disable); the Data Quality panel's coverage figure.

**Changed:**
1. **Removed the growth-trap Piotroski variant** - `piotroski_conditional.growth_trap_enabled /
   growth_trap_growth_threshold / growth_trap_quality_threshold / growth_trap_redistribute_to`
   in `config.yaml`, the `pio_gt` weight profile in `factor_engine.metric_weight_profiles`,
   its branch in `compute_category_scores` and its label in `WEIGHT_PROFILE_LABELS`.
   `pio_gt` is named in the new `factor_engine.RETIRED_WEIGHT_PROFILES`, and the new
   `DORMANT_WEIGHT_PROFILES` (empty) is the only way a published profile may apply to no stock.
2. **The methodology page's Piotroski sentence is built from the weight tables.** It said the
   freed F-Score weight was "redistributed equally to ROIC and Gross Profit / Assets"; the engine
   has always split it in proportion to their weights. It now reads: F-Score 16 to 8, ROIC 29 to
   33.55, Gross Profit / Assets 22 to 25.45 (`run_screener.piotroski_split_sentence`, claim
   `overview.piotroski_conditional`, and a `FORBIDDEN` entry for the old wording).
3. **Metric Coverage** on the Data Quality panel is the mean of the engine's own `cov.n / cov.of`
   (`generate_dashboard.average_weighted_coverage`, claim `drilldown.avg_metric_coverage`), not
   `_metric_count / _metric_total` from an 18-metric list in `compute_metrics`. That list is gone:
   `_metric_count / _metric_total` (Excel's Metrics Available / Total) are now set in
   `compute_composite` from `applicable_coverage`, which is what the methodology page already said
   they were.
4. **The NaN auto-reduce, the Revisions and Investment auto-disables** read their metrics from
   `factor_engine.weighted_metric_sets` (`run_screener.auto_reduce_candidates`,
   `weighted_coverage_pct`). The auto-reduce's dict had omitted seven weighted metrics
   (`fy1_revision_3m`, `jensens_alpha`, `max_drawdown_1y`, `net_debt_to_ebitda`,
   `beneish_m_score`, `revenue_cagr_3yr`, `short_interest_ratio`), which therefore could neither be
   caught in an outage nor receive weight freed within their category; the Revisions disable
   counted the weight-0 `earnings_acceleration` and omitted `fy1_revision_3m`, its heaviest
   metric. The universe-filter log compared the post-filter ticker set with itself and so never
   named an excluded stock; it now compares against the set before the filter.

**Evidence:** documented defects, measured on the 2026-10-16 02:00 run (`735e18b2e3bc`).
(1) `compute_category_scores` scores categories in `CAT_METRICS` order, Quality before Growth, so
the variant's guard `"growth_score" in df.columns` is False on the single pass `run_screener`
makes. Published payload: **0 of 501** stocks on `pio_gt` (235 `pio_lowval`, 220 generic,
46 bank) while the page published its table and label - a rule described to readers that never
applies. It was removed rather than made to work: making it fire would change Quality weights for
roughly a fifth of the non-bank universe, which is a methodology change and needs its own research
note first (Mohanram 2005's G-score, the growth-stock counterpart of Piotroski 2000, is the obvious
source; the growth-trap *flag* already cites it). (2) The engine's `_shifted` splits the freed
weight by `generic_ws[m] / total` - proportional - and the published profile is ROIC 33.549, GP/A
25.451. (3) Published 95.5% against the engine's own 98.9% for the same run (banks 69% against
99.5%), because the legacy list counted unscored D/E, omitted ten weighted metrics and counted EV
and ROIC against banks. (4) The lists in `run_screener.py` were last aligned before the
2026-09-10 Revisions reweight and the 2026-10-09 metric audit.

**Expected effect:** **none on any score, rank or composite.** (1) cannot have moved a score - it
never applied. Measured: the copied run's percentiles rescored with HEAD's engine and with this
branch's engine (the run's own config snapshot, which still carries the `growth_trap_*` keys, and
its post-mutation weights) give identical `_wp_*` assignments, category scores, composites and
ranks for all 501 stocks, and both equal the published `05_final_scored` composites exactly.
(4) changes nothing on that run: no weighted metric is more than 70% missing (the worst,
`beneish_m_score`, 15.6%), and Revisions coverage is 99.2% on the weighted set against 99.0% on the
old list, both far above the 30% line. They matter on the day a source drops a column. (3) moves
the published Metric Coverage figure from 95.5% to 98.9% on the next data run.

**Validated by:** `tests/test_piotroski_conditional.py` (the paragraph's figures recomputed from
the profiles independently of the builder; every profile the engine defines is applied to a stock
in the committed payload; every profile the payload carries is applied, dormant or retired) and
`tests/test_engine_lists_are_derived.py` (the auto-reduce set equals the weighted set; an outage in
each of the seven previously unwatched metrics is caught; the Revisions disable reads weighted
coverage; the coverage figure is the mean of the published `cov`). Both are in
`scripts/check_published_claims.py`. `scripts/rehearse_publish.py` against the 2026-10-16 run.

**Applied by:** session, 2026-10-16 (fix branch).
**Rollback:** `good/2026-10-16`.

---

## 2026-10-16 - Evidence-base correction: forward returns were measured to a close that did not exist yet

**Area:** improvement engine - forward-return measurement (`improvement_engine.compute_forward_returns`,
`_fetch_prices_for_returns`, new `_horizon_end_close` / `_last_complete_close`). **Not a methodology
change:** no category weight, metric weight, threshold, gate, `allow_auto_apply` (still `false`) or the
effective-observation count (`_effective_observations`) changed. It changes what the evidence base
*contains*, which is why it is recorded here.

**The defect (documented failure, measured).** The data loop runs at 02:00, before that day's close.
`compute_forward_returns` treated a horizon as complete once `span` calendar days had elapsed, so on
the morning of D+30 it measured the 1-month return when the newest close was D+29 (or the Friday
before). Three things then kept the wrong number:
1. `_nearest_price` picked the nearest close within 7 days **in either direction**, so it silently
   used the earlier close instead of reporting the end as missing;
2. `_fetch_prices_for_returns` cached that short frame under the fixed `(D, D+span)` key and served it
   on every later run - 68 of the 83 cached frames have no complete close at their window end;
3. when the 3-month horizon came due, its pass re-measured 1w and 1m from a complete frame and
   `compute_live_ic` rewrote those horizons, so IC rows that had been reported changed silently.
The same happened to every `1w` row (D+7 at 02:00 has only D+6's close) and to February's frames,
some of which were fetched mid-session and end in an intraday bar.

**Changed.**
- A horizon ends at the **first close on or after D + span** (`_horizon_end_close`): forward only,
  within 7 calendar days (a weekend plus a holiday is 3; the longest closure since 1933, September
  2001, is 6). A
  Saturday end resolves to Monday, a holiday to the next session - never to the close before.
- A horizon is measured only when the fetched prices contain a complete close (at least half the
  tickers) on or after that end; otherwise it is left unfilled and the next run retries it.
- A price frame is cached - and a cached frame trusted - only if it reaches its window end; the short
  frames already on disk are therefore refetched rather than served. A bar dated today is dropped
  before anything is measured or cached (fetched in session, it is the last trade, not a close).
- A horizon, once recorded, is not re-measured by a later horizon's pass, so a reported IC row no
  longer moves when the 3-month return comes due.

**Repair** (`scripts/repair_forward_return_horizons.py`, one-off, run 2026-10-16). Every filled
forward-return cell was re-measured under the rule above; a cell the engine had left empty stays empty
(that would be a coverage change, not this correction). Prices: the engine's own cached frames where
they reach the end (final bar excluded), else the main checkout's `cache/v2_daily.parquet` adjusted
closes, else one batched yfinance download (24 tickers). The two local sources agree to 9.8e-8 at the
99th percentile over 38,520 shared ticker-windows; the one large disagreement (0.50) is MNST, whose
July frames in the engine cache carry a split yfinance had not yet adjusted. Cells changed: **1w
7,980, 1m 11,954, 3m 498**; emptied because the end close is not yet published (2026-09-16 1m, 2026-10-09
1w) or no source has the ticker: 1w 554, 1m 537.

**Measured, before -> after (composite IC).** At `1m`, **25 of 31 rows were on the short window**:
24 changed and one (2026-09-16, end 2026-10-16) is withdrawn until its close exists. The six that did
not change are February-April dates whose 1m had already been re-measured by their 3-month pass.

| run_date | 1m before | 1m after | | run_date | 1m before | 1m after |
|---|---|---|---|---|---|---|
| 2026-07-28 | 0.0050 | 0.0023 | | 2026-08-31 | 0.1106 | 0.1223 |
| 2026-07-29 | -0.1735 | -0.1709 | | 2026-09-01 | 0.0703 | 0.0967 |
| 2026-08-10 | -0.0144 | 0.0109 | | 2026-09-02 | 0.0847 | 0.0829 |
| 2026-08-12 | 0.0713 | 0.0694 | | 2026-09-03 | 0.0768 | 0.0663 |
| 2026-08-14 | 0.0777 | 0.1148 | | 2026-09-04 | 0.0874 | 0.0783 |
| 2026-08-20 | 0.1139 | 0.0740 | | 2026-09-07 | 0.0161 | 0.0438 |
| 2026-08-21 | 0.1056 | 0.0633 | | 2026-09-08 | 0.0439 | 0.0819 |
| 2026-08-24 | 0.0431 | -0.0067 | | 2026-09-09 | 0.0846 | 0.0505 |
| 2026-08-25 | 0.0109 | 0.0351 | | 2026-09-10 | 0.0109 | 0.0273 |
| 2026-08-26 | 0.0255 | 0.0379 | | 2026-09-11 | 0.0227 | 0.0368 |
| 2026-08-27 | 0.0563 | 0.0853 | | 2026-09-14 | -0.0104 | 0.0491 |
| 2026-08-28 | 0.0668 | 0.0911 | | 2026-09-15 | 0.0348 | 0.0350 |
| | | | | 2026-09-16 | 0.0464 | *withdrawn* |

Largest 1m move 0.059 (2026-09-14); median of the 24 moves 0.024. Spot-checked: the stored 2026-09-08
value (0.0439) reproduces exactly from the 2026-10-07 close, the corrected one (0.0819) from 2026-10-08's.
At `1w`, 28 rows changed (median 0.025, largest 0.136 on 2026-10-01) and 2026-10-09 is withdrawn; at
`3m`, one row moved by 0.0009 (2026-02-23, whose end fell on a Sunday before Memorial Day and is now the
Tuesday close). The full per-row table, all horizons, is printed by the script.

**Effective (non-overlapping) observations - unchanged:** 1m 31 rows / **4** effective -> 30 rows /
**4**; 1w 48 / 14 -> 47 / 14; 3m 6 / 1 -> 6 / 1. Newest `1m` run_date 2026-09-16 -> **2026-09-15**
(31 days before today, inside the 40-day tripwire). The average 1m composite IC moved 0.044 -> 0.050
over the 30 shared rows; per rule 4 that is not evidence for anything, and it is recorded only so no
one mistakes the correction for a change in the screener.

**Expected effect:** the next data run retries 2026-09-16 (1m) and 2026-10-09 (1w) and fills them from
their real end closes; every new horizon is filled one run later than before (the morning after its
end close), and once filled it stays put.

**Validated by:** `tests/test_evidence_integrity.py` `TestHorizonEndClose` and
`TestPriceCacheCompleteness` (12 tests: a frame ending the day before the end leaves the horizon
unfilled and the retry fills it to the right close; Saturday -> Monday; Labor Day -> Tuesday; a
truncated cache file is refetched, an incomplete window is not cached, a bar dated today is dropped; a
recorded horizon survives the 3-month pass). 10 of the 12 fail against the code as it stood this
morning. The existing evidence-integrity tests pass unchanged.

**Applied by:** owner-run session (subagent), 2026-10-16.
**Rollback:** revert the commits; `git checkout good/2026-10-16 -- improvement/` restores the files.

## 2026-10-19 - Documented defect: the year-ago period was taken by column position, not by date
**Area:** data inputs (fetch) - the prior-year figures behind revenue growth, asset growth, average
equity (sustainable growth) and Piotroski signals 5-7. No weight, threshold or formula changed.

**Changed:** the fetch took "a year earlier" as **column four** of a newest-first quarterly statement:
the fifth quarter with revenue (`_rev_q4`), column four of the quarterly balance sheet (every
`*_prior` balance-sheet input) and quarters four to seven for the prior twelve months
(`totalRevenue_prior`, `grossProfit_prior`, `netIncome_prior`). That is a year earlier only when the
source carries every quarter in between. It now takes the period whose end date lies within a
tolerance of 365 days before the latest (`factor_engine._year_ago_position`), and leaves the input
NaN when there is none. The tolerances are the windows each comparison already applied to column
four, unchanged: 15 days for a quarter's flows (350-380, the revenue check since 2026-10-09; it
admits a 52/53-week calendar's 364 or 371 days) and 35 for a balance sheet (330-400, the
balance-sheet check since 2026-10-09). The prior twelve months had **no** date check before - only
that its four quarters were adjacent - so it could have summed a window ending fifteen months back;
it now starts at the dated year-ago quarter and still needs four adjacent quarters, never annualised.
The annual statements' "column one is the year before" was checked the same way and holds for all
501 stocks (no change made there).

**Evidence:** a documented failure, found by the 2026-10-19 bank ROE/ROA note (section 6; that
note's own proposal is a separate question and stays open - this is the fetch fix it set aside as
"a separate, general change"). Berkshire
Hathaway's quarterly statements omit September 2025, so column four was March 2025; the 330-400-day
check rejected it and the June 2025 balance sheet sitting in column three went unused, leaving
BRK-B's asset growth unscored, its sustainable growth on ending rather than average equity and its
Piotroski score below the six testable signals it needs. No paper is needed for "a year earlier
means a year earlier": it is the construction every metric here already states (`metric_lineage`:
"the same quarter a year earlier", "assets a year earlier").

**Measured** (`research/measurements/2026-10-19-year-ago-by-date.py`, on run `377ec40838b1`, the
2026-10-19 02:00 run, with the four statements re-read for all 501 scored stocks the same day): the
old rule, replicated, **reproduces the run's raw fetch for 501 of 501 stocks**, so every difference
below is the rule's. Choosing by date changes the year-ago period for **3 stocks** and **8 metric
values**:

| Stock | What was missing | Metric changes | Composite | Rank |
|---|---|---|---|---|
| BRK-B | Sep 2025 quarter (income statement and balance sheet) | asset growth NaN -> 8.5%; revenue growth -3.2% (annual basis) -> +19.2% (Jun 2026 vs Jun 2025 quarter); Piotroski NaN -> 4; sustainable growth 11.5% -> 12.1% | 60.76 -> 60.63 | 60 -> 60 |
| FERG | a quarter, across its 2025 fiscal-year change (column four was Apr 2025, 426 days back; Jul 2025 is in column three) | asset growth NaN -> 8.9%; Piotroski 6 -> 8; sustainable growth 22.0% -> 22.7% | 46.59 -> 47.50 | 333 -> 307 |
| SKYD | the Sep 2025 income-statement quarter | revenue growth -1.5% (annual) -> +0.9% (quarter) | 23.56 -> 23.91 | 500 -> 500 |

Through sector percentiles 139 composites move, 97 ranks (largest 26, FERG); Spearman of the
composites 0.99996; **top 25 unchanged**. FERG's revenue quarter is *not* paired: its nearest
period is May-July 2025 against April-June 2026 (334 days), outside the 15-day flow window - a
seasonal comparison of different months - so its revenue growth stays on the annual basis.

**Expected effect:** the next run scores BRK-B, FERG and SKYD on the year-ago figures above; any
future stock with a quarter missing from the source keeps its year-ago comparison instead of losing
it (or, for the prior twelve months, instead of silently reading the wrong year). `scoring_schema`
11 -> 12 so a same-day warm start does not serve the 02:00 table.

**Validated by:** `tests/test_year_ago_by_date.py` (16 tests: BRK-B's shape picks June 2025 for the
balance sheet, revenue and the prior twelve months; a complete statement still uses column four; the
two tolerances and AutoZone's 334-day balance-sheet label; a 52/53-week year; none -> NaN; a tripwire
that the fetch holds no `offset=4`, `_qc[4]` or `_bs_prior_col = 4`). The metric-lineage equation
and recompute tests pass unchanged - the fields keep their names and meaning.

**Applied by:** subagent session, 2026-10-19.
**Rollback:** revert the commit; `scoring_schema` back to 11.

---

## 2026-10-20 (13:00 session) - Proposal ACCEPTED: bank ROE and ROA are net income over AVERAGE balances, not the source's undocumented ratios

**Area:** metric definition (`roe`, `roa`, bank-like stocks only - 35 and 25 of the bank Quality
table's 100 points, about 13.2 composite points for each of the 46 bank-like stocks)

**Changed:** for `_is_bank_like` stocks, in `factor_engine.compute_metrics`:

```
roe = netIncome / ((totalEquity + totalEquity_prior) / 2)     # both balances > 0, else NaN
roa = netIncome / ((totalAssets + totalAssets_prior) / 2)     # both balances > 0, else NaN
```

from the data source's `.info` `returnOnEquity` / `returnOnAssets`, with a fallback to net income
over the *ending* balance where the source served none. **There is now no fallback of either
kind** - one construction for every bank-like stock (the Phase 13 F19 rule). The prior balances
are the ones `_year_ago_position` matches by **date** (330-400 days), never column four.
`scoring_schema` 13 -> 14.

**Evidence.** The proposal is `research/2026-10-19-bank-roe-roa.md` section 7, raised by the
2026-10-19 session; this session reviewed it and re-measured it independently
(`research/measurements/2026-10-20-bank-roe-roa-review.py`, offline, with a fresh network probe).

1. **The old inputs have no definition.** Neither the provider nor `yfinance` documents the two
   `.info` fields. The engine removed `earningsGrowth` for exactly this - "a black-box input with
   no verifiable definition" (`factor_engine.py` near line 2427) - and these two carried 60% of
   bank Quality. Reverse-engineered against every candidate construction, the source's ROE is
   *consolidated* net income over the average of *total* equity **including minority interests**.
2. **Measured against the companies' own SEC filings** (trailing-twelve-month `NetIncomeLoss` over
   averaged `StockholdersEquity` / `Assets` from the weekly `companyfacts` cache), the new
   construction agrees **within 0.5% for 37 of 37** comparable bank-like stocks - ROA 36 of 37,
   worst 0.79% - where the source's ratios agree **within 2% for 21 (ROE) and 12 (ROA) of 35**.
   This is the decisive number: the change makes the metric agree with the primary source.
3. **Documented practice is unanimous on averaging.** FDIC, *Quarterly Banking Profile*, Notes to
   Users (Q2 2026), pp. 2 and 6: return on assets is net income "as a percentage of average total
   (consolidated) assets", return on equity "as a percentage of average total equity capital".
   FFIEC, *UBPR User's Guide*, Summary Ratios page 1 (2026-08-20), item 16: "divided by average
   assets". JPMorgan Chase, 2022 Form 10-K, MD&A p. 59: "ROA: Reported net income / Total average
   assets". A bank earns its income on the balance sheet it carried *through* the year.
4. **It removes a mixed basis rather than creating one.** The source serves no ratio for **MS and
   WRB**, so those two were scored on *ending* balances inside the same percentile ranking as 44
   stocks on the source's construction - the defect Phase 13 (F19) removed from earnings yield.
   The note found one such stock; there were two by today.
5. **One ROE instead of two.** `sustainable_growth` already used net income over average equity,
   so the lineage had to warn readers that "this ROE is not the Yahoo ROE shown for banks". The two
   now agree for **46 of 46** bank-like stocks and the caveat is gone.
6. **Where the sources disagree, and the call made.** Index providers (MSCI, *Quality Indexes
   Methodology* May 2025, Appendix I; *Fundamental Data Methodology* March 2021 §1.2.5) use
   **latest** book equity excluding minority interests and preferred, because they compute ROE
   per share at one date for thousands of stocks and pair it with P/B on the same book. Both are
   coherent; averaging was chosen because it is the banks' and regulators' own convention, it is
   what a club would see in JPMorgan's earnings release, and it is already this screener's ROE.
   The **common-equity** basis (net income to common over average common equity) was measured and
   not taken: it ranks the bank set almost identically (rank correlation 0.987, median ratio
   1.008), it needs a fetch field whose rows are unreliable (Apollo's "Net Income Common
   Stockholders" is 23% of its net income, a data artefact), and the preferred share of equity is
   under 5% for 24 of the 46.

**The availability test, which is what decided it.** Re-measured on a *second* day's run through
the engine's own extraction path and a fresh probe: `netIncome`, `totalEquity_prior` and
`totalAssets_prior` present and **positive for 46 of 46**, with the two balance sheets exactly
**365 days apart for all 46**. So the no-fallback rule leaves nobody unscored. This is the test
the earnings-definition proposal **failed** on 2026-10-16 (23 companies with no figure at all,
re-creating a fallback cohort) and the one the price-to-book proposal passed this morning. The
note itself predicted Berkshire would "lose both ratios under any averaged construction"; it does
not, because `_year_ago_position` (made late on 2026-10-19) finds its year-ago balance sheet at
column **3**, not four.

**The one judgement call the note left to the reviewer, and how it was settled.** ROE compares the
shareholders' income with the shareholders' equity, but ROA divides that same income by the
*whole consolidated* balance sheet. Measured two independent ways that agree exactly (the
`Minority Interest` row, and gross equity less stockholders' equity), minority interests exceed 5%
of equity for **6 of 46** and 1% for 11, and are large only for the three structurally unusual
names: **IBKR 2.77x, KKR 1.59x, APO 0.97x**. The alternative - net income *including* minority
interests over consolidated assets - was **refused**, on three grounds: the FDIC and the UBPR put
income attributable to minority interests on a **separate line** (UBPR item 14), so the headline
ratio's numerator is the company's own net income; JPMorgan's 10-K does the same; and including
the minority holders' profit would flatter exactly the three companies whose shareholders own
least of the balance sheet being divided by (IBKR's ROA reads 2.28% on group profit against
0.53% on its shareholders'), which is the wrong direction of error for a long-only screener. It
also needs a new fetch field. The asymmetry is real, so it is **stated on the page** rather than
hidden - in `LINEAGE["roa"]`'s caveat and in the methodology paragraph.

**Expected effect:** small and concentrated in the names where the source's definition was odd.
Predicted before the run from the review's rescore: composite Spearman ~0.9997, top 25 unchanged,
no non-bank stock affected, bank-like median move ~5 places, IBKR the largest faller.

**Validated by:** `tests/test_bank_roe_roa.py`, **22 tests** (construction, no fallback of either
kind, non-positive and missing balances, a loss-making bank, the date-matched prior column, the
drilldown equation, the shared ROE, the page sentence, and the point-in-time record). A full
screener run was made in the session so the fix is live now rather than at 02:00: **501 scored**,
`check_run_health` **PASS**, and measured on the published run
(`research/measurements/2026-10-20-bank-roe-roa-shipped.py`) with the change **isolated** by
scoring that run's own table both ways:

- ROE and ROA scored for **46 of 46**, none lost;
- each stock's published figure rebuilds from its two published inputs for **46 of 46**, worst
  relative error **0.0**;
- composite Spearman **0.99973**, **top 25 unchanged**, **0 of 455 non-bank composites changed**,
  bank-like median move **5 places**, 13 moved 10+, 2 moved 25+;
- largest: **IBKR 419 -> 449** (ROA 2.28% -> 0.53%, composite -3.2), PRU 150 -> 120, C 198 -> 219,
  PNC 162 -> 181, STT 176 -> 195; **MS 447 -> 435** onto the same definition as everyone else;
- `sustainable_growth`'s ROE equals the bank ROE for **46 of 46**.

*A caution recorded for whoever reads this next:* comparing the 06:00 and 13:40 **published** runs
instead shows 434 non-bank composites moving and two top-25 changes. That is 7.5 hours of market
and a full refetch, **not** this change; the first draft of the measurement script implied
otherwise and now carries the warning. Attribute a scoring change by rescoring one table, never by
differencing two runs.

**Applied by:** 13:00 code session, 2026-10-20.
**Rollback:** revert the commit; `scoring_schema` back to 13.

---

## 2026-10-20 - Proposal ACCEPTED: bank P/B is market value over common equity, not the source's per-share ratio

**Area:** metric definition (`pb_ratio`, bank-like stocks only - 60 of the bank Valuation table's
100 points, about 13.2 composite points for each of the 46 bank-like stocks)

**Changed:** for bank-like stocks (`_is_bank_like`), in `factor_engine.compute_metrics`,

```
pb_ratio = marketCap / commonEquity        # both > 0 required, else NaN
```

where `commonEquity` is a new raw field - the quarterly balance sheet's "Common Stock Equity" row at
the same column `totalEquity` is read from (`_stmt_date_balance_sheet`). It previously read the data
source's `.info` `priceToBook`, falling back to `currentPrice / bookValue`. **There is no fallback
now:** a bank-like stock whose balance sheet omits the row scores no P/B rather than one on a second
definition (the Phase 13 F19 rule). `scoring_schema` 12 -> 13, so a same-day warm start cannot serve
a table fetched before the field existed.

**Why - a false number on the live site.** `bookValue` is a **per-share** figure, and a per-share
ratio needs the price and the book on the same share class's unit. Berkshire Hathaway's book value is
per **Class A** share ($522,226) against a **Class B** price (about $532), so its published P/B was
**0.0010** where its own filed equity over its market value is **1.5234** - wrong by a factor of
**1,495**, which is the 1,500:1 A-to-B ratio. That made Berkshire the cheapest bank-like stock on the
page by a factor of a thousand: the **98.9th** percentile of the bank P/B ranking on the 2026-10-20
run, and **at least 91.4 in all 52 improvement snapshots** that carry it (2026-03-09 to 2026-10-19,
median 98.3). The error had been published every weekday since March. A company-level ratio has no
per-share unit to get wrong, and `sec_crosscheck.market_value_check` already verifies market value as
the company's for **45 of the 46** bank-like stocks within 5%, where a per-share figure has no check
in the run at all.

The same change puts the metric on one period. For **18 of the 46** bank-like stocks the source's
`bookValue` was a quarter newer (September) than every other figure scored (June or March) - the same
18 the bank ROE/ROA note found - while the earnings yield that is the other 40% of bank Valuation was
on June earnings. The cost of consistency here is small (the source's book is a median 0.3% from the
statement-date book), and the benefit is that every bank input is on one balance sheet and checkable
against the filings.

**Evidence - documented professional practice.** The construction is the index providers' and the
banks' own.

- **MSCI, *Fundamental Data Methodology* (March 2021)**, section 1.2.5 (p. 16): book value is
  "shareholders' equity available to shareholders at the latest period end date excluding minority
  interest, treasury shares and preferred shares that do not exhibit equity like characteristics",
  and "Price/Book Value ... is calculated using the latest book value per share"; section 1.1.1
  (p. 10): per-share figures use "the total number of shares at the company level at the date of the
  results", all classes aggregated - i.e. market value over **common** equity whenever market value
  is price x company shares.
  https://www.msci.com/eqb/methodology/meth_docs/MSCI_Fundamental_Data_Methodology_Mar2021.pdf
- **S&P DJI, *S&P U.S. Style Indices Methodology* (June 2022)**, p. 6: "Book Value to Price Ratio"
  is one of three value factors, computed "for each company" - at the company level, as here.
- **JPMorgan Chase, Form 10-K for 2022**, MD&A p. 59: "TCE represents the Firm's common
  stockholders' equity (i.e., total stockholders' equity less preferred stock) ..." - bank reporting
  starts from **common** equity.
  https://www.sec.gov/Archives/edgar/data/19617/000001961723000231/jpm-20221231.htm
- **Damodaran (2009), "Valuing Financial Service Firms"** (NYU Stern working paper), pp. 30-31: P/B
  for a financial firm is price per share over book value of equity per share, with ROE its
  "companion variable" - the pairing `bank_metric_weights` is built on.
  https://pages.stern.nyu.edu/~adamodar/pdfiles/papers/finfirm09.pdf

Where practice divides, this follows the majority: **common** equity rather than total (preferred
stock is a senior claim the common price does not buy), and **book** rather than tangible book
(index providers and Damodaran use book; 17 of the 46 bank-like stocks are insurers, conventionally
valued on book). The research note measured both alternatives and set them aside - market value over
*stockholders'* equity agrees with the source for only 16 of 45 and changes the top 25 (ACGL out,
DECK in), and the source's tangible-book row agrees with the filings for only 22 of 41 and reorders
the bank set by a median 20.5 places. Note also that the published value premium is **not** evidence
here: Fama & French (1992, p. 429) exclude financial firms from their book-to-market tests because
their leverage "probably does not have the same meaning". Bank P/B rests on the valuation practice
above.

**Expected effect** - measured on the published 2026-10-20 run by rescoring its own metric table
with its own config and effective weights (the baseline reproduces **501 of 501** published ranks),
replacing only the bank-like stocks' `pb_ratio`
(`research/measurements/2026-10-20-bank-pb-review.py`):

| | |
|---|---|
| Common equity present and positive, at the run's own balance-sheet date | **46 of 46** |
| Probe's balance-sheet date = the run's | **46 of 46** |
| Agrees with the source's P/B within 2% (excluding BRK-B) | 32 of 45 |
| Universe composite rank correlation | **0.9996** |
| Top 25 | **unchanged**, both directions |
| Bank-like median absolute rank move | **1.5 places**; 7 moved 10 or more |
| Non-bank composites changed | **0** |
| BRK-B | rank 65 -> 139, P/B 0.0010 -> 1.5234, P/B percentile 98.9 -> 59.8, Valuation 81.7 -> 58.2, composite 59.93 -> 54.77 |

Other movers: FITB 382 -> 347, COF 178 -> 159, TFC 245 -> 230, RF 104 -> 90, WRB 212 -> 202,
HBAN 346 -> 338, IBKR 379 -> 392.

**One exception recorded, not fixed.** Interactive Brokers' market value counts its founders'
operating-company units (market value / (price x balance-sheet shares) = 3.78), so any market-value
ratio overstates its P/B about fourfold - the same error its scored earnings yield (0.8%) already
carries. That is a market-value question for Up-C companies, not a P/B one, and the change does not
make IBKR worse in any rank that matters (379 -> 392, among the most expensive either way).
`research/2026-10-19-bank-price-to-book.md` section 4.

**Validated by:** `tests/test_bank_price_to_book.py` (13 tests: the construction; no fallback in
either direction; a non-positive or missing input gives no ratio; Berkshire's own figures, including
that the published ratio was 1,494.8x too low; a non-bank still unscored; the fetch reads the row at
the statement-date column; the lineage rebuilds it and names only the two new inputs; the generated
methodology paragraph; `pit_record` carries the field). The existing equation bar is met, not
loosened: `tests/test_metric_lineage.py` rebuilds `pb_ratio` from the published inputs for every
bank-like stock. Claim `overview.bank_price_to_book` registered, so the page sentence is in the data
loop's publish gate. A full run was made in the same session to publish the new field, and the
drilldown checked at 1440 and 375px.

**Point-in-time record.** `pit_record.FIELD_CLASSES` gains `commonEquity` as a statement field and
`statement_fields` sets it to the filed stockholders' equity, with the reason written on the line:
the facts cache carries no common-equity concept and not the preferred-stock items the deduction
needs either, so backtest v2's bank P/B is market value over *stockholders'* equity and says so.
That is numerically the ratio `market_fields` already built as `priceToBook`
(price x shares / equity), so **no v2 or research-engine figure moves.**

**Applied by:** scheduled 06:00 session, 2026-10-20, reviewing the open proposal in
`research/2026-10-19-bank-price-to-book.md` section 8 (raised by the 2026-10-19 session; decided by
a session that did not write it, as the routine requires).
**Rollback:** revert the commit; `scoring_schema` back to 12. The tag is `good/2026-10-20`.

## 2026-10-20 (evening) - Context layer close-out: three defects in what the panels say and record. No score moved

**Area:** context layer (display and evidence record only - CLAUDE.md settled row "ctx")
**Changed:**
- **When option quotes were taken.** A reading fetched live carried no stamp, and the options
  panel's fallback said "Quotes are the previous close." The 13:00 session's live run published
  at 13:21 CT with quotes taken mid-session, so the live page said that for **485 of 501** stocks.
  Live readings (and a refresh run by hand during the session) now record the session, the Eastern
  clock time and whether the market was open (`options_cache.live_quote_stamp`); the panel names a
  mid-session reading as one, a close as a close, and an unstamped reading as unstamped.
- **The evidence record took a mid-session bar as a close.** The same run replaced the data
  loop's `data/context_log/2026-10-20.parquet` with 502 prices dated 2026-10-20 - the unfinished
  bar - against every other log's previous-session closes. `write_context_log` now keeps a run made
  while the market is open out of the log (`context_signals.mid_session_reason`); the committed log
  is restored to the 06:16 run's (2026-10-19 closes, identical to 02:00's on every checked field).
- **The evaluation spliced two skew constructions.** `context_eval.py` evaluated the
  pre-2026-10-14 put skew (0.90 put minus the mean of the ATM call and put) together with Xing,
  Zhang & Zhao's, which `plan/context-layer.md` item 4 said to exclude. It now uses the generator's
  own rule - a skew counts only with both legs recorded - which excludes **six** log dates
  (2026-10-08 to 10-15), not the five the plan said: the 10-15 run read a cache refreshed before the
  fix merged at 21:34 CT on 10-14. ATM implied volatility, shown on the panel since 10-08 and
  logged, is now evaluated too.
- **Two sentences said more than the code.** "The screener's own momentum signal skips the latest
  month" - a quarter of Momentum (Jensen's alpha, 25 of 100) uses the full twelve months; now says
  so. "The stat strip shows whether the cut is in force" - the strip shows a card only when it is;
  now says so.

**Evidence:** measured against the run artifacts (`runs/7c12b43a07b6/meta.json`: options live at
13:21 CT; the three 2026-10-20 log versions in git, ce4f70e / 9c1a8d6 / 358cd72), the skew code's
commit time (c09d343), and `config.yaml`'s momentum weights.
**Expected effect:** none on any score, rank or the main payload (page rebuilt presentation-only,
`dashboard_data.js` byte-identical). The options sentence changes for live readings from the next
run; the Market panel's note at the next 02:00 run.
**Validated by:** `tests/test_context_layer_claims.py` (31 tests: browser renders of the
generator's own page for the quote sentence, the trend word against `trend_state`, the sector
median against the payload and the stat strip; behavioural checks for the skip-month returns, the
market-card arithmetic, the log guard and the harness). Five claims registered
(`context.price_trend`, `context.momentum_skip`, `context.macro_momentum_rule`,
`context.macro_series`, `context.logged_every_run`), two extended, two `FORBIDDEN` patterns.
`scripts/rehearse_publish.py` passed on run 7c12b43a07b6.
**Applied by:** an owner-run session's agent, 2026-10-20 evening (the CLAUDE.md priority 0.11 audit).
**Rollback:** revert the commit; nothing downstream reads the new fields.

---

## 2026-10-21 (13:00 session) - Proposal ACCEPTED: a bank's Valuation and Quality scores are one reading, stated on the page and guarded by what it claims

**Area:** methodology documentation and a scoring-position guard
(`run_screener.build_screener_overview`, `config.yaml -> bank_metric_weights` comments,
`claims.py -> overview.bank_pb_roe_identity`, new `tests/test_bank_pb_roe_identity.py`).
**No weight, metric, threshold or input changed - 0 of 501 composites move and the payload's
numbers are byte-identical.** The entry is here rather than in a plain commit because it fixes the
*explanation* of a scoring position and pins that position against future drift, which is what this
file exists to make findable.

**Changed:**
1. The methodology page's "Bank-specific scoring" gains **"A bank's Valuation and Quality scores
   are one reading, not two"**: the identity (ROE = earnings yield x P/B), the three independent
   log coordinates the four bank metrics live on, a generated table of the net composite points on
   each (**+22.0** earnings yield, **0.0** price-to-book, **+8.8** equity per dollar of assets),
   and the practice it follows. **Every figure is computed from `config.yaml`**, so it cannot go
   stale - and if a reweight ever moves the block off neutral the generated sentence states the
   measured tilt instead of claiming neutrality.
2. The two metric cells that called P/B "THE key bank valuation metric" and ROE "The key bank
   profitability metric" now say each is read against the other, and why.
3. A `CONSTRAINT` comment above `bank_metric_weights` naming the three coordinates, the net
   position, the note and the test - for whoever edits one of the four weights.
4. `tests/test_bank_pb_roe_identity.py` (11 tests), in the data loop's publish gate via the claim.

**Evidence:** `research/2026-10-20-bank-quality-valuation-overlap.md` (written 2026-10-20,
**reviewed and decided by this session, which did not write it**, per the lab-to-weights route).
The question was whether 35 points of bank Quality on ROE double-count two Valuation inputs. They
do not: ROE duplicates earnings yield and **cancels** price-to-book, because a high ROE comes with
a dear book and P/B is scored lower-is-better. Documented practice builds exactly that combination
on purpose - Damodaran derives P/BV = (ROE - g) / (r - g) and values a bank by regressing P/B on
ROE across peers (*Valuing Financial Service Firms*, 2009, pp. 30-33); Wilcox's P/B-ROE model
(*Financial Analysts Journal* 40(1), 1984); Nissim finds conditioning P/B on ROE is the standard in
banking and insurance and improves valuation accuracy (*Review of Accounting Studies* 18, 2013,
pp. 326, 338); Mercer Capital's bank-valuation deck reads a persistently low price-to-tangible-book
as depressed profitability rather than cheapness; MSCI's *Diversified Multiple-Factor Indexes
Methodology* (May 2022, pp. 4, 11) adds book-to-price, earnings yield and profitability into one
score with no carve-out for financials. Six ways of "removing the overlap" were rescored with the
engine's own functions and **none came closer to the P/B-against-ROE reading than the status quo**;
dropping ROE or both profitability ratios removes the *conditioning* and leaves an unconditional
cheap-book bet, and dropping P/B flips the block long expensive book. **No return,
information-coefficient or backtest figure is used anywhere in this entry or the note** (rules 4
and 5): it establishes what the weights are and that what they are matches documented practice -
not that the combination earns anything.

**What the review added, which is why a second session decides these.** The note's two pre-registered
refutation criteria were re-measured on a *different* run - `4dc4acf1d780` (2026-10-21 02:00) against
the note's `7c12b43a07b6` - whose baseline also reproduces **501 of 501** published ranks: criterion
(a) R-squared **0.978** (bar 0.90), criterion (b) measured price-to-book loading **-0.069** against
earnings yield's **+0.283** (bar: under half). All six candidates reproduce to the third decimal.
**But the guard the proposal specified was measured too, and it was blind where it mattered**
(`research/measurements/2026-10-21-bank-pb-roe-guard-review.py`): it computed only the first-order
net loading from the weights, and **ROE and ROA both enter log P/B with coefficient +1**, so moving
weight between them cannot move that figure at all. The note's own "mildest route" to a deliberate
price-to-book tilt - ROE's 35 points to ROA - reads **0.00, identical to the status quo**, while its
loading measured on the engine's scores is **-0.156: 2.3x the status quo's, and past criterion (b)'s
own bar of 0.141**. The same guard fired on a reweight that left the claim true (-2.2 points,
measured -0.119). **So the failing condition is now the measured loading at criterion (b)'s bar**;
the first-order check is kept at a quarter of the earnings-yield net, as the arithmetic the page
prints. A claim whose check tests a proxy instead of the assertion is an unchecked claim
(CLAUDE.md 0.11).

**Expected effect:** none on any score. On the page: one new subsection in the methodology dialog
and two reworded metric descriptions. On future sessions: a reweight of `pb_ratio`, `roe`, `roa`,
`equity_ratio` or the Valuation / Quality factor weights now either keeps the stated position or
fails the suite until the page is rewritten.

**Validated by:** `tests/test_bank_pb_roe_identity.py` 11 passed; the full suite 2980 passed, 1
skipped (baseline 2969/1, +11 and no failures); `python scripts/rehearse_publish.py` PASSED, with
the published files restored byte-for-byte; the regenerated methodology dialog read in Chromium at
1440 and 375 - no console errors, the net-points table sits exactly inside its container at 375
(354px of 354px) and wraps rather than clips.

**Applied by:** the 13:00 code session, 2026-10-21 (reviewing a proposal it did not write).
**Rollback:** revert the commit. Nothing downstream reads the new text, and no score depends on it;
the four weights are untouched either way.

---

## 2026-10-21 - Proposal ACCEPTED, with the designated listing declared rather than re-picked: one company, one ranked line

**Area:** universe construction / sector percentile population (`run_screener.run_factor_engine`,
new `share_classes.py`, new `config.yaml -> share_classes`). No metric formula, metric weight or
factor weight changed.

**Changed:** a company with more than one listed class of common stock is now scored **once**, on
the class declared in `config.yaml` (`share_classes.designated: GOOGL, FOXA, NWSA`). The other
line is removed after the outlier flagging and **before** `compute_sector_percentiles`, so it is
absent from the percentile population, the category scores, the composite and the ranking. Scored
rows fall from 501 to 498. The dropped lines stay in the run's `02_outliers_flagged` artifact and
are recorded in `runs/<id>/share_classes.json`; the payload carries them as
`share_classes[ticker] = {scored_as, company, rank, price, price_gap_pct}` so the search palette,
the table's empty state and My Holdings name the line that carries the company instead of saying
the stock has left the index.

**What the review changed about the proposal.** `research/2026-10-19-share-classes.md` proposed
picking the designated line from **each run's own** `avg_daily_dollar_volume`. That is not S&P
DJI's rule and it is not stable. S&P DJI changes a Designated Listing only when the other line
leads on both criteria by more than 20%; measured here over 89 month-ends (2019-06 to 2026-10,
63-day average daily dollar volume), **Alphabet's two classes sat inside that margin in 31 of them
(34.8%)**, ratio median 1.276 and minimum 1.003, and the higher-volume line actually changed
**four times** (2020-09, 2020-11, 2020-12, 2021-01). Fox and News Corp never came close (minimum
ratios 2.077 and 2.193). Rescoring the 2026-10-21 run both ways, **Alphabet ranks 179 on GOOGL and
101 on GOOG** - 78 places, and a different ticker in the ranking - because the two lines carry
different analyst records (the source serves GOOGL's quarterly "actual EPS" on a GAAP basis and
GOOG's on the analysts' basis; see the note's section 7, still open). A per-run recomputation would
therefore have moved a company 78 places on a liquidity tiebreak that is a coin flip a third of the
time. So the choice is **declared**, changed only with an entry here, and a run **reports** a
crossing of the margin without acting on it (`share_classes.designate` emits `ATTENTION -`; an
undeclared multi-class company falls back to volume and says so loudly).

**Evidence:**
- **MSCI, *Fundamental Data Methodology* (March 2021), section 1, p. 10** - MSCI "calculates the
  data on a company level in which all classes (listed and unlisted) of equity are aggregated",
  and uses "the total number of shares at the company level" for per-share figures; section 2.1,
  p. 19, divides those company figures by the **security's** price.
  https://www.msci.com/eqb/methodology/meth_docs/MSCI_Fundamental_Data_Methodology_Mar2021.pdf
- **S&P DJI, *Equity Indices Policies & Practices* (August 2026), "Multiple Share Classes" and
  "Designated Listings", pp. 17-18** - "Index membership eligibility for a company with multiple
  share class lines is based on the total market capitalization of the company"; the Designated
  Listing is "the share class with both the highest one-year trading liquidity ... and largest
  float-adjusted market capitalization", changed only when the other line leads on both by more
  than 20%; approach **B** is "Each company is represented once by the Designated Listing".
  (Read from the Internet Archive's copy; spglobal.com refuses automated requests.)
- **FTSE Russell, *Russell US Equity Indexes: Construction and Methodology* v7.2 (August 2026),
  rules 6.5.1-6.5.4, p. 18** - classes are aggregated and priced at "the primary exchange close
  price of the pricing vehicle" (the class with the highest two-year volume), and "Growth, value,
  defensive and dynamic probabilities will be based on that of the pricing vehicle and assigned
  consistently across all additional share classes."
  https://www.lseg.com/content/dam/ftse-russell/en_us/documents/ground-rules/russell-us-indexes-construction-and-methodology.pdf
- **S&P DJI, *S&P U.S. Style Indices Methodology* (June 2022), pp. 5-6** - "Evaluating Growth and
  Value at the Company Level": "Raw values for each of the above factors are calculated for each
  company", then standardised over the set. The screener's sector percentiles counted **rows**.
- **A measured, user-facing defect.** The three duplicated companies were 6 of the 22 rows in the
  Communication Services peer group, so the second lines held the other 16 stocks' composites down
  by **1.565 points on average** (minimum +0.69, maximum +2.52, none negative) - re-measured
  independently on the 2026-10-21 run, matching the note's 1.56 on the 2026-10-19 run. And the
  ranking said Fox was two ideas at two different ranks: a reader saw FOXA at #61 and FOX at #65
  for one company whose every accounting figure is identical on both rows.

**Measured before shipping** (`research/measurements/2026-10-21-share-class-stability.py`, which
reproduces all of it; the rescoring baseline reproduces **501 of 501** published ranks):

| | |
|---|---|
| Lines resolving to an SEC CIK | **503 of 503**, no format change needed |
| CIKs with more than one universe line | exactly Alphabet, Fox, News Corp - no false merge |
| CIK grouping vs the `longName` fallback | **identical** groups and membership (the fallback is what a fresh checkout uses, since `data/sec/` is gitignored) |
| Top 25 | **unchanged** |
| Rows ranked | 501 -> 498 |
| Kept lines | FOXA 61 -> 35, GOOGL 199 -> 179, NWSA 65 -> 54 |
| Other rows moved | 395, largest 55 places (the middle of the ranking is dense: ~0.05 composite points per place between ranks 100 and 200) |
| Largest composite change outside Communication Services | **0.0** |
| Earnings-yield ratio / price ratio, per pair | **1.000000** for all three - which is why the page can state the whole valuation difference between two lines as one price gap |

**Expected effect:** three fewer rows; the Communication Services peer group corrected; no change
to any metric, weight or formula, and nothing outside that sector affected. The bot
(`CalebSmit/screener-bot`) needs no change and cannot now hold one company twice: `table_data`
never contains two lines of one company, and `tests/test_bot_payload_contract.py` is untouched.
Across 59 snapshots FOX and FOXA were both in the top 25 on 4 runs (2026-02-20 to 02-23).

**Rejected alternatives**, all rescored (the note's section 5):
- **FILL** - a line takes its sibling's *missing* analyst fields only. Ruled out: FOX keeps its
  inflated +49.6% fallback forward-EPS growth **and** gains FOXA's revisions record, and enters the
  **top 25** at #6. Any rule must replace a line's analyst record wholesale.
- **CONSENSUS** - both lines take the designated line's analyst fields. Fixes the data artefact
  only; two lines of one company still rank ~20 places apart and both still count in the peers'
  distribution.
- **ONCE** (copy every metric, keep both rows) - honest but leaves a tie in a ranked list, both
  rows in the peer group, and the bot buying both.
- **MSCI's route** (rank every line, cap exposure by issuer) - needs an issuer cap the bot does not
  have, and leaves the peer-group double count.

**Validated by:** `tests/test_share_classes.py` (26) and `tests/test_share_classes_page.py` (16) -
the declaration, the grouping on both bases, that a run's own volume **cannot** re-pick the line,
the margin reporting, the price-gap arithmetic, the drop happening before the percentiles, that no
scoring module imports the module, and the page's sentences read out of a browser render of the
generator's own page rather than grepped for a string. Claims `overview.share_classes` and
`drilldown.share_class_second_line` registered in `claims.py`, so both are in the data loop's
publish gate.

**Not changed, and still open:** the note's section 7 - the source's quarterly "actual EPS" mixes
accounting bases (GOOGL's are GAAP, GOOG's are on the analysts' basis; Amazon shows the same
signature on a single line, and 67 stocks have at least one quarter with a surprise above 50%).
That is a source-wide problem, not a share-class one, and designating a line picks *which* record
represents the company without certifying it. It needs its own note.

**Applied by:** 06:00 session, 2026-10-21 (reviewing a proposal raised 2026-10-19 by another
session, as the routine requires).
**Rollback:** set `share_classes.score_once_per_company: false` in `config.yaml` - the page's
paragraph changes with it - or revert the commit; tag `good/2026-10-20`.


## 2026-10-27 - Evidence-base correction: a holiday run's forward return started at the close its ranking was built from

**Area:** improvement engine - forward-return entry price (`improvement_engine.compute_forward_returns`,
new `_entry_close`). **Not a methodology change:** no weight, metric, threshold, gate,
`allow_auto_apply` (still `false`) or effective-observation count changed. It changes what the
evidence base will *contain*, which is why it is recorded here (the 2026-10-16 horizon-end entry is the
precedent).

**The defect (measured, not yet triggered).** Each snapshot's forward return started at
`_nearest_price(prices, run_date)` - the nearest close **in either direction**, ties to the earlier.
The data loop runs Monday to Friday, market holidays included, and a 02:00 run is built from the
previous session's close. On a holiday whose previous close is at least as near as its next one, the
entry was therefore the close the ranking was computed from - a price nobody could trade at after the
ranking was published. In the committed history it has not happened: 65 snapshot dates, one on an NYSE
holiday (2026-09-07, Labor Day), where Tuesday (one day) beat Friday (three). It would have happened on
**2026-11-26** (Thanksgiving: Wednesday against Friday, a tie, so Wednesday) and **2026-12-25**
(Thursday against Monday). Found by checking TradingAgents' rule that a decision is scored from the
first close after it could be acted on (its #1518/#1539) against this engine:
`research/2026-10-27-tradingagents-ideas.md` section 3.

**Changed.** Entry is the **first close on or after the run date** (`_entry_close`, the same forward-only
rule `_horizon_end_close` applies to a horizon's end and `track_record.py` applies to entry). For an
ordinary weekday the run date's own close is at distance zero under both rules, so nothing changes.

**Expected effect.** None on any recorded row (rows are measured once and never re-measured, and the
only holiday row already used the next close). From 2026-11-26 on, a holiday run's 1w/1m/3m returns
start one session later, at a price a reader could have traded.

**Validated.** `tests/test_evidence_integrity.py::TestEntryCloseOnAHoliday` (3): a Good Friday-shaped
series through the whole `compute_forward_returns` pass enters at Monday's close, not Thursday's;
Thanksgiving enters on Friday where the old rule chose Wednesday; ordinary weekdays give the same entry
under both rules.

**Applied by:** owner-run session, 2026-10-27 (owner: "Yes make all changes necessary").
**Rollback:** revert the commit; tag `good/2026-10-27-owner-3`.

## 2026-10-29 (evening) - Evidence-base correction: stocks the price source stopped serving stay in the forward returns

**Area:** evidence base (`improvement_engine.compute_forward_returns`). No score, weight, rank or
published number moves; the engine still cannot apply a weight (`allow_auto_apply` false).

**Found.** Every data run since 2026-10-20 logged yfinance "possibly delisted" errors for the same
symbols. Some come from the forward-return pass: `compute_forward_returns` skipped any snapshot
ticker missing from the downloaded prices, and the free source stops serving a company that is
renamed or taken over - it drops the whole history, not just the days after. Measured that day
against `improvement/performance_history.csv`: **1-3 stocks were missing from every `1m` date from
2026-08-10 to 2026-09-28 (96 stock-dates over 39 dates), and up to 8 from a `3m` date** - WBD, PSKY,
BK, CTRA, EA, HOLX, AVB, EQR, SATS. Three had been renamed (by SEC registrant number: BK -> BNY,
EQR -> VMRK, SATS -> ECHO); the source no longer serves the rest. That is a survivorship gap in the
one out-of-sample series the engine gates on, and the track record had closed the same gap for
itself on 2026-10-15 (`track_record.fill_unpriced`) while the engine kept it.

**Changed.** For a snapshot ticker that has **left the universe** (absent from the newest snapshot)
and that the source no longer serves, the engine now applies the track record's rules, through the
same functions:
- renamed -> priced under the symbol its registrant trades as now (the new symbol is added to the
  download);
- otherwise -> priced from the closes the screener recorded at each run (`price_at_scoring`, a
  price return without dividends), and after the last one **held at that close** - the position
  became cash when trading stopped. Held only if a close on or after the run date was recorded (an
  entry the reader could have traded at), and never for a renamed stock whose new symbol is missing
  (it still trades, so its return stays missing rather than invented).
A ticker still in the universe is never filled: a transient gap in the source stays a gap.

**Evidence.** Holding at the last traded price is the index's own rule, not an assumption: S&P Dow
Jones Indices removes a constituent delisted by a merger or acquisition "normally at the close of
the last day of trading", and removes a stock when it moves to the pink sheets, so Shumway's (1997)
missing performance-delisting returns (the -30% convention) arise after an S&P 500 name has left the
panel. Both quoted, with the 97.4% of exits that are this easy case, in
`research/2026-09-30-delisted-price-source-cost.md` section 4. **Two approximations, stated:** the
last *recorded* close is the close before the last run that listed the stock, so it can be a few
sessions before the last trade; and a stock-for-stock merger is held as cash rather than followed
into the acquirer's shares for the rest of the horizon.

**Expected effect.** Rows are measured once and never re-measured, so **no recorded row or IC
changes**; dates measured from the 2026-10-30 run onward include these stocks. Size, as supporting
colour only (rule 4 - not evidence for anything): re-pricing the 39 already-measured `1m` dates
offline from the recorded closes recovers 49 of the 96 missing stock-dates and moves a date's IC by
**0.002 on average, 0.0055 at most**. Small, and in no particular direction - it removes a bias in
how the evidence is gathered rather than changing what it says.

**Validated.** `tests/test_forward_returns_lost_tickers.py` (7): a renamed stock is priced under its
new symbol and the new symbol is downloaded; a stock that stopped trading is held at its last
recorded close (1w and 1m); no position is held without an observed entry; a stock still in the
universe is never filled; a renamed stock whose new symbol is missing is not held as cash; the
stayers are unchanged; the engine calls the track record's functions rather than a second copy. The
two behavioural tests fail against the previous engine.

**Applied by:** owner-run session, 2026-10-29 evening (owner: "find some improvements you could make
now before the next session").
**Rollback:** revert the commit; the tag before it is `good/2026-10-29-1403`.

## 2026-11-02 (night) - Display: the stale-filing flag waits for the filing deadline before calling a statement stale

**Area:** data-quality flag (display only - no score, rank, weight or composite reads it)
**Changed:** `data_quality.stale_data_threshold_days` 120 -> 165 in `config.yaml`. The flag drives
the stock sheet's "Its filings are flagged stale (N days old)" caveat, the case-against list's
caveat line, the dashboard's stale badge, the Excel validation column and the run log's count.
Its age is days since the newest statement's **period end**.
**Evidence:**
- *The rule it encodes is the SEC's.* A large accelerated filer - essentially every S&P 500
  company - must file a 10-Q within 40 days of quarter end and a 10-K within 60 days of fiscal year
  end (Form 10-Q and 10-K general instructions; the 2026 deadline table cited in
  `research/2026-10-05-fundamental-reporting-lag.md`, Mayer Brown). So a company's newest statement
  can be on time at up to 92 + 40 = 132 days (a quarter awaiting its 10-Q), and up to 92 + 60 =
  **152 days** for the September quarter of a calendar-year filer awaiting its 10-K. A bar below
  152 days calls a company stale for following the rules. 165 adds two weeks for the data vendor to
  take up a new filing.
- *Measured on the published 2026-10-30 payload:* the median statement was **122 days** old (June
  quarters; Q3 10-Qs not yet due), so the 120-day bar flagged **320 of 499** stocks - 64% of the
  index told a student its filings were stale. Every bar from 130 to 210 days flags the same **21**,
  aged 213-334 days: a quarter or more behind, the case the flag exists for.
- *Real lags are also caught precisely elsewhere:* the filing cross-check names stocks scored a
  period behind a filing over 30 days old (`sec_crosscheck`, DECISIONS 0.14), which is the direct
  test; this flag is the coarse fallback and should not out-shout it.
**Expected effect:** from the next full run, the flag fires for about 21 stocks instead of about
320 at this point in the filing calendar; outside filing season both bars agree on nearly every
stock. No composite, rank or score changes (`_stale_data` is read by no scoring code - grep
`factor_engine.py`, `calc_trace.py`, `presets.py`). `kpis.methodology_version` changes because the
config hash does; this entry is the changelog the input gates' override rule asks for, though rank
continuity needs none.
**Validated by:** `tests/test_defensibility_improvements.py::TestStalenessThreshold` - the code's
fallback default is unchanged (120, pinned), and a new check pins the configured bar against the
deadline arithmetic (a 160-day-old statement is not stale under the config, 170 is).
`scripts/rehearse_publish.py` passes; the methodology page and its Excel paragraph regenerate with
165.
**Applied by:** owner-run session, 2026-11-02 night (owner: "Keep finding improvements!").
**Rollback:** set the value back to 120; the tag before this commit is `good/2026-11-02-owner-9`.
**Measured, 2026-11-03 (the first full run under 165):** **13 of 499** flagged (ES, REG, CPT, AEE,
ILMN, FLEX, FDXF, EXR, DTE, ETR, MDLZ, DD, ABT), not the 21 predicted - eight of those 21 filed their
September-quarter statements between the 10-30 payload the prediction read and the 11-03 run.
Statement ages that morning: median 126 days, 34 at the 25th percentile. Direction and order of
magnitude as expected; the gap is the filing season moving, not the rule.

## 2026-11-03 (evening) - Context: the expected move is divided by the price its quotes were taken against

**Area:** context layer, options panel (display only - context is shown beside the score, never in
it; settled row "ctx")
**Changed:** the at-the-money straddle behind "What options imply" is divided by - and its strike
chosen against - the stock's price **in the same quote response** (`regularMarketPrice` of
`option_chain(...).underlying`; `context_signals.chain_spot`), on both paths that price a chain:
the 20:00 refresh (`options_cache._fetch_one`) and the data run's live pass
(`context_fetch._options_for`). Until today the refresh divided by the **newest run's close**, which
at 20:00 is the close one session *before* the quotes it records. The divisor is now recorded
(`_ctx_opt_spot`, with `_ctx_opt_spot_src`), published (`ctx.osp`) and **printed**: the card says
"divided by $X, the stock's price when the quotes were taken" instead of naming this run's close,
which was not the number used. A move recorded without its divisor - every reading before tonight's
refresh, or one divided by a handed-in close - is **withheld with its reason** rather than shown
against a price it was not computed from (the skew's "published as a unit or not at all" rule,
2026-10-14). `context_eval` excludes those readings from the expected-move signal by the same rule
(`move_has_its_divisor`, one list of accepted sources, `SPOT_SOURCES`): two constructions, not
spliced.
**Evidence:** a documented failure on the live page, measured
(`research/measurements/2026-11-02-expected-move-divisor.py`, 2026-10-30 payload): of 359 stocks
showing a move, the divisor differed from the price the card named by more than 1% for **273**
(median 1.7%), by more than 5% for 16 and more than 10% for 6; for **20** the "at-the-money" strike
sat more than 5% from the named price - the bar `options_context` itself refuses. NOW's strike was
150 against about $110, so its "+/-27.3%" was mostly a deep put's intrinsic value. Checked live
tonight after the close (AAPL, JPM, NOW, VLO): the response's price is the 16:00 ET close, stamped
`regularMarketTime` 21:00 UTC; NOW now chooses the 110 strike at $109.16 and prices +/-11.5%.
**Expected effect:** from the 02:00 run of 2026-11-04 (which reads tonight's 20:00 quotes), each
shown move names the price it was divided by and reproduces as straddle / divisor. Stocks whose
only reading predates tonight show no move until their next usable refresh (the cache drops a
reading after a few sessions). The expected-move signal's first one-month reading in `context_eval`
moves from the 2026-11-09 run to about 2026-12-04, because the readings before the fix are excluded
rather than mixed in; the other context signals are unaffected.
**Validated by:** claim `context.expected_move` gains eight behaviour checks in
`tests/test_context_layer_claims.py` (the response price wins, both paths use it, the fallbacks are
labelled, the generator's unit rule, the record and the page count the same readings, the rendered
card names the divisor and withholds cleanly, and every published move reproduces from its own
divisor). The page refuses a move without its divisor too (`moveShown`, one predicate for the
card, the summary chip and the Reporting Soon column), so the rebuilt page cannot print the old
payload's moves against "-" in the hours before the next data run. Nine reverts of the fix, each
caught (`research/measurements/2026-11-03-expected-move-divisor-mutations.py`, 9 of 9). Closes the two
FALSE rows of the claims audit (`expected-move-price`, `expected-move-figure`).
**Measured on the first refresh under the rule (2026-11-03 20:00, 178 s, 467 of 503 kept;
`research/measurements/2026-11-03-expected-move-divisor-after.py`):** all 467 readings took their
divisor from the quote response (`chain`); 0 at-the-money strikes more than 5% from their divisor;
0 moves different from straddle / divisor. Against those same quotes the old rule's divisor (the
newest run's close) would have been off by more than 1% for 278 of 467 (median 1.27%) and by more
than 5% for 28 - IT 13.2%, FISV 12.5%, SYY 9.3%, mostly stocks that moved on a report that day. The
30 cached readings from earlier sessions carry no divisor and are withheld until refreshed.
**Applied by:** owner-run session, 2026-11-03 evening (owner: "Keep finding improvements ... an elite
level of detail and precision").
**The first one-month reading, recorded 2026-12-04 (owner-run, evening; `context_eval.daily_ics`):**
it arrived on the day this entry gave. One observation: the 2026-11-04 log's expected moves against
each stock's total return to the 2026-12-04 session, 379 stocks, Spearman IC **-0.195** - the stocks
the options market expected to move most returned less over the month. One daily observation is one
effective observation, against a gate of 8 (about mid-2027 if logged daily); the logs before
2026-11-04 are excluded as this entry said, not spliced. **One month is a reading, not a result,
and it changes nothing:** the signal is context shown beside the score and is not a score candidate
(settled row "ctx"). The ATM volatility and the put skew have no reading yet under our own
construction; theirs is due about 2026-12-28.
**Rollback:** revert the commit; the tag before it is `good/2026-11-03-1354`.

## 2026-11-03 (night) - Context: the at-the-money volatility and the skew go with the price they were measured from

**Area:** context layer, options panel (display only; settled row "ctx")
**Changed:** the evening entry's unit rule - a move is published with its divisor or not at all -
now covers the two other figures measured from that same price: the **at-the-money implied
volatility** (its strike is the one nearest the price) and the **put skew** (its legs are the put
nearest 95% of the price and the call nearest 100%). A reading with no recorded price
(`_ctx_opt_spot` from the quote response) withholds all three, in the generator
(`_stock_context`), on the page (`optAnchored`, which `moveShown` now builds on, so a payload built
before the rule cannot show them either) and in `context_eval`, which excludes all three from the
record by the one predicate.
**Evidence:** a documented failure, seen on the live page after the evening fix. NOW's card withheld
its move but still printed "Implied volatility (at the money) 52%" and a put skew of -1.6 points
from a reading taken before the fix, whose "at-the-money" strike had been chosen against the close
before the quoted session - the 150 strike, with the stock near $109
(`research/measurements/2026-11-02-expected-move-divisor.py`: 20 of 359 strikes more than 5% from
the price). The label "at the money" and the sentence "the put nearest 95% of the price" were false
for those readings.
**Expected effect:** none on tonight's 467 refreshed readings, which carry their price; the 30
older cached readings show "No option figures" until refreshed. On the live page between this push
and the 02:00 run (a payload built before the evening rule) every options card shows that line.
The record's ATM-volatility and skew signals, like the move's, begin with the readings that carry a
price - their first one-month reading moves to about 2026-12-04.
**Validated by:** `tests/test_context_layer_claims.py` (the unanchored-volatility case, the page with
a stale move and skew, an anchored partial reading still showing its volatility, the record counting
the volatility exactly where it counts the move); 12 of 12 mutations caught
(`research/measurements/2026-11-03-expected-move-divisor-mutations.py`).
**Applied by:** owner-run session, 2026-11-03 night (owner: "keep finding improvements!! be creative").
**Rollback:** revert the commit; the tag before it is `good/2026-11-03-owner-6`.

## 2026-11-03 (night, later) - Display: the review-cadence turnover is measured at every build, not quoted from September

**Area:** the holdings and What Changed panels' review-cadence note (display only; no score reads it)
**Changed:** "on this screener's own history, acting on the top 25 at every run implies 122% monthly
one-sided turnover against 24% reviewing the same rule monthly" printed two constants measured on
2026-09-14 over 23 runs (`research/2026-09-14-sell-discipline-and-hold-bands.md` section 8.2) as if
current. They are now measured at every build from the comparable runs (`history.review_turnover`,
over every stock each run ranked, not only today's members) - every-run turnover over the latest
unbroken weekday stretch, monthly over disjoint pairs four to five weeks apart - and the note says
what they rest on ("51 consecutive runs from Aug 20 to Nov 3, and 2 monthly pairs"); with too few
runs it quotes the September figures and says "measured Sep 14".
**Evidence:** re-measured on 2026-11-03 by the same definitions
(`research/measurements/2026-11-03-cadence-turnover-remeasured.py`): **141.2%** at every run on the
published series, **149.3%** over the full snapshots (departed stocks add turnover), and **28.0%**
monthly over 2 disjoint pairs - against the 122% and 24% printed. The conclusion the note draws is
unchanged and stronger: acting at every run sits about three times above Novy-Marx & Velikov's (2016)
~50% survivability level, monthly review below it.
**Expected effect:** from the next run the note prints about 149% and 28%, with its basis; the
figures move as the record grows. Nothing else changes.
**Validated by:** claim `dashboard.review_cadence_turnover` - the measurement on hand-built runs, the
fallback, the printed basis in both branches, and the published figures recomputed from the
committed snapshots (`tests/test_review_cadence.py`).
**Applied by:** owner-run session, 2026-11-03 night.
**Rollback:** revert the commit; the tag before it is `good/2026-11-03-owner-9`.

---

## 2026-11-04 - Investment stays its own category, and the page now says why

**Area:** category structure (decision: no change) + published methodology text

**Changed:** **No weight, metric, threshold or scoring line.** The open proposal in
`research/2026-11-02-investment-inside-quality.md` - fold the Investment category
(`asset_growth`, 5 points) into Quality at the weight-preserving 18.5185% of a 27-point Quality -
is **REFUSED**, and the note's own recommendation accepted. `CAT_METRICS` keeps eight categories.
What did change is `build_screener_overview()`'s Investment section, which gains four paragraphs:
which asset-growth measure the metric is and why that matters, the large-company reading of the
evidence, what the category does jointly with Growth, and why it is standalone when most providers
file asset growth under Quality. That closes items 1-3 of the page work
`research/2026-10-19-revenue-growth-vs-asset-growth.md` §11.2 queued on 2026-10-19 - the section
had no large-company caveat where Size and Momentum both carry thorough ones, which is the same
standard applied unevenly.

**Evidence:** published research and documented practice (CLAUDE.md rules 4 and 5; no return, IC or
backtest figure is used). All re-read from the PDFs on 2026-11-04, not from the note:

- **Fama & French (2015)**, *JFE* 116(1), 1-22, https://doi.org/10.1016/j.jfineco.2014.10.010.
  Table 6 (p. 11): regressed on the other four factors it is *value* that is spanned (HML
  intercept **-0.04**, t **-0.47**) while investment survives (CMA **0.28**, t **5.03**) - so the
  academic models keep investment separate because it is the leg that holds up. Table 4 (p. 7):
  the big-company investment factor is **0.22** (t 2.00), **0.11** (t 1.50) and **0.07** (t 1.03)
  across the three constructions, and p. 8: *"almost all the average value of CMA is from small
  stocks."* `Inv` is defined as growth in **total** assets, the same construction this screener
  scores.
- **Asness (2014)**, AQR, *Our model goes to six*, p. 5: with value measured on the current price
  and momentum added - this screener's setting - *"it's actually CMA that's mostly redundant."*
- **Hsu, Kalesnik & Kose (2019)**, *FAJ* 75(2), 44-61,
  https://doi.org/10.1080/0015198X.2019.1567194, p. 57: *"most models considered in academia
  include profitability and investment as separate factors."*
- **MSCI FaCS Methodology** (January 2018), p. 8: Investment Quality is its own risk-model factor,
  given a **25%** share of the Quality factor *group* for reporting - the structure closest to a
  screener that publishes category scores, and it keeps the factor visible.
- **ERI Scientific Beta**, *The Dimensions of Quality Investing* (May 2017), Exhibit 14 (p. 35):
  on the **500 largest US stocks**, weekly 1975-2015, the investment and profitability factors
  correlate **-0.18**, and the two *"cannot be combined in a composite manner to represent a
  single risk factor"* (p. 34). Exhibit 15: their factor indices share about **50%** of their
  stocks (110 of 250), the same as value, size and momentum share with each other.
- **Factor Lab** (public French-library data): the large-company investment factor averaged
  **+0.2165% a month (t 1.991)** over FF2015's own sample to 2013 - an independent reproduction of
  their 0.22 at t 2.00 - and **-0.049% (t -0.312)** since 2003.

**And the structural measurement that decided it** (not a return figure; the arithmetic of a
relabelling on the published payload): `research/measurements/2026-11-04-investment-fold-review.py`,
rebuilt from `factor_engine` independently of the note's uncommitted script and run over the eight
published runs 2026-10-22 to 2026-11-04. A weight-preserving fold leaves **455 of about 500
composites unchanged and the top 25 untouched on every one of the eight runs** - so it buys no
ranking improvement - while being non-neutral in exactly the places the machinery treats a
category as a unit: 44 stocks re-weighted by missing data, 13-17 trap flags flipped with no
research behind the flip, two of three investor profiles' top 25 changed, and Quality's dispersion
down **15.0-15.4%** against `check_run_health`'s 20% refusal bar - three-quarters of a safety
margin spent by methodology rather than by data. ERIE, which has no Quality score at all, would be
published with a "Quality" score composed **entirely of asset growth**.

**Expected effect:** on the ranking, **nothing** - no number, rank, flag or score moves, and the
payload is unaffected. On the page, the Investment section grows from five lines to nine
paragraphs and states its own weakest evidence, as the Size section does. The reader gains the one
true thing about these 8.25 points that the page could not previously tell them: Growth's revenue
leg and Investment's asset leg jointly express a preference for revenue outgrowing the balance
sheet, measured at **+0.89 to +0.92** against the within-sector rank spread in all 40 replayed
runs, which is the quantity FTSE Russell scores directly.

**Validated by:** claim `overview.investment_standalone` and `tests/test_investment_standalone.py`
(6 tests, in the 02:00 publish gate by derivation), which read the **generator's** output and not
the committed markdown. The lab figures are recomputed from the lab's live data with bands, so a
refresh that changes the picture fails the suite instead of leaving the page wrong; the
run-dependent counts are stated as what a named measurement found over named runs, never as
properties of today's run, because a claim's check failing in the publish gate discards the night.
Full suite 3,893 passed / 1 skipped against a 3,887 / 1 baseline.

**Applied by:** morning session, 2026-11-04 (synthesis), reviewing a proposal it did not write.

**Rollback:** revert the commit; the tag before it is `good/2026-11-03`.

**One correction to the note, in the cheaper direction.** Its §3.2 cost list says
`scripts/check_run_health.py` reads `dispersion_history.csv` positionally so "dropping a column
shifts every later one". The positional read is real, the consequence is not: `investment_disp` is
the file's **last** column, and `check_run_health.CATEGORIES` holds **five** categories
(valuation, quality, growth, momentum, risk), so the gate never reads that column at any position.
Struck in the note's §6.2. The verdict is unchanged - the gate *does* read Quality, which is where
the dispersion cost actually lands.

---

## 2026-11-04 (13:00 session) - Proposal ACCEPTED: the options panel will invert its own mids, and a reading now records which construction it used

**Area:** context layer, options panel (display only; settled row "ctx") + the evidence record

**Changed:** two things, neither of them a number on the page today.

1. **The decision.** The open proposal in `research/2026-11-03-open-source-quant-stack.md` section
   1 - compute the panel's at-the-money implied volatility and both put-skew legs from **our own
   bid/ask mids with QuantLib** (American exercise, discrete dividends, a Treasury curve
   interpolated to the expiry) instead of taking the quote response's `impliedVolatility` field as
   given - is **ACCEPTED**, with one modification: the construction is **labelled per reading** so
   the switch excludes rather than splices. Section 1d is the review; the build order is its last
   subsection. The inversion itself is **not** in this commit.
2. **The label, which the switch needs first.** `context_signals` gains `IV_CONSTRUCTIONS`
   (`source`, `own_mid`) and `PUBLISHED_IV_CONSTRUCTION`, and `options_context` stamps
   `_ctx_opt_iv_src` on every reading that produced an implied volatility at all.
   `context_eval.iv_is_the_published_construction` masks the two IV-derived signals -
   `options_atm_iv` and `options_put_skew` - to the construction the panel publishes, by the same
   one-predicate rule `skew_is_the_papers_measure` and `move_has_its_divisor` already follow. **An
   unstamped reading counts as `source`**, because nothing in this project has ever inverted an
   option price. The **expected move is deliberately not masked**: it is mids over the spot, with no
   inversion in it.

**Evidence:** published research plus a documented, measured defect. No return, IC or backtest
figure anywhere (rules 4 and 5).

- **Xing, Zhang & Zhao (2010)**, *JFQA* 45(3) 641-662, **Table 1 p. 647** (read from the paper by
  the 2026-10-14 session, recorded in
  `research/measurements/2026-10-14-skew-distribution-vs-paper.py`): across 1996-2005, ~840 firms a
  week, `SKEW` has mean **+6.40** volatility points and a **5th percentile of -0.99** - so in the
  data this panel's measure comes from, **a negative skew is about a one-in-sixteen event.**
  Measured against that, the field this panel publishes puts the skew negative for **42-60% of the
  universe (median 47%) on every one of the 12 logged days** under the current construction,
  476-493 stocks a day - about 5,800 stock-days. Our own inversion puts it negative for 10% (48
  stocks, after the close) and 35% (26 stocks, mid-session), and raises the median skew by 1.95-2.51
  points, narrowing the unexplained ~5-point level gap the 10-14 session measured by about 40%.
- **Cboe**, *American and European-Style Theoretical Options Calculation Methodology*, and
  **OptionMetrics IvyDB**'s product literature: both invert a **binomial tree with discrete
  dividends against the mid of the best bid and offer**, Cboe off the cubic-spline-interpolated
  Treasury constant-maturity curve. XZZ's own volatilities are IvyDB's. Our construction is theirs
  with a linear interpolation of the same free curve; the published field is not documented at all.
- **The defect:** the field reproduces **none of eight candidate constructions** tried across two
  sessions - four on 11-03 after the close (American/European on the mid and on the last trade) and
  four on 11-04 mid-session, including the one the earlier diagnostic could not reach: the last
  trade inverted against **the underlying's price at the minute of that trade**, from the day's
  1-minute bars (American 2.15 points, European 2.13, against ours at 2.30; 11-12% of contracts
  within half a point in every case). A number whose method cannot be rebuilt cannot be checked from
  the page, which row 0.8 requires of every figure the page prints.

**Measured (the review's own, `research/measurements/2026-11-04-implied-vol-review-replication.py`,
on a sample disjoint from the proposal's):** 40 of 50 stocks priced at the money; QuantLib minus the
field **median -1.78 points, median |difference| 2.00, max 7.51**, so the pre-registered 1-point bar
holds on a second sample. An independently written Cox-Ross-Rubinstein tree reproduces QuantLib on
**19 of 19** contracts within 0.5 points - **10 of 10 with no dividend and 9 of 9 with one**, which
is the gap the proposal's own cross-check left open. Yahoo's two skew legs' last trades are a
**median 73 minutes apart** (25 of 26 over five minutes; max fourteen days) with the underlying
moving a median 0.289% between them.

**Expected effect:** **none today.** No published number, score, rank or sentence changes: every
reading is `source`, so the new mask passes everything it passed yesterday, and `_ctx_opt_iv_src` is
not in `generate_dashboard.CTX_FIELDS`, so it does not reach the payload. What changes is what
happens *at* the switch - the `source` readings stop counting instead of being pooled with a
different quantity, and the two series accrue in parallel.

**The cost of the switch, re-measured rather than assumed:** through `context_eval.signals_frame`
itself, **one logged day enters the record today** (2026-11-04: 467 ATM-IV and 466 skew readings);
all seventeen earlier days are already excluded by the **2026-11-03 (night)** entry above, which
requires a reading to carry the price its quotes were taken against. A first draft of the review
sized this at "18 days and 12 days" by reading the log files, which is **fifteen times too large**.
So the switch costs one day and about one day of calendar time, not the month it appeared to - and
delay is the expensive option, since every further day accrues evidence on the construction being
retired.

**Validated by:** 5 tests in `tests/test_context_layer.py` - the stamp and its membership of
`IV_CONSTRUCTIONS`; a chain with no IV at all claiming no construction; an unstamped reading counting
as `source` on both signals; the record refusing to pool two constructions **in both directions**
(flip `PUBLISHED_IV_CONSTRUCTION` and the `source` rows stop counting); and the expected move
surviving a construction change, which is the distinction the mask exists to keep.

**Applied by:** scheduled code session, 2026-11-04 13:00 slot (the independent reader; it did not
write the proposal or the 11-03 measurement).
**Rollback:** revert the commit; the tag before it is `good/2026-11-04`.

## 2026-11-06 - Display: a clamped metric row shows the figure its own arithmetic gives, then the cap

**Area:** published claim / drilldown presentation. **No weight, metric, threshold or score
moved**; `price_target_upside`'s clamp is exactly what it was.

**Changed:** the Calculation line on a metric row the scorer clamped. It printed the stock's
figures through the formula and then `= <scored value>`, with nothing about the clamp - so for
SanDisk on 2026-11-06 the page read

> ($2023.63 mean target - $806.43 price) / $806.43 price = 100.0%

where the reader's own arithmetic on the page's own numbers gives **150.9%**. The equality was
false. It now reads `... = 150.9% capped to 100.0%`, with the bounds (`-50.0% .. 100.0%`) in the
title of "capped to"; the Definition line beneath it already said "Clipped to -50% .. +100%".

**Evidence:** a demonstrated, live, user-facing failure - the page asserted an equality its own
figures refute, against CLAUDE.md priority 0.8 ("every number on the page must be checkable from
the page", owner 2026-10-06). Measured in
`research/measurements/2026-11-06-publish-gate-failures.py`: **11 of 496 stocks** sat on a bound
in the 2026-11-06 run (CIEN, COHR, FLEX, LITE, MRVL, MU, NRG, ORCL, SNDK, STX, WDC) and **2 of
496** in the published 2026-11-05 page (NRG, FLEX) - so the false line was on the live site, not
only in a discarded run.

**It also stopped the data loop.** `test_the_equation_on_the_row_gives_the_value_that_was_scored`
evaluated the *unclamped* template against the *clamped* scored value, so its 99% bar tracked how
many analyst targets happened to be extreme that morning: 0.9960 on 11-05 (passing by two stocks)
and 0.9778 on 11-06 (failing). The 02:00 publish gate discarded the whole run, correctly, on a
claim that was genuinely false - the check was right that something did not add up and wrong about
what. The live site served 2026-11-05 data for a day.

**Expected effect:** none on any score or rank. Eleven drilldown rows a day stop stating something
untrue, and the clamp becomes visible where it applies rather than only in the definition.

**Validated by:** `scripts/rehearse_publish.py` - the page the next data run will publish now
passes the page tests and `check_published_claims` (both were red). Both branches of the line have
hand-worked fixtures, so neither waits for a morning with an extreme target
(`tests/test_dashboard_printed_figures.py`, 4 tests); `metric_lineage.CLIPS` is pinned against
`config.yaml`'s `metric_clamps` in **both directions**, so a third clamp cannot reach the scorer
without the page learning about it; and the wiring is checked against the generator's output
rather than the committed payload (`tests/test_metric_lineage.py`, 5 tests). Claim
`drilldown.row_equation` previously asserted the sentence that was false and now describes the
clipped form.

**Applied by:** scheduled code session, 2026-11-06 06:00 slot.
**Rollback:** revert the commit; the tag before it is `good/2026-11-05`.

## 2026-11-06 (owner-run, night) - Context: a share count filed in the wrong units no longer makes a five-year yield range; summaries name inputs from the stock's own weight table

**Area:** display / context only. No weight, metric, threshold, score or rank moved.

**Changed (1), "Against its own five years" (context, added 2026-10-09):** a past month whose filed
diluted share count is more than 10 times today's verified count, or under a tenth of it, now gets
no market value (`valuation_history.SHARE_UNIT_RATIO`). Before, the self-check covered only today's
count, so a filing that tagged shares in thousands made those months' market values 1,000x too
small: the live page printed HST's five-year earnings-yield range as -84764.2% to 5455967.6%.

**Evidence (1):** measured over all 28,511 stock-months the panel uses
(`research/measurements/2026-11-06-valhist-share-units.py`): genuine departures from today's
count stop at 4.24x (EchoStar after its 2023 DISH merger), unit errors start at 914x (COP), and
**no stock-month lies between 5x and 100x** - the bound sits in an empty gap, so it does not
depend on where in that gap it is set. 15 stocks carried such months.

**Expected effect (1):** rebuilt from the same caches, 428 of 428 blocks kept, absurd ranges 10 ->
1 (EXE remains: its share counts are in bounds; the range reflects Chesapeake's 2021 fresh-start
accounting); 14 blocks' own-history percentile moves by up to 6 points. That percentile is logged
as a context signal (`_ctx_vh_ey_pct`), and this lands before its first `1m` reading - noted so a
later reader of `context_eval` knows the 15 stocks' logs before 2026-11-09 carry the old values.

**Changed (2), the per-stock summary:** the "strongest inputs" and "lowest-ranked input" sentences
read the generic metric weights for every stock; they now read the table the stock was scored
with, looked up from the engine's published profiles and the stock's `wp`
(`stock_summary.stock_metric_weights`; CLAUDE.md row 0.8 - looked up, never re-derived). Banks and
insurers score Quality 75% on ROE, ROA and the equity ratio, so JPM's "strongest inputs" were
Piotroski at the 14th and Accruals at the 2nd sector percentile; now ROE at the 64th and ROA at the
45th. Claims `summary.best_inputs` and `summary.worst_input` now say "the stock's own weight
table".

**Validated by:** `tests/test_valuation_history.py` (unit bound, 10x boundary both ways, the
panel's sentence tied to the constant), `tests/test_stock_summary.py` (bank table, generic
fallback, every published non-generic stock names only weighted inputs). The payload was
regenerated from the same run and diffed: 43 bank-scored stocks' sentences changed, nothing else.

**Applied by:** owner-run session, 2026-11-06 night.
**Rollback:** `good/2026-11-06-owner-6` (before both).

## 2026-11-17 - Display: figures read from the annual statement are dated by it, and the stock's page says so

**Area:** data provenance (fetch) and the Data Provenance panel. **No score, weight, metric,
threshold or rank changed** - the figures were already the annual statement's; what changed is
the date they are published under and what the page says about them.

**Changed:** `_stmt_date_financials` and `_stmt_date_cashflow` are now the period end of the
statement the figures were *read from*. Until today they were the newest column of the quarterly
statement whenever one was on file, including when the fetch had fallen back to the annual
statement because the quarters could not be summed, rolled forward (`_ltm_rollforward`) or scaled
by 4/3. The fetch also records which statement was replaced (`_annual_instead`: "income
statement", "cash-flow statement" or both), carried to the page as `flags.annual_instead`
through the generator's provenance join. It never reaches `compute_metrics`.

**Evidence (a documented failure, measured):** the pre-registered re-run of the filing
cross-check's range table (`research/2026-10-14-yahoo-vs-sec.md` sections 5-6) found operating
cash flow over 10% from the filing for **10** stocks on every run since 2026-11-10 (8-9 from
2026-11-03) where it had been 1-3. For nine of the ten the source's quarterly cash-flow statement
reads 2026-09-30, 2026-03-31, 2025-12-31, ... - **no June quarter** - so no route to twelve months
exists and the fetch reads fiscal 2025
(`research/measurements/2026-11-17-ocf-off-the-filing.py`). Counted across the published run
against the SEC cache (`research/measurements/2026-11-17-annual-figures-under-a-quarterly-date.py`):
**15 of 418** stocks on operating cash flow and **17 of 427** on net income carried the last
fiscal year's figure under a later statement date - Amazon (net income $77.7bn shown, $134.8bn
filed for the twelve months to the date the page gave), Boeing, Bank of America. Three things on
the public site were wrong because of it: the panel's "Income statement as of Sep 30, 2026"; the
Filing Age badge (48 days for figures 321 days old); and the "A period behind the filings" note,
built on 2026-10-15 for exactly these companies, which reads the income statement's date and so
reported **0 stocks** every morning.

**Expected effect:** on the next full run those stocks' statement dates read their fiscal year
end; their Filing Age badge and `_stale_data` flag turn on (over 120 days); the "period behind"
note names their newest 10-Q, worded for this case (the source *has* that quarter - it lacks an
earlier one); the brief's "scored a period behind a filing" count rises from 0 to roughly 16; and
the cross-check's operating-cash-flow count should fall back toward 1-3, because it will compare a
fiscal year with the same fiscal year. The methodology page's "A quarter the source never
published" paragraph states the fourth route.

**Not changed, and recorded as open:** whether fiscal-year figures are the *best* figure for
these stocks. They are up to three quarters older than the income the source does carry, and
`research/2026-10-29-ttm-fills-the-empty-quarter.md` section 5.5 holds the pre-registered narrow
alternative. And one stock in the ten is a different defect: DexCom's quarterly column for
2026-09-30 holds a nine-month cumulative figure, so its four-quarter sum is $2.209bn against
$1.414bn filed. Neither is acted on here.

**Validated by:** `tests/test_annual_instead.py` (11 tests: the premise that a gapped statement
supports none of the three routes; each statement dated on its own; a stock whose quarters sum is
untouched; a company with no quarterly statements is not described as having unsummable ones; the
newer-filing note sees the stock once the date is right; the panel's sentence; the scorer does not
read the record). Claim `drilldown.annual_instead`; `drilldown.newer_filing` gains two checks.
Live fetch of BA, AMZN, MSFT and DXCM: BA and AMZN date both statements 2025-12-31 with the
balance sheet at 2026-09-30; MSFT and DXCM are unchanged.

**Applied by:** 06:00 session, 2026-11-17.
**Rollback:** `good/2026-11-17-owner-1` (the tag before this change).

## 2026-11-17 (13:00) - Display: a stock whose operating cash flow counts part of a year twice says so, on the rows that read it

**Area:** the free-cash-flow-yield and accruals rows and the Data Provenance panel. **No score,
weight, metric, threshold or rank changed**, and no input: the figure is scored as the source
delivered it. What changed is what the page says about it.

**Changed:** where the run's operating cash flow exceeds the twelve months the company's own
filings give for the same statement date **by the filed year-to-date figure one quarter before
one of the last four quarter ends** (`sec_crosscheck.ytd_columns`: matched within 0.5% of the
run's figure, ignored under 2% of it), the two metric rows that read the figure carry a note,
"Against this company's filings", stating the quarterly column, the year-to-date figure it
carries, the quarter alone as filed, the filed twelve months and that the score was not
adjusted (`stock_detail[t].srcn`). Data Provenance says the same in one sentence and, where
that is the only field that differs, no longer prints "a difference usually means the two
sources define the line differently ... rather than that either figure is wrong".

**Evidence (a documented failure, measured; `research/2026-11-17-ytd-in-a-quarterly-column.md`):**

- *The failure.* DexCom, ranked 8th: $2.209bn scored, $1.414bn filed, because the source's
  column for the quarter to 2026-09-30 carries $1.120bn - the nine months. Its figure matched
  the filing to the dollar on all 16 published pages to 2026-10-30 and has been wrong on all 8
  since 2026-11-03; the true twelve months *fell* while the page showed them rising. Restated
  with the filed figure its free-cash-flow yield goes from the 84th to the 31st percentile of
  its sector and its rank from 8 to about 20 (an estimate holding every other stock still).
- *Prevalence.* Of 2,300 quarterly operating-cash-flow columns on 497 stocks, 2,283 are within
  2% of the filed quarter, **3 are the filed year-to-date figure** (DexCom twice, General Motors
  once) and 1 of those is inside the twelve months scored.
- *Why the filings and not the source.* Three detectors using only the source's own figures were
  measured: "at least the earlier quarters of its fiscal year" fires on 63 of 379 newest columns
  for the one true case; a completed fiscal year's quarters reconcile with the annual statement
  for 61 of 61 and cannot see the current year; the source's own trailing figure repeats the
  error. The filings' identity fired on **8 of 10,446 stock-days** across every published page
  since 2026-10-08 - DexCom's 8 - and on none of the 143 other stock-days over 2% from a filing.
- *Why the error exists.* Regulation S-X Rule 10-01(c)(3) requires a 10-Q's cash-flow statement
  for the year to date only, so every "quarterly" cash flow is a vendor's subtraction (WRDS's
  `QUARTERIZE` macro is the documented academic counterpart).

**Expected effect:** on the next full run DexCom's two rows and its provenance panel carry the
note; `src_notes` in the payload reads 1. The rehearsed payload differs from the published one
in `srcn` and `xwhy` for DexCom, the top-level `src_notes`, and nothing else of this change's
(`research/measurements/2026-11-17-ytd-note-payload-diff.py`; the only other difference is the
06:00 session's `flags.annual_instead` key).

**Not changed, and recorded as waiting:** whether the filing should *correct* the score for that
one field. It crosses the display-only rule that `research/2026-10-14-yahoo-vs-sec.md` section
3c earned, on one instance. The note's section 7 states the three options and four conditions
written before any further page is read; its status is WAITING until 2026-12-15.

**Validated by:** `tests/test_ytd_column_note.py` (14 tests: a nine-month, a six-month and a
fiscal-year column; a fifth column back is not looked at; a gap of the same size that is not a
year-to-date figure gets no note; both bars as literals and on both sides; an outflow keeps its
sign; the note has its own key and reaches no score; the published payload's notes are rebuilt
from the filings) and one rendered check in `tests/test_dead_badges.py`. Claim
`drilldown.ytd_column_note`: 9 of 9 mutations of the code behind it fail its registered checks
(`research/measurements/2026-11-17-ytd-note-mutations.py`). `scripts/rehearse_publish.py`
PASSED. Seen on a throwaway copy of DexCom's sheet at 1440 and 375 px.

**Applied by:** 13:00 session, 2026-11-17.
**Rollback:** `good/2026-11-17` (the tag before this change).

## 2026-11-18 - Display: staleness is said of the statement the score read, never of the company's filings; the filing check counts what it cannot see

**Area:** the per-stock summary's "Read with care" sentence, the Data Provenance badge, "The case
against", and the data run's health note. **No score, weight, metric, threshold, input or rank
changed.** `_stale_data` is read by no scoring code and its bar (165 days, 2026-11-02) is
unchanged; what changed is the sentence the flag prints. This is the Wednesday synthesis's entry:
it comes from reading the five entries since 2026-11-04 as one layer
(`research/2026-11-18-synthesis-what-the-screener-knows-about-its-inputs.md`).

**Changed:**

1. `stock_summary._sentence_confidence`: "Its filings are flagged stale (N days old)." becomes
   "The income statement this score read is flagged stale (N days old)." - and, where the fetch
   read the last fiscal year for the income statement (`flags.annual_instead` naming it, no
   `q_rejected`; the condition the provenance panel's "Last fiscal year used" already uses),
   "Its <statements> figures are the last fiscal year's (N days old): the data source's quarterly
   figures could not be summed to twelve months."
2. The Data Provenance badge "Filing Age: N days" is "Statement age: N days". The number is and
   was days since the income statement's period end.
3. "The case against" clears a stock with "no missing category, stale statement or EPS
   disagreement" (was "stale filing").
4. `sec_crosscheck.no_recent_filing` and one more figure on the health note, carried to the
   morning brief: how many scored stocks have no 10-K or 10-Q in the SEC cache filed in the last
   165 days. A count; not an ATTENTION line and not a gate.

**Evidence (documented failures, measured; scripts under `research/measurements/2026-11-18-*`):**

- *The sentence was false of every company it was printed for.* On the page published
  2026-11-18, 27 stocks carried "Its filings are flagged stale". **27 of 27 had a newer filing on
  record** in the SEC cache, 22 of them filed inside the 165-day bar; 27 of 27 had a balance
  sheet inside the bar; 26 are stocks read from the annual statement because the source's
  quarterly statement lacks a quarter, and the 27th is DuPont's refused quarterly statement.
  Amazon: "filings ... stale (322 days old)" beside a 10-Q filed 19 days earlier, which the same
  payload records (`newer_filing`). The flagged count on every page under the 165-day bar was 8,
  8, 5, 1, 1, 1, 1 and then 27 - the day after statement dates became those of the statement the
  figures were read from (2026-11-17), exactly as that entry predicted. Two correct changes met;
  nobody re-read the sentence for the population the second one moved into the flag.
- *The badge was never a filing's age.* For a company that filed its September quarter twenty
  days before the run it read "Filing Age: 49 days".
- *The filing check's only health number was the age of a file.* The cache was rebuilt that
  morning and the brief read "filings cached 0 days ago", while 20 of 499 scored companies
  (fourteen utilities, five REITs, Citigroup) had nothing in it filed since May or earlier, and
  the check compared no field for 15 of them. The gap is in the SEC's `companyfacts` record:
  queried directly, Regency Centers' carries no fact filed after 2026-05-04 and Citigroup's none
  from a 10-Q in 2026.
- *The 165-day bar in (4) is the filing calendar's,* the same arithmetic as the 2026-11-02
  entry: large accelerated filers file a 10-Q within 40 days and a 10-K within 60, so two
  periodic filings are never more than about 142 days apart (a third-quarter 10-Q in mid-October
  to a 10-K at its deadline); plus two weeks.

**Expected effect:** on the next full run the 27 stocks' "Read with care" sentence changes - 26
to the fiscal-year wording, 1 to the generic one (confirmed on a rebuild of the 2026-11-18 run
with this code: 26 / 1 / 0 carrying the old wording). Every stock's badge reads "Statement age".
The health note and the brief's "Inputs vs SEC filings" row gain "20 ... with no filing in the
cache for 165 days", and that number should fall only when the SEC's record catches up. No
composite, category score, percentile or rank moves; `kpis.methodology_version` does not change
(no `config.yaml` edit).

**Not changed, and recorded as open:** whether the 26 stocks should be scored on something
newer than their last fiscal year. Sized in the note's section 4 (scored net income is below the
filed twelve months for 15 of 18 comparable, median absolute gap 32%; the three statement-fed
categories are where those stocks score low) and **not acted on**: scoring may not read a filing
(0.14), the source's trailing series cannot be corroborated from the source alone for a hole two
quarters back, and it is the same question as DexCom's waiting proposal. A Monday is queued
ahead of 2026-12-15 (`COMING_UP`). The pre-registered rule for promoting the filing check to a
gate is unchanged; `research/2026-10-14-yahoo-vs-sec.md` gains section 7 so whoever applies it
knows the check cannot see those 20 companies.

**Validated by:** `tests/test_stock_summary.py` (three new tests, six cases: the generic
wording and that it never says "filings"; an unknown age; an unflagged stock says nothing; both
forms of the fallback wording; the fallback is not named when only the cash-flow statement was
replaced, when the quarterly statement was refused, or when there was none) - all three
registered on claim `summary.confidence`; `tests/test_dead_badges.py` (the badge's label in the
generator) and `tests/test_case_against.py` (the cleared line, rendered); `tests/test_sec_crosscheck.py`
(two new: the bar's edge on both sides, an amended filing counts, a non-periodic form does not, a
filing dated after the run does not, a stock outside the run is not reported, the note never
fails a run and prints 0 when there are none); `tests/test_morning_brief.py` (the row).
`scripts/rehearse_publish.py` PASSED. Seen at 1440 and 375 px on a rebuild of today's run
(Amazon and DuPont): the sentence unclipped at both widths, the badge wrapping to its own line
on the phone.

**Applied by:** 06:00 session, 2026-11-18.
**Rollback:** `good/2026-11-17-1401` (the tag before this change).

## 2026-11-18 (13:00) - Data source: the weekly SEC refresh follows a combined filing to the co-registrant whose record holds it

**Area:** `sec_fundamentals.refresh_companyfacts` - the cache of filed figures behind the filing
cross-check, "a period behind the filings", "Against its own five years" and backtest v2's
point-in-time records. **No score, weight, metric, threshold or rank changed**: the only
engine reader of this cache is `earnings_variability`, a weight-0 candidate built from 10-K
facts, and every recovered fact is from a 10-Q.

**Changed:** after reading a company's own `companyfacts` record, the refresh looks for a stretch
of more than 150 days with no periodic filing (`filing_gap`). Where there is one it reads the
company's `submissions` record for the filings its record lacks, each one's header for the
registrants on it, and - **only where the listed company is the first registrant** - the other
registrants' records, keeping only the facts carrying that accession number, under the listed
company's ticker. The refresh's log line counts what was recovered and names every company still
gapped. A failure in the follow-up leaves the company's own facts as they were.

**Evidence (a documented failure, measured;
`research/2026-11-18-combined-filings-under-a-co-registrant.md`):**

- The morning's entry recorded 20 scored companies with nothing in the cache filed in 165 days
  and no cause. Followed filing by filing: those 20 had made 41 periodic filings since, none with
  a fact in the company's own record; **37, for 19 companies, are whole in exactly one
  co-registrant's record** (a different one from quarter to quarter for Sempra, Exelon, Alliant,
  PPL, Southern and AEP). The other 4 - Citigroup's three 10-Qs of 2026 and one of FirstEnergy's -
  are in no record, and Citigroup is absent from the frames API for all three quarters.
- *The moved facts are the listed company's.* Of the 7,326 comparatives those filings repeat from
  periods the parent's own record covers, **95.6% equal it - against 95.3%** for the same
  parents' last un-moved filing against their own history (98.7% and 97.6% without American
  Electric Power, which began rounding to millions in 2026). And against a different source: the
  filing check's total assets went from 440 of 440 within 0.5% to **459 of 459**.
- *An age bar was hiding four more.* Dow, Consolidated Edison, Edison International and United
  Rentals each had one quarter moved and the next not. The first refresh with this code
  recovered **41 filings for 23 companies, 3,248 cached facts**; no row of the old cache is
  absent from the new (0 of 2,446,742).
- The 150-day bar is the filing calendar's (two consecutive periodic filings of a large
  accelerated filer are at most about 142 days apart), the same arithmetic as the 2026-11-02 and
  2026-11-18 entries.

**Expected effect:** from the 2026-11-19 run (the rebuilt cache was installed this afternoon,
rule 11): the health note's "no 10-K or 10-Q in the SEC cache filed in the last 165 days" reads
**1**, from 20; the filing check compares up to 19 more companies per field (total assets and
equity 19; revenue, net income, operating cash flow 14; capex 9), with the counts over 10%
unchanged except capex, 45 to 46; those companies' Data Provenance panels show the check, and
some gain the "a period behind the filings" note the cache could not support before. No composite
or rank moves. Still gapped and named weekly in the refresh log: Citigroup, FirstEnergy (one
filing), Cardinal Health, Clorox - none explained.

**Not changed:** the pre-registered 2026-12-15 rule for promoting the filing check
(`research/2026-10-14-yahoo-vs-sec.md` section 7 notes the step in its denominators); whether
scoring may read a filing (0.14 - it may not).

**Validated by:** `tests/test_sec_fundamentals.py` (eleven new cases: the gap rule on six filing
calendars; a combined filing read from whichever co-registrant holds it, under the parent's
ticker, never the co-registrant's other filings; a filing the listed company does not lead is not
followed; a company filing alone is left and named; a company with no gap costs one request; a
failed follow-up keeps the company's own facts). A live refresh of all 503 companies, compared row
for row with the cache it replaced. `scripts/rehearse_publish.py` on the rebuilt cache.

**Applied by:** 13:00 session, 2026-11-18.
**Rollback:** `good/2026-11-18` (the tag before this change); the cache it replaced is
`logs/facts_before_1118_1300.parquet`, and any refresh with the old code rebuilds the old content.

## 2026-11-19 - Universe: the market-cap floor is 0, as decided on 2026-11-03 - and the $2B it replaces had never excluded a stock

**Area:** `config.yaml` `universe:` (`min_market_cap`, `index`), `factor_engine.apply_universe_filters`,
`universe.py`. Phase 1 of `plan/universe-expansion.md`, the `config.yaml` bullet. **No score,
weight, metric, rank or published sentence changed.**

**Changed:**

- `universe.min_market_cap`: **2e9 -> 0**. This is pre-registration 3's resolution, adopted by the
  2026-11-03 13:00 session and pinned in the plan since: one rule for every S&P index band, the
  index committee's rules govern membership, and a member is not dropped for shrinking.
- `apply_universe_filters` now applies a positive floor to the frame it is actually handed - from
  `marketCap` where a caller has it, otherwise from the engine's own `size_log_mcap`
  (`-ln(market cap)`) - and **raises** if a floor is set and neither is present. Unknown market
  caps are kept, as before.
- `universe.index` is read: `universe.from_config` resolves it to a definition in `universe.py`
  (`UNIVERSES`; one entry, the S&P 500), `universe.CURRENT` is the configured one, the run resolves
  its own config's before fetching, and `schemas.RunConfig` validates it. A name with no
  definition stops the run.

**Evidence (a documented failure, measured;
`research/measurements/2026-11-19-market-cap-floor-never-fires.py`):**

- *The floor could not fire.* `apply_universe_filters` ran only "if `marketCap` in df.columns".
  Both callers - `run_screener.py` and `backtest_v2.rank_month` - pass the frame `compute_metrics`
  returns, which has `size_log_mcap` and no `marketCap` (the raw fetch has it; the metrics frame
  does not). On the 2026-11-19 run the shipped filter returns **502 of 502 rows at a floor of $2
  billion, $1 trillion and $1 quadrillion**. `config.yaml` has said `# $2B minimum` since
  February, the Blueprint says the line "eliminates micro-cap illiquidity", and
  `tests/test_edge_cases.py::TestUniverseFilters` passed throughout because it builds a frame by
  hand with the column production never has.
- *So the change to 0 moves nothing, by construction, not only by today's data.* The 2026-11-03
  review measured 0 of 503 members under $2B (smallest $6.050B; **$6.336B today**, still MOS) and
  called the change byte-identical *today*. It is stronger than that: the old setting was a no-op
  at every market cap, in the live run and in the research engine's 176 historical months alike.
- *The index key was read by nothing.* Its comment offered `'R1000'` and `'R2000'`; either ran
  the S&P 500 without a word.
- *Why 0 is the right value* is the 2026-11-03 decision, not re-argued here:
  `research/2026-11-02-universe-expansion-phase0.md` sections 7 and 9.3 (S&P admits to the
  SmallCap 600 from $1.2B and does not remove a member for shrinking; a fixed dollar line would
  silently drop the bottom of the S&P 600). The S&P methodology was read for that note, not
  re-read today.
- *Why fix a filter that is set to 0:* phase 4's universe is **defined** by a floor (the NYSE
  20th-percentile market cap, pre-registration 2). Wired as it was, that floor would have admitted
  every listed microcap and reported nothing.

**Backtest observation (not decision-grade, rule 5; a description of the engine's data, not of
returns):** had the $2B floor worked, it would have removed **672 of 65,495** name-months from
the research engine's 2012-2026 history (1.03%) - and **about 655 of those are not small
companies but wrong market caps** in the point-in-time record (price x filed shares): Berkshire
Hathaway reads under $2B in **176 of 176 months**, Simon Property under $100M in 163, both Fox
lines in 90, Baker Hughes in 67, Stryker in 34; 16 tickers in all under $100M. Only about 17
name-months are real fallen members (First Solar 2012, AMD, Super Micro, NetApp). That defect
reaches the engine's Size and every market-cap-based ratio for those names and is **not fixed
here** - it is a data fix that reruns everything, recorded in `plan/backtest-v2.md`. It is also
the 2026-11-03 resolution's last sentence demonstrated: "the guard against an absurd market cap
belongs in `check_run_health.py`, not in a filter that silently drops index members" - a working
floor would have deleted Berkshire from the backtest on a units error.

**Expected effect:** none on any published number. `kpis.methodology_version` changes on the
2026-11-20 run, because `config.yaml`'s parsed contents changed (`RunContext.config_hash`). **One
consequence to know:** the bot-input gate's rank-continuity override arms when that hash changes
and a changelog entry is dated on or after the published run's day - so for that one run a rank
discontinuity would be read as explained by this entry, though this change cannot cause one. If
the 2026-11-20 health line shows the override *used*, treat the discontinuity as unexplained.

**Validated by:** `tests/test_universe_config_block.py` (19 tests; the floor is exercised on
`compute_metrics`'s own output, and 4 of them fail against the filter as it was);
`tests/test_universe_definition.py`, `tests/test_size_bands.py` and
`tests/test_universe_expansion_preregistration.py` unchanged and passing. The research engine's 32
rows were rerun because three `RESULT_PATHS` files changed; see the session's log entry for the
comparison. `scripts/rehearse_publish.py`: see the log entry.

**Applied by:** 06:00 session, 2026-11-19.
**Rollback:** `good/2026-11-18` (the tag before this change). Reverting restores a `2e9` that
does nothing.

## 2026-11-19 (late) - A category a stock cannot be scored on counts at 50, the sector median, instead of sharing its weight out

**Area:** composite construction (`factor_engine.compute_composite`, `compute_factor_contributions`,
`run_weight_sensitivity`, all through the new `category_terms`); `calc_trace.composite_trace`; the
drilldown's points display; the methodology page's Step 5.

**Changed:** When a stock has no score for a category whose weight is positive, that category now
counts at `MISSING_CATEGORY_SCORE = 50` at its full weight. Before, its weight was shared across the
stock's other categories - algebraically, the missing category was filled with the stock's own
average of the rest. Unchanged: the within-category rule (a missing *metric's* weight is shared
across its category), universe-wide auto-disable (a category switched off for everyone still has its
weight redistributed), the coverage filter and the coverage discount.

**Evidence:** `research/2026-11-19-missing-category-at-neutral.md`.
- A documented failure: on 2026-11-19 SanDisk's price history alone failed to download; with
  Momentum (75.5 the day before) and Risk (1.03) filled at its own ~79 it went from 7th (71.02) to
  **1st (79.09)** on the live page and in `signals.json`. This refutes the 2026-09 entry's claim that
  the renormalisation is "neutral by construction".
- Chen & McCoy (arXiv 2207.13071, v6 2024): simple cross-sectional-mean imputation performs well
  against EM for return predictors, because cross-sectional correlations among predictors are
  small. This screener's categories are built to be weakly related (6.1 effective dimensions of 8;
  pairwise -0.45 to +0.31), so a stock's other categories are a poor stand-in for a missing one.
- Bryzgalova, Lerner, Lettau & Pelger ("Missing Financial Data", SSRN 4106794, 2022; read via a
  secondary summary): missingness is not at random, so no simple rule is unbiased - stated in the
  note as the condition that would make this rule wrong.
- Practice: a missing exposure in a z-scored model is conventionally z = 0, the cross-sectional
  mean; 50 is the equivalent on this 0-100 scale. Not sourced to a named vendor document.
- Rule 4/5: no IC or backtest figure is used.

**Expected effect:** Measured on the 2026-11-19 payload, 6 of 499 composites move and the other 493
are identical to the cent: SNDK 79.09 -> 72.36 (1 -> 3), DPZ 56.37 -> 56.05, BRK-B 52.81 -> 52.67,
FDXF 46.68 -> 47.25, ERIE 41.68 -> 43.34, HONA 39.89 -> 42.29. A strong stock no longer gains from a
gap and a weak one no longer loses from one. `kpis.methodology_version` (a hash of the parsed config)
does **not** change, so the bot-input gate's continuity override is not armed - and need not be:
moving six stocks cannot breach its thresholds.

**Validated by:** `tests/test_missing_category_neutral.py`; `calc_trace` reproduces every published
composite under the new rule (the build refuses otherwise); the existing reproducibility suites;
`scripts/rehearse_publish.py` on the 2026-11-19 run. The research engine's ledger was rerun because
`factor_engine.py` changed (*Backtest observation, not decision-grade*: see the commit).

**Applied by:** owner-run session, on the owner's delegation ("do whatever you think is best!")
of the five proposals in `research/2026-11-19-fresh-eyes-review.md`.

**Rollback:** `good/2026-11-19-owner-review`.

## 2026-11-19 (late) - The EPS-mismatch flag compares GAAP and adjusted EPS for the same four quarters

**Area:** data-quality flag `_eps_basis_mismatch` (display only: the stock sheet's confidence caveat,
the Diagnostics "EPS flags" count, the Excel DataValidation sheet). **No score, weight or rank uses it.**

**Changed:** from Yahoo's `forwardEps / trailingEps` outside [0.3, 2.0] to GAAP trailing EPS against
the consensus basis's own last four quarters (`_feg_b12`, the denominator Forward EPS Growth already
uses): flagged when they have opposite signs or the larger is more than 1.5x the smaller
(`factor_engine.EPS_BASIS_BAND`), both above $0.10. The old test remains only where `_feg_b12` is
missing (3 of 499 stocks on 11-19).

**Evidence:** a documented failure. `forwardEps` is next fiscal year's consensus, so the old ratio
measured expected growth, not a difference in basis - while the sheet printed "Its reported and
normalised EPS disagree" on every flagged stock. On the 2026-11-19 run it flagged SNDK (GAAP 125.12,
adjusted 118.37), MU (74.33 vs 75.51) and AVGO (7.83 vs 9.76) and did not flag WDC (28.43 vs 13.05)
or CINF (17.04 vs 9.76), the methodology page's own example of the two bases diverging. The 1.5x band
is a judgement ("differ by more than half"), stated as such; the old 2.0/0.3 band had no source either.

**Expected effect:** on the 2026-11-19 run, 93 flagged -> 104; 72 in both. Display only.

**Validated by:** measured offline on the run's own fetch; the suite.

**Applied by:** owner-run session, 2026-11-19 (late). **Rollback:** `good/2026-11-19-owner-review`.

## 2026-11-19 (night) - Sustainable growth's ROE needs positive equity now and a year earlier; no fallback to ending equity

**Area:** metric definition, `sustainable_growth` (Growth, weight 15 of the category).

**Changed:** ROE inside sustainable growth was net income over average equity, but fell back to
*ending* equity when the year-earlier equity was missing or not positive. It now has no figure in
those cases, exactly as the bank ROE (`roe`) has had since 2026-10-20; within Growth the metric's
weight is shared across the category's other metrics, as for any missing metric.

**Evidence:** a published claim the code did not make true. `claims.py` `overview.bank_roe_roa`
says bank ROE has "none [fallback] to an ending balance" and is "the same ROE as the one inside
sustainable_growth"; the lineage row says "ROE uses average equity". On the 2026-11-19 run five
stocks took the fallback: **STX** (year-earlier equity -$63M; sustainable growth at the 100% clamp;
rank 45), **MTD** (-$249M; at the clamp; rank 214), **BA** (-$8.25bn, now +$6.5bn; 29%), and BRK-B
and NFLX (year-earlier balance missing from the source; 10% and 50%). A return on equity across a
sign change is not a growth rate, and a ratio on one balance is not the average the page states.
Found by the fresh-eyes review's number trace (`research/2026-11-19-fresh-eyes-review.md` 6b).

**Expected effect:** those five lose the metric; their Growth score is rebuilt from the other
weighted Growth metrics. STX and MTD lose a spurious 100th-percentile reading. No other stock moves
except through sector percentiles of `sustainable_growth` (four fewer values in their sectors).

**Validated by:** `tests/test_bank_roe_roa.py::test_sustainable_growth_has_no_ending_equity_fallback`;
the suite; the research ledger rerun (*Backtest observation, not decision-grade*: see the commit).

**Applied by:** owner-run session, 2026-11-19 (night). **Rollback:** `good/2026-11-19-owner-review-2`.

## 2026-11-24 - Residual momentum replaces Jensen's alpha in Momentum (weight 25 unchanged)

**Area:** metric definition, Momentum category (`jensens_alpha` -> `residual_momentum`, 25 of the
category's 100; 3.25 of the composite at Momentum's 13%).

**Changed:** the third Momentum metric was `jensens_alpha` = 12-month return - [rf + beta x (S&P 500
12-month total return - rf)], unskipped, on the same 12 months as its own beta. It is now **residual
momentum** (Blitz, Huij & Martens 2011, CAPM version): 36 monthly returns, each month ending on the
run's own date, regressed (with an intercept) on the S&P 500 total-return index's (`^SP500TR`); the
residuals of the 11 months from 12 months ago to 1 month ago are summed and divided by their standard
deviation. The latest month is skipped (it enters only the fit, as in the paper: fit t-36..t-1, signal
t-12..t-2, manuscript p. 11); the fitted intercept is left out (p. 12). Higher is better; sector
percentile like every metric. Supporting changes, none of them a second methodology change:
- the fetch's one price-history request is `period="37mo"` (was `13mo`) - **the same request**, and
  every other price input (volatility, beta's daily returns, max drawdown, dollar volume, the 12-1 and
  6-1 prices, the trend context) is computed on the last 13 months of it (`factor_engine.risk_window`,
  backtest v2's own window rule), so no Risk or other Momentum input changed window; the split-integrity
  check runs over the whole 37 months the new metric reads;
- `fetch_market_closes` asks for 4 years of `^SP500TR` (was 3); the momentum panic rule reads its last
  24 months and 126 days only (`tests/test_residual_momentum.py` asserts the state is identical);
- a stock without a close within 10 days of each of the 37 monthly anchors (a listing under three
  years) has no value; its 25 points are shared by the other two Momentum metrics - the existing
  within-category rule (row 0.8m: only a missing *category* counts at 50);
- the risk-free rate is left out: held constant, it moves only the intercept and cannot change a
  residual (tested). The paper subtracts each month's T-bill; the difference is small and stated on
  the row.
- backtest v2 builds the same input through the same function (`residual_momentum_fields`,
  `pit_record.FIELD_CLASSES["price_history"]`), and its months were rebuilt.

**Evidence:** `research/2026-11-20-jensens-alpha-in-momentum.md` (written by the 2026-11-20 13:00
session; decided ACCEPTED by a different session on 2026-11-21, section 9, which re-read the tables).
- *What it replaces has no source and duplicates another metric.* As built, Jensen's alpha ranked
  stocks 0.97-0.98 like the plain 12-month return (177 month-ends 2012-2026; 0.981 on one day), so
  about 65 of Momentum's 100 points ranked one 12-month price move; it carried the latest month every
  other Momentum metric skips; and its `- beta x (m - rf)` term rewarded low beta inside Momentum in
  rising markets on top of Risk's beta, flipping sign in falling ones. No source the note found ranks
  stocks on a same-window, unskipped CAPM alpha (Jensen 1968 built it to judge managers).
- *What replaces it is the construction the literature tests.* Blitz, D., Huij, J. & Martens, M.
  (2011), "Residual momentum", *Journal of Empirical Finance* 18(3), 506-521,
  doi:10.1016/j.jempfin.2011.01.003 (accepted manuscript read, tables re-checked by the deciding
  session): CRSP 1926-2009, one-month holding, total-return momentum 10.26% a year at 22.70% volatility
  (Sharpe 0.45) against residual momentum 11.20% at 12.49% (Sharpe 0.90), Table 2; **in the largest
  10% of stocks by market value** 8.87% / 24.55% (0.36, t 2.75) against 9.18% / 15.27% (0.60, t 5.32),
  Table 8. Gutierrez & Pirinsky (2007), *Journal of Financial Markets* 10(1), 48-75: a CAPM
  (single-index) residual, one month skipped, earns about as much as relative-return momentum over a
  year and does not reverse afterwards. **The case is a similar mean at about half the volatility, not
  a higher return** - and that evidence is long-short decile spreads; this screener is long-only, and
  momentum's crash risk sits mostly in the losers leg it does not hold (Han, Zhou & Zhu, as in
  `research/2026-10-22-stop-loss-on-the-bots-rule.md`). **Do not read the Sharpe ratios above as what
  a reader of this screener should expect.**
- *Practice.* MSCI and S&P momentum indexes skip the latest month and divide by volatility; AQR uses
  plain 12-1 and argues "simplest is best"; Robeco (Blitz et al.'s employer) applies a residualised
  momentum in all its quantitative stock-selection models (note section 4). Every provider skips the
  month; none ranks on a CAPM alpha.
- *Why C, not dropping the metric (D) or only skipping the month (B):* note section 9.3. D moves 25
  category points onto two metrics already 0.87-0.92 alike, and is a weight change; B keeps a 0.94-0.97
  copy of 12-1 and the same-window intercept the paper excludes on purpose. C moves no weight.
- *CAPM, not Fama-French three factors:* a stated simplification (Gutierrez & Pirinsky report
  qualitatively similar results for alternative expected-return models), keeping a third-party factor
  file out of the scoring path and leaving one regression a student can follow.

**Expected effect** (measured on a full run under the new metric, 06:18, against the 02:00 page; both
read the 2026-11-23 close, so the difference is the change plus a few hours of estimate and quote
drift - `research/measurements/2026-11-24-residual-momentum-effect.py` and `.json`): rank Spearman
**0.996** over 499 names; Momentum score Spearman 0.970; median rank move 6 places, 90th percentile 22,
largest 44 (LULU 297 -> 253, PCG 417 -> 374, WMT 296 -> 338, COST 239 -> 280). Top 25: **3 in** (ADBE,
IT, NWSA), **3 out** (ALL, DLTR, EVRG); 0 of the published top 25 below #40; top five the same names
(MU and SNDK swap 4th and 5th). Residual momentum's raw value correlates 0.79 with `return_12_1`
(Spearman, this run; the note measured 0.77 median over 155 month-ends) - a related but distinct
signal, where Jensen's alpha was 0.87. **Coverage 491 of 499.** No value for **seven listings under
three years** - FDXF, GEV, HONA, Q, RDDT, **SNDK** (#5) and SOLV, the note's list less VYLR (unscored
today) - and **FLEX**, withheld by the split-integrity check: Yahoo records its January 2024 Nextracker
spin-off as a 1.327 "split", which arms the check over the 37-month window, and a one-day move of the
same size on 2026-05-06 trips it. Withholding is that guard's designed outcome (settled row 1.5); FLEX
keeps its other Momentum metrics. `check_run_health`: HEALTH: PASS (rank continuity 0.996, 3 new in
the top 25).

**Validated by:** `tests/test_residual_momentum.py` (17: the arithmetic against an independent fit,
the skip, the risk-free invariance, the 13-month Risk window, one history request, the panic rule
unmoved, a short listing and a mixed price scale give no value, compute_metrics publishes the terms
the row divides, backtest v2 builds the same input); `tests/test_metric_lineage.py` (the row's
equation `{rm_sum} ÷ {rm_sd}` reproduces the scored value for every stock that has one);
`tests/test_context_layer_claims.py` (the reversal note's sentence, claim `context.momentum_skip`);
the full suite against the regenerated page; the published-claims gate. **Backtest observation, not
decision-grade (rule 5):** backtest v2's 176 months rebuilt with the new metric (base run
`d687fd4972dd`, commit `2d67ed7`) and all 32 research-engine rows rerun: the current weighting's
IC is -0.0023 pooled (95% interval -0.018 to +0.014; was -0.0013 on the previous build), 0 of 27
alternatives better or worse, and the positive control still sees its signal (t 5.74). The daily
prices begin 2010-11, so the months before about 2013-12 carry no residual momentum (shared within
Momentum, as live); the rebuild also took today's run for the static fields. Nothing here decides
anything before 2027-02-11 - the change rests on the Evidence above.

**Applied by:** morning session (manual), 2026-11-24 06:00, building a proposal ACCEPTED by the
2026-11-21 06:00 session. **Rollback:** `good/2026-11-23-owner-phone-rows`.

**Checked on the first data-loop run (2026-11-25, synthesis session; no change made).** The 02:00
run of 2026-11-25 published it: HEALTH: PASS, rank continuity 0.998 against the 11-24 06:00 page,
coverage **491 of 499** as expected. Fit with the other seven categories, measured on the same closing
session before and after (`research/measurements/2026-11-25-momentum-fit.py` / `.json`; note section 10):
Momentum's correlation fell in absolute value against six of the seven other category scores (largest:
growth~momentum +0.138 -> +0.082, valuation~momentum -0.095 -> -0.045, momentum~size -0.154 -> -0.108);
the budgeted revisions~momentum pair +0.209 -> +0.188 (bar 0.35); **the ranking's lean on growth
+0.026 -> +0.006 from this change alone** - a methodology step in the brief's growth-lean series, not
drift (recorded in `research/2026-11-02-growth-exposure-drift.md`). **Correction:** "where Jensen's alpha
was 0.87" above has no measurement behind it in the committed `.json`; on the last page scored with it
(`0679feb`) Jensen's alpha correlates **0.910** with `return_12_1`. The note's predicted low-beta effect
could not be observed: over this window Jensen's alpha's rank correlation with beta was already +0.009.

## 2026-11-24 (13:00) - Our own implied volatilities, recorded beside the source field (context only; not yet the published construction)

**Area:** the options panel's implied volatilities (context layer, settled row "ctx" - never scored,
no weight, no rank moves).

**Changed:** the build ADOPTED on 2026-11-04 (`research/2026-11-03-open-source-quant-stack.md`
section 1d), in its build order:
- `implied_vol.py` inverts each option's own bid/ask mid (the existing `MAX_REL_SPREAD` bar) with
  QuantLib's American finite-difference solver, a discrete dividend schedule and FRED's
  constant-maturity Treasury curve (1/3/6/12 months, continuously compounded, linear in time to the
  expiry). One inversion feeds the at-the-money call and put and both skew legs.
- The dividend schedule needs no request per stock: the core fetch now keeps `exDividendDate` and
  `lastDividendValue` from the `.info` it already pulls. The rule: the annual rate (`dividendRate`, else
  `trailingAnnualDividendRate`) in equal instalments, payments a year from rate / last payment rounded
  to 1, 2, 4 or 12 (quarterly without one), the first on the ex-date and the rest one interval apart.
  This differs from the measurement's rule (it placed them from the dividend history, a request per
  stock); a payer whose ex-date the fetch did not carry is "unknown" and keeps the source field.
- Every reading carries both constructions where it can (`_ctx_opt_own_*`, `_ctx_opt_src_*`), so the
  paired record the decision asked for accrues in `data/context_log/` from the first refresh. The main
  `_ctx_opt_iv`/`_ctx_opt_skew` columns hold `PUBLISHED_IV_CONSTRUCTION`'s figures, falling back
  (stamped) to the other where the published one has none.
- The generator gains the matching guard: a figure whose stamp is not the published construction is
  withheld and says so, by the predicate `context_eval.iv_is_the_published_construction` uses. The panel
  now says whose volatilities it shows - today "the data source's own figures; it does not publish how
  it computes them" (claim `context.iv_construction`).
- QuantLib 1.44 pinned in `requirements.txt`; where it cannot be imported, every reading keeps the
  source field.

**Not changed yet: `PUBLISHED_IV_CONSTRUCTION` stays `source`.** The decision named one cost it could
not size - coverage, since ours needs a mid that stands up - and asked for it to be measured "on the
whole universe from one 20:00 refresh before the switch". Tonight's refresh reads a run fetched before
the ex-dividend fields existed, so the first refresh that can price every payer is 2026-11-25's; the
switch is queued for 2026-11-26 (`scripts/write_brief.py` COMING_UP).

**Evidence:** the decision's own (section 1d: a disjoint replication above its 1-point bar, 19 of 19
contracts reproduced by an independent CRR tree including 9 with a dividend, and Xing, Zhang & Zhao
(2010) Table 1 putting a negative SKEW at about one stock in sixteen against the source field's ~half).
Today, through the production path on 51 stocks (every 10th by ticker, mid-session 2026-11-24, about
14:30 ET; `research/measurements/2026-11-24-own-iv-coverage.py`, dividend fields read from `.info` for
the measurement only): ours priced the at-the-money IV for **45 of the 47** stocks the source did and
the skew for **40 of its 45**; ours minus the source at the money, median **-1.48** volatility points
(median |difference| 1.55); on the skew median **+1.86**. The skew is negative for **2 of 40** of ours
(5%) against **10 of 45** of the source's (22%) - ours sits where the paper's distribution does.

**Validated by:** `tests/test_implied_vol.py` (34 cases: the round trip with and without a dividend, agreement
with the measurement's independent tree, the dividend rule and its "unknown", the curve and its
staleness bound, both option paths, the fallback stamp, and the page showing only what the record
counts); the options test modules unchanged; gate 5's rehearsal (the regenerated page passes its tests
and the claims gate).

**Applied by:** 13:00 session, 2026-11-24. **Rollback:** `good/2026-11-24`.

## 2026-11-26 - The options panel publishes our own implied volatilities (`PUBLISHED_IV_CONSTRUCTION` = `own_mid`; context only)

**Area:** the options panel's at-the-money implied volatility and put skew (context layer, settled
row "ctx" - never scored, no weight, no rank moves).

**Changed:** `context_signals.PUBLISHED_IV_CONSTRUCTION` flipped from `source` to `own_mid` - step 4
of the build order the 2026-11-04 decision ADOPTED (`research/2026-11-03-open-source-quant-stack.md`
section 1d), after the whole-universe coverage count it asked for. Three things in the same commit:
- **Cached readings are re-selected** (`context_signals.in_published_construction`, called by
  `options_cache.reading_for`): a reading the 20:00 refresh cached under the old constant has its main
  columns rebuilt from its own paired `_ctx_opt_own_*` columns and stamped `own_mid`, nothing
  recomputed. Without it, the 2026-11-27 page would have withheld every stock's volatility - the
  newest cache was taken under `source`, and Thanksgiving means no refresh can replace it before the
  02:00 run. Simulated on the real cache for 2026-11-27: 486 readable, 429 re-stamped `own_mid`, the
  ATM IV shown for **418** and the skew for **327**, withheld for **57**.
- **A withheld reading says why**: under `own_mid` the panel says ours could not be worked out for it
  (for example, a bid and ask missing or too far apart) and that the source's figures, whose method
  is unpublished, are not shown in their place. The payload's `oniv` now carries the published
  construction instead of `true`.
- **A reading with our ATM figure and no skew says so** ("its two options could not both be worked out
  from a usable bid-ask midpoint") rather than leaving the row silently missing. Claim
  `context.iv_construction` extended; set in the browser by
  `tests/test_context_layer_claims.py::test_the_panel_names_our_construction_and_says_why_a_figure_is_missing`.

**Evidence:** the decision's own (section 1d; summarised in the 2026-11-24 (13:00) entry above) - ours is
specified end to end and reproduced against independently written code, the source's field is
documented nowhere and eight attempts could not rebuild it, and this project's standing rule is that
every number on the page is checkable from the page (`CLAUDE.md` row 0.8).
**The coverage count** (`research/measurements/2026-11-26-own-iv-coverage-universe.py`, the 2026-11-25
20:00 refresh, 499 readings, the first refresh to read a run carrying the dividend fields - 402 of 402
payers dated): ours **418 of the 486** ATM IVs the source gave (86%), **327 of its 483** skews (68%).
**Every one of the 68 ATM IVs ours lacks is a `partial` reading with no expected move** - no usable
at-the-money mid, so the source's figure there came from a contract whose quote did not stand up. Of the
156 skews ours lacks, **128** have our ATM call, so the gap is the out-of-the-money put's mid; those
stocks are calmer (source ATM IV median 0.361 against 0.418 kept), where a 5%-out put is cheapest and its
relative spread widest. **Reported, not tuned away:** `MAX_REL_SPREAD` and the IV bounds unchanged
(`CLAUDE.md` 0.11). Ours minus the source at the money: median **-2.78** points (p10 -5.86); on the skew
**+2.03**, the sign disagreeing on 115 of 327. Skew negative for **13.8%** of ours against **35.0%** of
the source's; Xing, Zhang & Zhao (2010) Table 1, about one in sixteen (6%) - ours is the nearer.

**Expected effect:** on the page, 418 stocks show our ATM volatility (typically ~3 points lower than
before) and 327 our skew; 57 show neither and say why; 91 show our volatility without a skew and say
why. No score, rank, weight or `dashboard_data.js` byte moves (context payload only), so no exposure
shift to record. **The evidence record:** `context_eval` now counts only `own_mid` readings for the
ATM IV and the skew; the source series is excluded, never spliced. Measured through the function, that
costs what the decision said it would - the IV/skew record restarts with the 2026-11-27 log; their
first one-month reading moves from about 2026-12-04 to about **2026-12-28** (brief's "Coming up"). The
expected move does not depend on an inversion and is unaffected.

**Validated by:** `tests/test_implied_vol.py` (+4: re-selection, a dropped source skew, a reading with
none of ours staying withheld, the cache serving the published construction); fixtures in
`tests/test_context_layer.py`, `tests/test_context_layer_claims.py` and
`tests/test_option_implied_claims.py` stamped as published (they test anchors and legs, and the
`source` rule is still tested under a monkeypatched constant); the browser test above; gate 5's
rehearsal.

**Applied by:** 06:00 session, 2026-11-26. **Rollback:** set the constant back to `source` - cached
readings re-select the source's ATM figure, and no skew (its legs are not kept in the pair).

**First one-month reading (read 2026-12-31 06:00, three days after the brief listed it; `context_eval`
on 53 logs, our construction only).** The first window closed with the 12-29 log: the 2026-11-27 readings
against the total return to 12-29 give ATM IV **IC +0.334 (n 391)** and put skew **IC +0.320 (n 218)**;
the 12-01 start (to 12-31) gives +0.181 (347) and +0.189 (210). **One effective observation each, of 8**
- no t-statistic is computed below 3, and these two daily ICs are one overlapping window, not two. The
skew's sign is the opposite of Xing, Zhang & Zhao's (steeper skew, *worse* returns); one month cannot say
anything about that, and the record goes on. Nothing moves: context only (settled row "ctx").
**Coverage re-run** (`research/measurements/2026-11-26-own-iv-coverage-universe.py` on the 12-30 20:00
refresh, 454 readings against 486 then): ours gives **386** ATM IVs (85% of the source's 454; was 418 of
486, 86%) and **289** skews (65% of its 448; was 327 of 483, 68%) - about the same share. Every ATM IV ours
lacks is again one with no usable at-the-money mid (34 with neither leg, 21 call only, 13 put only); 113 of
the 159 skews ours lacks have our ATM call, so the OTM put is the gap, as before. One thing moved: the skew
is negative for **32.9%** of ours (13.8% on 11-25) and 62.1% of the source's (35.0%) - a market-wide
change in the put side between the two dates, read here and not interpreted. `MAX_REL_SPREAD` and the IV
bounds unchanged.

## 2026-12-10 - Revenue is read from the companies' SEC filings when Yahoo serves none (one switch, every stock)
**Area:** input definition / data source (revenue: `revenue_growth`, `revenue_cagr_3yr`, `ev_sales`,
`beneish_m_score`; Piotroski's gross-margin and asset-turnover signals; the weight-0
`operating_leverage` and `operating_margin`)

**Changed:** after the fetch and before `compute_metrics`, `filed_revenue.wire` reads the run's own
records. When Yahoo serves no "Total Revenue" for **more than half** the universe (the health check's
own "most of the universe" line), **every** stock's nine revenue fields and Beneish's two are read
from its own 10-K and 10-Q filings (`data/sec/pit/facts.parquet`, the cache production already reads
for ROE history), by the rule `research/2026-12-08-revenue-from-the-filings.md` measured. A stock whose
filed fiscal-year revenue is below its own fiscal-year gross profit, operating income or net income
(the fragment guard, section 9.3, run once and not re-tuned) or that has no filing has **all** its
revenue fields left empty. When Yahoo serves revenue, nothing changes: no stock's revenue is read from
the filings. No weight, formula or category changed.

The run records the state in `meta.json` (`factor_engine_stats.filed_revenue`), the page publishes it
as `kpis.revenue_source`, and the **methodology version moves while the switch is on**
(`filed_revenue.versioned`, folded into `kpis.methodology_version`; the scored-table cache key moves
with it). `00_raw_fetch.parquet` stays exactly as Yahoo served it, since `kpis.raw_sha256` names it;
the filed figures go to the run's own `00_filed_revenue.parquet`, which the page reads its revenue
inputs from. The page names the filings on every revenue row, in Data provenance and in the footer,
and says why a stock's revenue is empty (claims `drilldown.filed_revenue`, `..._guarded`).

**Evidence:** a documented failure - since 2026-12-08 Yahoo's statements carry no Total Revenue for
any stock, four weighted metrics (about 9 of 100 composite points) were empty for every stock and the
health check refused every run since (12-08 02:00 and 18:00, 12-09 02:00 and 18:00, 12-10 02:00; a
12-09 09:21 catch-up exited mid-fetch); the site has shown the 2026-12-07 page since. And measured results against criteria
committed before each ran, by three different sessions (note sections 3, 9.2, 9.5): on the 12-07 run
filed revenue moves the ranking less than an ordinary day (Spearman 0.9988, 2 new top-25, median
move 2, worst sector 4 - with the guard) where publishing without revenue moves it about six times as
much; the guard catches the three known fragments (CPT, MTB, HBAN) with no false alarm; and on the
outage run of 12-09 the bot's continuity gate against the live page passes (Spearman 0.990, 4 new
top-25, 0 below #40). Documented practice: the companies' filed statements are the primary source
every data vendor restates (`research/2026-10-14-yahoo-vs-sec.md`). No return, IC or backtest
figure is used.

**Expected effect:** while the outage lasts, the run publishes again. Revenue coverage on today's
throwaway run (below): 481 of 503 stocks filled; CPT, HBAN, IBKR (a net-of-interest line) and MTB left
empty by the guard, RKT and SN by having no filing. Where a company's filed line is consistently wider
or narrower than Yahoo's (about 33 stocks, note section 4b), the growth rates are unaffected and
EV/sales reads 12-30% cheaper or dearer - bounded by EV/sales' 2.2 points (note section 9.4).
**Known residual:** the guard cannot see a fragment three fiscal years back (Fifth Third, 0.073 of
Yahoo's figure), so FITB's 3-year revenue growth would be computed on it; the first session to read a
published switched run checks that row by hand.

**Factor exposures** (`scripts/exposure_shift.py`, composite against each category, Spearman). Against
this morning's refused run (the same Dec 9 session, scored with no revenue): growth **+0.102 ->
+0.001**, quality +0.623 -> +0.599, momentum +0.369 -> +0.392, every other category within 0.02; pairs
growth~investment -0.284 -> -0.439, growth~size -0.234 -> -0.296. Against the live page (Yahoo's
revenue, the Dec 4 session - so it mixes three sessions of prices): growth -0.013 -> +0.001, momentum
-0.030, investment -0.021, every other within 0.015. Read together: filed revenue puts the ranking's
lean on growth back where Yahoo's revenue had it; publishing without revenue would have stepped it
+0.10, which the brief's daily lean series would later read as drift.

**Validated by:** a throwaway full run under the change (`python run_screener.py --fresh`, 06:09-06:31,
run `b05e08decaaa`, artifacts restored and the run deleted): the switch fired (503/503 without Yahoo
revenue), `[CALC] Reproduced 3979 category scores and 498 composites`, and **`check_run_health.py`:
HEALTH: PASS** - no metric changed availability against 12-07, rank continuity against the live page
Spearman 0.990 with 2 new top-25 and 0 below #40, 498 ranked. `scripts/rehearse_publish.py` on that run
with the final code: page tests and `check_published_claims` PASS. On the page at 1440 and 375px:
MSFT's revenue-growth row shows the filed quarters ($92.3B against $77.7B, quarters ended 2026-09-30 and
2025-09-30), "Rebuilt from the inputs above: the same 18.8% that was scored", and the source note;
CPT's row and Data provenance say why its revenue is empty; the footer names SEC filings; no page
errors. `tests/test_filed_revenue_wiring.py` (13, four in the browser), `tests/test_filed_revenue.py`
(11, the reader against `pit_record` on every stock).

**The switch back, bound written now (note section 9.2):** the first run on which Yahoo serves revenue
again is judged by the health check's continuity gate as it stands, and its section 3 C2 parts
against the last switched page (Spearman, new top-25, top-25 below 40, median and p90 move) are
recorded under this entry, read against C2's same-day bounds (0.993, 2, 0, 7, 26) with the caveat that
the two pages are at least a session apart. The methodology version moves back on that run.

**Applied by:** 06:00 session, 2026-12-10 (steps 2 and 3 of note section 9.5). **Rollback:** revert
the commit that wired `filed_revenue.wire` into `run_screener.py`; with Yahoo still out, the run is
then refused as before, which is the safe failure.

**Read back 2026-12-16 (synthesis; no change).** Seven pages published on the switch. Five non-financial
stocks have none of the four revenue metrics (APA, CPT, DTE, VMRK, XEL) and two lack the twelve-month
figure (LHX, XOM); their weights are shared within each category, as for any missing metric. That rule
was tested where the switch leans on it and **kept**: its premise holds for EV/sales (+0.57 against the
rest of Valuation) and revenue growth (+0.50), not for Beneish (-0.05; filling it at 50 instead would
move no composite more than 0.77 points), and documented practice shares a missing secondary variable
(Barra USE4 notes 2011 p. 9; MSCI Quality Indexes Methodology May 2025 Appendix II p. 10). One display
defect it exposed is fixed: the commodity card told APA (#1) and XOM their Valuation read revenue; it
now names only the flows the stock's own score read. `research/2026-12-16-synthesis-filed-revenue-and-the-commodity-card.md`.

**Read back 2026-12-30 (synthesis; no methodology change).** The four changes since 12-16 (the utility
concept, the 10-K dating rule, two predecessor registrants) read together on the first page carrying
all of them: `left_out` 18 -> 13 since 12-25; non-financial stocks without Beneish 10 -> 6, so neither
of the 12-16 reopening conditions for the share rule is met. Found: **CLX's fiscal-2026 10-K (filed
2026-08-07, accession 0000021076-26-000034) is missing from the SEC's own companyfacts record**, so its
filed fiscal year is June 2025 while Yahoo's annual lines are June 2026 - Beneish -2.456 as scored
against -2.424 on one year, 3-year growth a year old; at most 1.35 composite points at #437. A dated
check is proposed in the note (section 6) for a second reader, not built. Fixed (display): a stock with a
filed fiscal year but no twelve months (CLX, FERG, SKYD; and BNY, whose bank profile already empties
EV/sales) now says why its EV/sales and operating margin are empty (`filed_revenue.NO_TWELVE_MONTHS_NOTE`,
claim `drilldown.filed_revenue_guarded`). `research/2026-12-30-synthesis-the-filings-reader-as-it-has-grown.md`.

## 2026-12-27 - The filed-revenue reader reads a utility's total operating revenue (`RegulatedAndUnregulatedOperatingRevenue`)
**Area:** input definition (revenue, while the 2026-12-10 switch is on: `revenue_growth`,
`revenue_cagr_3yr`, `ev_sales`, `beneish_m_score`; Piotroski's gross-margin and asset-turnover
signals; the weight-0 `operating_leverage` and `operating_margin`)

**Changed:** the us-gaap concepts read as a company's revenue (`filed_revenue.REVENUE`, pinned equal
to `pit_record.C["revenue"]`) go from six to seven: `RegulatedAndUnregulatedOperatingRevenue` is
added. The reader's rule is unchanged - the largest of the family for a period. The weekly SEC
download (`sec_fundamentals.FACT_CONCEPTS`) gains the concept so it is fetched at all, and the
filings cross-check (`sec_crosscheck.REVENUE`, a note) compares against the same family (a test pins
both). `filed_revenue.VERSION_TAG` moves `revenue:sec-filings` -> `revenue:sec-filings:2`, so
`kpis.methodology_version` names the change (the ranking moves far less than the bot's continuity
gate allows, so the move only labels it). No weight, formula or category changed.

**Evidence:** `research/2026-12-26-which-concepts-are-revenue.md`. A rule written before the count:
a concept joins only if (R1) the taxonomy defines it as the total - its definition is *"The total
amount of operating revenues recognized during the period"*, with `RegulatedOperatingRevenue` and
`UnregulatedOperatingRevenue` as its children; (R2) both published standardizers read it as a total -
XBRL US / Hoffman's Fundamental Accounting Concepts map (try order 12, mapped to `fac:Revenues`) and
edgartools' `_get_revenue`, which searches it before contract revenue because *"It is a total, so it
goes before contract revenue, which a utility can report as one of its components"*; (R3) current.
It admits this concept and no other. **Second reader (this session, not the note's author):**
re-ran the measurement (identical output, controls exact); re-read the edgartools source and the
element's definition (quotes confirmed); and widened the inventory the note had taken from four SEC
frames to nine more (CY2022, CY2023Q4-CY2026Q3,
`research/measurements/2026-12-27-revenue-concepts-second-reader.py`): no run ticker beyond the
note's eight files the concept, so no stock outside the measurement is changed.

**Expected effect** (measured on run `74f54b93ca8d`, 2026-12-25, note section 4; pre-written criteria
P1-P3 all pass): six stocks change, and every figure they gain equals Yahoo's own pre-outage figure.
DTE and XEL gain revenue (they had none; the page said so). NEE's and SRE's twelve months were read
from a component (6.7% and 7.8% short), so their revenue growth read 9.5% and 9.9% where the
companies' totals grew 1.7% and 1.3%; DUK and AWK move by 1.6% and 0.4%. Ranks: DTE #304 -> #350
(now scored on all four revenue metrics), NEE #446 -> #449, SRE #481 -> #484, XEL #456 -> #455, AWK
#240 -> #238, DUK unchanged; Spearman 0.99988, no top-25 change. Exposure of the composite to Growth
-0.0449 -> -0.0398, every other category within 0.0011. Takes effect when `data/sec/pit/facts.parquet`
is next refreshed (weekly; it was last refreshed 2026-12-18, so the 2026-12-28 run). The backtest's
cached months keep the six-concept reading until a rebuild made for another reason; the research
ledger was rerun on the code (no decision rests on it, rule 5).

**Validated by:** `tests/test_filed_revenue.py` (a utility filing only the total has revenue; the
total outranks a component filed beside it, so growth compares total with total; every reader of
the family reads the same family).

**Applied by:** weekend morning session (manual), deciding the proposal a different session wrote.

**Confirmed on the page (2026-12-29, the first published run under the change, `97954b0` against
`4fdba2e`; `research/measurements/2026-12-29-first-run-under-revenue-reader-changes.py`):** DTE and
XEL have revenue and have left `revenue_source.left_out`; NEE's revenue growth 9.46% -> 1.68%, SRE's
9.94% -> 1.27%, as predicted. Ranks after four sessions of prices: DTE #304 -> #363, XEL #456 ->
#451, NEE #446 -> #450, SRE #481 -> #485, DUK #61 -> #57, AWK #240 -> #238. *Exposure observation
(the two pages read different sessions, so market moves are in it; the change-alone figure above
stands):* composite vs Growth -0.045 -> -0.054, Momentum -0.016, every other category within 0.012.

**Rollback:** revert commit `bdd90a9` and this entry's commit.

## 2026-12-27 (13:00) - The filed-revenue reader's "latest fiscal year" is one a 10-K reported
**Area:** input definition (fiscal-year revenue while the 2026-12-10 switch is on: `revenue_cagr_3yr`,
`beneish_m_score`, Piotroski's gross-margin and asset-turnover signals, the weight-0
`operating_leverage`). One stock today: AMZN.

**Changed:** `filed_revenue.revenue_fields` and `pit_record.statement_fields` (held equal field by
field) date a company's latest fiscal year as the latest end of a 340-380-day net-income or revenue
fact **reported in a 10-K or 10-K/A**; before, a fact from any form counted. Nothing else moves - the
twelve months, the quarters, the concept family and the fragment guard are as they were.
`filed_revenue.VERSION_TAG` -> `revenue:sec-filings:3`. No weight, formula or category changed.

**Evidence:** a demonstrated defect, `research/2026-12-27-the-latest-fiscal-year.md`. Amazon's
10-Q cash-flow statement carries trailing-twelve-month columns, so `NetIncomeLoss` has 12-month facts
ending 2026-03-31, 06-30 and 09-30 from 10-Qs; the reader took 2026-09-30 as Amazon's fiscal year, no
revenue fact of a year ends there, and its fiscal-year revenue, the year before and three years back
were all empty - though each is a 10-K fact (FY2025 $716.9B). A fiscal year is what an annual report
reports: Form 10-K is the annual report, and an XBRL fact's fiscal-period focus is `FY` only in one.
The reader already applied that test to choose *which version* of a fiscal-year fact wins
(`_annual_report`, 2026-10-19, after Comfort Systems' mis-tagged 10-Q); this applies it to choosing
which year is the latest.

**Expected effect** (measured on run `74f54b93ca8d`, 2026-12-25, pre-written criteria C1-C3 all pass,
`research/measurements/2026-12-27-fiscal-year-from-annual-reports.py`): one stock is dated
differently, AMZN (2026-09-30 -> 2025-12-31); no other stock's revenue moves. Its fiscal-year revenue
$716.9B equals Yahoo's own pre-outage figure exactly; it gains 3-year revenue growth (11.7%), Beneish
(-2.59), operating leverage, and Piotroski signals 8 and 9 (F 4 -> 5). Quality 31.0 -> 34.1, Growth
36.2 -> 42.1, composite 34.49 -> 35.96, rank #470 -> #464; 35 other ranks move by at most 6 (the
percentiles around it); Spearman 1.0, no top-25 change. Exposure of the composite to Growth -0.0449 ->
-0.0460, every other category within 0.0003. Takes effect with the next run (the facts it reads are
already cached). The backtest's cached months keep the old dating until a rebuild made for another
reason; the research ledger was rerun on the code (no decision rests on it, rule 5).

**Validated by:** `tests/test_filed_revenue.py::test_a_10q_trailing_twelve_month_column_is_not_a_fiscal_year`
(failed before the fix, in both readers), and AMZN added to the field-by-field sample holding the
two readers equal.

**Applied by:** weekend 13:00 session (manual). A defect fix with a pre-registered check against an
independent source, not a proposal: the rule is the reader's own `_annual_report` test, applied once more.

**Confirmed on the page (2026-12-29, `97954b0`):** AMZN has 3-year revenue growth 11.73%, Beneish
-2.594, operating leverage 1.341 and Piotroski 5 (from 4), as predicted; rank #470 -> #472, with
four sessions of prices in between. Exposure: see the entry above (one observation for both).

**Rollback:** revert this entry's commit and the reader commit before it.

## 2026-12-29 - Data source: the weekly SEC refresh reads a successor registrant's predecessor (Sysco)
**Area:** `sec_fundamentals.refresh_companyfacts`, the cache of filed figures. While the 2026-12-10
revenue switch is on, that cache is where every stock's revenue comes from (`revenue_growth`,
`revenue_cagr_3yr`, `ev_sales`, `beneish_m_score`, Piotroski's revenue signals), and it also feeds the
weight-0 `earnings_variability`. No weight, formula, metric or threshold changed.

**Changed:** a sourced table, `PREDECESSOR_REGISTRANTS` (today SYY -> Sysco Corp, CIK 96021). For a
listed ticker in it, the refresh also reads the predecessor's periodic facts, but **only those filed
before the listed registrant's own first periodic filing**, so the entry retires itself once the
successor reports. A ticker whose registrant has no 10-K or 10-Q and no entry is named in the
refresh's log.

**Evidence (a documented failure on the live page;
`research/2026-12-29-a-ticker-moved-to-a-successor-registrant.md`):** the SEC's ticker file gave SYY
to Sysco Holdings Corp (CIK 2134688), a new holding company with no 10-K or 10-Q. Every report to date
is under Sysco Corp. The 2026-12-29 00:18 refresh read the new registrant alone, and Sysco left the
cache. Its four revenue metrics, Beneish and earnings variability went empty and its F-score fell 6 -> 5,
and it moved **#279 -> #218** for a change in the registry, not the business. Backtest v2 joins
predecessor registrants' filings for the same reason (2026-10-24, `backtest_v2._load_facts`): they are
the company's own reports, public at the time. The co-registrant rule of 2026-11-18 cannot see this case
(there is no gap in a record that does not exist, and the holding company is on none of the filings).

**Expected effect:** from the 2026-12-30 run. SYY's filed revenue fields from the repaired cache
equal the 2026-12-25 run's in 11 of 11 fields (`research/measurements/2026-12-29-syy-filed-revenue-check.py`),
so its scores return to what the same filings gave before the ticker moved. It should rank near its
pre-move position, moved only by prices. It leaves `revenue_source.left_out` and the filings note's
no-recent-filing list (which then names C alone, the known Citigroup gap). No other stock's input moves:
the cache was repaired by appending SYY's 5,546 rows, with all 2,440,226 others checked unchanged
(rule 11, `research/measurements/2026-12-29-install-syy-predecessor-facts.py`).

**Validated by:** `tests/test_sec_fundamentals.py` (six tests: read while the successor has no reports;
cut off where it starts; an unexplained empty registrant named and no predecessor asked for; a
reporting one not named; a failed predecessor request harmless; every entry cites its CIK).

**Applied by:** Tuesday 06:00 session (manual). A defect fix, not a proposal.

**Confirmed on the page (2026-12-30, the first run under the entry, `a1a7422` against `4fdba2e` and
`97954b0`; synthesis note `research/2026-12-30-synthesis-the-filings-reader-as-it-has-grown.md`
section 1):** SYY's revenue growth 2.82%, 3-year growth 3.47%, Beneish -2.580, operating leverage
0.0579 and Piotroski 6 equal the 12-25 page's; only EV/sales moved (0.599 -> 0.604, the enterprise
value with the price). Rank #279 (12-25) -> #218 (12-29) -> #265, as predicted; it has left
`revenue_source.left_out`. On 12-29 its page carried the input-churn caveat on the +50 move
("7 of the metrics behind this score ... cannot be now"), and today does not.

**Rollback:** revert this entry's commit and the `sec_fundamentals.py` commit before it; the cache's
SYY rows are then dropped by the next weekly refresh.

## 2026-12-29 - Data source: ExxonMobil read with its predecessor registrant too (the second entry)
**Area:** the same table as the entry above, `sec_fundamentals.PREDECESSOR_REGISTRANTS`, and the same
cache. No weight, formula, metric or threshold changed.

**Changed:** a second entry, `"XOM": 34088`. ExxonMobil Holdings Corp (CIK 2115436) holds the XOM ticker
and has filed two 10-Qs (from 2026-08-03); Exxon Mobil Corp (CIK 34088) filed every report before them,
the FY2025 10-K included. The refresh now reads Exxon Mobil Corp's facts filed before 2026-08-03 beside
the listed registrant's own, by the rule the entry above set.

**Evidence (a documented gap and a pre-registered reopening condition):** every switched page since
2026-12-10 has scored XOM, the index's largest energy company, without EV/sales, revenue growth,
3-year growth or Beneish, because the cache held only the successor's two 10-Qs
(`research/2026-12-22-xom-revenue-under-its-former-registrant.md` section 2). A fix through backtest v2's
side file was REFUSED on 2026-12-22 on ownership, not correctness, with the condition that it reopens
"if a second established company in the universe loses its annual filings to a reorganisation while the
filings route is on (then ... production should own the former-CIK fetch itself, refreshed with
`facts.parquet`)". Sysco was that company this morning, and the entry above is that fetch. The registrants
and dates are from the SEC's submissions records (that note, section 5). The side file is still in no
production path.

**Expected effect:** from the 2026-12-30 run. XOM's filed revenue from the repaired cache equals the
figures that note measured by another route in all four that matter - FY2025 $332.238B, FY2024
$349.585B, FY2022 $413.680B, twelve months to 2026-09-30 $396.627B
(`research/measurements/2026-12-29-xom-filed-revenue-check.py`). Its offline re-score of the 12-22 run
(section 2): EV/sales 1.68, 3-year revenue growth -7.1% a year, Beneish -2.71; composite 51.31 -> 51.64,
**rank 230 -> 218**, Spearman 0.99999 against the published ranking, no top-25 change, every factor
exposure within 0.0003 - so no exposure step for the brief's series to read as drift. XOM leaves
`revenue_source.left_out`. No other stock's input moves: the cache gained Exxon Mobil Corp's 4,879
admitted facts, XOM's 162 existing rows were checked equal to today's record, and every other row was
asserted unchanged (rule 11, `research/measurements/2026-12-29-install-syy-predecessor-facts.py XOM`).

**Validated by:** `tests/test_sec_fundamentals.py::test_every_predecessor_entry_is_another_registrant_with_a_source`
(the entry cites CIK 34088), and the six mechanism tests of the entry above.

**Applied by:** Tuesday 13:00 session (manual). A defect fix under a condition a refusal wrote in advance.

**Confirmed on the page (2026-12-30, `a1a7422`; synthesis note section 1):** XOM's EV/sales 1.747,
3-year growth -7.05% a year, Beneish -2.711 (the entry: 1.68, -7.1%, -2.71 on the 12-22 prices); rank
221 -> 215; it has left `revenue_source.left_out` and no longer carries the input-churn caveat.

**Rollback:** delete the `"XOM"` entry; the next weekly refresh drops Exxon Mobil Corp's rows.

## 2026-12-30 - Data source: a filed fiscal-year revenue is read for the year the run's other annual lines are on

**Area:** metric inputs (the filed-revenue reader, `filed_revenue.py`, while the 2026-12-10 switch is on)

**Changed:** the fetch records the period end of Yahoo's annual income-statement column every `col=0`
line reads (`_stmt_date_annual`, provenance only; no metric reads it). While the revenue switch is on,
`filed_revenue.annual_year` reads the filed fiscal year ending within `TOL` (10 days) of that date
instead of always the latest one a 10-K reported; where no 10-K reports that year, the fiscal-year
revenue fields (`totalRevenue_annual`, `_prior`, `_3yr_ago`, `totalRevenue_prior`, Beneish's two) are
empty. The twelve months and quarters are unchanged. The run's state carries `other_year` and `no_year`,
and each such stock's revenue rows and Data provenance say which year and why (`OTHER_YEAR_NOTE`,
`NO_YEAR_NOTE`; claim `drilldown.filed_revenue_year`). `VERSION_TAG` -> `revenue:sec-filings:4`, so
`kpis.methodology_version` moves; this entry, dated today, is the continuity override's changelog entry.

**Evidence:** a defect fix, decided by a second reader on the proposal
`research/2026-12-30-filed-and-yahoo-fiscal-years.md` (section "Decided"), amended on new measurement.
Beneish (Beneish 1999: every index is a ratio of one fiscal year to the year before, from the same
statements), Piotroski's gross-margin and asset-turnover signals (Piotroski 2000: year t against year
t-1), operating leverage and the fragment guard all put the filed fiscal-year revenue beside Yahoo's
fiscal-year lines; a ratio of two different years' figures measures no year. The proposal found one stock
(CLX). Measured across the universe on 2026-12-30 (`research/measurements/2026-12-30-yahoo-annual-column-dates.py --all`):
**18** of 501 stocks differ by more than 10 days - CLX (Yahoo a year ahead: the SEC record omits its
fiscal-2026 10-K) and **17 the other way** (A, ADI, AMAT, AVGO, BDX, CIEN, COO, COR, DE, HPE, HPQ, HRL,
J, KEYS, NDSN, RJF, SNPS: the newer 10-K is filed, Yahoo's annual statement is still on the year
before - its `_ni_a0` is unchanged from 12-07 for all 18). The proposal's one-way rule would have caught
one of the eighteen. For 14 of the 17 the filed revenue for Yahoo's year equals the revenue Yahoo itself
served for it on 12-07, to the dollar; DE (+2.3%), BDX (-15.1%, a restated year) and RJF (+15.0%)
differ by about the same share in both years; the latest-year figure the old rule read was up to 66.8%
from Yahoo's (AVGO) (`2026-12-30-aligned-year-against-yahoo.py`). The rule therefore reproduces, for
these stocks, the fiscal-year definition the switch replaced.

**Expected effect:** on the 12-30 run's own inputs (`2026-12-30-year-alignment-effect.py`) the fiscal-
year revenue fields move for exactly those 18 stocks and no other; no twelve-month or quarter field
moves; Beneish moves for 16 (largest COR -2.299 -> -2.542, DE -2.664 -> -2.539), CLX's is empty;
F-score moves by one point for 10 (CLX 4 -> 3, its value before the switch); 3-year growth moves for all
18 (largest AVGO 43.8% -> 24.4% a year: the old figure compared fiscal 2026 with fiscal 2023, now 2025
with 2022, Yahoo's year). Composite moves are not measured before the first run under the rule: the
exposure shift (`scripts/exposure_shift.py`) is the next session's to record here, on the 2026-12-31 page.

**Pre-written criterion (first run under it):** the stocks the run's `other_year` and `no_year` name
are exactly those `2026-12-30-yahoo-annual-column-dates.py --all` shows more than 10 days apart that
day; no other stock's Beneish, F-score or 3-year growth differs from a run of the old rule on the same
inputs (`2026-12-30-year-alignment-effect.py`). Fails -> revert this entry.

**Validated by:** `tests/test_filed_fiscal_year_alignment.py` (7); the three measurement scripts above.

**Applied by:** Wednesday 13:00 session (manual) - a second reader deciding the 06:00 session's proposal.

**Rollback:** revert the commit; `VERSION_TAG` back to `:3`. A record without `_stmt_date_annual` (a
fetch made before this entry) is read as before, so a rollback needs no refetch.


**Checked on the first run under it (2026-12-31 06:00 session, run `ed9891f4c920`, the 12-31 02:00 page):
the pre-written criterion is met.** (1) The run's state names `other_year` 17 + `no_year` 1 (CLX), and
`2026-12-30-yahoo-annual-column-dates.py --all` run at 06:15 that day shows exactly the same 18 more than
10 days apart (501 of 503 with both dates; HONA and VYLR have none). (2) Wiring the run's own raw fetch
with and without `_stmt_date_annual` (`research/measurements/2026-12-31-alignment-first-run.py`, which asks
Yahoo for nothing and so reproduces from the run folder): the fiscal-year fields move for exactly those 18,
no twelve-month or quarter field moves, and no stock outside the 18 has a different Beneish, F-score,
3-year growth, revenue growth or operating leverage; the 18 as scored in the run equal the rule's
metrics. Not reverted.

**Exposure shift, on one closing session** (`research/measurements/2026-12-31-alignment-rescored.py` /
`.json`: the 12-31 run re-scored offline under the old rule, the 12-22 XOM rescoring's method; both
controls pass - every revenue-reading metric reproduced, every composite and rank reproduced). The run
before the change read another session, so `scripts/exposure_shift.py` between the 12-30 and 12-31 pages
would mix the change with a day of markets; this holds everything else fixed. Composite against each
category, old rule -> rule: growth **-0.0419 -> -0.0425**, valuation +0.594 -> +0.595, quality +0.598 ->
+0.597, momentum +0.394 -> +0.393, risk, revisions, size, investment each within 0.002. Ranking Spearman
0.99982; 237 stocks' ranks move, by at most 43 (COR 290 -> 247); among the 18, HPE 89 -> 111, HPQ 25 -> 35,
SNPS 387 -> 400, NDSN 79 -> 87. Top 25: HPQ out, TRV in. Read: no step in the brief's daily lean series.
