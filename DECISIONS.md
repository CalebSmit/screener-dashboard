# Settled decisions and the reasoning behind them

**This is the archive `CLAUDE.md` points at, not a second place to look for
what to do next.** It holds the full reasoning for decisions that are *settled*:
why each was made, what failure it prevents, and what it measured. The
**constraint** each one imposes lives in `CLAUDE.md`'s "Settled" table, next to
the test module that enforces it, because that is the file every session reads
before it starts.

Read an entry here when you are about to undo, weaken or "simplify" the
corresponding row. Every one of them exists because the failure it prevents
already shipped to the live public site.

Created 2026-10-02 by the retrospective. `CLAUDE.md`'s "Current priorities"
section had reached **551 lines - 52% of the file** - and most of it was
narrative about work already finished, sitting in front of the handful of items
that were actually open. The 2026-09-18 retrospective asked the next one to look
for exactly that. Nothing was deleted: everything below is the section verbatim
as it stood at commit `501c254`, with only this header added.

Later retrospectives should keep doing this. A closed item's *reasoning* belongs
here; its *constraint* belongs in `CLAUDE.md`; its *discovery* belongs in
`NIGHTLY_LOG.md`. When those three start saying the same thing three times, the
first thing to go is the copy in `CLAUDE.md`.

---

## The record as of 2026-10-02

**-1. Sessions not starting was the dominant failure mode. It is fixed - keep
it fixed.** Measured by the 2026-08-21 retrospective: of 11 scheduled code-loop
slots from 08-06 to 08-20, **2 produced anything and 5 never fired at all.**
Measured again by the 2026-09-04 retrospective: of the 9 scheduled slots from
08-24 to 09-03, **9 ran and 9 produced work.** The causes are gone, not dormant,
and the machinery below is why. Do not undo any of it; the full history is in
`NIGHTLY_LOG.md` 2026-08-21 and 2026-09-04.

- **The scheduled-task definitions are in version control** -
  `scripts/register-tasks.ps1` (2026-08-21), which registers both tasks
  idempotently with an at-logon catch-up trigger.
- **Something outside the machine watches whether the loop is running** -
  `scripts/check_loop_health.py` + `.github/workflows/loop-watchdog.yml`
  (2026-08-27), 43 tests in `tests/test_loop_watchdog.py`. It runs on GitHub
  Actions specifically because a PC that is off, asleep or logged out cannot
  silence it - the previous watchdog lived inside the thing it was watching.

  The heartbeat is the `brief:` commit each loop pushes to `main` from a
  `finally` block, so it lands whether the run succeeded or failed. That
  answers "did the task fire", not "did it do anything useful"; the brief
  itself covers the second.

  **Do not make it alarm faster.** Two *consecutive* missed weekdays, weekends
  excluded, and a day is not judged until its deadline (12:00 data / 16:00
  code) has passed - late enough for the at-logon catch-up to have had its
  chance. Replayed against the real 08-17..08-20 outage it alarms on **08-18**,
  two days in rather than six. A watchdog that cries wolf gets muted, and a
  muted watchdog is worse than none because it still looks like coverage.

  **The heartbeat must never carry anything but the heartbeat**, fixed
  2026-09-04. Both runners published it with `git push origin HEAD:main` from
  `finally`. On the happy path HEAD is `main` and that is correct, which is why
  it ran unnoticed for a month. On a ship-gate failure HEAD is the nightly
  branch holding the work the gates just refused, and that command
  fast-forwards `origin/main` onto all of it - publishing to the live site,
  after the gates said no, from the one block that always runs.
  `scripts/publish-brief.ps1` now builds a single-file commit on top of
  `origin/main` with plumbing and pushes the commit object, so
  `MORNING_BRIEF.md` is the only path it can touch - by construction, not by
  convention. **Do not go back to pushing a local ref**, and keep the two
  runners on the one shared function so the safe one cannot drift.
  `tests/test_brief_publish_safety.py`, 14 tests; the first drives the old
  command in a sandbox and watches the refused work land on `main`.

**A weekly usage ceiling exists** and silently killed the 08-14 session with a
429. There is no per-session dollar cost to optimise - the owner runs Claude
Max, so this is included subscription usage (owner correction, 2026-08-21; do
not reintroduce the "~$6/session" figure). What follows is "do not let one loop
exhaust the week": the 06:00 code loop is the only thing consuming that quota,
so a data run is always affordable and a code session is the scarce resource.
That is an argument for sessions that do one thing well rather than many
shallow things.

**The catch-up trigger had a defect of its own, fixed 2026-08-29.** Both tasks
carried an at-logon trigger with the *same* `PT3M` delay, so on the first logon
of the day they started in the same second and raced for `.git/index.lock`. On
2026-08-29 the data loop's `git checkout main` hit the index while the code
loop's `Restore-Artifacts` was running `git status`; git exits 128, the data
loop treated that as fatal, and the run stopped before the screener ran at all.
The mechanism built to stop days being lost had become a way to lose one.

Fixed by `scripts/repo-lock.ps1`, a shared lock both loops take before their
first git command and release after `Publish-Brief`. The loser **waits** rather
than dying - data runs take 11.8-13.6 min and code sessions 16.9-25.9 min
against 3h/4h execution limits, so waiting is nearly free and giving up costs
the day. Logon delays are now staggered (data `PT3M`, code `PT20M`) so the
order is deterministic: evidence first, then the session that reads it.
`scripts/add-catchup-trigger.ps1` wrote its own `PT3M`-for-both triggers and
would have silently restored the collision, so it now delegates to
`register-tasks.ps1`. 15 tests in `tests/test_loop_mutual_exclusion.py`; 853
tests overall, up from 825.

**Do not give the two loops the same logon delay again**, and do not make the
loser exit instead of wait. Each script's own single-instance lock stops it
racing *itself*; only the shared lock stops the two racing *each other*.

The stagger went live and was verified the same evening: both tasks `Ready`,
`Get-ScheduledTask` confirming `PT3M` and `PT20M`. The session that found it had
left the command for the owner to run; rule 11 exists because of that, and
carries the reasoning. `NIGHTLY_LOG.md` 2026-08-29 (evening) has the rest.

Workspace trust (resolved 2026-08-13) regresses as: `python --version` works
but everything else is denied. Fix in `scripts/fix-trust.ps1`; the runner now
fails fast with instructions.

**Nightly branches now self-clean, fixed 2026-09-01.** `nightly-screener.ps1`
deletes its own working branch after a successful merge, but the delete's
exit code was piped to `Out-Null` and never checked, so a rare failure - a
transient git lock, an interrupted run - left the branch behind with no log
line. `nightly/2026-08-10` and `nightly/2026-08-27` were found this way,
weeks apart, both cleanly merged and never noticed until someone ran
`git branch`. Fixed two ways: the final delete now logs a `WARN` on failure
instead of swallowing it, and every run sweeps any local `nightly/*` branch
already merged into `main` at startup, so one missed delete self-heals on the
next run rather than accumulating silently. Rule 11 territory - self-healing,
not something to notice by hand.

**The same sweep now runs against `origin`, added 2026-09-03.** The 09-01 fix
was local-only, so `origin` still gained one dead ref per session: 11 by
2026-09-03 (`nightly/2026-08-10` .. `nightly/2026-09-02`), all fully merged.
The 09-02 evening session spotted them and wrote it down as a sweep for "a
future session" - manual work, which is what rule 11 forbids. It now runs in
`nightly-screener.ps1` right after the run's branch is created.

**Do not remove the `--merged origin/main` filter, and do not make a failed
delete fatal.** That filter is the only thing standing between an unattended
`git push origin --delete` loop and branches whose work never reached `main`;
its semantics are asserted against a real origin+clone sandbox in
`tests/test_branch_sweep.py` (10 tests) rather than assumed. `$Branch` is
excluded so a same-day rerun cannot delete the branch it is about to push.
A dead ref on origin is untidy, not dangerous - it is swept again next run.

**0. DONE 2026-08-24 - do not weaken these.** All five steps shipped together,
plus a sixth defect found while fixing them. See `METHODOLOGY_CHANGELOG.md`
2026-08-24 and `tests/test_evidence_integrity.py` (30 tests; 24 of them fail
against the pre-fix code).

| # | Was | Now |
|---|---|---|
| 1 | A date was processed once at 7 days old and never revisited, so `fwd_return_1m` stayed `NaN` forever - and `optimization_horizon` is `'1m'` | Eligibility tracked per `(run_date, horizon)`; a date is reprocessed as it ages |
| 2 | Every snapshot file processed, so a day with 13 runs appended the same rows 13 times | One snapshot per run date; `_normalize_performance_history()` on every read and write |
| 3 | `t = IR * sqrt(raw row count)` | `_effective_observations()` - non-overlapping windows only; every gate reads it |
| 4 | Weekend run dates counted as separate observations from the adjacent Friday | Excluded at generation and at IC time |
| 5 | Nothing ever called `compute_live_ic()` | `record_run_snapshot()` calls it for all three horizons |
| 6 | Price cache keyed on the *current* date, so each revisited snapshot meant a fresh full-universe yfinance download | Fetch window bounded by the horizon being measured |

Measured effect: `performance_history.csv` 20,057 rows -> 5,528 (60% were
duplicates); `live_ic_history.csv` **3 rows -> 23**, newest 2026-02-22 ->
2026-08-14; observations at the `1m` optimization horizon **0 -> 6 raw, 2
effective**; `n_tickers` per IC row 1,006-6,539 -> 499-511.
`scripts/repair_evidence_base.py` performs the one-time repair and is
idempotent.

**What has NOT changed, and must not be quietly assumed away:**

- **`allow_auto_apply` stays `false`.** Condition (a) in the `config.yaml`
  comment (effective-observation counting) is now met. Condition (b) - a
  history with substantially more independent observations than the gate asks
  for - is **not**: there are **2**. Rule 4 stands.
- **The engine still cannot propose, and that is correct.** 2 effective
  1-month observations against a gate of 8.
- **Accrual is genuinely slow.** Independent 1-month observations arrive about
  one a month, so the 8-observation gate is roughly **six more months** of
  daily running. The old behaviour would have reached "8 observations" much
  sooner and been wrong. Do not engineer around this; say it plainly.

The `_effective_observations()` guard is now the load-bearing safety mechanism.
Against the pre-fix code, `propose_weight_changes()` returns `proposal_ready`
on eleven IC rows that are two independent observations - that is a failing
test now, not a hypothetical. Weakening it needs its own changelog entry and a
better argument than "it wasn't firing."

**0.5 / 0.7. DONE - do not weaken these.** `scripts/check_run_health.py`
(2026-08-10) discards a run before publishing on: missing fetch evidence, price
coverage <90%, analyst-target coverage <50%, or category dispersion >20% below
the trailing median. 14 tests in `tests/test_run_health.py`. The stale-cache
root cause behind those degraded runs was fixed 2026-08-13
(`factor_scores_cache_max_age_days()`, 21 tests in
`tests/test_cache_freshness.py`, changelog 2026-08-13) and **confirmed working**
by the 08-14 and 08-21 runs: live fetch, 100% price coverage, HEALTH: PASS.
Detail in `NIGHTLY_LOG.md` 2026-08-10 (evening) and 2026-08-13. Each threshold
exists because that exact failure shipped to the public site.

**0.6. Do not record an improvement-engine snapshot when the run did not
fetch.** Found 2026-08-11: a warm-started run still writes a snapshot, so a day
with two cached runs produced three "observations" of one real data point, all
byte-identical in composite. The engine gates on an observation *count*, so
duplicates directly inflate its confidence - the same evidence-inflation
failure `research/2026-08-10-ic-evidence-independence.md` identified via
overlapping return windows, arriving by another route. Either skip the snapshot
on a warm-start, or deduplicate on `(run_date, content hash)` before the engine
reads them.

1. **Data loop health - corrected 2026-09-01, ~10-25% was stale.** That figure
   dated to the Yahoo rate-limit era around launch. Checked directly against
   the last 15 data-run logs (2026-08-10 through 2026-09-01): **every one
   reports 0 fetch failures.** Whatever combination of the cache-freshness fix
   (2026-08-13), the price-series-integrity guard (2026-08-26) and simple
   improved reliability on Yahoo's side resolved this, nobody had gone back to
   check. Left here as a reminder to re-verify periodically rather than assume
   either the old bad number or a permanent fix - and if a future run shows
   real fetch failures again, this is where to update the record, not silently
   let it drift stale in the other direction.

   **The related fabrication defect - DONE 2026-09-01, both entry points now.**
   Found 2026-08-06: a failed fetch made the pipeline silently substitute
   *synthetic* "sector-realistic sample values" and emit output indistinguishable
   from a real run. `run_screener.py` was fixed at source 2026-08-11 (refuses
   unless `--allow-synthetic` is passed explicitly). What had **not** been
   checked until 2026-09-01: `factor_engine.py` has its own independent `main()`
   (`python factor_engine.py`, used by nothing in the scheduled loops but
   reachable by anyone testing directly) that still had the exact pre-08-11
   behaviour - unconditional fabrication, no flag, no refusal. Fixed the same
   way: refuses unconditionally and points at the supported
   `run_screener.py --allow-synthetic` path for sample-data testing.
   `tests/test_no_synthetic_by_default.py`, 10 tests (4 new), the new ones
   confirmed to fail against the pre-fix file.

   **A permanent false "High severity" alarm in the same log - DONE
   2026-09-01.** `validation/data_quality_log.csv` had flagged four bank-only
   metrics (`pb_ratio`, `roe`, `roa`, `equity_ratio`) as "High severity -
   missing >50% threshold" on every single run since launch: 88.4%/88.2%
   missing, unchanging. Not a defect - only ~58 of 502 S&P 500 stocks are
   banks, and these metrics are correctly absent from every non-bank by
   design. The drift check scored the missing-% against the whole universe
   instead of the population a metric actually applies to; the coverage
   filter a few hundred lines away in the same function already scoped this
   correctly and the drift check simply never matched it. A permanent,
   always-firing "High severity" alert is the same failure shape the
   watchdog's own design explicitly guards against (rule 7) - it trains a
   reader to stop looking, which is exactly when a real drift goes unnoticed.
   Extracted into `_metric_missing_pct()` in `run_screener.py` and fixed to
   scope by `_BANK_ONLY_METRICS` / `_NONBANK_ONLY_METRICS`, mirroring the
   existing coverage-filter pattern. `tests/test_metric_drift_scoping.py`,
   7 tests, including one pinning the exact 88.4% figure the fix corrects.
1.5. **DONE 2026-08-26 - and the 08-25 diagnosis was backwards.** Found
   2026-08-25 by the movers panel; root-caused and fixed 2026-08-26. Changelog
   2026-08-26; `tests/test_price_series_integrity.py`, 21 tests.

   The cause was not a transient failure. Yahoo's 13-month series for MNST
   **alternates between pre- and post-split prices** across its 2026-08-11 2:1
   split (94.46 / 47.08 / 90.36 on consecutive days), and `auto_adjust=False`
   returns byte-identical numbers, so no adjustment was ever applied. The
   pipeline divided an unadjusted July close (93.49) by an adjusted 2025 close
   (62.30) and got `return_12_1 = +0.50`, the 97th percentile, against a true
   split-adjusted **-0.25**, the 3rd percentile.

   **So 97.1 was the artifact and 2.9 was correct** - the reverse of what
   `NIGHTLY_LOG.md` 2026-08-25 and this entry originally said. MNST was live on
   the public site at momentum 71.5 / rank 360, roughly 110 ranks too high.

   Fixed at source: `factor_engine.check_price_series_integrity()` refuses a
   series that mixes two split scales and withholds the eight metrics derived
   from it, which the existing `has_data` renormalisation already handles.
   Verified against all 17 S&P 500 split events of the prior 13 months - one
   true positive, zero false positives.

   **Two things not to undo.** The 25% arming floor is measured (p99.9 of
   |daily return| is 17.2% over 137,313 ticker-days); below it a "split ratio"
   cannot be told apart from an ordinary down day, which is what keeps the
   small spin-off ratios (SPGI 1.057, HON 1.061) from flagging everything. And
   `check_run_health`'s `MIN_CATEGORY_COVERAGE = 0.90` bounds the blast radius:
   withholding one name in 502 is the mechanism working, withholding the
   universe is a feed change that must not publish.

   **The coherence finding worth carrying forward:** the eight categories are
   not eight independent bets. Momentum and risk are **23% of composite weight
   and 100% derived from one `Ticker.history()` call** - momentum's only
   non-price metric, `proximity_52w_high`, carries weight 0, so a rejected
   series costs a stock two entire categories.

   **FCX, the other case cited on 08-25, was never a bug.** Its growth score
   moved 68.3 -> 42.5 -> 68.3 because on 08-24 `forward_eps_growth` and
   `peg_ratio` were genuinely NaN and growth correctly renormalised over the
   remaining three metrics. Do not go looking for a defect there. What it does
   expose is a *product* gap: the movers panel could not distinguish "moved on
   new information" from "moved because two inputs went missing".

   **That gap is CLOSED 2026-09-17 - do not weaken these.** `history.py` carries
   per-ticker metric availability and emits `ch: [lost, gained]`;
   `stock_summary._sentence_input_churn` states it as a caveat on the drilldown
   and on every holdings row. Fires for 27 of 502 on the 2026-09-17 run.
   Changelog 2026-09-17; `tests/test_input_churn.py`, 58 tests, 52 of which fail
   against the pre-change code.

   - **Arms at >= 2 metrics.** One changed metric moves the median rank by 7
     against a baseline of 6 - noise - and firing on it would mark 4.93% of
     transitions instead of 1.22%.
   - **Worded as a caveat, never as deterioration.** Churn leaves 52.4% of names
     worse off against a 44.6% base rate, so it scatters ranks rather than
     pushing them down. A test asserts the sentence reads identically whether the
     stock rose or fell.
   - **Compares availability *sets* over the columns both runs carry**, not a
     metric count. A net count of zero hides one metric dropping out as another
     returns, and counting a column the older schema never had would flag the
     whole universe the day a metric is added.

2. **Give the dashboard a time dimension.** **DONE 2026-08-25** - shipped as
   `history.py` plus three surfaces: a "What Changed" movers panel, a sortable
   Δ column in the universe table, and a per-stock "Rank History" block.
   Changelog 2026-08-25; `tests/test_history.py`, 31 tests.

   **Do not weaken the comparability gate.** Runs enter the history only if
   their ranking correlates with the last accepted run at Spearman >= 0.50.
   `2026-07-28` is a degraded run in `improvement/snapshots/` that correlates
   with its neighbours at 0.016 and -0.020; ungated, it reports 82% of the
   universe as material movers. A regression test fails if it rejoins the
   series. Note also that reusing `check_run_health`'s dispersion rule here was
   tried and **excluded 16 of 20 real runs** - it is the right gate at publish
   time and the wrong one for comparing runs. Reasons in the changelog.

   **What is still missing:** per-category trend lines over the full history
   (only the two comparison baselines carry category deltas today, to keep the
   payload at +8%), and time-series valuation percentiles (north-star gap 3),
   which need the same spine and are now cheap to build.
3. **Backtest v2** - the current one has survivorship bias and holds
   fundamentals constant (look-ahead). It cannot honestly validate a
   methodology change, and now that the system validates *itself*, that bias
   steers the learning loop. `plan/backtest-v2.md`.

   **Step 1 is DONE for the survivorship half, 2026-09-24 - and the answer
   settles the plan's own decision rule against v1.** The plan said 0.5%/yr
   means "usable with a caveat" and 4%/yr means "every existing validation
   claim needs retracting". Measured: **4.3%/yr**. Of the 2020-01-31 universe,
   **98 of 505 names (19.4%) are absent from every v1 backtest**, and across
   the window the index held **643 distinct names against the 503** v1 ever
   sees. Shipped: `universe_history.py`, an 80-month committed cache, and
   `research/measurements/2026-09-24-survivorship-gap.py`, which reproduces
   every figure. `tests/test_universe_history.py`, 59 tests.

   **Three things not to undo.**
   - **Renames are separated from exits by SEC CIK, not by ticker or name.**
     ANTM->ELV, FB->META, BK->BNY change symbol *and* company name together,
     so only the registrant id links them. 18 of the 116 gross "deletions"
     were renames; reporting the gross 23.0% as survivorship overstates it.
   - **`validate_membership` refuses a universe outside 495-515.** A short
     parse looks exactly like a real index contraction. The band is measured
     (501-505 across all 80 months), and the failure it guards is concrete:
     the same page carried a 269-row "selected changes" table.
   - **`backtest.py` is deliberately NOT wired to it.** Only **40%** of exited
     names have downloadable prices, and the missing 60% are the acquisitions
     and buyouts - the terminal outcomes survivorship bias is actually made
     of. A point-in-time universe that restores names but not their returns is
     differently wrong, not fixed.

   **The procurement half is DONE 2026-09-30, and the answer is that it was
   never the blocker.** `research/2026-09-30-delisted-price-source-cost.md`;
   `research/measurements/2026-09-30-delisted-price-requirement.py` and
   `-exit-reasons.py` reproduce every number. The item had been deferred by
   **eight of the ten sessions** before that date, every time for defensible
   smaller work, because it was a decision rather than code and so always lost to
   work that was.

   **Priced: $19 to download, $199/yr to keep** (Sharadar Prices, 10-year
   history). CRSP is the only surveyed source carrying a real delisting return
   and has no list price - institutional contracts only. **Decision: do not buy
   yet**, because this plan's own rule is that a v2 fixing survivorship but not
   look-ahead is not decision-grade, and the licence requires deleting the data
   30 days after the subscription ends - so buying before a consumer exists pays
   for a panel nothing reads.

   **Three measurements that supersede what this section said before.** The
   2026-09-24 figures came from a 30-name sample of one month's exits; these are
   a census of all 123.

   | | Was | Now |
   |---|---|---|
   | Rename/exit split | oldest month only | all 80 months by CIK: **142 absent = 19 renames + 123 exits + 0 unresolved** |
   | Free price coverage | "only 40% of exited names" | **54% of names, 57.2% of name-months** |
   | Survivorship, as a share of the panel | not computed | **11.4%**; **4.89%** would remain after a free-data v2 |

   **The free gap is the acquisitions, and that is why a cheap feed suffices.**
   Of 1,938 missing name-months, **69% belong to the 35 acquired names and free
   data supplies none of them**, while market-cap demotions - 62% of exits, which
   keep trading - are **90% covered free**. Per S&P DJI's own methodology an
   acquisition is removed *"at the close of the last day of trading or expiration
   of a tender offer"*, so the last traded close **is** the index's exit value,
   not an estimate of it. Performance delistings, the only case Shumway's
   -30%/-55% corrections apply to, are **3 of 116** exits.

   **Do not test price availability by row count.** INFO, LB and SBNY each clear
   200 rows and cover **none** of their membership months - `INFO`'s series now
   begins in **October 2024**, two years after IHS Markit was absorbed. Wiring on
   row count would insert a different company's prices under a former
   constituent's symbol. An availability check must assert coverage of the span
   the caller will read.

   **Step 1 is now DONE on both halves, 2026-10-01, and the answer reverses the
   plan's own sequencing.** `research/2026-10-01-lookahead-bias-size.md`;
   `research/measurements/2026-10-01-lookahead-price-component.py` reproduces every
   figure from the committed `dashboard_data.js`; `lookahead.py` plus 43 tests in
   `tests/test_lookahead.py`.

   **Look-ahead is >= 63.2% of the name-month panel against survivorship's 11.4%
   - 5.5x bigger on the same unit.** 30.3% of name-months move two or more
   deciles and only **59.5%** of v1's top decile belongs there. It is a *lower
   bound*: 49.0 points of composite weight stay frozen in both arms of the
   experiment. Like survivorship it decays monotonically toward the present
   (73.9% in 2020-01 to 2.0% in 2026-09, age-vs-error rank correlation 0.86),
   which is the signature that says the measurement is structural and not noise.

   **The decomposition is the usable part, and `lookahead.weight_buckets()`
   derives it from `config.yaml` so it cannot go stale:** 16.9% of composite
   weight is honestly recomputed per rebalance, **28.0% is held constant although
   one month-end price restates it exactly**, 6.1% is held constant although it is
   a pure function of a price history, and 49.0% genuinely needs point-in-time
   filings and estimates. **So 34.1 of the 83.1 held-constant points are free to
   fix** - no vendor, no licence, no permission.

   **Three things not to undo.**
   - **`lookahead.py` is a diagnostic and must not be wired in.** Restating a
     valuation ratio at a historical price while leaving its fundamental at
     today's value removes some look-ahead and leaves the rest, which is the
     half-fixed backtest `plan/backtest-v2.md` forbids. Four tests assert that
     `backtest.py`, `run_screener.py`, `factor_engine.py` and
     `generate_dashboard.py` do not import it.
   - **`price_target_upside` is rebuilt from `pt_mean`, never by inverting the
     metric.** The metric is clamped to `metric_clamps`, so dividing it by the
     price ratio invents an analyst target for every name on the bound. A test
     drives the clamped case and pins the honest answer against the inverted one.
   - **Enterprise value is restated as `ev + mc*(r-1)`, not `ev*r`.** Debt and
     cash do not move with the share price. Scaling EV wholesale would make a
     leveraged name a third cheaper than it was, and a test pins both numbers.

   **Two defects in `backtest.py` found while measuring, recorded and
   deliberately not patched** (same reason: no half-fixed backtest):
   - Its docstring claims *"Only Momentum and Risk metrics are recomputed from
     trailing prices"*. `simulate_monthly_scores`'s `dynamic_cols` holds **four**
     names and those two categories carry **six** weighted metrics -
     `jensens_alpha` and `max_drawdown_1y` are frozen.
     `test_recomputed_matches_backtests_dynamic_cols` parses that literal, so the
     classification fails loudly if the list moves.
   - **v1 backtests a weighting the site does not publish.** `run_screener.py`
     calls `adjust_momentum_weight()` between the category scores and the
     composite; `backtest.py` does not. On the 2026-10-01 run it moves momentum
     **13 -> 14.95** and valuation **22 -> 20.05**. Adding that one call to the
     reconstruction closed its gap against the published ranking from a median of
     8 rank places to 2 - which is how arm A was shown faithful to the thing being
     measured. v2 must apply it **per rebalance month from that month's regime**;
     reading the current run's regime is a third look-ahead vector, inside the
     weights rather than the metrics.

   **Next on this item: step 3 (point-in-time fundamentals), which now outranks
   step 2.** Within it, the 34.1 free points first. Then size the 49.0pp
   fundamentals half with SEC EDGAR's XBRL `companyconcept` endpoint, which is
   free and carries a `filed` date per fact; the 9.0pp of analyst-estimate metrics
   has no free retrospective source and may only be reportable as permanently
   unmeasurable. **Do not buy the delisted-price feed before that** - spending
   $199/yr to cut an 11.4% bias while a >= 63.2% one is untouched buys nothing a
   reader can use.

   **Nothing needed retracting** in `METHODOLOGY_CHANGELOG.md` - checked again
   2026-09-30: no entry cites a backtest under **Evidence**, because the
   2026-08-11 bench rule landed first.
4. **DONE 2026-09-08 - the AI chat is gone, replaced by deterministic per-stock
   summaries.** Owner directive 2026-08-10, open 29 days. Changelog 2026-09-08;
   `stock_summary.py`; `tests/test_stock_summary.py` (77) and
   `tests/test_ai_chat_removed.py` (75, of which 58 fail against the pre-change
   generator).

   Removed: the chat panel, the API-key dialog, the model picker, 27 JS
   functions, three keyframe blocks and the chat stylesheet - 891 lines, and the
   `config_traps` payload key whose only consumer was the chat's system prompt.
   Added: a **"Why it ranks here"** block opening every stock's drilldown, built
   at run time from `contrib`, `cat_scores`, `pct`, `raw`, `peers`, `flags`, the
   analyst targets and the history spine.

   **Three things not to undo.** The summary is built **at build time and baked
   into the payload** - moving it into the browser would give up the diffability
   and per-reader identity that were the whole reason the chat went. Advice
   language is blocked by `BANNED_TERMS` / `advice_terms_in()` and checked
   against all 502 live summaries; "explains why it ranks there, never whether
   to buy" is a constraint with a test, not a style note. And metric percentiles
   are labelled **sector**-relative because that is what they are.

   **Cost, measured:** +101 KB gzipped for the summaries, -11 KB from deleting
   the chat, net **+90 KB (+8%)** on a 1,078 KB wire payload. Scope was widened
   from the plan's "top ~25" to all 502 on that measurement; if payload weight
   ever binds, drop the `peers` and `flags` sentences before cutting coverage.

   **Still open from that directive:** the **run-level** overview - one or two
   sentences on what moved across the whole run. Most of it already exists as the
   What Changed movers panel (2026-08-25), so the remaining gap is narrow.
5. **Sell-side workflow - the list shipped 2026-09-15, the rule did not.**
   Owner directive via the north star, open 42 days. Changelog 2026-09-15;
   `tests/test_holdings_panel.py` (61 tests, 60 of which fail against the
   pre-change generator), plus `change_driver` in `stock_summary.py`.

   **My Holdings** is a `localStorage` list holding **tickers and nothing
   else**, rendering every saved name each run with rank, composite, an
   eight-category score-and-delta strip, and the baked review sentences. Zero
   payload cost - it is a view over fields `stock_detail` already carried.

   **Three properties are research constraints with tests, not styling.** Do
   not "tidy" them; the sources are in
   `research/2026-09-14-sell-discipline-and-hold-bands.md`:
   - **Every saved name renders, every time.** Akepanidtaworn et al. (2023,
     *JF* 78(6)) trace an **-80 bp/year** institutional selling deficit to a
     restricted consideration set: extremes on prior returns are sold at rates
     **>50% higher** than middling positions. A move-ranked review queue is
     that heuristic automated, which is what the north-star plan originally
     specified and what this does not do.
   - **Ordered by rank, never by size of move.** Same source. The rank change
     is shown for context; it is not the sort key and not a filter.
   - **No cost basis, share count or P&L**, in the code or in storage. Odean
     (1998): PGR/PLR **1.50, t = -32**; winners sold beat losers held by
     **+3.41%** over the following year. A key hand-edited to hold a position
     dict is read for its ticker and written back clean.

   **2026-10-16: a saved name outside this run is kept, not erased.** The
   first property had a hole from the day it shipped. `loadHoldings()` kept a
   stored ticker only if this run had scored it (`!D.stock_detail[t]`), and the
   next write - any add or remove - saved the filtered list, so a name that left
   the S&P 500, or failed one night's fetch, was gone from the reader's list for
   good, without a word. Measured that day against `improvement/snapshots/`:
   **30 tickers** ranked at some point since February are not in the current
   run (WBD, CTVA and PSKY last on 2026-10-08). A holding that leaves the index
   is exactly the one a reader most needs to see again, so this was the
   restricted-consideration-set failure the property exists to prevent, done
   by the storage layer instead of a sort.

   Now the read keeps any string matching `/^[A-Z0-9.\-]{1,10}$/` ("." stored
   as "-", the payload's form) and still drops everything else (dicts, numbers,
   free text, over-long strings), so the no-cost-basis property is unchanged:
   storage holds tickers and nothing else. A name this run did not score renders
   last, as a fact and not a verdict - "<T> is not in this run's ranking: it has
   left the S&P 500 or its data could not be fetched." - with its last rank and
   date where the payload's history still carries a series for it, and the same
   remove button. The fit and concentration lines describe scores, so they read
   the scored names only; the list count includes every name. Adding a ticker
   still requires it to be in the run (`addHolding`), because a name typed in
   that was never scored has nothing to show. Tests:
   `tests/test_holdings_panel.py::test_round_trips_through_storage_and_survives_junk`,
   `::test_a_name_this_run_did_not_score_still_renders_and_survives_edits`, and
   the browser check in `tests/test_dashboard_interaction.py`.

   **What is still open: the hold band - settled 2026-09-16 as "not yet", with
   a date.** The screener has one test (`portfolio.num_stocks: 25`) where
   Novy-Marx & Velikov (2016), MSCI and S&P DJI all use a wider, different test
   for continued membership.

   **The 2026-09-15 reasoning quoted here was wrong on both numbers and is
   corrected.** It said a 25/50 band "fired zero times" and that §9 wanted "60+
   comparable runs, there are 32". The zero came from walking **one path**
   through 18 runs; over all comparable pairs a 2x band fires at 1.65-4.50% of
   holding-looks. And run count is the **wrong unit**: pairs from a daily series
   overlap almost completely, so 34 runs are **2 independent monthly looks**.
   Changelog 2026-09-16; §8 of the research note;
   `research/measurements/2026-09-16-hold-band-and-input-churn.py` reproduces
   every number and prints overlapping vs disjoint estimators side by side.

   **What is established:** the strict top-25 rule wastes **31-47%** of the
   trades it implies, at every cadence measured (9/7/3 disjoint triples). A band
   is warranted. Its **width is not determinable** - at 1.4x the three cadences
   report 0.0%, 31.2% and 5.9% wasted.

   **The pre-registered rule, which binds:** do not commit to a width until
   there are **>= 8 disjoint observation windows at the review cadence the band
   will govern**. Today **2 monthly**; roughly **2027-04** at one a month. Then
   take the **narrowest** band clearing half the strict rule's waste and NMV's
   50% turnover bound. **Do not pick 50 because MSCI doubles** - that borrows a
   parameter from a 500-name quarterly index. And **do not reuse the movers
   panel's threshold** (measured: it fires for a top-25 name **0.15%** of the
   time).

   **The cadence half shipped 2026-09-17, and it was the other open item.**
   `config.yaml` had recorded a quarterly rebalance cadence since launch as a
   bare *comment*, which the generator could not read, so the site regenerated
   every weekday and stated no cadence anywhere. `portfolio.review_cadence` is
   now a key, surfaced as `D.cadence` and stated on the holdings panel, the What
   Changed footnote and the holdings footnote. Acting on the strict top-25 rule
   at every run implies **121.8%** monthly one-sided turnover against **24.0%**
   at monthly review, where NMV find few anomalies survive above ~50%.
   Changelog 2026-09-17; `tests/test_review_cadence.py`, 40 tests, 37 failing
   against the pre-change generator.

   **It is a sentence, not a lock, and must stay one.** The tool does not know
   what a reader is doing. Do not gate, hide or delay a number behind the
   cadence - stating it is decision support, enforcing it would not be, and the
   data loop running daily is what accrues the evidence base. It is read from
   the **run's own** config snapshot, not the working tree, so a republished old
   run states what it was configured for; `configured: false` marks the fallback.

   **The generalisable lesson:** rank-migration statistics need the same
   non-overlapping treatment as ICs. This is the third place the project has hit
   the independence trap - see `research/README.md` Standards.

   **One measurement to carry forward:** the largest one-month category move is
   Risk 34%, Revisions 29%, Momentum 26% and **Quality 0.2% - one stock in
   500**. A deterioration trigger keyed to the fundamentals categories would
   essentially never fire at monthly cadence.
6. **Investor profile selector** - `plan/investor-profiles.md`.
   Reconcile with `presets.py` first. Note `contrib` is Balanced-only.
7. **Investment-club readiness** - can a student open this on a phone and
   understand what they're looking at?
8. **Test isolation** - remove the need for the `conftest.py` guard.

---

## 0.8a. A claim with no registered check fails the build (settled 2026-10-07)

**The constraint:** every sentence on the site that states *how a number is
computed* has an entry in `claims.py` naming what it asserts, the code that makes
it true, and the test that checks it. Adding a `_sentence_*` function to
`stock_summary.py` fails the suite until it is registered.
`tests/test_claims_register.py` (24 tests), and in `scripts/check_published_claims.py`
so the 02:00 data loop cannot republish a false claim.

**Why, and read this before you weaken it.** On 2026-10-06 the first sentence of
all 502 drilldowns read *"Its composite of 73.7 is a percentile: it scores above
74% of the universe"* - for the stock ranked **1st of 502**. `Composite` has been
the cardinal weighted average since Phase 13 (F1) and `Composite_Pct` is the
percentile. Measured: wrong for **493 of 502** stocks, median error **19.6
percentage points**, more than 10 points for **74.9%**, worst **31.2**.

It had been live for months, and the mechanism is the part that matters:

1. **A test asserted it.** `test_composite_is_described_as_a_universe_percentile`
   pinned the false sentence and cited `SCREENER_OVERVIEW.md` as its authority -
   while the *same page's* Limitation 8 said the opposite. The page contradicted
   itself and the test pinned the wrong half, so correcting the sentence would
   have read as a regression.
2. **Nothing enumerated the set of claims.** `check_published_claims.py` checks
   specific claims someone thought to write down. An *unchecked* claim was
   therefore invisible - there was no list it could be missing from.

The register exists for (2), and `FORBIDDEN` for (1): the four false statements
are pinned as parametrised tests, so the guard cannot decay into a no-op while the
suite stays green.

**Evidence it is not decoration.** The register caught **11 of its own 26
`checked_by` references** as test names that did not exist, the first time it ran.
A negative control before shipping confirmed every tripwire fires on input it must
reject - the pre-fix payload, all four shipped false sentences, an unregistered
builder, an invented test name, a stale `detect` pattern - and none false-positives
on the corrected text. That control is the lesson of rule 8's `1m`-horizon
tripwire: a check wired to something that cannot move is decoration.

**Two generalisations worth keeping:**

- **When you correct a published claim, grep the tests, not just the prose.** The
  plan for this work named four sites; there were six. The two it missed were a
  stale correction note in `FORENSIC_AUDIT_REPORT.md` and the test above.
- **Say what cannot be shown rather than print an equation that does not
  reproduce.** The corrected sentence says the composite is *computed from* the
  category scores and weights, not that it *equals* their weighted average,
  because the coverage discount reduces it for 3 of 502 stocks and the payload
  does not carry the coverage figure that discount reads. The caveat is recorded
  on the claim and a test requires it to name the stage that closes it (T0b).

**Do not** re-implement any of this in the generator or in JS. Principle 1 of
`plan/calculation-transparency.md`: the page shows the engine's numbers, never its
own re-derivation. A second copy is how the metric-weight defect happened.


## 0.8b. The page shows the engine's numbers, and refuses to publish if they do not add up (settled 2026-10-07)

**The constraint.** Three things, each with a test:

1. **Metric weights are resolved in exactly one place** - `factor_engine.metric_weight_profiles()`.
   Scoring consumes its tables; the dashboard publishes the same tables and each stock's choice
   (`weights.profiles`, `wp`). Do not re-implement the bank / Piotroski / renormalise rules in
   the generator or in JS. That second copy is what let the page print the generic weight for
   275 of 502 stocks. (`tests/test_calculation_reproducibility.py`)
2. **A build that cannot rebuild its own published scores from its own payload does not publish.**
   `generate_dashboard._reconcile_scores` runs `calc_trace.verify_payload` and raises
   `CalculationMismatch`; the data loop treats a failed build as a discarded run, so the live site
   keeps the last good version. Tolerances are tied to the payload's stored precision (4dp scores,
   6dp weights, 2dp contributions): **do not widen them to make a build pass** - a mismatch
   means the page and the engine disagree, which is exactly the defect.
3. **An equation is shown only if it reproduces.** `metric_lineage.RECOMPUTE` holds a function per
   metric; a stock whose inputs do not rebuild its value is listed in `inp_bad` and the page says
   so. Series-based metrics (volatility, beta, drawdown, Sharpe, Sortino) and provider ratios show
   no equation and say why. (`tests/test_metric_lineage.py`)

**Why.** The page prints its own arithmetic and presents it as the thing to check. On 2026-10-06 it
was false for 55% of stocks, and no test could see it because nothing recomputed a score from the
payload. Two independent implementations agreeing (`calc_trace` and the engine, then
`scripts/audit_stock.py`) is the evidence; one implementation agreeing with itself is not.

**Things not to undo.**
- `run_context.config_hash` carries `scoring_schema`. The scored-data cache is keyed by config
  alone, so a code change that adds columns is invisible to it; bump the number when scoring
  output changes shape.
- `peers` ships tickers only. The full rows were ~195 KB gzipped of duplication; the browser
  rebuilds them from `stock_detail`.
- Inputs, `pio`, `bn`, `asof`, `wp` and `cov` are display-only and are asserted absent from
  `raw`/`pct`.
- The claims register covers the drilldown (`drilldown.*`); a new on-page claim about how a
  number is computed needs an entry and a test, like a new `_sentence_*` does.

**Cost, measured.** Payload 1,268,733 B gzipped against 1,278,885 B before (flat): inputs +142 KB,
peer slimming -170 KB. The data run's extra publish gates add ~2 s.

**Source.** `plan/calculation-transparency.md`; `METHODOLOGY_CHANGELOG.md` 2026-10-07 (owner-run).

## 0.8c. A scoring change ships with its frontend in the same commit (settled 2026-10-07)

**Owner, verbatim:** *"there is nothing like showing the actual numbers going into any scores ...
we see if it goes up or down, but we dont see any numbers anywhere for these companys ... make sure
the nightly sessions know that if something is changed with scoring, that it also updates on there,
the frontend side of things to match the backend."*

**What was wrong.** The inputs behind every metric were already in the payload (T2, same day), but
only behind a small disclosure triangle on each row. Looking at the workings, a reader saw a value,
a percentile bar and a direction chip - and reasonably concluded the numbers were not there.

**What shipped.** Under every metric row, without a click: the stock's reported figures put through
the formula to the value scored ("$4.5B free cash flow ÷ $31.0B enterprise value = 14.4%"), its rank
among the peers it was ranked against with the sector median, and percentile x weight = points.
The equation is a template in `metric_lineage.EQUATIONS`; the page fills it with published inputs
and **never computes the result itself** - the value after "=" is the engine's.

**Why the template is arithmetic.** An *exact* template is evaluated by
`metric_lineage.evaluate_template` for every stock in the payload and must give the scored value for
99% of them (it gave 100% for all 19 exact metrics on the day it shipped). So a scoring formula that
changes in `factor_engine` without its template changing fails the suite - measured by substitution:
a stale FCF-yield template (÷ market cap instead of ÷ EV) matched 34 of 466 stocks. That is what makes
"the frontend matches the backend" a property the build checks rather than a promise. Templates whose
calculation has steps a line cannot carry (ROIC's tax rate and floor, clamps, net-cash floor) are
`exact=False`, list the real inputs, and end in an arrow instead of "=".

**Constraint.** Change a formula -> update `LINEAGE`, `RECOMPUTE` and `EQUATIONS` together. Never get
past the test by lowering the bar or flipping a template to `exact=False`. `test_metric_lineage.py`
is in the data loop's publish gate, so the equations are also checked on every 02:00 publish.

---

# Moved out of `CLAUDE.md` by the 2026-10-16 retrospective

The "Open" section had filled up again with narrative about work already
finished - the same growth the 2026-10-02 retrospective moved 551 lines for,
and for the same reason: a session reads `CLAUDE.md` before it starts, and a
closed item's story sits in front of the ones that are open. Each entry below
is the text as it stood; `CLAUDE.md` keeps the **constraint** and names this
file.

## 0.8/0.9, closed - calculation transparency, the premium redesign, and the four methodology questions it surfaced

**0.8 - CLOSED 2026-10-07.** Owner: *"I actually decided that I want you to finish up all UI/UX
work in here tonight. And make the nightly sessions just focus on what it was previously focusing
on, making sure the methodology is sound. And improving this tool overall every single night."*
Finished that night across five owner-run passes; what shipped is in
`plan/dashboard-inventory.md` and `NIGHTLY_LOG.md` 2026-10-07.

*Record:* first version of every stage shipped 2026-10-07 by an owner-run session
(`OWNER_FOCUS.md`, two items). `plan/calculation-transparency.md` and
`plan/dashboard-redesign-master.md` each carry a **"Status, 2026-10-07 evening"** table of what
is built. Highlights: the page prints the weights the engine used; every metric opens to its
formula, inputs and peer rank; **4,010/4,010 category scores and 502/502 composites rebuild from
the payload and the build refuses to publish otherwise**; `scripts/audit_stock.py --all`
independently reproduces 502/502; DOM nodes 9,928 -> 2,779, transitioned elements 662 -> 99, row
click to paint 70 ms, payload gzipped flat. **Pass 2 the same night** (owner: *"be creative"*): a
search palette (Ctrl/Cmd+K), `#stock=TICKER` links, J/K stepping, Compare with the composite gap
decomposed (claim `compare.composite_gap`), a workings CSV, Add to Holdings from the sheet,
analytics rows that filter the table, Peers without green/red verdicts, and Chart.js removed
(nothing used it). The navigation layer **wraps** `openStockDetail`/`closeModal` (`_js_ux()`).

**0.9 - ANSWERED 2026-10-09 (owner-run).** Each has a research note or a documented-defect entry
in `METHODOLOGY_CHANGELOG.md` 2026-10-09: **(a)** `operating_leverage` to weight 0 (85 of its 95
negatives were margin squeezes ranked best; the literature finds higher operating leverage earns
*more*; MSCI and AQR quality do not use it) - `research/2026-10-09-operating-leverage.md`;
**(b)** `revenue_growth` and Piotroski signals 3/8/9 now compare periods exactly a year apart
(the old comparison spanned 12-23 months by fiscal calendar) -
`research/2026-10-09-revenue-growth-window.md`; **(c)** one EBITDA for both ratios and the
snapshot; **(d)** labels "6-1M Return" and "Max Drawdown (13M)". **Found the same day by the same
lens:** `forward_eps_growth` (45% of Growth) spanned 13-24 months and mixed GAAP with adjusted
EPS; it is now MSCI's 12-month forward construction
(`research/2026-10-09-forward-eps-growth.md`). Their combined measured effect on the first live
run is the changelog's "Measured: the day's changes" entry (2026-10-09 evening).

**Constraints kept in `CLAUDE.md`:** nightly sessions do not take on design or fine-tuning work;
`_js_ux()` keeps wrapping the open/close functions; read the 2026-10-09 evening changelog entry
before touching any of those five metrics.

## 0.11, closed - the context layer (2026-10-08 to 2026-10-20)

Moved verbatim from CLAUDE.md "Current priorities" on 2026-10-20, when the close-out audit
found every queue item done and fixed the three defects it had hidden (`plan/context-layer.md`
"CLOSED 2026-10-20", `METHODOLOGY_CHANGELOG.md` 2026-10-20 evening).

**0.11. The context layer - first draft shipped 2026-10-08 (owner-run); the nightly sessions own
it now (opened 2026-10-08).** Technicals, options, insider trades, a market backdrop and
the ranking's track record, all context-only (settled row "ctx"). `OWNER_FOCUS.md` has the open item
and `plan/context-layer.md` the ordered queue. Queue items 1 and 3 are done; **item 2 was measured
and fixed in code 2026-10-09** - the options panel was empty for every stock on every scheduled run
(`ok` for **0 of 503** at the 02:00 loop's hour against **394 of 503** at 21:27 ET, because the
source serves the chain overnight with bid, ask and implied volatility all zero), fixed by an
after-close quote cache plus a probe instead of a guessed hour.

**`Screener Option Quotes` IS REGISTERED** (2026-10-09, owner-run; `Get-ScheduledTask` read back:
one weekly 20:00 trigger, no logon trigger; the loops still PT3M / PT20M). Smoke-tested live at
08:46 CT: quotes live, cache written. **Item 5, the evaluation harness, is built**
(`context_eval.py`, one line in the morning brief; first one-month window closes 2026-11-07).
Item 4 step one (every research sentence on the panel checked against its source) is done -
`research/2026-10-09-context-panel-claims.md`.

**Item 2 is CLOSED 2026-10-12.** The first 02:00 run after a 20:00 refresh gave options `ok` for
**397 of 503** (plus 59 `partial`), against 0 of 503 before the fix. Closing it caught a live false
statement: the refresh stamped the UTC date at 21:00 ET, so every stamp named the session *after* its
quotes, and the page told readers of **455 of 501** stocks that the quotes closed on **Saturday
2026-10-10**. Fixed by `options_cache.market_session_date`, with `is_session_date` as **one predicate
shared by the cache and the generator**. The standing lesson: `context.expected_move` was a registered
claim whose checks proved only that *a* date was carried through - **a claim whose check tests the
plumbing instead of the assertion is an unchecked claim.**

**The options panel's per-signal note is done** (`research/2026-10-12-option-implied-signals.md`) and
settles a question the plan left open: **the option-implied signals are not candidates for the score,
as a finding rather than a holding position** - every supported one decays faster than a monthly
review cadence, which is also why index providers keep option-implied inputs out of factor selection
while derivatives desks use them daily. Read a future `1m` record from `context_eval.py` with that
prior. Three page-sentence corrections are left open in `plan/context-layer.md` item 4 (the skew
effect size is attributed to a construction the page does not compute; the post-publication decay is
omitted; put/call open interest is a bare *level* where the evidence supports the *change*).
Next: item 4's remaining per-signal notes (macro backdrop, track record), then item 6.

## 0.12, closed - the metric audit's four residual judgement calls

Two audit passes over every weighted metric fixed nine defects on 2026-10-09
(`research/2026-10-09-metric-audit.md`, changelog "metric audit" entries). The four judgement
calls:

- **(a) DONE 2026-10-09 - a GICS sub-industry rule** (`tests/test_bank_like.py`; 13 stocks moved
  to the generic set, 0 left on the default): 26 of 59 financials reached the bank metric set
  only by the default for an unlisted industry - asset managers, insurance brokers,
  broker-dealers; TROW sat at the 100th percentile on equity ratio, AON at the 8th on P/B.
- **(b) DONE 2026-10-09 - weight 0.** `earnings_acceleration` (20% of Revisions) correlated
  -0.54 with the prior quarter's surprise, so it penalised a stock that beat last quarter
  (surprises autocorrelate - Bernard & Thomas 1990). The weight points to the non-surprise
  metrics.
- **(c) MEASURED, no change.** Accruals counted three times within Quality - correlation 0.49
  with Beneish, 0.00 with Piotroski, 13 points in all.
- **(d) DONE 2026-10-09.** Net debt nets cash and short-term investments, as enterprise value
  does.

**The momentum regime rule was REBUILT 2026-10-12 (owner-run)** as pre-registered in
`research/2026-10-09-momentum-regime.md`: momentum's weight is cut x0.70 (freed weight half to
Quality, half to Valuation) only in Daniel & Moskowitz's panic state - S&P 500 total-return index
24-month return negative **and** 126-day volatility above a fixed 20.6% - and never raised
(`factor_engine.market_panic_state`; changelog 2026-10-12 evening). Not in force on the day, so
no score moved.

**Constraints kept in `CLAUDE.md`:** the three panic-state numbers are never re-fitted; the
triple-counted accruals are measured and deliberately unchanged.

## 0.6, closed - one observation per run date

Open since 2026-08-11, closed 2026-10-08. The item asked for deduplication and a test, and both
landed: `record_dispersion` now **replaces** a date's row instead of appending, and
`record_run_snapshot` removes superseded files for its date - which is the rule
`compute_forward_returns` already applied when reading them, so the three now agree. Measured
before the fix: `dispersion_history.csv` held **52 rows for 45 distinct dates** (2026-04-14 four
times) and `improvement/snapshots` **79 files for 52 dates**;
`scripts/repair_one_observation_per_date.py` collapsed both, and `live_ic_history.csv` /
`performance_history.csv` came out byte-identical, so this removed a latent distortion of
`check_run_health`'s trailing dispersion median rather than correcting a live one.

**A third file had the same defect and was found the same day, by the session's own rescoring run
adding a row to it: `factor_vol_history.csv`, 72 rows for 52 dates, 2026-02-21 appearing nine
times.** That one feeds **scoring** - `adjust_momentum_weight` ranks the run's momentum dispersion
against every row and the percentile sets the momentum weight. Deduplicating moved the
distribution (p75 26.59 -> 26.27) without flipping the regime, so the published run was
unaffected; it was capable of it.

**Constraint kept in `CLAUDE.md`:** every append-once-per-run file holds one row per run date.

## 3. Backtest v2 - the record behind the open item (moved out of `CLAUDE.md` 2026-10-30)

`CLAUDE.md` priority 3 keeps the constraints and the Next; `plan/backtest-v2.md` governs. This is
the measurement record a session should read before it reopens a sequencing decision.

**Why the sequence is fundamentals-first.** Both biases measured on the same unit, the name-month
panel, both reproducible from committed inputs:

| Bias | Size | Source |
|---|---|---|
| Look-ahead | **>= 63.2%** (30.3% move >= 2 deciles; only 59.5% of v1's top decile belongs there) | `research/2026-10-01-lookahead-bias-size.md` |
| Survivorship | **11.4%**; 4.89% would remain after a free-data v2 | `research/2026-09-30-delisted-price-source-cost.md` |

Look-ahead is **5.5x bigger**, which reversed the plan's own sequencing: point-in-time
fundamentals outranks the point-in-time universe. `lookahead.weight_buckets()` derives the
decomposition from `config.yaml` so it cannot go stale - 16.9% of composite weight is honestly
recomputed per rebalance, **34.1 of the 83.1 held-constant points are free to fix** (28.0 restated
exactly by one month-end price, 6.1 recomputed from a price history), and 49.0 genuinely needs
point-in-time filings and estimates. Re-derived 2026-10-09 after the Revisions reweight: 34.45
free = 28.35 + 6.1; 48.65 needs point-in-time data. **`lookahead.weight_buckets(cfg)` is the live
figure** - read it rather than quoting these.

**What `pit_record.py` measured, 2026-10-15** (`research/2026-10-15-pit-record-validation.md`). It
rebuilds the engine's raw record from SEC filings as of any date, so v2 scores history with the
engine's own `compute_metrics` rather than a second implementation of the formulas. Validated
against today at **Spearman 0.885**, and it put the fundamentals half of v1's look-ahead at
**72.5% of name-months** - larger than the price half (60.1%); 75.8% together.

**The research engine's first batch, not decision-grade** (`v2_experiments.py`,
`research/2026-10-15-research-engine-first-batch.md`). v2 runs 2012-2026, 176 months. Of 27
pre-registered experiments **none beats the current weighting, the baseline's IC is ~0 in both
eras, and the design can only see an IC difference of ~0.04-0.07.** `backtest_v2_returns.py`'s own
first reading: IC **-0.002 (+-0.027)** over 80 months, against **+0.050 (t 4.7)** for the same
pipeline fed today's filings - which is what look-ahead does to a result (section 5c).
**METHOD_VERSION 2** (2026-10-17) pairs each comparison on the month's *common stocks*; under
version 1 a narrow screen was measured over its own smaller set, so part of every difference was a
difference in who was ranked.

### Survivorship, the free half: the registered test of Size's 2012-2019 lead (2026-12-03, owner-run)

`only-size-extended`, registered in `registry.yaml` under `universe_tests:` and pushed (`6440b75`,
amended `21d12f5`) before any extended input existed. The extended months add the departed
member-months free data covers - 5,675 of 91 symbols admitted by five written clauses, 5,653 rows -
to their own folder, `cache/v2_metrics_extended`; every one of the 32,644 current rows is carried
over with identical metrics, and scored coverage of 2012-2019 rises from 65.8% to 77.4%.

| | Current months | Extended months | Change |
|---|---|---|---|
| Size's lead over the baseline, per month (96 months) | +0.030 (t 2.11) | +0.003 (t 0.19) | -0.027 (t -4.67; -0.039 to -0.016) |

**Reading, fixed beforehand and one-sided:** "consistent with survivorship, NOT confirming" - the
acquired members (51.5% of the gap) are still omitted and lean the same way. **The registered
prediction (+0.014 to +0.024) was wrong.** Nothing was adjusted after the result. A *Backtest
observation* under rule 5: it moves no weight. What it settles: the one 2012-2019 difference that
came nearest the pass bar is not to be quoted as a finding in either direction. Full record:
`research/2026-10-20-free-survivorship-sources.md` section 10; `research/experiments/RESULTS.md`
"Universe tests"; `tests/test_extended_universe.py`.

## 0.14, the three input definitions settled against the filings (moved out of `CLAUDE.md` 2026-10-30)

All three were proposals to change what a metric is computed from, all three were answered with a
measurement, and all three shipped a **display-only** row instead. `CLAUDE.md` keeps the verdict
and the section a reopening must answer; this is why.

**Capex: the lease-purchase subtraction was REFUSED, 2026-10-15.** Yahoo's capex row adds
intangibles and finance-arm lease assets, so it is different from the filings *by construction*.
The proposed rule would have kept a captive finance arm's operating cash flow and its debt while
dropping its capex - GM's own 10-K starts from *automotive* operating cash flow of **$18.7B**
against the consolidated **$26.87B**. Any such rule also puts **9.9 composite points** on the
weekly SEC cache, which scoring deliberately never reads. What shipped: the FCF-yield row
decomposes the capex figure from the company's own filings (claim `drilldown.capex_lease_note`,
`tests/test_capex_lease_note.py`). Reopening must answer section 5.7 of
`research/2026-10-14-capex-definition.md`.

**Operating income: keep the source's "Operating Income" row, 2026-10-15.** It is as-reported
less the source's "Special Income Charges", and the "Total Operating Income As Reported" row
equals the filings **374 of 374**. Rouen, So & Wang (2021) on persistence and MSCI's practice both
support the pre-special-items figure for ROIC and EV/EBITDA, so its disagreement with the filing
is the definition, not a defect. Do not "fix" it by switching rows or to the filings.

**Earnings yield: scoring it on "Normalized Income" was REFUSED, 2026-10-16.** The research is
good (Rouen, So & Wang 2021, persistence **0.810 against 0.637**) but the input cannot be put on
one basis. At the four-quarter window the engine sums, **23 companies have no normalized figure at
all** (Amazon, Bank of America, Berkshire, Boeing), which re-creates the fallback-cohort defect
`factor_engine.py:2094` records Phase 13 fixing *in this very metric*; and **8 of the 18 fallback
companies whose figures are known carry annual one-offs worth 10%+ of net income** (Boeing 434%,
General Mills 2,193%), so the change would remove the small distortions and keep the largest.
Reading "absent" as zero is false for 70 companies. What shipped: the earnings-yield row says what
one-off charge is inside the figure, from the company's own filings (47 of 501 stocks; **37 of
those 47 tag one in every one of their last four fiscal years**) - claim
`drilldown.special_item_note`, `tests/test_special_item_note.py`. Reopening must answer section
8.6 of `research/2026-10-15-earnings-definition.md`.

**The agreement measured 2026-10-14** (`research/2026-10-14-yahoo-vs-sec.md`), rebuilt from SEC
XBRL for the same quarter: within 0.5% for **99.8%** of companies on total assets, **98.8%** on
operating cash flow, **97.9%** on equity, **94.3%** on net income, **88.5%** on revenue. The
larger disagreements examined are definitional - bank revenue, minority interests, excise taxes.

## 0.13, experiments 14-18 (moved out of `CLAUDE.md` 2026-10-30)

Six more after the thirteen below, each with its note and its entry in `plan/factor-lab.md`.
Seventeen in all as of 2026-10-20, **145 of 217 figures within tolerance**; eighteen as of
2026-11-02, **148 of 220**; nineteen as of 2026-11-06, **152 of 227**.

| # | Paper | Result |
|---|---|---|
| 14 | Cooper, Gulen & Schill 2008, asset growth | 13 of 24; by market value it has earned about nothing since 2003 (`research/2026-10-19-lab-asset-growth.md`) |
| 15 | Jensen, Kelly & Pedersen 2023, their own 153 factors | 10 of 10. **Its data is CC BY-NC 4.0 - teaching page only, never anything that trades** (`research/2026-10-20-lab-jkp.md`) |
| 16 | size inside each profitability fifth | 10 of 17; Size's pre-registered rule **not refuted**, which is what kept the weight at 5% |
| 17 | Piotroski 2000 on Open Source Asset Pricing's published portfolios | 1 of 4, the miss explained by the decile cut of a ten-value score (`research/2026-10-20-lab-osap.md`) |
| 18 | Chan, Jegadeesh & Lakonishok 1996, analyst revisions, on OSAP's `REV6` deciles | 3 of 3 within tolerances committed before any REV6 return was read (`4e1f6a7`); the Revisions category's first rerun. Since 1993 0.90% a month equally weighted (t 4.54), 0.50% by market value (t 1.79). Figures from the NBER working paper, the published table not obtained. **No weight proposed; second-read 2026-11-02** - every reference figure exact, every measured figure reproduced without `factor_lab`, the pre-registration verified; nothing on the page changed (`research/2026-11-02-lab-revisions.md`, "Second reading") |
| 19 | Mohanram 2005, the growth score among low book-to-market companies, on OSAP's `MS` groups | 4 of 7 within tolerances committed before any MS return was read (`4a55141`); a null matches 3, as the record predicted. **The Growth category's first rerun**, and it corrects the lab's own table, which had said this paper could not be rerun on free data. A discrete signal is not in the decile sets, and the library pools scores 6-8 and 0-1 exactly as the paper does, so its six portfolios *are* the paper's six groups. Strong end 16.5% a year against 17.4%; weak end **+3.2% against -4.0%**, so the gap is 13.3% (t 4.96) against 21.4% - the whole shortfall is the losers the public construction does not find, which the paper itself says is where its effect lives and is the half a long-only screener cannot use. **It survived its sample**: 5.0% a year since 2002 (t 2.3), 6.0% by market value since 2007 (t 2.2). Figures from the accepted manuscript; the version of record not obtained. **No weight proposed**, and the open Growth question (composition, not weight) is sharpened in the note's section 6 (`research/2026-11-06-lab-mohanram.md`). **Not yet second-read** |

**Every new experiment needs a second reader before it counts as checked** (`OWNER_FOCUS.md`,
2026-10-20 item 2). The 2026-10-23 13:00 session did that for 16 and 17: all 21 reference figures
exact, every measured figure reproduced.

## The four weight questions the lab raised, and how each was answered

The reasoning, moved out of `CLAUDE.md` 2026-10-30. The *answers* and the tests that hold them
stay there; this is what a session should read before reopening one.

**Question 1 - Growth 13 -> 10 / Quality 22 -> 25: REFUSED 2026-10-13**
(`research/2026-10-12-growth-category.md` section 10). Net growth exposure is monotonic in the
weight, crosses zero at **13.5**, and is within 0.05 of neutral only over **11-16**, because
Growth is the one category running against the rest (**-0.388** against the mean of the other
seven). If growth earns nothing the supported exposure is zero, and 13 points is what delivers it:
**cutting an unrewarded-but-offsetting category's weight does not remove a position on growth, it
takes one.** The open Growth question is **composition, not weight** - `revenue_growth` against
`asset_growth`, and whether growth in profitability belongs in Quality (note section 11).

*2026-11-02 - the neutrality was one run's.* The exposure at 13% drifted from -0.009 to +0.058 over
fifteen published runs; the neutral point moved from 13.5 to about 10 while Growth's structural
role (-0.342 against the rest) and the slope (+0.018 a point) held. The 11-02 run was refused by
`test_the_ranking_really_is_close_to_growth_neutral`, the gate working. The weight did not move -
re-fitting it to a point that moved four points in three weeks is a rule to design, not a weight
to set - and the methodology page's "sits close to neutral, leaning neither way" became a dated
statement of the drift (that test replaced by tests of the new sentence; the old one in
`claims.FORBIDDEN`). How to hold the exposure is an open proposal:
`research/2026-11-02-growth-exposure-drift.md`.

**Question 2 - Momentum's weight: KEPT**
(`research/2026-10-12-value-and-momentum-among-large-companies.md`). Large-company value was never
reliable on book value and is better supported on the earnings and cash-flow measures this
screener uses; large-company momentum is strong in every published sample and flat on public data
since 2000. Lab and literature disagree, so the weight stands.

**Question 4 - Size stays at 5%, 2026-10-20** (`research/2026-10-20-size-weight.md`, 703 lines,
13 sources). No unconditional size premium among large companies - Fama & French (1992) *JF*
47(2) Table II, Fama & French (2008) *JF* 63(4) Table IV, Alquist, Israel & Moskowitz (2018)
*JPM* 45(1) - but the within-sector small tilt beside Quality is documented practice (MSCI
Diversified Multiple-Factor May 2022 2.3-2.4; FTSE Russell Global Factor Ground Rules v8.8;
Dimensional), and it is one of the counterweights holding the ranking growth-neutral. The trigger
to reopen it is **lab experiment 4b**, with its refutation criterion written in the note.
Confirmed by experiment 16 and second-read 2026-10-23.

**Questions 3 and 5 are open Mondays.**

## 0.13, the lab's first thirteen experiments

Chronology as of 2026-10-15; `plan/factor-lab.md` is the live queue and `lab.html` the result.
Thirteen experiments, **111 of 162 figures within tolerance**.

| # | Paper | Result |
|---|---|---|
| 1 | Barroso & Santa-Clara 2015 | 13 of 14 within, one marked outside |
| 2 | Daniel & Moskowitz 2016 (behind the momentum regime rule) | 9 of 15; misses traceable to the paper building its own portfolios |
| 3 | Fama & French 2015, five factors | 20 of 21 |
| 4 | Fama & French 1992, size | 3 of 11 - the first that mostly **fails**, because the paper's sample is a different set of companies; published that way |
| 5-7 | volatility, earnings yield, market beta | generic sorted-portfolio layout (`factor_lab.SORTS`, `kind: "sort"`) - a new sort is a record and a file entry, no page work |
| 8 | the factors among large companies (`kind: split`) | value, investment and momentum about half-size there; profitability is the one that holds |
| 9 | Israel & Moskowitz 2013, the largest fifth | 5 of 12, the four largest-fifth figures all matching |
| 10 | Novy-Marx 2013, profitability | shipped 2026-10-15 |
| 11 | Lakonishok, Shleifer & Vishny 1994, cash-flow yield | 11 of 11 |
| 12 | Sloan 1996, accruals | 6 of 11; the direction reproduces at half the size |
| 13 | Asness, Moskowitz & Pedersen 2013, value and momentum together | 7 of 10, with a new `combo` layout |

**Read `research/2026-10-12-factor-lab-findings.md`:** the first three results weakened after
their samples ended, and value and investment are largely one bet. Neither is a reason to move a
weight; both are research questions for a Monday.

**Constraints kept in `CLAUDE.md`:** the lab never justifies a parameter by itself; tolerances
before the comparison; a failed replication is published; five things move together; the route to
a weight is the plan's "From the lab to the weights"; Growth's 13 and Momentum's weight both
stand, for the reasons in their notes.

## 0.10, 4, 8 - the short ones

**0.10's measured coverage, 2026-10-08** (`research/measurements/2026-10-08-equation-coverage.py`,
re-measure rather than trusting it): of 29 weighted metrics **15 carry an exact equation (58.0% of
composite weight), 5 an inexact one (19.5%) and 9 none at all (22.6%)**. Of that 22.6%, Piotroski
(3.30%) and Beneish (1.54%) already list their signals and indices, so the genuine gap is the
seven history-based metrics - 17.8%. Parts (a)-(d) were built 2026-10-09 (owner-run) and
smoke-tested live on AAPL, JPM and NVDA to 4dp, publishing `_ja_*`, `_beta_cov/_var`, `_vol_sd`
and the surprise metrics' four quarters (`eq4`) from the engine. `scoring_schema` is 4.

**4's residual - DONE 2026-10-09 (owner-run).** The What Changed panel opens with a run-level
overview (`run_overview.py`, claim `history.run_overview`): who moved past the noise threshold,
which categories the movement came from (weighted, direction-free), how many of the top 25 held.
Its pair, Reporting Soon, shipped 2026-10-08. The 2026-08-10 owner directive's pieces are all
built.

**8. Test isolation - DONE 2026-10-09 (owner-run).** A per-test write detector found exactly three
tests writing published files; all three now use `tmp_path` or the committed universe, and
`conftest.py` is a tripwire that restores the files and **fails the session** if any test writes
one.

## The four ->red rows (moved out of CLAUDE.md's settled table 2026-11-19)

Merged in CLAUDE.md into one row, `premise->red`, on the owner-delegated decision 5 of
`research/2026-11-19-fresh-eyes-review.md`: each had been written after the one before it fired, and
together they were ~4,000 words every session read first. Verbatim, as they stood:

```text
| data->red | **The data loop can turn `main` red with no commit touching code**, because it republishes the payload every weekday and a test can be pinned to one morning's data. So: **a test that reads the published payload asserts its own premise** - never which stock, run folder or ticker today's data happened to behave a certain way for (2026-10-30, `tests/test_unscored_members.py` named the two stocks the previous morning's fetch failed; 2026-10-28, `tests/test_investor_profiles.py` read the *newest* `runs/` folder rather than the run the payload names). **A browser test in the publish gate opens a stock by name only through `tests/examples.py`** (2026-11-04: EXPE, APA, HST and BBY were named in four gate modules, so an index change would have discarded every night's data; JPM and MSFT stay, because their tests assert what only those companies are; `tests/test_browser_examples.py` is the tripwire). And the runner takes **gate 1's baseline before invoking the session**, with the same command resolved once, so the log can say how many failures were new and how many inherited. The baseline publishes nothing and **never softens the gate**: nothing merges onto a red `main`, and an inherited failure is still that session's work, ahead of its focus. **A check registered on a claim also runs in the 02:00 publish gate, where failing discards the night** (2026-11-03): it must hold on every good run - no count floors (coverage is `check_run_health`'s), a clamped or missing value handled, and the generator's own construction mirrored rather than recomputed from files it never read. **A premise is not asserted until it is asserted** (2026-11-06, which discarded a run on both halves of this row at once): the holdings-strip test checked `n == len(rows) == rows[-1].Rank and rows[0].Rank == 1` and then read `rows[299]` as rank **300** - all three facts are true with **ties present**, and the composite is rounded to 2dp before ranking, so the ranks are not contiguous and that row was #300 on 11-05 and #299 on 11-06. **Take a rank from its row, never from a list position.** And "a clamped value handled" is not only the check's job: `price_target_upside`'s row *printed* `(target − price) ÷ price = +100.0%` for a stock whose figures give +150.9%, so the check was right that the page did not add up and wrong about which side was broken - **when a data-dependent gate fails, ask first whether the claim is false**. **The premise can also be a fact about the index** (2026-11-10, which discarded a healthy run - 499 scored, Spearman 0.989, HEALTH: PASS): the Reporting Soon check ran `advice_terms_in` over the whole rendered panel, and **Best Buy Co., Inc.** entered the fourteen-day window that morning, so the ban matched `Buy` in a company's legal name. The page was right. **The advice ban is on this project's prose, not on the index's membership** - a check over rendered text masks the data's own proper nouns first (`stock_summary.without_data_names`, `tests/advice_ban.data_names`), and `tests/test_advice_ban_scope.py` is an AST sweep that fails the next naive one, following a bare name argument back to its assignment so a local variable cannot defeat it. Measured: Best Buy is the **only** name in the universe that trips the ban, 1 of 998 names and tickers, which is why a check written weeks earlier fired on the fourth window it could have. And **a masking helper that silently masks nothing reads as covered** - the first version read `window.D`, which the page does not have (`const D` is script-scoped, like `CTX_LOADED`), so `data_names` now refuses an empty list rather than returning one | `tests/test_gate_ordering.py` (the baseline block may not merge/push/tag/Stop-Run; the attribution block may not alter the verdict), `tests/test_browser_examples.py`, `tests/test_advice_ban_scope.py` |
```

```text
| cache->red | **The sibling in the code loop: `main` turns red because a gitignored cache the data loop refreshes has moved.** 2026-11-10: all 32 research-engine ledger rows went stale with no commit touching any of the nine `RESULT_PATHS` files, because `content_hash` hashed all five `DATA_SOURCES` and the 02:00 run rewrites `data/sec/pit/facts.parquet` **weekly** (`sec_fundamentals.FACTS_MAX_AGE_DAYS = 7`). Measured: of the seven parts, `sec_facts` alone moved; `month_files` was identical. The filings reach a row only through the monthly records, which `month_files` already hashes - `backtest_v2._load_facts` reads them at *build* time, and the only source read at *run* time is `v2_daily`. So no number could have changed, and the remedy the failure prescribed (a ~27-minute rerun) re-stamps the rows while reading byte-identical inputs. Confirmed afterwards: **32 ids, 27,225 statistics, 0 differences** (`research/measurements/2026-11-10-filings-cache-rerun-moved-nothing.py`). The verdict now reads `v2_experiments.DECIDING_PARTS`; every source stays in each row's `content_parts`, reported and never alarmed on. This is `provenance_note`'s rule from 2026-10-18 one layer down: **flag on the thing that can change a number, not on the thing that merely moves.** Move a source back into the verdict the moment an experiment starts reading it | `tests/test_ledger_is_level_with_the_code.py` (a run-time source still stales every row; a build-only one does not but must still be recorded; a rebuilt or added month still stales everything) |
```

```text
| clock->red | **The sibling: a test whose premise is what the clock said when it ran.** Three red gates in three weeks, each fixed in its own file and the lesson transferring nowhere - a tolerance tighter than a day of rounding drift (2026-10-11, 23:25), a cache fixture stamped with a day the market never opened (2026-10-17, the first Saturday session), and a scenario that could not reach its own skip branch on a weekend (2026-10-31). Every `.now()`/`.today()`/`.utcnow()` in a collected test module now carries a `# clock: <reason>` note saying why the verdict is the same whatever the clock says, or the suite fails. **The better answer is not a note: take the date from a fixed, parametrized day** - which is what both weekend faults now do | `tests/test_tests_do_not_read_the_clock_unguarded.py` |
```

```text
| paint->red | **The third sibling: a test whose premise is that the page has stopped changing.** `generate_dashboard`'s `sheetPrewarm` lays the top stock's sheet out unseen once the page is idle, through `renderSheet`, which rewrites `#modal-context` - so a test that renders synthetic context and reads it back in a *second* `page.evaluate` can read another stock's panel. That is the 2026-11-05 flake: one failure in a gate-1 baseline, never reproduced in 8 runs, the cause measured in `research/measurements/2026-11-05-prewarm-clobbers-the-panel.py`. Production is right (a reader's `openStockDetail` stops the pre-warm), so the rule is for the harness: **a browser test that writes into the sheet without opening a stock calls `tests.sheet_warm.settle(page)` in its fixture**, and a sweep fails the next module written without it. Exercise such a helper on a **pending** pre-warm - settling a finished one passes whatever it does, which is how a no-op version first got through | `tests/test_sheet_warm_is_settled.py` |
```

## 0.14, the filings cross-check - the record (moved out of CLAUDE.md 2026-11-19)

Verbatim as it stood in CLAUDE.md "Current priorities" on 2026-11-19; CLAUDE.md keeps the rules.

**0.14. The inputs against the companies' own filings (opened 2026-10-14, owner-run).**
`research/2026-10-14-yahoo-vs-sec.md` measured the agreement; **three input definitions are
settled and the reasoning is in `DECISIONS.md` "0.14, the three input definitions settled against
the filings"** - capex's lease subtraction REFUSED, operating income kept on the source's
pre-special-items row, earnings yield kept on net income as reported. Each shipped a
**display-only** row in its place, and each names the section a reopening must answer first. Do
not reopen one without reading that entry.

What is still open is the check itself. `sec_crosscheck.py` (offline, read-only) runs in the data
loop's health check as a **note**: per-field counts every morning, and an `ATTENTION -` line,
surfaced in the brief, when any field disagrees by over 10% for more than **25** stocks
(pre-registered; that day's counts were 0-13). Market value (market cap / price) against the filed
share count has its own line of **60** (22 over 10% on 2026-10-14: splits after the filed quarter,
partnership units, filers' tagging errors). **The pre-registered re-run of 2026-11-16 was NOT met** (2026-11-17,
`research/2026-10-14-yahoo-vs-sec.md` section 6): total assets stayed at 0 and equity at 1-2 on all
18 runs, but operating cash flow went 1, 3, **8, 9, 10** from 2026-11-03, so nothing was promoted.
The cause was ours: **15-17 stocks whose quarterly statement lacks a quarter are scored on the
annual statement, and their figures were dated by the newest quarter**, so the check compared
fiscal 2025 with a different twelve months (and the "period behind the filings" note read 0 for
exactly the stocks it was built for). **A statement's date is now the period end of the statement
the figures were read from** (`_annual_instead`, `tests/test_annual_instead.py`, claim
`drilldown.annual_instead`) - keep it that way. **Re-registered:** on the first data run on or
after **2026-12-15**, re-run `research/measurements/2026-11-17-filing-crosscheck-range.py` over the
runs from 2026-11-18; the same three fields become a gate at 25 only if each stayed at or below 5
on every one. **Two things it left open, neither to be acted on without research:** those stocks'
figures are up to three quarters old (`research/2026-10-29-ttm-fills-the-empty-quarter.md` section
5.5 holds the narrow pre-registered alternative), and **DexCom's 2026-09-30 quarterly cash-flow
column holds a nine-month cumulative figure** (four-quarter sum $2.209bn against $1.414bn filed,
rank 8). **That one was measured the same afternoon**
(`research/2026-11-17-ytd-in-a-quarterly-column.md`): 3 of 2,300 quarterly columns are
year-to-date figures, 1 inside the twelve months scored; **nothing the source returns can
recognise one** (the best statement-only rule raises 62 false alarms for the one true case, and
the source's own trailing figure repeats the error), while an identity among three *filed*
figures does, exactly - 8 of 10,446 stock-days, all DexCom. So the two rows that read operating
cash flow now say so (`srcn`, claim `drilldown.ytd_column_note`; **its own key, never `cavs`** -
each `cavs` note's publish-gate test compares the whole dict). **The score is not corrected**:
whether a filing may act on one field of one stock is that note's proposal, **WAITING until
2026-12-15** on four conditions written in advance (section 7; the brief's "Coming up" carries
the date) - do not build it early, and do not build a statement-only detector at all.
**2026-12-15 (06:00), both dated items applied as written.** (i) The range table's rule is **met**:
over the 27 runs from 2026-11-18 (17 from the logs, 10 rebuilt from git's payloads because the logs
before 11-30 are pruned, checked against the committed briefs' within-0.5% counts) total assets,
equity and operating cash flow peaked at 0, 1 and 1 stocks over 10%, so those three are now a
publish gate at 25 (`check_run_health.CROSSCHECK_GATE_FIELDS`, `tests/test_sec_crosscheck.py`;
`research/2026-10-14-yahoo-vs-sec.md` section 8). (ii) The DexCom proposal is **DECIDED (a)**: the
signature history - fixed first, since it read `dashboard_data.js` alone and `inp` had moved to the
detail shard on 2026-11-20 - fired on DexCom alone across 42 pages, so condition 1 fails. The
transferable half is the 2026-11-09 lesson again: **a measurement script written before a shard
split silently reads "no data" after it** - fold the shards in any script that reads a published
page's `stock_detail`.
**Three things the 2026-11-18 synthesis added**
(`research/2026-11-18-synthesis-what-the-screener-knows-about-its-inputs.md`): **(1) a caveat names
the statement, column or field that is impaired, never the company** - "Its filings are flagged
stale" was printed for 27 stocks that morning and all 27 had a newer filing on record, because
the flag ages the income statement the score *read* (the sentence and the "Statement age" badge
now say so; when a change moves a population into an existing flag, re-read the flag's sentence
for that population). **(2) The check cannot see 20 companies** - fourteen utilities, five REITs
and Citigroup have nothing in the SEC's `companyfacts` filed since May or earlier, with the cache
"0 days old"; the health line and the brief now print that count every morning
(`sec_crosscheck.no_recent_filing`, a count, never an ATTENTION line), and the 2026-10-14 note's
section 7 tells whoever applies the 12-15 rule. **The cause was found the same afternoon and
fixed for 19 of the 20** (`research/2026-11-18-combined-filings-under-a-co-registrant.md`): since
mid-May the SEC holds a jointly filed 10-Q's facts under one of the *other* registrants on it (a
subsidiary, an operating partnership - a different one from quarter to quarter), so
`sec_fundamentals.refresh_companyfacts` now follows a gap of over 150 days between a company's
periodic filings to its co-registrants' records, **only for a filing the listed company leads**,
taking only that accession's facts. 41 filings for 23 companies on the first refresh; the count
reads **1** (Citigroup, which files alone - unexplained). The refresh's log names every company
still gapped; **read that line in February 2027, when the first combined 10-Ks arrive.** **(3) 26 stocks are scored on last fiscal year's
flows** because the source's quarterly table has a hole; scored net income is below the filed
twelve months for 15 of 18 comparable (median absolute gap 32%). **Sized, not acted on** - it is
the same question as DexCom's at 26 times the size, and a Monday is queued ahead of 12-15
(`COMING_UP`, 2026-12-07). Do not patch it with a filings fallback (refused 2026-10-15, section
3c). Each stock's Data
Provenance panel shows the same check (`stock_detail[t].xchk`,
`generate_dashboard._attach_filing_check`, claim `drilldown.filing_check`): which inputs agree
within 2% with the filing. **Display-only** - a test fails if `xchk` or `sec_crosscheck` appears
in a scoring module.

## Moved out of CLAUDE.md, 2026-11-20 (retrospective)

CLAUDE.md had grown from 959 to 1,089 lines since the 2026-10-30 retrospective. Each block below is verbatim as it stood there; CLAUDE.md keeps the constraint it imposes. Two of them were also stale: weight question 3's proposal and the growth-drift proposal were named OPEN after they were decided (2026-11-04 and 2026-11-03), and the improvement-engine section still said "6 rows but 2 effective" at `1m` (54 and 5 on this date).

### Rule 8 - why the evidence line reads 1m, and why the roadmap line has an age

   The evidence-base line would have read "3 rows, newest 2026-02-22" on every
   session from February to 2026-08-21, while the data loop ran successfully
   every weekday. Nobody wrote it down, so nobody noticed it had stopped
   moving.

   **Read it at `1m` and nowhere else** - corrected 2026-09-18, because the
   tripwire had quietly stopped being able to fire. Sessions were reporting the
   whole file: "44 rows, newest 2026-09-10". Both numbers rise every single
   weekday, because the `1w` horizon gains a row per run date as it ages. But
   `1m` is the optimization horizon and the one the engine's gate reads, and on
   2026-09-18 its newest `run_date` was **2026-08-14** - unmoved for six
   consecutive sessions, every one of which logged a newer date. A tripwire
   wired to a number that cannot stand still is decoration.

   **The condition that replaces "has it moved":** the newest `1m` `run_date`
   must be **within 40 days of today**. In steady state the lag is 30-33 days -
   the 30-day horizon plus a weekend - so 40 tolerates a week of missed runs
   and fires on anything worse. It reads 35 days today, which is the
   2026-08-15..08-19 outage still working through the pipe, not a fault.
   **If it exceeds 40, finding out why is that session's work, whatever the
   rotation says.**

### Rule 8 - why the roadmap line carries an age

   The roadmap line is there for the same reason, added 2026-09-04. Between
   2026-08-25 and 2026-09-03 nine sessions all produced real work and **not one
   north-star item shipped** - seven correctness fixes, a research note and two
   pieces of infrastructure, every one of them defensible on the day. Priority 4
   is an owner directive from 2026-08-10 and nobody had written down how long it
   had been sitting there. Defect-fixing will always look more urgent than
   product work; writing the age down is what makes the trade visible at the
   moment it is being made.

### Rule 10 - the 2026-09-25 overview regression

   **`SCREENER_OVERVIEW.md` is also generated** - added 2026-09-28, because
   this list not naming it cost the project a live regression. It is written by
   `build_screener_overview()` in `run_screener.py` (step 11) on **every full
   run**, so the 02:00 data loop overwrites it five mornings a week. On
   2026-09-25 a session corrected four false statements on the public
   methodology page by editing the markdown, shipped 14 passing tests that read
   the markdown, and the 2026-09-28 data run reverted all four and published
   them - including a fetch-failure rate the same session had measured at **0 of
   9,036** and the page put at "10-25% of tickers". Edit the generator, then
   regenerate.

   **Assert claims against the generator's output, not the committed file.**
   That is the general lesson and it is what made the 09-25 tests unable to see
   this: a test reading a generated artifact passes on a hand-edit and says
   nothing about what the next run will publish.
   `tests/test_overview_is_generated.py` does it the other way round and
   includes a tripwire that fails if the committed file drifts from the
   generator at all.

### Rule 11 - the 2026-08-29 register-tasks episode

    The 2026-08-29 session found and fixed the logon-trigger collision, then
    stopped short: it registered a stagger in the versioned script but left
    `powershell -ExecutionPolicy Bypass -File scripts\register-tasks.ps1`
    for the owner to run by hand, because `register-tasks.ps1` unregisters
    both tasks before re-adding them and a failure partway through would have
    left the machine with neither. That caution was reasonable but the
    conclusion was wrong: run it and immediately re-read both tasks' triggers
    with `Get-ScheduledTask`/`Get-ScheduledTaskInfo` to confirm the change
    took, the same as re-running the test suite after a code change. It is
    idempotent, so a bad outcome is fixed by running it again, not by asking
    someone else to.

### Ship gates - why the runner merges (2026-09-02)

**You push your branch. `nightly-screener.ps1` merges to `main`, and only after
re-running all four gates itself** (changed by the 2026-09-04 retrospective).
Until then the session merged and pushed `main` as its own last step and the
runner re-checked *afterwards*, which made the gates an audit rather than a
precondition: on 2026-09-02 a session published at 06:24:22, the independent
test run failed two minutes later, and `scripts/revert-bad-merge.ps1` had to be
written to undo a commit already live on the public site. That script stays as
the second line of defence. It should now never have to fire.

### Gate 1 in parallel - the 2026-10-26 measurement

**Gate 1 runs in parallel since 2026-10-26** (owner-run night): `scripts/run_tests.py` adds
`-n auto` (pytest-xdist, pinned in `requirements.txt`) and runs the exact serial
`python -m pytest tests/ test_screener.py -q` where xdist is not importable, or when xdist itself
could not run the suite (pytest exit 3/4 - not a verdict). A failing test is never retried; the
verdict is pytest's exit code. Measured on the combined tree that night: **3,248 passed, 1 skipped
in 1:51 parallel against 6:09 serial** (7:19 at the start of the night). **A runner never needs a
plugin to reach a verdict.** The `conftest.py` tripwire covers xdist: the controller snapshots
before any worker starts, every worker checks against it, the controller restores.
`tests/test_parallel_suite.py`.

### Gate output kept on failure (2026-11-04, 11-05)

**On failure the work is not lost and not forgotten** (2026-11-04): a failed gate 1 or 5 saves its
whole output beside the run log (`logs/nightly-<stamp>.gate1.txt` / `.gate5.txt`), and every later
session's health line names any `origin/nightly/*` branch holding commits `main` lacks
(`health_numbers.held_back`), which the prompt makes that session's first job. That morning a
gate-5 failure that never reproduced kept a finished decision off `main`, and the log said only
"FAIL  check_published_claims". **Since 2026-11-05 a red gate-1 *baseline* keeps its output too**
(`.baseline.txt`, on both red branches, at WARN because the baseline decides nothing) - the same
gap one level up, and it cost the 13:00 session that day most of an hour: it was handed one test
name from a browser module, with no assertion and no traceback, and the same command on the same
commit reported 3,976 passed seven minutes later. **A red baseline is still that session's first
job** - but read the transcript before you go looking, because an unreproducible one is a flake and
`main` is green. `tests/test_gate_ordering.py`.

### Gate 5 - the 2026-10-12 first-paint episode

**The four gates cannot see a generator change - run `python scripts/rehearse_publish.py` when
your diff touches one** (added 2026-10-12). Gates 1 and 3 read the *committed* `index.html` and
payload, which only a full run rewrites; a change to `generate_dashboard.py` or the methodology
generator alters what the 02:00 loop publishes next without altering anything the gates look
at. That evening an owner-run session passed all four gates eleven times while the regenerated
page sat 8 elements over its first-paint budget - the 06:00 baseline would have been red for a
reason no gate had shown. The script regenerates the page from the newest full run with the
working tree's code, installs it, runs the tests that read it plus the data loop's claims gate,
and restores the published files byte for byte. `tests/test_rehearse_publish.py`, 5 tests.
**Since 2026-11-02 the runner enforces it as gate 5** (`--changed-since $BaseSha`): any branch that
changed more than prose (`*.md`, `*.txt`) is rehearsed before gate 4, a failure keeps the work off
`main`, and "no full run to rehearse from" (exit 3) is a warning, never a failure. Still run it
yourself - a session that hands the runner a red rehearsal has wasted the day.

### Gate 3 - how it became a real parse

**Gate 3 became a real parse on 2026-09-18, on both publish paths** - it had
claimed "`dashboard_data.js` parses" while only regex-matching the first line
against a size floor, and a payload truncated to 50% is 2.5 MB, opens with the
expected assignment, clears every check both loops had, and renders a blank page.
**Since 2026-10-16 it covers `dashboard_context.js` too**, which had been published
to the live site every weekday since the 2026-10-08 split with no size floor, no
parse and no header check on either path. The tripwire is general now: **every `.js`
file in `data-run.ps1`'s `$DataArtifacts` must be named in both runners' check
specs**, so a third payload file cannot repeat it.
`tests/test_payload_parse_gate.py`, 19 tests.

### The data loop's tests - the 2026-09-28 regression

**That last one closed gate 1's missing counterpart, 2026-10-02.** The data loop
ran **no tests at all** while regenerating and publishing `SCREENER_OVERVIEW.md`,
the public methodology page. On 2026-09-28 it reverted four corrections shipped
three days earlier and published them - including a fetch-failure rate the same
session had measured at 0 of 9,036 and the page put at "10-25% of tickers" - and
left the tree red, so the next session's gate 1 failed at baseline. Measured at
that exact commit: `pytest tests/test_overview_claims.py` reports **12 failed, 2
passed in 0.36s.** The evidence to refuse the publish was already committed; the
loop publishing never asked for it.

### Claims gate membership - the 2026-10-16 measurement

**Its membership is derived from `claims.py`, not listed - 2026-10-16.** The
hand-kept list had the defect the gate was built to fix, one level up: **15
modules holding 64 of the register's own `checked_by` checks were outside it**,
including all eight `context.*` claims, so the loop publishing the page did not
run evidence this project had already written down. `module_paths()` is now the
curated `MODULES` **union every module any claim names**; a registered claim whose
check this gate never runs is impossible by construction. Measured: 916 tests in
92s, from 237 in 15s; **1,576 tests in 71s on 2026-10-26, run with `-n auto` where pytest-xdist
is importable** (same modules, flags and exit codes; the serial command where it is not, or on
pytest exit 3/4; the PASS line names the mode). The two browser modules are in it deliberately - they are
the data loop's missing counterpart to `scripts/rehearse_publish.py` and check the
page *as regenerated*; they skip loudly without Chromium, so they cannot jam it.
`EXCLUDED` is the named, printed place for a check that genuinely cannot run
unattended - it is empty, and emptying it quietly is not an option.
`tests/test_published_claims_gate.py`, 26 tests.

### Repo growth - the 2026-09-18 measurement

**Repo growth was measured 2026-09-18 and is a non-issue - do not "fix" it.**
This paragraph used to warn that a ~3 MB payload changing every run adds
"roughly 60 MB/month of poorly delta-compressing JSON", and suggested
downsampling the payload or committing data less often. Nobody had checked it
in the six weeks it stood. Measured: 40 versions of `dashboard_data.js`
totalling **151 MB raw** cost **14.3 MB in-pack** - **0.36 MB per version**,
about a 10x delta ratio - and the entire repository packs to **34.6 MiB**. At
21 weekday runs that is **~7.6 MB/month, not 60.** Acting on the old number
would have cut the payload a reader depends on to save nothing.

What *was* real: git had never repacked, so 1,301 loose objects and 4 packs
occupied **99.5 MiB** on disk against 34.6 MiB of content. Loose objects carry
no delta and git's own `gc.auto` threshold of 6,700 was most of a year away at
~30 objects a run. `data-run.ps1` now runs a non-fatal `git gc --auto` at
`gc.auto=200` after publishing. Re-measure with `git count-objects -vH` before
believing any future claim here. This is what accumulates the evidence:
forward returns, live ICs, dispersion history. Without it, methodology can
never learn.

### Improvement engine - the 2026-08-24 evidence-base fix and a stale count

**The evidence base grows again as of 2026-08-24.** `live_ic_history.csv` had
held 3 rows, all horizon `1w`, all February 2026, through every successful data
run for 183 days, because `record_run_snapshot()` never called
`compute_live_ic()`. It now does, for all three horizons, and the history is 23
rows across `1w`/`1m`/`3m`. See priority 0 above.

**Read the count that matters.** The gates read *effective* (non-overlapping)
observations, not rows. `analyze_ic_trends()` returns both: `_n_observations`
is the effective count, `_n_raw_observations` the row count. At the `1m`
optimization horizon there are currently **6 rows but 2 effective
observations**. Quote the effective number in the log; quoting the row count is
how this went wrong the first time.

### T0b - fixed

**T0b is FIXED.** Coverage counts only metrics that carry weight (28 generic, 25 for banks;
`factor_engine.weighted_metric_sets`), so a weight-0 candidate cannot move a composite, and the
coverage filter that excludes thin stocks reads that same number.

### 0.11 - the first 1m readings (now past)

`plan/context-layer.md` "CLOSED 2026-10-20"). **The one remaining item is time, not work** - do
not count it as deferred: each signal's first `1m` reading arrives with the **2026-11-09** run
(the skew's about 11-16) and the engine's gate of 8 effective observations is about mid-2027;
read the brief's `context_eval` line. Three constraints survive it, beyond settled row "ctx":

### 0.13 - the lab's count and second readings to 2026-11-07

**Nineteen experiments as of
2026-11-06, 152 of 227 figures within tolerance**; the per-experiment record is in `DECISIONS.md`
("0.13, the lab's first thirteen experiments" and "experiments 14-18", which now runs to 19).
**All eight categories now have one** - Growth's arrived 2026-11-06 (Mohanram 2005 on Open Source
Asset Pricing's `MS` groups) and corrected the lab's own claim that it could not be rerun on free
data. Every new experiment needs a **second reader** before it counts as checked
(`OWNER_FOCUS.md`, 2026-10-20 item 2) - experiment 18 (analyst revisions) had its second reading
on 2026-11-02 (`research/2026-11-02-lab-revisions.md`, "Second reading"), and **19 on 2026-11-07**
(`research/2026-11-06-lab-mohanram.md` section 8; it stands). The next experiment built needs its own.

**The overview's phone budget is per row since 2026-11-06, and the measurement waits for the
page to settle.** After-the-paper is one row per experiment, so the old fixed 6,000 px ceiling
could only be met by having fewer experiments. It is now 150 px a row (measured: 6,123 over 44
rows, 139); and the three tables stand 157 px taller once Inter has actually loaded, which
`document.fonts.status` reports before it is true - reading early made the same commit pass
serially and fail under xdist. `tests/test_lab_reading_and_access.py`.

### Weight questions - two proposals named open, decided 11-03 and 11-04

  publish gate refused that run as designed, and the page now states the drift instead of a
  standing neutrality (old sentence in `claims.FORBIDDEN`). Open proposal:
  `research/2026-11-02-growth-exposure-drift.md`; the brief reports the lean daily. **Do not
  re-fit the weight to the day's neutral point without answering that note's section 4.**

### Weight question 3 - decided 2026-11-04

- **Question 3 researched 2026-11-02** (`research/2026-11-02-investment-inside-quality.md`): keep
  Investment standalone and state the practitioner convention on the page - **proposal OPEN** for a
  session that did not write it; its section 4 lists where a weight-preserving fold is *not*
  neutral (missing-data renormalisation, the panic rule, the profiles, trap flags). **Question 5 is
  an open Monday.**

### Backtest v2 - how the RESULT_PATHS staleness rule was measured

  report` are committed. Budget the rerun before you start such an edit (2026-11-02: a one-number
  display fix to `data_quality` cost one; gate 5's rehearsal is what caught it before a push).
  **This line used to name `config.yaml` and `factor_engine.py` only, and the wrong test, and the
  enforcement did not exist - corrected 2026-11-05 by measuring it.** `base_config_hash` moves only
  when `config.yaml`'s *parsed* contents move, so the test it named was blind to a comment there and
  to every other file: with `factor_engine.py`, `universe_history.py` or `backtest_v2.py` edited,
  `tests/test_v2_experiments.py` reported **57 passed** each time. All 32 rows had in fact been
  stale since **2026-11-03** (`universe_history.py`, the universe phase-1 slice) and two data runs
  published `research.html` from them. The new module is deliberately **not** in the 02:00 publish
  gate - a stale ledger is a code session's missed rerun and must block its merge, not discard a
  night of the data loop's evidence - and a test there fails if a claim ever puts it in.
  **The *data* half of that staleness was rescoped on 2026-11-10** - see the `cache->red` row
  above. `content_hash` reads `DECIDING_PARTS` (the monthly records, their count, the base run and
  the sources an experiment reads), not all five `DATA_SOURCES`, because the 02:00 loop's weekly
  rewrite of the filings cache was turning `main` red with no number changed. **The code half is
  unchanged and is the one above: it still fires on a comment, and it should.**

### 4's residual and 8 - done

**4's residual - DONE 2026-10-09.** The 2026-08-10 owner directive's pieces are all built
(`run_overview.py`, Reporting Soon); see `DECISIONS.md` "0.10, 4, 8".

### 8 - done



**8. Test isolation - DONE 2026-10-09.** `conftest.py` is a tripwire: it restores published
artifacts and **fails the session** if any test wrote one. See `DECISIONS.md` "0.10, 4, 8".

## Moved out of CLAUDE.md, 2026-11-27 (retrospective)

Verbatim. `CLAUDE.md` keeps the constraint under "### Closed - the constraints that still bind".

### 0.15, What the ranking is for

**0.15. What the ranking is for, given no measured edge (opened 2026-11-19, owner-delegated) - CLOSED 2026-11-21.**
The research engine finds the ranking does not measurably order next month's returns (pooled IC
-0.001 over 176 months; none of 27 alternatives better), and the home page now says so beside the
track record. Before universe expansion phase 2 scales the ranking to 1,500 stocks, a Monday note
answers what it is for and how the page should present it: a *screen* that narrows 500 to 40 worth
reading (judged on what a club does with the 40, not on rank IC); a longer horizon (value and
quality are slow, the engine tests one month); fewer, better-evidenced factors; or plainly a teaching
tool. **The criteria are pre-registered** in `research/2026-11-19-what-the-ranking-is-for.md` section 3
(fixed before any measurement; do not relax them).
`research/2026-11-19-fresh-eyes-review.md` finding 2.
**ANSWERED 2026-11-21: D - a teaching tool, with no return claim** (sections 4-5; method committed
before the run). The positive control was seen (t 5.64); the top 40 fell in next month's bottom decile
9.8% of the time in both eras (A fails - no better than chance, with a tight interval); 6- and
12-month IC are undecidable (detectable 0.057 / 0.065, eras of opposite sign). **Do not reopen A on
survivorship** (section 4c says why it is a limit, not a reason) **and do not read the 2020-2026
twelve-month +0.038 as a finding.** Universe expansion phase 2 is unblocked. **CLOSED 2026-11-21:
both page changes in section 5 shipped** - the hero's tested sentence states A and B (claim
`page.hero_screen`), and the Track record tile leads with the lesson: heading "Track record: too short
to judge", the skill-or-luck line above the return (claim `context.track_luck`,
`tests/test_page_fourth_pass.py`). Constraint that survives: **no surface may present the ranking's
return as a result** - phase 3's universe inherits the same framing.

## 3. Backtest v2, the December builds (moved out of CLAUDE.md, 2026-12-11 retrospective)

Verbatim from `CLAUDE.md` item 3 as it stood on 2026-12-11. The constraints stay there; this is the
record behind them.

*The engine's share counts - BUILT 2026-12-02 (owner-run; it was 3% of name-months with a wrong
market value, 473 of them by more than 10x):* `pit_record.share_count` chooses among three filed
counts with net income / EPS as referee, and `pit_record.Filed` puts each count and EPS on the
share basis of its own **filing** date. `research/2026-11-19-engine-share-counts.md` section 8.
**Three of its four pre-written criteria are met and one is not, and none was adjusted** - say
"three of four" wherever it is described (two until 2026-12-03). What binds: the rule's numbers
are pinned to the note (`tests/test_share_count_rule.py`) and **are not tuned**; **Visa's and
Berkshire's count comes from their filings' per-class facts** (section 9f, all seven of its
criteria met; `tests/test_class_share_count.py`) in a side file, `data/sec/pit/facts_class.parquet`,
that is **not** in the weekly download - **re-run
`research/measurements/2026-12-03-class-share-facts.py` before any rebuild that adds months**, or
both go back to "unknown" when their newest count is 460 days old; it is those two tickers by
name; Simon Property's January 2012 reads $39.9T and stands (a ceiling would be a fourth version
written after a result); and **do not guard with the weighted-average share count alone** - it is
the slipped figure for 56 tickers. A rebuild is `python scripts/rebuild_months.py presample main` (then
`lookahead`): two-month shards, 176 months in 68 minutes, and a stopped run resumes where it was.

*Both halves of the old "Next" were already done* (found 2026-12-03,
`research/2026-12-03-v2-free-points-and-tag-gaps.md`): `backtest_v2.py` has recomputed the "34.1 free
points" every month since 2026-10-15 (measured: 33.11 of 34.46, no ticker frozen; the other 1.35,
`price_target_upside`, needs analyst targets and was never free - `tests/test_backtest_v2.py` pins it),
and the fundamentals half is `pit_record.py` on `companyfacts` with filed dates. **Do not queue either
again.** **XBRL tag coverage was measured and REFUSED as a build** (2026-12-03, same note sections
6-7): of seven candidate tags only `PaymentsOfOrdinaryDividends` agreed with the live figures (~0.07
of the 5.36 re-mixed weight-points), so it rides with the next rebuild made for another reason,
appended *after* the existing tags' family; the EBITDA gap is not a missing tag. **Do not re-propose
the failed candidates as near misses.** **Survivorship's free half is DONE** (2026-12-03, owner-run; note
`research/2026-10-20-free-survivorship-sources.md` section 10): the registered universe test
`only-size-extended` put back the 5,675 departed member-months free data covers and Size's 2012-2019
lead went **+0.030 -> +0.003** (change -0.027, t -4.67) - by the reading fixed beforehand,
"consistent with survivorship, **not confirming**", and its registered prediction was wrong. **Do not
quote that lead as a finding either way, do not call the fall a confirmation, and do not re-run the
test under another admission rule or threshold** - **not even to drop the 96 of its 5,653 added rows a
second read found flawed on 2026-12-04** (note section 11; the page states them). **The current
months' CB, JCI and IR rows for 2012-01..2014-04 are FIXED** (2026-12-08, 13:00: the registrant rule,
`backtest_v2.carry_first_ciks_back`, all five pre-written criteria met -
`research/2026-12-08-registrant-before-the-cik-column.md` section 9), which took 56 of those 96 off the
flawed count without dropping a row: the page now says **40**, says what became of the 56, and prints
the test's first-run figures beside the rerun's (+0.031 -> +0.005, same reading) (`tests/test_extended_universe.py`; the extended
months live in `cache/v2_metrics_extended`, built by `python scripts/rebuild_months.py extended`, never
in the default rebuild; a universe test is registered under `universe_tests:` before its months exist
and runs last in `scripts/rerun_experiments.py`). **A rebuild of the current months must be followed by
`rebuild_months.py extended`**, or the test's own "only rows were added" check reports the two builds
apart. **4(e) MEASURED 2026-12-04** (`research/2026-12-04-pit-sector-labels.md`): **v2 ranks within
Yahoo's sectors, the live engine within GICS**, and v2 also uses today's labels. 7.5% of stock-months
(11.1% in 2012-2019) are in another peer group than the live engine would have used that month.
**BUILT the same day** (second reader, 13:00): v2 ranks each month within that month's GICS sector
(`backtest_v2.PIT_SECTORS`, a committed label file hashed as a source read at run time; all five
pre-written criteria pass, `tests/test_pit_sectors.py`). **Do not go back to the cached months' own
`Sector`** for an experiment (`load_months(pit_sectors=False)` exists only to measure the difference).
The bank rule and Beneish still read today's GICS inside `compute_metrics`; that needs a rebuild and
rides with the next one. The analyst-estimate metrics (15.85 points with
`price_target_upside`) stay reportable only as unmeasurable. **Do not buy the
$199/yr delisted-price feed** - the owner decided 2026-10-15 to use **no paid data**; survivorship
is narrowed with free sources or stated, never bought.

## Revenue from the filings (moved out of CLAUDE.md, 2026-12-11 retrospective)

Verbatim from `CLAUDE.md`'s Open section as it stood on 2026-12-11; the build is done, so the
constraints moved under Closed there.

**Revenue is read from Yahoo's "Total Revenue" row, and "Operating Revenue" is not a stand-in for it**
(2026-12-08). That night Yahoo served no Total Revenue series at all, four weighted metrics were empty
for every stock and `check_run_health` rightly refused the run. The fallback was measured against a
criterion written first (98% of stocks within 0.5%) and **refused: 86%** - Marriott's Operating Revenue
is 0.27 of its Total Revenue, Moderna's 1.72. Do not build it, and do not loosen the gate to publish
without the four metrics. `research/2026-12-08-yahoo-stopped-returning-total-revenue.md` has the three
Yahoo routes, all refused (the `.info` trailing figure is not the old number either - section 7).
**The filings are the one route that held up, and as a change of definition, not a stand-in**
(`research/2026-12-08-revenue-from-the-filings.md`, **ACCEPTED 2026-12-09**): the 12-07 run rescored on
filed revenue moves the median stock 2 places (13 with no revenue). All three of section 6's conditions
are met (section 9.5: the fiscal-year fragment guard catches Camden, M&T and Huntington with no false
alarms). **BUILT 2026-12-10** (`filed_revenue.wire`, called in `run_factor_engine` after `00_raw_fetch`
is saved): one switch for every stock - on only when Yahoo serves no revenue for more than half the
universe; a stock the guard fails, or with no filing, has all its revenue left empty. The guard is the one in
`research/measurements/2026-12-09-filed-revenue-fragment-guard-fiscal-year.py` and **is not re-tuned**;
production reads the filings without importing `pit_record` or `backtest_v2`. What binds: **`00_raw_fetch`
stays as Yahoo served it** (`kpis.raw_sha256` hashes it) and the filed figures go to the run's
`00_filed_revenue.parquet`; the switch moves `kpis.methodology_version` (`filed_revenue.versioned`); the page
states it from `kpis.revenue_source` and writes none of its sentences itself. The switch-back's bound is in the
changelog entry. `tests/test_filed_revenue_wiring.py`, `tests/test_filed_revenue.py`.

## The second opinion: a display-only second order (settled 2026-12-29)

**The decision.** Text written by a language model may appear on the dashboard as a **separate,
display-only, dated view**: a second order of the top 25 beside the published one, each name with the
case for and against and quotes from its own filings. It never enters a metric, a category score, the
composite, the published Rank, `signals.json` or a trade. The spec is `plan/second-opinion/`; milestone 1
(the offline core) was built 2026-12-29 on branch `second-opinion`.

**The conflict, recorded.** Two documents in this repo said not to:

- `plan/dashboard-north-star.md` (the note under "Replace the chatbot with generated summaries"): the
  optional LLM gloss layer "was not built, and should not be built next", and if ever wanted, "build
  time, reviewed, identical for everyone".
- `research/2026-10-27-tradingagents-ideas.md`: "nothing in this note proposes putting an LLM's opinion
  into a score, a rank or an order", and it set aside "LLM analysts and debates as a signal" for want of
  evidence.

**The owner's choice.** On 2026-12-16..17 the owner explicitly chose a display-only second order: no API
key, run like the nightly sessions, "bull and bear debate, show it right away". That overrules the first
document's "should not be built next" and the second's "or an order" **for a displayed order only**. The
2026-10-27 position that no AI opinion enters a score or a trade still holds, and the research note's
finding stands: there is no evidence here that a model picks stocks. The view is a reading aid and is
evaluated as one (`plan/second-opinion/EVALUATION-SPEC.md`), with a rule written in advance for hiding the
reorder (`settings.REORDER_HIDDEN`).

**Why the old chat was removed, and how this answers it** (`tests/test_ai_chat_removed.py:6-13`). The
chat asked each visitor to paste an API key into the page, called the provider from the browser, cost
money per question, and gave two students different answers to the same question - "an un-reproducible
explainer works against" a tool whose claim is auditability. The second opinion has no key and no call
from the page; it is written at build time on the owner's machine. Its text is **frozen per filing
vintage** - the same filings give every reader the same words until a material filing arrives - and every
input and output is logged, so a sentence can be traced to the pack it was written from. Each quote is
checked against the filing text and each number against the cited source before anything is shown.

**What binds.**

- No scoring module, `scripts/write_signals.py` or `config.yaml` reads `second_opinion/` or
  `data/second_opinion/`; that folder is gitignored and never committed.
- `settings.PUBLISH_VIEW` is `False` until the owner says to show the view.
- No provider or model name in any generated page or payload (`tests/test_ai_chat_removed.py` still
  passes unchanged). The advice ban applies to every sentence shown (`second_opinion/words.py`, built
  on `stock_summary.BANNED_TERMS`).
- It is not methodology: no changelog entry, and it is never evidence for a weight.

**Decided at milestone 2 (2026-12-29), each from the first live fetch of the top 30.**

- **A table that holds only an Item or Part heading is kept as a line** (`extract.HEADING_TABLE_MAX`,
  160 characters). "Drop every table" left 3 of 30 companies with no sections. Do not widen it to
  short tables in general: a two-cell table of figures would return as prose, and numbers come from
  the computed facts only.
- **Item 9A's standard sentences are not a material weakness, and management's conclusion settles a
  remediated one.** Six of 30 were flagged on the auditor's own sentence. A hard flag is the most
  visible thing the view will carry; a rule change here needs the fixture for both directions.
- **A table's marker survives a trim, and the pack cap takes filing text before the code's own lines.**
- **Raw filings are cached gzip-compressed, once per accession; a result that could not be fetched is
  never cached.** 55 MB for 30 companies. Caps: 180,000 characters a pack (about 45k tokens), set from
  `data/second_opinion/measurements/section-sizes-2026-12-29.json`; raise it only with a new measurement.

**Decided at milestone 3 (2026-12-29):**

- **A model answer is used only if the client can name why it is good.** The first live call succeeded and was refused, because its success value ("completed") was not yet on the accepted list; that is the design working. Do not widen `NORMAL_TERMINAL_REASONS`, `INIT_TOOLS_ALLOWED` or `PINNED_MODELS` from memory - only from a call record.
- **The usage-limit and sign-in patterns are never read from a model's own answer.** A filing says "401(k)" and "$429 million"; read from the answer text they would stop a night (`llm.decide`, `tests/test_second_opinion_llm.py`).
- **`--max-turns` is not passed.** Two turns is how one structured answer arrives. Reason in `settings.MAX_TURNS`.
- **A `.cmd` shim is never run**, but the native binary inside the same npm install is.
- **Prompt and schema files are LF on every checkout** (`.gitattributes`): their bytes go to the model and into the prompt hash.

**Decided at milestone 4 (2026-12-29), from six live reads (`data/second_opinion/measurements/steadiness-2026-12-29.json`):**

- **The judge is two swapped runs plus a third only where they disagree** (`settings.JUDGE_DESIGN`). Neither design split a part in 30; a tie keeps the default (BUILD-SPEC 9.6). Four runs on the cheaper model cost the same and gave a different places figure on 3 of 6 names. Do not switch on cost alone.
- **Every stage is pinned to the model id its own call reported**, the prior to the judge's. A sub-stage (`judge.2`) uses its stage's pin.
- **The share count is not the share price.** "Diluted shares fell" is allowed; "shares fell" alone is not (`words.PHRASE_EXCEPTIONS`). Found because nine of nine judge calls on the first name were retried for it.
- **A form's name is not a figure** ("10-Q"), and **"below 0" needs no quoted zero** (`numbers.py`, `gates.py`).
- **"Partly" is never promoted.** A recheck can drop a point; it cannot raise one to "yes".
- **A trial read freezes nothing.** No filing-set file and no falsifier row is written while the prompts are a draft.

**Decided at milestone 5 (2026-12-30), from the first live night (`data/second_opinion/runs/2026-12-30T2100-f57933/run.json`):**

- **The night freezes its reads even while the prompts are a draft**; the `read` trial command still freezes nothing. The file name carries the prompt version, so every name is read again when the prompts become `v1`, and the six trial reads of milestone 4 were not imported.
- **A news source that refuses two names in a row is left alone for the night** (`settings.NEWS_GIVE_UP_AFTER`). The first dry run spent half an hour on retries against a source answering 429 to every request. Those names show `news_checked: false`, which is not "no news".
- **`news_checked` is an added per-name field.** The spec's entry cannot tell "no headline" from "not checked tonight".
- **A new filing set inside seven days of the last read is `min_days_wait`**, and the kept read is marked `newer_filing_since_read`. The filing-set file stores its accessions (`material`) so that mark can name the filing.
- **The call cap decides whether a read starts, not when it ends.** A read is budgeted at 12 calls and took 13 to 16 with retries, so a night capped at 40 made 44. The total cap of 150 leaves 20 spare; do not raise the per-read figure to "fix" this without measuring retries over more nights.
- **Alerts wait for ten reads** (`settings.MONITOR_MIN_READS`); the spec names the thresholds and a 20-read window but no minimum.
- **Not built here, by the build order:** official records (M6), followed names, the evaluation reads, the investor feed. Their fields are written empty.

**Decided at milestone 6 (2026-12-30), from the first live records run (`data/second_opinion/events/`):**

- **A Federal Register document counts only when the term is in its title or abstract.** The site's search matches full text: on the first run utilities got "Combined Notice of Filings" and chip makers a rule on Syria (39 lines; 17 after the rule). This drops some real ones too, such as a payment rule that names glucose monitors only in its body.
- **Medicare coverage reads one report, the proposed local decisions.** The national reports carry no comment-close date and link through a `/data/` path, so they are not read.
- **"Cybersecurity incidents" in the plural is a risk list, not an event** (`flags.REGULATOR_KEYWORDS`): two of three hits on the top 30 were that sentence; the third was a real incident.
- **Backfill is per source, per ticker, per set of terms.** The first time a source is read for a ticker, or after that ticker's terms change, what is found is "on record before tracking began" and carries no first-seen date. Otherwise adding a term would date an old record today.
- **A long title is cut at a word and shows "..."**; a title with a trading word ("sale", "sold", "buy") is dropped and the template kept.
- **A plural "s" is the one variation a term match allows** ("glucose monitor" matches "Glucose Monitors"); the spec's own example needs it.
- **Raw responses are kept gzipped for 30 days and the live fixtures stay untracked**: the FDA rows carry a contact's name and phone number, which no tracked file may hold. The tracked fixtures are cut down, with those fields removed.
- **FDA's recall page prefix is allowed** (`settings.RECORD_URL_PREFIXES`), checked live on one record.
- **CPSC and the insurers' disaster line stay off** (OPEN-QUESTIONS Q11, Q12). Their code and tests are in; the CPSC fixture is written by hand because the source was never called.

**Decided at the merge (2027-01-01):**

- **Merged to `main` and pushed** on the owner's word ("yes merge it and keep going"): `043610c`. Gates on the
  merged tree: 5,562 passed / 15 skipped, dry run, every payload parses, rehearsal passed. The live site served
  the button within two minutes.
- **`TRACKED_SINCE` is 2027-01-01 and the "Early read" label is its own setting** (`EARLY_LABEL`), so setting
  the date did not remove the label. It goes only on the owner's word.
- **The night's data folder was copied into the main checkout** before the push, with `data/second_opinion/`
  added to the repo's local exclude file so the 02:00 run's stash would not take it. The scheduled task still
  runs from the worktree until it is re-registered from the main checkout; its next night is Sunday 21:15.
- **A frozen read keeps what each gate dropped** (`measures`), for the gate report. The nine earlier reads do not
  have it; they are read again under `v1` anyway.
- **The gate report measures length as the pack's characters**, not the scored 10-Q's sections alone (not stored).
- **The as-of pack is given only a company's name and sector from today's page** (`test1.as_of_published`): the
  page also carries today's filings cross-check and revenue route, which a pack built as of a past date may not see.
- **Test 1 is the night's last stage and is off** (`TEST1_FILINGS_PER_NIGHT = 0`). A test refuses a tree where it
  is on with no committed registry.
- **The registry is built from the code** (`evaluation/registry.py`) and was committed 2027-01-01 (`be0ef16`),
  before any Test 1 read. All three pinned models publish a June 2026 cutoff; the probe put the last month any
  of them gave a right price at 2025-12, so the window stays 2026-07-01 (899 filings; from 10-01 it would be 438,
  under the rule's 450).
- **The probe's boundary needs the price, as the spec wrote it.** Results dates were answered right far later
  (one model to 2026-11), which is what a guess from last year's calendar looks like. Counting them instead would
  start the window 2026-08-01 (670 filings): the owner's to choose, not the registered rule.
- **The probe asks for the close as traded**: prices are restated by every later split (`knowledge_probe.unsplit`).
  Its prompt and the memorization check's sit in `evaluation/`, not `prompts/`, because they are no part of a read
  and the frozen folder's hashes are in the registry.
- **The memorization check's 20 names are the smallest hashes that have a filed three-month EPS** for the quarter
  near 2026-09-30 (a fiscal year-end filer has none). All 240 values came back "unknown".
- **The first run after a runner change cleans up with the old list.** `data-run.ps1` is read when the task starts
  and pulls `main` inside itself, so the 2027-01-01 02:00 run wrote the new daily log with the new Python and,
  when refused, discarded with the old runner, which did not know the folder. One untracked file stood the retry
  down. Removed by hand, once; the runner on disk now lists the folder. A later change that adds a run-written
  folder meets the same one-night gap.
- **That run was refused on the calendar, not the merge**: the page printed "Dec 31, 2026 close" - a date carries
  its year when it is not the run's year - and two tests expected no year. The tests now follow the rule and pin it
  in both states (`tests/test_priced_session.py`). The retry at 02:57 published with the nine reads.
- **The night's task runs from the main checkout since 2027-01-01 03:30** (`register-tasks.ps1 -Only`, read back
  with `schtasks`); its data folder there is the live copy. The worktree's copy is now a duplicate (about 170 MB,
  mostly cached SEC filing lists) and can go once a night from the main checkout has been read.
- **Test 1 switched on at the spec's 30 a night, 2027-01-01**, after the owner answered the pace question with
  "do whatever you need to do". 0 turns it off; a usage limit stands the whole night job down for 24 hours.
- **Test 1 runs after a top-25 call cap** (it has its own count, 4.5); SEC refusing or the clock stops it. As first
  written it would have been skipped on every night the top-25 work reached its cap - most nights this month.
- **A filer with no "Item" headings gets a thin pack** (GE: the release, the computed facts and the text change,
  16,700 characters against 115,000-170,000 for seven others). The extractor is in the registry and was left alone;
  the gate report's split by pack length is where this shows.
- **The first registered read was made by hand to prove the live path** (GE, the first in the order of work:
  17 calls with six retries, no model mismatch). It is a Test 1 read like any other, written once.
- **The gate report cannot count three gates on the nine earlier reads** (made before a read stored what each
  gate dropped). It runs again on the Test 1 reads.

**Decided at the freeze (2026-12-31, late):**

- **The owner said to publish** ("ya you can publish"). `PUBLISH_VIEW = True`; the committed page carries the button
  and the view. It reaches readers only when `second-opinion` is merged to `main`, which the owner has not yet
  directed. `TRACKED_SINCE` stays `None` until that day, so every card keeps "Early read".
- **The rubric is frozen as `v1`** with all 21 rewrites, the six meaning changes included. Asked about them, the
  owner answered "do whatever you need to do"; they were applied on that. Every stored read is stale and is
  read again (six names a night under the call cap).
- **The first scheduled night ran** (2026-12-31 21:15): 6 names read, 3 carried, 0 failed, 94 calls, 21 minutes,
  stopped at the call cap, no model mismatch. A read took 12-19 calls, not the spec's 11-12 (retries count).
  The news source refused every request and the night stopped asking after two names.
- **The height test lays both pages out in the fallback face.** Whether the web font had landed decided how many
  lines wrapped, so one page measured two heights on two loads (`tests/test_second_opinion_browser.py`).
- **Milestone 10, first part:** the statistics (`second_opinion/evaluation/`: `metrics`, `sample`, `returns`,
  `controls`, `q_code`, `placebo`, `fundamentals`), each with the spec's tests. No registry yet, so nothing
  is registered and no Test 1 read can run. `placebo.SEED` is 20261231.

**Decided at milestone 9 (2026-12-31):**

- **The payload carries more than spec 3.7 lists:** `so_meta.head` and `so_meta.lines` (count, coverage, since, record), and per name `company`, `note`, `marks`, each part's `note` / `how` / `quant`, `agree[].word` / `.text`, `watch[].label`, `shift.sum`, `firm.lines`, `changed.lines`, `ind.line`. The rule is that the page copies sentences and never builds one; these are the sentences.
- **The fifth part is "Capital allocation" in the view** (spec 13.3); the prompts and cards keep "Use of cash".
- **The button is its own filter group, "AI read"**, after Weighting. It did not fit the row at 1440 px (the page grew 46 px), so the search box's flex basis drops to 170 px when the view is built in. Between about 761 and 1,300 px the filter row wraps one line more than it did.
- **With the view off the page is byte-identical to before** - the button, the section, the script and the styles are all absent, not hidden.
- **The banner shows only when a reordering loaded.** A failed load or a placeholder shows its message and a Retry, and no claim of a reordering.
- **Fold headings carry no counts.** "What would change this read (2)" is a computed number in prose, which the dashboard sentence sweep would have refused on the first published page.
- **The quote mask is exact-match** (`stock_summary.without_verified_quotes`): only a quote the payload carries is blanked, so advice written beside a quote still fails.
- **The rubric is audited and not frozen.** `plan/second-opinion/measurements/rubric-audit-2026-12-31.md` lists all 25 anchors (the spec's `measurements/` is an ignored data folder; a record has to be tracked). 21 get a rewrite; **six change meaning** (business_quality -2 and -1, financial_strength -1, risk_red_flags -1 and 0, fundamental_momentum -2) and wait for the owner. `PROMPT_VERSION` stays `v1-draft`: freezing forces every stored read to be read again, 11 calls a name.
- **The ledger counts nights the view was published**, not nights a log exists.

**Decided at milestone 8 (2026-12-31):**

- **The daily log reads the run's scored frame, not the page.** Step 11.5 runs before the page is generated, so `05_final_scored.parquet` is what exists. The spec's call (`write_daily_log(ctx.run_dir, run_day)`) is unchanged.
- **Today's own log is not "the last read".** The log is written minutes before the page, so the payload's "since" line and night count read only logs dated before the run day.
- **Each stated test's outcome is stored with the read** (`falsifier_status`, set every night by code), so the payload builder stays a pure function of `latest.json`. `records_line` is stored for the same reason.
- **"Because" names the names whose crossing explains the gap** between the places the read gave and the places shown. A name already first says "it is already first"; one with too little room says how many places sit above it.
- **A name with no entry at all counts as not checked** for filing flags and for official records.
- **The rehearsal prints ENGINE CHANGED for this branch** because `run_screener.py` gained the log step and the file copy. Nothing that scores changed; the spec's "no ENGINE CHANGED" cannot hold while the spec itself edits that file. The new step was exercised on a real run folder by hand.
- **Left for their own milestones:** the view's code and its eight claims (9); the feed's rank refresh in step 11.5 (12).

**Decided at milestone 7 (2026-12-31):**

- **The task is registered from the worktree, alone** (`register-tasks.ps1 -Only "Screener Second Opinion"`). The branch is not merged, so the main checkout has no script to point at; without `-Only` the worktree's copy would have re-pointed all six loops at the worktree. Read back after registering: the other six still name the main checkout.
- **In a linked worktree the runner reads the main checkout's published page** (`SO_SHARED_ROOT`, set by the script from the `.git` file). The worktree's own `dashboard_data.js` is as old as the branch.
- **After the merge:** run `register-tasks.ps1` from the main checkout, and copy `data/second_opinion/` from the worktree (with `cp -rp`) so the reads and the first-seen dates carry over.
