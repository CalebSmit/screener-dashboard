# Backtest v2 - an honest validation harness

**Priority:** 3 in `CLAUDE.md`
**Status:** **Step 1 is DONE, both halves.** Survivorship measured 2026-09-24 and
restated 2026-09-30 (**11.4% of the panel**); look-ahead measured 2026-10-01
(**>= 63.2% of the panel**). The price-source procurement question that gated
steps 2-4 is answered and decided (2026-09-30). Steps 2-5 open, **and the
sequencing below is now wrong: look-ahead is the bigger bias, so step 3 outranks
step 2** - see "Step 1 result, 2026-10-01" below.
**Deadline that matters:** 2027-02-11

---

## Step 1 result, 2026-10-01: look-ahead measured, and it is the bigger half

Full note: `research/2026-10-01-lookahead-bias-size.md`. Every number is
reproduced by
`research/measurements/2026-10-01-lookahead-price-component.py` (committed JSON
output beside it). Component shipped: `lookahead.py`, 43 tests in
`tests/test_lookahead.py`.

**63.2% of name-months are assigned to a different decile** once the
price-dependent metrics are restated at the rebalance month's own price; **30.3%**
move by two deciles or more; only **59.5%** of v1's top decile belongs there.
Against survivorship's **11.4% of the panel**, look-ahead is **5.5x larger on the
same unit** - and it is a **lower bound**, because 49.0 points of composite weight
are frozen in both arms of the experiment.

### The decomposition that makes the remaining work concrete

`lookahead.weight_buckets()` derives this from `config.yaml`, so a reweight cannot
leave it stale:

| Bucket | Weight | Status |
|---|---|---|
| Recomputed per rebalance | **16.9%** | honestly point-in-time |
| **Price-restatable, held constant** | **28.0%** | free to fix - the harness already holds the price panel |
| **Price-derived, held constant** | **6.1%** | free to fix - `jensens_alpha`, `max_drawdown_1y` |
| Needs point-in-time filings/estimates | **49.0%** | the expensive half; 9.0pp of it is analyst estimates with no free retrospective source |
| **Held constant, total** | **83.1%** | |

*Re-derived 2026-10-09 after the Revisions reweight (earnings_acceleration to 0): price-restatable
**28.35**, needs point-in-time **48.65**, so **34.45** free points; the table keeps the 2026-10-01
figures it was measured with. `lookahead.weight_buckets(cfg)` is always current.*

**34.1 of those 83.1 points need no vendor, no licence and no permission.** That
is the cheapest honest improvement available to v2 and it should come first.
*(DONE: `backtest_v2.py` recomputes them every month since 2026-10-15 - 33.11 of 34.46 measured
2026-12-03; `price_target_upside`'s 1.35 needs analyst targets and was never free.)*

### Two things this corrected about the module's own description

* **`backtest.py`'s docstring says "Only Momentum and Risk metrics are recomputed
  from trailing prices".** Its `dynamic_cols` list holds four names and those two
  categories carry six weighted metrics, so **6.1 of the 23 points** are frozen -
  both of them pure functions of a price history.
  `tests/test_lookahead.py::test_recomputed_matches_backtests_dynamic_cols` parses
  that literal and fails if it moves.
* **v1 backtests a weighting the site does not publish.** `run_screener.py` calls
  `adjust_momentum_weight()` between the category scores and the composite;
  `backtest.py` does not. On the 2026-10-01 run that step moves momentum
  **13 -> 14.95** and valuation **22 -> 20.05**. Adding the one call to the
  reconstruction closed its gap against the published ranking from a median of 8
  rank places to **2** (to **0** against the full-precision run cache rather than
  the 4dp payload), which is how the measurement's arm A was shown faithful.
  **v2 must apply it per rebalance month, from that month's own volatility
  regime** - the current call reads the current run's regime, which is a third
  look-ahead vector, living in the weights rather than the metrics.

### The fundamentals half - MEASURED 2026-10-09 (owner-run)

`research/2026-10-09-pit-fundamentals-census.md`: from SEC XBRL `companyfacts` (503 requests, 1.17M
facts, each with its filed date), the inputs for most of the 49.0pp are knowable point-in-time for
**~95-97% of name-months** (net income, assets, equity, revenue, operating cash flow), 68-85% for
operating income / D&A / debt / cash / capex, and only **39%** for a gross-profit tag (59% can derive
it from cost of revenue). Median first-filing lag: **33 days** after a quarter, **54** after a year.
Analyst estimates (9.0pp) and short interest have no free history, as expected. Facts cache:
`data/sec/pit/facts.parquet` (gitignored; rebuild with the measurement script).

### The record rebuilt and the second half measured - 2026-10-15 (owner-run)

`research/2026-10-15-pit-record-validation.md`. **`pit_record.py` rebuilds the engine's raw record**
(every statement field `compute_metrics` reads, plus market value / EV / book / EPS / ROE at a given
price) from SEC facts filed by any date, so v2 scores history with the engine's own formulas - one
computation, never a second. A test classifies every raw field the engine reads (statement / market /
price history / no free history / static) and fails on an unclassified one.

- **Checked against today:** rebuilt from filings and scored by the engine, the live ranking
  reproduces at Spearman **0.933** (statement fields) / **0.885** (statement + market fields); the gaps
  are definitional (EBITDA and total debt weakest).
- **Measured, 81 months x ~485 names, 39,320 name-months:** the **fundamentals half moves 72.5%** of
  name-months to a different decile (43.2% by two or more; v1's top decile kept 48%), the price half
  60.1% (an independent reproduction of the 63.2% above), **both together 75.8%** - v1's top decile
  holds 43% of what the screener would have said at the time. By year 80% (2020) falling to 2.6% in
  2026-09. **The fundamentals half is the larger one.**

### A record defect fixed - 2026-10-19: rebuild and rerun before quoting the batch again

`pit_record.Filed` took the latest-filed version of every context, so a **10-Q carrying a fiscal-year
context overrode the 10-K**. Comfort Systems' Q1 2026 10-Q tags its quarter with a calendar-2025
context: v2 read FY2025 revenue as $1.83bn (10-K: $9.10bn) and FIX's trailing revenue, gross profit,
operating income and D&A with it from May 2026. 29 such never-superseded values for 13 companies in
the cache (FIX, CBOE, ZBRA, HPE, MNST since 2024). A fiscal-year context now takes the latest 10-K;
quarters and year-to-dates still take the latest filing (`tests/test_pit_record.py`;
`research/2026-10-19-top-of-ranking-data-audit.md` section 4). `pit_record.py` is on
`v2_experiments.RESULT_PATHS`, so the code hash moved: **rebuild the monthly records and rerun the
batch before its figures are quoted again.** The effect should be small (one company's last few
months, four impairment add-backs), which is a prediction to check, not a reason to skip the rerun.

**DONE 2026-10-19 (later the same day): rebuilt, rerun, no verdict changed** -
`research/2026-10-19-pit-fix-rebuild-effect.md`. The prediction half-held: the fiscal-year rule
touched 485 of 67,308 name-months at 53 companies (wider than one company, as the census's 106
later-superseded values implied), and FIX's 2026 months are the only rankings it moved by more than
100 places. **The first rebuild exposed a second defect, fixed and rebuilt again:** `Filed._one`
settled same-day ties by an unstable sort's row order, so the fix's new sort moved 569 name-months
it had nothing to do with (adoption-date opening balances beside the period end; 911 same-day pairs
in the cache). Ties now go to the end nearest the period asked for; every sort is stable; a test
shuffles the facts and requires an identical record. All 29 experiments and the bot evaluation
rerun on the final months: largest change in any IC difference 0.00065, baseline IC -0.00282 ->
-0.00275 (2012-2019), still 0 of 27 alternatives at the bar. **The months are now a build record**
(`cache/v2_metrics/_build.json`: base run `377ec40838b1`, commit `b3dfaff`).

### Extended to 2012, renames recovered, and the research engine - 2026-10-15 evening (owner-run)

`research/2026-10-15-research-engine-first-batch.md`. **v2 now runs 2012-01 .. 2026-08 (176 months).**
The 2012-2019 membership came from the same Wikipedia revision history (96 months, all validated) and
was registered as an untouched test *before* it was built; prices from 2010 and the index from 2008
(`research/measurements/2026-10-15-presample-inputs.py`, a tracked builder - the earlier price cache
had been built from a scratch script). Built with `--tag _presample` so it never replaces the
2020-2026 result (`cache/v2_scores_presample.parquet`, `v2_census_presample.json`); monthly metrics
share `cache/v2_metrics/`.

- **Renames:** members listed under an old symbol are found under the current one by SEC CIK
  (`Inputs.current_symbol`) - 635 member-months in 2020-2026, 2,332 in 2012-2019. v2's 2020-2026 IC
  on the corrected records: **-0.00003** (`research/measurements/2026-10-15-backtest-v2-returns-renames.json`).
- **Reused symbols:** every month from mid-2014 has its revision's own CIKs
  (`data/universe_history/ciks_by_month.json`). Where they differ from today's under a symbol: the
  then-company is scored under its current symbol (IR -> TT), or - when today's filer was itself
  another member that month (JCI/Tyco, CB/ACE) - the symbol is counted, never scored with that member's
  data (`symbol_reused`); otherwise today's symbol stands and its as-of filings decide (holding-company
  reorganisations, stale CIKs in the revision). Rebuilt both eras and reran everything the same night.
- **Coverage is the binding limit now:** 58% of members in 2012, 78% in 2019, 81% in 2020, 96% in
  2025. Survivorship is a plausible explanation of Size's 2012-2019 lead over the baseline, and this
  data cannot separate it from the passage of time. The owner decided 2026-10-15 to use no paid data, so this gap is narrowed with free sources or stated, not bought.
  *Corrected 2026-10-16 (audit).* This line said Size's IC "tracks" coverage (+0.033 in the
  lowest-coverage third of months, -0.004 in the highest) and called that "the survivorship
  signature". Coverage correlates **0.998** with the month index, so a coverage tercile is an era
  tercile. Within 2012-2019 Size's monthly IC correlates with coverage no more than the baseline's
  does (**-0.126 against -0.122**), and Size-minus-baseline against coverage is **r -0.08 (t -1.06)**
  over 176 months and **+0.012** within 2012-2019. The test that could separate the two is the free
  extended-universe rebuild queued in `plan/research-engine.md` (item 8d), with its prediction stated
  there. Reproduce: `research/measurements/2026-10-16-coverage-by-month.json` with the ledger's
  `ic_by_month`; `research_page.size_coverage_relation`.
- **The research engine** (`v2_experiments.py`): 27 pre-registered experiments, 176 months, none
  distinguishable from the baseline; the baseline's own IC is ~0 in both eras; the look-ahead arm is
  the positive control (t 4.71). Power: the smallest IC difference it can see at its bar is 0.070
  (38 held-out months) and 0.040 (96 months of 2012-2019). *(Corrected 2026-10-16: 0.066 and 0.039
  were on the normal curve; the bar is now Student's t, 3.35 at 38 months.)*

### What step 1 said was unmeasured (kept for the record)

The **49.0pp fundamentals half**. SEC EDGAR's XBRL `companyconcept` endpoint is
free and carries a `filed` date per fact, so both the reporting lag and the drift
can be measured without a vendor for the Quality, Growth and Investment inputs.
Analyst estimates (`forward_eps_growth`, `fy1_revision_3m`, `analyst_surprise` -
9.0pp) have no free retrospective source and may have to be *reported as
permanently unmeasurable* rather than fixed.

---

## Step 1 result, 2026-09-24: survivorship measured

The sequencing below says "quantify the damage first", and sets the decision
rule: *"If it's 0.5% a year, v1 is usable with a caveat. If it's 4%, every
existing validation claim needs retracting."*

**It is 4.3% a year. v1 is at the retract end of that rule.**

Shipped: `universe_history.py` (point-in-time S&P 500 membership, 59 tests in
`tests/test_universe_history.py`), a committed 80-month cache at
`data/universe_history/sp500_membership.json`, and
`research/measurements/2026-09-24-survivorship-gap.py`, which reproduces every
number here.

| Measurement | Value |
|---|---|
| Constituents of 2020-01-31 absent from today's list | **116 of 505 (23.0%)** |
| ...of which are ticker renames, not exits (by SEC CIK) | 18 |
| **Survivorship bias, net of renames** | **98 of 505 (19.4%)** |
| Index removals over the window | 141 in 79 months = **21.4/yr ≈ 4.3% of the universe/yr** |
| Distinct names ever in the index, 2020-01..2026-08 | **643** |
| Names in any single v1 run | 503 — so v1 tests **78%** of the true universe |
| Gap by month | decays monotonically 23.0% (2020-01) → 0.6% (2026-08) |

That monotone decay *is* the survivorship signature: the further back the
test reaches, the more of the real universe is missing, so v1's early years
are its most biased and its recent years nearly clean.

**Renames had to be separated, and only CIK can do it.** A ticker missing from
today's list has not necessarily left the index — ANTM became ELV, FB became
META, BK became BNY. Corporate renames change the symbol *and* the company
name together, so neither symbol nor name matching works; the SEC registrant
id survives both. Reporting the gross 23.0% as survivorship would have
overstated it by 18 names.

### The feasibility finding that shapes step 2

**Superseded 2026-09-30 by a census of all 123 exits. Two of the numbers below
were wrong; read "The procurement decision" further down instead.** Kept because
the *qualitative* claim - the split is not random and it is the bad half - was
right, and the census sharpened it from an impression into 100% vs 10%.

Of the 98 genuine exits, a 30-name sample found **12 (40%) still have
downloadable price history** and 18 do not. Verified as genuine absence, not
throttling: yfinance returns `possibly delisted; no timezone found` and zero
rows for them while contemporaneous controls return full series.

**The split is not random, and it is the bad half.** Companies dropped from
the index but still publicly traded (AAL, BWA) keep a complete series;
companies acquired, taken private or wound up (ATVI, CERN, ABMD, AGN, DISH)
return nothing. So the names free data cannot restore are exactly the terminal
outcomes — precisely the returns survivorship bias is made of.

**Consequence for the plan:** reconstructing the universe from free sources
gets roughly 40% of the way. The fallback already written into "What v2 needs"
below — *measure and report the survivorship premium rather than pretend it is
zero* — is therefore not a fallback but the likely destination, unless a paid
or archival price source for delisted tickers is found. Costing that source is
the next decision, and it should be made before building steps 2-4, because it
changes what they can honestly claim.

---

## The procurement decision, 2026-09-30: answered, and deliberately deferred

Full reasoning, citations and licence quotes:
`research/2026-09-30-delisted-price-source-cost.md`. Every number below is
reproduced by `research/measurements/2026-09-30-delisted-price-requirement.py`
and `research/measurements/2026-09-30-exit-reasons.py`.

**The answer: Sharadar Prices (10-year history), $19 to download and $199/yr to
keep.** Cost is not the blocker and must not be cited as one again. Norgate
Platinum ($630/yr) also bundles historical index constituents, which
`universe_history.py` already provides for free. CRSP is the only surveyed source
carrying a true delisting return (`dlret`/`dlstcd`) and has no list price at all
— institutional annual contracts only.

**The decision: do not buy yet. Size the look-ahead half first, because it is
free and it is the missing half of step 1.** This document's own rule is that a
v2 fixing survivorship but not look-ahead is not decision-grade; survivorship is
now measured twice over and look-ahead has never been measured at all; and
Sharadar's licence requires deleting the data within 30 days of the subscription
ending, so subscribing before a consumer exists pays for a panel nothing reads.

### The census that replaces the 30-name sample

All 123 genuine exits, coverage scored **month by month against each name's own
membership months** rather than by row count:

| Measurement | 2026-09-24 sample | **2026-09-30 census** |
|---|---|---|
| Rename/exit decomposition | oldest month only | **all 80 months by CIK: 142 absent = 19 renames + 123 exits + 0 unresolved** |
| Exited names with usable history | 40% (30-name sample) | **54% of names, 57.2% of name-months** |
| Survivorship as a share of the panel | not computed | **11.4%** — 4,526 exited of 39,603 name-months |
| Residual after a free-data v2 | not computed | **4.89% of the panel** — 1,938 name-months |

**So "roughly 40% of the way" was pessimistic.** Free data gets **57%** of the
way by name-months, and a paid source closes essentially all of the rest.
**11.4% is also the cleanest single statement of this backtest's survivorship
bias** — the 4.3%/yr above is a turnover rate; this is the share of the panel
that is simply absent.

### Where the free gap sits, and why a cheap feed is therefore sufficient

Exits classified by S&P DJI removal reason (116 of 123 matched):

| Removal reason | Names | Name-months needed | Free source misses |
|---|---|---|---|
| Market-cap / representation | 72 (62%) | 2,755 | 276 (**10%**) |
| Acquired / merged / taken private | 35 (30%) | 1,339 | 1,339 (**100%**) |
| Other / unparsed | 4 | 136 | 93 (68%) |
| **Bankruptcy / receivership** | **3** | 93 | 93 (100%) |
| Spin-off / restructuring | 2 | 24 | 0 |
| (unmatched) | 7 | 179 | 137 (77%) |

**The free gap is the acquisitions** — 69% of all missing name-months, none of
them supplied — while demotions, which keep trading, are 90% covered.

**And acquisitions are the easy case, per the index's own methodology.** A
company delisted by merger or acquisition is *"removed at a time announced by
S&P Dow Jones Indices, normally at the close of the last day of trading or
expiration of a tender offer"*, and where there is *"no achievable market
price"* it is removed *"at a zero or minimal price"*. So for an acquisition the
last traded close is not an estimate of the exit value — **it is the exit value
the index used**, and that is precisely what a $199/yr feed sells. Performance
delistings, the only case Shumway's missing-delisting-return corrections apply to
(−30% NYSE/AMEX, 1997; −55% Nasdaq, Shumway & Warther 1999), are **3 of 116** and
all three are the 2023 FDIC receiverships.

**Two conventions to adopt when wiring this, citing S&P DJI rather than CRSP:**
exit an acquisition at the last traded close, and a no-achievable-price deletion
at zero.

### Do not test price availability by row count

Three exits — **INFO, LB and SBNY** — return more than 200 rows and cover
**none** of their membership months. `INFO` (IHS Markit, absorbed by S&P Global
in March 2022) now returns a series beginning October 2024. Joining that to a
2020-2022 backtest would not leave a hole; it would insert **a different
company's prices under a former constituent's symbol**. Three more (AVB, EA,
LEG) return one to four days in August 2026.

**An availability check must assert coverage of the span the caller will read,
not the volume of what came back.**

### The licence, which is the real constraint

Sharadar's personal-use licence expressly permits publishing *"research outputs,
backtest results, models, summary statistics"* derived from the data, and
expressly forbids making the data itself available to others. So **v2 could run
and publish its results; the price cache could not be committed.** That is the
first input this project would be contractually unable to publish, in a
repository whose standard is that its numbers are checkable. Two questions for
the owner before any purchase: whether a personal-use grant covers a site aimed
at investment clubs, and whether a derived return series may be committed.

### What was deliberately not done

`backtest.py` is **not** wired to `universe_history.py`. A point-in-time
universe without point-in-time fundamentals — and without prices for 60% of
the restored names — is differently wrong, not fixed, and this document is
explicit that a half-fixed backtest invites the false confidence the bench
period exists to prevent. A pointer was added to `backtest.py`'s docstring so
the component is findable.

**Nothing needs retracting in `METHODOLOGY_CHANGELOG.md`** — checked, not
assumed. No entry cites a backtest figure under **Evidence**; the 2026-08-11
bench rule landed before any entry could. The rule worked.

### Limitations of the reconstruction itself

* Membership is Wikipedia's contemporaneous record, not the index. The
  revision used was a median of 3 days behind its month-end (max 27, 6 of 80
  months over 14 days). At ~1.8 removals a month a 27-day lag can miss one or
  two changes — immaterial against a 19.4% figure, but it means these
  snapshots are not exact index membership and should not be described as such.
* The rename decomposition is exact only for the oldest month, where every
  name appears in that month's revision and all 116 CIKs resolve. Extending it
  across the window needs CIKs from all 80 revisions.

---

**Owner direction 2026-08-11: the current backtest decides nothing until
2027-02-11.** Until then its output is supporting colour only - see `CLAUDE.md`
rule 5. That changes what this project is *for*. It is no longer an urgent
unblocker; it is the thing that must exist and be trustworthy by the time the
bench period ends, so that six months of research-justified methodology changes
can finally be checked against something honest.

Two consequences for how to approach it:

- **There is no rush to ship a half-fixed backtest.** A v2 that fixes
  survivorship but not look-ahead is still not decision-grade, and shipping it
  early invites exactly the false confidence the bench period exists to
  prevent. Take the time and do both.
- **Build the list of things to re-check.** Every `METHODOLOGY_CHANGELOG.md`
  entry written between 2026-08-11 and 2027-02-11 is justified by research
  alone. When v2 lands, those are the first things to test. Keeping that list
  current is part of this project.

### A data defect: wrong market caps in 3% of name-months (found 2026-11-19, FIXED 2026-12-02 - two residues stated)

**BUILT 2026-12-02 (owner-run), version 3 exactly as the note states it;
`research/2026-11-19-engine-share-counts.md` section 8 is the record.** `pit_record.share_count`
chooses the count (three sources, a 460-day staleness bound, a vote, net income / EPS as referee,
a $50M backstop); `pit_record.Filed`, given the splits, puts every share-count and per-share fact
on the day's share basis by the splits dated after its own **filing**, which also repairs the
trailing EPS and the two balance-sheet counts the share-issuance signal compares
(`piotroski_f_score` moved in 649 name-months). All 176 months rebuilt, every ledger row rerun.

On the rebuilt months: **no market value under $100M (494 before); jumps of more than 5x in the
count 2 (97 before); the newest month within 10% of the live count for 475 of 491 (453 of 478
before).** Market value moved by more than 10% in 1,993 name-months, 481 of them by more than 10x;
1,635 gained one. **The engine's answer did not move** (a *Backtest observation*, never evidence - rule 5): the current weighting's pooled IC is -0.0021 over 176 months against -0.0023 before, 0 of 27 alternatives better or worse as before, and the look-ahead control is still seen (t 5.68, was 5.74; its arm was rebuilt the same night).

**Since 2026-12-03 three of the four pre-written criteria are met** (it was two on 2026-12-02),
**and none was adjusted. Visa's and Berkshire's class-level count is BUILT** (note section 9f):
`research/measurements/2026-12-03-class-share-facts.py` reads the per-class facts from each
filing's own XBRL instance into a side file, `data/sec/pit/facts_class.parquet`, that
`backtest_v2._load_facts` joins for those two tickers by name. All seven of its own criteria (e-k)
are met: both companies have a market value in all 176 months, no other ticker changed in any
column, and "had a value, now unknown" is **137 against the bar of 150**. **The engine's answer did not move** (a *Backtest observation*, never evidence - rule 5): the current weighting's pooled IC is -0.0022 over 176 months against -0.0021 before, 0 of 27 alternatives better or worse, control t 5.69.
**The side file is not part of the weekly download - re-run that script before any rebuild that
adds months**, or both companies go quietly back to "unknown" once their newest count is 460 days
old (`tests/test_class_share_count.py`). `scripts/rebuild_months.py` says so before it builds if
the side file is missing or its newest filing is over 150 days old - a note, never a refusal.

*How the two misses stood on 2026-12-02, kept for the record:*

- **b: 436 name-months go from a value to "unknown" against a bar of 150** - Visa 176, Berkshire
  123, Simon Property 69 and ten others. For those three the value lost was wrong. **Open: the
  class-level share count for Visa and Berkshire** - the SEC's `companyfacts` carries no per-class
  facts, so it has to come from the filings' own XBRL instances, a fetch change with no design
  yet. Until then they have no market value, Size score or valuation ratio in the engine. Write
  its criteria before building it. **Criteria written 2026-12-02 (06:00), not yet built:**
  `research/2026-11-19-engine-share-counts.md` section 9 - the per-class facts are measured to
  exist in every XBRL-era instance; Berkshire = cover A x 1,500 + B, Visa = its own class A
  as-converted diluted average; a side file joined in `_load_facts`; criteria e-k, fixed.
  **Second reader done 2026-12-02 (13:00), section 9e: cleared**, with two specifications - take
  the shortest period ending on the newest period end (the quarter in a 10-Q, never the year to
  date), and expect a <=1.2% step up at each 10-K. Next: the build (needs parquet).
- **a: one name-month over $4 trillion that is not real** - Simon Property, January 2012, $39.9T:
  its only share fact that month was a weighted average filed a thousand times too large, a
  source standing alone has no second opinion where there is no net income / EPS pair, and the
  backstop is a floor. The design's measurement could not see it (it had no price where the old
  rule had no count). **Standing, on purpose:** a ceiling is a fourth version written after a
  result, and needs its own criteria and another rebuild. One name-month in 66,657.

**What binds:** the rule's five numbers and its one exception are pinned to the note by
`tests/test_share_count_rule.py` - change the note, with a reason, before changing one;
`backtest_v2.record_at` must hand `record_as_of` the company's own splits, or every fact is read
as filed and the split fault returns silently (the same module tests it); and a rebuild is
`backtest_v2.py --shard k/K` in **small** shards (two months each, six at a time: 176 months in 68
minutes), because a controller that is stopped then loses minutes, not the run. **Since 2026-12-03
that is one command, `python scripts/rebuild_months.py presample main`** (then `lookahead` for the
control's arm; `--status`, `--minutes N` and a `STOP` file; `tests/test_rebuild_months.py`) - it
skips any shard already built, so the same command resumes. **Since 2026-12-08, `--base-run <id>`**
puts every shard on one named live run, so a rebuild made to test one change differs from the cached
months only by that change; name the cached months' own (`cache/v2_metrics/_build.json`). A run kept
for that purpose lives outside the prune in `%LOCALAPPDATA%\ScreenerRebuildBase` and is put back into
`runs/` if pruned (`ee8d481c489c` is kept there; `research/2026-12-08-registrant-before-the-cik-column.md`).
**First used 2026-12-08 (13:00): the registrant rule** (`backtest_v2.carry_first_ciks_back` - before the
2014-05-31 revision a symbol takes that revision's registrant if it was a member without a break) was
built and only `presample` and `extended` rebuilt, because the rule cannot reach a month after 2014-04;
`main` and `lookahead` were left as cached. All five criteria met (note section 9). The other two riders
that note names (dividends from `PaymentsOfOrdinaryDividends`; the bank rule and Beneish on the sector of
the time) did **not** ride with it - each still has its own criteria and waits for a rebuild of its own.

*The record as it stood before the build:*

Found while checking why `universe.min_market_cap` never fired
(`research/measurements/2026-11-19-market-cap-floor-never-fires.py`, part 4). The point-in-time
record builds market cap as price x filed shares (`pit_record.market_fields`), and for a handful
of names the share count it picks is not the listed line's:

- **Berkshire Hathaway (`BRK-B`) reads under $2B in 176 of 176 cached months** ($0.08B in 2012,
  $0.47B in August 2026).
- Under **$100M** - a size no index member has been - in **494 name-months across 16 tickers**:
  SPG 163, FOX 90, FOXA 90, BKR 67, SYK 34, BRK-B 15, PSA 6, ROP 6, LH 4, VTRS 4, ETN 3, ICE 3,
  AMCR 3, CMG 3, RMD 2, SW 1.
- Against that, only about 17 name-months under $2B are real (First Solar in 2012, AMD, Super
  Micro, NetApp).

**What it touches:** the engine's `size_log_mcap` (those names score as the smallest in their
sector) and every ratio with market cap in it - earnings yield, FCF yield, price-to-book,
EV-based multiples - for about 0.75% of name-months (494 of 65,495; 1.0% counting Berkshire's
other 161 months). **Not sized:** how far any ledger statistic moves. The causes were not
followed; the pattern suggests more than one (a class-A-equivalent count for Berkshire, a
per-class count for Fox, an operating-partnership or units figure for Simon Property, and
isolated months that look like a filing's units slip).

**To fix it** (a data fix, so it reruns every ledger row): follow each ticker's count to the
filing fact it came from before choosing a rule; then a plausibility bound where the record is
built - a guard in the record, not a market-cap filter on the universe, which would simply have
deleted Berkshire from the backtest. Until then this is one more reason engine numbers decide
nothing (rule 5).

**Traced and designed 2026-11-19 (13:00 session); still not built.**
`research/2026-11-19-engine-share-counts.md`. The paragraphs above understate it: measured against
the candidate rule, **1,992 name-months (3.06%, 135 tickers) carry a market value more than 10%
off, 473 of them by more than 10x, and 1,635 more have none where one is available** - against
the 494-655 found by looking only for values under $100M. Four causes, each followed to the filed
fact: a stale tag still read as "latest" (Simon Property's 8,000 shares dated 2012, Fox's 1);
a units slip downward (Stryker's 383); **the same slip upward, which the first check could not
see** (Garmin at $9.6 quadrillion); and **a logic error - the split basis is taken from the
month-end instead of from the day the count was filed**, so NVIDIA reads $304bn in June 2024
between $2,697bn and $2,928bn (194 name-months, 77 tickers, at exact split ratios). SEC Staff
Accounting Bulletin Topic 4.C is why the filed date is the right basis.

**Do not guard with the weighted-average share count alone.** It is the figure filed in
thousands or millions for ConocoPhillips for 97 months and for 55 other tickers; that guard would have
replaced correct counts. No single share concept in the filings is reliable.

**The candidate (version 3 in the note: a vote among three sources, net income / EPS as referee,
a 460-day staleness bound, the filed-date split basis, a $50M backstop) passed three of its four
criteria, which were committed before it was run, and failed the fourth:** it turns 436
name-months from a value into "unknown" against a bar of 150. 368 of those are Visa, Berkshire
and Simon Property, whose shipped values were wrong - but the bar was written without that
distinction and **is not to be lowered after the fact.** Visa and Berkshire have no usable count
in `companyfacts` at all (tagged per share class), so passing honestly needs the class-level
facts, a fetch change.

**Build order** (note section 7): decide criterion b in writing first; implement in
`pit_record.market_fields` with the EPS basis moved in the same change and a fixture per cause;
rebuild both eras' months (~95 minutes at the measured 81 months in 44) and rerun all 32 rows
(~20-30 minutes) - **about two and a half hours, so a 06:00 session with nothing else in it**;
then confirm the shipped and candidate columns agree on the rebuilt cache.

## Why this matters more than any feature

The system is now allowed to change its own methodology. The thing that decides
whether a methodology change was *good* is the backtest. So the backtest is
load-bearing in a way it never was before: a biased backtest doesn't merely
mislead a reader, it actively steers the self-improvement loop toward whatever
the bias favours.

`backtest.py` states its own limitations in its docstring. **Honestly on
survivorship, and not quite honestly on look-ahead** - measured 2026-10-01, item
2 below understates what the code does, because `simulate_monthly_scores`'s
`dynamic_cols` list recomputes four metrics and Momentum plus Risk carry six:

1. **Survivorship bias** - it uses today's S&P 500 constituents across the whole
   2020-present window. Companies that were removed, acquired, or went bankrupt
   are simply absent. Every strategy tested looks better than it was, and
   strategies tilted toward "stocks that are in the index today" look best of
   all. Value and distress-adjacent tilts are the most flattered, which is
   precisely where this screener's Valuation weighting lives.

2. **Look-ahead bias** - Valuation, Quality, Growth and Revisions scores are
   held constant from a single Phase-1 snapshot and applied backwards through
   history. Those numbers were not knowable at the historical rebalance dates.
   Only Momentum and Risk are honestly recomputed from trailing prices.
   **Corrected 2026-10-01: that last sentence is wrong.** `jensens_alpha` (25% of
   momentum) and `max_drawdown_1y` (28.57% of risk) are also held constant, and
   both are pure functions of a price history. **83.1% of composite weight is
   held constant, and 34.1 points of it depend on nothing but price.**

Together these mean: **a v1 backtest result cannot distinguish a genuinely
better methodology from one that better exploits hindsight.** Any changelog
entry claiming "validated by backtest" against v1 should be read sceptically.
**Measured 2026-10-01: at least 63.2% of name-months sit in the wrong decile**,
so this is not a caveat about precision - the sort itself is largely a different
sort.

## What v2 needs

**Point-in-time universe.** Reconstruct historical index membership rather than
projecting today's. Options worth researching: a historical constituents
dataset, or reconstructing from index-change announcements. If genuinely
unavailable for free, the fallback is to *measure and report* the survivorship
premium rather than pretend it's zero - run the same test on a
delisted-inclusive proxy universe and quote the gap.
**Membership itself is DONE and free** (`universe_history.py`, 2026-09-24).
**The price half is costed** (2026-09-30): $199/yr closes it, and the fallback
above is better-founded than this paragraph assumed - a point-in-time S&P 500
panel that exits acquisitions at the last traded close and no-price deletions at
zero is close to correct rather than a consolation prize, because those are the
index's own conventions.

**Point-in-time fundamentals.** Scores at each rebalance must use only data
published by that date. This means respecting reporting lags (a fiscal quarter
is not knowable on the quarter-end date - typically 30-90 days later). The SEC
EDGAR XBRL route is worth investigating; the owner has a separate working
project doing exactly this kind of primary-source pull, which may be reusable.

**Honest cost and capacity modelling.** Transaction costs exist in v1; also
consider bid-ask spread by market cap, and whether the model portfolio's
position sizes are achievable.

**A regression harness, not just a report.** The self-improvement loop needs to
ask "is candidate config B better than incumbent config A?" and get a
statistically meaningful answer - with confidence intervals, not a point
estimate. Deciding on a 0.3% return difference with no error bar is how the
system talks itself into noise.

## Suggested sequencing

1. **Quantify the damage first.** Before building anything, measure how much
   survivorship and look-ahead are worth in this specific setup. If it's 0.5%
   a year, v1 is usable with a caveat. If it's 4%, every existing validation
   claim needs retracting. This is a research task and it is the right first
   step - it tells you how hard to work on the rest.
   **DONE for survivorship 2026-09-24 - it is 4.3%/yr, the retract end**, and
   restated 2026-09-30 as **11.4% of the name-month panel**, which is the figure
   a look-ahead measurement should be made comparable to. See the step 1 section
   at the top.

   **DONE for look-ahead 2026-10-01 - it is >= 63.2% of the panel**, 5.5x
   survivorship on the same unit. See the step 1 section at the top. The method
   used was the price half of the comparison, which is exact and free; the
   fundamentals half of step 1 remains, and is the only part of step 1 open.

   **>>> THE NEXT STEP ON THIS PLAN IS STEP 3, NOT STEP 2. <<<**
   Look-ahead is the bigger bias here, so point-in-time fundamentals outrank the
   point-in-time universe. And **34.1 of the 83.1 held-constant weight points are
   free to fix** - the 28.0pp of price-restatable metrics plus the 6.1pp of
   price-derived ones - which makes that the cheapest honest improvement available
   and the thing to build first within step 3. *(DONE by `backtest_v2.py`, 2026-10-15; measured
   2026-12-03 at 33.11 of 34.46 - see step 3's last paragraph.)*
2. Point-in-time universe. **Not the bigger bias here** - the heading used to say
   "bigger bias, usually" and the 2026-10-01 measurement reversed it for this
   screener: 11.4% of the panel against >= 63.2%.
   **Component built 2026-09-24** (`universe_history.py`); not wired in.
   **No longer blocked on procurement as of 2026-09-30** - the price source is
   costed and chosen ($199/yr, Sharadar), and the decision is to buy it *after*
   step 3, not before. Free data covers 57% of the needed name-months, not the 40%
   previously recorded.
3. Point-in-time fundamentals with reporting lags. **Record layer BUILT and VALIDATED 2026-10-15
   (owner-run): `pit_record.py`, `tests/test_pit_record.py`; the fundamentals half measured at 72.5%.**
   **The rankings half of v2 is BUILT the same morning: `backtest_v2.py`** (`tests/test_backtest_v2.py`)
   scores every month-end 2020-01 .. 2026-09 from the point-in-time universe, `pit_record`, the
   month's split-adjusted close for valuation, the live fetch's own `price_history_fields` on the
   13 months of daily history for momentum and risk (exact against the live fetch), the month's
   momentum-rule reading, and the engine's pipeline in the live order - as **the filings-and-prices
   screener** (Revisions and `forward_eps_growth` at weight 0, `v2_config`). Members it cannot
   score are named by reason in `cache/v2_census.json`. End to end at the newest date: 0.881
   against the live inputs under the same weights, momentum and risk 0.9997 / 0.9996.
   **Step 4's first half is BUILT too: `backtest_v2_returns.py`** - IC, decile spreads and their
   month-to-month confidence intervals, caveats in every output. *Backtest observation, not
   decision-grade (rule 5):* over 80 months v2's IC is **-0.002 (95% -0.029 to +0.026)**; the same
   pipeline on today's filings (a labelled diagnostic arm, v1's look-ahead on purpose) shows **+0.050,
   t 4.7** - the look-ahead manufactures the whole result. `research/2026-10-15-pit-record-validation.md`
   section 5c. **(d) DONE the same evening:** the rebuild's operating income now adds back filed
   restructuring and impairment charges, because the live screener's is the source's pre-special-items
   row (`research/2026-10-15-earnings-definition.md`); D&A falls back to depreciation + amortisation.
   EV/EBITDA coverage 71% -> 86%, net debt / EBITDA 72% -> 88%; composite Spearman 0.885 -> 0.880 (the
   validation note, section 5 item 4). Total debt remains the weakest input.
   **Next:** step 2 (the census's `no_current_record`
   names - prices and filings by CIK); step 4's second half (A/B of two configs with intervals). **Data layer BUILT 2026-10-09 (owner-run):**
   `pit_fundamentals.PointInTime` answers instant / annual / quarter "as filed by date d" from the
   census's XBRL facts cache (restatements count from their filing date; comparatives in later
   filings change nothing; tag switches keep the series). Not imported by v1 or production
   (`tests/test_pit_fundamentals.py`). Next: the 34.1 price points, then v2 recomputing each
   fundamentals metric per month from this layer - in one piece. **Now ahead of step 2.** Start
   with the 34.1pp that needs no data source; then size the 49.0pp fundamentals
   half via SEC EDGAR XBRL `companyconcept` (free, carries a `filed` date per
   fact); expect the 9.0pp of analyst-estimate metrics to be reportable only as
   permanently unmeasurable.
   **2026-12-03: that "Next" (written 2026-10-09) was already DONE by `backtest_v2.py` on 2026-10-15
   and kept being copied forward** - `research/2026-12-03-v2-free-points-and-tag-gaps.md`. On the 176
   built months 33.11 of the 34.46 free points are recomputed every month with no ticker frozen; the
   other 1.35 (`price_target_upside`) divides by the analysts' target and was never free (weight 0 in
   v2; `tests/test_backtest_v2.py::test_v2_scores_every_free_metric_whose_inputs_have_a_free_history`).
   The fundamentals half is `pit_record.py`. (i) **XBRL tag coverage** - the filings record misses
   gross profit for 169 stocks, dividends 117, interest 100, capex 66, EBITDA 56, long-term debt 59
   that the live fetch has (5.36 weight-points per stock re-mixed on the newest month). **REFUSED as a
   build 2026-12-03 (13:00)** after its second reader measured criterion a (note sections 6-7): only
   `PaymentsOfOrdinaryDividends` passes (~0.07 points), the interest lever fails, and the long-term
   debt fallback cannot meet criterion c (it moves `totalDebt_bs`). **The next rebuild made for any
   other reason appends `PaymentsOfOrdinaryDividends` to `C["dividends"]` - tried after the existing
   tags' `"@dividends"` family, never inside it - and checks criterion c.** ~~The live Next: step 2,
   survivorship, by `plan/research-engine.md` 4(d)'s route.~~ **Survivorship's free half is DONE
   2026-12-03 (owner-run):** the registered test `only-size-extended` put back the 5,675 departed
   member-months free data covers (scored coverage of 2012-2019 65.8% -> 77.4%) and Size's lead went
   +0.030 -> +0.003 (change -0.027, t -4.67) - "consistent with survivorship, not confirming", and the
   registered prediction was wrong (`research/2026-10-20-free-survivorship-sources.md` section 10; a
   *Backtest observation*). The acquired and bankrupt members (51.5% of the gap) have no free
   monthly prices and stay stated, not bought. **The live Next:** `plan/research-engine.md` 4(e) -
   measure today's sector labels against the point-in-time GICS sector on the historical months
   (the 96 Wikipedia revisions and the label table are already cached by the 12-03 inputs builder)
   before changing anything.
4. A/B regression harness with confidence intervals.
5. Wire it into the improvement engine as the validation gate.

## Interim rule

Until v2 exists, **live IC measurements from the data loop are more trustworthy
than backtest results**, because they are genuinely out-of-sample and
forward-looking. Weight methodology decisions accordingly, and say in
`METHODOLOGY_CHANGELOG.md` which evidence type was used.
