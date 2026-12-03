# The instrument's "next step" was already done; the free gap left inside the scored universe is XBRL tags

**2026-12-03, 06:00 session (BUILD day; the owner's instrument item, step 2).** No production code,
no file in `v2_experiments.RESULT_PATHS` touched, so no ledger row is staled. Under CLAUDE.md rule 5
nothing here is evidence for a weight: it measures what the backtest *can compute*, never what
anything returns.

**In one paragraph.** `OWNER_FOCUS.md` (2026-12-01 item), CLAUDE.md priority 3 and
`plan/backtest-v2.md` all named "the 34.1 free points" as the instrument's next step: the composite
weight that `lookahead.py` classes as restatable from one month-end price or derivable from a price
history, and which v1 holds constant. **`backtest_v2.py` has recomputed them every month since it
was built on 2026-10-15**; the "Next" line was written on 2026-10-09 and copied forward without
being re-checked. Measured on the 176 built months: **33.11 of the 34.46 points are recomputed per
month, with no ticker frozen in any of them**; the remaining **1.35 (`price_target_upside`) was never
free** - it divides by the analysts' mean target, which has no free history, and v2 correctly gives
it weight 0. A test now pins that both ways. The instrument's real remaining free gap *inside the
scored universe* is **coverage of the filed inputs**: a filings-only record lacks whatever XBRL tag a
company did not use, and on the newest built month that costs **5.36 composite weight-points per
stock on average** against the live fetch (section 2), almost all of it six raw fields. Section 3
lists which concepts those companies actually file, and section 4 is the build, with its pass/fail
criteria written before any code.

---

## 1. The free points (`research/measurements/2026-12-03-v2-free-points.py`, JSON beside it)

For every metric with composite weight under today's `config.yaml`, over the 176 months
2012-01-31..2026-08-31 in `cache/v2_metrics/`. "Frozen" counts tickers with more than 12 non-null
months and a single distinct value - what holding a metric constant from one snapshot produces.

| Bucket (`lookahead`) | Metric | Weight | v2 scores it | Frozen tickers | Median coverage | Changed month to month |
|---|---|---|---|---|---|---|
| price-restatable | fcf_yield | 9.90 | yes | 0 | 0.765 | 0.999 |
| | ev_ebitda | 5.50 | yes | 0 | 0.779 | 0.999 |
| | size_log_mcap | 5.00 | yes | 0 | 0.982 | 0.999 |
| | earnings_yield | 4.40 | yes | 0 | 0.954 | 0.999 |
| | ev_sales | 2.20 | yes | 0 | 0.866 | 0.999 |
| | price_target_upside | 1.35 | **no (no free history)** | - | 0 | - |
| price-derived | residual_momentum | 3.25 | yes | 0 | 0.988 | 1.000 |
| | max_drawdown_1y | 2.86 | yes | 0 | 0.998 | 0.367 |

- `max_drawdown_1y` changes in only 37% of month pairs because a trailing year's worst fall repeats
  while its peak and trough stay inside the window; it has a median of 129 distinct values per
  ticker over 176 months, so it is recomputed, not frozen.
- `residual_momentum`'s minimum coverage is 0: its 37 monthly closes need prices from 2010-11, so
  **2012-01..2013-10 (22 months) carry none** and the engine shares its weight inside Momentum.
  Already stated in the changelog's 2026-11-24 entry; repeated here because it is the one place
  the free points are not free in every month.
- Two statement metrics show "frozen" tickers that are not: `net_debt_to_ebitda` 36 (all at 0.0,
  the engine's value for a net-cash position) and `sustainable_growth` 5 (all 0.0). Design, not a
  defect.

**So:** of `lookahead.weight_buckets(cfg)`'s 34.46 "free" points, 33.11 are done and 1.35 belong
with the analyst-estimate metrics, which v2 openly sets to 0 (15.85 points in all,
`backtest_v2.UNMEASURABLE_METRICS`). `tests/test_backtest_v2.py::test_v2_scores_every_free_metric_whose_inputs_have_a_free_history`
fails if a free-bucket metric is zero-weighted without an estimate input, or scored with one.

`lookahead.py` itself is left as it is: it measures *v1's* bias, and for that purpose restating
`price_target_upside` at a historical price with today's target held constant is the right
experiment. "Free to fix" was the plan's phrase, not the module's.

## 2. Coverage: where v2's filings record is thinner than the live fetch (`2026-12-03-v2-statement-coverage.py`)

v2's newest built month (2026-08-31) against the newest live run (`6336c3509735`, 2026-12-03's),
on the 496 tickers in both. The dates differ by three months, so a few differences are a filing in
between; a field NaN in v2 for a company the live fetch has is almost always a tag v2 does not read.
"Lost" is weight x share of stocks scored live and not in v2: those stocks are scored in v2 on a
different mix of the same category (the engine shares a missing metric's weight among the others),
not on less weight - so it is a measure of how far v2's screener is from the live one, not of
missing points.

| Metric | Weight | v2 coverage | Live coverage | Live only | v2 only | "Lost" |
|---|---|---|---|---|---|---|
| gross_profit_assets | 4.84 | 0.579 | 0.885 | 153 | 1 | 1.493 |
| fcf_yield | 9.90 | 0.798 | 0.913 | 62 | 11 | 1.238 |
| roic | 6.38 | 0.819 | 0.903 | 43 | 1 | 0.553 |
| ev_ebitda | 5.50 | 0.802 | 0.897 | 49 | 2 | 0.543 |
| net_debt_to_ebitda | 4.40 | 0.790 | 0.897 | 55 | 2 | 0.488 |
| sustainable_growth | 1.95 | 0.657 | 0.871 | 111 | 5 | 0.436 |
| beneish_m_score | 1.76 | 0.724 | 0.843 | 61 | 2 | 0.216 |
| piotroski_f_score | 3.52 | 0.968 | 0.994 | 14 | 1 | 0.099 |
| (seven others) | | | | | | 0.30 |
| **Total** | | | | | | **5.36** |

A bank-like stock (46 in the live run) is scored on `bank_metric_weights` in Valuation and Quality,
where most of these metrics carry 0; a gap there changes nothing and is not counted (counting it gave
5.48 on a first pass). Raw fields NaN in v2's rebuild among the 284 tickers with any counted gap:
**grossProfit 169** (and the Beneish cost-of-goods inputs with it), **dividendsPaid 117**,
**interestExpense 100**, **capex 66**, **longTermDebt 59**, **ebitda 56**, the Beneish SG&A / PP&E /
receivables inputs 69-162. By sector the
gross-profit gap is Financials 34, Industrials 32, Utilities 27, Real Estate 19 - so part of it is
companies whose income statement has no cost-of-sales line at all, where the live source synthesises
one. That part is definitional, not a missing tag, and section 4 keeps the two apart.

## 3. What the gap companies file (`2026-12-03-v2-tag-discovery.py`)

One `companyfacts` download for each of the 278 companies with a gap in one of the six fields (bank-
like stocks excluded where the bank profile gives the metric weight 0), keeping only which us-gaap
concepts each files with USD facts in a 10-K or 10-Q (`data/sec/pit/concept_census/`, gitignored).
"Record tag" means a concept `pit_record.C` already reads for the field; "since 2025" means a period
ending on or after 2025-01-01.

| Field | Gap companies | File no candidate since 2025 | Already file a record tag since 2025 | ... only in 10-Ks |
|---|---|---|---|---|
| grossProfit | 169 | **89** | 13 | 2 |
| dividendsPaid | 117 | **72** | 15 | 5 |
| interestExpense | 100 | 7 | 22 | 10 |
| capex | 66 | 3 | 15 | 3 |
| longTermDebt | 59 | 13 | 17 | **12** |
| ebitda | 56 | 0 | **46** | 2 |

What it shows - three different kinds of gap, which need three different fixes:

1. **Concepts the record does not read (a tag list fix).** The candidates found most often:
   interest - `InterestAndDebtExpense` 13, `InterestExpenseOperating` 12; dividends -
   `PaymentsOfOrdinaryDividends` 21; capex - `PaymentsForCapitalImprovements` 12,
   `PaymentsToAcquireOtherProductiveAssets` 11, `PaymentsToAcquireRealEstate` 13; gross profit -
   `CostOfGoodsAndServiceExcludingDepreciationDepletionAndAmortization` 23. Each is a *candidate*:
   whether it means what the engine's input means is decided in section 4 by agreement with the live
   figure, not by its name. Several names that match the patterns are rejected outright because they
   measure something else: `InterestPaidNet` (78 - cash paid, not the expense),
   `InterestIncomeExpenseNet` / `...NonoperatingNet` (net of interest *income*, can change sign),
   `PaymentsOfDividendsMinorityInterest` and `...PreferredStock...` (not the common dividend),
   `PaymentsToAcquireBusinessesNetOfCashAcquired` (acquisitions are not capex), and the
   `...AccumulatedDepreciation...` / `...AmortizationExpenseYearN` disclosures (balances and
   schedules, not the year's charge).
2. **The figure is filed, but not where the record looks (a formation fix).** EBITDA is the clear
   case: 46 of its 56 gap companies file a record tag, and in **44 of the 56 the missing half is EBIT,
   not D&A** - no `OperatingIncomeLoss` (the Exxon case of 2026-10-24) and then the fallback
   `pretax + interest` fails because interest expense is missing too. So **fixing interest expense is
   what fixes EBITDA**, and with it EV/EBITDA, net debt / EBITDA and ROIC (5.5 + 4.4 + 6.38 points of
   weight). Long-term debt is the other: 12 of the 17 companies that file a record tag file it only
   in 10-Ks, so the record, which reads the balance sheet at the latest quarter's date, finds nothing.
3. **Nothing to find (a definitional gap, stated rather than filled).** 89 of the 169 gross-profit
   gaps file no cost-of-sales concept at all - utilities, REITs, insurers and exchanges whose income
   statements have no such line; the live source synthesises one. 72 of the 117 dividend gaps file
   no dividend concept since 2025, which for most will mean they paid none; reading absence as zero
   is a definitional choice with consequences (sustainable growth = ROE x retention) and is **not**
   part of this build.

## 4. The build, and its criteria - written before any code

**Proposal status: REFUSED** (2026-12-03, 13:00 session, second reader; sections 6-7: step 3 cannot
meet criterion c, and of seven candidates only the dividends concept passes criterion a - about 0.07
of 5.36 points, not worth a rebuild on its own; it rides with the next rebuild) - was: widen backtest v2's filed-input reading (`pit_record.C` tag tuples,
`sec_fundamentals.FACT_CONCEPTS`) and let a balance-sheet item disclosed only at the year end stand
in for the latest quarter, under criteria a-f below; for a session that did not write this note to
review, then build or refuse.

The build, in order (one session; budget the 176-month rebuild, ~70 min, and the 32-row rerun,
~25 min with `--jobs 4`):

1. **Add the candidate concepts to `sec_fundamentals.FACT_CONCEPTS`** and refresh the facts cache
   once (`refresh_companyfacts(force=True)`, ~3 min). First check every live reader of
   `facts.parquet` selects concepts by name and so cannot be moved by extra rows - a live figure
   that moves is a failed build, because this is a backtest change. The readers found by grep on
   2026-12-03: `generate_dashboard.py` (~line 1122, a cached read for the page), `sec_crosscheck.py`,
   `valuation_history.py` and `sec_fundamentals.py` itself (`refresh_companyfacts` callers); plus
   `backtest_v2._load_facts`, which is the point. `facts.parquet` is also one of
   `v2_experiments.DATA_SOURCES`, so the refresh alone stales the ledger's data half - the rerun in
   step 4 covers it.
2. **Append** each accepted candidate to the end of its `pit_record.C` tuple (first with data wins,
   so nothing that has a value today can change - criterion c checks it).
3. **The year-end fallback for long-term debt only**: where no value exists at the latest quarter's
   date, the latest 10-K value no more than 15 months old. Not for any other field in this build.
4. Rebuild (`python scripts/rebuild_months.py presample main`, then `lookahead`), rerun every ledger
   row, `report`, and quote the ledger's movement as a *Backtest observation* only (rule 5).

**Criteria, fixed here before any code; not to be adjusted after a result:**

- **a. Each candidate earns its place by agreement, not by its name.** On v2's newest built month,
  among the companies the candidate fills where the live run also has the field, its value is within
  **10%** of the live value for at least **80%** of them (the months differ, so some timing
  disagreement is expected). A candidate below that bar is **not added** - it is listed in this note
  as refused with its agreement rate. No candidate is added that fills fewer than **3** companies.
- **b. The year-end fallback earns its place the same way** (criterion a's bar, on long-term debt).
- **c. Nothing that had a value moves.** Across all 176 months, every raw field that was finite
  before the build is unchanged after it, for every name-month; only NaN -> value changes are
  allowed. A single exception fails the build.
- **d. Prediction, reported pass or fail:** on the newest built month the coverage measurement's
  "lost" total (section 2, re-run with the same script) falls from **5.36 to 4.5 or below**, and
  EBITDA's live-only count from **56 to 30 or below** (interest expense is the lever).
- **e. No live figure moves** (step 1's check): the published payload regenerated from the newest
  run with the build's code is byte-identical (`scripts/rehearse_publish.py`), because nothing in a
  published run may read the new concepts.
- **f. The definitional gaps stay gaps:** no zero-dividend imputation, no synthesised gross profit,
  and the 89 + 72 companies are stated in the build's note as the residual.

What this build cannot do, said in advance: it narrows the difference between v2's screener and the
live one; it does not touch survivorship (23% of member-months unscored over the 176 months, 41% in
2012 - `plan/research-engine.md` 4(d)) and cannot make the 15.85 analyst-estimate points measurable.

## 6. Second reader's review (2026-12-03, 13:00 session) - written before any candidate was measured

Read against `pit_record.py` as it stands. Three findings, the first two from the code alone:

1. **Step 3 (the year-end fallback for long-term debt) cannot meet criterion c, by construction.**
   `totalDebt_bs = _nan_sum(longTermDebt, current debt, leases)` (`pit_record.py` ~line 605). For a
   company whose long-term debt is NaN today but whose current debt or leases are filed, total debt
   is already *finite* - so filling long-term debt changes a finite raw field, and enterprise value
   with it, and so EV/EBITDA and EV/sales for names that already had them. Criterion c says a single
   exception fails the build. Loosening c to admit it would be changing a criterion to fit a design,
   and the fallback would also mix a year-old balance with this quarter's current debt. **Step 3 and
   criterion b are refused**; a session that wants them writes a separate proposal whose criteria
   own the total-debt consequence.
2. **Appending to the tag tuples, as step 2 says, can also move a finite value** - through the
   multi-tag family. `Filed._pick` tries each concept in `C[key]` alone, and only then `"@key"`, the
   whole family as one series. A value formed today by the family (a trailing year whose pieces come
   from two tags) would be displaced by an appended tag that can form one alone; and an appended
   tag inside the family can supply a period the family lacked. So the build must try the new
   concepts **after** the family of the current ones (a separate `EXTRA` tuple per key, consulted
   last), which keeps criterion c true by construction rather than by luck. The measurement below
   uses exactly that order.
3. **Added criterion a2, fixed here before the measurement:** an interest-expense candidate is in
   the build to form EBIT where operating income is not tagged (`pretax + interest`), so the EBITDA
   it forms must meet criterion a's bar (10%, 80%, at least 3 companies) against the live EBITDA too.
   A candidate that agrees on interest and not on EBITDA moves v2 away from the live screener on the
   metrics it was added for, and is refused.

The cost-of-goods candidate (`CostOfGoodsAndServiceExcludingDepreciationDepletionAndAmortization`)
is *not* refused on its name: gross profit before depreciation is what Compustat's COGS (which
excludes depreciation) gives, so it is arguably closer to Novy-Marx's construction, not further.
Criterion a decides it like the rest.

Criterion a is measured by `research/measurements/2026-12-03-v2-tag-candidates.py` (JSON beside
it); its result is section 7.

## 7. Criterion a, measured - and the decision (2026-12-03, 13:00 session)

`research/measurements/2026-12-03-v2-tag-candidates.py` (JSON beside it): 276 gap companies'
`companyfacts` downloaded once, candidate facts cached in `data/sec/pit/candidate_facts.parquet`
(gitignored); each candidate tried alone, after the record's own concepts and their family, at v2's
newest month (2026-08-31), against live run `6336c3509735`.

| Candidate | Filled | Comparable | Within 10% | a (>= 80%, n >= 3) | a2 (EBITDA) |
|---|---|---|---|---|---|
| `InterestAndDebtExpense` | 10 | 10 | 60% | **fail** | 5 of 9 - fail |
| `InterestExpenseOperating` | 11 | 11 | 100% | pass | 2 of 2 comparable - **fail** (n < 3) |
| `PaymentsOfOrdinaryDividends` | 17 | 16 | 100% | **pass** | - |
| `PaymentsForCapitalImprovements` | 10 | 8 | 38% | fail | - |
| `PaymentsToAcquireOtherProductiveAssets` | 9 | 8 | 25% | fail | - |
| `PaymentsToAcquireRealEstate` | 7 | 7 | 0% | fail | - |
| `CostOfGoodsAndServiceExcludingDepreciationDepletionAndAmortization` | 22 | 22 | 68% | fail | - |

What the failures look like, so nobody re-proposes them as near misses: the capex candidates are
*parts* of capital spending (Welltower's capital improvements are $1.17bn against a total the live
source reads as $34m; Weyerhaeuser's $52m against $543m); `InterestAndDebtExpense` disagrees most for
the oil companies (ConocoPhillips $798m against $1,107m, Occidental $1,038m against $833m); and the
cost-of-goods-before-D&A line agrees within 4% for most non-utility filers and by 40-115% for the
utilities and energy companies (PSEG, NiSource, Pinnacle West, Kinder Morgan), where the live source
builds a different cost line. Restricting that candidate by sector now would be fitting the bar to
the result, and is not done.

**Decision: REFUSED as a build.** One concept of seven earns its place, and it is the least
important: `PaymentsOfOrdinaryDividends` fills dividends for at most 17 companies, which reaches one
metric (sustainable growth, weight 1.95) - **at most ~0.07 of the 5.36 weight-points** of section 2.
The proposal's lever, interest expense into EBIT, fails criteria a and a2, so prediction d (5.36 ->
4.5; EBITDA gaps 56 -> 30) would certainly fail. A 176-month rebuild and a 32-row rerun (~2 hours of
a session, and a ledger exposed to a half-finished state) buys almost nothing; that trade is the
reason, not any criterion being relaxed.

**What carries forward:** `PaymentsOfOrdinaryDividends` has met criterion a and may be appended
(after the family, per section 6 item 2) **in the next rebuild that happens for another reason** -
survivorship (`plan/research-engine.md` 4(d)) or a class-share side-file refresh - with criterion c
checked on that rebuild. And the EBITDA gap is **not** a missing tag: for 44 of 56 gap companies
there is no `OperatingIncomeLoss`, and no interest concept forms EBIT that agrees with the live
figure. A future proposal on it starts from how the live source forms those companies' EBITDA, not
from another tag list.

## 8. Sources

Not a literature note: every number is a measurement on this repository's own caches, reproducible
with the three scripts named above (JSON beside each). The XBRL element definitions relied on for the
rejections in section 3 are the US GAAP Financial Reporting Taxonomy's
(https://xbrl.us/xbrl-taxonomy/ - element names are self-describing for these; `InterestPaidNet`'s
cash basis and `...NonoperatingNet`'s netting are in their standard labels) - **not read** element
by element this session; criterion a's agreement test is what decides acceptance, not the label.
