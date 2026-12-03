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
company did not use, and on the newest built month that costs **5.48 composite weight-points per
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
| fcf_yield | 9.90 | 0.798 | 0.913 | 68 | 11 | 1.357 |
| roic | 6.38 | 0.819 | 0.903 | 43 | 1 | 0.553 |
| ev_ebitda | 5.50 | 0.802 | 0.897 | 49 | 2 | 0.543 |
| net_debt_to_ebitda | 4.40 | 0.790 | 0.897 | 55 | 2 | 0.488 |
| sustainable_growth | 1.95 | 0.657 | 0.871 | 111 | 5 | 0.436 |
| beneish_m_score | 1.76 | 0.724 | 0.843 | 61 | 2 | 0.216 |
| piotroski_f_score | 3.52 | 0.968 | 0.994 | 14 | 1 | 0.099 |
| (seven others) | | | | | | 0.30 |
| **Total** | | | | | | **5.48** |

Raw fields NaN in v2's rebuild among the 288 tickers with any such gap: **grossProfit 173** (and the
Beneish cost-of-goods inputs with it), **dividendsPaid 117**, **interestExpense 104**, **capex 70**,
**ebitda 60**, **longTermDebt 60**, the Beneish SG&A / PP&E / receivables inputs 63-166. By sector the
gross-profit gap is Financials 34, Industrials 32, Utilities 27, Real Estate 19 - so part of it is
companies whose income statement has no cost-of-sales line at all, where the live source synthesises
one. That part is definitional, not a missing tag, and section 4 keeps the two apart.

## 3. What the gap companies file (`2026-12-03-v2-tag-discovery.py`)

*Filled in below once the download finishes (one `companyfacts` per gap company).*

## 4. The build, and its criteria - written before any code

*Below, after section 3.*
