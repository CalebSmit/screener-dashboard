# The filed-revenue reader dates Amazon's fiscal year to a quarter-end (2026-12-27)

**Weekend 13:00 session, queue.** The 06:00 session's Next waits on Monday's run, so this session took
the item carried in every Set aside since 2026-12-16: *Piotroski's missing signals under the switch*.
Reading it found a defect in the filed-revenue reader that is larger than the Piotroski question.

## 1. What was found

Piotroski's signals 8 (gross margin up) and 9 (asset turnover up) compare the latest fiscal year's
revenue with the year before's (`factor_engine`, section 8 of `compute_metrics`). Counted on the last
Yahoo run (`d6b47dd892a7`, 2026-12-07) and on the 2026-12-25 run (`74f54b93ca8d`, filed revenue):
signal 8 untestable 54 -> 65 stocks, signal 9 1 -> 17; 30 F-scores differ. Fifteen stocks lost signal 9.
Most of them have no filed fiscal-year revenue for reasons already on record - the banks (FITB, HBAN,
MTB, RF, SYF, TFC, IBKR file no concept the reader holds), APA (no us-gaap revenue concept since 2021),
DTE and XEL (fixed 2026-12-27 by the utility concept, live from the 12-28 run), XOM, LHX, CPT, VMRK.

**One is a defect of the reader: Amazon.** Its filings give a twelve-month revenue of $797.5B but no
fiscal-year revenue, no year before and no three-years-back figure. Its facts show why:
`NetIncomeLoss` has 340-380-day facts ending 2026-03-31, 2026-06-30 and 2026-09-30, **from 10-Qs** -
Amazon's quarterly cash-flow statement carries trailing-twelve-month columns. The reader takes "the
latest fiscal year" as the latest end of any 340-380-day net-income or revenue fact, from any form
(`filed_revenue.revenue_fields`, `fy0`; the same line in `pit_record.statement_fields`). So Amazon's
fiscal year is dated 2026-09-30, no revenue fact of a year ends there, and every fiscal-year field is
read at a date where no fiscal year ended. Its revenue is a 10-K fact for every year 2021-2025
(RevenueFromContractWithCustomerExcludingAssessedTax, FY2025 $716.9B).

The 2026-12-09 read-back (`research/2026-12-08-revenue-from-the-filings.md` section 9.3) listed AMZN
among five stocks lacking only the three-years-back figure and called them "spin-offs and recent
listings". Amazon is neither; that sentence was wrong about it.

What the page loses for Amazon today: fiscal-year revenue feeds 3-year revenue growth (Growth),
Beneish (Quality), operating leverage, and Piotroski signals 8 and 9 (Quality) - its F-score fell 5 -> 4
when the two signals became untestable, which the raw-count design scores as fails (section 4).

## 2. What practice says a fiscal year is

The SEC's own record says it in two places a reader can check: a fiscal year's figures are the ones a
**10-K** reports (Form 10-K is "the annual report", General Instructions A), and every XBRL fact
carries the filing's `fp` (fiscal period focus), which is `FY` only in an annual report. A twelve-month
column in a 10-Q is a trailing window, not a fiscal year. The reader already knows this - it ranks
versions of one fact with `_annual_report = days 340-380 and form 10-K` - but it did not apply the
same test when choosing *which* year is the latest.

## 3. The rule and the criteria, committed before the measurement first ran

**Rule (`ANNUAL_ONLY`):** the latest fiscal year is the latest end of a 340-380-day net-income or
revenue fact **reported in a 10-K or 10-K/A**. Nothing else changes - not the twelve months, the
quarters, the concepts, the guard.

Script: `research/measurements/2026-12-27-fiscal-year-from-annual-reports.py` (output `.json` beside
it), on the 2026-12-25 run, behind the 2026-12-26 script's controls K1-K3 (reproduce the run's metrics,
ranking and filed revenue exactly). Criteria, all pre-written; failing any one leaves the reader as it
is, with no variation tried as a near miss:

- **C1, the right year.** Every stock whose fiscal-year revenue the rule fills or changes is within
  **5%** of Yahoo's last served fiscal-year Total Revenue (run `d6b47dd892a7`, 2026-12-07).
- **C2, only the misdated move.** No stock whose fiscal year both rules date alike has any revenue
  field changed.
- **C3, an ordinary day.** The 2026-12-26 note's P3 bounds: Spearman of composites >= 0.993, new
  top-25 names <= 2, no top-25 name below 40, median rank move <= 7, 90th percentile <= 26.
- Reported: which stocks are dated differently, each changed stock's figures and scores, coverage of
  every revenue-reading metric, exposures.

## 4. The measurement

First run committed as `6fce8d3` (the only edit between the criteria commit and it: a numpy bool made
JSON-serialisable; no rule or criterion touched). Controls K1-K3 exact: the run's eight
revenue-reading metrics, its 498-stock ranking (largest composite difference 0.0) and its filed
revenue all reproduced.

- **Dated differently: one stock, AMZN** (2026-09-30 -> 2025-12-31). Every other ticker's latest
  fiscal year is the same under both rules.
- **AMZN's fields:** fiscal year none -> $716.924B, year before none -> $637.959B, three years back
  none -> $513.983B; twelve months unchanged at $797.455B. The guard passes.
- **C1 passes:** fiscal-year revenue / Yahoo's 2026-12-07 figure = **1.0000**.
- **C2 passes:** no other stock has any revenue field changed.
- **C3 passes:** Spearman 1.0; no new top-25 name; none below 40; median rank move 0, 90th percentile
  0, largest 6 (AMZN #470 -> #464; 35 ranks move, the percentiles around it).
- Reported: AMZN gains `revenue_cagr_3yr` 11.7%, `beneish_m_score` -2.59, `operating_leverage` 1.34,
  Piotroski 4 -> 5 (signals 8 and 9 testable again); Quality 31.0 -> 34.1, Growth 36.2 -> 42.1,
  composite 34.49 -> 35.96. Coverage +1 each for 3-year growth, Beneish and operating leverage.
  Exposure to Growth -0.0449 -> -0.0460, every other category within 0.0003.

## 5. Decision

**Built the same session** (changelog 2026-12-27 (13:00)). This is a defect, not a choice between
defensible definitions: the reader's own `_annual_report` test already says a fiscal year is what a
10-K reports, and the fix applies that test in the one place it was missing. It is held to an
independent source (Yahoo's pre-outage figure, equal to the dollar) and moves no other stock.
`filed_revenue.py` and `pit_record.py` changed together; a test with a 10-Q trailing-twelve-month
column fails on the old code in both; AMZN joins the sample that holds the two readers equal.

**The Piotroski question this started from** - most of the fifteen stocks that lost signal 9 have no
filed fiscal-year revenue for reasons already on record (banks, APA, XOM, LHX, CPT, VMRK) or fixed
today (DTE, XEL, AMZN). Piotroski scores an untestable signal as a fail (the raw count, by design,
`factor_engine` section 8: "7 of 7 testable is not 9 of 9"), so those stocks' F-scores are lower by
up to two points while the switch is on. That is the existing missing-signal rule applied to a larger
population, not a new defect, and it is not changed here. **Not examined:** why XOM's, LHX's and CPT's
fiscal-year revenue is not read - each is a tag or filing question for its own note (XOM has no
340-380-day fact in the cache at all, which looks like a cache gap rather than a concept gap).
