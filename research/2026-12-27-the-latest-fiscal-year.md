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

(Filled in after the first run.)

## 5. Decision

(Filled in after section 4.)
