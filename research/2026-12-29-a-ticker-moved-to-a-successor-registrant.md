# A ticker moved to a successor registrant: Sysco's filings left the cache (2026-12-29)

**Kind:** a documented failure on the live page, its cause, and a data-source fix. No weight,
formula, metric or threshold changes.

## 1. What the page showed

The 2026-12-29 run was the first since 2026-12-25 and the first to read the weekly SEC refresh made
at 00:18 that morning. Comparing the two published pages
(`research/measurements/2026-12-29-first-run-under-revenue-reader-changes.py 4fdba2e 97954b0 SYY`):

| SYY | 2026-12-25 | 2026-12-29 |
|---|---|---|
| rank | 279 | **218** |
| composite | 49.42 | 51.72 |
| revenue growth | 2.8% | empty |
| 3-year revenue growth | 3.5% | empty |
| EV / sales | 0.60 | empty |
| Beneish M | -2.58 | empty |
| Piotroski F | 6 | 5 |
| earnings variability (weight 0) | present | empty |

`kpis.revenue_source.left_out` gave the reason on the page: *"No 10-K or 10-Q for it is in the SEC
filings the run reads"*, and the health check's filings note listed SYY among "stocks with no 10-K
or 10-Q in the SEC cache filed in the last 165 days". So the page was honest that the figures were
missing. But it moved Sysco 61 places for a change in the SEC's registry, not in Sysco's business.
Revenue is read from the filings for every stock while the 2026-12-10 switch is on, so a stock that
leaves the cache loses four weighted revenue metrics, and its other metrics in those categories
carry the weight.

## 2. Cause

`sec_fundamentals.refresh_companyfacts` asks for each ticker's `companyfacts` under the CIK that
the SEC's `company_tickers.json` names. That file was refreshed on 2026-12-23 and now gives SYY to
**Sysco Holdings Corp, CIK 2134688**. It was "New Slider Holdco, Inc." until 2026-07-20 and has
filed only Forms 3 and 4 and a Schedule 13D (2026-12-18). Every 10-K and 10-Q to date is under
**Sysco Corp, CIK 96021**: the 10-K for the year to 2026-06-27 (filed 2026-08-21) and the 10-Q to
2026-09-26 (filed 2026-11-04). On 2026-12-22 Sysco Corp also filed two EFFECT notices. That is the
shape of a holding-company reorganisation: a new parent becomes the successor issuer of the listed
shares, and the old company carries on as its subsidiary (`research/measurements/2026-12-29-syy-cik-probe.py`,
the SEC `submissions` records of both CIKs).

The refresh's existing follow-up, the co-registrant rule of 2026-11-18, does not reach this case.
It follows a filing **gap** in the listed registrant's own record to filings on which the listed
company is the first registrant. The holding company has no record to have a gap in, and it is on
none of the old company's filings.

**Backtest v2 already solved the historical form of this** on 2026-10-24
(`backtest_v2._load_facts`, `facts_predecessor.parquet`): 773 member-months in 2012-2019 had no
filings because the company was fetched under today's CIK. Its reasoning applies unchanged. The
predecessor's filings were public at the time and are the company's own under its earlier name.
The live refresh had no equivalent, because until now a reorganisation had not happened *during*
the live screener's life.

## 3. The fix (`sec_fundamentals.PREDECESSOR_REGISTRANTS`, `predecessor_rows`)

- An explicit table, ticker -> predecessor CIK. Each entry carries in its comment the SEC record
  that justifies it (a test fails without the CIK in the comment). Today it has one entry, SYY ->
  96021.
- The predecessor is read **with** the listed registrant, never instead of it. Only its periodic
  facts **filed before the listed registrant's own first periodic filing** are kept, and all of
  them while it has none. So the entry retires itself: when Sysco Holdings files its first 10-Q
  (the quarter to about 2026-12-27, due early February 2027), Sysco Corp's later reports are
  excluded, because by then they are a subsidiary's.
- A ticker whose registrant has no 10-K or 10-Q and no table entry is **named** in the refresh's
  log ("a new listing, or a successor registrant"). The next reorganisation then gets a name the
  week it happens, not a 165-day filing-age count.
- Why a table and not automatic detection: SEC's `submissions` record of the successor does not
  name its predecessor (its former names are its own shell's). Detecting it means reading the
  8-K12B text, or remembering last week's ticker map. A sourced one-line entry is easier to
  explain and to check than either. The log line is what makes the table get maintained.

## 4. Verified

- `tests/test_sec_fundamentals.py`, six new tests: the predecessor is read under the listed ticker
  while the successor has no reports; it stops where the successor starts; a ticker with no
  reports and no entry is named and its predecessor is never asked for; a registrant with reports
  is not named; a failed predecessor request keeps the listed registrant's facts; every entry
  cites its CIK.
- **Applied to this machine's cache (rule 11)**, with the module's own functions:
  `research/measurements/2026-12-29-install-syy-predecessor-facts.py` appended 5,546 facts
  (1,962 from 10-Ks, 3,584 from 10-Qs; newest filed 2026-11-04) and checked that all 2,440,226
  existing rows were unchanged. The next weekly refresh rebuilds the same rows by the code path.
- `filed_revenue.revenue_for("SYY")` from the repaired cache equals the 2026-12-25 run's
  `00_filed_revenue.parquet` for SYY in **11 of 11 fields**
  (`research/measurements/2026-12-29-syy-filed-revenue-check.py`).

**Expected on the 2026-12-30 run:** SYY has its four revenue metrics, Beneish, Piotroski's
revenue signals and earnings variability again. It leaves `revenue_source.left_out` and the
filings note's no-recent-filing list (which then reads C alone, the Citigroup gap recorded
2026-11-18). Its rank returns toward the high 200s it held on 2026-12-25, moved by the market in
between.

## 5. Not done

- Citigroup's line in the same note has a different, known cause: its 2026 10-Qs are in no SEC
  record (2026-11-18). Unchanged.
- `facts_predecessor.parquet` (backtest v2) is not touched. A rebuild reads `facts.parquet`, which
  now carries SYY's rows under its ticker again.
