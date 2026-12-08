# Yahoo stopped returning "Total Revenue", and why "Operating Revenue" is not a stand-in (2026-12-08)

**Proposal status: REFUSED** - reading revenue from Yahoo's "Operating Revenue" row where "Total
Revenue" is absent. Refused by a criterion written before the comparison was run (section 3). Nothing
in the engine was changed. The 02:00 run of 2026-12-08 stays refused, which is the health gate doing
what it is for; section 5 is what the next session should do.

*Owner-run session, 2026-12-08 (night), 02:20-02:40 CST, straight after the run was refused.*

Measurement: `research/measurements/2026-12-08-operating-revenue-against-total.py`, output in the
`.json` beside it. No return and no information coefficient is computed.

## 1. What happened

`check_run_health` refused the 02:00 run: `revenue_growth`, `revenue_cagr_3yr`, `ev_sales` and
`beneish_m_score` were available for **0 of 497** stocks, against 499, 498, 451 and 420 the day
before. Every other check passed (prices 497/497, analyst targets 495/497, net income against
filings 430/454). The live site is unchanged - the page of 2026-12-07.

## 2. The cause is at the source

Tonight's raw fetch (`runs/920a82ef32fd`) has all seven revenue fields empty for all 503 tickers
(`totalRevenue`, `_prior`, `_3yr_ago`, `_annual`, `_annual_prior`, `_beneish_revenue`, `_p`), where
yesterday's had 501-503. `costOfRevenue` is intact (450 and 450), and so is everything else.

Asked directly at 02:24 CST, Yahoo's statement endpoint
(`fundamentals-timeseries`, the one yfinance 0.2.66 reads) returned for Apple:

| Series | Points |
|---|---|
| `annualTotalRevenue` | **0** |
| `quarterlyTotalRevenue` | **0** |
| `trailingTotalRevenue` | **0** |
| `annualOperatingRevenue` | 4 |
| `quarterlyOperatingRevenue` | 5 |
| `annualGrossProfit` | 4 |

All 503 tickers pulled for the measurement had an "Operating Revenue" row and none had a "Total
Revenue" row. The one commit between the two runs that touched the pipeline (`b1272be`) changed sentences in
the overview generator and no line of the fetch. Whether Yahoo has
withdrawn the series or it is a fault that will clear is not known; it is in every earlier
raw fetch still on disk.

`factor_engine` reads revenue by the label "Total Revenue" in about a dozen places.

## 3. The obvious repair, and the criterion it had to meet

"Operating Revenue" is still there and for Apple it is the same number. The criterion was written
into the script's header **before the first comparison was run**:

> A fallback to "Operating Revenue" is sound only if, among stocks with both figures, (1) the latest
> fiscal year, (2) the year before, (3) three years before, and (4) the sum of the latest four
> quarters against yesterday's trailing-twelve-month revenue each agree within 0.5% for at least 98%
> of stocks. A sector under 90% on any is excluded by name. If the criterion fails, no fallback is
> built: the run stays refused and the gap is stated.

The mark is exact, because yesterday's raw fetch (`runs/d6b47dd892a7`) kept what the engine read
from "Total Revenue" for every stock: today's "Operating Revenue" against yesterday's "Total
Revenue", the same company, the same fiscal period.

## 4. Result: it fails on all four, in nine of eleven sectors

| | Compared | Within 0.5% | Share | Needed |
|---|---|---|---|---|
| Latest fiscal year | 502 | 434 | **86.5%** | 98% |
| The year before | 502 | 430 | **85.7%** | 98% |
| Three years before | 500 | 431 | **86.2%** | 98% |
| Trailing twelve months | 491 | 399 | **81.3%** | 98% |

Nine sectors are under the 90% floor; only Information Technology and Materials clear it. The
differences are not noise. Operating Revenue as a share of Total Revenue, latest year: Marriott
**0.27**, Hilton **0.39** (most likely the reimbursed costs their filings count as revenue; not checked), Cintas 0.77, Delta 0.83, Centene 0.90, Fox 0.90; and it runs the other way too - Altria
1.16 (most likely excise taxes; not checked), Brown-Forman 1.29, Moderna **1.72**. Sixty-eight stocks in all on the latest
year; the full list with both figures is in the JSON.

A fallback would have published a ranking in which one stock in seven had a different revenue from
the day before, with growth, EV/sales and the Beneish score moving for reasons that are not about
the company. **No fallback is built.**

## 5. What is known about the other routes, for the session that takes this up

Nothing below was built or decided tonight. It is what was measured in passing.

- **Wait.** The 18:00 retry (`Screener Data Retry`) reruns the loop today. If the series is back,
  the run publishes and this note is a record of a one-day fault. **Check the 18:00 log before
  doing anything else.**
- **`info["totalRevenue"]`** is still served (Apple: 478.83 bn, the same as the missing annual
  figure). It is one trailing figure, so at most it restores `ev_sales`. It gives no prior year, no
  year three back and no quarters, so `revenue_growth`, `revenue_cagr_3yr` and Beneish stay missing.
- **The companies' filings.** `sec_crosscheck` already reads filed revenue, and on 2026-12-07 it
  agreed with Yahoo's Total Revenue within 0.5% for **408 of 448** stocks (91%), with 8 over 10%.
  That is closer than Operating Revenue and still not a drop-in: 9% of stocks would move. Scoring
  revenue from filings is a change of input definition (priority 0.14's ground), needs its own note
  with a criterion written first, and `DECISIONS.md` "0.14, the three input definitions" should be
  read before it is proposed. `research/2026-10-15` section 3c refused a filings fallback for a
  *hole in a quarterly series*; a whole field the source no longer serves is a different case, and
  the note that proposes it has to say why.
- **Publishing without the four metrics** is what the health gate exists to stop: every composite
  would be computed on a different metric set from the day before. If the series is gone for good,
  that is a decision to make in the open, with a changelog entry, not something to arrive at by
  loosening the gate.

If the series is still missing at the 18:00 retry, this is the data loop's top open problem and
outranks the day's rotation (`CLAUDE.md`, "The two loops").
