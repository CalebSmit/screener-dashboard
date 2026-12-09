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

## 6. The 06:00 session: still missing, a third stand-in refused, and what waiting costs (2026-12-08)

*Added by the 06:00 code session - a reader who did not write sections 1-5.*

**Still missing at 06:10-06:35 CST.** `financials` / `quarterly_financials` for AAPL, MAR, MRNA and JPM
carry "Operating Revenue" and no "Total Revenue"; asked directly, `annualTotalRevenue`,
`quarterlyTotalRevenue` and `trailingTotalRevenue` return 0 points from **both** `query1` and `query2`
(`annualOperatingRevenue` returns 4). It is not one host.

**A third route, measured and REFUSED: the same provider's quoteSummary modules.** Yahoo's older
`incomeStatementHistory` / `incomeStatementHistoryQuarterly` modules still carry a `totalRevenue` (four
fiscal years, four quarters), and for Apple it equals the missing series to the dollar. Judged by
section 3's criterion **unchanged** - written into the script's header and committed before the
comparison over the universe ran (`research/measurements/2026-12-08-quotesummary-total-revenue.py`,
output in the `.json` beside it):

| | Compared | Within 0.5% | Share | Needed |
|---|---|---|---|---|
| Latest fiscal year | 503 | 415 | **82.5%** | 98% |
| The year before | 499 | 397 | **79.6%** | 98% |
| Three years before | 493 | 379 | **76.9%** | 98% |
| Trailing twelve months | 499 | 364 | **73.0%** | 98% |

Every sector is under the 90% floor. It is worse than Operating Revenue. The misses are not rounding:
Apollo's latest year reads $4.5bn against $32.0bn, Amcor's $15.0bn against $23.5bn, Analog Devices'
$15.2bn against $11.0bn; Agilent's and Applied Materials' "latest year" is a different fiscal year
from the one the statements carried. Whatever feeds those modules is not the statement series the
engine has scored on. It would also have carried only four quarters, so 496 of 503 stocks would have
lost the same-quarter-a-year-earlier revenue growth they had yesterday. **Not built.**

**The filings route is weaker than section 5's 91% suggests.** That figure is `sec_crosscheck`'s, and
for revenue it compares the run's number with the filed revenue line **nearest Yahoo's own figure**
(`sec_crosscheck.py`, module docstring, `near=`): companies file several revenue lines and which one
Yahoo reports varies by company. With Yahoo's figure gone there is nothing to choose the line with,
so any fixed rule agrees with yesterday's figures at most as often as 91%, and likely less. Scoring
revenue from filings is therefore a research question - which line, chosen how, for which kinds of
company - and not a bridge for an outage. It was not measured further today.

**What publishing without the four metrics would do - measured on the refused run's own scores.** The
refused run `920a82ef32fd` was scored in full with the four metrics missing for every stock (their
weight shared inside their categories: EV/Sales 10 of Valuation's 100, Beneish 8 of Quality's, the two
revenue growth metrics 40 of Growth's - about **9.2 of the composite's 100 points**). Against the
published run of the day before, and against the five ordinary day-to-day changes before it:

| | Spearman of composites | New top-25 names | Top-25 names now below 40 | Median rank move | 90th percentile |
|---|---|---|---|---|---|
| 12-07 -> 12-08 without the four | **0.980** | **5** | 0 | **15** | **45** |
| Five ordinary days, 12-01 .. 12-07 | 0.993 - 0.9995 | 0 - 2 | 0 | 1 - 7 | 6 - 26 |

So: about three times an ordinary day's reshuffle, once, and again when the series returns - inside
the trading bot's own continuity gates (Spearman >= 0.90, <= 8 new top-25 names, <= 3 below 40), which
is itself a reason for care: the bot would trade a ranking on a different metric set without anything
in `kpis.methodology_version` saying so. (Scratch computation over `runs/*/05_final_scored.parquet`;
part of the 12-08 move is a day of prices, as in every row of the table.)

**What waiting costs, which is less than it looks.** The evidence the improvement engine counts is
*effective* 1-month observations - non-overlapping windows, about one a month (`CLAUDE.md` row 0).
A window needs one snapshot in it, not one every weekday, so a week of refused runs loses close to no
effective observation; the newest `1m` run date is 2026-11-04 and its 40-day bound (2026-12-14) is
fed by snapshots already taken. What a refused week does cost: the page and `signals.json` stay at
2026-12-07 (dated as such; the bot declines a stale file and stands still), and one weekday of
`1w` rows per day.

**So this session's reading, for the owner to overrule:** keep the run refused while this is days old;
the health gate is doing its job and no stand-in from Yahoo meets the bar. Publishing without the four
metrics is the owner's decision (`CLAUDE.md` says not to loosen the gate for it), and the numbers above
are what it would cost. It is put to him in `OWNER_FOCUS.md` (2026-12-08 item) with a date: if Yahoo
still serves no Total Revenue on the 02:00 run of **Monday 2026-12-14**, a week of refusals, the choice
is his - publish without the four (stated on the page, with a changelog entry and a methodology-version
bump so the bot can see it), or keep waiting while a Monday researches the filings route properly.

## 7. The filings route, measured on the ranking (2026-12-08, late evening)

*Added by an owner-run session.* Still no Total Revenue at 22:29 CST, and the 18:00 retry was refused
for the same four metrics. Two things since section 6:

- **`info["totalRevenue"]` is not the old figure either.** Section 5 took it for the trailing Total
  Revenue from Apple alone; for Marriott it reads $7.58bn, the Operating Revenue. That route is closed.
- **The filings were measured as what section 5 said they are - a change of definition, judged on the
  ranking and not on the level** - in `research/2026-12-08-revenue-from-the-filings.md` (**OPEN**). The
  2026-12-07 run rescored with every stock's revenue from its filings and nothing else changed:
  Spearman 0.9989 against the published ranking, 2 new top-25 names, median stock moves 2 places
  (without revenue at all, the same day: 0.9838, 3 names, 13 places). All three criteria committed
  before the comparison hold. As a stand-in it fails like the others (76-88% within 0.5%). It is not
  ready to build: for a handful of stocks the filed figure is a fragment (Camden's is 0.8% of its
  revenue) and for 45 it is a different quarter from the rest of the statement - that note's section 6
  says what a build must settle first.
