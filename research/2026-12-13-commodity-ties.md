# A stock tied to a commodity, and nothing on its page saying so

**Date:** 2026-12-13 (owner-run). **Kind:** a documented failure, measured. **Changes the score:** no.

## 1. The failure

Owner, 2026-12-13: *"i just bought a stock (APA and CF), because it looked good from this screeners
standpoint, however i did not realize those are very closely alligned with commodities like oil ...
it should say on each stock like for example if they are heavily tied to how oil does, just so people
know a little more research will need to be done. and then they can look at the indsutry section."*

On the published page that day APA ranked 2nd and CF 11th. APA's page gave its sector (Energy) and,
inside the folded company description, its industry. CF's said Materials. Neither said that the
price of a commodity the score cannot see had moved the stock. The eight categories have no input
for any commodity price (`factor_engine.METRIC_COLS`), and scores are ranked **within sector**, so
an oil producer that is cheap against other oil producers scores high on Valuation whatever oil is
about to do.

## 2. What was measured

`research/measurements/2026-12-13-crude-oil-ties.py`, on the published page's own 53 weekly closes
(2025-12-12 to 2026-12-10) and FRED's daily WTI spot price (`DCOILWTICO`, free, no key).

For each stock: the squared partial correlation of its weekly log return with crude oil's, the
market's weekly move taken out of both, signed by direction. The market is the median weekly return
across the run's stocks. It reads as "the share of this stock's weekly moves that crude oil's
explained, beyond the market".

| | |
|---|---|
| Stocks measured | 497 of 498 (40 common weeks required) |
| Median signed share | 0.00 |
| 5th / 95th percentile | -0.135 / +0.134 |
| At or above 0.20 | **29** (16 with oil, 13 against) |
| APA / CF | **+0.36 / +0.49** |
| Crude oil | $84.21 on 2026-12-08; one month -10.8%, three -10.6%, one year +42.6% |

With oil: LYB, CF, COP, OXY, CVX, DOW, FANG, APA, MPC, EOG, PSX, XOM, VLO, DVN, OKE, ADM.
Against: UAL, SHW, PPG, SN, LUV, DAL, ECL, RKT, GEHC, HD, GE, MTD, LULU.
Industry medians at or above 0.20: Oil & Gas Integrated, E&P, Refining & Marketing, Agricultural
Inputs, Chemicals (one stock); against: Airlines, and two one-stock industries.

The owner's reading of his two stocks is what the data shows: over one month APA fell 3.4% and CF
5.1% while crude fell 10.8%.

## 3. The threshold, set before the list was read

**0.20, at least 40 weeks.** Reason: with 52 weekly observations of an unrelated series, a share
that large appears about 6 times in 10,000 (simulated in the script: 12 of 20,000), so across ~500
stocks well under one flag is expected by chance. It was fixed in `industry_view.TIE_THRESHOLD`
before the flagged list was printed and was not moved after: three pipeline companies (KMI, WMB,
TRGP) fall under it and stay unflagged.

## 4. What it is not

- **Not a cause.** The page says "moved the same way", never "because of". CF sells nitrogen
  fertiliser, whose main cost is natural gas; its price still moved with crude this year. Several
  "against" names (GE, MTD, LULU) have no obvious link to oil: 2026 was a year in which crude rose
  43%, and stocks that fell on the days energy rose show up against it. The per-stock chance
  argument in section 3 assumes independent stocks, which stocks in one sector are not.
- **Not a forecast and not in the score.** Settled row "ctx": context is shown beside the score.
  One year of weekly data says how a price has moved, not how it will.
- **Not a complete list.** Oilfield services sit under the threshold (SLB +0.03, HAL +0.14), as
  do three of four pipeline companies. (Gold and copper were added the same night: section 8.)
  No note is not "no exposure"; the Industries section says so, and every stock's page now names
  its industry beside the note's place.
- **Not stable.** One window, one regime. A tie measured in a quiet year for oil would be weaker.

## 5. Tried and left out

- **Natural gas (Henry Hub, `DHHNGSP`).** One stock clears 0.20 and it is UnitedHealth; no gas
  producer does. The spot series is spiky enough that weekly co-movement finds nothing. Not shown.
- **A hand-made map of industries to commodities** ("Oil & Gas E&P: oil"). Rejected for v1: it would
  be this repo's opinion, it has no number a reader can check, and it would have missed CF, LYB, DOW
  and every airline. A measured figure with its threshold is checkable from the page.
- **The raw correlation.** Without taking the market out, a high-beta stock looks tied to oil in any
  year oil and the market moved together (`tests/test_industry_view.py`, second test).

## 6. What shipped

`industry_view.py` (display only; no scoring module imports it): each stock's `ctx.tie` (and, since
section 8, `ctx.io` / `ctx.ix`), `market.commodities`, and an `industries` block in `dashboard_context.js`. On the page: a note on the first
screen of a tied stock's sheet, a card under Before you decide, an Industry card on every stock, the
note on a tied stock's My Holdings card, and an **Industries** section on the home page. Claims
`context.commodity_tie`, `context.commodity_price`, `context.industry_tie`, `context.industry_medians`.
Queue: `plan/industry-view.md`.

## 7. Open questions for a research day

1. What does the literature say about commodity exposure inside a sector-neutral multi-factor
   score - is it a risk a screen should neutralise, or one it should only disclose? Nothing here
   answers that, and nothing here should change a weight (rule 4).
2. Is a 52-week weekly window the right one? `context_signals.rate_sensitivity` uses ~13 months of
   daily moves; a daily version would have five times the observations.
3. ~~Which other commodities have a free daily series clean enough to use?~~ Answered the same
   night, section 8: twelve tried, gold and copper added.

## 8. Gold, copper, and ties to industries (the same night)

Owner, after v1: *"add gold and copper too. if there are any stocks in there that have significant
ties to any commodity or industry, those should be added and connected to the stock"*.

**Written before the run** (the docstring of
`research/measurements/2026-12-13-commodity-and-industry-ties.py`): twelve candidates, all Yahoo
Finance front-month futures - crude, natural gas, gasoline, gold, silver, platinum, copper, aluminum,
corn, wheat, soybeans, lumber; the statistic and threshold of section 2 unchanged; **a commodity
ships only if at least three stocks reach 0.20**; industries by the same statistic against each
industry's median weekly move, the stock itself left out, for industries with three or more others.

**Commodities, as measured** (498 stocks, 51 weeks of futures):

| Commodity | Stocks at 0.20 | Which | Shown |
|---|---|---|---|
| Crude oil | 28 (19 with, 9 against) | section 3's list | yes (FRED spot, as before) |
| Gold | 5 | NEM +0.67, FCX +0.35, ALB +0.31, MOS +0.31, MRNA +0.22 | **yes** |
| Copper | 3 | FCX +0.49, NVDA +0.27, MU +0.22 | **yes** |
| Gasoline | 19 | every "with" name is also crude's | no: repeats crude (weekly moves correlate 0.76) |
| Silver | 7 | NEM, ALB, FCX; against three insurers and a bank | no: repeats gold (0.85) |
| Platinum | 4 | NEM, ALB, FCX | no: repeats gold (0.76) and silver (0.88) |
| Natural gas | 0 | - | no |
| Aluminum, wheat, soybeans | 0 | - | no |
| Corn | 1 | T | no |
| Lumber | - | Yahoo serves no series | no |

The count rule is a floor, not a selection: gasoline, silver and platinum clear it and are left out
because they would put a second and third note on the same stocks for the same reason. The owner
asked for gold and copper, and both clear the floor on their own.

**Crude stays on FRED spot.** Futures and spot agree (signed shares correlate 0.986; the flag sets
differ on 9 stocks near the line), and the spot series is the one v1 published.

**The shipped build** reads two years of futures and so has all 52 weeks: crude 29, gold 5 (NEM
+0.68, FCX +0.35, ALB +0.31, MOS +0.28, MRNA +0.22), copper 5 (FCX +0.50, NVDA +0.28, MU +0.23, ALB
+0.21, NEM +0.20). 36 stocks carry a note; three carry two.

**What to make of the odd names.** Nvidia and Micron with copper, Moderna with gold: the statistic
says their prices moved together beyond the market, not that one depends on the other. Copper is
read as a gauge of industrial demand and so were chip stocks this year; that is a guess, which is
why the page says "how the price has moved, not why". With three commodities the chance figure is
about 0.3% per stock - one or two accidents in 500 - and Moderna is a fair candidate for one.

**A futures price is not always a close.** Yahoo dates the Sunday-evening session as a bar and
serves today's bar while it trades; the 02:00 run would otherwise print a price from a session
five hours old as the day's. `commodity_block` drops weekend-dated bars and any bar dated on or
after the fetch day.

**Industries.** 69 industries have three or more stocks. A stock's tie to **its own** industry
(385 stocks measurable; median share 0.31) goes on its Industry card as a plain figure - it tells a
reader whether the industry's page is a good guide to this stock (APA 0.83; Boeing 0.004).

Ties to **other** industries are where chance bites: 69 comparisons a stock. At 0.20 the first run
found 1,473 pairs over 362 stocks - most of the list, which is not a note. **The bar for naming
another industry was then set at 0.30, after seeing that count and before reading which names it
kept**: a two-sided 3e-5 a test, so the strongest of 69 reaches it by chance for about one stock in
500, the same standard as section 3. Two more conditions, both structural: the same direction only,
and stronger than the stock's tie to its own industry (otherwise the card already says the more
useful thing). 99 stocks get the line - CF: Oil & Gas E&P 0.53; Exxon and Chevron (two-stock
industry): Oil & Gas E&P 0.79; Caterpillar: Electrical Equipment & Parts 0.53. The same caveat as
section 4 applies with more force: industries in one sector move together, so the true chance rate
is above the independent-stock figure.

**An industry's mark is a count, not a median** (changed from v1): "6 of these 9 moved with crude
oil", marked when at least half are tied one way. A median of figures the page does not print could
not be checked from the page; a count of the marks in the table can.
