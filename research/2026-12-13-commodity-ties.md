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
  do three of four pipeline companies and both gold and copper miners (not oil, but commodities).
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

`industry_view.py` (display only; no scoring module imports it): each stock's `ctx.ot` / `ctx.on`,
`market.oil`, and an `industries` block in `dashboard_context.js`. On the page: a note on the first
screen of a tied stock's sheet, a card under Before you decide, an Industry card on every stock, the
note on a tied stock's My Holdings card, and an **Industries** section on the home page. Claims
`context.oil_tie`, `context.oil_price`, `context.industry_medians`. Queue: `plan/industry-view.md`.

## 7. Open questions for a research day

1. What does the literature say about commodity exposure inside a sector-neutral multi-factor
   score - is it a risk a screen should neutralise, or one it should only disclose? Nothing here
   answers that, and nothing here should change a weight (rule 4).
2. Is a 52-week weekly window the right one? `context_signals.rate_sensitivity` uses ~13 months of
   daily moves; a daily version would have five times the observations.
3. Which other commodities have a free daily series clean enough to use (copper, gold, natural gas
   futures rather than spot)?
