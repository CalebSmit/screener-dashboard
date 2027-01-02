# Daily or weekly moves for a stock's tie to a commodity?

**Date:** 2027-01-02 (weekend 06:00). **Kind:** measurement plus literature and practice. **Changes the
score:** no. **Changes the page:** no. **Answers:** `plan/industry-view.md` queue item 3 ("A daily
version ... Compare what the two flag before switching, and keep one") and question 2 of
`research/2026-12-13-commodity-ties.md` ("Is a 52-week weekly window the right one?").

**Decision: keep weekly.** Section 5 gives the reasons and what would reopen it.

## 1. The question

Each stock's page prints, beside a researched commodity link, how much of the stock's moves the
commodity's explained over the past year: the squared partial correlation of the two log returns, the
market's (the median stock's) taken out of both, signed (`industry_view.tie`). It is measured on the 52
weekly moves the context layer already carries. At 0.20 or more the card says "Its price has moved
with crude oil" (or "against"); below it, "Its price has not followed crude oil this year". The bar was
set from the size of chance for 52 observations before the page was built.

`context_signals.rate_sensitivity` uses about 13 months of daily moves, so the plan asked whether a
daily version, with five times the observations, should replace the weekly one.

## 2. What was measured

`research/measurements/2027-01-02-daily-vs-weekly-commodity-ties.py`, on the run published
2027-01-01 (`cb5b123f9b2c`): its 498 ranked stocks, its own weekly closes (2026-01-09 to 2026-12-31,
52 moves), the commodity series the generator used (`data/market_context.json`), and one download of
the same stocks' daily closes from Yahoo (249 daily moves, 2026-01-06 to 2026-12-31). The weekly
shares rebuilt from the daily download match the run's own (Pearson 0.987-0.998), so the two sets of
figures come from the same prices. Same statistic, same market proxy, same stocks; only the interval
differs.

| | Oil (WTI spot) | Natural gas | Gold | Copper |
|---|---|---|---|---|
| Daily vs weekly share across stocks, Spearman | 0.78 | 0.38 | 0.48 | 0.75 |
| Stocks with a researched link | 45 | 50 | 3 | 15 |
| ... daily vs weekly among them, Spearman | **0.97** | 0.36 | 1.00 | 0.71 |
| ... median share, weekly / daily | +0.091 / +0.030 | -0.001 / +0.002 | +0.328 / +0.276 | +0.010 / +0.041 |
| At 0.20 or more, weekly / daily (all stocks) | 31 / 13 | 0 / 0 | 5 / 2 | 1 / 2 |
| Linked stocks whose printed verdict would change under daily at 0.20 | **9** | 0 | 0 | 1 |
| Split-half reliability (first half-year vs second), Pearson, daily / weekly | 0.88 / 0.52 | 0.14 / -0.08 | 0.71 / 0.36 | 0.78 / 0.25 |
| Stock day t against commodity day t+1, share of the summed slope on day t (30 strongest) | 0.92 | 0.50 | 0.68 | 0.95 |

What the table says:

1. **For oil, the two intervals rank the linked stocks the same way (0.97) but daily figures come out
   much smaller.** Net of what chance alone produces (about 1/(n-2): 0.020 weekly, 0.004 daily), the
   linked stocks' median share is 0.159 weekly and 0.123 daily. For the stocks with the strongest ties
   the gap is wider: the refiners Marathon Petroleum, Phillips 66 and Valero read 0.36, 0.35 and 0.30
   weekly and 0.15 each daily; Delta and Southwest -0.31 weekly, -0.16 and -0.17 daily.
2. **So the 0.20 bar does not carry over.** Under daily at 0.20, nine oil-linked stocks would change
   verdict, all from "moved with / against" to "has not followed crude oil this year": ADM, Delta,
   Southwest, Marathon Petroleum, PPG, Phillips 66, Sherwin-Williams, Targa and Valero. Saying a
   refiner's or an airline's price did not follow crude oil in 2026 would be a false sentence produced
   by a change of interval. Copper is the reverse case: Newmont 0.15 weekly, 0.22 daily.
3. **The bar set for chance does not transfer either.** The share reached by chance with probability
   6 in 10,000 is 0.212 for 52 weeks and 0.048 for 249 days (simulated). A daily bar set by the
   note's own rule would flag 50 stocks for oil, 33 for gold and 99 for copper, most with no
   researched link. The old rule's double meaning - rare by chance *and* a fifth of the moves - holds
   only at weekly.
4. **The gap is not mainly the closing-time mismatch.** WTI and the futures settle before the 16:00
   NYSE close, so a stock's day can carry commodity news that prints the next day. Measured: for oil
   and copper, over 90% of the summed same-day and next-day slope sits on the same day, and adding
   the next day raises the daily share only from 0.198 to 0.204 (oil, 30 strongest). Gold (0.68) and
   gas (0.50, where there is no tie to find) show more spill-over. What remains is the shrinkage of
   correlations at short intervals that the literature calls the Epps effect (section 3).
5. **Daily is the steadier number.** A stock's daily share in the first half of 2026 predicts its
   second-half share far better than the weekly one does (oil 0.88 against 0.52). Half-years give
   each weekly half only 26 observations, so this overstates the gap for the full year (by the
   Spearman-Brown formula the full-year reliabilities are about 0.94 and 0.68), but the order is clear.
6. **Natural gas finds nothing at either interval**, as the 2026-12-13 note found: no linked stock
   reaches 0.20 on either, and neither interval's half-years agree with each other.
7. **The weekly chance ties are the ones the page already does not print.** Gold at weekly 0.20
   flags Albemarle, Boeing and Moderna, which daily does not - the owner's "Moderna with gold" of
   2026-12-13. Since the third pass, a tie without a researched link is counted in the build log and
   never shown, so the weekly interval's weakness (noise at the top of 500 draws) no longer reaches a
   reader.

## 3. The literature

SECTION PENDING

## 4. Practice

SECTION PENDING

## 5. Decision: keep weekly

SECTION PENDING

## 6. What changes

- Nothing on the page or in the score. `plan/industry-view.md` item 3 is closed with this note;
  `research/2026-12-13-commodity-ties.md` question 2 points here.
- No date is set.
