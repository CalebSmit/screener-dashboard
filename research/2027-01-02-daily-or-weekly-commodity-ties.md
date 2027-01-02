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

No paper found compares daily and weekly returns for a stock's commodity exposure net of the market.
The evidence comes from three neighbouring literatures, and it divides by what is being measured.
Sources were read by a sub-agent told the question and not the expected answer; "not read" marks an
abstract or second-hand source. Two headline facts (Bloomberg's default, the settlement times) were
re-checked on the pages themselves.

**For daily - market beta.**

- Levi, Y. and I. Welch (2017), "Best Practice for Cost-of-Capital Estimates", *Journal of Financial
  and Quantitative Analysis* 52(2): 427-463, doi:10.1017/S0022109017000114. Read. They recommend one to
  four years of daily returns, shrunk. One-year daily betas predict future betas "as well as or better
  than" monthly ones (p. 440). The Dimson lead-lag correction "is not helpful", even for the 1,000
  smallest stocks (Table 8, p. 446).
- Welch, I. (2022), "Simply Better Market Betas", *Critical Finance Review* 11: 37-64. Read. Winsorised
  daily betas beat monthly-return estimators by a wide margin (RMSE about 0.05-0.14 against 0.35-0.46,
  p. 50).

Both study a stock against an index priced at the same instant, with no clock gap. Their point -
daily is the more *precise* estimate - is what section 2 point 5 measured here too.

**For weekly or longer - exposure to a price set elsewhere.**

- Dominguez, K. and L. Tesar (2006), "Exchange rate exposure", *Journal of International Economics*
  68: 188-218. Read. The share of firms with significant exposure rises with the return horizon, from 1
  week to 52 (section 4.2, pp. 200-201, Fig. 4). For Chile it goes from under 4% at weekly to 39% at
  yearly. Magnitude, significance and often the sign change with the horizon (footnote 22). They use
  weekly returns.
- Joseph, N., N. Lambertides and C. Savva (2015), *Journal of International Financial Markets,
  Institutions and Money* 37: 54-76, doi:10.1016/j.intfin.2015.04.005. Read (accepted manuscript).
  Firms with significant currency exposure: 6.99% at 1 day, 13.73% at 5 days and 25.49% at 40 days.
  The largest step is from one day to two (manuscript pp. 7, 19).
- Epps, T. W. (1979), "Comovements in Stock Prices in the Very Short Run", *Journal of the American
  Statistical Association* 74(366): 291-298 - not read (abstract). Correlations between stocks fall
  as the interval shortens, because prices take time to absorb common news. Toth, B. and J. Kertesz,
  "The Epps effect revisited", arXiv:0704.1099 (read), measure the effect intraday: hours are needed
  for correlations to reach their long-interval level. No paper found measures it between daily and
  weekly.
- Bodnar, G. and M. H. F. Wong (2003), *Financial Management* 32(1): 35-68 - not read (abstract):
  longer horizons raise precision, but how the market is controlled for matters more. Chow, E. H.,
  W. Y. Lee and M. E. Solt (1997), *Journal of Business* 70(1): 105-123 - not read (second-hand):
  exposure shows more clearly at long horizons.
- Asadi et al. (2023), "The nexus between oil and airline stock returns: Does time frequency
  matter?", *Energy Economics* 117, 106444 - not read (abstract). The oil-airline relation differs in
  sign between daily and weekly frequency. Section 2 found no sign change for Delta or Southwest in
  2026, only a smaller daily figure.
- Not obtained (refused or behind a bot check): Scholes and Williams (1977), *JFE* 5: 309-327;
  Dimson (1979), *JFE* 7: 197-226; Tufano (1998), *JF* 53(3): 1015-1052; Jin and Jorion (2006), *JF*
  61(2): 893-919; Boyer and Filion (2007), *Energy Economics* 29(3): 428-453.

**Where they disagree, and why.** The beta papers ask how precisely one estimates a slope. The exposure
papers ask how much of a price's effect shows up at all in a given interval, and find that short
intervals miss part of it. The page's figure is the second kind of question: a share of moves
explained, which is exactly what shrinks at short intervals. Section 2 found both results in this
data at once: daily is steadier (the beta papers' point), and daily shows less of the tie (the exposure
papers' point).

**The clock gap.** CME settles energy futures at 14:28-14:30 ET, gold at 13:29-13:30 and copper at
12:59-13:00 (CME, "Daily Settlement Time Details", page updated 2025-01-03; read). The NYSE closes at
16:00. So each daily commodity move ends 1.5 to 3 hours before the stock's. Section 2 point 4 measured
how much that costs here: little for oil and copper. Whether Yahoo's daily close for the futures is the
settlement price was not verified.

## 4. Practice

- **Bloomberg's default beta: weekly returns over two years against the S&P 500**, adjusted as
  0.67 x raw + 0.33 (BYU library guide, https://guides.lib.byu.edu/bloomberg/Beta; read. A library
  guide, not Bloomberg's own documentation).
- Value Line: weekly returns over five years - not read (second-hand).
- Damodaran, session slides (https://pages.stern.nyu.edu/~adamodar/podcasts/cfspr20/session7slides.pdf,
  slide 133; read): "Shorter intervals yield more observations, but suffer from more noise". His worked
  example uses monthly returns.
- MSCI Barra's equity models use daily returns with decay weights - not verified.

The practice that faces a reader, the terminal figure an analyst quotes, is weekly. The academic best
practice for *estimating a slope* has moved to daily.

## 5. Decision: keep weekly

1. **It is the right interval for the question the page answers.** The card tells a holder whether
   a stock's price has moved with a commodity over the past year. A holder experiences weeks, not
   single sessions. Section 2 and the exposure literature agree that a daily interval understates the
   tie: the refiners' shares halve.
2. **Switching would make nine true sentences false.** At the 0.20 bar the refiners, airlines and
   paint makers would read "has not followed crude oil this year" (section 2 point 2). A lower daily
   bar would have to be chosen after seeing these numbers, which the 2026-12-13 rule exists to prevent.
3. **Daily's advantage, steadiness, matters less since the third pass.** Noise at the top of 500
   weekly draws produced the Moderna-gold note. Since 2026-12-13 nothing is named without a researched
   link, so a chance tie is counted in the build log and never printed.
4. **Among linked stocks the two agree on the order** (oil 0.97), so no linked stock is mis-ranked
   against another by staying weekly.
5. **The cost of staying**, stated so it is not lost: a weekly share is noisier. Seven oil-linked
   stocks sit within 0.05 of the bar (ADM, CRH, Halliburton, Kinder Morgan, Cheniere, Targa, Waste
   Management), and their verdict may change from one year's window to the next. The card already
   says "this year" and "how prices moved, not why".

**What would reopen it:**

- The statistic again deciding *whether* a commodity is named (a price-only tie).
- A surface that ranks or filters stocks by their tie (queue item 7), where steadiness matters more
  than level.

Then build the daily version with the next day's commodity move included, and write its bar down
before reading its flags. Section 2 point 3 shows the old bar does not carry over.

## 6. What changes

- Nothing on the page or in the score. `plan/industry-view.md` item 3 is closed with this note;
  `research/2026-12-13-commodity-ties.md` question 2 points here.
- No date is set.
