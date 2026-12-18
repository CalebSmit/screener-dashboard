# Factor Lab experiment 21: Fama & French (1992), the book-to-market sort

*2026-12-18, 06:00 session (Friday, the lab's day). Research only - no weight is proposed.*

## 1. What was rerun, and why this one

Fama & French (1992), "The cross-section of expected stock returns", *Journal of Finance* 47(2),
427-465, doi:10.1111/j.1540-6261.1992.tb04398.x. **Table IV, Panel A** (printed page 442): ten
equal-weighted portfolios formed each June on book-to-market equity (BE/ME), July 1963 to December
1990.

Experiment 6 reran Panel B of the same table (earnings yield) on 2026-10-12, and its queue row
(`plan/factor-lab.md`, 6b) has listed this panel as "still open" since. It was chosen today over the
queue's nominal next item, `EarningsSurprise` (Foster, Olsen & Shevlin 1984), because that paper still
has no open copy (the 2026-11-25 session's finding), and the lab reads the table before writing a
tolerance. This one could be read, built and second-read in one session, and it fills a gap that
matters to how the screener explains itself: **book-to-market is the measure the screener
deliberately does not use for non-banks** (`config.yaml`: `pb_ratio: 0`, bank-only), and until today
the lab had no sort on it to set beside the yields it does use.

## 2. Reading the paper

The open copy read (a scan hosted by Ivey Business School, ivey.uwo.ca) has **no text layer**; the page was
read from the image and then from a zoomed crop. Returns and average firm counts:

| Portfolio | 1A | 1B | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10A | 10B |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Return (% a month) | 0.30 | 0.67 | 0.87 | 0.97 | 1.04 | 1.17 | 1.30 | 1.44 | 1.50 | 1.59 | 1.92 | 1.83 |
| Firms | 89 | 98 | 209 | 222 | 226 | 230 | 235 | 237 | 239 | 239 | 120 | 117 |

As in experiment 6, the split end tenths are combined by firm count: decile 1 = 0.494, decile 10 =
1.876, spread 1.382. Panel B on the facing page was read at the same time and agrees with experiment
6's recorded figures (1A 1.04 / 88 firms, 1B 0.93 / 90), which is a check that the same table is
being read the same way.

## 3. Pre-registration

The record (`factor_lab.BOOK_TO_MARKET`) was committed in `23e0292` **before the library's
book-to-market file had been downloaded**. Tolerances: 0.05 a decile, 0.08 the spread - experiment
6's, because it is the same table with the same construction differences. Written prediction: the
middle deciles within, the ends and the spread the likeliest misses, the spread narrower than the
paper's; **5 to 8 of 11**. Rule 8: a null result (every decile at the paper's average, 1.225) is 0.055
from decile 5 and 0.075 from decile 6, so it matches **none** of the 11 figures.

## 4. Result

**5 of 11 within** - the bottom of the predicted range. Deciles 3, 5, 6, 7 and 9 match; deciles 1,
2, 4, 8, 10 and the spread miss.

| | Paper | Library | Diff |
|---|---|---|---|
| Lowest book-to-market | 0.494 | 0.631 | +0.137 |
| Highest book-to-market | 1.876 | 1.658 | -0.218 |
| Spread | 1.382 | 1.027 (t 5.01) | -0.355 |

The rise from group to group reproduces; the gap between the ends is about three-quarters of the
paper's. Both ends miss toward the middle, which is what the documented differences predict: the
paper draws its breakpoints across all NYSE, AMEX and Nasdaq stocks and drops financial firms, the
library draws them on NYSE stocks only and keeps financials (and uses the Fama & French 1993 book
equity definition). Which of those accounts for the shortfall has not been tested.

## 5. After the paper

Hi 10 minus Lo 10, % a month (the library's file runs to October 2026):

| | Equally weighted | By market value |
|---|---|---|
| 1963-07 to 1990-12 (330 months) | 1.03 (t 5.01) | 0.57 (t 2.33) |
| 1991-01 to 2026-10 (430 months) | 0.93 (t 4.31) | 0.27 (t 1.06) |
| 2007-01 to 2026-10 (238 months) | 0.37 (t 1.33) | -0.20 (t -0.53) |

Beside it, experiment 6's earnings-yield sort from the same table (to September 2026): equally
weighted 0.70 (t 4.35) in the paper's years, 0.43 (t 2.77) since 1991, 0.12 (t 0.61) since 2007; by
market value 0.41 (t 1.75), 0.15 (t 0.68), -0.26 (t -0.87).

Read by the lab's own rules (`plan/factor-lab.md`, "From the lab to the weights"): equally weighted,
the book-to-market gap held up for decades after the paper - with analyst revisions (0.90, t 4.54),
one of the two largest after-the-paper gaps of any sort in the lab. **Weighted by market value, which is the large-company book the
screener ranks, it is not distinguishable from zero since 1991 and has been below zero since 2007**,
the same turn the earnings-yield sort took. A 20-year stretch inside two standard errors is "not
confirmed", not "gone".

## 6. What it says for the screener

Nothing that moves a weight. Three readings for the teaching page:

1. **It supports the screener's choice of measure, weakly and from the side.** The methodology builds
   Valuation from earnings, cash flow and sales against enterprise value, within sectors, and gives
   price-to-book weight only for banks. Experiment 15 (Jensen, Kelly & Pedersen's data) already found
   that among mega caps value lives in earnings and cash flow rather than book value. Today's sort is
   all-market and value-weighted, not mega-cap, so it does not test that claim; it shows only that the
   book-value gap, like the earnings-yield gap, has not been visible among value-weighted portfolios
   since 2007. It is not evidence that yields beat book value among large companies.
2. **The equal-weighted vs value-weighted contrast is the lesson.** 0.93 against 0.27 since 1991 is
   the small-company tilt of the equal-weighted figure. The screener ranks large companies; the
   value-weighted column is the one that speaks to it.
3. **For banks**, where P/B carries 60% of Valuation, this sort is the wrong population (it keeps
   financials but ranks them against everyone). The bank decision rests on
   `research/2026-10-20-bank-quality-valuation-overlap.md`, not on this.

## 7. Second reading

Done the same session by a subagent given only the page image, the library file and the claimed
figures, told not to import `factor_lab`: it read all twelve returns and firm counts as in section 2,
reproduced decile 1 = 0.4939, decile 10 = 1.8756, spread 1.3817; recomputed all ten deciles, the 5 of
11 and every spread and t-statistic in section 5 to within 0.005 (e.g. 1.0272, t 5.005; -0.2048,
t -0.529). Nothing disagreed. It noted that "since 1991" ends at 2026-10, the file's last month, which
is one month later than the other French files the lab holds (the library was refreshed on
2026-12-04; this file was downloaded today). The next first-Friday refresh aligns them.

## 8. Not done

- The published table's regressions (Table III), where book-to-market's role is argued, are not rerun.
- No test of which construction difference produces the end-group misses.
- The mega-cap question (does book value add to the yields among the largest companies?) needs
  experiment 15's size-group files for the book-to-market factor; a candidate for a later Friday.
