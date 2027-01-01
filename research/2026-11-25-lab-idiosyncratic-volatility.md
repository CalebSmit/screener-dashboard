# Factor Lab experiment 20: Ang, Hodrick, Xing & Zhang (2006), idiosyncratic volatility

**2026-11-25, 13:00 code session.** Queue row 6 (`plan/factor-lab.md`): *"Still open for Risk: the
paper's own headline sort (`_RESVAR`)."*
**Result: 3 of 6 figures within tolerances committed before the comparison was run (`1c9aa54`).**
Research only: **no weight, metric or threshold changed, and none is proposed.**

---

## 1. Why this experiment, and why today

The lab's 21-day bound (`health_numbers.last_advanced`) passes on 2026-11-28 and Friday 2026-11-27
is a retrospective (ISO week 48), so the morning session's Next handed the lab to the weekend. The
13:00 queue session had no carried item due today (the implied-volatility switch is dated
2026-11-26), so it took the lab's queue.

The queue's own "Next" was `EarningsSurprise` (Foster, Olsen & Shevlin 1984). **That paper was not
obtained**: it is in *The Accounting Review* 59(4), 574-603, on JSTOR, with no working-paper copy
found (two searches; Stanford GSB lists only an abstract). The lab's rule is to read the table
before writing a tolerance, so that experiment waits for a copy rather than being built from the
secondary summaries (OSAP's `SignalDoc.csv` gives 2.975 and "4 Days +1 to +60", which is not the
table). It stays first in the Revisions row's queue.

Risk's open row was the next one that could be finished in one session: the same working paper as
experiment 5, already open, and a file the library publishes in the layout experiment 5 uses.

## 2. The paper

Ang, A., R. J. Hodrick, Y. Xing and X. Zhang (2006), "The cross-section of volatility and expected
returns", *Journal of Finance* 61(1), 259-299,
[doi:10.1111/j.1540-6261.2006.00836.x](https://doi.org/10.1111/j.1540-6261.2006.00836.x).

**Read** (pypdf) as **NBER working paper 10852**, October 2004
(`https://www.nber.org/system/files/working_papers/w10852/w10852.pdf`, 301,287 bytes, `%PDF`). The
published article was **not obtained**; experiment 5 has the same limitation and the page says so.

**The table reproduced** - Table VI, Panel B (PDF page 50, printed page 48), "Portfolios Sorted by
Idiosyncratic Volatility Relative to FF-3". Value-weighted quintiles, formed monthly on the
volatility of daily residuals from the Fama-French three-factor model over the previous month
(their "1/0/1" strategy), July 1963 to December 2000, monthly means of total (not excess) returns:

| Quintile | Mean | Std dev | % market share | CAPM alpha | FF-3 alpha |
|---|---|---|---|---|---|
| 1 (least) | 1.04 | 3.83 | 53.5% | 0.11 | 0.04 [0.99] |
| 2 | 1.16 | 4.74 | 27.4% | 0.11 | 0.09 [1.51] |
| 3 | 1.20 | 5.85 | 11.9% | 0.04 | 0.08 [1.04] |
| 4 | 0.87 | 7.13 | 5.2% | -0.38 | -0.32 [-3.15] |
| 5 (most) | -0.02 | 8.16 | 1.9% | -1.27 | -1.27 [-7.68] |
| 5-1 | -1.06 [-3.10] | | | -1.38 [-4.56] | -1.31 [-7.00] |

Newey-West t-statistics in brackets, as the table prints them. The text (page 23) states the same
-1.06 and -1.31 (t -7.00).

**What the paper says about the measurement window** (Section F, page 30, Table X): with a 12-month
formation window ("12/1/1") the 5-1 FF-3 alpha is still -1.12% a month, and -0.77% for "12/1/12".
So the paper itself finds the effect does not depend on its one-month window. Its NYSE-only sort
(Section C.1, page 24) gives a 5-1 alpha of -0.66% (t -4.85) - about half the all-stock figure.

## 3. What the public portfolios are

Kenneth French's Data Library, "Portfolios Formed on Residual Variance"
(`Portfolios_Formed_on_RESVAR_CSV.zip`, built from the 202609 CRSP database - a month later than
the other sorts the lab holds, which are 202608). From the file's header and the library's detail
page (`det_port_form_resvar.html`, read 2026-11-25): monthly quintiles and deciles on **the
variance of the residuals from the FF three-factor model, estimated over 60 days (minimum 20) of
lagged daily returns, with NYSE breakpoints**, all NYSE, AMEX and NASDAQ stocks, financials and
utilities included. Value- and equal-weighted returns, July 1963 to September 2026.

The documented differences from the paper, then: a 60-day window against one month; NYSE
breakpoints against all-stock breakpoints; and (not stated by either source, so not asserted) any
difference in the share-code and price filters.

## 4. The pre-registration

Committed in `1c9aa54` before any return in the RESVAR file was read. Seen first, and disclosed in
the record: the paper's table; the file's text lines (section names and column headers, printed by
a script that skipped every numeric line); the library's detail page; and **experiment 5's result
on the total-volatility sort**, where the most volatile fifth earned 0.81% against the paper's 0.09.

- **Figures:** the five average returns and the 5-1 gap - six figures.
- **Tolerances:** 0.10 points a month for a mean, 0.20 for the gap - experiment 5's, because it is
  the same table of the same paper on the same library's construction.
- **Rule 8:** experiment 5 also scored the five volatilities, which a null result keeps at the
  paper's values; that is why its null matches 6 of 11. This record leaves the volatilities out of
  the count (they stay on the page), so a null - every fifth at 0.85, the gap at zero - matches the
  fourth fifth only: **1 of 6**, missing the headline.
- **Prediction written down:** the three calmer fifths within; the most volatile fifth and the gap
  outside; the fourth either way - **3 or 4 of 6**.

## 5. The result

July 1963 - December 2000, value-weighted, 450 months:

| Figure | Paper | Library | Difference | |
|---|---|---|---|---|
| Least idiosyncratic volatility | 1.04 | 1.07 | +0.03 | within |
| Second fifth | 1.16 | 1.10 | -0.06 | within |
| Middle fifth | 1.20 | 1.25 | +0.05 | within |
| Fourth fifth | 0.87 | 1.25 | +0.38 | outside |
| Most idiosyncratic volatility | -0.02 | 0.76 | +0.78 | outside |
| Most minus least | -1.06 | -0.32 (t -1.18) | +0.74 | outside |

**3 of 6, as predicted.** The library's volatilities rise from 3.81 to 7.45 (the paper's 3.83 to
8.16): its most volatile fifth is the tamer group, as on the total-volatility sort.

**After the paper** (2001 - September 2026, 309 months), value-weighted: gap +0.09 (t 0.24); equally
weighted -0.27 (t -0.72). Since 2010 value-weighted +0.24 (t 0.54).

### 5b. The risk-adjusted gap - measured, not scored

The paper's stronger figure is the FF-3 alpha of the gap. No tolerance was written for it before
the run, so it is **not in the count**; it is measured here and stated on the page as an open
detail, checked by a test against the published series
(`research/measurements/2026-11-25-idiosyncratic-volatility-alpha.py`; `factor_lab.ff3_alpha`,
matched to a numpy OLS with Newey-West errors to three decimals):

| Period | Factors | 5-1 FF-3 alpha | NW t (6 lags) | Loadings mkt / SMB / HML |
|---|---|---|---|---|
| 1963-07 - 2000-12 | three-factor file | -0.562 | -4.07 | +0.32 / +1.27 / -0.30 |
| 2001-01 - 2026-09 | three-factor file | -0.564 | -2.15 | +0.75 / +1.09 / -0.47 |
| 1963-07 - 2000-12 | lab's 2x3 file | -0.536 | -3.71 | +0.31 / +1.25 / -0.47 |
| 2001-01 - 2026-09 | lab's 2x3 file | -0.583 | -2.22 | +0.76 / +1.02 / -0.67 |

So the raw miss is largely composition: the library's most volatile fifth loads more than one-for-one
on the small-company factor and positively on the market, and the premia those loadings carried
make up the difference between the raw gap and the alpha (by construction of the regression, the
raw mean is the alpha plus each loading times its factor's mean). Once that is
allowed for, **about 43% of the paper's alpha remains in its own years (-0.56 against -1.31), and
about the same alpha has persisted since** - which is close to the paper's own NYSE-only figure
(-0.66), as NYSE breakpoints would lead one to expect. That last comparison is suggestive, not
tested.

## 6. What this says for the screener - and what it does not

The screener's Risk category (10 points) scores **total** volatility (42.86% of the category), beta
(28.57%) and the one-year maximum drawdown (28.57%) - not idiosyncratic volatility.

- **What it supports:** the low-volatility end is not penalised. In every period and weighting
  measured, the calmest fifth earned about what the paper found and at the lowest volatility. That
  is the half of the anomaly a long-only screener holds.
- **What it does not support:** a *return* claim for the category on raw returns. The raw gap is
  small and not distinguishable from zero in any period here, as on the total-volatility sort
  (experiment 5) and the beta sort (experiment 7). The methodology page already says the extra risk
  "has not been paid for" rather than that calm stocks earn more (`tests/test_factor_lab.py`,
  `test_the_methodology_states_risk_and_size_as_the_lab_measures_them`); nothing here changes that
  sentence.
- **The risk-adjusted half:** after the three factors, the most volatile stocks have underperformed,
  before and after the paper. Among the large companies the screener ranks, this is weaker still
  (the paper's own size-quintile table, Table VII, found the largest quintile's 5-1 alpha
  insignificant at 5%). It is a reason the Risk category is not a mistake; it is **not** a reason to
  raise its weight, and it is not large-company evidence.
- **A question for a Monday, not a proposal:** whether the Risk category should score idiosyncratic
  rather than total volatility. In this screener total volatility and beta together approximate
  it, and the two are not separable on public sorts among large companies. Rule 4 and the lab's
  route to a weight apply; nothing is queued for a build.

## 7. What was checked, and what a second reader should check

Checked this session: the paper's Table VI Panel B against its own text (page 23: -1.06, -1.31,
t -7.00 - both agree with the table); the null count from the record before the run (1 of 6, pinned
in the suite); the build's comparison recomputed in a scratch script and by
`reproduce_sort`; the alpha regression against an independent numpy implementation (identical to
three decimals) and against a planted intercept (`test_ff3_alpha_recovers_a_planted_intercept`);
the page at 1440 and 375 px (no console errors, no horizontal overflow; the menu reads "20
experiments", the verdict "3 of 6 ... A result of no effect at all would match 1 of these 6").

**For a second reader (a different session):** re-download the working paper and confirm the six
reference figures in Table VI Panel B; recompute the six library figures and the two alphas without
importing `factor_lab`; confirm in `git log` that `1c9aa54` precedes every figure; and try to
obtain the published article's Table VI.

## 8. Refresh, 2026-12-04 (owner-run): one more month, and a correction to the table in 5b

The lab's monthly library refresh brought every file to September 2026. Two things follow for this
note, both recorded here and neither edited into the sections above.

**A correction.** The two "2001-01 - 2026-09" rows of the table in section 5b were labelled with the
last month of the *sort* file. The factor files they were regressed on ended in August 2026 on
2026-11-25, and `factor_lab.ff3_alpha` uses only months present in both, so those rows are 308
months, January 2001 to **August** 2026. The figures themselves were right for that window: rerun
tonight on the refreshed files and cut at August 2026, the lab's 2x3 file gives -0.583 (t -2.23).

**The reading with September 2026 in it** (`research/measurements/2026-11-25-idiosyncratic-volatility-alpha.py`,
rerun unchanged; 309 months):

| Period | Factors | 5-1 FF-3 alpha | NW t (6 lags) | Loadings mkt / SMB / HML |
|---|---|---|---|---|
| 1963-07 - 2000-12 | three-factor file | -0.562 | -4.07 | +0.32 / +1.27 / -0.30 |
| 2001-01 - 2026-09 | three-factor file | -0.503 | -1.86 | +0.74 / +1.07 / -0.48 |
| 1963-07 - 2000-12 | lab's 2x3 file | -0.536 | -3.71 | +0.31 / +1.25 / -0.47 |
| 2001-01 - 2026-09 | lab's 2x3 file | -0.519 | -1.91 | +0.76 / +0.98 / -0.67 |

The paper's years are unchanged, as they must be. September 2026 was one month in which the most
volatile fifth gained 8.34% while the two calmest lost about 5% each - a spread of +13.34% against
factor returns of -1.07 (market), -4.60 (size) and -1.55 (value) - and it alone took the since-2001
alpha from -0.58 to -0.52 and its t-statistic from -2.2 to -1.9.

**What that changes.** Section 5b's "about the same alpha has persisted since" was written on a
t-statistic just above 2 and is now on one just below it. The size of the estimate is the same
(about two-fifths of the paper's -1.31 in both periods); its certainty since 2001 is at the edge of
the usual bar, on either side of it depending on a single month. The page said "about half its gap
remains, in its years and since" and the open detail quoted -0.58 (t -2.2); both were rewritten
tonight to say two-fifths, to give the dated figure, and to say that since 2001 it sits at the edge
of what can be told from zero. The test that pinned the open-ended figure to two decimals now pins
each dated figure to its own window and checks the sentence about "since" as a band on everything
the library holds (`tests/test_factor_lab.py`, experiment 20's block).

**What it does not change.** The scored comparison (3 of 6 within, on raw averages in the paper's
years) is identical before and after the refresh, as is every other replication figure in the lab
(233 figures, compared line by line). Nothing here was ever scored, no tolerance existed for it,
and section 6's conclusion - research only, no weight proposed - stands.

## 9. Second reading (2026-12-25, 13:00 session - not the session that wrote this note)

The four checks section 7 asks for, by
`research/measurements/2026-12-25-lab-idiosyncratic-volatility-second-reading.py` (committed, with its
`.json`), which does **not** import `factor_lab`: it parses the French zip files with `zipfile`/`csv`,
fits with numpy least squares and takes the Newey-West errors from `statsmodels` (HAC, 6 lags, no small-
sample correction) - a third implementation beside `factor_lab.ff3_alpha` and the 11-25 numpy check.

1. **The paper, re-downloaded.** NBER answered the direct link with **HTTP 403** today, which was not worked
   around. The Wayback Machine's archived copy of the same address came back: 301,287 bytes, `%PDF`,
   57 pages, sha256 `1edc3dfb...f328` - **byte-identical** to the copy the first reader saved on 11-25
   (`data/lab/papers/ahxz2006_w10852.pdf`), so the two readings read the same file, obtained twice by
   different routes. Table VI Panel B is on PDF page 50 (printed 48), as the note says, and all six
   reference figures are exact: 1.04, 1.16, 1.20, 0.87, -0.02 and 5-1 -1.06 [-3.10], with the FF-3
   alphas 0.04 / 0.09 / 0.08 / -0.32 / -1.27 and 5-1 -1.31 [-7.00]. The text agrees: "The difference in raw
   average returns between quintile portfolios 5 and 1 is -1.06% per month." The table's notes confirm
   what section 2 says: value-weighted, total (not excess) simple returns, volatility from the previous
   month's daily data, Newey-West t-statistics, July 1963 - December 2000.
2. **The library figures, recomputed** (RESVAR file, built from the 202609 CRSP database):

   | Figure | Section 5 | Recomputed |
   |---|---|---|
   | Five fifths, VW, 1963-07 - 2000-12 (450 months) | 1.07 / 1.10 / 1.25 / 1.25 / 0.76 | 1.0721 / 1.0990 / 1.2497 / 1.2488 / 0.7565 |
   | Volatilities | 3.81 ... 7.45 | 3.810 ... 7.455 |
   | Gap (t) | -0.32 (-1.18) | -0.3156 (-1.182, plain t) |
   | Gap since 2001, VW (309) | +0.09 (0.24) | +0.0934 (0.237) |
   | Gap since 2001, EW | -0.27 (-0.72) | -0.2648 (-0.718) |
   | Gap since 2010, VW (201) | +0.24 (0.54) | +0.2359 (0.536) |

   Against the paper's six at the pre-registered tolerances that is **3 of 6 within**, the same three.
   **The alphas** (section 5b, and section 8's refreshed rows): three-factor file -0.562 (t -4.07) in the
   paper's years; -0.564 (t -2.15) to August 2026 and -0.503 (t -1.86) to September 2026; the 2x3 file
   -0.536 (t -3.71), -0.583 (t -2.23) and -0.519 (t -1.91). Every loading agrees to two decimals. So the
   correction in section 8 is right as well: the 11-25 "since 2001" rows were 308 months ending August.
3. **The pre-registration.** `1c9aa54` (13:07:14) adds the six paper figures and tolerances; the first
   result is `8873be5` (13:10:59). No commit since touches a line carrying any of experiment 20's six
   `"Table VI B"` figures or tolerances (the script diffs every later commit of `factor_lab.py`).
4. **The published article** (*Journal of Finance* 61(1)): `doi.org` and Wiley's PDF address both
   answered **HTTP 403**; not obtained, and not worked around. The page already says the working paper was read.

**Nothing needed correcting** - on the page, in the record, or in sections 5, 5b and 8. Section 6's
reading (research only, no weight proposed; the calm end is not penalised; no raw return claim for Risk)
is therefore a checked one.

## 10. Refresh, 2027-01-01 (13:00 session): the library revised its own history

The monthly refresh brought the files to October 2026, built on the **202610 CRSP database**, and
unlike December's it did not only add a month: thousands of return figures back to 1973 moved, almost
all by a hundredth, and the months of 2025-2026 by up to several points. On the lab's 2x3 file
(`factor_lab.ff3_alpha`, 6 lags):

| Window | September release (12-04) | October release (today) |
|---|---|---|
| 1963-07 - 2000-12 | -0.536 (t -3.71) | -0.536 (t -3.71) |
| 2001-01 - 2026-08 | -0.583 (t -2.23) | -0.537 (t -1.97) |
| 2001-01 - 2026-09 | -0.519 (t -1.91) | -0.476 (t -1.68) |
| 2001-01 - 2026-10 | - | -0.545 (t -1.99) |

The paper's years are identical. Section 8's dated figures are true of the September release and
are not reproducible on the October one, so the page no longer quotes them: the open detail now gives
the October window, -0.55 (t -2.0), and says the t has crossed -2 and back with single months and
with the library's own revisions. The reading is the one section 8 gave - about two-fifths of the
paper's in both periods, since 2001 at the edge of what can be told from zero - and the scored
comparison (3 of 6) is unchanged. Nothing was scored, no tolerance moved, no weight is proposed.

