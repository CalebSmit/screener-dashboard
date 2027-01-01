# Factor Lab experiment 22: momentum crashes, on the authors' own portfolios

**Date:** 2027-01-01 (06:00 session, a lab Friday). **Kind:** a lab rerun - queue row 2b of
`plan/factor-lab.md`. **Not a proposal.** Nothing here changes a weight, a threshold or a metric; the
lab never sets a screener parameter (`plan/factor-lab.md` rule 1).

## 1. Why this experiment

Experiment 2 (2026-10-12) reran Daniel & Moskowitz (2016) on the French library's momentum deciles and
matched 9 of 15 figures. Every figure about what follows a market decline was within; all six misses
described the portfolio itself: its mean, volatility, Sharpe ratio, CAPM alpha, average month outside
bear markets and worst month. Its record said the authors publish their own portfolio returns and that
rerunning on those was "the next check". This paper is the one the screener's momentum regime rule is
built on (`factor_engine.market_panic_state`; CLAUDE.md 0.12), so which of the two readings is right -
"the pattern holds, the levels are a data artefact" or "the levels do not reproduce" - matters.

**What was tried first and set aside:** the previous session's nomination, Cooper, Gulen & Schill (2008)
Table II Panel C (the large-firm alpha). No open copy of the paper could be obtained today: both
core.ac.uk copies answered 403, the super.so copy a search returned answered 404 (and its Wayback copy
404), the Yale course link was a different paper (Cooper, Gulen & Ion 2024), and the Wayback copy of
the publisher's PDF is not a PDF. None was worked around. The 2026-10-19 session read the published PDF
from a copy it did not record; the next session to try should record where it found one.

## 2. The paper and where each figure came from

Kent Daniel and Tobias J. Moskowitz, "Momentum crashes", *Journal of Financial Economics* 122(2),
221-247 (2016), doi:10.1016/j.jfineco.2015.12.002. **Read from the published article** on Kent Daniel's
website (`kentdaniel.net/papers/published/jfe_16.pdf`, 27 pages, text layer, `pypdf`). Experiment 2 had
read the June 2015 draft; all fifteen figures are the same in print:

| Figure | Paper | Where (published) |
|---|---|---|
| WML mean excess return, a year | 17.9% | Table 1, p. 224 |
| WML volatility, a year | 30.0% | Table 1, p. 224 |
| WML Sharpe ratio | 0.60 | Table 1, p. 224 (the text beside it says 0.71; the table's own mean and volatility give 0.60) |
| Market mean excess return / volatility | 7.7% / 18.8% | Table 1, p. 224 (text: 7.6%) |
| beta0, alpha0 | -0.576, 1.852% a month | Table 3 (1), p. 229 |
| Change in beta / alpha after a decline | -1.131, -2.040 | Table 3 (2), p. 229 |
| Months after a two-year decline | 183 of 1,035 | footnote 6, p. 227 (the draft's footnote 5) |
| gamma0, gamma_B | 1.955, -2.626 | Table 5 (1), p. 232 |
| Fifteen worst months | -74.36 (1932:08) ... -24.04 (1974:01) | Table 2, p. 227 |

## 3. The data, and its terms

Kent Daniel's data page (`kentdaniel.net/data.php`), "Daniel-Moskowitz (2015) Momentum Portfolios":
two releases, `DM_data_2014_02.tar.gz` (the returns the paper used, to 2013:12) and
`DM_data_2017_03.tar.gz` (the same files updated to 2016:12). No login, no bot check. **Terms:** the page
and the notes (`mom_data.pdf`) state no licence, copyright line or reuse terms - the same position as the
French library. The lab publishes only a derived series (decile 10 minus decile 1, rounded to a
hundredth of a percent) with a citation and a link, and names the source in the page's attribution.

The file read is `m_m_pt_tot.txt`: monthly, value-weighted deciles on the cumulative log return from
t-12 to t-2, common stocks on NYSE, Amex and NASDAQ, delisting returns included, **all-firm breakpoints**
(`mom_data.pdf` sections 1-2). The notes call it "the Daniel Moskowitz baseline decile portfolio" and say
(section 3) that the library's deciles are their NYSE-breakpoint version, with correlations of at least
0.998 decile by decile. With NYSE breakpoints the loser decile holds more firms; from 1927 to 2012 the
authors' loser decile earned about 3% a year less than the library's, all of the gap after 1963 (-3.3%
against 1.8% a year over 1963:07-2012:12).

## 4. Pre-registered first (`a66f7a4`)

Committed before either release was downloaded: experiment 2's fifteen figures and tolerances **unchanged**
(written 2026-10-12), the file, the WML definition, the release to count (2017, because rule 6 needs
months after the paper; the 2014 release read only as a diagnostic), and the prediction: **13 to 15 of 15,
the six portfolio-level misses closing, the worst months the likeliest to stay outside.** Disclosed as
seen first: the notes' Table 2 prints this portfolio's WML for 1927-2012 (17.943% a year, volatility
30.021%, Sharpe 0.598), and experiment 2's result. Rule 8: the null is experiment 2's (7 of 15 - the
market's own figures and the counts, which no portfolio can move).

## 5. The comparison: 15 of 15 within (predicted 13-15)

| Figure | Paper | Library deciles (exp. 2) | **Authors, 2017 release (counted)** | Authors, 2014 release (diagnostic) | Tolerance |
|---|---|---|---|---|---|
| WML mean, a year | 17.9 | 14.75 out | **18.23** | 17.86 | 1.0 |
| WML volatility | 30.0 | 27.29 out | **30.01** | 29.99 | 1.0 |
| Sharpe | 0.60 | 0.54 out | **0.61** | 0.60 | 0.05 |
| Market mean / vol | 7.7 / 18.8 | 7.60 / 18.90 | **7.60 / 18.90** | 7.60 / 18.90 | 0.3 |
| beta0 | -0.576 | -0.533 | **-0.589** | -0.577 | 0.05 |
| alpha0 | 1.852 | 1.567 out | **1.892** | 1.854 | 0.10 |
| Change in beta after decline | -1.131 | -1.107 | **-1.137** | -1.126 | 0.15 |
| Change in alpha after decline | -2.04 | -1.863 | **-1.876** | -2.012 | 0.35 |
| Months after a decline | 183 | 183 | **183** | 183 | 5 |
| gamma0 | 1.955 | 1.661 out | **1.963** | 1.954 | 0.15 |
| gamma_B | -2.626 | -2.512 | **-2.549** | -2.678 | 0.40 |
| Worst month | -74.36 | -77.66 out | **-75.12** | -74.36 | 3.0 |
| Second worst | -60.98 | -62.37 | **-61.02** | -60.98 | 3.0 |
| Paper's 15 worst among the 15 worst here | 15 | 13 | **15** | 15 | 3 |

**Reading it.** All six of experiment 2's misses close; nothing that was within moves outside. On the
2014 release - the paper's own data - the fifteen worst months are Table 2's to the hundredth and in the
same order, and every other momentum figure is within 0.06 of the paper's; what is left is the market
series (the library's Mkt-RF, 7.60 / 18.90, against the paper's CRSP index, 7.7 / 18.8). The 2017 release
revised some 1930s months (1932:08 -75.12, 1939:09 -45.05), which moves the alpha-after-decline 0.16 from
the print, still inside 0.35. **So experiment 2's verdict stands as it was written:** its misses came
from how the portfolio is built (NYSE against all-firm breakpoints), not from the pattern.

## 6. After the paper

2013:04 to 2016:12 - the 45 months the 2017 release adds: WML averaged **0.20% a month (t 0.18)**,
against 1.52% (t 5.6) in the paper's sample. No month in the window began in the panic state (at the
screener's 24-month / 126-day / 20.6% setting), so the release says nothing about the crash pattern
after the paper. By the plan's reading rules: 45 months inside two standard errors is "not confirmed",
not "gone" - and experiment 2, on the library's series, carries the longer record to 2026.

## 7. What it says about the screener

- **The regime rule's premise is now checked on two constructions.** Every figure about what follows a
  market decline - 183 bear months, beta falling by about 1.1, the average month about 2.5 points lower -
  is within on the library's deciles and on the authors'. Nothing here touches the rule's three numbers,
  which are fixed in advance and never re-fitted (CLAUDE.md 0.12); this is the check on their source,
  not a reason to move them.
- **Where the extra three points a year live.** The authors' portfolio earns more than the library's
  because its loser decile earns less (their notes, section 3) - the short side, and on all-firm
  breakpoints the smaller companies. A long-only screen of the S&P 500 holds neither. This is consistent
  with experiment 9 (momentum among the largest fifth: about 8% a year to 2011) and is a reason not to
  quote the paper's 17.9% as what the screener's Momentum category could earn. Not tested here.
- **No weight moves.** Rule 4 and the lab's route to a weight: nothing in this note is a proposal.

## 8. Second reading

A subagent given only the file paths, the definitions and the question (not the answer) rebuilt
everything without importing `factor_lab`, `lab_engine.js` or the lab's data
(`research/measurements/2027-01-01-lab-momentum-authors-second-reading.py`; run it with the two releases,
the library's factors zip and the PDF as arguments). It confirmed every Part A figure on its page,
and matched every measured figure above for both releases to the printed decimal, including the fifteen
worst months on the 2014 release "value for value" and 0.202% (t 0.18) after the paper. It noted two
things, both already in the note: the paper's text and Table 1 disagree on the Sharpe ratio (0.71 against
0.60), and the market figures differ because the library's Mkt-RF is not CRSP's index. It suggested that
tolerances "should be set against the release the paper used"; the count uses the 2017 release as
pre-registered, and the 2014 release's result is shown above so a reader can see it lands closer.

## 9. Reproduce

    python factor_lab.py --fetch      # or download DM_data_2017_03.tar.gz into data/lab/dm/
    python factor_lab.py --build
    python research/measurements/2027-01-01-lab-momentum-authors.py
    python -m pytest tests/test_factor_lab.py -q -k authors

`tests/test_factor_lab.py::test_the_authors_momentum_rerun_uses_experiment_2s_figures_and_tolerances_unchanged`
pins the pre-registration; `::test_the_authors_momentum_rerun_is_published_as_it_landed` pins 15 of 15,
the null's 7 and which six of experiment 2's figures closed; the reader's two tests refuse a file whose
months would not line up with the market series.
