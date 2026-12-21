# What is Quality for? The evidence behind the 22 points, component by component, among large companies

**Date:** 2026-12-07 (Monday research session, 06:00).
**Question:** `plan/factor-lab.md` "From the lab to the weights", question 5 - *"What is Quality
for?"* - the last of the five weight questions still open (CLAUDE.md 0.13: "Question 5 is an open
Monday"). Questions 1-4 kept every weight they examined, so by the plan's own ordering this one is
now due.
**Scope:** the category's weight (22 of 100) and its six scored metrics for non-bank stocks -
`roic` 29, `gross_profit_assets` 22, `net_debt_to_ebitda` 20, `piotroski_f_score` 16 (8 for the
pricier half, `piotroski_conditional`), `beneish_m_score` 8, `accruals` 5. The bank Quality table
is out of scope; it was settled by `research/2026-10-20-bank-quality-valuation-overlap.md`.
**No production code.** Rule 5 applies throughout: nothing from either backtest is evidence here.

---

## 1. The answer in brief

1. **Quality is three things at once, and the literature supports them unequally.** It is (a) a
   return premium, (b) something that holds up when markets fall, and (c) a guard against stocks
   that are cheap for a reason. Among large companies (a) is real but small in raw returns, and
   most of it comes from the stocks a long-short factor *shorts*. (b) is a property of the
   long-short factor's negative market beta rather than a positive return in bad markets. (c) is
   the role practice gives it most explicitly, and it is the one this screener's design already
   leans on (the value-trap flag reads the Quality score).
2. **What a long-only holder of large companies keeps is about 0.1% a month over the market.**
   Three independent sources agree on the order of magnitude: the lab's own experiment 8 (held
   side 0.09%, t 2.19, 1963-2026); Asness, Frazzini & Pedersen's big-quality portfolio (CAPM alpha
   0.10%, t 2.26, 1957-2016); Novy-Marx's 500 largest non-financials (top tertile about 0.11% over
   the universe average, by arithmetic on his Table 7A). The three-factor alphas are larger
   (0.25-0.28%) because quality stocks load negatively on value.
3. **The components do not carry equal evidence.** Profitability (51 of the 100 points, `roic` and
   `gross_profit_assets`) is the best-supported quality measure in every source read, academic and
   practitioner. **Leverage (20 points) is the worst-supported in the literature and the
   best-represented in practice** - the one clear disagreement in this note (section 7).
   The Piotroski score (16 points) rests on a paper whose own size split puts the effect *outside*
   the largest third of companies. The earnings-quality pair (13 points) decayed after
   publication.
4. **In this screener, Quality is mostly profitability.** Measured on today's payload (section 6):
   `roic`, `gross_profit_assets` and `net_debt_to_ebitda` carry 85% of the Quality score's
   within-sector variance; `net_debt_to_ebitda` behaves as a profitability twin (within-sector
   rank correlation +0.45 with `roic`, +0.39 with `gross_profit_assets`, the same on 2012-2026
   history), not as a low-risk measure (-0.09 with the Risk score). The worry the literature raises
   about leverage - that it is "a variant of the low-beta characteristic" (Hsu, Kalesnik & Kose
   2019, p. 48) - does not describe this screener's leverage metric.
5. **No weight changes.** By the reading rules written before any question was researched, a
   change needs the lab and the literature or practice pointing the same way. For the category
   weight nothing points away from 22 (it equals Valuation's; Asness, Frazzini & Pedersen's
   best-Sharpe mix leans *more* to quality than to value, 63:37, but that is a long-short mix
   against book-to-market, and no practitioner document read today states a quality weight
   relative to value). For leverage, literature and practice disagree, so it stays.
6. **What this note does instead:** one proposal for the page (section 9.1, **OPEN**) - the
   methodology says Quality's evidence more strongly than the sources do in two sentences, and
   never says what the category is for - and one research-engine experiment registered before it
   runs (section 9.2, `drop-leverage`).

---

## 2. What was read

Six papers and the practitioner documents were read in parallel by sub-agents told the question
and not the expected answer, each asked for evidence on both sides with table and page numbers.
The headline figures marked **checked** were then re-read by this session against the PDFs
(`pypdf`, the extracted page quoted in the log); the rest are as the reading reported them.

| Source | What was obtained | Figures checked here |
|---|---|---|
| Novy-Marx, R. (2013), "The other side of value: The gross profitability premium", *JFE* 108(1), 1-28, doi:10.1016/j.jfineco.2013.01.003 | Author's final manuscript, June 2012 (page numbers are the manuscript's) | **checked**: largest-quintile spread "26 basis points per month (test-statistic of 1.88)", correlation with value -0.58, 50/50 Sharpe 0.44 (p. 13-14) |
| Ball, Gerakos, Linnainmaa & Nikolaev (2015), "Deflating profitability", *JFE* 117(2), 225-248, doi:10.1016/j.jfineco.2015.02.004 | Chicago Booth WP 14-10, May 2014; published version **not read** | as reported |
| Ball, Gerakos, Linnainmaa & Nikolaev (2016), "Accruals, cash flows, and operating profitability in the cross section of stock returns", *JFE* 121(1), 28-45, doi:10.1016/j.jfineco.2016.03.002 | Version of 2015-04-17 | as reported |
| Asness, Frazzini & Pedersen (2019), "Quality minus junk", *Review of Accounting Studies* 24(1), 34-112, doi:10.1007/s11142-018-9470-2 | Published version (CBS repository) and the 2013 AQR draft | **checked**: Table 14 (p. 86) in full |
| Hsu, Kalesnik & Kose (2019), "What is quality?", *FAJ* 75(2), 44-61, doi:10.1080/0015198X.2019.1567194 | Published article; online supplement **not obtained** | **checked**: Table 4 capital-structure row (US 0/33/0, 11%), Table 5 robustness labels, p. 48 wording |
| Kyosev, Hanauer, Huij & Lansdorp (2020), "Does earnings growth drive the quality premium?", *Journal of Banking & Finance* 114, 105785 - **not read**; read instead its July 2016 working paper, "Quality Investing - Industry versus Academic Definitions" (Robeco) | WP only; figures below are the WP's | as reported |
| George & Hwang (2010), "A resolution of the distress risk and leverage puzzles in the cross section of stock returns", *JFE* 96(1), 56-79, doi:10.1016/j.jfineco.2009.11.003 | April 2009 manuscript | as reported |
| Campbell, Hilscher & Szilagyi (2008), "In search of distress risk", *JF* 63(6), 2899-2939, doi:10.1111/j.1540-6261.2008.01416.x | NBER w12362 (2006 WP) | **checked**: leverage sentence (WP p. 23) |
| Piotroski (2000), "Value investing: The use of historical financial statement information to separate winners from losers", *JAR* 38 (Supplement), 1-41 | Chicago GSB reprint (2002) | **checked**: "isolated to firms in the bottom two-thirds of market capitalization" (reprint p. 18-19) |
| Beneish, Lee & Nichols (2013), "Earnings manipulation and expected returns", *FAJ* 69(2), 57-82, doi:10.2469/faj.v69.n2.1 | Published article | **checked**: the second-subperiod sentence (p. 75) |
| Green, Hand & Soliman (2011), "Going, going, gone? The apparent demise of the accruals anomaly", *Management Science* 57(5), 797-816 - **not read** | Abstract only (RePEc, Penn State); four full-text routes refused or served HTML | - |
| Penman, Richardson & Tuna (2007), *JAR* 45(2), 427-467 - **not read** | Second-hand via George & Hwang p. 1 | - |

Practice: MSCI Quality Indexes Methodology (May 2025 edition, with the 2014 and 2022 editions);
Bender, Briand, Melas & Subramanian, "Foundations of Factor Investing", MSCI Research, December
2013; FTSE Global Factor Index Series Ground Rules v8.8 (July 2026) and FTSE Russell, "Factor
exposure indexes - Quality factor" (August 2014); Ahn & Saito, "Assessing Alternative Quality
Metrics", Dimensional Fund Advisors, November 2023 (**checked**: the leverage and earnings-variability
sentence, p. 3); Alpha Architect QVAL summary prospectus (1 February 2026). **S&P's Quality Indices
methodology was not obtained this session** (S&P DJI refused automated download); it is cited from
`research/2026-11-02-investment-inside-quality.md`, which read the December 2014 edition, p. 17.

---

## 3. Is there a quality premium among large companies?

Monthly, long-short, US. "Raw" is the excess return of the spread; alphas against the model named.

| Source, sample | Large-company cut | Raw spread (t) | Alpha (t) | Where |
|---|---|---|---|---|
| Novy-Marx, GP/A, 1963-2010, value-weighted | Largest size quintile | **0.26 (1.88)** | 3-factor 0.50 (3.90) | Table 4, p. 13 |
| Novy-Marx, GP/A | 500 largest non-financials, equal-weighted tertiles | 0.27 (2.33) | 3-factor 0.40 (3.75) | Table 7A, p. 17 |
| Ball et al. 2015, operating profitability, 1963-2012 | Largest size quintile, value-weighted | **0.20 (1.48)** | 3-factor 0.49 (4.04) | Table 8 (WP) |
| Asness, Frazzini & Pedersen, QMJ, 1957-2016 | Largest NYSE size decile | 0.23 (2.15) | 4-factor 0.66 (7.23) | Table 15 |
| Asness, Frazzini & Pedersen, QMJ | Big quality minus big junk (this note's arithmetic from Table 14) | 0.16 | 4-factor 0.58 | Table 14, p. 86 |
| Kyosev et al. (WP), FTSE World Developed large caps, 1986-2014, equal-weighted | Whole sample is large caps | gross profitability 3.6%/yr (2.52); academic composite 6.2%/yr (4.21); industry composite 2.3%/yr (1.07) | 4-factor: GP 4.8%/yr (3.65) | Tables 1-2 (WP pp. 26-27) |
| The lab, experiment 8 (Fama-French library, 1963-2026) | Big companies | factor 0.22 (2.35) | - | `research/2026-10-12-factor-lab-findings.md` section 8 |

**Reading.** In raw returns the large-company premium is about 0.2% a month and sits around
t 1.5-2.3 - by the plan's rule "not confirmed" where under 2, never "gone". Every risk-adjusted
figure is two to three times the raw one because quality loads *negatively* on value (Novy-Marx:
HML loading -0.51 in the largest quintile; QMJ -0.37) and on the market (QMJ beta -0.20). That is
not a statistical nicety for this screener: the alpha is measured against a portfolio that holds
value, so **a ranking that already gives Valuation 22 points earns the alpha only to the extent its
Quality and Valuation scores pull against each other.** Section 6 measures that they do not, here.

Ball et al. (2015, 2016) add a measurement point: once the denominator is the same, net income is
as good as gross profit (t 5.98 against 5.40 on assets), operating profitability beats gross
profitability, and cash-based operating profitability beats both and subsumes accruals (t 9.84;
accruals t 0.02). Hsu, Kalesnik & Kose find the simple ROE spread insignificant in the US
(0.14%, t 1.60; Table 6, p. 56), and Kyosev et al.'s WP the same among large caps (ROE 3.1%/yr,
t 1.46). **Profitability works; which profitability matters, and return on equity is the weakest
form of it.** The screener's two profitability metrics are return on invested capital (not among
the forms these papers test directly; Hsu, Kalesnik & Kose classify a provider's ROIC as
"Profitability - Robust", Table 5, p. 54, at the category level) and gross profit to assets
(Novy-Marx's own).

---

## 4. The held side

| Source | Long side | Short side | Long share |
|---|---|---|---|
| Lab, experiment 8, big companies, 1963-2026 (held group minus market / market minus shorted) | 0.09 (2.19) | 0.14 (2.12) | ~40% |
| Lab, same, since 2000 | 0.12 (1.79) | - | - |
| QMJ big stocks, 4-factor alpha | +0.28 (8.22) | -0.30 (-6.18) | ~48% |
| QMJ big stocks, CAPM alpha | **+0.10 (2.26)** | -0.14 (-2.49) | ~42% |
| Novy-Marx, 500 largest, 3-factor alpha | +0.25 (3.84) | -0.15 (-1.96) | ~62% |
| Ball et al. 2015, largest quintile, 3-factor alpha | +0.23 (4.50) | -0.26 (-2.67) | ~47% |
| Ball et al. 2016, cash-based OP, all-but-microcaps, alpha | +0.35 (5.90) | -0.56 (-6.75) | ~38% |

Roughly 40-60% of the large-company alpha is on the side a long-only screen holds, and against the
market rather than a value-tilted benchmark (the CAPM row and the lab) it is about **0.1% a
month**. Novy-Marx is explicit about where the rest goes (p. 18): *"Most of these benefits do not
require shorting individual unprofitable growth stocks, but can be captured by shorting the market
as a whole or selling market futures."* A long-only screen does neither. This confirms what the
lab's findings note already wrote (section 8): **Quality earns its weight mostly by keeping weak
companies out of the top of the list, not by lifting strong ones into it.**

---

## 5. The other two jobs

### 5.1 Holding up when markets fall

Asness, Frazzini & Pedersen (p. 61): *"quality appears to hedge (as opposed being correlated to)
periods of market distress."* Their own Table 6 qualifies it: in 110 US recession months QMJ
earns 0.50% (t 2.00), but in the 21 severe bear-market months its raw excess return is **0.03%
(t 0.03)**, its alpha insignificant (t 1.50). The convexity is "positive (but insignificant)" and
"mostly driven by the returns to the profitability subcomponent". The hedge is the long-short
factor's negative beta - the junk it shorts falls harder - not a positive return that a long-only
holder of quality stocks collects in a crash. Practice reads it the same way, more loosely: MSCI's
"Foundations of Factor Investing" (p. 14) shows its Quality index *underperforming* in 2001-2007 and
outperforming from 2007; FTSE Russell's 2014 paper (pp. 2, 21) calls quality "an insurance risk
premium against poor economic conditions". Neither gives a long-only drawdown figure that could be
checked; MSCI reports 14.0% risk against 15.4% for the parent, 1988-2013 (Exhibit 11, p. 18).

**For this screener:** the defensive job is already assigned to Risk (volatility, beta, drawdown,
10 points). Measured in section 6, the Quality score is close to independent of the Risk score
(+0.02 within sector), so the two do not duplicate - and the defensive claim, which the evidence
supports only for a long-short factor, should not be the reason Quality carries its weight.

### 5.2 Guarding against the value trap

This is the role practice states most plainly and the screener already implements. Asness,
Frazzini & Pedersen (p. 71): *"quality strategies complement value by helping an investor avoid the
'value trap,' that is, buying securities that look cheap but deserve to be cheap."* Their
best-Sharpe mix is about 63% QMJ to 37% HML (p. 71). Alpha Architect's QVAL prospectus describes
its accruals and Piotroski-style screens as how it *"seek[s] to avoid value traps"*. Piotroski
(2000) is the same idea in its original form - among cheap stocks only - and its own conclusion
(reprint p. 20) is that *"the benefits from fundamental analysis truly relate to... eliminat[ing]
the left-hand tail."*

The screener uses Quality this way twice: the value-trap flag fires on a cheap stock weak on at
least two of Quality, Momentum and Revisions (floor: Quality's 30th percentile), and the
`piotroski_conditional` rule halves the F-score's weight for the pricier half of stocks. Both
match the practice. **The one thing they cannot borrow from the literature is the hedge itself**:
the alpha in section 3 rests on quality and *book-to-market* value being negatively correlated
(-0.57 in returns, Novy-Marx p. 11). This screener's Valuation is on earnings and cash-flow
yields, and section 6 measures its correlation with Quality at **+0.13** - the same finding the
registry already records for `profitability-and-value` (+0.045 between earnings yield and gross
profit to assets over 176 months). Quality here screens value traps out; it does not offset a
value bet.

---

## 6. What the category measures here (measured today)

`research/measurements/2026-12-07-quality-composition.py` on the 2026-12-07 02:00 payload, all
shards folded back (`check_run_health.fold_shards`), the 452 non-bank stocks; every correlation is
a Spearman correlation computed inside each GICS sector and averaged by sector size, because the
engine ranks within sector. Percentiles are oriented higher = better (low net debt/EBITDA and low
volatility score high - checked on AAPL, GOOGL, T, VZ, NVDA, KO). Descriptive only: no return, IC
or backtest figure is involved.

**Share of the Quality score's within-sector variance** (generic weights; the Piotroski-low-valuation
profile moves 8 points from the F-score to `roic` and `gross_profit_assets`, which raises the
profitability share further):

| Metric | Weight | Share of variance | Within-sector correlation with: `roic` | `gross_profit_assets` | Risk score | Valuation score |
|---|---|---|---|---|---|---|
| `roic` | 29 | **37.7%** | - | +0.63 | +0.09 | +0.15 |
| `gross_profit_assets` | 22 | **27.2%** | +0.63 | - | +0.01 | +0.08 |
| `net_debt_to_ebitda` | 20 | **19.9%** | **+0.45** | **+0.39** | **-0.09** | +0.04 |
| `piotroski_f_score` | 16 | 9.0% | +0.23 | +0.18 | +0.07 | +0.08 |
| `accruals` | 5 | 1.2% | -0.03 | +0.09 | -0.05 | +0.11 |
| `beneish_m_score` | 8 | 1.0% | -0.12 | -0.03 | +0.04 | +0.10 |

The Quality score itself, within sector: +0.13 with Valuation, +0.24 with Growth, +0.02 with
Risk, +0.05 with Momentum, -0.13 with Size, +0.61 with the composite.

The same overlap holds over the research engine's whole history:
`research/measurements/2026-12-07-v2-leverage-coverage.py` over the 176 cached months of backtest
v2 (2012-01..2026-08) finds the raw net debt/EBITDA ratio at **-0.49** with `roic` (range -0.60 to
-0.35) and -0.37 with `gross_profit_assets` within sector - i.e. +0.49 and +0.37 in the oriented
sense above, every month the same sign.

**What this says.** The denominator does it: a company with high EBITDA has a low net debt/EBITDA
ratio for the same reason it has a high return on capital. So of the 20 "leverage" points, much is
profitability measured again, plus a debt term. Together the three carry 85% of what moves a
stock's Quality score. The earnings-quality pair (13 points) is nearly orthogonal to everything
else and moves the score by about 2% of its variance - their weight buys a small, separate check,
not a share of the category's verdict. (Accruals' triple count inside Quality is already measured
and deliberately unchanged - CLAUDE.md 0.12 - and is not re-raised here.)

---

## 7. Component by component: literature and practice

### Profitability - `roic` 29, `gross_profit_assets` 22

*Literature:* robust in every source (Hsu, Kalesnik & Kose: US 76% of tests, global 100%; Kyosev et
al. WP: gross profitability t 2.52 among global large caps; Novy-Marx; Ball et al.; QMJ's
profitability component 0.25%, t 3.69). *Practice:* every provider includes it (MSCI ROE, FTSE
ROA, S&P ROE, AQR, Dimensional operating profitability, RAFI). **Agreement.** Open only on the
*form*: cash-based and operating profitability beat gross profitability and ROE in Ball et al.,
and ROE alone is weak. Not a change today; noted as a candidate for a later Monday (section 10).

### Leverage - `net_debt_to_ebitda` 20

*Literature, against as a return predictor:*
- Hsu, Kalesnik & Kose: capital structure passes **11%** of US tests (return spread 0% in every
  region) - "Nonrobust"; *"book leverage might be more appropriately classified as a variant of the
  low-beta characteristic"* (p. 48).
- Kyosev et al. (WP), global large caps: leverage spread 0.6%/yr, t 0.32; Fama-MacBeth t -1.15 in
  the US; leverage's top quintile one of only two that did *not* beat the market (WP p. 12).
- Dimensional (Ahn & Saito 2023, US 1974-2022, top vs bottom 30% by market cap): *"The
  high-leverage portfolio and the high-earnings volatility portfolio outperform their
  counterparts by 10 bps and 5 bps per month"* (p. 3) - the wrong sign.
- Campbell, Hilscher & Szilagyi: in the full return regression *"Highly leveraged stocks are more
  likely to fail, but have delivered high average returns"* (WP p. 23). Their *composite* distress
  score does predict low returns, including in the largest size quintile on alpha (11.6%/yr, t
  4.07; raw 3.0%/yr, t 0.77) - but through profitability, volatility and cash, not leverage.

*Literature, for:* George & Hwang find low book leverage earns more, 1966-2003, both legs
(high-minus-low -0.32%/mo, t -3.57; FF3 -0.43, t -6.28), and that leverage subsumes Ohlson's
O-score - but report no large-company or value-weighted result, find nothing before 1980, and
argue it is **compensation for risk** (low-leverage firms have high distress costs), which makes it
a risk premium rather than a quality signal.

*Practice, for:* MSCI's Quality Index gives debt/equity a third of the score (equal-weighted with
ROE and earnings variability, App. I p. 9); FTSE gives leverage (operating cash flow over debt,
industry-relative) **half** its Quality score (§5.2); S&P a third (second-hand here); AQR puts
leverage inside Safety; MSCI FaCS -0.125. FTSE's own 2014 paper reports low-leverage quintile
Sharpe 0.40 against 0.10 in Developed Europe ex-financials, 2000-2014 (Table 5).
*Practice, against:* Dimensional leaves it out entirely: "no incremental information" beyond
operating profitability.

**Why they disagree.** The academic tests ask whether leverage *predicts returns*; the providers'
documents describe quality as *the kind of company a quality investor wants to own*, and low debt is
part of that description independent of any premium - MSCI's 2014 edition calls the index a
"quality growth strategy" targeting "stable earnings that are uncorrelated with the broad business
cycle", and Foundations of Factor Investing says plainly (p. 28) *"There is very little literature
on why the Quality factor works."* Practice is also partly risk management: a low-leverage tilt
lowers drawdown in a recession, which a return test averaged over all months does not reward.
**This screener's leverage metric is not the one either side tests**: it is net debt over EBITDA,
which section 6 shows is half a profitability measure, and which within sector is not a low-risk
measure at all (-0.09 with Risk). The literature's specific objection - that leverage is a hidden
low-beta bet - does not apply to it.

**By the reading rules, the weight stays:** literature and practice disagree.

### The Piotroski F-score - `piotroski_f_score` 16 (8 for the pricier half)

*Literature:* Piotroski (2000), high book-to-market firms only, 1976-1996, median market value
$14.4M. Size split (Table 4, reprint p. 19): small 0.270 (t 4.71), medium 0.173 (2.87), **large
0.152 (t 1.88)**, and among large firms high-score minus all only 0.017 (t 0.87). His words
(p. 18-19): *"differentiation is weak among the largest firms... the improvement in returns is
isolated to firms in the bottom two-thirds of market capitalization."* Analyst-covered firms 0.114
(t 1.83) against 0.277 uncovered. Most of the effect is the low-score short leg (-0.155 against
+0.075 for the long leg). The lab's public reconstruction (`research/2026-10-20-lab-osap.md`
section 5) finds the *value-weighted* decile spread larger than the equal-weighted one in every
period (12.58%/yr, t 3.64, in the paper's years) - evidence that large companies are not where it
fails on that construction - but neither weighting is distinguishable from zero after 1996 (t 1.38
and -0.55).

*Practice:* no index provider read here uses the F-score or anything like it in a quality index.
The only use found is Alpha Architect's value-trap screen - a filter inside cheap stocks, which is
what the paper tested.

**What this implies.** The screener's `piotroski_conditional` rule already follows the paper's
scope (full weight among the cheaper half, half weight elsewhere). But the methodology's sentence
introducing that rule - *"For cheap stocks (high valuation score), the F-Score is highly
predictive... For expensive stocks..., the F-Score is less informative because the market has
already priced in quality"* (SCREENER_OVERVIEW.md, "Piotroski F-Score Conditional Weighting") -
says more than the source supports for this universe: the paper calls the large-firm effect weak,
and it never tested expensive stocks at all, so "less informative for expensive stocks" is an
extrapolation, not a finding. That goes to the proposal in section 9.1.

### Earnings quality - `beneish_m_score` 8, `accruals` 5

*Literature:* Beneish, Lee & Nichols (1993-2010, firms over $50M, financials excluded): the
manipulation flag separates 9.9 points a year (Table 1, p. 62), **10.5 points in the largest size
decile** (Table 5A, p. 66), and M-score subsumes accruals in Fama-MacBeth regressions (accruals
t -0.68) - but the spread was 14.6 points in 1993-2001 and **2.7 in 2002-2010**, and the authors
expect adaptation (p. 75): *"Our weaker results in the second subperiod suggest that this process
has already begun."* The value-weighted alpha is mostly the short side. Accruals: Green, Hand &
Soliman (abstract only) report the anomaly decayed until hedge returns were "no longer reliably
positive"; Ball et al. (2016) find cash-based profitability subsumes it. Hsu, Kalesnik & Kose
still class accounting quality robust (US 92%), with low accruals 0.17%/mo, t 3.24 over the full
sample and t 1.79 after publication (Table 6).

*Practice:* accruals are in S&P's and FTSE's quality scores and MSCI FaCS's "Earnings Quality"; no
index read uses Beneish.

**Reading:** small, decaying, mostly short-side, and in this screener near-orthogonal to the rest
(about 2% of the score's variance). Thirteen points is a light touch on a weak but documented
signal. Nothing here argues for change, and CLAUDE.md 0.12 already rules out re-raising the
accruals overlap.

### Not weighted, and rightly

Earnings variability (`earnings_variability`, a weight-0 candidate since 2026-10-09; MSCI's third
input) - Hsu, Kalesnik & Kose: 33% of US tests, "a variant of the low-beta characteristic";
Kyosev et al. WP: spread t 0.58, alpha only through a -0.26 market beta; Dimensional: high
variability did *better* by 5bp. The screener's Risk category already carries the low-beta bet.
Leaving it at zero is consistent with the literature, and is the one place the screener departs
from MSCI's definition on purpose. (Operating leverage, removed 2026-10-09, is likewise in no
provider's definition.)

---

## 8. Where academia and practice disagree, in one table

| Component | Literature (return evidence) | Practice (who uses it) | Screener | Verdict by the reading rules |
|---|---|---|---|---|
| Profitability | Robust everywhere; best as operating/cash-based | Everyone | 51 pts | Agree - stays |
| Leverage | Nonrobust to wrong-signed; a risk premium at best (George & Hwang) | MSCI, FTSE, S&P, AQR; not Dimensional | 20 pts, behaves as half profitability | **Disagree - stays** |
| Piotroski | Weak among large firms; cheap stocks only; decayed | Value-trap filters only | 16/8 pts, conditional on cheapness | Agree on scope; page overstates (9.1) |
| Accruals / Beneish | Decayed, short-side | Accruals common; Beneish none | 13 pts | Stays |
| Earnings variability | Low-beta variant | MSCI, AQR (Safety) | 0 | Agree with literature - stays 0 |
| Category weight | Premium real, small raw, ~0.1%/mo held side; QMJ:HML best mix 63:37 | Every provider read has a quality score; none read states its weight against value | 22 = Valuation's 22 | Nothing points away - stays |

---

## 9. What this note does

### 9.1 A proposal for the methodology page

**Proposal status: ACCEPTED and BUILT 2026-12-07 (13:00 session, second reader)** - rewrite two
sentences on the methodology page and add one paragraph, so that Quality's evidence is stated at the
strength the sources support. See section 9.4 for what the second reader checked and changed. The text is generated by
`build_screener_overview()` in `run_screener.py` (rule 10), so this is a generator change for a
session that did not write the proposal to review and build:

1. **Section 2's Rationale, "ROIC is the single best measure of business quality"** - no source read
   today ranks ROIC first; Ball et al. find cash-based operating profitability strongest and ROE
   weakest, and Hsu, Kalesnik & Kose rate profitability robust as a group. Suggested: "ROIC is the
   category's heaviest measure of profitability, the part of quality with the strongest evidence
   (Novy-Marx 2013; Hsu, Kalesnik & Kose 2019)".
2. **The Piotroski conditional paragraph's first two sentences** - suggested: "Piotroski (2000)
   tested the F-Score only among cheap (high book-to-market) stocks, where it separated winners
   from losers mostly by identifying the losers; in his sample the effect was weak among the largest
   third of companies. The screener therefore gives it full weight only among the cheaper half of
   each sector and half weight elsewhere."
3. **A short "What Quality is for" paragraph** - the three jobs of section 1 and their strength: a
   premium that among large companies is about 0.2% a month long-short and about 0.1% for the side
   a ranking like this one holds; recession protection that belongs to the long-short factor's
   negative beta; and the value-trap guard, which is how the screener uses it. No return claim
   (CLAUDE.md 0.15: no surface may present the ranking's return as a result - these are the
   papers' figures, dated and attributed, the convention the Size and Momentum sections already use).

Each figure in the new text would need a registered claim only if it says how a number on the page
is computed; these say what papers found, as the existing evidence paragraphs do. The reviewing
session should grep `tests/` for the two old sentences before removing them (CLAUDE.md T0a: "when
you correct a published claim, grep the tests as well as the prose").

### 9.2 One research-engine experiment, registered before it runs

`drop-leverage` in `research/experiments/registry.yaml`: Quality without `net_debt_to_ebitda`, its
weight shared by the engine's renormalisation. The testable claim is the literature's (Dimensional,
Hsu-Kalesnik-Kose, Kyosev et al.): leverage adds nothing to profitability for ranking returns. The
prediction and the outcome that would refute it are written in the registry entry. Checked first
that it is not void: in backtest v2 the metric has a value for 73% of stock-months (range 57-82%;
`research/measurements/2026-12-07-v2-leverage-coverage.py`). Whatever it shows is a *Backtest
observation*, never evidence (rule 5), and cannot move the weight before 2027-02-11.

**Backtest observation (added after the run, same session; not decision-grade).** Registered in
commit "Register drop-leverage before its first run", then every ledger row rerun
(`scripts/rerun_experiments.py --jobs 4`; no other row's figure moved). Held-out months 2023-07..
2026-08: difference from the baseline **-0.000 (t -0.17)**, where this design can see about 0.007;
2012-2019: **+0.001 (t 1.2)**, where it can see about 0.004. "Not distinguishable from the baseline"
in both periods, inside the registered |0.005|; the prediction held, and the refuting outcome (a
distinguishable negative difference) did not occur. Read with the baseline's own IC of about zero,
this says only that removing the 20 points changes nothing this instrument can see - not that they
are worthless, and not a reason to move them (rule 5, and section 8's reading-rule verdict stands).

### 9.4 The second reader's decision (13:00 session, same day)

**Accepted, with three amendments, and built** in `build_screener_overview()` (`run_screener.py`),
pinned by `tests/test_large_company_evidence.py` (in the publish gate): one test holds the new
paragraph's figures to the note and to the lab's published data, one fails if either overstated
sentence returns. No test pinned the old sentences (grepped `tests/`, `claims.py`, `scripts/`).

What was checked against the sources rather than taken from this note:

- **Piotroski (2000)**, `data/lab/papers/piotroski2000.pdf` (the 2002 reprint): p. 20 - *"differentiation
  is weak among the largest firms ... Thus, the improvement in returns is isolated to firms in the
  bottom two-thirds of market capitalization"* - confirmed. p. 6 adds what the note did not say: he
  **argues** (does not test) that value stocks are "inherently more conducive to financial statement
  analysis than growth (i.e., glamour) stocks", whose valuations "are typically based on long-term
  forecasts". So "less informative for expensive stocks" has a stated motivation in the paper; it is
  only the *finding* and the "already priced in quality" reason that the old sentence invented.
  **Amendment 1:** the new paragraph says he argued it but did not test it, instead of dropping it.
- **Asness, Frazzini & Pedersen**, AQR working-paper copy (downloaded to a scratch folder outside the
  repo, read with `pypdf`): p. 23 *"quality strategies complement value by helping an investor avoid
  the 'value trap,' namely the trap of buying securities that look cheap but deserve to be cheap"* -
  confirmed; the page quotes only the words common to that copy and the published one as this note
  gives it. p. 20 and p. 25: QMJ "benefits from flight to quality ... prices of unprofitable stocks drop
  more than the prices of profitable stocks, **even adjusting for their betas**". **Amendment 2:** the
  page does not say the crisis hedge is "the long-short factor's negative beta", as section 5.1 reads it
  (that reading rests on Table 6, not re-checked here); it says the gain comes from junk falling harder,
  which is a gain to the side that sells junk. Section 5.1's conclusion for a long-only holder is
  unchanged.
- **The lab's figures** were recomputed from `factor_lab.load_published()["split"]` (1963-07..2026-09,
  759 months): profitability among big companies 0.22% a month (t 2.30), held side 0.09 (t 2.21),
  shorted side 0.13 (t 2.02). **Amendment 3:** the paragraph uses these and Novy-Marx's checked
  largest-quintile figure, and leaves out QMJ's largest-decile 0.23 (Table 15) and the bear-market
  0.03, which this note marks "as reported" - a published figure should be one a reader of the repo
  can trace to a checked page or to data the test reads.

The suggested ROIC wording was shortened to what is true for every weight table: "ROIC measures
profitability, the part of quality with the strongest published evidence (Novy-Marx 2013; Hsu,
Kalesnik & Kose 2019)" - it no longer says "heaviest", a claim about a weight the sentence would have
had to keep true by hand.

Not a methodology change: no weight, metric, threshold or rule moved, so no
`METHODOLOGY_CHANGELOG.md` entry (it would count as one in the health line's "methodology changes").

### 9.3 No weight change, no composition change

The category stays at 22 and every metric at its weight. The reasons are the reading rules and
section 8, not the absence of a backtest.

---

## 10. What would reopen it, and the next Monday it suggests

- **Leverage's 20 points** reopen if a large-company study of a *debt-to-earnings* measure (not book
  leverage) is found, in either direction; or if the profitability-form question below is answered
  with an operating or cash-based measure, after which net debt/EBITDA's profitability half would
  be double-counted against a stronger profitability metric.
- **The form of profitability** is the best next Monday from this note: `roic` (29) against
  operating or cash-based operating profitability (Ball et al. 2015, 2016), which Dimensional and
  the Fama-French RMW factor use. It is a definitional question with an answer in the sources, like
  questions 6 and 7 in the plan. **Taken 2026-12-21** (`research/2026-12-21-the-form-of-profitability.md`):
  weights kept - among large companies ROIC and gross profit are one premium, and the cash forms'
  lead held 1972-2000 but not 2001-2020; the leverage trip-wire above does not fire.
- **Piotroski's 16 points** reopen if the lab's queued large-company split of the score becomes
  possible (OSAP publishes no size cut for `PS`; `research/2026-10-20-lab-osap.md` section 6).
- **Category weight**: only by question 5's rule - "only worth asking about its weight once 1-4 free
  any" - and 1-4 freed none.

---

## 11. Files

- `research/measurements/2026-12-07-quality-composition.py` / `.json` - section 6, today's payload.
- `research/measurements/2026-12-07-v2-leverage-coverage.py` / `.json` - section 6 history and the
  9.2 coverage check.
- Downloaded PDFs and extracts stayed outside the repository (`%LOCALAPPDATA%\Temp\q5`), untrusted
  data, read with `python -I`.
