# The form of profitability: ROIC, gross profit, operating profit, or cash? (2026-12-21)

**Session:** 06:00 scheduled, Monday (research). **Question** (named as "the best next Monday" by
`research/2026-12-07-what-is-quality-for.md` section 10): Quality's profitability block is `roic` 29
and `gross_profit_assets` 22 - 51 of the category's 100 points, 85% of its variance with leverage
(12-07 section 6). Both are **accrual-basis** measures. The literature since 2015 says the form that
predicts returns best is *operating* profitability and, beyond that, *cash-based* operating
profitability (Ball et al. 2015, 2016), which Dimensional and the Fama-French RMW factor use. Is the
screener measuring profitability in the right form for 500 large companies?

**Answer in brief.**

1. **ROIC and gross profitability measure the same thing here, and neither adds to the other.**
   Within sector on the 2026-12-21 run they correlate +0.63; `roic` correlates +0.88 with plain
   EBIT/assets. Among the largest US companies (JKP mega-cap portfolios, 1972-2020) the closest
   academic analogue of ROIC - EBIT over book enterprise value, Soliman's return on net operating
   assets - earns 0.24% a month (t 2.52), gross profitability 0.24% (t 2.29), and **each one's alpha
   on the other is indistinguishable from zero** (section 5).
2. **What carries information beyond them is cash.** Ball et al. (2016): cash-based operating
   profitability subsumes accrual-based operating profitability *and* accruals, and raises the
   Sharpe ratio by over 40%, across all but microcaps (read; Table 2A, p. 38). Among mega-caps,
   1972-2020, operating cash flow over assets earns 0.42% a month (t 4.93) and keeps an alpha of
   0.30% (t 4.16) after the ROIC analogue and gross profitability together, which earn nothing
   after it (section 5).
3. **But not in the last twenty years.** Among mega-caps 2001-2020 every form earns about the
   same (0.30-0.41% a month, t 2.1-2.7) and **no form has an alpha on any other** - cash included.
   Ball et al. report the same drift themselves (t-values toward zero after about 2004, Figure 1).
   By the reading rules (`plan/factor-lab.md`) a twenty-year window is not "under twenty years", so
   this is a real weakening, not noise to discount.
4. **ROIC's own published evidence is thin; its practice is mostly valuation, not screening.** (Section 4;
   one provider quality index on ROIC was found by the second reader, section 8.2.1.)
5. **Decision: no weight or composition change today.** The full-sample evidence and the literature
   point to a cash-based form; the most recent twenty years among large companies do not; and a
   change needs the lab and the literature pointing the same way. ROIC stays at 29 and gross profit
   at 22: the literature favours gross profit, but among large companies the two are equals.
6. **One proposal, wording only** (section 8.2): the methodology's Quality rationale lends ROIC the
   published evidence of gross profit. **ACCEPTED and built, reworded, 2026-12-21 (section 8.2.1).**

No production code. Measurements: `research/measurements/2026-12-21-profitability-forms-jkp.py` and
`research/measurements/2026-12-21-roic-against-other-forms.py` (both read-only; `.json` beside each).

---

## 1. What the screener does today

| Metric | Weight in Quality | Definition (`factor_engine.py` ~2432-2473) |
|---|---|---|
| `roic` | 29 | LTM EBIT x (1 - effective tax rate, 0 if pretax loss) / (equity + balance-sheet debt - excess cash); excess cash = cash beyond 2% of revenue, capped at 50% of cash; invested capital floored at 10% of total assets |
| `gross_profit_assets` | 22 | gross profit / total assets (Novy-Marx 2013) |
| `net_debt_to_ebitda` | 20 | half a profitability measure through its EBITDA denominator (12-07 section 6) |
| `piotroski_f_score` | 16 | nine signals, two of them cash (CFO > 0, CFO > net income) |
| `accruals` | 5 | Sloan (1996) |
| `beneish_m_score` | 8 | includes total accruals to assets |

So **cash enters Quality only through accruals (5), two of Piotroski's nine signals, and Beneish's
accruals index**; the 51 points of profitability proper are accrual-basis. Free cash flow is heavy in
Valuation (`fcf_yield` 45 of 100), but that is cash flow over *price* - a value measure, which Ball
et al. (2015, p. 16, checked) show behaves differently from cash flow over assets: decile three-factor
alphas of 0 bp (t 0.01) for cash flow/price against 50 bp (t 3.82) for cash flow/total assets (their
"cash flow" is Fama-French's earnings plus depreciation and deferred taxes, fn. 10, not GAAP operating
cash flow).

Measured on the 2026-12-21 run (`2026-12-21-roic-against-other-forms.py`; 424 non-financial stocks,
`roic` present for all, invested capital floored for 6), within-sector Spearman:

| | `roic` | `gross_profit_assets` | EBIT / assets | OCF / assets | `accruals` |
|---|---|---|---|---|---|
| `roic` | 1 | +0.63 | **+0.88** | +0.74 | +0.02 |
| `gross_profit_assets` | +0.63 | 1 | +0.71 | +0.69 | -0.08 |
| EBIT / assets | +0.88 | +0.71 | 1 | +0.80 | +0.07 |
| OCF / assets | +0.74 | +0.69 | +0.80 | 1 | -0.30 |

`roic` is, in this universe, very nearly operating profit over assets: the capital-structure
adjustments (debt in, excess cash out, the floor) move its ranks only modestly. The floor bound for 6
stocks, not the 334 the excess-cash *cap* binds for (2026-10-19 claims audit) - the cap is what keeps
the denominator from collapsing, and it leaves the measure close to an asset-scaled one.

---

## 2. The literature, read

### 2.1 Novy-Marx (2013): gross profit is "the cleanest accounting measure"

Novy-Marx, R. (2013). The other side of value: The gross profitability premium. *Journal of
Financial Economics* 108(1), 1-28. doi:10.1016/j.jfineco.2013.01.003. **Read**: the author's version
dated June 2012 (73 pp., the JFE text; page numbers are the PDF's).

- Definitions (fn. 2 p. 6; Table 1 p. 51): GP/A = (REVT - COGS)/AT; earnings = IB/book equity; FCF =
  (NI + DP - WCAPCH - CAPX)/book equity. July 1963 - December 2010, financials excluded.
- Fama-MacBeth (Table 1A, p. 51; slopes x100, t): GP/A alone 0.75 [5.49]; earnings 0.22 [0.84]; FCF
  0.27 [2.28]; all three: GP/A 0.61 [4.59], earnings -0.07 [-0.27], **FCF 0.33 [2.67]** - free cash
  flow keeps incremental power over gross profit (p. 7).
- Appendix Table A.2 (p. 62): **EBITDA/assets keeps power alongside GP/A** (GP 0.53 [3.76], EBITDA
  1.07 [3.03]) - so "gross profit subsumes everything below it" is not his own finding.
- Large stocks: largest NYSE quintile, high-minus-low GP/A 26 bp a month (t 1.88), three-factor alpha
  0.50 (t 3.90) (Table 4, p. 54; text p. 14, **checked in the PDF this session**). 500 largest
  non-financials, tertiles: 0.27 [2.33], alpha 0.40 [3.75] (Table 7, p. 57).
- His argument (p. 5): *"Gross profits is the cleanest accounting measure of true economic
  profitability. The farther down the income statement one goes, the more polluted profitability
  measures become"* - because advertising, R&D and organisational investment are expensed. He calls
  the choice of measure *"ultimately an empirical question."* His own caveat (p. 9): Fama-MacBeth
  regressions put *"tremendous weight on the nano- and micro-cap stocks."*

### 2.2 Ball, Gerakos, Linnainmaa & Nikolaev (2015): operating profitability beats gross

Ball, R., Gerakos, J., Linnainmaa, J. T. & Nikolaev, V. V. (2015). Deflating profitability. *Journal
of Financial Economics* 117(2), 225-248. doi:10.1016/j.jfineco.2015.02.004. **Read**: working paper
"Deflating Gross Profitability", Chicago Booth Paper No. 14-10, 6 May 2014 (SSRN 2414543); the
published text was not obtained.

- OP = REVT - COGS - (XSGA - XRD), over total assets: SG&A is subtracted but R&D added back, because
  Compustat folds R&D into XSGA (fn. 4, p. 3). July 1963 - December 2012, financials excluded;
  "all-but-microcaps" (above the NYSE 20th percentile) is 97% of market value (p. 8).
- **The deflator matters more than the numerator** (Table 3A, p. 37, all-but-microcaps, Fama-MacBeth
  t): over total assets GP 5.40 against income before extraordinary items 5.98, not different (t
  0.58); over book equity 4.39 / 4.13; over market equity 3.50 / 3.17. Deflating by assets beats
  equity beats market value, for both numerators.
- **OP beats GP** (Table 6, pp. 43-44): all-but-microcaps OP t 9.05, GP 5.20. Reported SG&A enters
  with a slope about the size of GP's and opposite sign - SG&A and COGS are economically alike (p. 21).
- **Size** (Table 8, p. 46, **checked in the PDF this session**): the OP high-minus-low raw return
  falls from 0.55 (t 5.21) in the smallest NYSE quintile to **0.20 (t 1.48) in the largest**; the
  three-factor alpha stays 0.49 (t 4.04) there, carried partly by OP's strongly negative HML loading.

### 2.3 Ball et al. (2016): cash-based operating profitability subsumes accruals

Ball, R., Gerakos, J., Linnainmaa, J. T. & Nikolaev, V. V. (2016). Accruals, cash flows, and operating
profitability in the cross section of stock returns. *Journal of Financial Economics* 121(1), 28-45.
doi:10.1016/j.jfineco.2016.03.002. **Read**: working paper of 17 April 2015; published text not
obtained.

- CbOP = OP - dRECT - dINVT - dXPP + d(DRC + DRLT) + dAP + dXACC, over **lagged** total assets
  (Appendix, pp. 24-26) - operating profit with the working-capital accruals taken out. A
  cash-flow-statement version (OP - RECCH - INVCH - APALCH) is used from 1988 (Table 3).
- **Table 2A, p. 38, all-but-microcaps** (slope, t; **checked in the PDF this session**): OP 3.041
  (8.97) alone; CbOP 2.653 (9.84) alone; together **OP 0.616 (1.19), CbOP 2.116 (5.83)**; CbOP with
  accruals: **accruals 0.010 (0.02)**. Cash-based profitability subsumes both. Moving from OP to CbOP
  raises the Sharpe ratio by over 40% (t 4.91, p. 10).
- Value-weighted deciles (Table 4, p. 41), three-factor alpha: CbOP 90 bp (t 8.50), OP 75 bp (5.99),
  accruals -43 bp (-3.25). Maximum Sharpe ratio (Table 7): market, size, value, momentum 1.07; + OP
  1.40; **+ CbOP 1.70**; + CbOP + accruals 1.72.
- Their reading (pp. 1-4, 23): the accrual part of profitability carries no information about
  expected returns, which *contradicts* Sloan's (1996) explanation that investors fail to see accruals
  are less persistent. GAAP operating cash flow, they note, is a *levered* measure - net of interest
  and taxes (p. 6).
- **Limits they state:** from about 2004 the rolling t-values of OP, CbOP and accruals all drift toward
  zero (Figure 1, p. 11); no large-company-only test is reported.

### 2.4 Fama & French (2015, 2018): operating profit over book equity, then cash

Fama, E. F. & French, K. R. (2015). A five-factor asset pricing model. *Journal of Financial
Economics* 116(1), 1-22. doi:10.1016/j.jfineco.2014.10.010. **Read**: SSRN 2287202, November 2013
draft.

- OP for RMW = revenue - COGS - SG&A - interest expense, over book equity (p. 6; Table 1 caption p.
  31) - a *levered* measure, which is the deflator Ball et al. (2015) find weakest of the two book
  deflators.
- Big stocks: RMW's big half 0.19% a month (t 1.94) in the 2x3 construction, 0.22 (t 3.47) in the
  2x2x2x2 (Table 4A, p. 34); small minus big not significant (p. 13: *"the evidence that the
  expected premium is larger is weak"*).

Fama, E. F. & French, K. R. (2018). Choosing factors. *Journal of Financial Economics* 128(2),
234-252. doi:10.1016/j.jfineco.2018.02.012. **- not read** (SSRN, NBER and the Booth page refused or
linked only to SSRN). Second-hand only: it ranks models by maximum squared Sharpe ratio, and the
versions with a cash-profitability factor (RMWc) beat the accrual-based ones. No figure from it is
used here.

## 3. Return on invested capital as a return predictor: the direct evidence

The screener's heaviest Quality metric is the one with the least direct evidence.

- **Novy-Marx, R. (2014). *Quality Investing.* Working paper, University of Rochester.**
  https://mysimon.rochester.edu/novy-marx/research/QDoVI.pdf. **Read** (37 pp.; tables checked in the
  PDF this session). The only test found of ROIC against the other quality measures on one
  construction. ROIC is Greenblatt's: EBIT over tangible capital, PPE gross plus working capital
  (Appendix, p. 30). Value-weighted long-short, top versus bottom 30% by quality rank, NYSE breaks,
  rebalanced yearly, July 1963 - December 2013, **net of estimated trading costs** (p. 10).
  - **Russell 1000** (Table 4A, p. 15; %/yr, t): ROIC excess return **0.66 (0.52)**, three-factor
    alpha 2.62 (2.17); gross profitability 1.95 (1.49), alpha **4.99 (4.60)**; Piotroski 1.36 (1.18),
    alpha 2.67 (2.36). The text (p. 14): among large caps *"none of the strategies, including value,
    generated significant excess returns"* - the raw premium of every quality measure among large
    companies is weak, which the 12-07 note also found.
  - **Spanning** (Table 3, p. 14; all stocks; five-factor alpha %/yr after the other strategy): ROIC
    after gross profitability **-0.70 (-0.50)**; gross profitability after ROIC **3.56 (3.80)**.
    Gross profitability subsumes ROIC; ROIC does not subsume gross profitability.
- **Hou, K., Xue, C. & Zhang, L. (2020). Replicating anomalies. *Review of Financial Studies* 33(5),
  2019-2133.** doi:10.1093/rfs/hhy131. **Read**: NBER working paper of June 2017
  (https://conference.nber.org/conf_papers/f102921/f102921.pdf); the published numbers may differ.
  Table 5 Panel D (p. 68, checked): value-weighted high-minus-low deciles, NYSE breakpoints, each
  anomaly's original sample. **Rna** - Soliman's return on net operating assets, operating income
  after depreciation over net operating assets (Appendix A.4.5, p. 105), the academic cousin of ROIC
  - **0.34% a month (t 1.09): does not replicate.** Its quarterly version does at one and six months
  (0.89, t 2.39; 0.69, t 2.00). For comparison on the same table: gross profitability (Gpa) 0.41 (t
  2.64) replicates; annual operating profit to equity (Ope) 0.26 (t 1.21) and to assets (Opa) 0.34 (t
  1.69) do not; **cash-based operating profitability (Cop) 0.63 (t 3.44)** and its lagged-assets form
  (Cla) 0.53 (t 3.02) do; annual ROE and ROA do not beyond one month.
- **Soliman, M. T. (2008). The use of DuPont analysis by market participants. *The Accounting
  Review* 83(3), 823-853.** doi:10.2308/accr.2008.83.3.823. **- not read** (abstract only). It
  decomposes RNOA into margin and turnover; the return signal it is known for is the *change* in
  asset turnover, not the level of RNOA (second-hand).
- **Gray, W. R. & Carlisle, T. E. (2012). *Quantitative Value.* Wiley. - not read** (reviews only).
  Reported to find that the magic formula's return-on-capital half added nothing beyond its
  EBIT/TEV half. Not used as evidence here. Consistent with it, read: Novy-Marx (2014) Table 8A (p. 24,
  checked) puts the long-only magic formula (ROIC with EBIT/EV) in the Russell 1000 at a
  three-factor alpha of 0.94%/yr (t 1.61), against 1.70 (t 2.75) for "profitable value" (gross
  profit with value).

**What the direct evidence says.** As a cross-sectional return predictor, ROIC is weak on its own
among large companies (raw t 0.52 net of costs), its nearest academic form does not replicate
annually, and the one head-to-head test finds gross profitability subsumes it. The JKP measurement
(section 5) is kinder - among mega-caps the ROIC analogue and gross profit are each other's equals -
but nothing anywhere finds ROIC carrying information gross profit or cash profitability lacks.

---

## 4. Documented practice: how providers define profitability

| Provider | Profitability as defined | Source, read? |
|---|---|---|
| **MSCI Quality Indexes** | ROE (trailing EPS / book value per share), with debt/equity and earnings variability; equal-weighted z-scores | *MSCI Quality Indexes Methodology*, May 2025, App. I-II pp. 9-10 - read (2026-12-16 note; agent re-read) |
| **MSCI Barra (GEMLT) Profitability factor** | asset turnover, gross margin, gross profit / assets, ROA | MSCI FaCS methodology - read by a sub-agent through a text extractor, **not checked**; whether USE4 has the factor not confirmed |
| **AQR Quality Minus Junk** | six equal z-scores: GPOA, ROE, ROA, **CFOA** = (IB + DP - dWC - CAPX)/AT, gross margin, **ACC** = -(dWC - DP)/AT | Asness, Frazzini & Pedersen (2019), *Review of Accounting Studies* 24, 34-112, doi:10.1007/s11142-018-9470-2, p. 11 eq. 3 (checked) and Appendix |
| **Dimensional** | operating income before D&A minus interest, over book equity (the Fama-French OP) | Ahn & Saito (2023), *Assessing Alternative Quality Metrics*, Dimensional, p. 3 - read in the 12-07 note; its claim that a cash variant adds nothing is a search snippet, **not read** |
| **FTSE Russell factor indexes** | ROA (net income / average assets), change in asset turnover, accruals; leverage on **operating cash flow** / debt | *Global Factor Index Series Ground Rules* v8.8, rule 5.4 - read by a sub-agent (text partly garbled), **not checked**; FTSE's half-leverage weight was read in the 12-07 note |
| **S&P Quality indices** | ROE, balance-sheet accruals ratio, financial leverage | **not read** (sec.spglobal / spglobal.com refused, HTTP 403); second-hand, as in the 12-07 note |
| **McKinsey, *Valuation*** (Koller, Goedhart & Wessels) | ROIC = NOPAT / invested capital, the "primary measure" of value creation against the cost of capital | **not read**; this is corporate valuation practice and makes no claim about the cross-section of returns |
| **Greenblatt, magic formula** | return on capital = EBIT / (net working capital + net fixed assets), combined with EBIT/EV | Novy-Marx (2014) p. 6, read; the book not read |

**What practice says.** No quantitative index or factor provider read here defines profitability on
*invested capital* (corrected by the second reader: Hsu, Kalesnik & Kose 2019 Table 1 surveys one
provider quality index, unnamed, that does - section 8.2.1). They use equity (MSCI, S&P, Dimensional), total assets (FTSE, Barra, AQR), gross
profit (Barra, AQR) or cash (AQR's CFOA and ACC; FTSE's leverage on operating cash flow). ROIC's home
is **fundamental valuation** - McKinsey's value-driver framework, Morningstar-style moat analysis,
Greenblatt - where it answers "does this business earn more than its capital costs?", a different
question from "does a high ranking on it predict returns?".

That is not a reason to drop it. It is the measure an investment club member is taught, it answers a
question a buyer should ask, and among large companies it carries the same premium as gross profit
(section 5). It is a reason to say accurately what it is.

---

## 5. Among large companies: the forms side by side (measured)

The literature above is all-stock or all-but-microcap, and the one size split that exists (Ball et al.
2015 Table 8; Novy-Marx Table 4) shows raw spreads in the largest quintile at t 1.5-1.9. The reading
rules put large-company evidence first, so this session measured the forms on the Jensen, Kelly &
Pedersen (2023) factor portfolios inside the two size groups the S&P 500 lives in - **mega** (above
the NYSE 80th percentile of market value) and **large** (50th-80th) - already in `data/lab/jkp/`
(CC BY-NC 4.0; derived figures in a note, nothing to the screener or the bot). Each is a capped
value-weighted high-minus-low tercile portfolio on the academic definition, monthly, long-short, no
costs. `research/measurements/2026-12-21-profitability-forms-jkp.py`; window 1972-01..2020-12 (588
months; quarterly ROE starts 1972, JKP's paper sample ends 2020).

**Not decision-grade by itself** (`plan/factor-lab.md`: a lab-type result is evidence for "how much two
factors overlap" and "whether it exists among large companies", never for a weight). It is here for
exactly those two things.

| Form (JKP name) | Mega 1972-2020 %/mo (t) | Large 1972-2020 | Mega 2001-2020 | Large 2001-2020 |
|---|---|---|---|---|
| Gross profit / assets (`gp_at`, Novy-Marx) | 0.24 (2.29) | 0.26 (2.53) | 0.41 (2.70) | 0.42 (3.17) |
| Operating profit / assets (`op_at`, Ball 2015) | 0.20 (2.00) | 0.32 (3.11) | 0.34 (2.23) | 0.38 (2.97) |
| Cash-based operating profit / assets (`cop_at`, Ball 2016) | **0.39 (4.57)** | **0.52 (6.56)** | 0.32 (2.22) | 0.38 (3.21) |
| Operating profit / book equity (`ope_be`, FF RMW) | 0.21 (2.09) | 0.27 (2.14) | 0.30 (2.35) | 0.32 (2.00) |
| **EBIT / book enterprise value** (`ebit_bev`, RNOA - the ROIC analogue) | 0.24 (2.52) | 0.25 (2.19) | 0.34 (2.74) | 0.39 (2.72) |
| Quarterly ROE (`niq_be`, Hou-Xue-Zhang) | 0.18 (1.82) | 0.32 (2.90) | 0.26 (1.92) | 0.30 (1.87) |
| Quarterly ROA (`niq_at`) | 0.16 (1.56) | 0.26 (2.32) | 0.31 (2.04) | 0.27 (1.82) |
| Operating cash flow / assets (`ocf_at`) | **0.42 (4.93)** | **0.44 (4.30)** | 0.30 (2.10) | 0.34 (2.66) |
| QMJ profitability composite (`qmj_prof`, AQR) | 0.30 (3.24) | 0.35 (3.48) | 0.33 (2.27) | 0.35 (2.63) |
| Operating accruals, high minus low (`oaccruals_at`) | -0.41 (-5.11) | -0.37 (-4.55) | -0.18 (-1.44) | -0.16 (-1.35) |
| Piotroski F-score (`f_score`) | 0.18 (2.38) | 0.21 (2.31) | 0.02 (0.15) | 0.02 (0.14) |

**Spanning regressions** (alpha of one form's returns after another's, %/mo, t) - the test Ball et al.
(2016) and Fama & French (2018) use to say one measure subsumes another:

| y after x | Mega 1972-2020 | Large 1972-2020 | Mega 2001-2020 |
|---|---|---|---|
| ROIC analogue after gross profit | 0.09 (1.30) | 0.08 (0.88) | 0.10 (1.15) |
| Gross profit after ROIC analogue | 0.06 (0.77) | 0.13 (1.53) | 0.11 (1.06) |
| ROIC analogue after cash-based OP | **-0.00 (-0.01)** | -0.13 (-1.26) | 0.19 (1.80) |
| Cash-based OP after ROIC analogue | **0.27 (3.79)** | **0.43 (6.29)** | 0.10 (0.85) |
| Cash-based OP after gross profit | **0.25 (4.17)** | **0.40 (6.21)** | 0.00 (0.02) |
| Cash-based OP after ROIC analogue + gross profit | **0.24 (4.03)** | **0.39 (6.18)** | 0.01 (0.12) |
| OCF / assets after ROIC analogue + gross profit | **0.30 (4.16)** | **0.31 (4.05)** | -0.02 (-0.20) |
| ROIC analogue after OCF / assets | 0.01 (0.13) | -0.08 (-0.92) | 0.17 (1.78) |
| Gross profit after OCF / assets | -0.02 (-0.26) | 0.12 (1.25) | 0.17 (1.69) |
| Cash-based OP after OCF / assets | 0.07 (1.19) | **0.29 (4.87)** | 0.05 (0.77) |
| Accruals (high-low) after cash-based OP | **-0.23 (-3.23)** | **-0.26 (-3.21)** | 0.02 (0.24) |

What this says, in order of confidence:

1. **ROIC-type and gross-profit-type profitability are one premium among large companies, not two.**
   Neither has an alpha on the other in any window or size group. The screener's own data say the
   same (+0.63 within sector; section 1). Holding both at 29 + 22 is holding one idea at 51 points.
2. **Over 1972-2020 the cash forms carry what the accrual forms carry and more.** Cash-based OP and
   OCF/assets each span the ROIC analogue and gross profit (alphas about zero) and keep 0.24-0.43% a
   month after them (t 4-6). Among mega-caps, GAAP OCF/assets and Ball's cash-based OP are close
   substitutes (cash-based OP after OCF 0.07, t 1.19; OCF after cash-based OP 0.12, t 2.17); among
   the large group Ball's measure keeps the edge (0.29, t 4.87).
3. **Ball et al.'s "cash-based OP subsumes accruals" does not hold among mega-caps over the full
   window**: accruals keep -0.23 (t -3.23) after it - but it does hold 2001-2020 (0.02, t 0.24), when
   accruals themselves have faded (t -1.44). The screener's 5 points on accruals are not made
   redundant by this note either way.
4. **2001-2020, among mega-caps, every form earns 0.26-0.41% a month and none has an alpha on
   another.** The cash advantage is a 1972-2000 phenomenon in this data, consistent with Ball et al.'s
   own Figure 1. A twenty-year window is not "under twenty years", so by the reading rules this is a
   weakening to take at face value, not a short stretch to discount.
5. Aside, not this note's question: the F-score earns nothing among large or mega-caps 2001-2020
   (0.02, t 0.15). The 12-07 note found the same after 1996 on another construction and kept the 16
   points (the reading rules; `piotroski_conditional` follows the paper's scope). Recorded, not
   reopened.

---

## 6. What the form question implies for the rest of Quality

- **Leverage.** The 12-07 note (section 10) set a trip-wire: if this question were answered "operating
  or cash-based", net debt/EBITDA's profitability half would be double-counted against a stronger
  profitability metric. It is not answered that way today (section 8), so the trip-wire does not fire.
  It would fire with any future move of `roic` or `gross_profit_assets` toward EBITDA-like or cash
  measures, and that session must reread leverage's 20 points.
- **Accruals (5) and Beneish (8).** A cash-based profitability metric would partly overlap both: on
  today's run OCF/assets correlates -0.30 with `accruals` within sector, where `roic` and gross profit
  are near zero. Among mega-caps accruals survive a cash-based measure over the full window (section 5,
  point 3), so a future cash form would not by itself retire them.
- **Piotroski (16).** Two of its nine signals are cash (CFO > 0; CFO > net income). A cash-based
  profitability metric would overlap those two signals, not the score's other seven.
- **Valuation's `fcf_yield` (45).** Cash over *price*, not over assets - a different variable with a
  different premium (section 1, Ball et al. 2015 p. 16). No overlap argument either way.
- **What the screener is implicitly betting on.** With two accrual-basis forms at 51 points, Quality's
  profitability is a bet on *operating profit per unit of capital*, which among large companies is
  one premium (section 5, point 1), not a bet on cash conversion, which Quality touches only through
  the small accrual-quality metrics.

---

## 7. Where academia and practice disagree

| Question | Literature | Practice | Large-company data (section 5) | Verdict |
|---|---|---|---|---|
| ROIC as a return predictor | weak: raw t 0.52 in the Russell 1000; Rna fails replication; subsumed by gross profit (Novy-Marx 2014) | absent from every factor provider read, one provider quality index aside (8.2.1); central to valuation practice | equal to gross profit, neither spans the other | **disagree** (on usefulness, not on the number) |
| Gross profit vs operating profit | OP beats GP (Ball 2015, t 9.05 vs 5.20) | Dimensional and Fama-French use OP; AQR and Barra use GP | OP and GP equivalent among megas; OP after GP not tested here | agree in direction, small among large firms |
| Accrual vs cash-based profitability | cash subsumes accrual and accruals (Ball 2016); Cop/Cla replicate (HXZ) | AQR includes cash measures; Dimensional reportedly not (not read) | cash dominates 1972-2020, **not 2001-2020** | **lab's recent window disagrees** |
| Deflator: assets vs equity | assets beats book equity beats market (Ball 2015 Table 3) | split: MSCI, S&P, Dimensional on equity; FTSE, AQR, Barra on assets | `ope_be` no better than `op_at` | agree with the screener (which uses capital and assets, not equity) |

**Why academia and practice disagree on ROIC.** The academic question is the cross-section of
expected returns; the practitioner question is whether a business creates value. A firm can earn a
high ROIC that the market already prices fully - Novy-Marx's ROIC strategy loads -0.36 on HML (Table
4A), i.e. high-ROIC firms are expensive - so the measure can be right about the business and earn
nothing as a ranking. Gross profit, with its larger negative HML loading (-0.57) but higher alpha,
avoids part of the accounting noise below the gross line (Novy-Marx 2013 p. 5). The screener keeps
the business question in Quality and the price question in Valuation, which is the arrangement
Novy-Marx (2014) recommends combining (quality *and* value).

**Why the cash result might have faded.** Not established here. The sources offer only the fact
(Ball et al. 2016 Figure 1: t-values toward zero after about 2004, for OP, CbOP and accruals alike),
not a cause. This session's own conjectures, untested and not evidence: publication and arbitrage of
the accrual anomaly; the post-2000 rise of expensed intangible investment, which moves cost into
SG&A for accrual and cash measures alike. They are reasons not to read the recent window as proof of
a permanent change either.

---

## 8. Decision

### 8.1 No weight or composition change

Applying the reading rules (`plan/factor-lab.md`, written before this question was researched):

- **Moving weight from `roic` to `gross_profit_assets`** (the literature's direction: gross profit
  subsumes ROIC, Novy-Marx 2014 Table 3; Rna does not replicate). The large-company data does not
  point the same way - among mega- and large caps the two are each other's equals in both windows
  (section 5) - so by the rule "a change needs the lab and the literature or practice pointing the
  same way" the weights stay. Expected effect of a 3-point step would anyway be small: the two
  correlate +0.63 within sector.
- **Replacing an accrual form with a cash form** (operating cash flow over assets is already fetched;
  Ball et al.'s cash-based OP would need working-capital lines the fetch does not keep). The
  literature (Ball 2016; HXZ's Cop and Cla) and the 1972-2020 large-company data agree; the most
  recent twenty years among mega-caps do not, and Ball et al.'s own figure shows the same fade.
  Practice is split (AQR yes; Dimensional reportedly no - not read). **Not today.** A composition
  change at 22 or 29 points on evidence whose large-company half has been flat for twenty years is
  the kind of change the 3-point rule exists to prevent.
- **Dropping `roic`** for its weak direct evidence: refused. Among large companies it carries the
  profitability premium as well as any form tested (section 5), it is the form students are taught,
  and Quality would lose the one metric that answers "does this business earn more than its
  capital?". Explainability is part of the brief.

No `METHODOLOGY_CHANGELOG.md` entry: nothing that scores a stock moves.

### 8.2 One sentence on the methodology page overstates ROIC - proposal

`run_screener.py` line 909 (the Quality category's Rationale, generated into the Methodology dialog
and `SCREENER_OVERVIEW.md`):

> ROIC measures profitability, the part of quality with the strongest published evidence
> (Novy-Marx 2013; Hsu, Kalesnik & Kose 2019); ...

Both citations are true of *profitability*. Read as a reader will read it, the sentence lends ROIC
the evidence of a different measure: Novy-Marx (2013) is about gross profit, and Novy-Marx's own
head-to-head (2014, Table 3) finds gross profit subsumes ROIC. The 12-07 session wrote it to replace
"the single best measure", which was worse; this note has the reading it lacked. Suggested wording
(no longer, same claims checkable against sections 3-4):

> Profitability is the part of quality with the strongest published evidence (Novy-Marx 2013; Hsu,
> Kalesnik & Kose 2019), and is measured two ways: gross profit over assets, the form that evidence
> is for, and ROIC, the return a business earns on the capital put into it; a bank's invested capital
> is mostly deposits, so ROE and ROA replace it there.

Wording only - no weight, metric or rule moves, so no changelog entry. No test asserts the current
sentence (grepped `tests/` and `claims.py`); `tests/test_large_company_evidence.py` guards the
12-07 wording and should gain the old sentence's "ROIC measures profitability, the part of quality
with the strongest" as a phrase that must not return, in the commit that changes it. The generator
is production code, so this Monday does not build it.

**Proposal status: ACCEPTED and BUILT 2026-12-21 (13:00 session), reworded** - see section 8.2.1.

#### 8.2.1 Second reader's decision (2026-12-21, 13:00 session)

Accepted: the defect is real. Novy-Marx (2013) is *The other side of value: the gross profitability
premium* - its sorts are on gross profit over assets, so the old sentence put a gross-profit result
behind ROIC.

**Re-checked in the PDF, and it changes the wording and section 4.** Hsu, Kalesnik & Kose (2019)
(`data/papers/ra-what-is-quality-faj-2019.pdf`, read this session):

- Table 3 (p. 50) lists **seven profitability definitions they test, ROIC among them** (operating
  profitability, gross profitability, ROE, ROA, ROIC, cash flow profitability, gross margins). Their
  verdict, "Robust" (Table 5, p. 54), is for the category; per-variable results are in an online
  supplement (Table S1) **not obtained**. US profitability measures: 43% significant on raw return,
  100% on four-factor alpha (Table 4, p. 52) - "robust benefits, but mainly on a risk-adjusted basis"
  (p. 54).
- Table 1 (p. 45): **one of the six provider quality indexes they survey ("Index 4", unnamed) defines
  profitability as ROIC**, with accruals - and they call that pairing one of "the two ... most robust in
  this roster" (p. 54).

So the suggested wording above ("gross profit over assets, the form that evidence is for") would have
been wrong in its turn: one of the two cited papers does test ROIC. And section 4's "no quantitative
index or factor provider read here defines profitability on invested capital" is **corrected**: at least
one provider quality index does (anonymised; which provider not established). Section 7's "absent from
every factor provider" row reads accordingly. Neither correction touches section 8.1 - both, if anything,
support keeping `roic`.

**Built** (`run_screener.py`, the Quality Rationale; overview and page regenerated):

> Profitability, measured here by gross profit over assets and ROIC, has the strongest published
> evidence in quality (Novy-Marx 2013, on gross profit; Hsu, Kalesnik & Kose 2019); a bank's invested
> capital is mostly deposits, so ROE and ROA replace it there.

The evidence is stated for profitability, both measures are named, and Novy-Marx's measure is named.
Shorter than the suggestion because the Quality section is under a word budget
(`tests/test_overview_reading_order.py`, 1,065): 1,051 -> 1,059 words. Guard:
`tests/test_large_company_evidence.py::test_quality_does_not_lend_roic_gross_profits_evidence`. No
changelog entry: no weight, metric or rule moved.

### 8.3 Not registered in the research engine

A Monday note that ends in a testable claim registers one experiment. This one's central claim -
that a cash form carries information the accrual forms lack - cannot be tested there: the engine
reweights metrics the cached months already carry (`v2_experiments.apply_transform`), and no cash
profitability metric is among them. The claim it *could* test, that `roic` and `gross_profit_assets`
are redundant (a "drop one" experiment), is already measured on 49 years of large-company portfolios
in section 5, and its 2012-2026 window falls inside the stretch where every form is equal - an
engine result would be a *Backtest observation* restating it. Registering it would also stale all 34
ledger rows (registry.yaml is a `RESULT_PATHS` file) for a result the note can predict. Not
registered; a session that builds a cash metric into `compute_metrics` should register the swap
then.

### 8.4 What reopens it

- **The cash form** reopens on any of: Fama & French (2018) *Choosing factors* read in full (the one
  major paper on cash against accrual profitability this session could not obtain); a published
  large-company test of cash-based profitability after 2000; or JKP's files extended past 2020 with
  cash-based OP's mega-cap alpha over the ROIC analogue and gross profit at t > 2 over the trailing
  twenty years. If it reopens and a cash form is chosen, read `net_debt_to_ebitda`'s 20 points again
  (12-07 note's trip-wire, section 6 here).
- **ROIC against gross profit** reopens on a large-company study (not all-stock) in which one spans
  the other.

---

## 9. Sources

Read (PDF text, page numbers as printed in the version named):
- Ball, Gerakos, Linnainmaa & Nikolaev (2015), *JFE* 117(2), 225-248, doi:10.1016/j.jfineco.2015.02.004 - read as Chicago Booth WP 14-10 (May 2014), https://www.ivey.uwo.ca/media/3775544/linnainmaa.pdf; Tables 3, 6, 8 and p. 16 checked.
- Ball, Gerakos, Linnainmaa & Nikolaev (2016), *JFE* 121(1), 28-45, doi:10.1016/j.jfineco.2016.03.002 - read as WP April 2015, https://www.ivey.uwo.ca/media/3775325/gerakos.pdf; Table 2A checked.
- Novy-Marx (2013), *JFE* 108(1), 1-28, doi:10.1016/j.jfineco.2013.01.003 - author's June 2012 version, https://www.johnhcochrane.com/s/Novy_marx_OSoV.pdf; the largest-quintile figure checked.
- Novy-Marx (2014), *Quality Investing*, WP, https://mysimon.rochester.edu/novy-marx/research/QDoVI.pdf; Tables 3, 4A and pp. 10, 30 checked.
- Fama & French (2015), *JFE* 116(1), 1-22, doi:10.1016/j.jfineco.2014.10.010 - SSRN 2287202 November 2013 draft, https://www.johnhcochrane.com/s/FF_Five_Factor.pdf; figures via sub-agent, not re-checked.
- Hou, Xue & Zhang (2020), *RFS* 33(5), 2019-2133, doi:10.1093/rfs/hhy131 - NBER WP June 2017; Table 5 Panel D checked.
- Asness, Frazzini & Pedersen (2019), *Review of Accounting Studies* 24, 34-112, doi:10.1007/s11142-018-9470-2; profitability definition (p. 11) checked.
- MSCI (2025), *Quality Indexes Methodology* - as in the 2026-12-16 synthesis.

Not read (marked where used): Fama & French (2018), *JFE* 128(2), 234-252, doi:10.1016/j.jfineco.2018.02.012; Soliman (2008), *The Accounting Review* 83(3), 823-853, doi:10.2308/accr.2008.83.3.823; Gray & Carlisle (2012), *Quantitative Value*; Koller, Goedhart & Wessels, *Valuation*; S&P Quality methodology; Dimensional's cash-profitability article. Read only through a sub-agent's text extractor, not checked: MSCI FaCS (Barra GEMLT descriptors), FTSE Russell ground rules v8.8.

Data: Jensen, Kelly & Pedersen (2023), "Is there a replication crisis in finance?", *Journal of Finance* 78(5), 2465-2518, doi:10.1111/jofi.13249; factor files from https://jkpfactors.com/, CC BY-NC 4.0, in `data/lab/jkp/` (gitignored).

Downloaded PDFs stayed outside the repository (this session's tool-results folder), read with `python -I`.
