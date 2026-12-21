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
4. **ROIC's own published evidence is thin; its practice is valuation, not screening.** (Section 4.)
5. **Decision: no weight or composition change today.** The full-sample evidence and the literature
   point to a cash-based form; the most recent twenty years among large companies do not; and a
   change needs the lab and the literature pointing the same way. What the note *does* conclude is
   in section 8: one wording point the page gets wrong about ROIC, and the condition under which the
   form question reopens. **No proposal is left open.**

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

[SECTION 3-4 PENDING]
