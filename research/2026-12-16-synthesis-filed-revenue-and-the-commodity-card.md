# Synthesis, 2026-12-16: filed revenue read against the other categories, and the commodity card it made false

**Session:** 06:00 scheduled, Wednesday (synthesis). **Subject:** every change to the methodology since
the last full synthesis (2026-11-25), read back through `METHODOLOGY_CHANGELOG.md`:

| Date | Change | Touches the score? |
|---|---|---|
| 2026-11-26 | The options panel publishes our own implied volatilities | No - context only (settled row "ctx") |
| 2026-12-10 | **Revenue read from the companies' SEC filings when Yahoo serves none** (`filed_revenue.wire`) | **Yes** - the inputs of `revenue_growth`, `revenue_cagr_3yr`, `ev_sales`, `beneish_m_score` |
| 2026-12-14 | Commodity links; "Its Valuation score reads its latest year's revenue, earnings and cash flow" on the card of a company that sells one (`research/2026-12-14-commodity-exposure-in-a-sector-relative-score.md`) | No - display |
| 2026-12-15 | Total assets, equity and operating cash flow against the filings became a publish gate | No - a gate |

The 2026-12-09 synthesis session read the filed-revenue **proposal** before it was built (what it
would do to each category, on a throwaway run). This session reads it **as it has published**: seven
pages, 2026-12-10 to 2026-12-16, every one on filed revenue (Yahoo still serves none). And it reads it
against the one other change of the fortnight that speaks about the same numbers - the commodity card.

Measurements: `research/measurements/2026-12-16-*.py`, each read-only against the published payload
(all shards folded, `check_run_health.load_payload` / `fold_shards`).

## 1. Who the switch scores without revenue

The reader (`filed_revenue.revenue_fields`) reads six fixed revenue concepts from the facts cache. On
today's page, **5 non-financial stocks have none of the four weighted revenue metrics** - APA, CPT
(guarded), DTE, VMRK, XEL - and LHX and XOM lack the twelve-month figure, so EV/sales and 3-year growth
are empty while quarterly growth is not (`2026-12-16-scored-without-revenue.py`). The reason, read in
the cache: APA's last tagged revenue in those six concepts ends 2021-06-30, DTE's 2018-03-31, XEL's
2019-09-30 - each company moved its revenue to a concept the reader does not read, while its net income
and cash flow kept flowing. The 2026-12-11 session refused to widen the tag list after seeing which
stocks fail (the near-miss rule) and made the page say why the rows are empty. That stands.

Financials lacking EV/sales and Beneish are a different case and not the switch's doing: the bank
profile weights neither, and the payment and exchange companies (V, MA, CBOE, MCO, SPGI, ...) carry
no Beneish because its inputs (cost of goods, gross margin) do not exist for them - a structural
absence, like a category switched off for everyone.

**The one that matters is APA - #1 on the page since 2026-12-15.** On the last four Yahoo pages it
ranked 2-4 with EV/sales 2.06-2.14; on every filed page it has none
(`2026-12-16-apa-rank-across-the-switch.py`):

| Page | Revenue | Rank | Valuation | Growth | Quality |
|---|---|---|---|---|---|
| 2026-12-07 | Yahoo | 4 | 85 | 37 | 80 |
| 2026-12-10 | filings | 2 | 86 | 29 | 79 |
| 2026-12-16 | filings | **1** | **92** | 29 | 79 |

Across the switch (12-07 against 12-16), the five stocks left without revenue moved more than everyone
else in every category revenue feeds - median |move| Growth 8.1 against 0.8, Quality 4.1 against 0.1,
Valuation 2.6 against 1.2 (`2026-12-16-category-moves-across-the-switch.py`). DTE's Growth went +16 and
VMRK's -33. None of this is a defect in the switch: it is the within-category share rule doing what it
says, on five stocks. So the question for a synthesis is whether that rule is right for these metrics.

## 2. The within-category share rule, tested where the switch leans on it

**The rule.** A metric a stock has no figure for has its weight shared across that stock's other
metrics in the category. The 2026-11-19 note (`research/2026-11-19-missing-category-at-neutral.md`
section 3) kept it on one premise: *"The metrics inside a category are built to measure the same thing
(the valuation ratios correlate +0.50 to +0.67), so the stock's other metrics are informative about a
missing one."* It left the practice unsourced: *"MSCI's factor-index methodologies were searched and
the snippets did not show their missing-descriptor rule."*

**The premise, measured for the four revenue metrics** (`2026-12-16-within-category-premise.py`;
Spearman of the metric's sector percentile with the weighted average of its category's other metrics -
the very number the rule substitutes for it - over 421 non-financial stocks today):

| Metric | Category, weight in it | Against the rest of the category | Premise |
|---|---|---|---|
| `ev_sales` | Valuation, 10 | **+0.57** (EV/EBITDA +0.66) | holds - inside the valuation ratios' own +0.42..+0.69 |
| `revenue_growth` | Growth, 25 | **+0.50** (forward EPS growth +0.47) | holds, moderately |
| `revenue_cagr_3yr` | Growth, 15 | **+0.29** | weak |
| `beneish_m_score` | Quality, 8 | **-0.05** (accruals +0.47, everything else -0.12..+0.01) | **does not hold** |

**Practice, now sourced** (both read in the PDF this session, with `pypdf`):

- **Barra USE4** - Menchero, Orr & Wang, *The Barra US Equity Model (USE4) Methodology Notes*, MSCI,
  August 2011, p. 9: *"the data-replacement algorithm is applied at the factor level as opposed to the
  descriptor level. In other words, if a stock has data for some descriptors within a style factor, but
  not others, then the non-missing data will be used to compute the factor exposures."* Only when every
  descriptor is missing is an exposure imputed (by regression on other factors). That is this
  screener's rule, both halves: share within a category; a whole category missing is filled
  (here at 50, row 0.8m).
- **MSCI Quality Indexes Methodology**, May 2025, Appendix II, p. 10: if ROE or debt-to-equity is
  missing, *"Composite Quality Z Score is not calculated and the security will not be part of the MSCI
  Quality Index"*; if *"Earnings Variability is missing, but other two variables are available,
  Composite Quality Z Score is calculated using ROE & Debt to Equity Z Scores."* (The 2025 change log,
  p. 18, made ROE and D/E mandatory; the June 2017 version averaged what was there.) So MSCI shares a
  missing *secondary* variable's weight and refuses to score without a *core* one. This screener's
  counterpart of the second half is the coverage filter (under 60% of weighted metrics, not ranked)
  and the coverage discount.

**Beneish, where the premise fails.** Its percentile is unrelated to the rest of Quality except
accruals - the overlap the 2026-10-12 metric audit measured (0.49) and deliberately kept; not
rediscovered here. By the 2026-11-19 note's own reasoning, an uninformative neighbourhood argues for
the cross-sectional mean (50), not the stock's own average. **The bound** of switching rules
(`2026-12-16-beneish-missing-bound.py`): 40 ranked stocks have Beneish weighted in their profile and
no Beneish figure; filling it at 50 would move their composites by at most **0.77 points** (VMRK, #495),
0.51 for APA, pulling each toward the middle. Against that, a second within-category rule ("shared,
except for Beneish, which counts at 50") is one more thing a student has to hold, for under a point,
where the vendor practice above shares a missing secondary variable whatever its correlation (MSCI
does exactly that with earnings variability).

**Decision: the share rule stays, for all four metrics. No methodology change.** The premise holds
where the weight is (EV/sales and revenue growth: 35 of the 58 weight-points the revenue metrics
carry inside their categories); it is weak or absent for the two smallest (3-year CAGR 15, Beneish 8);
and the practice now on record shares a secondary variable regardless. **Reopen** only if a stock
missing Beneish (where its profile weights it) sits within 0.77 composite points of the top-25 cut,
or if non-financial stocks without Beneish exceed 25 (today: 10 - APA, CPT, DTE, ELV, HUM, LHX, VMRK,
XEL, XOM, AMZN).

## 3. What the switch did to the commodity card - a false sentence, fixed

The 2026-12-14 note (section 8) put one sentence on the card of a company that sells a commodity:
*"Its Valuation score reads its latest year's revenue, earnings and cash flow, so a strong year for
what it sells can raise that score."* Its claim (`context.sells_valuation`) is checked against the
**profile**: every weighted generic Valuation metric is a trailing flow. It was false from the day it
shipped, because the switch had been on since 12-10. **For APA and XOM, two of the 32 companies the sentence is printed for, the Valuation score read
no revenue at all** - their EV/sales is empty, and its weight went to FCF yield, EV/EBITDA and earnings
yield (`2026-12-16-sells-valuation-affected.py`). The check tested the plumbing (the profile) rather
than the assertion (this stock's score) - the failure the 0.11 constraint names.

It also matters more than a wording slip. Damodaran's point, which the 12-14 note relies on
(*Investment Valuation*, 3rd ed., 2012, ch. 22, read there), is that a producer's **margins** peak with
the commodity, so trailing earnings and cash flow flatter it at a peak. EV/sales is the one Valuation
metric whose numerator does not carry the margin. On filed revenue the #1 stock lost exactly that input,
and its Valuation rose 85 -> 92 on the shares the other three took. The card was telling the reader
the score still had it.

**Fixed (display only):** `industry_view.valuation_flows` reads each stock's own Valuation
percentiles and publishes `ctx.vf` - the flows its score read, when fewer than all three; the card names
only those ("reads its latest year's earnings and cash flow" for APA and XOM; nothing when none). The
claim is widened and checked by behaviour (`tests/test_industry_view_page.py`, two new tests, one with a
positive control). Seen on the rehearsed page at 1440px: APA's card reads "earnings and cash flow", CVX's
still "revenue, earnings and cash flow". Score untouched.

## 4. What it implies for each category

- **Valuation (22).** Revenue enters through EV/sales only (10 of 100). Premise holds (+0.57). The
  open point is the commodity one above, now disclosed per stock. Normalising a producer's inputs stays
  refused (12-14 note, option A).
- **Quality (22).** Beneish (8) - premise fails, bound 0.77, kept (section 2). Piotroski's
  gross-margin and asset-turnover signals also read revenue; the F-score is a count of signals each
  stock does or does not pass, and its handling of a missing signal was not examined today - a Next.
- **Growth (13).** Revenue is 40 of Growth's 100. A stock missing both revenue metrics is scored on
  forward EPS growth (45) and sustainable growth (15) alone, so **its Growth becomes three-quarters an
  analyst forecast** - DTE +16, VMRK -33 across the switch. Within the rule and within practice, and five
  stocks; but it is the category where the share rule moves a stock most, and the one to watch if the
  outage lasts and the reader's gaps are not closed.
- **Momentum, Risk, Revisions, Size, Investment.** No revenue input; untouched by the switch. (The
  median Momentum move of the five stocks, 9.0 against 4.3, is six sessions of prices, not revenue.)

**What the screener is betting on, after the fortnight:** nothing new by design. The one unintended
bet is the one this session found - that a commodity producer's trailing profits are a fair measure of
its value - and it was strengthened for the #1 stock by a data gap, not a decision. The page now says
so stock by stock; the score does not change on a synthesis day without a note behind it.

## 5. Not decided here (for a Monday)

- **The reader's concepts.** APA, DTE and XEL stopped using the six concepts years ago. Which concept
  they file revenue under, and whether a rule written *before* looking at which stocks it rescues would
  add it, is a research question - not a tag added to rescue a named stock (the 2026-12-11 refusal).
  It matters only while Yahoo serves no revenue; the switch-back bound is in the 2026-12-10 entry.
- **Piotroski's missing signals** under the switch (section 4).

## Sources

- Menchero, J., Orr, D. J. & Wang, J. (2011). *The Barra US Equity Model (USE4): Methodology Notes.*
  MSCI, August 2011, p. 9. https://www.top1000funds.com/wp-content/uploads/2011/09/USE4_Methodology_Notes_August_2011.pdf (read, PDF).
- MSCI (2025). *MSCI Quality Indexes Methodology*, May 2025, section 2.3 (p. 5), Appendix II (p. 10),
  change log (p. 18). https://www.msci.com/indexes/documents/methodology/2_MSCI_Quality_Indexes_Methodology_20250520.pdf (read, PDF).
  The June 2017 version (https://www.msci.com/eqb/methodology/meth_docs/MSCI_Quality_Indexes_Meth_June2017.pdf)
  was downloaded and its section 3 read (p. 5); its Appendix II was not reached by the text search.
- Damodaran, A. (2012). *Investment Valuation*, 3rd ed., Wiley, ch. 22 - as read and quoted in
  `research/2026-12-14-commodity-exposure-in-a-sector-relative-score.md`; not re-read today.
- Search-snippet leads not used as evidence (**not read**): MSCI Select Value Momentum Blend (2019) and
  Value Exposure Select (2018) replacing a missing sector-relative z-score with zero; MSCI EM Factor
  Select (2023) setting a missing score at -3.
