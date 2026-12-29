> **v5 background copy.** Research input for the v5 spec, copied into `research/` as background only; where it and the spec files differ, the spec files win. Paths such as `/tmp/v4/build/` and `/tmp/v5/` refer to the research workspace; in this folder, v4's files are the spec files beside `research/`, and `/tmp/v5/mockup.html` is `VIEW-MOCKUP.html`.

# Code-computable signals from free SEC data for the second opinion

Written 2026-12-17 for the v5 planning round. Research and recommendations only. Nothing here changes the repo or `/tmp/v4/build/`.

**How to read this.** Each signal gets:
- **Evidence:** effect sizes, and whether the effect survives after publication and among large companies.
- **Compute:** the free SEC endpoints, tags and parsing.
- **Cost:** SEC requests and CPU time. None of these signals needs a model call.
- **Overlap:** what the quant composite (`config.yaml`) or the v4 spec already sees.
- **Verdict:** one of:
  - **judge fact:** a code-written line in the evidence pack that the advocates and judge can quote;
  - **flag:** a code-written line on the card, outside the pack and not scored;
  - **baseline:** an input to a pre-registered, non-model score that the debate must beat;
  - **skip.**

Figures marked *(unrefereed)* come from GitHub replications or vendor pages, not journals. Anything I could not verify is marked **unverified**.

**The main point.** Twenty-five names is far too few to show the predictive power of any of these signals, and most of the published effects are weaker in S&P 500-sized companies or have faded since publication. So they earn their place in two ways:
1. **As hard, quotable facts.** They give the judge a fixed, code-checked answer to "what changed", so it relies less on its own reading.
2. **As a free, zero-call baseline (`Q_code`).** It can be scored on all of Test 1's ~1,000 10-Qs. Without it, a positive incremental IC from the debate could simply be rediscovering text change and flags that a regex finds for free.

---

## 0. What already exists (repo read-only, and v4 spec)

| Item | Where | Status |
|---|---|---|
| Piotroski F-score | `factor_engine.py` ~2545-2600; `config.yaml` quality weight 16 (about 3.5% of the composite, halved when valuation is low under `piotroski_conditional`) | **In the composite.** Built from Yahoo statements. The lab note `research/2026-10-20-lab-osap.md` finds the value-weighted high-minus-low spread at +7.5%/yr (t 1.38) for 1997-2024 and +6.9% (t 1.03) since 2007, on OSAP's construction. |
| Accruals, (NI − OCF)/TA | `factor_engine.py:2603`; quality weight 5 | **In the composite.** |
| Beneish M-score | `factor_engine.py:843-990`; quality weight 8; non-banks only | **In the composite.** |
| Asset growth (CMA) | factor `investment` 5 | **In the composite.** |
| Net debt/EBITDA, GP/A, ROIC | quality | **In the composite.** Distress-type information is also in volatility, drawdown and momentum. |
| Insider Form 4 parse | `insider_activity.py`: `parse_form4` reads `aff10b5One` (the Rule 10b5-1 checkbox), `summarise_rows` has `sell_planned_n` and `cluster` (3 or more buyers), cache `KEEP_DAYS = 400` | **Context only, not scored** (`plan/context-layer.md`). |
| Item 1A paragraph change marks | v4 BUILD-SPEC 4.4: `difflib` ratio per paragraph vs the prior 10-K; new and changed paragraphs go first in the pack | **In v4**, but as an ordering device only. It produces no summary number and no 10-Q comparison. |
| 8-K and form flags | v4 BUILD-SPEC 10.1: 4.02, NT 10-K/Q, going concern, material weakness (hard); 4.01, 5.02, 1.05, 3.01, CORRESP/UPLOAD (info) | **In v4.** |
| Insider line | v4 BUILD-SPEC 10.3: P/S, 90 days, at least $25k, whole shares, no 10% holders; routine vs opportunistic "deferred" (cache keeps only 400 days) | **In v4.** One error, covered in §6: the plan checkbox **is** already parsed. |
| Computed facts (revenue, OI, NI, OCF, capex, FCF, cash, debt, dividends, diluted shares) | v4 BUILD-SPEC 4.5, from `data/sec/pit/facts.parquet` (`sec_fundamentals.FACT_CONCEPTS`) | **In v4.** |
| Text similarity, Loughran-McDonald (LM) word lists, readability | — | **Nowhere in the repo.** A grep for `loughran`, `lazy prices` and `cosine` finds only unrelated uses. |

**Rule this implies.** Anything already in the composite (F-score, accruals, M-score, asset growth, leverage) should not go to the judge as a scored fact. The published rank already prices it, and a judge that leans on it counts it twice inside a ±5-place reorder of names the composite already ranked highly on it. The judge's incremental value has to come from what the composite cannot see: text, events and insider behaviour.

---

## 1. Filing text change ("Lazy Prices")

**Evidence**
- **Cohen, Malloy & Nguyen (2020, *JF* 75(3); NBER w25084), 10-K/10-Q 1995-2014.**
  - Similarity is measured against the prior year's same-type filing; for a 10-Q, the same quarter a year earlier, to remove seasonality.
  - Firms that change their filings least beat those that change them most. Value-weighted Q5−Q1 five-factor alphas run 34-51 bp/month (cosine 0.34, t 2.53; Jaccard 0.46, t 3.44; simple 0.51, t 3.14). Value-weighted results exceed equal-weighted, so the effect is not a small-cap artefact.
  - Risk Factors (Item 1A) is the strongest section: the abstract's "up to 188 bp/month". The paper calls its section-level results suggestive.
  - There is no announcement-window reaction. Returns accrue over 6-18 months with no reversal.
  - 86% of changes are negative in tone.
  - Low similarity predicts lower operating income, net income and sales two quarters ahead (Table X), and more bankruptcies (appendix, suggestive).
  - Source: https://www.nber.org/papers/w25084.pdf
- **Large caps after publication.** The two tests I found are both *(unrefereed)* GitHub replications, both on current S&P 500/100 members (so survivorship-biased):
  - Current S&P 500, 2006-2026, 9,035 10-K pairs. Whole-document change: **−10 bp/month (t −1.19)**, no effect. Item 1A cosine: **+21 bp/month (t 2.08)**, six-factor alpha +15 bp (p 0.08); **+31 bp (t 2.11) after 2015**. Jaccard and edit-distance versions show nothing, and MD&A change has the wrong sign. https://github.com/Shardul-Pandit/Lazy-Prices
  - S&P 100, 2009-2026. Long-short FF5+momentum alpha −0.93%/yr (t −0.49), deflated Sharpe 0.13 across 54 variants. https://github.com/iqueipopg/lazy-prices
  - These tests are annual-10-K only and equal-weighted. Neither tests the 10-Q same-quarter comparison that Test 1 would use.
- **10-Q risk-factor updates: Filzen (2015, *Accounting Horizons* 29(4)).** 10-Qs that update Part II Item 1A have significantly lower filing-window returns, lower future unexpected earnings, and more extreme negative earnings shocks later. That is partial drift. https://scholarworks.boisestate.edu/account_facpubs/37
  - Base rate: 22% of 427 S&P 500 firms updated in their first 10-Q after April 2, 2025, a tariff-heavy quarter (Deloitte and USC, via the Harvard Law School Forum on Corporate Governance): https://corpgov.law.harvard.edu/2026/02/12/limited-risk-disclosure-updates-despite-political-and-economic-volatility/
- **Risk disclosures and risk.**
  - Kravet & Muslu (2013, *RAS* 18(4)): year-on-year increases in risk disclosure go with higher later volatility, volume and analyst dispersion. https://ideas.repec.org/a/spr/reaccs/v18y2013i4d10.1007_s11142-013-9228-9.html
  - Lyle, Riedl & Siano: additions and removals of individual risk factors (not word counts) lower the variance risk premium, more so in large firms (2006-2019). https://sites.duke.edu/thefinregblog/2022/06/14/changes-in-risk-factor-disclosures-and-the-variance-risk-premium/
- **Reading.** In large caps the robust content is that a filing changed, especially its risk factors, which tells you about risk and future fundamentals. Evidence for direction-of-return in S&P 500 names after publication is weak, at best a marginal Item 1A effect.

**How to compute (free, code only)**
- **Documents:** the primary document of the current and comparison filing (`Archives/edgar/data/{cik}/{acc}/…`), found through `data.sec.gov/submissions/CIK##########.json`. v4 already fetches both 10-Ks for Item 1A marking. Add the 10-Q for the same fiscal quarter a year earlier.
- **Cleaning:** reuse v4 `extract.html_to_text`, which already drops tables and inline XBRL. Lower-case, tokenise on `[a-z]+`, drop LM-style stopwords or none.
- **Measures (numpy only; nothing new to install):**
  - `cos_tf`: cosine of term-frequency vectors (`collections.Counter`).
  - `jaccard`: Jaccard of word sets.
  - Both for the whole document, Item 1A, and MD&A.
- **Item 1A structure.** Risk factors in large-cap filings are almost always introduced by a bold or italic heading sentence.
  - Extract headings from `<b>`, `<strong>`, `<i>`, `<em>` or `font-weight:bold`/`700` spans inside the Item 1A span, before tables are dropped.
  - Match current headings to prior ones by `difflib` ratio of at least 0.80.
  - Output `rf_added`, `rf_removed`, `rf_total`.
  - Fallback: if fewer than 5 headings parse, use v4's paragraph marks (`new` count).
- **10-Q update flag.** Part II Item 1A text is (a) under 1,500 characters and matches `no material changes|have not been any material changes|no material change` → `rf_10q_updated = False`; (b) otherwise `True`.
- **Reference distribution.** A similarity number means nothing to a reader without a base rate. Test 1 already fetches ~1,000 S&P 500 10-Qs from Jul-Nov 2026; their `cos_tf` against the same quarter a year earlier gives a percentile table (`data/second_opinion/ref/sim10q_2026H2.json`). For 10-Ks, build the reference from whatever the top-25 history plus the evaluation track accumulates, or state "no base rate yet".

**Cost.** One extra 10-Q per name per quarter (~0.5-3 MB HTML), cached forever. Test 1 adds about 1,000 fetches once, roughly 3-5 minutes of request time at ≤8 req/s and 1-2 GB on disk. CPU is under a second per pair. **Model calls: 0.**

**Overlap.** None with the composite. With v4, the paragraph marks become structured counts.

**Verdict: adopt as judge fact plus baseline component.**
- The pack's computed-facts source gains one descriptive line, for example: `Risk factors, 10-K filed 2026-02-14 vs prior 10-K: 3 headed risk factors added, 1 removed (of 41). Whole-filing word similarity to the prior 10-K: 0.93 (S&P 500 10-Q reference median 0.95).`
- The prompts must not call this predictive. It tells the judge where to look; the quoted text still carries the argument.
- `rf_added`, `1 − cos_tf_10q` and `rf_10q_updated` go into `Q_code` (§10).

---

## 2. Loughran-McDonald tone, uncertainty and litigious lists

**Evidence: Loughran & McDonald (2011, *JF*), 50,115 10-Ks, 1994-2008.**
- The LM negative list ("Fin-Neg") predicts the 4-day filing-window excess return (proportional coefficient −19.5, t −2.64). That is about −0.11 percentage points per standard deviation, with R² around 2.5%.
- Uncertainty (−42.0, t −4.13) and modal words are also significant in the window. Litigious words are not.
- All lists predict higher post-filing volatility (Fin-Neg t 12.6), and Fin-Neg goes with material weakness.
- **A long-short strategy on prior-year negative-word share earns no significant alpha.** The authors say the measures do not warrant active trading.
- https://www.uts.edu.au/globalassets/sites/default/files/adg_cons2015_loughran-mcdonald-je-2011.pdf

**Where it does help.** The tone of the **changed** text is what drives the Lazy Prices effect (CMN Table V: low similarity goes with negative, uncertain and litigious changes). An LM count over *added* Item 1A or MD&A sentences is a cheap and transparent description of "what kind of change".

**Licence (read 2026-12-17 on the SRAF page).** "The dictionary/sentiment lists are free for use in academic research. For commercial licenses, please contact us" (contact on the page). Current version updated March 2026, covering 1993-2025. https://sraf.nd.edu/loughranmcdonald-master-dictionary/
- A personal, non-commercial public site is neither clearly "academic research" nor clearly commercial.
- The owner's App Store idea would be commercial.
- **Owner decision:**
  - **Default:** do not ship the LM lists in the repo or publish LM-derived lines.
  - **Allowed under the default:** use them only privately in the Test 1 baseline (an evaluation statistic) if the owner reads the terms as allowing that.
  - **Otherwise:** ask the authors for a licence, or skip.

**Compute.** Download the master dictionary CSV once (owner action). Count tokens on the added sentences (sentences in the current section with no prior match at ratio ≥ 0.6) per 1,000 words: `neg`, `unc`, `lit`. **Cost:** negligible, 0 calls.

**Overlap.** None.

**Verdict: baseline only, licence permitting; otherwise skip.** It is not shown on the page and not a judge fact. A word-share line invites the judge to over-read a number the paper says does not support trading.

**Readability.**
- The Fog index is a poor measure for 10-Ks.
- File size of the complete submission is a better proxy. Larger files go with higher post-filing volatility, larger absolute surprise and more analyst dispersion: uncertainty, not direction (Loughran & McDonald 2014, *JF*). https://corpgov.law.harvard.edu/2014/06/24/measuring-readability-in-financial-disclosures/
- MD&A length change is subsumed by the similarity measures in §1.
- **Verdict: skip.** It carries no directional information, and the volatility it predicts is already in the composite's risk category.

---

## 3. Accruals, Piotroski F, Beneish M, Altman Z, accrual quality

**Evidence**
- **Accruals (Sloan 1996).** Green, Hand & Soliman (2011, *Management Science* 57(5)): hedge returns "have decayed ... to the point that they are, on average, no longer reliably positive", partly because hedge-fund capital chased them. https://ideas.repec.org/a/inm/ormnsc/v57y2011i5p797-816.html
- **Beneish M-score (Beneish, Lee & Nichols 2013, *FAJ*), 1993-2010, coefficients fixed from 1982-1988.**
  - Extreme-decile hedge four-factor alpha about 0.97%/month.
  - Flagged firms underperform in every size, book-to-market, momentum, accrual and short-interest decile.
  - M-score dominates accruals in Fama-MacBeth tests (M t −2.58; accruals t −0.68).
  - 12 of 17 big frauds in 1998-2002 were flagged at the −1.78 cutoff.
  - https://bpb-us-w2.wpmucdn.com/sites.udel.edu/dist/a/855/files/2020/07/Earnings-Manipulation-and-Expected-Returns.pdf
- **Piotroski.** Repo lab (OSAP data): post-1997 value-weighted spread not distinguishable from zero. The original paper's spread was weakest in its largest third (0.152, t 1.88).
- **Distress (Altman Z and relatives).** Campbell, Hilscher & Szilagyi (2008): distressed stocks earned anomalously low returns after 1981, "particularly strong in smaller stocks". The model's own drivers (leverage, low profitability, volatility, past returns) are largely composite inputs here. https://www.nber.org/papers/w12362
- **Anomalies in general (McLean & Pontiff 2016).** Across 97 predictors, returns are 26% lower out of sample and 58% lower after publication. https://rpc.cfainstitute.org/research/cfa-digest/2016/06/does-academic-research-destroy-stock-return-predictability-digest-summary

**Computable from companyfacts?** Mostly yes; these tags are in `FACT_CONCEPTS` already:
- `Assets`, `AssetsCurrent`, `LiabilitiesCurrent`
- `NetIncomeLoss`, `NetCashProvidedByUsedInOperatingActivities`
- `LongTermDebt(Noncurrent)`, `DebtCurrent`/`LongTermDebtCurrent`
- `GrossProfit`, revenue tags, `CostOfRevenue`
- `AccountsReceivableNetCurrent`/`ReceivablesNetCurrent`, `PropertyPlantAndEquipmentNet`, `SellingGeneralAndAdministrativeExpense`
- `DepreciationDepletionAndAmortization`, and the share counts

Gaps:
- Altman needs `RetainedEarningsAccumulatedDeficit` and `Liabilities`, which are not in `FACT_CONCEPTS`.
- Sloan's balance-sheet accruals need `AccruedIncomeTaxesCurrent`/`TaxesPayableCurrent`, not cached.
- Banks and insurers file unclassified balance sheets (no `AssetsCurrent`), so the scores are undefined for them.
- The frames API aligns fiscal to calendar periods. The repo already rejected it for this (`sec_fundamentals.py:238`). Use companyfacts.
- These tag names are from the us-gaap taxonomy as the repo uses it. I did not make a live API call.

**Overlap.** Total, for F, accruals and M. Altman's information is largely in leverage, volatility and momentum.

**Verdict: skip all four** as judge facts, flags or baseline inputs. They double count the composite inside a reorder of composite leaders, and two of them have decayed. One narrow exception the owner may want: a **data cross-check** that recomputes M-score from SEC facts and records disagreement with the Yahoo-based value in the run log. That is an engine-quality task, not a second-opinion signal.

---

## 4. 8-K event items and late filings (v4 flags: evidence check and refinements)

| Event | Evidence found | Large-cap relevance | Verdict |
|---|---|---|---|
| **4.02 non-reliance** | Audit Analytics, 966 Big-R restatements 2005-2016: **no significant abnormal return in days 1-30**, small positive later windows, no negative drift after day 90 *(vendor blog)* (https://blog.auditanalytics.com/long-term-capital-market-consequences-of-financial-restatements/?amp=1). The price falls at announcement, before the flag could matter. | Rare in the S&P 500 | **Keep v4 hard flag** (risk fact, not predictor). |
| **NT 10-K / NT 10-Q** | Bartov & Konchitchki: prices fall at the NT filing and keep falling for months. 10-Q filers that file within the grace period lose a bit over 2% over five days; those that then miss it lose over 4%. 10-Q delays and accounting reasons draw the worst reaction (https://www.stern.nyu.edu/experience-stern/faculty-research/late-financial-filings-come-at-a-cost.md) | Rare, but strongly informative when it happens | **Keep v4 hard flag**, and add the NT form's Part IV reason text and `read_this=True` when it cites accounting or audit work. |
| **5.02 officer change** | Forced CFO resignations draw negative announcement CARs (Parker et al. 2023, *RPBFMP*: https://ideas.repec.org/a/wsi/rpbfmp/v26y2023i01ns0219091523500042.html). Incoming CFOs take larger impairments (a "big bath") and income-increasing accruals follow (Bugeja et al. 2024, Australian sample: https://opus.lib.uts.edu.au/bitstream/10453/181244/3/Asset%20impairments%20surrounding%20chief%20financial%20officer%20turnover.pdf). Sudden CFO loss hurts filing timeliness and accuracy (McVay & Rabier 2025, *TAR*, qualitative summary: https://foster.uw.edu/news/research-sarah-mcvay-cfo/) | 5.02 fires constantly in the S&P 500 (director elections, pay plans) | **Refine the v4 info flag.** Fire only when the 8-K text names a departing principal executive, principal financial or principal accounting officer, and set `read_this=True` when it says "effective immediately" or carries no successor. A bare 5.02 is noise. |
| **4.01 auditor change** | Not verified here. The v4 rule (`read_this` on disagreements or reportable events) is sensible. | Very rare in the S&P 500 | **Keep as is.** |
| **2.06 impairment** | Not separately researched. Impairment amounts are already in `FACT_CONCEPTS` (`GoodwillImpairmentLoss` and others). | Occasional | **Skip as a flag.** Optionally add an impairment line to computed facts when non-zero. |
| **Going concern** | — | Essentially never in the S&P 500 | **Keep v4 hard flag** (it costs nothing). |
| **CORRESP/UPLOAD** | Dechow, Lawrence & Ryans (*TAR*): insiders sell more before public release of **revenue-recognition** comment letters, and prices drift −1% to −5% over the next 50 days (https://www.london.edu/faculty-and-research/academic-research/s/sec-comment-letters-and-insider-sales). Every reporting company is reviewed at least once every three years, and letters are released no sooner than 20 business days after the review ends (https://www.sec.gov/files/divisions/corpfin/cffilingreview.htm). | Existence alone is near-universal noise. The topic is what matters. | **Refine the v4 info flag.** Fetch the UPLOAD letter's text, tag topics by regex (`revenue recognition|ASC 606`, `non-GAAP`, `segment`, `goodwill|impairment`, `going concern|liquidity`), and set `read_this=True` only for revenue recognition or non-GAAP. |

**New flag: reporting-timing slippage.**
- Johnson & So (2018, *JFQA* 53(6)): firms announcing earnings later than expected go on to report worse news. Equity prices ignore the scheduling signal until the announcement, while options price it. https://ideas.repec.org/a/cup/jfinqa/v53y2018i06p2431-2464_00.html
- **Compute (free):**
  - From the submissions JSON: `filing_lag = filingDate − reportDate` for each 10-Q and 10-K, compared with the same form's lag a year earlier.
  - From the 2.02 8-K dates: announcement day relative to the fiscal period end, compared with the same quarter a year earlier.
  - The repo's `stock_detail[t].earn.d` gives the scheduled next date, so `sched_shift = (earn.d − period_end) − (last year's 2.02 date − last year's period_end)`.
- **Flag (info):** `sched_shift ≥ 7` days, or `filing_lag` ≥ 10 days longer than a year ago. Cost: 0 extra requests (the submissions JSON is already fetched), 0 calls.
- **Caveats.** I did not verify Johnson & So's size splits. `earn.d` comes from Yahoo and can be an estimate (`earn.est`); only flag when `est` is false. **Verdict: adopt as flag plus baseline component.**

---

## 5. Insider trading: opportunistic vs routine, clusters

**Evidence**
- **Cohen, Malloy & Pomorski (2012, *JF*; NBER w16454), insider data 1986-2007.**
  - Definition: a *routine* insider traded in the same calendar month in each of the 3 preceding years. Everyone else with history is *opportunistic*.
  - Value-weighted opportunistic buy-minus-sell spread: **82 bp/month (t 2.15)**. Routine: −20 bp (t −0.57).
  - **Top half of firms by market cap** (pooled regressions): opportunistic buys +0.55 (t 2.31), opportunistic sells **−0.55 (t −3.44)**. Routine trades are insignificant.
  - More than half the gap comes from sells, and opportunistic trades predict later news and forecast revisions.
  - "Top half by market cap" of CRSP is much broader than the S&P 500.
  - https://www.nber.org/papers/w16454.pdf
- **Lakonishok & Lee (2001) and the repo's own note** (`research/2026-10-09-insider-purchases.md`): the information is in purchases, and it is weak in large firms (a 5% large-firm spread, not significant).
- **Clusters.** Alldredge & Blank (2019, *JFR* 42(2)): purchases by several insiders together are followed by >2% abnormal return the next month. Size split not stated on the abstract page. https://ideas.repec.org/a/bla/jfnres/v42y2019i2p331-360.html
- **Recent and large-cap** *(unrefereed vendor study)*: 47,458 purchases, 2020-2025. No timing premium after a placebo, and "routine vs. opportunistic splits do not reproduce" CMP. It notes insider buying is "overwhelmingly a small-company phenomenon". https://equibles.com/research/what-happens-after-an-insider-buys-evidence-from-47-458-open-market-purchases
- **Regime change.** Form 4s filed from 2023-04-01 carry the 10b5-1 checkbox, and 10-Q/10-K Item 408 discloses officers' and directors' plan adoptions and terminations from quarters beginning on or after 2023-04-01 (SEC guide: https://www.sec.gov/resources-small-businesses/small-business-compliance-guides/insider-trading-arrangements-and-related-disclosures). Planned sales can now be removed exactly, which sharpens the opportunistic-sell signal that CMP found in large firms.

**How to compute**
- **History.** The SEC Insider Transactions Data Sets: quarterly ZIPs of flattened Form 3/4/5 XML, 2006 through 2026Q3, 7-16 MB each, with an `AFF10B5ONE` element added for 2023-2025 in July 2025 (https://www.sec.gov/data-research/sec-markets-data/insider-transactions-data-sets). Twelve quarters is about 150 MB, downloaded once, with no per-filing requests.
- **Recent quarter.** The existing `insider_activity` cache (400 days).
- **Classify** each reporting owner (by `rptOwnerCik`) per CMP: routine if they have a P or S in the same calendar month in each of the 3 prior calendar years; opportunistic if they have at least one trade in each of the 3 prior years but are not routine; otherwise `unclassified`.
- **Drop** `plan=True` rows, which the existing parser already reads, plus v4's size, fraction and 10%-holder filters.
- **Outputs (90 days):** `opp_buy_n/value`, `opp_sell_n/value`, `routine_sell_n`, `unclassified_n`, `cluster_buy` (3 or more distinct buyers; the existing rule).

**Cost.** About 150 MB once and about 12 MB per quarter after that. Parsing takes seconds in pandas. 0 calls.

**Overlap.** None with the composite (context only). It supersedes v4 10.3's "deferred" note.

**Verdict: adopt as judge fact** (the insider line becomes CMP-classified) **and as baseline component** (`opp_sell_value / mcap`, signed). Expect it to fire rarely: opportunistic, unplanned sells are few in mega-caps after 2023. Label unclassified insiders honestly.

---

## 6. A correction to the v4 spec found while checking

v4 BUILD-SPEC 10.3 says "v1 has no footnote parse, so plan trades are caught only by the size and fraction rules". In fact `insider_activity.parse_form4` already reads the Form 4 `aff10b5One` checkbox, and `rows_from_sec` carries `plan` on each row (`insider_activity.py:145, 282`). The checkbox is mandatory on Forms 4 filed from 2023-04-01.

**Change for v4/v5:** drop rows with `plan is True` from the insider line, and say "pre-arranged plan trades removed" in the line. This needs no new parse.

---

## 7. Management guidance vs outcome

**Evidence.** Rogers & Stocken (Wharton, 1996-2000, about 600 firms): forecast bias is predictable from managers' incentives. Investors discount good-news forecasts but take bad-news forecasts at face value, then adjust later. https://knowledge.wharton.upenn.edu/article/how-credible-are-management-forecasts-not-very/ I could not open Hutton & Stocken's forecast-reputation paper (bot-blocked page); **unverified**.

**Computability.**
- Guidance in 8-K EX-99.1 is free text with no standard format.
- Many S&P 500 firms guide only on calls or not at all.
- Pairing a guided range with the later outcome needs per-company extraction rules or a model call.

**Verdict: skip for v5.** v4 already puts the latest release in the pack, so the judge can read any guidance there. A code tracker would be fragile and has no large-cap return evidence. Revisit only if a model-extracted guidance table is wanted later; it would cost calls.

---

## 8. Other ideas checked quickly and skipped

| Idea | Why skipped |
|---|---|
| 13F changes ("smart money") | The repo's own `research/2026-11-03-following-the-smart-money.md` finds no robust large-cap effect after the 45-day lag. |
| Readability / Fog / file size | Predicts volatility and dispersion, not direction (§2). |
| Going-concern frequency | Essentially never fires in the S&P 500 (kept only because it is free). |
| XBRL frames-based peer comparisons | The fiscal-to-calendar alignment problem is already documented in the repo; companyfacts is better. |

---

## 9. What each verdict means for the pipeline

- **Judge facts** go into the pack's computed source.
  - Either add a `computed_from_filing_text` speaker (this changes the speaker enum in PROMPTS.md and the schemas), or fold the lines into `computed_from_xbrl` and `computed_from_insider_filings`. The second needs no schema change.
  - Each line must be plain prose with numbers, so `numbers.check` can match it.
- **Flags** extend `flags.py`. All are code-only and use the same `{"code","level",...,"read_this"}` shape.
- **Baseline** lives in `second_opinion/evaluation/` and never reaches the page.

---

## 10. Ranked top 5, with spec sketches

### 1. `text_change.py`: filing change and risk-factor additions (judge fact plus baseline)

**Why first.** It is the only family with large peer-reviewed effects aimed squarely at what the judge reads: Item 1A, the 10-Q risk-factor update, and changes that predict fundamentals. It costs 0 calls, and it gives the debate a measurable thing to beat.

- **Inputs:** current and comparison documents through `edgar.py`. For a 10-K, the prior fiscal year's 10-K; for a 10-Q, the 10-Q with the same `fp` a year earlier, from the submissions JSON `reportDate`. Reuse `extract.html_to_text`, `extract.sections`, `extract.paragraphs`.
- **Functions:**
  - `similarity(a: str, b: str) -> {"cos_tf": float, "jaccard": float, "words_a": int, "words_b": int}`
  - `rf_headings(html_span) -> list[str]`
  - `rf_diff(cur, prior, thresh=0.80) -> {"added": int, "removed": int, "total": int, "added_titles": [str]}`
  - `q_update(part2_item1a_text) -> bool | None`
- **Output** `TextChange`:
  - `{form, accession, comp_accession, cos_tf_doc, cos_tf_1a, cos_tf_mdna, jaccard_doc, rf_added, rf_removed, rf_total, rf_10q_updated, ref_pctile_doc, data_gaps}`
  - plus `fact_line()`, which returns the plain sentence.
- **Pack:** the fact line goes with the computed facts (order 1). The `added_titles` (at most 5) go as a quotable list under the `risk_factors` speaker, verified like any quote.
- **Tests (`tests/test_second_opinion_text_change.py`):**
  - Identical texts give `cos_tf == 1.0`, disjoint texts give 0.
  - A fixture 10-K pair with one heading added and one removed gives `(1, 1)`.
  - Reworded headings at ratio ≥ 0.80 do not count as added.
  - The fewer-than-5-headings fallback uses paragraph `new` counts and records a gap.
  - `q_update`: "There have been no material changes to the risk factors…" gives False. A 6,000-character new section gives True. Empty gives None.
  - Tables and inline XBRL do not affect similarity (fixture with a table changed only).
  - The fact line passes `words.find_banned` and `numbers.check`.

### 2. `evaluation/q_code.py`: a pre-registered non-model baseline (baseline)

**Why.** The hide rule and the registry test whether the debate adds information beyond the composite. They do not test whether it adds anything beyond what a regex already sees in the same filings. `Q_code` closes that gap for 0 calls, on all ~1,000 Test 1 filings and every forward-track filing.

- **Inputs** (all as of acceptance, `filings_only` mode, so no insider in Test 1):
  - `1 − cos_tf_doc` (against the same quarter a year earlier)
  - `rf_10q_updated`
  - `rf_added` (when the 10-K is within 12 months)
  - hard-flag count
  - `timing_slip`
  - `opp_sell_value/mcap` (forward track only)
- **Construction, fixed before any return is seen:**
  - Rank each component within the cohort to (0, 1), giving a missing value 0.5.
  - Apply fixed signs from the literature: every component is bad news, so the sign is negative.
  - Average with equal weights. There is no fitting.
- **Registry additions** (in `second-opinion-registry.yaml`, before the first Test 1 read):
  - `baseline: q_code_v1` with the component list and signs.
  - Secondary metrics:
    - the IC of `Q_code`;
    - the debate's incremental IC with `Q_code` added to the controls;
    - the Spearman correlation of `Q_code` with the debate's Q.
  - `variants_count` rises from 4 to 5. This is a secondary, so the primary and the hide rule stay unchanged.
- **Output:** `eval/q_code.parquet` `{accession, ticker, cohort, q_code, components..., missing...}`.
- **Tests:**
  - A determinism test pins `Q_code` on a fixture table.
  - Each sign is checked (a higher component gives a lower Q).
  - Missing values sit at the middle.
  - `test_registry_matches_code` covers the component list.
  - No import of `second_opinion.llm`.

### 3. `insider_cmp.py`: opportunistic vs routine insider line (judge fact plus baseline)

**Why.** It is the only insider construction with significant large-firm evidence for **sells** as well as buys, and the 2023 checkbox makes plan removal exact. It needs bulk data, not per-filing fetches.

- **Inputs:**
  - SEC Insider Transactions Data Sets, the latest 12 quarters (`data/sec/insider_ds/YYYYqN.zip`, cached; refreshed when a new quarter posts).
  - The `insider_activity` cache for the current quarter.
- **Functions:**
  - `load_history(cik) -> DataFrame[owner_cik, date, code, shares, price, plan]`
  - `classify(history, as_of) -> {owner_cik: "routine"|"opportunistic"|"unclassified"}`
  - `line(ticker, as_of) -> InsiderLine`
- **Output:**
  - `{window_days, opp_buy_n, opp_buy_value, opp_sell_n, opp_sell_value, routine_sell_n, plan_dropped_n, unclassified_n, cluster_buy, fact_line}`
  - Example: `Open-market trades by officers and directors, 90 days to 2026-12-17, plan trades removed: opportunistic purchases 0; opportunistic sales 1 (2.3 million USD); routine sales 4; insiders with too little history to classify: 2.`
- **Tests:**
  - CMP fixture: an owner trading every March for 3 years is routine; an owner trading in 3 years but in different months is opportunistic; an owner with 2 years of history is unclassified.
  - `plan=True` rows are removed.
  - Amendments are ignored (as `insider_activity` does).
  - 10% holders are excluded.
  - Line wording passes the word check.
  - Unclassified insiders are counted, never dropped silently.

### 4. `flags.py` additions: timing slippage, NT reason, CFO-specific 5.02 (flags plus baseline)

- **`timing_slip` (info):**
  - Inputs: submissions JSON (`reportDate`, `filingDate`, `form`, `items`), `stock_detail.earn` (`d`, `est`).
  - Fires when `sched_shift >= 7` (and `est` is false), or when the 10-Q/10-K filing lag exceeds last year's same-form lag by at least 10 days.
  - Text: `"Results scheduled 9 days later in the quarter than a year ago."` and `"10-Q filed 12 days later after quarter end than a year ago."`
- **`late_filing` (existing hard flag):** add `reason_class` ∈ {accounting_or_audit, transaction, other} from the NT form's Part IV narrative. `read_this` is true for accounting_or_audit.
- **`officer_change` (existing info flag):** narrow to departures of the principal executive, financial or accounting officer, found by regex in the 8-K text near `5.02`. `read_this` is true when the text says `effective immediately` or names no successor or interim.
- **Tests:**
  - A fixture submissions JSON with shifted dates fires; one within tolerance does not.
  - `est=True` suppresses the flag.
  - Fixture NT text "additional time … to complete its review of revenue recognition" gives accounting_or_audit.
  - A 5.02 that only elects a director does not fire.
  - A CFO resignation "effective immediately" gives `read_this`.

### 5. `flags.py` refinement: comment-letter topics (flag)

- **Inputs:** UPLOAD (SEC letter) and CORRESP documents in the last 12 months, through `edgar.py`; one or two extra fetches per letter, cached.
- **Function:** `comment_topics(text) -> set[str]` over {revenue_recognition, non_gaap, segments, impairment, liquidity, other}.
- **Flag:** `sec_comment_letters` keeps level info. Its `text` names the topics (`"SEC staff comment letter on revenue recognition and non-GAAP measures, released 2026-10-03"`), and `read_this` is true only for revenue_recognition or non_gaap.
- **Tests:**
  - A fixture letter with "ASC 606" gives revenue_recognition.
  - A letter about cybersecurity disclosure only gives other, with `read_this` false.
  - The release date is used, not the review-completion date.

---

## 11. Not adopted, in one line each

- **LM tone:** licence unclear for this use. If the owner accepts the licence reading, use it only as an evaluation variable, never published.
- **Accruals, F, M, Altman:** in the composite already, or decayed.
- **Readability:** volatility only.
- **Guidance tracking:** not code-computable reliably, and there is no large-cap evidence.
- **13F:** the repo's own research already says no.

## Unverified or open

- Size splits for Johnson & So (2018) and Alldredge & Blank (2019).
- The auditor-change evidence.
- Hutton & Stocken.
- The exact us-gaap tag coverage for Altman and balance-sheet accruals (no live API call was made).
- The two S&P 500 and S&P 100 Lazy Prices replications are unrefereed and survivorship-biased.
- Whether the LM terms permit private evaluation use: the owner's call.
