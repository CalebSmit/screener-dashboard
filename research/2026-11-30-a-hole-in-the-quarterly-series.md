# A hole in a company's quarterly series: what practice does, what the literature says, and what it costs here

2026-11-30, the Monday research session. This is the question
`research/2026-11-18-synthesis-what-the-screener-knows-about-its-inputs.md` section 4 queued for "no
later than 2026-12-07": how do data vendors and index providers treat a company whose quarterly
series has a hole, and what does each treatment do to the stocks that have one here? No production
code, no score and no published sentence changed today.

**Proposal status: REFUSED 2026-11-30 (13:00 session, section 10)** - the proposal was: where a
stock's quarterly statement has a hole, read its income and cash-flow figures from the data source's
own trailing-twelve-month statement instead of the last fiscal year, when that statement ends on the
newest quarter the source publishes (section 7). Criterion (c) holds on net income and fails on
operating income, EBITDA and others; the smaller step of section 7 was built instead.

**Short version.**

1. Of the 27 stocks read from their annual statement on 2026-11-30, **23 have the same single hole:
   the quarter to June 2026**, with September published on the near side of it.
2. The same source publishes a trailing-twelve-month statement for all 23, ending on 2026-09-30.
   Where the filings can judge it (20 of the 23), it equals the company's filed net income within
   0.5% for **19**, and filed operating cash flow for **19 of 20**.
3. What is scored instead - the last fiscal year - is **a median 15% away** from the filed twelve
   months on net income (23 stocks comparable).
4. Every documented treatment found uses the newest twelve months that can be formed. The fiscal
   year is S&P's fallback for when quarterly data is *not available*, which is what the engine does;
   nobody found recommends it where the twelve months is available by another route.
5. It matters to the ranking: using the trailing statement moves these 23 by a median of 24 places
   and up to 132, and **one is in the top 25 today: Eversource, 22nd, would be 49th.**
6. The 2026-10-30 review told later sessions that mixed statement periods are "correct practice".
   That is **half right, and the wrong half is the one that applies here** (section 4).

## 1. What was measured

| Script | What it reads |
|---|---|
| `research/measurements/2026-11-30-hole-in-the-quarters.py` | live quarterly and trailing statements for the 27 and 40 controls (every k-th unflagged stock by rank), against the SEC cache |
| `research/measurements/2026-11-30-hole-treatments-rescored.py` | the published run rescored under three treatments; it first reproduces the page, **0 of 499 ranks different**, and stops if it cannot |
| `research/measurements/2026-11-18-what-the-annual-fallback-leaves-out.py` | re-run today: the fiscal year scored against the filed twelve months |

All read-only. The filings are used only to check; nothing here puts one into a score (CLAUDE.md 0.14).

## 2. Where the holes are

| | Net income | Operating cash flow |
|---|---|---|
| Flagged stocks | 27 | 27 |
| ...missing exactly the second-newest quarter (June 2026) | **23** | 21 |
| ...missing the two newest quarters | 0 | 2 (ES, REG) |
| ...no hole: four quarters published today | 2 (FDX, DD) | 2 (FDX, DD) |
| ...irregular (FERG, changed fiscal year; FDXF, spun off) | 2 | 1, and FDXF has no figure |

Of the four outside the 23, DuPont is refused for a negative quarter, as designed. FedEx's newest
published column is September, ahead of its trailing column, and FedEx Freight and Ferguson are
corporate events. **None of the four is a hole any rule here should fill.**

Two facts change the picture the earlier notes had:

- **The hole is not the newest quarter.** On 2026-10-29 it was: June was newest and empty. The
  source then published September and never filled June. That is why the pre-registered 10-30 rule
  ("the trailing column exactly one quarter past the newest populated column") admits **none** of
  these 23: the trailing column now sits *on* the newest populated column (gap 0 days for all 23).
- **It is one quarter at one source, not 23 company problems.** None of the 40 controls has it.
  Two controls (WMT, CRWD) have the ordinary newest-quarter lag, and CRL's cash flow misses two
  older quarters. *Why* June failed for these companies is not established.

**How long it lasts - arithmetic, not measured.** A hole in June costs most from November to
February. When a December filer's annual report arrives, the fiscal year *is* the latest twelve
months and the fallback is right again; at March 2027 the existing roll-forward
(`_ltm_rollforward`) needs only Q1 of both years; from June 2027 the four newest quarters exclude
the hole. So for this hole the benefit is about ten weeks. A hole in any *later* quarter restarts
the clock, and the source has now left one for over four months without repair.

## 3. How good is the figure that is there?

The trailing series against the company's own filed twelve months to the same date, SEC cache:

| | Comparable | Within 0.5% | Exceptions |
|---|---|---|---|
| **The 23**, net income | 20 | **19** | WELL -4.6% |
| **The 23**, operating cash flow | 20 | **19** | DTE +2.3% |
| Controls, net income | 36 | 31 | EIX +4.6%, SPG -14.0%, FCX -31.5%, and two inside 2% |
| Controls, operating cash flow | 35 | 34 | one inside 2% |
| Controls, trailing vs the engine's kind of four-quarter sum, net income | 38 | **37** | one |

ES, FLEX and AEE cannot be compared: the cache holds no usable twelve months for them. **Eversource,
the stock with the largest consequence, is therefore one of the three not verified.** Revenue is
reported by the script but not relied on: its exceptions (EXR +2,432%, CPT +10,304%, and the
control SBAC +1,322%) are this script's choice of revenue tag for landlords, so a revenue
disagreement here says nothing about the source.

The control rows matter most. The trailing figure disagrees with the filings **no more often for
the stocks with a hole than the screener's ordinary input does for the rest**. For 37 of 38
controls it *is* the ordinary input, summed by the vendor. The larger control exceptions (Simon
Property, Freeport) are attribution differences the four-quarter sum shares.

And the figure used instead, re-run today: net income **median |gap| 15.2%, over 10% for 16 of 23
comparable stocks, over 25% for 11**; operating cash flow median 11.4%, over 10% for 12 of 22. Those
23 and 22 are out of the 27, not the 23 with the June hole. Amazon is scored on $77.7bn of net income;
its trailing figure and its filings both say $134.8bn. Bank of America is scored on $12.6bn of operating cash
flow against $41.4bn in both.

## 4. Documented practice

**S&P Dow Jones Indices - quarters, else half-years, else the year.** *S&P Revenue-Weighted Index
Series Methodology*, February 2026, PDF p. 6: "A constituent's revenue equals the sum of the constituent's
trailing four-quarter revenues, using the most recently reported four quarters as of the reference
date. **If quarterly revenue data is not available, semi-annual or annual data is used.**" This is the
best support for what the engine does today. Its condition is that the data is *not available*.
(The publisher's copy answered a bot check; read from the Wayback copy of 2026-10-14.)

**MSCI - roll the fiscal year forward, never a stale year where an interim exists.** *Fundamental
Data Methodology*, June 2024, p. 12: "Trailing 12-month figure = Last reported fiscal period figure +
(Current interim figure - Comparative interim figure)." Three further rules on the same pages:

- p. 12: ratios are published while "the gap between calculation date and financial reporting period
  end date is less than 18 months". So a fiscal year 11 months old is *admissible* at MSCI; its age
  alone does not disqualify it.
- p. 14: where depreciation or amortization is missing from interim statements, "**the latest fiscal
  values will be used** to compute CEPS". That is the engine's fallback, one line item at a time.
- p. 20, return on equity is calculated **only if** "the book value date is **equal to or older
  than** the earnings date"; "otherwise, the ROE value is considered missing and left blank".

**That last rule corrects this project's own record.** `research/2026-10-29-ttm-fills-the-empty-quarter.md`
section 5.2 quoted MSCI pp. 14-15 for pairing trailing earnings with the *latest* book value, and section 5.6
concluded "Mixed statement periods are already published and are correct practice... Do not 'fix' this".
Page 20 of the same document allows one direction only: earnings newer than book value. The fallback
produces the other - December earnings on September equity - for **27 of 499 stocks on today's page, and for
no stock outside this group (26 read from the annual statement, and DuPont)**. S&P's quality methodology does
say trailing earnings over latest book value with no such condition, so this is MSCI's rule and not
a universal one; but the sentence "do not fix this" was too strong and is now marked in that note.

**Stockopedia** (a retail screener that documents its arithmetic,
https://stockopedia.com/learn/our-data/trailing-twelve-month-ttm-data-462843): the newest balance sheet;
the last four quarters summed; cash flow by the year-to-date identity; and where the company has just reported
its annual, "the annual report value is preferred". It describes annual-only data as "very out of
date as a company reports through the year". **Infront Analytics** documents the same identity. Neither page says what happens
with a hole.

**Nasdaq** (*NASDAQ-100 Enhanced Growth Index Methodology*, 2026, p. 3): missing one of five metrics, rank on the others;
missing more than one, the company is **ineligible**. **S&P Quality** (March 2025, p. 23) averages the
remaining z-scores and needs at least one. **FTSE Global Factor** (Ground Rules v8.8, July 2026, 5.2.2-5.2.3): average the non-missing sub-factors, and a missing factor
gets a neutral zero. These three describe a *missing* value and agree with what the screener already does
with one. A hole with a trailing figure beside it is not a missing value.

**Not found:** a published FactSet, Bloomberg or Capital IQ rule for a trailing figure with a
missing interim. Morningstar's *Fundamental and Proprietary Data Methodology* (April 2019, p. 5) defines trailing earnings as "reported
fiscal earnings over the past 12 months" and stops there.

## 5. The literature

**Fresher accounting data is worth something, and the academic default discards stale data rather
than using it.** Hou, Xue & Zhang (2020), "Replicating Anomalies", *Review of Financial Studies*
33(5), 2019-2133, https://doi.org/10.1093/rfs/hhy131, value-weighted with NYSE breakpoints:

| High-minus-low decile, % a month | Monthly sort, latest quarter, 1-month hold | Annual sort |
|---|---|---|
| Earnings to price | 0.93 (t 4.94) | 0.44 (t 2.26) |
| Cash flow to price | 0.62 (t 2.93) | 0.43 (t 2.14) |
| Enterprise multiple | -0.71 (t -3.21) | -0.54 (t -2.86) |
| Sales to price | 0.59 (t 2.39) | 0.50 (t 2.37) |
| Gross profits to lagged assets | 0.51 (t 3.48) | 0.17 (t 1.13) |
| Cash-based operating profits to lagged assets | 0.52 (t 3.26) | **0.55 (t 3.23)** |

Their return on equity decays as the holding period lengthens: 0.68% (t 3.12), 0.42% (1.98) and 0.23% (1.18) at 1, 6
and 12 months. For the quarterly earnings variables they require the fiscal quarter to have ended "within six months prior
to the portfolio formation... to exclude stale earnings information". **Conditions, and the reasons not to over-read it:** all
stocks and not large ones; the monthly sorts also use a fresher *price* and rebalance more often, so the gap is not the
accounting data alone; and the last row shows no gain at all. It supports the direction, not a size.

**When a value is missing, the stock's own last value beats the cross-sectional median, and it is still a poor
stand-in.** Bryzgalova, Lerner, Lettau & Pelger, "Missing Financial Data", *RFS* 38(3), 2025, 803-882,
https://doi.org/10.1093/rfs/hhae036 (published version - not read; the figures are from the NBER
conference draft, https://conference.nber.org/conf_papers/f175917/f175917.pdf, Tables 4-5). With quarterly
characteristics masked for 12 months at a time, the error in rank units is **0.16** using the previous value, **0.29** using the
cross-sectional or industry median, 0.15 with an AR(1) and 0.14 with their local model. In the extreme
quintiles the median's error is 0.40 and the previous value's 0.19. So *withholding* is the worst of the
three; it is also the opposite of what Chen & McCoy conclude for a different purpose. "Missing Values
Handling for Machine Learning Portfolios" (*JFE* 2024, https://doi.org/10.1016/j.jfineco.2024.103815; published version - not
read, arXiv 2207.13071, January 2024 draft read) finds cross-sectional means good enough for *forecasting
returns* with 159 predictors. Their own time-series variant uses the last value **only within 12
months**, "avoiding using stale information" (p. 21).

**Vendor data is revised after the fact.** Lyle, Siano & Yohn, "Re-Standardized Financial Statement Data"
(2024 working paper, https://som.yale.edu/sites/default/files/2024-07/Re-Standardized%20Financial%20Statement%20Data.pdf):
Compustat's annual and quarterly files are overwritten as data are re-standardized, and the spread between high- and
low-earnings-surprise firms differs by up to 31 percentage points depending on when the data were collected. Read
for its abstract, introduction and section on the Snapshot product only. It is a caution for any rule that
depends on one morning's vendor table, this one included.

**Where the two sides disagree, and why.** Academia drops a stock whose quarter is over six months old; index
providers keep it (MSCI to 18 months; S&P substitutes the year). Both are right for their purpose. A researcher with
3,000 firms loses nothing by dropping thirty; a provider that has promised to hold the S&P 500 cannot. The screener is
in the provider's position - it has promised a rank for each member - so it should *substitute* and not drop. Both
sides agree on the order: newest twelve months that can be formed, then something older.

## 6. What each treatment does to these stocks

Each arm is the 2026-11-30 run with only these stocks' statement metrics changed:

| Treatment | Whose | Stocks changed | Up / down | Median move | Median size | 25+ places | Top 25 |
|---|---|---|---|---|---|---|---|
| The last fiscal year | today; S&P's fallback | - | - | - | - | - | - |
| **The source's trailing statement** | "newest twelve months that can be formed" | 23 | 16 / 7 | +19 | **24** (max 132) | 11 | ES out, LMT in |
| Blank ROE where equity is newer than earnings | MSCI p. 20 | 4 (all banks and an insurer) | 4 / 0 | +20 | 20 (max 57) | 1 | none |
| Withhold every flow figure | HXZ's six-month rule | 26 | 11 / 15 | -60 | 86 (max 207) | 23 | ES out, LMT in |

Everyone else moves a median of 1 place under the trailing arm (max 22).

- **The moves go both ways**, so the fiscal year neither flatters nor punishes as a rule. C.H. Robinson falls 83 places
  (its scored operating cash flow is $915m; the trailing figure and the filing both say $534m), DTE 61, Camden
  53; Amphenol rises 132, Mondelez 113.
- **Two of them are the reader's problem today.** Eversource is in the top 25 on earnings dated nine months before
  its balance sheet, its income and cash-flow statements three months apart (2025-12-31 and 2026-03-31).
  Cincinnati Financial, 82nd, would be 67th.
- **Blanking ROE touches only four stocks**, because ROE carries weight only for bank-like companies. It is
  not proposed: it gives up a figure the source publishes a correct version of, and the trailing statement
  satisfies MSCI's condition by construction (earnings and equity both at 2026-09-30).
- **Withholding is rejected** on the literature above and on its own result: it moves stocks 3.6
  times as far as using the available figure (median 86 places against 24).

**What the trailing arm leaves alone.** Piotroski and Beneish need a second year the trailing series does not carry
(one income-statement period for 67 of 67 stocks fetched today, as on 10-30) and were held at their published values. **Revenue growth does not break**, which
the 10-30 review feared: since 2026-10-09 it compares the newest quarter with the same quarter a year
earlier, reading neither the trailing statement nor the fiscal year, and both quarters are published for these stocks.

## 7. The proposal, and what decides it

**Why this is a smaller step than the earlier notes made it.** Two notes refused or deferred something
nearby for want of *corroboration*: `TTM - (three quarters)` cannot be checked when one of
the three is the hole (10-30, 5.4), and the 11-18 synthesis tied it to DexCom and asked whether a filing
may corroborate a figure the source supplies. I think that set an asymmetric bar, and it is the crux:

- The engine corroborates *none* of its other inputs before scoring them. It takes four quarterly columns
  from this vendor for about 470 stocks every morning, and 2026-11-17 measured 0.17% of the columns able to
  show the error to be year-to-date figures. The trailing series is the same vendor's sum of the same columns.
- It does repeat the vendor's errors - DexCom's did, to the dollar - but **so does the four-quarter sum**.
- The alternative is not a neutral default. It is a figure known to be about 15% off.
- So **no filing needs to enter a score**, and this does *not* depend on the DexCom decision of
  2026-12-15 or prejudge it. The 11-18 note thought these were one question. Measured, they are two: DexCom asks
  whether a filing may *replace* a wrong source figure; this asks which of two source figures to read.

**The rule proposed**, per statement and for a whole statement at once (never per line item: mixing two
periods inside one margin is a new defect):

1. The four newest quarters cannot be summed, the roll-forward does not apply, and the statement would be read from
   the annual one today.
2. The trailing statement's newest column is **the same date as the newest populated quarterly column**
   and later than the fiscal year's end. Where it is not (Ferguson, FedEx), today's behaviour stands. For FedEx Freight the dates match; it is
   excluded by 3.
3. At least three of the four quarters in the window are published with a value, so exactly one is missing.
   The statement passes `quarterly_statement_defect` (DuPont stays refused).
4. **Cash flow may fill only with the income statement, and to the same date.** For ES and REG the trailing cash flow
   reaches September while the quarterly one stops at March: it fails 2 and 3, so their cash flow keeps today's route.
   The rescored arm follows this rule. For those two it leaves accruals and cash-flow yield with September
   earnings beside March cash flow - ES's are nine months apart the other way today - and the deciding
   session should say whether that is better than leaving the stock alone.
5. Everything that needs a prior year (`netIncome_prior`, `grossProfit_prior`, Piotroski, Beneish) must
   either keep both of its years on the annual statement or go unscored: never a trailing year over a fiscal one.

**Criteria, written before anyone builds it.** Build only if all hold on the deciding session's own run:

- (a) the income statement admitted for **at least 10** stocks (today 23). At fewer, the one-off hole has aged
  out and it is not worth a scoring path and an engine rerun;
- (b) trailing net income and operating cash flow each within 0.5% of the filed twelve months for **at least 90%** of the
  comparable admitted stocks (today 95% and 95%), and none of them further from the filing than the
  figure it replaces;
- (c) for at least 95% of 40 controls, trailing equals the four-quarter sum within 0.5% (today 37 of 38);
- (d) the extra requests (two a stock, about 50) run in the **retry pass** and add under 60 s. The 02:00 run already saw
  42 tickers rate-limited this morning;
- (e) the page's workings row, `LINEAGE`/`RECOMPUTE`/`EQUATIONS`, the "Last fiscal year used" sentence and the statement
  date move in the same commit (row 0.8c), with a `claims.py` registration. The special case is the sentence
  `stock_summary._sentence_confidence` prints today, which becomes false for an admitted stock;
- (f) the engine rerun is budgeted: `factor_engine.py` is one of the nine `RESULT_PATHS`.

**What argues against it, stated so the reviewer need not find it.** The benefit of *this* hole ends around
February 2027 by itself. Nobody can say how often the source will leave another. It adds a fifth route to a
twelve-month figure (four quarters, roll-forward, three quarters scaled, fiscal year) to a tool that has to be explained to
students - though it *replaces* the route that is hardest to explain. Eversource, the one top-25
consequence, is unverified against its filing. And (a)-(c) rest on one morning. If the reviewer weighs those more heavily, **refusing is a sound
answer**, and then the smaller step is to say on the sheet, beside the fiscal-year figure, that the source's
own twelve months differs.

**Not a research-engine experiment.** The engine's months are built from filings and have no such hole, so there
is nothing to register.

## 8. How it fits the other categories

The affected categories are Valuation, Quality and, through one metric, Growth (sustainable growth) - 57 of the 100 points -
and the weighted metrics that move are earnings yield and accruals (23 stocks each), EV/EBITDA, EV/sales,
ROIC, net debt/EBITDA and gross profit/assets (19 each), sustainable growth (18), FCF yield (17), and ROE and ROA (4 each). Nothing is double-counted or
newly overlapping: no weight, metric or definition changes. The five price- and analyst-fed categories do not move.

## 9. What this does not settle

- Why the source left June empty for these companies and not the others.
- Citigroup and any company whose filings the SEC cache lacks: (b) cannot judge them.
- DexCom. 2026-12-15 stands as written.
- The other four flagged stocks. FedEx now shows four quarters ending one month after its fiscal quarter end (September
  for an August quarter), which looks like a calendar relabelling beside its spin-off and should not be trusted.

## 10. The decision, 2026-11-30 13:00 (a session that did not write this)

**Refused as a scoring change; the smaller step named at the end of section 7 was built.**

Both scripts were re-run and reproduce every figure above. Two more were written:
`2026-11-30-hole-review-every-line.py` and `2026-11-30-hole-review-who-is-right.py`. What they add is
that section 7 swaps a *whole statement* while sections 3 and 6 checked three of its lines, one of them
(revenue) set aside as unreliable.

| Criterion | Result |
|---|---|
| (a) at least 10 admitted | **holds**: 23 |
| (b) 90% within 0.5% of the filings, none further off than the figure replaced | **holds**: 19 of 20 and 19 of 20; 0 further off (the second half had not been computed). ES, FLEX and AEE not judged |
| (c) trailing equals the four-quarter sum for 95% of controls | **holds on net income (37 of 38), fails across the statement**, below |
| (d) under 60 s in the retry pass | not measured: (c) had decided |

(c) on the 38 controls with four published quarters, for each line a score reads, within 0.5%:
revenue 37 of 38, net income 37/38, capex 37/38 and operating cash flow 36/37 pass. **Operating income
35/38 (92.1%)** fails, and gross profit 35/37, tax 36/38, pretax income 36/38 and depreciation 36/38
miss by one stock (94.6-94.7%). Read per stock, 34 of 38. Outside the lines scored directly, the
source's EBITDA is 32/37 and interest expense 32/36. The criterion did not say which line. A change that
replaces the whole statement has to hold on the whole statement, and choosing the one line that passes,
after seeing the others, would be choosing the answer.

**The premise is what failed.** Section 7 rests on "the trailing series is the same vendor's sum of the
same columns". It is not: Occidental's trailing revenue is 15.5% above its four quarters, its capex
14.9% below, and ten of 13 lines disagree; Zoetis differs on most lines by 0.5-1.6%. Where the filings can
say which is right, **they back the four quarters in 7 of 7 cases and the trailing statement in none**
(Occidental's tax and capex and three Zoetis lines match the filing to 0.00% on the quarters). A plausible reading
for Occidental is a trailing statement still holding the figures from before a restatement; *why* was
not established. The consequence does not depend on it: for the 23, the check that catches this - comparing
the two - is exactly the check the missing quarter makes impossible.

**What can be said against this refusal.** The trailing figure is nearer the filings than the fiscal
year for the 23, usually by far (0 of 20 worse; the fiscal year is a median 5-30% away by line, and at a
2% tolerance (c) fails only for Occidental). Four of 38 wrong by a little is better than 23 of 23 wrong by 15%, and a
reviewer weighing expected error alone would build it. It was refused because the criteria were written
first and one does not hold, because the benefit ends by itself around February, and because it is a
fifth route to a twelve-month figure. That is a judgement and it is stated as one.

**Reopen only if** a new hole covers 10 or more stocks, and then with (c) stated per scored line at the
same 95% and 0.5%, on a fresh sample of at least 100 controls drawn before looking (38 cannot
distinguish 92% from 95%). Do not loosen the tolerance to 2% because today's table passes there.

**Eversource.** Section 3 left it unverified. Its filings reach June, one quarter short of the trailing
statement: fiscal 2025 + six months 2026 - six months 2025 = 1,699.9 + 664.3 - 907.3 = **$1.457bn** against the
$1.692bn scored, 16% high. So the direction of its published error is confirmed by the filings
(profit including minority interest, 0.4% above the scored definition at the fiscal year end).

**Built instead** (`sec_crosscheck.filed_twelve_months`, claim `drilldown.filed_twelve_months`): the
stock's Data Provenance panel and its "Read with care" line print the net income and operating cash flow
its own filings give for the twelve months to the newest filed period, beside the figures used. It comes
from the SEC cache the run already keeps, so it adds no request; a line is printed only where the same
filed concept gives the run's own figure, within 2%, for the period the run read. On the published run
it speaks for **25 of 26** flagged stocks (net income 24, operating cash flow 21); Ferguson, which
changed its fiscal year, gets nothing. Boeing is scored on $2.24bn against $7.66bn filed, Amazon on $77.7bn
against $134.8bn. **No score reads it** (CLAUDE.md 0.14). `2026-11-30-filed-twelve-months.py`.

## Sources

Read in this session unless marked: S&P DJI *Revenue-Weighted Index Series* (Feb 2026, PDF p. 6; canonical URL
https://www.spglobal.com/spdji/en/documents/methodologies/methodology-sp-revenue-weighted-index-series.pdf), *Quality
Indices* (Mar 2025, p. 23); MSCI *Fundamental Data Methodology* (June 2024, pp. 11-12, 14, 20;
https://www.msci.com/indexes/documents/methodology/0_MSCI_Fundamental_Data_Methodology_20240625.pdf); FTSE *Global Factor
Index Series* Ground Rules v8.8 (July 2026, 5.2); Nasdaq *NDXEG* (https://indexes.nasdaqomx.com/docs/methodology_NDXEG.pdf);
Morningstar Indexes (April 2019); Stockopedia and Infront help pages
(https://support.infrontanalytics.com/en/support/solutions/articles/77000430304-last-twelve-months-ltm-financials); Hou, Xue & Zhang
(2020); Bryzgalova et al. (NBER draft; published version - not read); Chen & McCoy (arXiv draft; published version -
not read); Lyle, Siano & Yohn (2024, partly). The page passages, tables and figures quoted were taken from the documents' own
text, not from search summaries.
