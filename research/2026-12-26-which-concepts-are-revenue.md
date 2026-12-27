# Which filed concepts are a company's revenue? A rule from practice, written before the count (2026-12-26)

**Weekend 13:00 session, queue.** Since 2026-12-10 every published page reads revenue from the
companies' own filings, because Yahoo serves none (changelog 2026-12-10; still true on the 2026-12-25
run, `kpis.revenue_source.source = "sec"`). The reader, `filed_revenue.py`, takes the largest of six
us-gaap concepts. Stocks that file their top line under any other concept are scored with EV/sales,
revenue growth, 3-year growth and Beneish empty - their weight shared within the category - and the
page says so (`NO_CURRENT_NOTE`).

Two sessions declined to add a concept for named stocks: 2026-12-11 (13:00) - "choosing tags after
seeing which stocks fail" - and 2026-12-22, which named `RegulatedAndUnregulatedOperatingRevenue` for
two utilities and set it aside for the same reason. The 2026-12-16 synthesis (section 5) left the
question to research: **which concepts count as revenue, by a rule written before looking at which
stocks it rescues?** This note answers it in that order:

1. what the reader does now and why (section 1);
2. how documented practice decides which concepts are total revenue (section 2);
3. the rule, the concept list it yields and the criteria, **committed before the measurement first
   ran with a concept list** (section 3);
4. the measurement (section 4) and the proposal (section 5).

## 1. What the reader does now

`filed_revenue.REVENUE` (pinned equal to `pit_record.C["revenue"]` by
`tests/test_filed_revenue.py`, so the backtest and the live page read the same line):

`Revenues`, `RevenueFromContractWithCustomerExcludingAssessedTax`,
`RevenueFromContractWithCustomerIncludingAssessedTax`, `SalesRevenueNet`, `SalesRevenueGoodsNet`,
`RevenuesNetOfInterestExpense`.

For a period it takes the **largest** of these (several can describe one period at different
scopes - a company that reports `Revenues` and, below it, `RevenueFromContractWithCustomer...` for the
part inside ASC 606). A filed fiscal-year figure smaller than the same year's gross profit, operating
income or net income is a fragment and the stock's revenue fields are all left empty (the guard,
`research/measurements/2026-12-09-filed-revenue-fragment-guard-fiscal-year.py`, not to be re-tuned).

The list came from `pit_record.py` (2026-10-15), which chose it to cover the census of S&P 500
filers; it was never derived from a statement of what "total revenue" means. The facts cache
(`sec_fundamentals.FACT_CONCEPTS`) holds those six and no other revenue concept, so a concept outside
them is not even downloaded.

**Measured before writing anything else (controls of the script below, committed `ea19afd` with an
empty concept list):** on the 2026-12-25 run (`74f54b93ca8d`) the script reproduces the run's metrics
(K1, 0 differing on all eight revenue-reading metrics), its ranking (K2, 498 ranked, 0 ranks differing,
largest composite difference 0.0) and its filed revenue (K3, 0 current figures differing, the four
guarded stocks excepted).

## 2. How documented practice decides (read 2026-12-26)

Three standardizers publish the concepts they read as a company's total revenue. Each list below was
downloaded and read in this session (a research agent found them; every quotation was then checked
by this session against the downloaded file).

**(a) XBRL US / Hoffman, "Fundamental Accounting Concepts" (FAC), the concept map.** One row per
us-gaap concept mapped to `fac:Revenues` (arc `class-equivalentClass`), each with a "Try Order":
2016 version https://xbrlsite.azurewebsites.net/2016/conceptual-model/reporting-scheme/us-gaap/fac/Rules_Mapping/ConceptMap_General-mapping.html
(rows 151-229), current version https://accounting.auditchain.finance/reporting-scheme/us-gaap/fac/Rules_Mapping/ConceptMap_General-mapping.html.
The current order begins: 0 `Revenues`, 1 `RevenueFromContractWithCustomerExcludingAssessedTax`,
2 `...IncludingAssessedTax`, 3 `SalesRevenueNet`, 4 `SalesRevenueServicesNet`, 5 `SalesRevenueGoodsNet`,
6 `RevenuesNetOfInterestExpense`, 7 `RealEstateRevenueNet`, 8 `InterestAndDividendIncomeOperating`,
9 `RevenueMineralSales`, 10 `OilAndGasRevenue`, 11 `FinancialServicesRevenue`,
**12 `RegulatedAndUnregulatedOperatingRevenue`**, 13 `ShippingAndHandlingRevenue`, ... and a tail to
about 79 rows that includes plain components (`SubscriptionRevenue` 21, `AdvertisingRevenue` 22,
`RoyaltyRevenue` 27). The page does not define "Try Order"; reading it as "the first one a filing
reports" is an inference from the column's name. `RegulatedOperatingRevenue` is not in either list.

**(b) edgartools** (open-source, github.com/dgunning/edgartools), two files read from `main`:
`edgar/xbrl/standardization/concept_mappings.json` gives `"Revenue": [Revenue, Revenues,
SalesRevenueNet, OperatingRevenue]` and, separately, `"Contract Revenue"` (the two
`RevenueFromContractWithCustomer...` concepts) and `"Product Revenue"` (`SalesRevenueGoodsNet`,
`ProductSales`), with the comment *"Separated total revenue from component revenue types ... Contract
and product revenue are components"*. `edgar/financials.py`, `_get_revenue` (lines 735-810), searches
`['Revenue', GrossInvestmentIncomeOperating, RevenuesNetOfInterestExpense,
RegulatedAndUnregulatedOperatingRevenue]` first, then a bank rule, then contract revenue, then label
patterns. Its comment on the utility concept, quoted: *"Utilities tag their operating revenue total
us-gaap:RegulatedAndUnregulatedOperatingRevenue, which no revenue mapping carries ... so NextEra's Q2
2026 10-Q returned None for $7,534M and MGE Energy's returned its $29.6M 'Gas revenue' component for a
$161.2M total (gh #1665). It is a total, so it goes before contract revenue, which a utility can report
as one of its components."* The same comment records the reverse failure for banks (Wells Fargo's
contract revenue is a $16.1B fee line of $83.7B).

**(c) The taxonomy's own definition**, read on Calcbench's element page
(https://www.calcbench.com/element/RegulatedAndUnregulatedOperatingRevenue; the official FASB viewer is
script-only and was not read): label "Regulated and Unregulated Operating Revenue", definition *"The
total amount of operating revenues recognized during the period."*, children `RegulatedOperatingRevenue`
and `UnregulatedOperatingRevenue` (disclosure 980000, Regulated Operations). So the regulated line alone
is a component; the regulated-and-unregulated line is the total. XBRL US's revenue guidance
(https://xbrl.us/data-rule/guid-revenue/) says *"The Revenues element would be used for the total
revenue (ASC 606 and non-ASC 606 revenue)"* and *"It is preferable to use the more specific revenue
from contracts with customers when all income is ASC 606 related revenue"* - which is why a company can
file its total under the contract concept, and why the reader keeps it.
Second-hand, not read here: the agent reported `ElectricUtilityRevenue` and `OilAndGasRevenue` as
deprecated 2018-01-31 (from Calcbench's pages).

**Where they agree and disagree.** All three treat `Revenues` as the total, and both standardizers
that publish an order put the industry totals (banks' net-of-interest, utilities' operating revenue)
**ahead of** the contract concepts, because the contract concept can be one component. They disagree
on the long tail: FAC maps ~79 concepts to revenue including obvious components; edgartools stops at
four totals and then falls to labels. And **none of the three takes the largest** of several concepts,
as this reader does: they take the first in a fixed order. The largest-of rule is this screener's own
choice (2026-10-15) - it protects against a component winning where a total is also filed, which is
the failure both orders are designed around, so the two approaches aim at the same thing.

## 3. The rule, written before the count

**Committed with an empty measurement before the concept list was run** (the script's `ADMITTED`
is filled in this same commit; its first run with a list is the next commit's).

A us-gaap concept is added to the reader's revenue family only if all three hold:

- **R1, a total by definition.** The taxonomy's definition describes the entity's total (or total
  operating) revenue, not a named part of it (a product, a fee, the regulated part).
- **R2, two standardizers.** Both FAC and edgartools read it as total revenue - FAC by mapping it to
  `fac:Revenues`, edgartools by listing it among the totals searched before contract revenue.
- **R3, current.** Not deprecated in the current taxonomy: the reader's horizon is the last four fiscal
  years, all after 2018.

Applied to every concept either standardizer names as a total (not to a list of stocks):

| Concept | R1 | R2 | R3 | |
|---|---|---|---|---|
| `RegulatedAndUnregulatedOperatingRevenue` | yes - "total amount of operating revenues" | yes - FAC 12; edgartools stage 1 | yes | **admitted** |
| `GrossInvestmentIncomeOperating` | yes (a BDC's top line) | no - edgartools only | yes | not admitted |
| `OperatingRevenue` | - | no - edgartools only; not found as a us-gaap element in FAC | - | not admitted |
| `SalesRevenueServicesNet`, `RealEstateRevenueNet`, `InterestAndDividendIncomeOperating`, `RevenueMineralSales`, `FinancialServicesRevenue`, `UtilityRevenue` and the rest of FAC's tail | mixed; many are components | no - FAC only | mixed | not admitted |
| `OilAndGasRevenue`, `ElectricUtilityRevenue` | - | no - FAC only | no (deprecated 2018, second-hand) | not admitted |

So the rule admits **one** concept. Said plainly: this session knew before writing the rule, from the
2026-12-22 note, that DTE and XEL file under it - the rule was not written blind to that concept, but
it was written without a count of who it changes, and from criteria a sceptic can check against the
three sources; the count follows, and anything else it moves is measured, not assumed. The six concepts
the reader already holds are not re-judged here (section 6).

**Criteria, all pre-written; failing any one is REFUSED, with no other concept or tolerance tried
as a near miss:**

- **P1, the right line.** Every stock whose latest fiscal-year revenue the concept fills or changes,
  and which passes the fragment guard, is within **5%** of Yahoo's last served Total Revenue for its
  latest fiscal year (run `d6b47dd892a7`, 2026-12-07, the last published run before the outage).
- **P2, no harm to a filled stock.** No stock that already had a current revenue figure
  (`totalRevenue` or `totalRevenue_annual`) has it changed by more than 0.5%, unless the new figure is
  closer to Yahoo's than the old.
- **P3, an ordinary day.** Against the run's own ranking: Spearman of composites >= 0.993, new top-25
  names <= 2, top-25 names falling below 40: none, median rank move <= 7, 90th percentile <= 26 (the
  bounds of the 2026-12-08 note's C2).
- Reported, not a criterion: each changed stock's rank and Growth / Valuation / Quality scores, the
  composite's correlation with each category before and after, and any stock the guard empties.

## 4. The measurement

`research/measurements/2026-12-26-revenue-concepts.py` (output `.json` beside it), on the 2026-12-25
run, controls K1-K3 exact (section 1). SEC `frames` for the admitted concept (CY2023-CY2025 annual,
CY2025Q3) name **eight** of the run's tickers as filers: AWK, D, DTE, DUK, LNT, NEE, SRE, XEL. Only
those can be changed by admitting it; their `companyfacts` gave 1,341 rows of it.

**A defect in the first run, corrected before reading the criteria.** The first run (committed
`research: revenue-concepts first run`) read each company's own SEC record only. Production's refresh
also follows a filing gap to the co-registrant's record (`sec_fundamentals._facts_filed_under_a_co_
registrant`, 2026-11-18): a utility's 2026 10-Qs sit under its subsidiary's CIK. So for SRE the first
run paired a 2025 quarter of the total with a 2026 quarter of a component (revenue growth 9.9% ->
-3.8%), which is not what production would read. The second run follows the co-registrant exactly as
production does (8 rows each for D, DTE, DUK, LNT, NEE, SRE). Neither the concept list nor any
criterion was changed; the first run's figures are in the commit for comparison. The results below are
the second run's.

**Six stocks change** (D and LNT file the concept but their figures do not move: the reader already
reads an equal or larger figure for them):

| Stock | Before (filed, six concepts) | After | Yahoo, 2026-12-07 | Revenue growth before -> after (Yahoo's quarters) |
|---|---|---|---|---|
| DTE | **no revenue** | FY $15.814B, TTM $16.665B | FY $15.814B | none -> 5.7% (3.727 / 3.527 = 5.7%) |
| XEL | **no revenue** | FY $14.669B, TTM $14.873B | FY $14.669B, TTM $14.873B | none -> 6.6% (6.6%) |
| NEE | FY $25.800B, TTM $26.900B | FY $27.412B, TTM $28.825B | FY $27.412B, TTM $28.825B | **9.5% -> 1.7%** (1.5%) |
| SRE | TTM $12.538B | TTM $13.592B | TTM $13.592B | **9.9% -> 1.3%** (1.3%) |
| DUK | FY $31.741B, TTM $33.297B | FY $32.237B, TTM $33.812B | FY $32.237B, TTM $33.812B | 8.6% -> 6.6% (6.6%) |
| AWK | FY $5.121B, TTM $5.321B | FY $5.140B, TTM $5.343B | FY $5.140B, TTM $5.343B | 3.3% -> 3.9% (4.1%) |

**Every figure the concept fills or changes equals Yahoo's own pre-outage figure** - fiscal year and
twelve months to the dollar, growth quarters within 0.3%. (DTE's Yahoo twelve months on 12-07 was its
fiscal year; the filed figure runs to September 2026, the later period.) And it shows something the
note did not set out to find: **for four stocks the reader is reading a part of the company today**.
NEE's twelve months are 6.7% short and SRE's 7.8%, because on their 2026 10-Qs the largest of the six
concepts is the contract-revenue line, a component; and their revenue growth on the live page compares
that part across quarters - 9.5% and 9.9% where the companies' totals grew 1.7% and 1.3%.

**The criteria:**

- **P1 - passes.** DTE, XEL, NEE, DUK, AWK fiscal year after / Yahoo = 1.0000 each; none fails the
  fragment guard.
- **P2 - passes.** Four filled stocks change by more than 0.5% (NEE, SRE, DUK; AWK by 0.4% FY, 0.4% TTM)
  and each new figure is closer to Yahoo's than the old - equal to it.
- **P3 - passes.** Spearman 0.99988 (>= 0.993); new top-25 names 0; top-25 names below 40: none; median
  rank move 0 (<= 7); 90th percentile 1 (<= 26). Largest move DTE #304 -> #350, now scored on all four
  revenue metrics (Growth 72.5 -> 52.5: its Growth was its two other metrics alone, shared up).

Reported: coverage, EV/sales 439 -> 441 stocks, revenue growth 484 -> 486, 3-year growth 477 -> 479,
Beneish 409 -> 411. Ranks: XEL #456 -> #455, NEE #446 -> #449, SRE #481 -> #484, DUK #61 -> #61,
AWK #240 -> #238. Exposure of the composite to Growth -0.0449 -> -0.0398; every other category within
0.0011.

## 5. Proposal

**Proposal status: ACCEPTED 2026-12-27, built** - `RegulatedAndUnregulatedOperatingRevenue` added to the filed-revenue reader's concept family, by rule R1-R3 of section 3; P1-P3 all pass. Decided by the weekend 06:00 session (not the author), section 7.

What building it means, for the session that decides it:

1. `sec_fundamentals.FACT_CONCEPTS` gains the concept (the weekly refresh downloads it, and follows
   co-registrants for it as for every other concept). `facts.parquet` was refreshed 2026-12-18, so the
   first run after 2026-12-25 refreshes it.
2. `pit_record.C["revenue"]` and `filed_revenue.REVENUE` gain it together (`tests/test_filed_revenue.py`
   pins them equal). **`pit_record.py` is a `RESULT_PATHS` file**: the edit stales every ledger row -
   budget `python scripts/rerun_experiments.py --jobs 4` and `python v2_experiments.py report` in the
   same session. The backtest's cached months keep the six-concept reading until the next rebuild made
   for another reason (like the dividends tag and the GICS-inside-`compute_metrics` item).
3. A `METHODOLOGY_CHANGELOG.md` entry - evidence: section 2's three sources; expected effect: section 4.
   `kpis.methodology_version` does **not** move by itself: under the switch it is the config hash folded
   with the fixed `filed_revenue.VERSION_TAG` (`versioned`, read 2026-12-26), and `config.yaml` is
   unchanged. Bumping the tag (say `"revenue:sec-filings:2"`) would name the change in the version; the
   ranking moves far less than the bot's input gates allow (Spearman 0.9999), so it is not needed to
   publish - the builder decides, and says so in the entry.
4. A test that a utility filing only the concept gets revenue, and that a stock filing both a component
   and the concept reads the concept (the largest-of rule already does this; pin it).
5. `ENGINE CHANGED` at gate 5 is expected; grep the tests for `NO_CURRENT_NOTE` stocks named as DTE or XEL.

**Against, for the reader to weigh:** it matters only while Yahoo serves no revenue (17 days so far; the
switch-back bound is in the 2026-12-10 changelog entry), and it costs a ledger rerun. **For:** two
stocks are scored with no revenue and four with a wrong one - NEE's and SRE's revenue growth are off by
eight points - on a page that has run on filed revenue every day since 2026-12-10.

## 6. Not decided here

- **The six concepts already held.** By edgartools' grouping, `SalesRevenueGoodsNet` and the contract
  concepts are components that a total should outrank, and the largest-of rule only outranks them when
  the total is among the concepts read - which is exactly how NEE and SRE went wrong. Whether a fixed
  order (total concepts first, as both standardizers do) should replace "largest" is a separate
  question with its own measurement; nothing here changes the rule.
- **APA**: none of the three sources' totals would rescue it; it files no us-gaap revenue concept since
  2021 (2026-12-22 note). It stays without revenue and the page says why.
- `GrossInvestmentIncomeOperating` (one standardizer) - no S&P 500 company is a BDC; not measured.

## 7. Decision (2026-12-27, weekend 06:00 session - a reader who did not write sections 1-6)

**ACCEPTED and built.** What this reader checked, beyond reading the note:

- **The measurement reproduces.** `research/measurements/2026-12-26-revenue-concepts.py` re-run:
  output byte-identical to the committed `.json`, controls K1-K3 exact.
- **The sources say what the note quotes.** edgartools' `_get_revenue` (fetched from `main` again)
  searches `['Revenue', GrossInvestmentIncomeOperating, RevenuesNetOfInterestExpense,
  RegulatedAndUnregulatedOperatingRevenue]` before contract revenue, with the comment quoted in
  section 2; Calcbench's element page gives the definition and the two children as quoted.
- **The inventory had a gap the measurement could not see, and it is empty.** The note found filers
  through four frames (CY2023-CY2025 annual, CY2025Q3). Production downloads the concept for every
  stock, so a company filing it only in another period would change unmeasured. Nine more frames
  (CY2022, CY2023Q4, CY2024Q4, CY2025Q1, Q2, Q4, CY2026Q1-Q3) name no run ticker outside the eight:
  `research/measurements/2026-12-27-revenue-concepts-second-reader.py` / `.json`.
- **The rule is a definition, not a fit.** R1 and R2 are checkable without the screener's data, the
  admitted concept is the parent of the regulated line the 2026-12-22 note declined, and P1 compares
  with an independent source (Yahoo before the outage), which every changed figure equals exactly.
  The "Against" in section 5 (it matters only while Yahoo serves no revenue, and costs a ledger rerun)
  weighs less than four stocks scored on a part of their revenue every day the switch is on.

Built as section 5 lists: `filed_revenue.REVENUE`, `pit_record.C["revenue"]`,
`sec_fundamentals.FACT_CONCEPTS`, and `sec_crosscheck.REVENUE` (so the note compares the run's figure
with the same family); `VERSION_TAG` -> `revenue:sec-filings:2`; three tests; changelog 2026-12-27;
ledger rerun. Section 6's question (a fixed order instead of "largest") stays open.

## Sources

- Hoffman, C. / XBRL US, *Fundamental Accounting Concepts*, concept map "ConceptMap_General", 2016
  version: https://xbrlsite.azurewebsites.net/2016/conceptual-model/reporting-scheme/us-gaap/fac/Rules_Mapping/ConceptMap_General-mapping.html ;
  current version: https://accounting.auditchain.finance/reporting-scheme/us-gaap/fac/Rules_Mapping/ConceptMap_General-mapping.html (both read, 2026-12-26).
- edgartools (D. Gunning, open source), `edgar/xbrl/standardization/concept_mappings.json` and
  `edgar/financials.py` `_get_revenue`, branch `main` as of 2026-12-26: https://github.com/dgunning/edgartools (read).
- XBRL US, "Revenue" data-quality guidance: https://xbrl.us/data-rule/guid-revenue/ (read).
- Calcbench element page, `RegulatedAndUnregulatedOperatingRevenue` (label, definition, children):
  https://www.calcbench.com/element/RegulatedAndUnregulatedOperatingRevenue (read). The FASB taxonomy
  viewer (https://xbrlview.fasb.org) is script-only - **not read**; the 2018 deprecation of
  `ElectricUtilityRevenue` / `OilAndGasRevenue` is second-hand (agent, from Calcbench) - **not read**.
- SEC EDGAR `frames` and `companyfacts` APIs, fetched 2026-12-26, one request a second; cached in the
  gitignored `data/sec/revenue_concepts/`.
