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
