# Commodity exposure inside a sector-relative score: neutralise, adjust, or disclose?

**Date:** 2026-12-14 (Monday, 06:00 scheduled session). **Kind:** research - literature and documented
practice, plus one descriptive measurement of the published ranking. **Changes the score:** no.
**Asked by:** `plan/industry-view.md` queue item 5 and `research/2026-12-13-commodity-ties.md` section 7
question 1, behind the owner item of 2026-12-13 (*"i just bought a stock (APA and CF), because it
looked good from this screeners standpoint, however i did not realize those are very closely
alligned with commodities like oil"*).

## 1. The question, made specific

The screener ranks every metric **within its GICS sector** (`factor_engine.compute_sector_percentiles`;
`config.yaml` `sector_neutral.gics_level: 'Sector'`, whose comment says industry-level neutrality is
not implemented). Nothing in the eight categories reads a commodity price. So an oil producer is
compared with the other members of "Energy" - refiners, pipelines, oilfield services - and its
valuation, momentum and revisions move with oil while its neighbours' move less.

Three things a screen can do about that, and the question is which the evidence supports:

- **(N) Neutralise** it in the score: rank within industry instead of sector, or regress commodity
  beta out of the composite, or cap the industry's weight in the ranking.
- **(A) Adjust the inputs**: value a commodity producer on normalised / mid-cycle earnings or
  commodity price, as valuation practice does.
- **(D) Disclose** it beside the score and leave the score alone - what the 2026-12-13 work does
  (settled row "ctx").

Rule 4 applies: nothing here may rest on this system's own IC or the backtest. Section 5 is a
description of what the ranking holds today, not a return.

## 2. What the screener does now

- **Groups.** Every metric is ranked within `(Sector, size band)` - today one band, so within the 11
  GICS sectors (19 to 82 stocks each) - and a group with fewer than `SECTOR_MIN_PEERS` = 10 valid
  values falls back to the band (`factor_engine.compute_sector_percentiles`). The composite is
  cardinal and ranked across the whole universe; there is **no sector cap on the ranking**
  (`max_sector_concentration: 8` binds only `portfolio_constructor`, which the page no longer shows).
- **Inputs.** Valuation reads trailing figures (FCF yield 45, EV/EBITDA 25, earnings yield 20,
  EV/sales 10). Nothing is normalised over a cycle. "Against its own five years" (Before you decide,
  `valuation_history.py`) shows the stock's present multiple against its own history - context only.
- **Disclosure.** Since 2026-12-13 a stock with a researched link says so on the first screen of its
  sheet and on the What moves this stock card, with the measured weekly share beside it.

## 3. The literature

**3.1 The industry part of value carries risk, not return - the case for finer groups.**

- **Novy-Marx (2013)**, "The other side of value: The gross profitability premium", *JFE* 108(1):1-28,
  doi:10.1016/j.jfineco.2013.01.003. Read in full (author's June 2012 version; page numbers below
  are that file's). US stocks ex-financials, July 1963 - December 2010, Fama-French 49 industries.
  Table A.10: HML earns 0.40%/month (t 3.25, Sharpe 0.47); its industry-hedged version 0.36 (t 6.09,
  Sharpe 0.88); the industry hedge itself 0.04 (t 0.65); sorting on industry-average book-to-market
  0.07 (t 0.51); within-industry and hedged 0.42 (t 6.67, Sharpe 0.97). In his words (pdf p. 43,
  checked against the file): *"While contributing only 10% (0.04/0.40) of HML's average excess
  returns, industry exposure drives 80% of the factor's variation."* The same holds for
  profitability: 34% of the return, over 80% of the variation.
  **Against reading too much into it** (pp. 39-40, 42): industry-adjusted value and momentum *"do not
  ... generate higher average returns. Their improved performance is driven by a reduction in the
  strategies' volatilities."* The gain is risk, not return - and it is a long-short, all-stock result.
- **Cohen, Polk & Vuolteenaho (2003)**, "The value spread", *JF* 58(2):609-641,
  doi:10.1111/1540-6261.00539. Read in full. 1938-1997. Journal p. 624, checked against the file:
  *"roughly 80 percent of the information in the raw BE/ME ratios concerns the firm's behavior
  relative to its industry, while only the remaining small percentage is informative about the
  industry as a whole."* Table III: the one-year return coefficient on the industry component is
  0.0055 (s.e. 0.0031) against 0.0214 (0.0058) within industry, and industry valuation gaps persist.
- **Asness, Porter & Stevens (2000)**, "Predicting stock returns using industry-relative firm
  characteristics", AQR / SSRN 213872 - **not read** (abstract only; SSRN refused). 1963-1998. Within-
  industry book-to-market and cash flow-to-price are "reliably priced" with "more precise estimates".
  The two papers above describe its finding as the value effect being "primarily intraindustry".

**3.2 The industry part of momentum does earn a return - the case against.**

- **Moskowitz & Grinblatt (1999)**, "Do industries explain momentum?", *JF* 54(4):1249-1290,
  doi:10.1111/0022-1082.00146 - **not read** (abstract only): industry momentum "captures these
  profits almost entirely, except for 12-month individual stock momentum".
- Novy-Marx (2013) Table A.10 again: momentum's industry hedge earns 0.17%/month (t 2.37), and a sort
  on industry momentum 0.54 (t 3.50). Ranking momentum within a group gives that part up; ranking
  within sector already gives up the part between sectors (registry note on `momentum-12-1-only`).

**3.3 Is commodity exposure itself priced? Yes - with a sign that flipped.**

- **Boons, de Roon & Szymanowska**, "The price of commodity risk in stock and futures markets"
  (2014; earlier SSRN 1785728 "The stock market price of commodity risk"). **Only the conference
  slides were read** (EFMA Rome, 2014, 29 slides); the paper was not obtained and its publication was
  not confirmed. CRSP stocks sorted on a 60-month beta to a 33-commodity index. High-minus-low
  commodity beta, % a year (slide 13, checked against the file): all stocks **-8.11\*** before 2004
  (Fama-French-Carhart alpha -11.66\*), **+12.08\*** after (alpha +10.90\*); largest-size quintile
  -7.68\* and +11.85\*. The spread survives within industries (slide 24). For energy the change across
  the break is 17.4 (t 2.30; slide 25). The authors tie the flip to commodity futures opening to
  investors around 2004. The post-2004 window is seven years.
- **Driesprong, Jacobsen & Maat (2008)**, "Striking oil: Another puzzle?", *JFE* 89(2):307-327,
  doi:10.1016/j.jfineco.2007.07.008. Read: the 2003 working paper (ERIM ERS-2003-082-F&A), not the
  published tables. Monthly, 1973-2003: last month's oil change predicts the market's return
  (US -0.086, t -3.57), in both halves of the sample - a market-timing effect, not a cross-sectional
  one, and **weakest in oil stocks** (E&P -0.02, t -0.49; Table X). No evidence it is oil price risk
  (fn. 11).
- **Jones & Kaul (1996)**, "Oil and the stock markets", *JF* 51(2):463-491 - **not read**: US and
  Canadian reactions to oil shocks "can be completely accounted for" by their effect on cash flows.
- **Kilian & Park (2009)**, "The impact of oil price shocks on the U.S. stock market", *IER*
  50(4):1267-1287, doi:10.1111/j.1468-2354.2009.00568.x - **not read** (abstract): the stock market's
  response depends on what caused the oil move - a global-demand rise lifts both, an oil-specific
  demand shock lowers stocks. One oil beta mixes shocks of opposite sign.
- Chiang, Hughen & Sagi (2015, *JF* 70(2):769-804) and Moore & Velikov (2024, *RAPS* 14(2):274-309)
  report priced oil factors and slow processing of oil news - **not read**, abstracts only.

## 4. Documented practice

- **Risk models measure it through industries.** MSCI Barra *USE4 Methodology Notes* (Menchero, Orr
  & Wang, 2011; read in a mirrored copy, relevant sections): no oil or commodity factor; 60 GICS-based
  industry factors carry it, among them an oil and gas exploration industry; style factors are
  estimated industry-neutral - *"pure style factor portfolios have net zero weight in every industry"*
  (section 3.1, as reported by the reader; not checked against the file). Northfield's macro model
  lists oil as a factor (2005 slides, second-hand) and warns its loadings are estimated with error and
  may not be stationary. Two Sigma's *Factor Lens* (2018, read in part) has a Commodities factor, used
  to analyse a portfolio, not to score a stock.
- **Index providers score within sector and fix sector weights.** *MSCI Enhanced Value Indexes
  Methodology* (June 2017, checked against the file): the composite value z-score is standardised
  *"within each sector"*, winsorised at +/-3, and the weights are then set so *"the weight of each
  sector ... is equated with the weight of that sector in the Parent Index."* MSCI's standard *Quality
  Indexes* (May 2025, read in part) are not sector-relative, and their earnings-variability input
  penalises commodity producers directly; a separate sector-neutral variant exists.
- **Quant managers on what sector-agnostic value did in 2022.** MSCI Quick Take (Gupta, "The value of
  a sector-based perspective", 19 July 2022): sector-agnostic value "resulted in a large overweight to
  financials and energy", with deeper drawdowns and more value traps; sector-relative scoring alone
  "still resulted in sizable sector tilts"; sector-relative *and* sector-neutral "derived the value
  premium without taking on the outsized risks". Acadian ("Growth versus value: end of an era?", Nov
  2022): a simple value portfolio's 2022 return was "almost entirely" a long-energy, short-technology
  sector bet; 2010-2021, industry allocation was 92% of its return. CFA Institute *Enterprising
  Investor* (Simonian, 31 March 2023): energy "helped drive Value, Momentum, and Low Investment".
  These three were read as web pages; none publishes its data.
- **Valuation practice adjusts the inputs.** Damodaran, *Investment Valuation* 3rd ed. (2012), ch. 22
  (read in part, checked against the file): *"for commodity firms, where cyclical movements in commodity
  prices can affect earnings, we argue for the use of normalized earnings"*; three choices - a futures
  price, a "normalized commodity price ... the average price of the commodity over a cycle", or today's
  price plus an option; and without an adjustment a multiple implies **undervaluation at the trough and
  overvaluation at the peak** (p. 639, checked: *"a significant overvaluation at the peak of a
  boom"*), and the same holds for multiples: *"when adjustments are not made, you are implicitly
  assuming normalization of earnings"* (p. 627, checked). **His own objection** (*Little Book of Valuation*,
  commodity chapter, read): a normalised price makes a valuation "reflect our commodity price views as
  much as ... our views on the company"; "the safest way ... is to use market-based prices". Peter
  Lynch's rule that a low P/E on a cyclical often marks the end of the good years (*One Up on Wall
  Street*, 1989) is practitioner folklore here - **not read**, from summaries.
- **No source found subtracts an estimated commodity beta from a stock's score.** Not in a risk model,
  an index rule or a manager's paper. It is measured and reported, or held flat through sector weights.

## 5. What the published ranking holds today (measured, descriptive)

`research/measurements/2026-12-14-commodity-exposure-in-the-ranking.py`, on the payload the
2026-12-14 02:00 run published (`run_timestamp` 2026-12-14T02:00:04). "Linked" is a researched link
in `industry_links.json` (the industry's, or the company's own where it is pinned apart);
"revenue-side" is a link whose role is `sells` - the company sells the commodity. The crude-oil share
is `ctx.tie`: the signed share of the stock's weekly moves crude oil's explained over 52 weeks, the
market's move taken out of both (`research/2026-12-13-commodity-ties.md` section 2).

**5.1 The top of the ranking is commodity sellers.**

| | Any link | Sells the commodity |
|---|---|---|
| Universe (498) | 149 (29.9%) | 32 (6.4%) |
| Top 10 | 6 (60%) | **6 (60%)** - APA, MPC, VLO, MU, SNDK, CF |
| Top 25 | 14 (56%) | 8 (32%) |
| Top 50 | 22 (44%) | 10 (20%) |
| Top 100 | 32 (32%) | 16 (16%) |

Revenue-side commodity names are 6.4% of the universe and 60% of the top ten: oil (APA), refined
products (MPC, VLO), memory chips (MU "memory chips", SNDK "NAND flash memory" - each pinned by its own link) and nitrogen
fertiliser (CF). Energy is 21 of 498 stocks (4.2%) and 5 of the top 25 (20%).

**5.2 Inside Energy the composite is close to an oil-tie ranking.** Spearman correlation, across the
19 Energy stocks with a crude-oil share, between that share and each score:

| Valuation | Quality | Growth | Momentum | Risk | Revisions | Size | Investment | **Composite** |
|---|---|---|---|---|---|---|---|---|
| +0.72 | +0.38 | +0.01 | +0.65 | +0.42 | +0.76 | -0.36 | +0.56 | **+0.74** |

The sector's order by rank: E&P and refiners on top (APA 2, MPC 5, VLO 6, PSX 11, EOG 19), then the
integrated majors (CVX 76, XOM 244), with oilfield services and midstream at the bottom (HAL 339, TRGP
393, SLB 440, OKE 446, KMI 479, BKR 487, WMB 492). With n = 19 and an industry structure underneath,
this is not a test of anything; it says that **within "Energy" the score is sorting industries by how
much they gained from the oil price this year**, which is what a sector-level comparison does when
one sector holds industries with different commodity betas.

Elsewhere the sign differs: in Industrials the 13 stocks with a crude share (the airlines, tied against oil, among
them) show Valuation -0.77 and Risk +0.92 against the share, composite -0.16;
in Materials (7) the composite is +0.18. Small samples, quoted only to show that the Energy figure is
not a general property of the method.

**5.3 What this does and does not show.** It shows the ranking's present exposure. It does not show
the exposure is wrong - a cheap, rising, upgraded oil producer may be exactly what the factor
literature says to buy - and it says nothing about returns (rule 4).

**5.4 How big the industries are.** The run's industry field (the source's, 113 values; not GICS):

| Members | Industries | Stocks they hold |
|---|---|---|
| >= 5 | 41 | 342 of 497 (69%) |
| >= 8 | 18 | 211 (42%) |
| >= 10 | 9 | 133 (27%) |
| >= 15 | 4 | 72 (14%) |

Energy's industries: E&P 9, midstream 4, refining 3, equipment & services 3, integrated 2. **Under
the screener's own floor of 10 peers, not one Energy industry could be ranked within itself.**

## 6. Where academia and practice disagree, and why

- **How fine the group.** The papers say value's information is ~80% within industry and its
  industry part is mostly unpaid variance (Novy-Marx; Cohen-Polk-Vuolteenaho), using ~48-49
  industries over the whole market. Barra follows them (60 industries, styles industry-neutral).
  The index providers stop at **sector** (MSCI Enhanced Value) and hold sector weights at the
  parent's. The reason is arithmetic, not doctrine: an index of a few hundred large companies has
  too few names per industry to standardise within, and a sector weight is a constraint a client can
  read. The screener is in the index providers' position - section 5.4 is the arithmetic.
- **Whether to touch the inputs.** Valuation practice normalises a commodity producer's earnings or
  price over a cycle (Damodaran ch. 22); no factor index or academic factor does. Academia ranks on
  reported figures for replicability; practitioners valuing one company can afford a judgement about
  the cycle, which Damodaran himself warns is a commodity-price view in disguise.
- **Whether the exposure is a premium to harvest or a risk to hedge.** Boons et al. find it priced,
  inside industries, in large stocks - but with a sign that flipped around 2004. Practice does not
  score it either way; it measures it (Barra's industries, Northfield's oil factor, Two Sigma's
  commodity factor) and reports it.

## 7. The three options, against the evidence

**(N) Neutralise in the score.**
- *By commodity beta* (regress it out of the composite): **not supported.** No practitioner source
  does it; the one cross-sectional study that prices commodity beta finds the price changed sign
  (Boons et al.), and a single oil beta mixes shocks with opposite effects on stocks (Kilian & Park).
  It would also need the weekly tie to be stable, which nothing here has shown
  (`research/2026-12-13-commodity-ties.md` section 4).
- *By ranking within industry*: **supported for Valuation in the literature, not workable here.**
  With the screener's 10-peer floor, every Energy industry falls back to the sector (section 5.4),
  so the change would leave APA, MPC and VLO exactly where they are. GICS *industry* would not help
  either: GICS puts E&P, refiners, pipelines and the majors in one industry (Oil, Gas & Consumable
  Fuels) and separates them only at sub-industry. Lowering the floor to rank 3 refiners against each
  other trades a commodity tilt for noise. And for Momentum the literature points the other way
  (section 3.2): the industry part pays.
- *By capping a sector in the ranking*: MSCI's practice, but for an index - a portfolio. The page
  publishes a ranked list and refuses to be a portfolio (the Model Portfolio decision, 2026-08-26).
  A sector cap belongs to whoever builds the portfolio: `portfolio_constructor` already caps 8 a
  sector, and the trading bot's rules are its own repo's.

**(A) Adjust the inputs (normalised earnings).** The standard in valuation practice and the one
option aimed at the actual trap - a trailing yield is highest when a producer's earnings peak. Two
things stop it today: it needs a cycle of each company's history the live run does not keep (the
2026-10-15 top-five audit reached the same point for APA), and every normalisation imports a view of
the commodity's "normal" price. Worth its own Monday - section 10.

**(D) Disclose.** **Supported by every practice source**: risk models and portfolio lenses measure
the exposure and report it. What the 2026-12-13 work shows is the right half of it - which stocks,
which commodity, the measured share. What it does not yet say is the point Damodaran makes and the
owner ran into: **the score's Valuation reads the past twelve months, and for a company that sells a
commodity those figures rise and fall with its price**, so a high Valuation score on such a stock is
partly a statement about the commodity's year.

## 8. Conclusion

**No change to the score.** Commodity exposure stays disclosed beside it (settled row "ctx"). The
evidence does not support neutralising it in the score by beta (unstable sign, no practitioner does
it), industry-relative ranking cannot reach it in a 500-stock universe (section 5.4), and a sector cap
belongs to a portfolio, not to a ranking. The trap the owner met is real and documented - at a
commodity peak a trailing valuation flatters the producer - and the evidence-backed response today is
to say so where the link is shown.

**Proposal status: ACCEPTED and BUILT 2026-12-14 (13:00 session), reworded** - see section 8.1. The
proposal as written: on the What moves this stock card, for a stock with a revenue-side link
(`r: "sells"`), add one sentence: *"Its Valuation score reads the past twelve months' earnings and
cash flow, which rise and fall with this price."* Register it in `claims.py` against the code that
makes it true (`config.yaml` Valuation metrics: FCF yield, EV/EBITDA, earnings yield, EV/sales, all
trailing), and take one sentence off the card to pay for it (owner, 2026-12-09). The decider should
check: (a) the statement is true of every Valuation metric with weight, banks included (P/B is not a
flow - banks have no revenue-side commodity link today, but say so); (b) 32 stocks carry such a link
today (section 5.1), so the sentence appears on 32 sheets; (c) the words, read against "Bars show how
prices moved, not why", say nothing a reader could take as advice (`advice_terms_in`); (d) the 32
are 13 Energy, 8 Materials, 3 merchant power producers (VST, NRG, CEG), 2 memory makers, and eight
whose link is a part of the business, not most of it - Home Depot and Lowe's (lumber "a staple
product"), Weyerhaeuser, Casey's (gasoline, "most of its revenue"), Waste Management and Republic
(recycled materials). "Rise and fall with this price" is too strong for Home Depot, Lowe's and the two
waste haulers; the decider should either limit the sentence to links whose own words say the
commodity is most of revenue, or soften it - and say which, with the per-link reasoning.

### 8.1 Decision (2026-12-14, 13:00 scheduled session - a reader who did not write the proposal)

**Accepted, with the sentence reworded.** Built in `generate_dashboard.movesCard`, claim
`context.sells_valuation`, tests in `tests/test_industry_view_page.py`. The card now reads, once,
after the industry rows: *"Its Valuation score reads its latest year's revenue, earnings and cash
flow, so a strong year for what it sells can raise that score."* The four checks:

- **(a) True of every weighted Valuation metric?** Yes for the generic profile: FCF yield (45),
  EV/EBITDA (25), earnings yield (20), EV/sales (10) are each a trailing-twelve-month flow over
  enterprise value or market cap (`metric_lineage.LINEAGE`), none averaged over a cycle. The proposed
  "earnings and cash flow" left out EV/sales, a **revenue** multiple - so "revenue" was added. "The past
  twelve months" became "its latest year" because the filings route for revenue
  (`filed_revenue.wire`, on only when Yahoo serves none) reads a fiscal year; "latest year" is true of
  both. **Banks:** their profile is P/B 60 and earnings yield 40, and P/B is a balance, not a flow, so
  the sentence would be false for one. None of the 32 is a bank today, but that is the day's data
  (row "premise->red"): the card checks `flags.is_bank` itself, and a test sets the flag both ways.
  `test_the_valuation_the_sentence_describes_is_flows_over_the_latest_year` fails if a non-flow metric
  gains generic Valuation weight.
- **(b) 32 sheets.** Confirmed on the 2026-12-14 payload: 32 stocks carry a `sells` link (13 Energy,
  8 Materials, 3 power producers, 2 memory makers, HD, LOW, WY, CASY, WM, RSG).
- **(c) Advice language.** The proposal's implied consequence - that a peak year makes the stock "look
  cheap" - cannot be said: "cheap" is in `stock_summary.BANNED_TERMS`. "Can raise that score" says what
  the arithmetic does, about the score, not the stock. `advice_terms_in` finds nothing in it ("sells"
  is not "sell" on a word boundary); asserted in the test.
- **(d) Too strong for HD, LOW, WM, RSG?** "Which rise and fall with this price" asserted the strength
  of each link, and for a retailer whose lumber is "a staple product" or a hauler that "earns more from
  the recyclables ... when recycled-material prices rise" it said more than the source. **Softened, not
  limited:** the new sentence states only what the *score* does with the figures and leaves the
  strength to the sourced sentence printed above it on the same card ("Revenue is the price of the oil
  it produces" for APA; "swings in its price move revenue and margins" for HD). "Can raise" is true for
  all 32: each link's own sentence says revenue, earnings or margins move with that price, and every
  weighted Valuation input is one of those flows. Limiting to "most of revenue" was rejected because
  it needs a judgement per link that the links do not record (only Casey's and a few others say
  "most"), and a 33rd link would need it made again.
- **Paid for** (owner, 2026-12-09): the gloss's "from filings and agency sources" was cut - every link
  already prints its source by name with a link. Card words for a selling stock: +24 for the sentence,
  -5 for the cut.

Looked at on the live payload at 1440 and 375px (APA, HD, and JPM, which shows no sentence): the
sentence sits after the industry row, above "How this is worked out"; APA's sheet at 375px 5,738px after (before not measured; the change is about three lines at that
width).

## 9. What was and was not read

Read in full or in the relevant part, and checked against the file by this session: Novy-Marx 2013
(working paper), Cohen-Polk-Vuolteenaho 2003, the Boons et al. slides, MSCI Enhanced Value 2017,
Damodaran ch. 22. Read by a sub-agent, not re-checked: Driesprong et al. 2003 working paper, MSCI
Quality 2025, USE4 notes (mirror), Two Sigma Factor Lens, MSCI Quick Take 2022, Acadian 2022, CFA
Enterprising Investor 2023, Damodaran's Little Book chapter. **Not read** (abstract or second-hand):
Asness-Porter-Stevens 2000, Moskowitz-Grinblatt 1999, Jones-Kaul 1996, Kilian-Park 2009, Chiang-
Hughen-Sagi 2015, Moore-Velikov 2024, the Boons et al. paper itself, Northfield's documentation,
Axioma, Research Affiliates, Lynch 1989, the CFA curriculum. A sub-agent also reported that
"Fact, fiction, and value investing" (Asness et al. 2015) has **no** passage on industry-neutral value,
contrary to the brief it was given - do not cite it for that.

No research-engine experiment is registered. Testing industry-relative ranking on backtest v2 would
need a new transform kind in a `v2_experiments.RESULT_PATHS` file, which stales all 32 ledger rows
(CLAUDE.md priority 3), and its number would be a backtest observation, not evidence (rule 5) - for a
question section 5.4 already answers for this universe.

## 10. Left open

- **Normalised earnings for commodity producers** - a Monday: the literature on cyclically adjusted
  earnings in the cross-section (e.g. the long-term P/E work - not yet read), how Damodaran's
  normalised-margin route would be built from the filings the screener already caches
  (`data/sec/`), and whether it can be done without importing a commodity-price view.
- **Re-read section 5 in a year in which oil falls.** The +0.74 inside Energy is one year's reading
  in which crude rose about 43% (`research/2026-12-13-commodity-ties.md` section 2). The measurement
  script reruns on any published payload.

