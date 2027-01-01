# Factor Lab - the research behind the screener, rerun

**Created 2026-10-12 (owner-run).** Owner, that evening, after reading about a set of agents that
turned a reading list of papers into a browser lab where readers rerun the experiments: *"this is
something i read today and thought it was a really good idea ... i think it would be really cool"*,
then: *"do whatever you think would improve these tools please! just keep looking for improvements,
then have also make a plan for the nightly sessions to dig even deeper!"*

This file is that plan. The first experiment shipped the same night; the queue below is the
nightly sessions' work.

## What it is

`lab.html` (public, linked from the methodology) takes a paper the screener cites, reproduces its
headline result from data anyone can download, publishes how far the reproduction lands from the
paper, and lets a reader change the conditions in the browser.

Why it belongs here: the screener's methodology rests on published research and its backtest is
benched until 2027-02-11 (CLAUDE.md rules 4-5). Until now a student had to take each citation on
trust. The lab turns "we cite it" into "rerun it" - which is the credibility the tool sells and
the teaching the investment-club audience needs.

## The four parts every experiment shows

Taken from the idea as the owner read it, and the same discipline as `claims.py`:

1. **The claim being tested**, with its source.
2. **The conditions used** - data, sample, estimator, settings.
3. **The difference from the reference result**, figure by figure, against tolerances written in
   `factor_lab.py`, with every raw difference printed beside its verdict.
4. **The details still needed** to call it verified.

A result that does not match stays on the page marked "outside". It is never hidden and a
tolerance is never widened to absorb it (`test_the_tolerances_are_the_recorded_ones`).

## How it is built

| Piece | Job |
|---|---|
| `factor_lab.py` | **The reference.** Parses the source files, defines every calculation, holds each experiment's record (`EXPERIMENTS`), and builds `lab_data.js`. |
| `lab_engine.js` | The same arithmetic for the browser. Must reproduce the Python on the published data at the paper's settings and away from them - including each experiment's comparison with its paper (`compare`, `compareCrashes`, `compareFactors`, `compareSize`, `compareSort`, `compareSplit`, `compareCombo`, `compareReplication`, `compareDouble`) and a research note's pre-registered rule (`criterionResult`), from which the page fills "Against the paper". |
| `lab_data.js` | **Generated** (`python factor_lab.py --build`). Derived monthly series, the paper's figures, the computed comparison. Never hand-edit. |
| `lab_data_<key>.js` | **Generated** by the same build: the heaviest series (`factor_lab.LAZY_KEYS`: `jkp`, `jkp_mega`, `jkp_large`, one `sorts_<name>` per sort, `size`, `double`, `split`, `quintiles`), one file each, which `lab.html` loads only when an experiment that reads one is opened (its `PARTS`). A part listed in `LAZY_INTO` is a *branch* - the value at a path inside another part or inside `lab_data.js` (`jkp.series.mega`, `sorts.<name>`) - and the page's `attach()` puts it back there (round three, 2026-10-27). Content is the payload's, unchanged - `load_published()` puts it back together. A new kind that reads one of them gets a `PARTS` entry, or it renders with the series missing (`test_the_overview_loads_no_heavy_series_and_each_experiment_only_its_own`); a new sort gets its part from `SORTS` with no other change. See "The first paint". |
| `lab.html` | Hand-written source (not generated). Controls, charts, the four parts, the code it ran. |
| `data/lab/french/` | The library's own files. **Gitignored**, re-downloadable (`--fetch`), never committed. |
| `data/lab/jkp/` | Jensen, Kelly & Pedersen's Global Factor Data (experiment 15): 310 files, **gitignored**, re-downloadable (`--fetch`, `fetch_jkp`), never committed. **CC BY-NC 4.0 - non-commercial only**; the page carries the attribution the licence asks for (`attribution_jkp`). |
| `data/lab/osap/` | Open Source Asset Pricing's files for the sorts whose `SORTS` entry says `source: "osap"` (2026-10-20). Same rules; `--fetch` downloads them too, and Google Drive's "Quota exceeded" means retry later. |
| `tests/test_factor_lab.py` | 77 tests (counted 2026-10-26, after the first-paint split; recount rather than trust it): the arithmetic, the parity (including every row of every comparison with the paper, `E.compare*`, to 1e-9), the computed verdicts, the four parts, when each experiment's tolerances were written, what a null result would match, every printed difference against its verdict, no advice language, no scoring import, the first-paint budget and the per-experiment parts, and real-browser runs at 1200/1440 and 375 px (in-page links, the year pickers, the charts by keyboard, no table sliding sideways on a phone). |

The dashboard may not compute its own numbers (row 0.8). The lab has to - rerunning is the
point - so it carries that rule in a different form: **Python is the reference, the browser must
match it, and the page warns if its own calculation leaves the build's.**

## From the lab to the weights

Added 2026-10-12, in answer to the owner: *"based off everything you are learning and seeing in
these factor labs, will that be used to improve the methodology in the screener? ... down the
road i want this to be the methodology behind my hedge fund/real trading bot."*

**Yes - by a written route, never by a code path.** Rule 1 below stands: nothing in the lab sets
a parameter, and no pipeline module may import it. What the lab produces is *questions with
evidence attached*, and they reach a weight in four steps.

1. **The lab raises the question.** `factor_lab.scorecard` builds one row per category for the
   front page: the weight (read from `config.yaml`), what the lab has measured that bears on it
   among large companies, and what that leaves open. A row is not a verdict.
2. **A Monday research note answers it** from the literature and from documented practice
   (CLAUDE.md, "Your mandate"). The lab's figures go in as measured evidence about the
   *published research*; the note must also say what the literature and practitioners say about
   the same question, and may conclude "no change".
3. **A Wednesday synthesis** says how the change fits the other seven categories: what it
   overlaps, what it makes redundant, what the whole composite is then betting on.
4. **A `METHODOLOGY_CHANGELOG.md` entry, one change at a time**, then the build. From there the
   live record takes over: the published ranking's forward returns, the track record, and the
   paper accounts of `CalebSmit/screener-bot`, which accrue about one independent observation a
   month and confirm or contradict a change over time (rule 4: they do not drive it yet).

**What a lab result is evidence for:** that a cited study says what the methodology says it
says; whether its result held after publication; whether it exists among large companies; how
much two factors overlap. **What it is never evidence for:** a particular weight, a setting
found by trying settings, or the return of the screener's own ranking. The lab's portfolios are
value-weighted, go long one group and short another, pay no costs, and sort on the academic
definition of each trait; the screener ranks 500 large companies on its own metrics within
sectors and shorts nothing.

**How to read the evidence - written before any of the questions below is researched**, so the
reading cannot be bent to the answer:

- A period of under twenty years with a t-statistic inside 2 is "not confirmed", not "gone". A
  weight is not cut on weakness since publication alone.
- For this screener, evidence among large companies outranks evidence across all stocks.
- A change needs the lab and the literature or practice pointing the same way. Where they
  disagree the note says so and the weight stays.
- One category at a time, in steps of at most 3 points (the improvement engine's own
  `max_change_per_cycle`), so each change can be read in the live record before the next.

### The questions, in the order to research them

Ranked by weight at stake times how little stands behind it. Each is a Monday.

| # | Question | Weight | What the lab has | Read first |
|---|---|---|---|---|
| 1 | **What is the case for Growth?** **RESEARCHED 2026-10-12, WEIGHT DECIDED 2026-10-13 - `research/2026-10-12-growth-category.md`, sections 7 and 10.** No published premium for growth as the category measures it; index providers treat it as a style; in the composite it is a counterweight. The proposal (Growth 13 -> 10, Quality 22 -> 25) was **refused** by the reviewing session: net growth exposure is monotonic in the weight, crosses zero at **13.5** and stays within 0.05 of neutral only over **11-16**, because Growth is the only category whose score runs against the rest (-0.388 against the mean of the other seven). If growth earns nothing, the supported exposure is zero, and 13 points is what delivers it - the cut would take a position rather than remove one, in a direction the evidence does not settle. **The open Growth question is now composition, not weight** (note section 11): `revenue_growth` against `asset_growth`, and whether growth in profitability belongs in Quality. | 13% | Nothing of its own; experiments 3 and 8 for asset growth and value | The note, and `research/measurements/2026-10-13-growth-weight-sweep.py` |
| 2 | **Momentum and value among large companies.** **RESEARCHED 2026-10-12 - `research/2026-10-12-value-and-momentum-among-large-companies.md`.** Two different stories. Value on book-to-market was never reliably there among the largest stocks (Israel & Moskowitz 2013; AQR 2015), the premium is larger on the earnings and cash-flow measures the screener weights, and about 90% of it is the long side. Momentum is strong in every published sample and flat on the public data since 2000 - the lowest 320-month window on record; outside the panic state +0.33% a month. **Lab and literature disagree, so by the reading rules the weight stays.** Recorded as the composite's least well-supported large weight. | 13% + 22% | Experiment 8; the measurement script | The note; then rerun Israel & Moskowitz's largest quintile (queue) |
| 3 | **Is Investment Valuation counted twice? RESEARCHED 2026-11-02 - `research/2026-11-02-investment-inside-quality.md`: keep Investment standalone (proposal OPEN); a weight-preserving fold leaves 455 of 499 composites and the top 25 unchanged but is not neutral where data is missing, under the panic rule, in the profiles and in the trap flags.** PARTLY ANSWERED 2026-10-19 - `research/2026-10-19-revenue-growth-vs-asset-growth.md` section 11.3 item 2.** The overlap is real and is precisely why practitioners merge the two: nine of eleven provider families house asset growth **inside Quality** rather than as a standalone category (Research Affiliates literally "Quality = Profitability minus Investment"), and Hsu, Kalesnik & Kose (2019) call that pairing "the most parsimonious quality definition... associated with the strongest academic evidence", noting investment's "weaker multifactor alpha because it is correlated with the value factor". The screener keeps Investment standalone, which is the *academic* construction (FF2015's CMA, HXZ's I/A) - a minority choice, defensible, and now known to be one. **What is still open is whether to fold it into Quality**, which is a category-structure change needing its own Monday. The same note also measured the *other* overlap this row names - `revenue_growth` against `asset_growth` - at 24.2% shared variance within sector, and found the pair is a position on the spread between them, not on either level. Original framing kept below. Correlation 0.70 across all stocks, 0.52 among big companies; the paper's own regression leaves value nothing once investment and profitability are in. **Read first, so this is not researched twice:** `research/2026-09-02-category-independence-synthesis.md` already found Size and Investment to be two bets, not one (correlation +0.28, each mostly unspanned by the other seven). And the Growth note found the sharper overlap is the other way round: `revenue_growth` and `asset_growth` correlate +0.51, so **Growth un-counts Investment**. | 5% (+22%) | Experiments 3 and 8 | Fama & French (2015) section 7; Hou, Xue & Zhang (2015) (from memory; verify) |
| 4 | **Is Size worth 5%?** **RESEARCHED 2026-10-20, WEIGHT KEPT - `research/2026-10-20-size-weight.md` (section 9).** No unconditional size premium among large companies: the library's size quintile 4 minus 5 is 0.14% a month over a century (t 2.26), 0.08% since 1981 (t 0.85), -0.12% since 2013, and holding value or momentum fixed changes nothing; Alquist, Israel & Moskowitz (2018) Exhibit 18 and Fama & French (1992, 2008) agree. The case that survives is *conditional on quality* (Asness et al. 2018: 49bp, t 4.89, across the market), and most large-cap multi-factor practice (MSCI DMF, FTSE Russell 1000 Comprehensive, STOXX/LRGF, Dimensional) carries a small-size tilt beside a quality tilt; AQR, S&P QVM, J.P. Morgan and RAFI leave it out. Lab and practice disagree, so by the rules above the weight stays. In the composite 5 points is a gentle tilt (+0.13; 3 of 25 names) and one of the counterweights holding the ranking growth-neutral (without it, +0.061). August's Candidate 1 was closed 2026-09-03. **What would reopen it:** a cut to Quality, or the survivorship rebuild. The conditional test among large companies **ran the same night (queue row 4b) and did not refute it**: 0.166% a month, t 2.36, against the note's bar of 0.136% and 1.5 - by a margin over the plain spread (0.030, t 1.24) too small to tell from zero; the note's section 11. | 5% | Experiment 4; `research/measurements/2026-10-20-size-lab.py` | The note |
| 5 | **What is Quality for? RESEARCHED 2026-12-07 - `research/2026-12-07-what-is-quality-for.md`. WEIGHT AND COMPOSITION KEPT.** Among large companies the raw premium is ~0.2% a month at t 1.5-2.3 in every source, the held side ~0.1% over the market (lab exp. 8; QMJ big-quality CAPM alpha 0.10, t 2.26); crash protection is the long-short factor's negative beta (QMJ severe-bear raw 0.03%); the value-trap guard is the role practice states and the screener uses. In this screener Quality is 85% profitability (`net_debt_to_ebitda` is a profitability twin, +0.45 with ROIC, not a low-risk bet). Leverage is the disagreement (literature nonrobust or wrong-signed; MSCI/FTSE/S&P include it) - stays. **Proposal ACCEPTED and built 2026-12-07 13:00** (note 9.1, second reader's amendments in 9.4): the page no longer calls ROIC "the single best measure" or the F-score "highly predictive", and says what Quality is for among large companies. `drop-leverage` registered and run (Backtest observation: not distinguishable). Original framing kept below. Profitability is the one factor as strong among big companies as small, and the only one above the bar there since 2000 - but under half of it is the held side; most is unprofitable companies lagging. That reads as a screen that keeps weak names out, not one that lifts strong ones. Only worth asking about its weight once 1-4 free any. | 22% | Experiments 3 and 8 | Novy-Marx (2013); Asness, Frazzini & Pedersen (2019) |
| 6 | **What should capex include in free-cash-flow yield?** Added 2026-10-14 (`research/2026-10-14-yahoo-vs-sec.md` section 3). The screener's FCF subtracts Yahoo's `Capital Expenditure` row, which is PP&E **plus** intangible purchases and, for companies with a finance arm, lease assets (GM $22.6B of which $13.8B leased vehicles). Top 25 unaffected (at most 0.5 composite points); GM's FCF yield 0.3% vs 8.0% on PP&E only, BSX and DVN roughly double. Candidate rules: PP&E only; PP&E plus capitalised software; consolidated including lease assets (matches the consolidated EV). Read how index providers and practitioners define it before choosing. **RESEARCHED 2026-10-14 - `research/2026-10-14-capex-definition.md`.** Finance-arm lease assets: every source that addresses them keeps them out (GM, Ford, CAT, S&P Ratings). Intangibles: sources split (MSCI physical only; S&P Ratings includes them) - unchanged. **Proposal REFUSED 2026-10-15** (section 5 of that note): the rule drops the finance arm's capex but keeps its operating cash flow - GM's own 10-K starts adjusted automotive free cash flow from **net automotive** operating cash flow of $18.7B against the consolidated $26.87B, so the proposal publishes $17.57B against GM's own $9.5B (+85%, where today's figure is -81%). The clean ratio needs a segment-level operating cash flow, which is MD&A prose rather than an XBRL fact. **Shipped instead:** the FCF-yield row decomposes the capex figure from the company's own filings (claim `drilldown.capex_lease_note`). Question 6 is closed on the lease half; the intangibles half stays as the sources left it. | 9.9 (FCF yield) | None - a data-definition question | The note; then MSCI / S&P / Damodaran on FCF |

| 7 | **Should the operating profit behind ROIC and EV/EBITDA include impairments and restructuring charges?** Added 2026-10-15 (`research/2026-10-15-operating-income-source-gap.md`). Measured, not a hunch: the run's `ebit` agrees with the companies' own filed `OperatingIncomeLoss` within 0.5% for only **42.1% of 375 comparable stocks**, against 90.5% for revenue and 98.8% for operating cash flow, and **24% disagree by over 10%** - with the trailing rebuild removed, so it is the two sources' figures for the same fiscal year. The source's figure is the larger for **71%** of those, concentrated in companies that took a write-down (GIS +68%, CVS +55%, KHC and CNC sign flips), which flatters exactly the kind of company a valuation screen surfaces. A minority, mostly real estate, goes the other way, and 38 companies stopped tagging the concept - so "use the filing" is **not** the answer either (and would put three weighted metrics on the weekly SEC cache, which the capex refusal already ruled out). This is a definitional question with an answer in the sources. **SETTLED 2026-10-15 (owner-run): keep the source's "Operating Income" row** - it is as-reported less the source's "Special Income Charges", and the "Total Operating Income As Reported" row equals the filings 374 of 374. Rouen, So & Wang (2021, *JFE* 142(3) 1068-1091) on persistence and MSCI's practice both support the pre-special-items figure for ROIC and EV/EBITDA, so the disagreement with the filing is the definition, not a defect; do **not** "fix" it by switching rows or to the filings. See CLAUDE.md 0.14 and `METHODOLOGY_CHANGELOG.md`. *(This row said "open" until 2026-10-19, four days after it was decided - a stale plan line, corrected under rule 9.)* | 3 metrics: `roic`, `ev_ebitda`, `net_debt_ebitda` (plus `ebitda` via `ebit + da_cf`) | Nothing - a data-definition question, like 6 | The note; then Greenblatt (2006) and Koller et al. *Valuation* on operating earnings, MSCI and S&P quality methodologies on reported vs adjusted |

| 8 | **What is the Revisions category's 10% actually on?** Added 2026-10-26. The 2026-09-10 reweight fixed the heaviest leg (`fy1_revision_3m`, 48 points) but **52 of the category's 100 points are still not revisions**: 25 on the earnings-surprise family, 13.5 on `price_target_upside`, 13.5 on `short_interest_ratio`. **`price_target_upside` RESEARCHED 2026-10-26 - `research/2026-10-26-price-target-upside.md`. Weight kept.** Measured from 56 committed payload versions: at the 30-day horizon **71.4% of the variation in implied upside is the price moving**, the consensus target is byte-identical between consecutive runs for 60-77% of stocks, and within sector the metric is -0.403 with `jensens_alpha`, -0.473 with Risk and **-0.007 with `fy1_revision_3m`**. But Da & Schaumburg (2011) test this exact construct and find the **absolute** level insignificant (79 bp/month, t 0.86) and the **within-sector** level significant (177 bp/month, t 3.55) on a sample including the S&P 500 - and the screener scores a sector percentile, so it implements the supported version. Practice (Barra USFAST `Sentiment`, Zacks Rank) scores only *changes* and no target level. Literature and practice disagree, so by the rules above the weight stays; removing it moves the median stock 4 ranks and no top-25 name. **One proposal is OPEN**: swap the level for a 90-day *change* in the consensus target, scaled by price - subject to first measuring whether that duplicates `fy1_revision_3m`, and to re-running the §8.4 spanning regression the category's own config comment requires. **`short_interest_ratio` RESEARCHED 2026-11-03 - `research/2026-11-03-short-interest-days-to-cover.md`. Weight kept**: the sign holds everywhere, but the large-company, value-weighted effect is marginal (DTC 0.67% a month, t 2.24, all stocks value-weighted; no S&P 500 test) and practice files it apart from revisions; it is not analyst data, so a research-engine experiment on FINRA's free days-to-cover (2018 on) is proposed (OPEN). Removing it moves the median stock 4 ranks and one top-25 name. **Note the structural limit:** `v2_config` carries no analyst inputs, so **no research-engine experiment can ever be registered for this category** - research and documented practice are not the preferred evidence here, they are the only evidence. | 10% (1.35 of it researched) | **Experiment 18 (2026-11-02)**: Chan, Jegadeesh & Lakonishok's revision sort on OSAP's `REV6` deciles - the construction of `fy1_revision_3m`, the category's 48-point leg - 3 of 3 within; since 1993 0.90% a month equally weighted (t 4.54), 0.50% by market value (t 1.79). Nothing on the other 52 points: their studies need estimate history that is sold, not published (`research/2026-11-02-lab-revisions.md`) | The note; then `research/2026-09-07-revisions-category-has-no-revisions.md` §2.1-2.2 and §8.4 |

**What the lab cannot give a real-money methodology, and what does** (so nobody mistakes eight
experiments for a validated strategy):

- *The composite's own record, point in time.* `plan/backtest-v2.md`; look-ahead bias touches at
  least 63% of today's backtest and nothing decides on it until 2027-02-11.
- *A live record.* The bot's paper accounts began 2026-10-12. A year is twelve observations.
- *What a long-only investor keeps.* Every headline lab figure is long minus short. Experiment 8
  now splits each big-company factor at the market's return (`split[k]["long"]`, `["short"]`):
  over 1963-2026 the held side is 0.20% a month for value, 0.13% for investment, 0.20% for
  momentum and **0.09% for profitability, under half of that factor** - research note section 8.
  This is still a value-weighted third of big companies, not a top-25 list.
- *Costs, turnover and capacity.* None is in any lab figure.

## Rules that keep it honest

1. **The lab never sets a screener parameter.** A slider that finds a better-looking setting is
   how backtests lie. Methodology stays research-led. `test_no_scoring_module_reads_the_lab`.
2. **It reruns the paper's portfolios, not the screener.** Long-short factor portfolios with no
   costs. It is not a backtest of the published ranking and must never be described as one.
3. **Fix the tolerances before the comparison is run.** Experiment 1's were written after its
   first comparison was seen, and the page says so. Every later experiment writes them first -
   and where one did not, its record says so: each reference carries `tolerances_written`
   (`before`, `after_first_comparison`, `after_figures_seen`) and, where it is not `before`, a
   `tolerances_note` from the record's own comment, which the page prints under the comparison
   (one function, `tolNote`). Experiments 1 and 12 are `after_first_comparison`, experiment 13
   `after_figures_seen` (2026-10-16 audit: the page had printed "written before" under both).
4. **One experiment per session, finished.** Reader, builder, reviewer and interface work are the
   four steps of one session (below), not four sessions. A half-built experiment does not ship.
5. **A failed replication is a finding, not a bug to tune away.** If a cited result cannot be
   reproduced, or vanishes after its sample ends, write it up in `research/` and weigh what it
   means for the weight that cites it - as research, under rule 4, with a changelog entry if
   anything changes.
6. **Every experiment has an "after the paper" preset**, so the reader sees how the result held
   once its sample ended. Experiment 1's Sharpe ratios go from 0.54 / 1.00 in-sample to
   0.20 / 0.37 after 2011: weaker, with the risk-managed version still ahead.
7. **No advice language** (`advice_terms_in`), and "Not investment advice" on the page.
8. **A result of no effect must fail.** Added 2026-10-16 (audit). A new experiment's tolerances
   must make a null result miss its headline figure(s) and most of its figures. The null is built
   from the record alone (`factor_lab.null_rows`): every group earns the same, every spread,
   t-statistic, correlation and premium is zero, and volatilities, the market's own figures and
   counts stay at the paper's values; experiment 1's null is the risk-managed strategy matching
   the plain one. The build publishes `null_within` and the page prints it beside every verdict
   and on the overview card ("A result of no effect at all would match 6 of these 11"). Where the
   paper's own claim is that there is no effect (experiment 7, market beta: 9 of 11), the null
   passing *is* the replication. **The existing experiments are disclosed, not retuned** - no
   tolerance moves to meet this rule (rule 3); low volatility and cash-flow yield (6 of 11 each)
   are the ones where the null matches most, and in both it misses the spread.

## The four steps of a lab session

The idea used separate agents per role. A nightly session is one agent and one scarce session, so
the roles are steps, each with something to hand to the next. Independent reading or reviewing
may be delegated to a subagent when it genuinely runs in parallel.

1. **Read.** Get the paper itself (an open copy; read PDFs with `pypdf`). Extract the method's
   equations, the sample, and the one table to reproduce, **with page numbers**. List what the
   paper does not say. Write the tolerances now.
2. **Build.** The Python reference in `factor_lab.py`, on data fetched to `data/lab/`. Publish
   only the derived series the page needs.
3. **Review.** Compare with the paper's table. Then try to break it: does the forecast use only
   earlier data (a test injects a wild value and checks it is not seen early)? Do the legs add
   up? Are the months aligned? Does it agree with any series the data's own publisher prints for
   the same thing? Record every gap in `open_details`.
4. **Interface.** The controls a student would reach for, the same four sections, and a look at
   1440 and 375 px before shipping. Say what you saw.

## Queue

Ordered. Each line says which of the screener's eight categories it puts a rerunnable result
behind, because the aim is that **every weight on the methodology page has either an experiment
or an honest "cannot be rerun on free data, and here is what it would need"**.

| # | Experiment | Category | Data | State |
|---|---|---|---|---|
| 1 | Barroso & Santa-Clara (2015), risk-managed momentum | Momentum | French momentum deciles, monthly + daily | **Shipped 2026-10-12.** 13 of 14 figures within tolerance; the risk-managed worst month is outside (-24.16% here, -28.40% in the paper). |
| 2 | Daniel & Moskowitz (2016), momentum crashes | Momentum, and the screener's own regime rule | French momentum deciles + market factors | **Shipped 2026-10-12.** 9 of 15 figures within tolerances written beforehand. Every figure about what follows a market decline is within (183 bear months against 183; the beta change -1.11 against -1.13). The six outside all describe the portfolio itself: the paper builds its own deciles, which earn about three points a year more than the library's. |
| 2b | Experiment 2 again, on the authors' own portfolios | Momentum | Kent Daniel's website publishes the paper's decile returns (`DM_data_2017_03.tar.gz`, `m_m_pt_tot.txt`: all-firm breakpoints, value-weighted) | **Shipped 2027-01-01 as experiment 22. 15 of 15 within** (predicted 13-15) on experiment 2's own figures and tolerances, pre-registered in `a66f7a4` before either release was downloaded; a null matches 7. Terms: none stated on the page or in the notes (the French library's position); only the derived WML is published, with attribution. All six of experiment 2's misses close - they came from NYSE against all-firm breakpoints, not from the pattern. On the 2014 release (the paper's own data, diagnostic only) the fifteen worst months are Table 2's to the hundredth. The fifteen reference figures were checked against the **published** article (Tables 1, 2, 3, 5 and footnote 6; pp. 224-232): none differs from the draft. After the paper (2013-04..2016-12, 45 months): 0.20% a month, t 0.18, no panic-state month. Second-read the same session. `research/2027-01-01-lab-momentum-authors.md`. |
| 3 | Fama & French (2015), five factors | Valuation, Quality (profitability), Investment, Size | French 5-factor file (2x3) | **Shipped 2026-10-12.** 20 of 21 figures within tolerances written beforehand; profitability's volatility is outside by 0.01. After the paper's sample (2014 on) none of the four factors is distinguishable from zero - see `research/2026-10-12-factor-lab-findings.md` before reading anything into that. |
| 4 | The size effect, and whether it reaches large stocks (Fama & French 1992) | Size | French size deciles | **Shipped 2026-10-12. The lab's first replication that mostly fails: 3 of 11 figures within** tolerances written beforehand. The paper's table uses only non-financial firms with accounting data; the library's groups hold every stock. It stays on the page as a miss. **The measurement that matters here:** the ninth size group out-earned the tenth by 0.07-0.14% a month in every period and weighting tried, distinguishable from zero only over the full century. `research/2026-10-12-factor-lab-findings.md` section 5. |
| 4b | **Size among large companies, holding profitability fixed** (Asness, Frazzini, Israel, Moskowitz & Pedersen 2018, Table 3, with operating profitability standing in for QMJ) | Size | `25_Portfolios_ME_OP_5x5` | **Shipped 2026-10-20 as experiment `size-given-profitability`. 10 of 17 within** tolerances committed with the note's rule in a separate commit before the run (`39a6727`); a null matches none. A new layout (`kind: "double"`: `double_run`, `E.doubleRun`, `compareDouble`, renderer `doubleSort`) that also prints a record's pre-registered `criterion` beside the comparison, outside the count (`criterion_result`, `E.criterionResult`). The averages across the five rows match (SMBQ 0.39 vs 0.42; fourth size group minus biggest 0.241 vs 0.254 derived); the profitable-minus-weak spreads are about half the paper's quality spreads. **The note's rule: not refuted** - Q4 - Q5 inside each profitability quintile, 1963-2026, 0.166% a month (t 2.36) against 0.136% and 1.5. Since 2013, -0.107 (t -0.70). `research/2026-10-20-size-weight.md` section 11. **Second-read 2026-10-23** (same note, section 12): the publisher's open-access PDF obtained, all seventeen reference figures exact in Table 3 Panel A including the derived 0.254, every measured figure and the criterion recomputed without importing `factor_lab` (0.1661, t 2.3641; -0.1066, t -0.70), and the pre-registration verified; nothing needed correcting, so the "not refuted" reading that keeps Size at 5% is a checked one. Still open: the same test on QMJ itself (needs stock-level data). |
| 5 | **Novy-Marx (2013), profitability** | Quality | French operating-profitability portfolios | **Shipped 2026-10-15 (owner-run) as experiment 10. 6 of 6 within** tolerances written first (0.10, wider than the 0.05 of a same-variable rerun, because the library sorts on operating profits over book equity where the paper uses gross profits over assets, and keeps the financial firms it drops). The paper reports **excess** returns, so `SORTS` takes `"excess": True` and the sort's data publishes the T-bill rate for its own months (`rf`); the comparison subtracts its average. Spread 0.215% a month against the paper's 0.31% - at the edge, as predicted. Since 2011: the same 0.215%, t 0.79, and the profitable end the calmest (volatility 4.1% against 5.9% a month). Read from the June 2012 accepted draft, Table 2 Panel A. |
| 6 | Do riskier stocks earn more? Ang, Hodrick, Xing & Zhang (2006) | Risk | `Portfolios_Formed_on_VAR` | **Shipped 2026-10-12 as experiment 5. 5 of 11 within** tolerances written beforehand; the most volatile fifth was expected to miss and does (0.81% a month here, 0.09% in the paper). It is the first user of the **generic sorted-portfolio layout** (`kind: "sort"`, `factor_lab.SORTS`, `sort_run`, `sortRun`): a new sort now needs a `SORTS` entry, a record with its `sort` block and reference figures, and nothing on the page. The beta sort shipped the same night as **experiment 7** (Fama & French 1992, Table II Panel B: 7 of 11 within, and the flat relation between beta and return reproduces). The paper's own headline sort (`_RESVAR`) **shipped 2026-11-25 as experiment 20, 3 of 6 within** (Table VI Panel B; tolerances `1c9aa54`; only the means and gap scored, so a null matches 1 of 6): the calmer three fifths match, the most volatile earned 0.76 not -0.02, raw gap -0.32 (t -1.18). Its three-factor alpha, measured but not scored, is -0.54 (t -3.7) in the paper's years and -0.58 (t -2.2) since - about half the paper's. `research/2026-11-25-lab-idiosyncratic-volatility.md`. **Second-read 2026-12-25** (same note, section 9): the paper re-obtained (NBER refused, 403; the Wayback copy is byte-identical to the first reader's), all six reference figures exact on PDF p. 50; the five means, the gap and all six alpha rows recomputed without importing `factor_lab` (statsmodels HAC); no commit after `1c9aa54` moved a figure or tolerance; the published article refused (403). Nothing needed correcting. Still open for Risk: maximum drawdown has no public sort. |
| 6b | Does a high earnings yield pay? Fama & French (1992), Table IV | Valuation | `Portfolios_Formed_on_E-P` | **Shipped 2026-10-12 as experiment 6, with no change to the page** (the generic layout). **7 of 11 within**; the misses are small and mostly at the two ends. The cash-flow-yield sort (`_CF-P`) **shipped 2026-10-15 as experiment 11** (Lakonishok, Shleifer & Vishny 1994; 11 of 11 within). The book-to-market panel (Table IV Panel A) **shipped 2026-12-18 as experiment 21, 5 of 11 within** (predicted 5-8; tolerances `23e0292`, experiment 6's; a null matches 0): spread 1.03 against 1.38, both ends toward the middle; since 2007 0.37 (t 1.33) equally weighted, -0.20 (t -0.53) by market value. Second-read the same session. `research/2026-12-18-lab-book-to-market.md`. |
| 6c | Accruals (Sloan 1996) | Quality | `Portfolios_Formed_on_AC` | **Shipped 2026-10-15 (owner-run, night) as experiment 12. 6 of 11 within**; the direction reproduces (t 4.7 in the paper's years) but the library's gradient is flatter - half the paper's spread - because its measure has no depreciation term and divides by book equity. The paper's PDF text layer carries only the end rows: the middle rows were read from the rendered page, *after* the ends and spread had been compared (the record's comment says so). The paper has no DOI; the lab now takes a stable `url` in its place. |
| 7 | Asness, Moskowitz & Pedersen (2013), value and momentum together | Valuation + Momentum | French 2x3 value and momentum portfolios | **Premise MEASURED 2026-10-15 (owner-run) - `research/2026-10-15-value-momentum-correlation.md`.** Among big companies over the paper's 1972-2011 window each premium matches the paper (Sharpe 0.27 vs 0.29; 0.35 vs 0.33) but the correlation is milder (-0.20 vs -0.53, likely the library's lagged book-to-market price); the hedge grew stronger after 2011 (-0.39) while both premia went to about zero. The rule's weight transfer is supported as a diversifier, not as a return source. **Shipped the same night as experiment 13** with a new layout (kind `combo`: `factor_lab.combo_run`, `lab_engine.comboRun`, `together()` in `lab.html`): 7 of 10 within. The tolerances follow experiment 10's scale because the Sharpe ratios and correlation had been seen in the measurement first - the record says so. |
| 7b | **Cooper, Gulen & Schill (2008), asset growth** | Investment (and the Growth composition question) | `Portfolios_Formed_on_INV` | **Shipped 2026-10-19 as experiment 14. 13 of 24 within** tolerances committed in a separate commit before the run (`8f7ec9f`). First sort compared under **both** weightings its paper reports (`reference["also"] = "vw"`, figures `vw_mean1`..., `vw_spread`; the null gives each weighting its own centre). The shape reproduces (t 8.0 equal-weighted, 4.1 by market value); both spreads land below the paper's and outside (1.22 vs 1.73; 0.67 vs 1.05). **Since the paper, by market value, about zero** (-0.07% a month, t -0.29, 278 months). `research/2026-10-19-lab-asset-growth.md`. Still open: the paper's large-firm alpha (Table II Panel C) on the 2x3 size-by-investment file. **Tried 2027-01-01: no open copy of the paper could be obtained** (core.ac.uk 13246819 and 35456666 answered 403; an assets.super.so copy 404; no Wayback PDF) - the 2026-10-19 reader did not record where its copy came from. Find and record a copy before queueing it again. |
| 7c | **Jensen, Kelly & Pedersen (2023), "Is there a replication crisis in finance?"** | All six categories with a published theme (Valuation, Quality, Momentum, Risk, Size, Investment) | Their own Global Factor Data: 153 US factors, and the same characteristics inside the mega- and large-cap groups (`data/lab/jkp/`) | **Shipped 2026-10-20 as experiment 15. 10 of 10 within** tolerances committed in a separate commit before the run (`438a7f9`); a null matches none. A new layout (`kind: "replication"`: `jkp_run`, `E.jkpRun`, `compareReplication`, renderer `replication()`): period, companies (all, mega, large), test (CAPM alpha or average return), set (the 119 or all 153), each theme beside its screener category. US CAPM-alpha rate 83.2% (paper 82.4), mega caps 75.6% (77.3), large 79.8% (79.8); the paper's counts of 102/115/119 factors reproduce exactly. **Among mega caps since 2014, 9 of the 119 clear 1.96 and 89 are positive** - a power statement, not a verdict. `research/2026-10-20-lab-jkp.md`. Still open: a `split` record on the mega/large files beside experiments 8 and 9; the 92 other countries. |
| 8 | Results in their papers' samples and since (the question McLean & Pontiff 2016 study) | All | The experiments' own series | **Shipped 2026-10-12** as a table on the front page (`factor_lab.after_the_paper`): eleven headline results, each with its months. 9 of the 10 that claim a direction were weaker after their sample. A new experiment adds its row there. Still open: reproducing McLean & Pontiff's own figures, which needs their list of anomalies. |
| 7c | **Piotroski (2000), the F-score among high book-to-market companies** | Quality | Open Source Asset Pricing (Chen & Zimmermann 2022), signal `PS`: the authors' own cut (value-weighted deciles) and their equal-weighted deciles | **Shipped 2026-10-20 as experiment 17** (this row and both of its commit messages said "experiment 15", which is the JKP one - corrected 2026-10-23; `EXPERIMENTS` has always had it as 17). **1 of 4 within** tolerances committed before any OSAP return had been read (`ce78f7d`). **Second-read 2026-10-23** (`research/2026-10-20-lab-osap.md` section 8): all four paper figures exact in Table 3 Panel B, every measured figure reproduced by an implementation that does not import `factor_lab`, and the pre-registration verified in `git log`; nothing needed correcting. The highest-score decile matches (30.4% a year vs 31.3%); the lowest does not (26.1% vs 7.8%), so the spread is 4.3% a year (t 1.5) against 23.5%. Measured reason: OSAP's end deciles of a 0-9 score average 2.7 and 7.5, not the paper's 0-1 and 8-9. By market value - the authors' own cut - 12.6% a year (t 3.6) in the paper's years, 7.5% (t 1.4) since 1997. A rerun of the authors' published portfolio returns, not of the score. `research/2026-10-20-lab-osap.md`. |
| 7d | **Chan, Jegadeesh & Lakonishok (1996), "Momentum strategies" - the analyst-revisions sort** | Analyst Revisions (its heaviest measure, `fy1_revision_3m`) | Open Source Asset Pricing, signal `REV6`: the authors' equal-weighted deciles (the Drive copy experiment 17 reads) and their value-weighted deciles (`PredictorAltPorts_DecilesVW.parquet`, the **same October 2025 release** taken from its Hugging Face branch `2025.10` - the authors left Google Drive for Hugging Face in October 2026; the parquet's PS deciles equal experiment 17's Drive file to the last digit) | **Shipped 2026-11-02 as experiment 18. 3 of 3 within** tolerances committed before any REV6 return had been read (`4e1f6a7`); a null matches none. Table 5 Panel A of the **NBER working paper** (No. 5375, December 1995; the published article's Table V was not obtained), six-month returns after formation: most downward revisions 2.75 vs 4.6, most upward 11.40 vs 12.3, spread **8.65 vs 7.7** (t 8.42) - above the paper's, as the record predicted (OSAP re-forms monthly on the freshest revisions; the paper holds six months and skips five days). Returns rise group by group across all ten. Tolerance 2.9 = two standard errors from the paper's own Table 9. **Since 1993: 0.90% a month equally weighted (t 4.54), 0.50% by market value (t 1.79).** A ten-group sort compared only at its ends (`"compares": "ends"`, rule 8). `research/2026-11-02-lab-revisions.md`. **Second-read 2026-11-02** (same note, "Second reading"): the working paper re-downloaded and every reference figure exact in Tables 5, 7, 8 and 9; a co-author's later review (Jegadeesh & Titman 2001, Table 11) attributes the same 12.3 / 4.6 / 7.7 to the published article; every measured figure recomputed without importing `factor_lab` (2.7490 / 11.4034 / 8.6544, t 8.4188; 0.9011 t 4.54 and 0.4959 t 1.79 since 1993); the pre-registration verified (no figure or tolerance moved; `compares` and a reworded `source` line disclosed); the null 0 of 3. Nothing on the page needed correcting; two sentences of the note did. Still open: the paper's largest-half table (Table 8: first-year gap 7.6%) has no public counterpart; the published Table V. |
| 7e | **Mohanram (2005), the growth score among low book-to-market companies** | Growth (the category's first rerunnable result) | Open Source Asset Pricing, signal `MS`: the library's own cut (`PredictorPortsFull`, equally weighted, the signal's documented weighting) and the same portfolios forced to market-value weights (`PredictorAltPorts_LiqScreen_VWforce`), both from the same October 2025 release's Hugging Face branch | **Shipped 2026-11-06 as experiment 19. 4 of 7 within** tolerances committed before any MS return had been read (`4a55141`); a null matches 3 (the record worked that out by hand first, and the build agrees). Table 4 Panel A of the **accepted manuscript** (TSpace, April 2004 draft, PDF p. 39; the version of record was not obtained), one-year raw returns. **A discrete signal is not in the decile sets** and the library pools scores 6-8 and 0-1 exactly as the paper does, so its six portfolios *are* the paper's six groups - the mismatch that made experiment 17 miss does not arise. Strongest group 16.5% a year against 17.4%; weakest **+3.2% against -4.0%**, so the gap is 13.3% (t 4.96) against 21.4% and outside - the whole shortfall is the losers the public construction does not find, which is the half the paper itself says carries the effect and the half a long-only screener cannot use. Score 5 sits below score 4, so the monotonic rise is not reproduced in the middle. **It survived its sample**, which almost nothing here has: 5.0% a year equally weighted since 2002 (t 2.3), 6.9% since 2007 (t 2.7), 6.0% by market value since 2007 (t 2.2). It also **corrects this lab's own Growth row**, which said the paper could not be rerun on free data. `research/2026-11-06-lab-mohanram.md`. **Second-read 2026-11-07** (same note, section 8; every figure recomputed without importing `factor_lab`, nothing corrected - this row said "still open" until 2026-12-25). Still open: the published article's table. |
| - | **Cannot be rerun on free data:** Beneish (1999); Bernard & Thomas's own drift construction; the rest of the Revisions category (surprises, price targets, short interest - estimate history is sold). **Now reachable at the portfolio level through Open Source Asset Pricing (checked 2026-10-20):** earnings-surprise drift (`EarningsSurprise`, the Foster-Olsen-Shevlin SUE), Mohanram (2005) (`MS`). Piotroski (2000) is done (7c), analyst revisions (`REV6`) done (7d), Mohanram done (7e) | Quality, Revisions, Growth | Beneish needs stock-level accounts for decades and is not in OSAP | Next: `EarningsSurprise` puts a rerun behind the Revisions category's 25 surprise points. Read each paper's table and commit tolerances first. OSAP files now come from Hugging Face (`OSAP_HF_BASE`, a release branch per release). Check whether the French library's accruals and net-issuance portfolios can stand in for Sloan (1996). |

### Free data to evaluate (added 2026-10-20, owner-run)

Owner, 2026-10-20: *"is there any other apis that would be helpful for bringing in lots of useful
data?"* Two free, published research libraries could widen what the lab can rerun - and the second
may close the "cannot be rerun on free data" row above. **Check each one's terms and confirm the
download works before building anything**, and keep the lab's rule: data anyone can download.

| Library | What it adds | Terms, as found 2026-10-20 |
|---|---|---|
| **Jensen, Kelly & Pedersen (2023), "Is there a replication crisis in finance?", *JF* 78(5)** - `jkpfactors.com`; maintained code `github.com/bkelly-lab/jkp-data` | 153 factors in 13 themes, the US and 92 other countries, with size-group versions - the large-company question (`research/2026-10-12-value-and-momentum-among-large-companies.md`) on a second, independent construction, and out of the US entirely | **CHECKED AND IN USE 2026-10-20 (experiment 15).** Licence confirmed at the source (the data page's footer and the repository's `DATA_LICENSE`): **CC BY-NC 4.0** - share and adapt, with credit, a link to the licence and a note of changes, **non-commercial only**, no added restrictions. Factor and portfolio returns download anonymously from the authors' public S3 bucket (no account, payment or bot check; one file per factor and size group - a bulk size-group request is refused 403); stock-level data needs WRDS and is not used. **Never an input to a commercial product or a fund's process** - `research/2026-10-20-lab-jkp.md` section 2 |
| **Chen & Zimmermann (2022), "Open source cross-sectional asset pricing", *Critical Finance Review* 11(2)** - `openassetpricing.com` | Portfolio returns for 200+ published predictors, built from CRSP/Compustat by the authors - **including signals the lab cannot build itself** (Piotroski's score, analyst revisions, earnings surprise drift). A portfolio-level rerun of those papers needs only the returns | **Checked 2026-10-20 (`research/2026-10-20-lab-osap.md` section 2).** Release 2.0.0 (October 2025), returns to December 2024. **No account, payment or bot check for the portfolio returns**: they are public files in a Google Drive folder linked from the data page; the Python package `openassetpricing` (0.0.2, GPLv2) reads the same folder. Only the CRSP-derived *firm-level* signals (Price, Size, STreversal) need WRDS. **Terms:** the code is **GPL-2.0** (the GitHub repo's licence); the data page and FAQ state **no separate licence for the data**; the README asks *"If you use data or code based on our work, please cite the paper"*. So, as with the French library (which carries a copyright line and no reuse terms), the lab publishes a derived monthly series with the citation and a link, not the files. **Access caveat:** on 2026-10-20 from 20:56 CT Google Drive answered every file in the folder (and in the 2024 release's) with "Quota exceeded - too many users have viewed or downloaded this file recently", which Google says can last up to 24 hours; the package fails at start-up for the same reason (`empty CSV`). It is a download-rate limit, not a sign-in or bot check, and was retried, never worked around. **Status:** see Progress, 2026-10-20 |

**Beyond these two (2026-10-22):** `research/2026-10-22-free-data-that-adds-evidence.md` ranks the other free sources by whether they fix a weakness on record or add unused months - SEC 13F holdings (acquired members' prices), FINRA short-interest files (days to cover from 2017-12, not "no free history") and the XBRL phase-in months before 2012 - with licence verdicts and three tests written to be registered.

Not useful here: the **api.data.gov key** (owner has one). It is a gateway key for EPA, FDA, GPO,
NREL and similar; the federal sources this screener uses - SEC EDGAR, FRED's CSV endpoint - need no
key. If a key is ever needed it goes in a gitignored file beside `data/sec/user_agent.txt`, never in
a tracked one.

## Dig deeper: replication as an audit of the screener's own citations

The lab is also a lens for the work the nightly sessions already do. Three standing tasks:

1. **Every effect size the methodology quotes gets a tag.** Go through `SCREENER_OVERVIEW.md`'s
   generator and `METHODOLOGY_CHANGELOG.md` for quoted numbers from papers. Tag each: *rerun in
   the lab* (link it), *cannot be rerun on free data*, or *not yet tried*. Keep the table in this
   file. A number that turns out not to be in its source is a correction - the 2026-10-09 pass
   over the context panel found three.
2. **When Monday's research note cites a result the lab could rerun, add it to the queue** rather
   than quoting it on trust.
3. **Read each new experiment against the weight it supports.** Experiment 1 already says
   something: the paper's scaling needs exposures up to 2.09, which is why the screener takes
   only the defensive half. Write that kind of sentence into "Where this sits in the screener".

## Cadence

- **Friday (harden and teach) is the lab's day**: one experiment, finished, or a refresh.
- **Monday** adds to the queue when its research note cites something rerunnable.
- **Tuesday (product)** owns the interface backlog below.
- The context-layer item keeps its place on the other days; this does not displace it.
- **First Friday of each month:** `python factor_lab.py --fetch --build`, look at the page, commit
  `lab_data.js` and the `lab_data_<key>.js` parts. The verdict count can move when the library is rebuilt; say so in the log if it does.

## Interface backlog

- ~~A pointer readout on the charts~~ - done 2026-10-12: point at (or touch) a chart and the
  month is read out in a sentence under it.
- ~~An index once there is a second experiment~~ - done 2026-10-12 (the switch above the
  experiment). Keeping one scene while switching method is still open.
- ~~A link that opens a given scene~~ - done 2026-10-12: the address carries the experiment and
  any settings that differ from its opening ones (`lab.html#momentum-crashes?threshold=0.3`),
  with a "Copy a link to this scene" button. A setting a link cannot mean is ignored.
- ~~A way into the lab from the dashboard~~ - done 2026-10-12: the footer and the search palette
  (Ctrl/Cmd+K), plus the link in the methodology. The header's design is closed; leave it.
- A light look at whether the first paint needs the fonts it waits for. (2026-10-26: it does not wait
  for them - the static header paints at 0.3-0.4 s on the phone profile below, before the font
  arrives, because the font is `display=swap`.)
- ~~Measure the first paint~~ - done 2026-10-26, and it was slow; see "The first paint".
- ~~Read the bar charts on a phone and by keyboard~~ - done 2026-10-27 (owner-run, second design
  pass): every chart now goes through one `readable()` helper in `lab.html` - point, tap (the reading
  stays after the finger lifts) or focus it and use the arrows, Home and End; the bar being read is
  outlined. At 375 px eight of the size effect's ten bars had printed no figure. A line chart's label
  ends on its last month's reading.
- ~~A failed lazy part~~ - done 2026-10-27: the experiment's title and verdict stay, an alert says what
  did not load, and "Try again" refetches (`part()` already forgot a failed request).
- ~~Navigation for keyboard and screen-reader users~~ - done 2026-10-27: the tab title names the
  experiment; opening one from the index, pager or a card moves focus to its heading (not on first
  load); the experiment list answers Up/Down/Home/End and ArrowDown on the picker opens it.
- Also 2026-10-27: 44 px controls on a phone, equations wrap, the no-effect line on its own line, a
  key to the meters on the overview, a link from each verdict to "What it means for the screener",
  a way on at the foot, a `<noscript>` note, and a print stylesheet. `tests/test_lab_reading_and_access.py`.
  `lab_engine.js` and the data were not touched, so `ASSET_VERSION` did not move.
- ~~The overview on a phone, axis units, "Copy a link" confirmation, the cramped hero~~ - done
  2026-10-27 (follow-up pass). On a phone each card is its title and verdict meter, the whole card a
  link, with the authors, the no-effect line and the takeaway under "What it found"; every experiment
  is still listed. Measured at 375 px: cards 6,990 -> 3,894 px, overview 17,699 -> 14,625 px (the rest
  is the after-the-paper, scorecard and category tables, left whole). Every bar chart's y axis carries
  "%" on each tick, with a true minus. "Copy a link" confirms through a polite status region beside
  it, including when the clipboard cannot be reached. The hero's three figures are rows - figure, then
  its label beside it - instead of three 110 px columns. `tests/test_lab_reading_and_access.py` (18).
- ~~The overview's three tables on a phone~~ - done 2026-10-27, round two (`plan/ui-elevation.md`,
  "round two"). With Inter loaded they were 8,313 px at 375; now 5,615 (page 15,904 -> 13,206). After
  the paper is a row per result with its drift drawn (it had been hidden on a phone); the scorecard
  and the category map keep every category's row, weight, measured/covered text and experiments, and
  fold only the third column behind a 44 px button named for it ("Left open", "Not covered" - the map's
  had lost its label on a phone). Every row shown; print shows every cell; desktop unchanged.
- Also round two: one banner / one main / one footer and underlined in-sentence links (axe-core
  4.10.2: 0 violations on the overview and three experiments at 375 and 1280, from one serious and two
  moderate rules on every audit); the menu's two files preloaded from the head; an experiment's part
  asked for at a mouse press, a 150 ms hover or keyboard focus on its card or menu entry - never a
  finger coming down, which as often starts a scroll. `lab_engine.js` and every data file untouched.
- ~~**153 factors on a phone take 4.5-5 s to open**~~ - done 2026-10-27, round three: usable in 2.0 s,
  its opening chart complete in 3.5 s; each size group is its own part and its figure is checked when
  its series arrives. The eight sorts were split the same way (earnings yield 2.0 -> 1.0 s). See "The
  first paint", round three.
- Round three also: on a phone the 153 factors' chart is a row per theme (the angled names had run
  into one another), and every overview card's count sits under its meter.

## The first paint (measured 2026-10-26)

OWNER_FOCUS 2026-10-20 item 7 asked for it to be measured, and the JKP series moved out if it was slow.
It was. **Before:** one `lab_data.js`, 3.15 MB, **1.18-1.22 MB gzipped** as Pages serves it, all of it
fetched before the menu and the overview could render. **Threshold judged by:** Lighthouse's mobile
profile (4x CPU, 150 ms, 1.6 Mbit/s - "slow 4G"), on which it calls a page *interactive* fast at
3.8 s or less. The download alone is 6.1 s on that profile, by arithmetic, before any script runs.

Measured with Playwright + Chromium against a local server that gzips as Pages does (cache off,
median of 3 loads, run twice; the live site was measured too, but this machine's own connection
made those 7-26 s and too noisy to compare):

| | Before | After |
|---|---|---|
| `lab_data.js`, gzipped | 1,180 KB | **100 KB** |
| Phone profile: menu and overview on screen | **6.2-6.4 s** | **0.95 s** |
| Phone profile: first paint (the static header) | 0.29-0.34 s | 0.34-0.36 s |
| Desktop, unthrottled: overview on screen | 0.10-0.18 s | 0.06 s |
| Script cost (V8 `EvaluateScript` of `lab_data.js`, phone profile) | 9-11 ms | 2-3 ms |
| Phone profile: opening "153 factors" from the overview, first time | 0.5 s | **4.0-5.2 s** (fetches 710 KB) |

**What was slow was the bytes, not the script.** V8 streams and parses the file off the main
thread while it downloads; evaluating it costs about 10 ms even at 4x CPU. So the fix is to move
bytes off the first screen, and nothing about the arithmetic changed.

Where the bytes were (gzipped): `jkp` 710 KB (60%), `sorts` 212 KB, `size` 51 KB, `double` 39 KB,
`split` 35 KB, `experiments` 35 KB, `quintiles` 28 KB, `market` 28 KB, `momentum` 22 KB, `factors`
9 KB, the rest about 8 KB. The first screen reads only `experiments`, `after_the_paper`,
`scorecard`, the attributions and `momentum.months`; the six series no first screen reads are now
their own files. `momentum`, `market` and `factors` stay in `lab_data.js` because the first two
experiments and the five-factor one read them, and together they are 59 KB.

**The trade, stated:** the first time a reader opens an experiment whose series moved, its file
is fetched then - on the phone profile 0.5 s for `size`, `split`, `quintiles` or `double`, 1.4 s
for the eight sorts, and 4-5 s for the 153 factors, with "Loading this experiment's data..." on
screen meanwhile. A reader who never opens the 153 factors never downloads them.

**Identity:** every figure is unchanged. The object reassembled from the new files deep-equals the
old `lab_data.js`'s - in Python (`==` and a sorted-key serialisation, 3,153,295 bytes both) and in
node, running the files in one window in the page's order (`assert.deepStrictEqual`); the build
with the published `built` date reproduces the committed files; and the page's rendered text of
every experiment, at 1440 and 375 px, is identical before and after.
`tests/test_factor_lab.py` keeps it so: lab_data.js stays under a **200 KB gzipped budget**
(`FIRST_PAINT_BUDGET_GZ`, 1 s of the phone profile), the committed files are exactly what
`write()` produces, the parts run in node give back the whole payload, and in a browser the
overview loads no part while each experiment, opened fresh, loads exactly its own.

**Round two, 2026-10-27 (re-measured; same profile plus 375 px):** menu usable at a median 1.57 s
(1.67 before the head preload; `lab_data.js` arrives at ~1.0-1.3 s, then ~260-290 ms of first layout
at 4x CPU); size effect opens in 0.75 s from a tap; the eight sorts 1.55 s; **153 factors 4.5-5.0 s,
still the worst**; a re-run after any condition change 25-100 ms on all seventeen experiments. What a
fix for the 153 factors would move: `jkp` is 153 factors x 1,200 months x three universes (all, mega,
large), already integer basis points and ~1.3 bytes a number gzipped, so it cannot shrink losslessly
by much; the experiment's opening render reads "all" and "mega", and its self-check
(`compareReplication`) all three. Shipping it as three parts would let the page draw from two and
check the large-cap figures when the third arrives - a change to `LAZY_KEYS`, `write()`, the node
reassembly test, `PARTS` and `ASSET_VERSION`, and to when the "disagrees with the build" warning can
appear. Worth a lab session; it saves about a third of the wait.

**Round three, 2026-10-27 (owner-run evening agent) - the 153 factors, split by universe.** Measured
with Playwright + CDP on the same profile (375 px, 4x CPU, 150 ms, 1.6 Mbit/s x 0.9, cache off, a
local server gzipping as Pages does, external fonts blocked so both sides load the same bytes), from
a tap on the experiment's card on the overview, median of 5 (machine shared with other sessions, so
+-0.3 s noise; scratch harness in the gitignored `logs/round3-lab/measure.py`):

| | Before (round two's files) | After |
|---|---|---|
| `jkp` part(s), gzipped | one file, 716 KB (three universes) | `jkp` 243 KB (meta + all stocks), `jkp_mega` 234 KB, `jkp_large` 235 KB |
| 153 factors: reading, table and "Against the paper" on screen | **5.03 s** (4.89-5.14) | **1.98 s** (1.84-2.03) |
| 153 factors: opening chart complete (needs the mega caps) | 5.04 s | 3.53 s (3.35-3.57) |
| Earnings yield (largest sort): opened | 2.04 s (`sorts`, 212 KB) | **0.99 s** (`sorts_earnings_yield`, 38 KB) |
| Menu usable (lab_data.js 99 KB gz both sides) | 1.61 s | 1.39-1.72 s (unchanged within noise) |
| Re-run interleaved at the end, machine under load (n = 3 each) | 5.11 s usable / 5.13 s chart | 2.35 s usable / 3.81 s chart |

How it works: `LAZY_INTO` maps a part to the path it goes back at. The experiment opens on `jkp`
(the factors, months, market and the all-stocks series); it asks for the mega caps at once because its
opening chart draws them beside all stocks, and for the large caps only when they are chosen, linked
(`#replication-crisis?universe=large` opens on them and leaves the mega figure pending instead) or
asked for with "Check it now". **The self-check is never dropped**: `E.compareReplication` returns a
figure whose series has not loaded as `pending` (no number, no verdict; with every series present the
rows are exactly as before - a node test pins both), the page prints the build's own figure for it
labelled "The build's figure - not yet re-run in this browser", never counts it as checked or as a
disagreement, and re-runs it the moment its series lands; the line under the table says how many of
the ten were re-run and which group is still waiting (claim `lab.replication_check`). A group whose
series fails to load says so where it would have drawn, with Try again. The eight sorts moved to one
part each the same way (`sorts` in `lab_data.js` is the empty object they go back into, +6 bytes gz).

**Identity:** the reassembled payload equals round two's - 3,153,295 sorted-key bytes both, `==` in
Python, and in node with every branch run *before* its holder (the order a slow parent and a quick
branch arrive in). `lab_engine.js` changed only in `compareReplication`'s pending rows; every parity
test passes at 1e-9. `ASSET_VERSION` 28 (both `?v=` tags and both preloads).

**Publish paths:** none change. The lab is built by sessions (`python factor_lab.py --build`) and
merged with the code; `scripts/data-run.ps1` never builds or stages a lab file, and neither
runner's payload gate names `lab_data.js` - the lab's parse check is `tests/test_factor_lab.py`.

## Open, for the owner

- **Data terms.** The French library's pages carry a copyright line and no stated terms for
  reuse. `lab_data.js` publishes a *derived* monthly series with attribution and a link, not the
  library's files. If that is more than you want public, delete `lab_data.js` and `lab.html` and
  the rest of the site is untouched.
- **More agents at once.** The idea as written used twelve. One experiment a week needs none.
  If you want the whole queue quickly, say "use a workflow" in a session and it can run several
  experiments in parallel - at several times the usage.

## Progress (update each session)

- **2027-01-01 (13:00 session) - not an experiment: the monthly library refresh, and this time the library revised its history.**
  `factor_lab.fetch()` (French files only; the pinned OSAP and Daniel-Moskowitz releases were not re-downloaded), then
  `--build`. Twenty-one of 22 files changed, each gaining October 2026 (market excess -1.37, size +0.62, value +3.78);
  the BE-ME file was already on this release (downloaded 12-18), so the files are aligned again. **Unlike 12-04 the
  release is built on the 202610 CRSP database and revised history**: thousands of return figures back to 1973 moved,
  almost all by a hundredth, and 2025-2026 months by up to several points (the market's July 2026 excess return
  -0.61 -> -1.61; big-company profitability's January-June 2026 months down 1.5-2.4 points each). **Every replication
  verdict is unchanged** - 281 compared figures, 84 outside, before and after, the same figures outside; 18 moved in
  their shown decimal. Three after-the-paper sentences the revision made untrue were rewritten at their source with
  their tests, none by stretching a bound: (1) big-company profitability since 2000 fell from t 2.17 to 1.97 (the
  revision alone, on the same months: 1.94), so takeaway 8 and the front page's Quality row no longer say it is "still
  distinguishable from zero" but "near the usual bar ... at the edge of what can be told from zero" (the test now
  reads a band, 1.7-2.5, with the other three under 1.5); (2) experiment 20's dated September figures (-0.52, t -1.9;
  August -0.58, t -2.2) do not reproduce on the new release, so the open detail gives the October window, -0.55
  (t -2.0) (note section 10); (3) the Size rule reads **0.170, t 2.38 - not refuted** (note section 11), and the
  takeaway's "0.16%" is "0.17%" again. The browser test that pinned "1 of the 4" big-company factors over the bar now
  checks the page's count against Python's. `ASSET_VERSION` 35. No weight is proposed by any of it; the 2x3 factors'
  profitability reading is no reason to touch Quality (its weight rests on `research/2026-12-07-what-is-quality-for.md`,
  which does not cite this t).

- **2027-01-01 (06:00 session) - experiment 22: Daniel & Moskowitz (2016) on the authors' own momentum
  portfolios (queue row 2b).** The nominated candidate, Cooper, Gulen & Schill's Panel C, had no open copy
  today (two core.ac.uk 403s, a 404, a Yale link to a different paper; none worked around), so row 2b was
  taken instead. Tolerances and figures are experiment 2's (written 2026-10-12), pre-registered with the
  file and a 13-15 prediction in `a66f7a4` before any return was read. **15 of 15 within**; experiment 2's
  six misses all close. New plumbing: a `crashes` record may name its own series (`crash_data`), read
  from the lazy part `lab_data_momentum_dm.js` (`momentum_dm_data`, which refuses a file whose months would
  not line up with the market series); an after-the-paper row; `ASSET_VERSION` 34. **Second reader** (a
  subagent, no `factor_lab` import): every figure on both releases to the printed decimal. Twenty-two
  experiments, **175 of 259 within**; 26 of 30 directional results weaker after their papers. Research only -
  no weight proposed. `research/2027-01-01-lab-momentum-authors.md`.
- **2026-12-25 (13:00 session) - not an experiment: experiment 20's second reading.** Ang, Hodrick, Xing & Zhang (2006), read by a session that did not build it. NBER's link refused (403) and was not worked around; the Wayback copy of the same address is byte-identical to the 11-25 copy. Table VI Panel B (PDF p. 50): all six reference figures exact. Recomputed without `factor_lab` (zipfile/csv, numpy, statsmodels HAC): the five means and gap (3 of 6 within, the same three), the after-the-paper gaps, and all six alpha rows of sections 5b and 8, to the published decimals. `1c9aa54` precedes the result by four minutes and no later commit moved a figure or tolerance. The published article refused (403). Nothing corrected. Queue row 7e's stale "a second reader" removed (done 2026-11-07). `research/2026-11-25-lab-idiosyncratic-volatility.md` section 9; `research/measurements/2026-12-25-lab-idiosyncratic-volatility-second-reading.py`.
- **2026-12-18 (06:00 session) - experiment 21: Fama & French (1992), Table IV Panel A, book-to-market, on
  the library's BE-ME deciles.** Queue row 6b's open panel. The queue's `EarningsSurprise` still has no open
  copy of its paper, so it waits. The open scan of the article has no text layer; Panel A was read from the
  page image and a zoomed crop. Tolerances (experiment 6's, 0.05 / 0.08) and a 5-8 prediction committed
  before the library file was downloaded (`23e0292`); a null matches 0 of 11. **5 of 11 within**: the middle
  matches, both ends miss toward the middle, spread 1.03 (t 5.0) against 1.38. After the paper: equally
  weighted 0.93 (t 4.3) since 1991 and 0.37 (t 1.3) since 2007; by market value 0.27 (t 1.1) and -0.20
  (t -0.5) - earnings yield's turn. **Second reader** (a subagent, no `factor_lab` import): every paper
  figure, the 5 of 11 and every spread and t to within 0.005. New plumbing: a `SORTS` entry and its part
  file only; `ASSET_VERSION` 33. Twenty-one experiments, **160 of 244 within**. The BE-ME file ends
  2026-10, one month past the other French files (downloaded today, not in the 12-04 refresh); the
  next first-Friday refresh aligns them. Research only - no weight proposed.

- **2026-12-04 (owner-run evening) - the monthly library refresh, a refresh and not an experiment.**
  `factor_lab.fetch()` then `--build` (the pinned Open Source Asset Pricing release was not
  re-downloaded). Twenty of the 21 French files changed, each gaining September 2026 (market -1.07,
  size -4.60, value -1.55, profitability -3.22, investment +1.08); history in the sections the lab
  reads is unchanged but for the last two months by at most 0.22. **Every replication figure is
  identical before and after - 155 of 233 within, the comparison report byte for byte.** Four
  sentences that describe the years *after* the papers went out of date and were rewritten at
  their source, each with its test and none by stretching a bound: experiment 20's alpha since 2001
  is **-0.52 (t -1.9)** where the page said -0.58 (t -2.2) and "it survived" - now "at the edge of
  what can be told from zero" (note section 8, which also corrects a mislabelled window in its
  table); the size factor since 2014 averages -0.21% a month, so the methodology's limitation 11 no
  longer lists it as "close to zero"; momentum among big companies outside the panic state is 0.35%
  a month since 2000, so "about 0.3%" became "between 0.3% and 0.4%"; and the Size rule's reading
  is **0.157% a month, t 2.22 - still not refuted** (was 0.166, 2.36; `research/2026-10-20-size-weight.md`
  section 11). `ASSET_VERSION` 32. No weight is proposed by any of it.
- **2026-11-25 (13:00 session) - experiment 20: Ang, Hodrick, Xing & Zhang (2006), idiosyncratic
  volatility, on the French library's residual-variance quintiles.** The queue's Next,
  `EarningsSurprise`, was not built: Foster, Olsen & Shevlin (1984) is on JSTOR with no open copy
  found, and the lab reads the table before writing a tolerance. Risk's open row was taken instead:
  the paper's headline sort, Table VI Panel B of NBER w10852 (read with pypdf). Tolerances committed
  first (`1c9aa54`), experiment 5's sizes; the volatilities left out of the count so a null matches
  1 of 6 (rule 8), predicted 3 or 4. **3 of 6 within**: the calmer three fifths match, the most
  volatile earned 0.76% a month against -0.02%, the raw gap -0.32 (t -1.18) against -1.06. Measured
  and stated but not scored: the gap's three-factor alpha, -0.54 (t -3.7) in the paper's years and
  -0.58 (t -2.2) since 2001 - half the paper's, and it survived (`factor_lab.ff3_alpha`, tested).
  New plumbing: a `SORTS` entry and its part file only; `ASSET_VERSION` 31. Twenty experiments,
  **155 of 233 within**. Research only - no weight proposed; a Monday question (score idiosyncratic
  rather than total volatility?) is in the note's section 6. Still open: a second reader.

- **2026-11-06 (13:00 session) - experiment 19: Mohanram (2005), the growth score, on OSAP's `MS`
  groups.** Growth was the last category of the eight with no rerunnable experiment, and the lab's own
  category table said the study behind it could not be rerun on free data - which this disproves. The
  accepted manuscript was read with pypdf (TSpace, April 2004; the version of record was not obtained)
  and OSAP's `MS.py` at tag v2.0.0 before the tolerances were committed (`4a55141`), with only the two
  portfolio files' metadata looked at. **4 of 7 within**; a null matches 3, as the record predicted.
  The strong end reproduces (16.5% a year against 17.4%), the weak end does not (+3.2% against -4.0%),
  so the spread is 13.3% against 21.4% and outside - and the paper's own size-adjusted panel says the
  weak end is where its effect lives, so the half that reproduces is the half a long-only screener can
  use. **It survived its sample** (5.0% a year since 2002, t 2.3; 6.0% by market value since 2007,
  t 2.2), which almost nothing in this lab has. New plumbing: a discrete signal's groups come from the
  library's own cut and its VWforce twin (`OSAP_HF_FILES`); a `Growth` group in the menu;
  `ASSET_VERSION` 30; the scorecard's Growth row and the methodology's "Rerun the research" paragraph
  moved with it. Nineteen experiments, **152 of 227 within**. Research only - no weight proposed; the
  open Growth question (composition) is sharpened in the note's section 6 for a Monday. The three
  overview tables stay inside their phone budget (5,966 px of 6,000); the Growth cells were shortened
  for it, not the budget.

- **2026-11-02 (evening agent, worktree) - experiment 18: Chan, Jegadeesh & Lakonishok (1996), analyst
  revisions, on OSAP's `REV6`.** Analyst Revisions was the one category with no experiment. The
  published article could not be obtained; the NBER working paper (No. 5375) was read from rendered
  page images (its text layer is unreadable OCR), Table 5 Panel A. Tolerances and figures committed
  first (`4e1f6a7`), with OSAP's REV6 code read beforehand at tag v2.0.0 so the five construction
  differences are in the record. **3 of 3 within**; the spread lands above the paper's, as predicted.
  New plumbing: `read_osap` reads parquet; `fetch_osap` also takes files from the release's Hugging
  Face branch (`OSAP_HF_FILES`); a `Revisions` group in the menu; `ASSET_VERSION` 29. Eighteen
  experiments, **148 of 220 within**. Research only - no weight proposed; three questions for a
  Monday in the note's section 8. **Second-read 2026-11-02** (a different session, separate
  worktree): all reference figures exact in a fresh download of the working paper, the six-month
  figures matched to the published article through a co-author's 2001 review, every measured figure
  reproduced by `research/measurements/2026-11-02-lab-revisions-second-read.py` (no `factor_lab`
  import), the pre-registration and the null verified. **3 of 3 stands; no page figure changed.**
  Two sentences of the note corrected (section 8's "about half in every period" - not since 2007,
  0.78 against 0.83; section 6's t 1.79 is short of the bar, not inside it).

- **2026-10-27, round three (owner-run evening agent; `plan/ui-elevation.md` "round three") - load
  order and presentation; no figure changed, `ASSET_VERSION` 28.** The 153 factors open in 2.0 s on
  the phone profile (5.0 before): each size group is its own part, checked against the build when it
  arrives and labelled as the build's until then. Each sort is its own part (earnings yield 2.0 -> 1.0
  s). On a phone the 153 factors' chart is a row per theme; every card's count sits under its meter.
  `tests/test_factor_lab.py` (+1, 78 in all), `tests/test_lab_reading_and_access.py` (+5, 28 in all).
  Not done, for a later pass: month counts print without a thousands separator ("Over 1140 months",
  in about ten sentences, several pinned by tests); the scorecard and the category map still list the
  same experiment links twice a section apart on a phone (a content decision for the owner).

- **2026-10-27, round two (owner-run evening; `plan/ui-elevation.md` "round two") - presentation, access
  and load order only; no figure, data file or `lab_engine.js` changed, `ASSET_VERSION` stays 27.** The
  overview's three tables read as rows on a phone (8,313 -> 5,615 px), axe-core finds nothing on the
  lab or the research page, the menu's files are preloaded, and a part is asked for at a mouse press,
  hover or focus. `tests/test_lab_reading_and_access.py` (+5). Open: 153 factors take 4.5-5 s to open
  on a phone.

- **2026-10-27 (owner-run, UI pass - `plan/ui-elevation.md`) - presentation only; every figure and
  sentence unchanged, `lab_data*.js` and `lab_engine.js` untouched (so no `ASSET_VERSION` bump).**
  The four wrapped rows of pill chips became one **experiment index**: a sticky numbered column beside
  the experiment at 1080 px and wider, and a single picker (`#picker`) that opens the same `#tabs`
  list on a phone or tablet (Escape, a tap outside or a choice closes it). Every **verdict is drawn**:
  one cell per figure, filled where it lands within tolerance, amber outline where not, a tick at the
  no-effect baseline (`meter()`, on the cards and in each experiment's verdict box); each "Against the
  paper" row draws its difference on its tolerance band (`gauge()`); each "In the paper's sample, and
  after it" row draws both values on its own scale (`slope()`). The hero carries the overview's three
  counts; titles are the display serif; charts gained an axis, year ticks and a point per line at the
  month being read; a lazily loaded experiment shows its title, paper and verdict at once with
  placeholders under "Loading this experiment's data…"; previous / next sit at the foot of each; and
  a link to one experiment (`lab.html#five-factors`) now opens on it rather than on the hero above.
  One test edit: the phone click in
  `test_the_overview_loads_no_heavy_series_and_each_experiment_only_its_own` opens `#picker` first and
  pins that it opens and closes.

- **2026-10-26 (night, owner-run agent) - the first paint, measured and fixed.** OWNER_FOCUS
  2026-10-20 item 7. 1.18 MB gzipped stood between a phone and the menu (6.2-6.4 s on Lighthouse's
  mobile profile); the six heaviest series moved to `lab_data_<key>.js`, loaded per experiment, and
  the menu now arrives at 0.95 s. Every figure byte-identical (proof in "The first paint");
  `ASSET_VERSION` 27; three new tests (77 in the module).
- **2026-10-20 (evening) - experiment 17: Piotroski (2000), on Open Source Asset Pricing.** The
  "Free data to evaluate" row for OSAP was checked (terms in the table above; full account in
  `research/2026-10-20-lab-osap.md` section 2): free, no account, code GPL-2.0, no stated data
  licence, the authors ask to be cited. Google Drive refused every file for about ninety minutes
  ("Quota exceeded"); the tolerances were committed in that window, before any return was read
  (`ce78f7d`), and the files arrived on retry. **1 of 4 within**: the high-score end matches, the
  low-score end does not, and the decile cut of a ten-value score is the measured reason. The
  generic sort now reads a second source (`SORTS[...]["source"] = "osap"`, `read_osap`,
  `osap_sort_data`, `fetch_osap`; files in gitignored `data/lab/osap/`, found beside
  `data/lab/french/`), and the page's footer carries a second attribution
  (`attribution["others"]`). Nothing on the page changed otherwise. On its own branch: fifteen
  experiments, 125 of 190; **merged after experiments 15 and 16 the same night, it is experiment 17, and the lab stands at seventeen experiments, 145 of 217 within.** **Do not `pip install openassetpricing` into the project's Python** - it pulls
  `wrds`, which downgraded pandas below the pinned 2.3.2 (restored); `fetch_osap` needs neither.

- **2026-10-20 (later) - queue row 4b: size among large companies, profitability held fixed (Asness,
  Frazzini, Israel, Moskowitz & Pedersen 2018).** Set by the size note's section 9, whose refutation
  rule was committed with the tolerances before the library's 25 size-by-profitability file had been
  computed on (`39a6727`). Read from the published article (Table 3 Panel A and p. 495) with `pypdf`.
  **10 of 17 within**; the averages across the five profitability rows match, the profitable-minus-weak
  spreads are about half the paper's (operating profitability is one part of QMJ). **The rule: not
  refuted** (0.166% a month, t 2.36, against 0.136% and 1.5), so Size's 5% stands as the note decided;
  the margin over the plain spread is 0.030 (t 1.24) and since 2013 the conditional spread is -0.107.
  A new kind, `double`, which prints a note's pre-registered rule beside the comparison and never counts
  it. Sixteen experiments, 144 of 213 within. Research only - no weight proposed.

- **2026-10-20 - experiment 15: Jensen, Kelly & Pedersen (2023), on their own 153 factors.** The first of the
  two free libraries checked (terms at the source: CC BY-NC 4.0, anonymous download; the licence forbids
  commercial use, so this data stays on the teaching page and out of anything a fund would run). Read
  from the published article (pp. 2467-2496) with `pypdf`; tolerances committed before the run
  (`438a7f9`). **10 of 10 within**, and the paper's own counts (102, 115, 119) reproduce exactly. A new
  kind, `replication`, puts every one of the 153 factors and 13 themes behind a period, a size group and
  a test the reader picks. What it adds for the screener (`research/2026-10-20-lab-jkp.md` section 6),
  on a construction independent of the French library: among mega caps value lives in earnings and
  cash flow, not book value; free-cash-flow yield holds up there better than experiment 11's
  cash-flow sort suggested; momentum is flat since 2000; profitability holds best. Research only - no
  weight proposed. Fifteen experiments, 134 of 196 within.
  **Second reading (same night, a different session):** all ten reference figures re-read from a fresh
  copy of the article and transcribed correctly; `438a7f9` holds every figure and tolerance and no
  return-computing function, nothing widened since; all ten recomputed from the raw files with an
  independent pandas/numpy script, matching the page. Noted, not changed: the paper's 82.6% / 83.3%
  fit its own 102 / 115 counts only swapped (within 5.0 either way). One licence gap fixed: the page now
  keeps the licensor's copyright notice (CC BY-NC 4.0 s.3(a)(1)(A)(ii)). Note section "Second reading".

- **2026-10-19 - experiment 14: Cooper, Gulen & Schill (2008), asset growth.** Read from the published
  article (Table II Panels B.1/B.2, pp. 1618-1619); tolerances committed on their own before the
  library's investment file was compared (rule 3), and checked against rule 8 from the record (a null
  matches 6 of 24, missing every end, spread and t-statistic). **13 of 24 within**; both spreads below
  the paper's and outside. The generic sort now takes `also` (a second weighting compared in the same
  table) and reports each spread's t-statistic (`t_spread`). After the paper, value-weighted: -0.07% a
  month (t -0.29). What it says for the Growth/Investment composition question is in
  `research/2026-10-19-lab-asset-growth.md` section 6 - research only, no weight proposed. The menu has
  an Investment group; Growth's map row and scorecard now point at this sort. Fourteen experiments,
  124 of 186 within.

- **2026-10-15 (owner-run, 22:30) - experiment 13: Asness, Moskowitz & Pedersen (2013), value and momentum
  together, and a new layout (`combo`).** 7 of 10 within: each premium and the mix's average match
  the paper; the hedge is milder (-0.22 vs -0.53) so the mix's Sharpe is lower (0.49 vs 0.63). After
  2011 among big companies the hedge is stronger (-0.37) and every Sharpe ratio about zero. A new
  combination experiment is a record with `kind: "combo"`; it reads `split` and `factors`, no new data.
  Thirteen experiments, 111 of 162 within.

- **2026-10-15 (owner-run, night) - experiment 12 shipped: Sloan (1996), accruals.** 6 of 11 within;
  spread 4.8% a year against the paper's 10.4% (Table 6, size-adjusted, year t+1). Since the paper:
  equal-weighted 0.30% a month (t 2.9), by market value 0.22% (t 1.45), and since 2007 by market value
  0.09% (t 0.47). Accruals are 5% of Quality; nothing to change - the screener's measure (net income
  less operating cash flow, over assets) is closer to Sloan's than the library's is. Twelve
  experiments, 104 of 152 figures within.

- **2026-10-15 (owner-run, evening) - experiment 11 shipped: Lakonishok, Shleifer & Vishny (1994),
  cash-flow yield.** The nearest public sort to the screener's heaviest single metric (FCF yield,
  ~10% of the composite). The paper's Table 2 (NBER w4360) reports size-adjusted annual returns, so
  `reproduce_sort` gained `relative` (each group against the average of the groups) and `scale`
  (12, percent a year). Tolerances (2.0% a year a decile, 4.0 the spread) written before the run:
  **11 of 11 within**, spread 11.05% a year against the paper's 8.4. **After the paper, the
  weighting decides it** - high-minus-low cash-flow yield, % a month: equally weighted 0.47 (t 2.7)
  1990-2026 and 0.15 (t 0.6) since 2007; **by market value 0.02 (t 0.1) since 1990 and -0.32
  (t -1.0) since 2007.** A large-company book is the value-weighted one. **What it means for the
  weights: nothing yet** - the public sort differs from the screener's metric in three ways
  (capex not subtracted, shares not enterprise value, whole market not within sector), so it is a
  question for a research note, not a reason. Eleven experiments, 98 of 141 figures within.

- **2026-10-15 (owner-run) - experiment 10 shipped: Novy-Marx (2013), profitability.** The owner
  asked for more in the lab and for whether the lab says the methodology should change. 6 of 6
  within tolerances written before the comparison; the spread lands below the paper's for the two
  reasons written down beforehand. **What it means for the weights: nothing to change.** Gross
  profit against assets is 22% of Quality, and Quality 22% of the composite; the rerun supports
  that measure at its strength in the paper's sample and shows it, like every other result here,
  weaker and not yet distinguishable from zero since - while delivering lower volatility at the
  profitable end, which is the Risk category's argument made by Quality's measure. Ten
  experiments, 87 of 130 figures within tolerance.

- **2026-10-12 (owner-run, past 23:00) - experiment 8 shipped: do the factors work among large
  companies?** Fama & French (2015) Table 4A's second block, the factors within each half of the
  market: **12 of 18 within** tolerances written first (17 or so were expected; the misses are all
  value and profitability among big companies, and stay marked). A new kind, `split`
  (`split_data`, `split_run`, `E.splitRun`, renderer `bigAndSmall`), with momentum shown beside
  the paper's three. **And the front page now has a scorecard** (`factor_lab.scorecard`): each
  category's weight from `config.yaml`, what the lab measured among large companies, what that
  leaves open. **"From the lab to the weights" above is the process and the ranked questions** -
  start a Monday there. Eight experiments, 76 of 112 figures within tolerance.
  **Before the 02:00 run: experiment 9 shipped - Israel & Moskowitz (2013), the largest fifth.**
  5 of 12 within tolerances written first; all four largest-fifth figures match and every miss
  involves the smallest fifth. It reuses experiment 8's layout: **`kind: "split"` now takes an
  optional `split` record** (`data`, `keys`, group names, presets), so another two-group
  comparison is a record and a data function, no page work. Momentum in the largest fifth since
  2000: 2.7% a year, t 0.54 - the flat stretch is there too. Nine experiments, 81 of 124
  figures. **Friday 2026-10-16 is a retrospective, so the lab's next day is 2026-10-23**: the
  paper's risk-adjusted figures, or Novy-Marx (2013).
  **After midnight: question 2 (value and momentum among large companies) was researched** from
  six more papers - `research/2026-10-12-value-and-momentum-among-large-companies.md`. No weight
  proposed to change; the methodology's Valuation and Momentum sections now state the
  large-company evidence, and momentum's record since 2000, with the figures held to the lab's
  data by `tests/test_large_company_evidence.py`. **Next for the lab: rerun Israel & Moskowitz
  (2013)** - the largest size quintile, long and short sides, by period, to 2026.
  **Near midnight: question 1 (Growth) was researched** from six papers and the index providers'
  own methodology documents - `research/2026-10-12-growth-category.md`. The methodology page and
  the scorecard's Growth row say what it found. No weight moved; a 3-point proposal waits for
  review (the table above).
  **Later the same night: experiment 8 also splits each big-company factor into its two sides**
  (held group minus the market, market minus shorted group; they add up to the factor, and a
  test checks it month by month). Not in the paper's table, so not in the comparison.

- **2026-10-12 (owner-run, the last of the night) - experiment 7 shipped: market beta**, and
  **the methodology page now links each category to its experiments** (generator; a test keeps
  the links in step with `CATEGORY_MAP`, because the pipeline may not import the lab). Seven
  experiments, six of eight categories covered; Growth and Analyst revisions have nothing and
  the front page says why. **When you add an experiment, three things must move together or
  the suite fails:** `TAKEAWAYS`, `CATEGORY_MAP`, and the "Rerun the research" paragraph in
  `run_screener.build_screener_overview`.

- **2026-10-12 (owner-run, the same night) - experiment 6 shipped: earnings yield.** Fama &
  French (1992) Table IV Panel B on the library's earnings-yield deciles: 7 of 11 within, the
  shape and the end-to-end gap both matching. Six experiments; Valuation now has a sort on a
  yield, not only book-to-market. What it shows since 2007 is in
  `research/2026-10-12-factor-lab-findings.md` section 7 and is the most important thing the lab
  has found for the screener's largest category.

- **2026-10-12 (owner-run, the same night) - experiment 5 shipped on a reusable layout.** Ang,
  Hodrick, Xing & Zhang (2006) on the library's variance-sorted fifths: 5 of 11 within. The
  page layout, the Python (`sort_run`) and the browser arithmetic (`sortRun`) are generic, so
  queue items 5, 6b and 6c (profitability, earnings and cash-flow yield, accruals) are each a
  record and a paper's table away - **read the paper's table and write the tolerances first.**
  The experiment switcher is one swipeable row on a phone.

- **2026-10-12 (owner-run, the same night) - the lab has a front page.** `lab.html` now opens
  on an overview: a card per experiment with its verdict and a one-sentence takeaway, and a
  table of what the lab can and cannot put behind each of the screener's eight categories
  (`factor_lab.CATEGORY_MAP`, `TAKEAWAYS`). Every takeaway is checked against the published
  data by a test; the map must list the config's eight categories exactly. **Keep both true when
  adding an experiment** - the tests will insist. The same session added limitation 11 to the
  methodology page (generator): what the four factors have earned since 2014, as a registered
  claim that a monthly refresh of the lab can falsify.

- **2026-10-12 (owner-run, the same night) - experiment 4 shipped, and it mostly fails.** Fama &
  French (1992) Table II on the library's size deciles: 3 of 11 within tolerances written
  before the first run. Rule 5 in action - the failure is published with its likely cause (a
  different set of companies), not tuned away, and a test fails if the tolerances move. The page
  adds a bar chart by size group with the two largest in the accent colour, and the difference
  between the ninth and tenth groups for any period, equal- or value-weighted.

- **2026-10-12 (owner-run, the same night) - experiment 3 shipped.** Fama & French (2015) on the
  library's five factors: 20 of 21 within tolerances written before the first run. The page
  follows one factor in the accent colour against the other four, with each factor's average
  month, t-statistic and growth, and what the other four leave unexplained of the one followed.
  **What the three experiments say for the screener is in
  `research/2026-10-12-factor-lab-findings.md`** - read it before the next methodology session:
  the results weakened after their samples, and value and investment are largely one bet.

- **2026-10-12 (owner-run, later the same night) - experiment 2 shipped**, at the owner's
  "keep improving ... be creative". Daniel & Moskowitz (2016) on the library's momentum deciles
  and market factors. The page sorts every month into four market states known beforehand and
  shades the panic state on the chart; at the screener's own thresholds over the paper's sample
  that state covers 94 of 1,035 months (9.1%) and momentum averaged **-1.68% a month in it
  against +1.52% otherwise**. The page now switches between experiments (`#momentum-crashes`),
  and its two script files carry a version so a cached copy cannot run against a newer page
  (`factor_lab.ASSET_VERSION`). **Tolerances were written before the first run**; rule 4's "one
  experiment per session" was set aside by the owner's instruction, not by the session.
  **A finding for the screener's rule, recorded in `research/2026-10-09-momentum-regime.md`:**
  measured on all US stocks the state also held going into April 2020 and January 2023, where
  the S&P 500 total-return index the screener reads did not show it.

- **2026-10-12 (owner-run) - experiment 1 shipped.** `factor_lab.py`, `lab_engine.js`,
  `lab_data.js`, `lab.html`, 15 tests. Reference figures from the authors' April 2012 working
  paper, read through a text copy; the published tables are not yet read. Looked at 800 and
  375 px: no sideways scroll, comparison table fits a phone with its verdict column visible,
  both charts redraw on a change, no console errors.
