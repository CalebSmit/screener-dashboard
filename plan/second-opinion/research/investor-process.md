> Background research note for v6 (written 2026-12-29). The spec files in this folder (BUILD-SPEC.md, INVESTOR-SPEC.md, INVESTOR-PROMPTS.md, BROKER-READ-ONLY.md and the others) win wherever they differ from it.

# How strong investors run a quant-plus-fundamental process, and the rulebook it implies for a nightly paper-portfolio agent

Research note for v6. Date: 2026-12-29. Scope: an S&P 500 universe, a nightly quant composite (top 25 published), the v5 "second opinion" qualitative read of that top 25, and a new nightly agent that keeps a **paper** portfolio and a decision log.

**Hard limit, restated so nothing below is read otherwise:** the agent never places, changes or cancels a real trade. It has no brokerage connection, no trading tool and no order interface. Every "buy", "sell", "add" and "trim" in this note is an entry in a paper ledger and a log the owner reads. Nothing here is a setup step for a broker, and nothing is designed to make one easy to add later.

Conventions:

- **Evidence strength:** **Strong** = peer-reviewed, large sample, replicated or a primary standard. **Moderate** = one good peer-reviewed study, or a strong study whose setting differs from ours. **Weak** = practitioner experience, anecdote or a single working paper. **Not verified** = I could not open a primary or adequate secondary source.
- **Opened** = I opened the URL in this session and the claim is from what it showed. **Repo** = the claim comes from a research note already in the screener repo (`/tmp/v6repo/research/...`), whose author read the primary source; I did not re-open it.
- A number in **bold** with no source is my own arithmetic, shown so it can be checked.

---

## Part 0. The fact that shapes everything else

The repo's own research engine rebuilt 176 months (2012-2026) from point-in-time filings and found **the composite does not measurably rank next month's returns** (pooled monthly rank IC about -0.001, 95% interval about -0.018 to +0.015), none of 27-32 pre-registered alternative weightings did better, and the existing rule-based book "lagged an equal-weighted S&P 500 in every period" (`research/2026-11-19-what-the-ranking-is-for.md`; `OWNER_FOCUS.md`, 2026-10-15 item). The decided reading (2026-11-21) is "D: a teaching tool with no return claim". The note is careful: "No measured edge is not measured no edge"; a slow (6-12 month) signal is undecidable on the data available, and an IC of 0.05 needs about 7.5 years to show at t >= 3.

Three consequences drive the rulebook:

1. **The agent's first job is to not lose money to process**: churn, costs, concentration, bad selling. Those losses are certain; any edge is not. Every default below leans toward low turnover, wide diversification within a concentrated book, and no price-based selling.
2. **Its second job is to measure** whether the qualitative layer adds anything over the quant layer alone. That needs a same-rules quant-only shadow book and decision-level grading from day one, because portfolio-level returns will take a decade or more to say anything (Part 6).
3. **"Improve every night" must not mean "re-fit every night."** Nightly re-tuning on a few months of returns is how a paper record gets overfit into something that looks good and means nothing. The agent improves its *records and calibration* nightly; its *rules* change only through a pre-registered, owner-approved, versioned process (Part 7, rule G).

---

## Part 1. Findings with sources and strength

### 1.1 Thesis records, pre-mortems and decision journals

**What a decision journal holds, and why.** The practice comes from Daniel Kahneman's advice, relayed by Michael Mauboussin: for each consequential decision "write down what you expect to happen, why you expect it to happen", because hindsight bias rewrites memory and the journal gives "accurate and honest feedback" (Farnam Street, opened: https://fs.blog/how-to-improve-the-quality-of-our-decision-making/). Farnam Street's template lists: situation, problem frame, variables, complications, alternatives considered and why rejected, range of outcomes, expected outcome **with a probability for each**, and time of day / mental state (opened: https://fs.blog/decision-journal). Strength: **Weak-Moderate** (practitioner consensus; the underlying hindsight-bias research is strong, the journal's effect on returns is untested).

**Variant view: who is on the other side.** Mauboussin and Callahan's "Who Is On the Other Side?" (Counterpoint Global; the copy I opened is dated Jan 21, 2026) sorts edges into four sources (behavioral, analytical, informational, technical) and asks the investor to explain "why the inefficiency exists and what will eventually eliminate it"; an edge exists only when excess risk-adjusted returns "can be logically explained in a way that is difficult to rebut" (opened: https://www.eatonvance.com/content/dam/im/assets/publication/thought-leadership/consilient-observer/article_whoisontheotherside.pdf). CFA Institute's Enterprising Investor defines variant perception as the ability "to distinguish our perceptions from the market's and successfully bet when there is a material difference" (opened: https://rpc.cfainstitute.org/blogs/enterprising-investor/2015/the-five-dimensions-of-variant-perception). Strength: **Weak** as evidence of returns, **useful** as a required field: a thesis that cannot name its edge source and its closing mechanism is a ranking with a story attached.

**Base rates (outside view).** Mauboussin, Callahan & Majd, *The Base Rate Book* (Credit Suisse, 2016): start from how similar cases turned out, then adjust; weight the outside view more where luck dominates. Example base rates: inflation-adjusted 3-year sales CAGR for the top 1,000 global companies 1950-2015 had median 5.4%; companies above $50 billion of sales had a 3-year median of 1.5% (opened: https://josephnoko.com/wp-content/uploads/2024/04/The-Base-Rate-Book-Michael-Mauboussin.pdf, a copy hosted by a third party; the content matched the title and authors). Every name in this universe is large, so base rates for growth are low and a thesis that needs 15%+ growth for years starts against the odds. Strength: **Moderate** (descriptive data, large sample). The Good Judgment Project found "comparison classes" was the one training principle whose self-reported use correlated with accuracy, and that a short training module improved Brier scores 6-11% (opened, secondary summary: https://aiimpacts.org/?p=1260).

**Probabilities, granularity and calibration.** Friedman et al. (2017), across 750,000+ geopolitical forecasts: rounding forecasts to coarse scales hurt accuracy, most for the best forecasters (superforecasters' mean Brier worsened 6.1-10.4% when rounded to seven bins) (opened: Mellers, Tetlock et al., chapter summary, https://scholar.harvard.edu/sites/scholar.harvard.edu/files/rzeckhauser/files/improving_the_accuracy_of_geopolitical_risk_assessments.pdf). Strength: **Strong** for forecasting in general, **Moderate** for stocks. Implication: log numeric probabilities (to 0.05), not "high/medium/low", and score them.

**Language models are overconfident when they state confidence.** Xiong et al. (ICLR 2024): verbalized confidence is overconfident by default; sampling several answers and checking their consistency reduces it, and no technique wins everywhere, with all struggling on tasks needing professional knowledge (opened: https://arxiv.org/abs/2306.13063). Strength: **Moderate**. Implication: the agent's stated probabilities must be scored and, once there is enough history, recalibrated by code.

**Knowing the company's name distorts a model's reading.** Glasserman & Lin (2023): inside the training window, anonymised headlines gave *better* trading results than the originals; the model's general knowledge of a named company (the "distraction effect") mattered more than look-ahead bias, most for large companies (opened: https://arxiv.org/abs/2309.17322). Lopez-Lira & Tang: language-model news scores predicted next-day returns, but strategy returns fell as adoption grew (opened: https://arxiv.org/abs/2304.07619). Strength: **Moderate**. Implications: S&P 500 names are exactly the large, famous companies where distraction is worst, which is why v5 already logs a name-only "prior" read as a control; and any grading of the agent's calls must use only calls logged *before* the outcome (no back-filled theses).

**Pre-mortem.** Gary Klein (HBR 2007): assume the project "has failed spectacularly", have each person list reasons privately, then revise the plan. It rests on Mitchell, Russo & Pennington (1989): prospective hindsight "increases the ability to correctly identify reasons for future outcomes by 30%" (opened: https://comprobo24.github.io/assignments/performing_a_project_premortem.pdf). Strength: **Moderate** (lab evidence on generating reasons; no evidence on investment returns). v5 already produces three `pre_mortem` items per name; the rulebook below requires each pre-mortem item to map to a checkable trigger, or be marked "not checkable".

**Kill criteria: "a state and a date".** Annie Duke (*Quit*): "The best quitting criteria combine two things: a state and a date"; set them when you set the goal; "If you are in a situation that carries with it a negative expected value, by all means quit" (opened: https://coachingforleaders.com/wp-content/uploads/free/annie-duke-quit.pdf; also Wharton's summary, https://executiveeducation.wharton.upenn.edu/wp-content/uploads/2023/05/NanoTool-2023-05.pdf, which notes it cites no controlled outcome data). Strength: **Weak** (reasoned practice, anecdote). Still the right *form* for a machine: every exit condition is (observable state, check date, action).

**A practitioner's sell reasons.** One fund manager's six reasons to sell: returns front-ended, thesis wrong, business economics worsened, adverse corporate actions (capital allocation, accounting), cycle turn, and a clearly better opportunity ("only... when it presents a significantly better risk-reward proposition") (opened: https://insights.latticework.com/the-art-of-the-sale-201903/). Strength: **Weak** (no data). Useful as a taxonomy; the "front-ended returns / profit-taking" reason conflicts with the disposition and momentum evidence below and is not adopted.

### 1.2 Combining a quant rank with a qualitative view

**Mechanical prediction is at least as good as expert judgment almost everywhere.** Grove et al. (2000) meta-analysis: mechanical methods were about 10% more accurate on average; clearly better in 33-47% of studies, clinical judgment clearly better in only 6-16% (opened: https://experts.umn.edu/en/publications/clinical-versus-mechanical-prediction-a-meta-analysis/). Strength: **Strong** (but outside finance).

**Combining model and judgment beats either alone.** Blattberg & Hoch (1990), five business forecasting settings: model plus manager improved cross-validated R-squared by about 0.09 (16%) over the better single input; a simple 50/50 weighting worked well (opened: https://ideas.repec.org/a/inm/ormnsc/v36y1990i8p887-899.html). Strength: **Moderate** (1990, five cases, not stock returns).

**Bounded modification keeps people using the model, and helps.** Dietvorst, Simmons & Massey (2018): people used an imperfect algorithm far more when allowed to modify it even slightly, performed better as a result, and the preference barely depended on how large the allowed change was (opened: https://ideas.repec.org/a/inm/ormnsc/v64y2018i3p1155-1170.html). Strength: **Moderate**. This is the evidence behind v5's "moves at most 5 places" design; the same bound should carry into the agent.

**Systematic vs discretionary managers perform about the same after risk adjustment.** Harvey, Rattray, Sinclair & van Hemert (JPM 2017), 9,000+ hedge funds 1996-2014: discretionary vs systematic equity alpha about 1.2% vs 1.1%, difference insignificant; factors explained about 73-77% of equity funds' return variance; dispersion within each group large (opened: https://people.duke.edu/~charvey/Research/Published_Papers/P130_Man_vs_machine.pdf). A CFA Institute post summarises Abis (US equity funds 2000-2017) as quant funds doing better outside recessions and discretionary funds better in recessions, and recommends "applying quantitative analysis to their own decision making" (opened: https://blogs.cfainstitute.org/blog/2022/03/01/bridging-the-fundamental-quant-divide; **the Abis paper itself: not verified**). Strength: **Moderate**.

**What this implies for the mesh.** The quant rank is the spine; the qualitative layer is a bounded adjustment plus a veto on hard, objective red flags; the language model never sets a number the code can compute, never evaluates its own triggers, and never overrides a rule.

### 1.3 Selling: why investors sell badly, and what helps

**Professionals' buys add value; their sells destroy it.** Akepanidtaworn, Di Mascio, Imas & Schmidt (J. Finance 78(6), 2023): 783 institutional portfolios averaging $573 million; buys beat a no-skill counterfactual by over 100 bp/year, sells *underperform* a random-sell counterfactual by about 80 bp/year; managers sell positions with extreme prior returns (best and worst) at rates more than 50% higher; on earnings-announcement days, sells beat non-announcement sells by more than 150 bp/year, i.e. the skill exists but attention is misallocated; the deficit is worst for fundamentals-driven, concentrated, high-tracking-error managers (opened abstract: https://nber.org/papers/w29076; numbers: repo note `research/2026-09-14-sell-discipline-and-hold-bands.md`, which read the full paper). Strength: **Strong**. This is the single most important input to the sell rules: no price-extreme triggers, scheduled attention at filings, and a rotation that reviews every holding regardless of its price move.

**Disposition effect.** Odean (1998), 10,000 discount-brokerage accounts: investors realise gains far more readily than losses, and neither rebalancing nor later performance justifies it (opened: https://faculty.haas.berkeley.edu/odean/papers/disposition/disposition.html). Repo note gives the magnitudes: PGR 0.233 vs PLR 0.155; winners sold beat losers held by 3.41% over the next year. Strength: **Strong**. Implication: the decision inputs must not include cost basis or P&L since entry; those live in reporting only.

**Rank bands (hysteresis) are the best-evidenced cost control.** Novy-Marx & Velikov (RFS 29(1), 2016): a buy/hold spread is "the most effective simple cost-mitigation" strategy; most anomalies with one-sided monthly turnover under 50% survive costs, few above it do (opened: https://www.nber.org/papers/w20721). MSCI Momentum Indexes: buffer at 50% of the target count (for a 500-name index, existing names ranked 251-750 are retained first) and a 50% turnover buffer on weight changes, "to reduce Index turnover and enhance Index stability" (opened: https://www.msci.com/indexes/documents/methodology/2_MSCI_Momentum_Indexes_Methodology_20250725.pdf). Strength: **Strong** (academic and practice agree). The repo measured on its own snapshots that strict top-25 membership implies about 122-141% monthly one-sided turnover at daily review versus 24-28% at monthly review, and that strict-rule sells round-trip back into the top 25 within five runs 71% of the time (repo: `METHODOLOGY_CHANGELOG.md` 2026-09-16 and 2026-11-03). **The repo pre-registered that it will not commit a band width until >= 8 disjoint monthly windows exist (about 2027-04), and warns "Do not pick 50 because MSCI doubles."** The paper agent's band below is therefore labelled provisional and is replaced by that procedure's answer when it arrives (owner choice C6).

**Price stops and trailing stops.** Kaminski & Lo (J. Financial Markets 2014): if returns are a random walk, a stop-loss always lowers expected return; stops help only with return persistence, and their positive evidence is an asset-class (stocks vs bonds futures) overlay at monthly frequency (opened abstract: https://dspace.mit.edu/handle/1721.1/114876; detail: repo note). Lo & Remorov (US stocks 1964-2014, as summarised): tight daily stops underperformed on costs and negative autocorrelation; wide 10-day stops roughly matched buy-and-hold risk-adjusted returns by trimming downside (opened, secondary: https://www.cxoadvisory.com/equity-premium/stop-losses-on-stock-positions-in-depth). The repo ran one pre-registered 10% stop on its own ranking-based rule over 176 months: it *worsened* the maximum drawdown in two of three periods (held-out years: -7.52% to -14.13%), raised turnover 1.4-1.8x, and helped in only 82 of 176 months (repo: `research/2026-10-22-stop-loss-on-the-bots-rule.md`). Strength: **Strong** that per-stock price stops do not help a diversified long-only book on average; **Moderate** that very wide stops can trade some return for lower downside. Not adopted.

**Momentum crashes are a market-level, not a stock-level, risk.** Daniel & Moskowitz (JFE 2016): momentum crashes cluster in "panic" states after market declines with high volatility, and a dynamic strategy roughly doubles momentum's Sharpe ratio (opened: https://www.nber.org/papers/w20439). The screener already computes this state (`factor_engine.market_panic_state`) and cuts momentum's weight in the composite then. The agent should log the state, not trade on it (it is already in the rank).

**Earnings dates.** Frazzini & Lamont: stocks expected to announce earnings earn a premium of over 60 bp/month versus non-announcers, for about four weeks around the date, back to 1927, notably in large caps (opened: https://www.nber.org/digest/mar08/stocks-rise-around-earnings-announcements). Post-earnings drift after surprises is a long-standing anomaly (Bernard & Thomas 1989; record only, no abstract: https://ideas.repec.org:443/a/bla/joares/v27y1989ip1-36.html), but a 2018 working paper finds the drift is weak at the single-firm level (SUE-return correlation 0.69 at decile level, 0.007 at firm level) (opened: https://jkatz.caltech.edu/documents/28622/peads.pdf). Strength: announcement premium **Moderate-Strong**; firm-level drift **contested**. Implications: no blanket "avoid buying before earnings" rule (it would forgo a documented premium and add a timing rule with no support); filings are the scheduled moment for each holding's review (Akepanidtaworn's +150 bp finding); a price reaction alone is not a sell reason.

### 1.4 Sizing, diversification and risk

**Equal weight is hard to beat out of sample.** DeMiguel, Garlappi & Uppal (RFS 2009): none of 14 optimised models consistently beat 1/N on Sharpe ratio, certainty-equivalent return or turnover; beating 1/N for 25 assets would need about 3,000 months of data (opened: https://ideas.repec.org/a/oup/rfinst/v22y2009i5p1915-1953.html). Plyakha, Uppal & Vilkov: equal weight beat value weight by about 2.7%/yr (13.19% vs 10.48%), 42% of it alpha, and the alpha comes from *monthly rebalancing* (contrarian, short-term reversal): rebalancing every 6 or 12 months shrank it until it was insignificant (opened: https://www.spglobal.com/spdji/en/documents/spiva/20120131_2011spiva_award_first_place_winner_paper.pdf). Strength: **Strong**. The repo already moved its own portfolio weighting to equal on this evidence (config `portfolio.weighting: 'equal'`, 2026-09-23).

**Conviction weighting.** Cohen, Polk & Silli: managers' "best ideas" (highest implied information ratio) beat the market by about 2.8-4.5%/yr while their other holdings show no significant alpha; they argue managers over-diversify (opened: https://personal.lse.ac.uk/polk/research/BestIdeas.pdf). Strength: **Moderate-Strong**, but the condition is that the manager has demonstrated skill and the "best idea" is inferred from the manager's own weights. Our ranking has no measured edge and the language model's confidence is overconfident by default (1.1), so conviction weighting now would size by noise. Adopted only as a later, evidence-gated option.

**Kelly and why full Kelly is dangerous.** MacLean, Thorp & Ziemba ("Good and bad properties of the Kelly criterion"): Kelly maximises long-run growth, but its bets "may be very large"; it is extremely sensitive to errors in the mean (errors in means, variances and covariances matter roughly 20:2:1); even favourable Kelly betting can lose most of its stake in finite runs; half Kelly in their example keeps about 75% of the growth rate while raising the chance of doubling before halving from 0.67 to 0.89; "it never pays to bet more than the Kelly strategy" (opened: https://www.stat.berkeley.edu/~aldous/157/Papers/Good_Bad_Kelly.pdf). Strength: **Strong** (theory, well established). Kelly needs a calibrated edge and variance per bet; we have neither yet. Its practical lesson is *direction and caution*: if tilts are ever allowed, they must be small fractions of what any estimated edge would imply.

**Volatility scaling.** Cederburg, O'Doherty, Wang & Yan (JFE 2020), 103 equity strategies: volatility-managed portfolios "do not systematically outperform" unmanaged ones out of sample; the in-sample alphas are not implementable in real time (opened: https://ideas.repec.org:443/a/eee/jfinec/v138y2020i1p95-117.html). Strength: **Strong**. Not adopted as a sizing rule.

**How many names.** Statman (JFQA 1987): a well-diversified random portfolio needs at least 30 stocks (borrowing investor) or 40 (lending investor), not the folklore 10 (opened: https://ideas.repec.org/a/cup/jfinqa/v22y1987i03p353-363_01.html). Domian, Louton & Racine (Financial Review 2007): judged by 20-year shortfall risk, risk keeps falling beyond 100 stocks; adding names helps more than spreading across industries (opened: https://ideas.repec.org/a/bla/finrev/v42y2007i4p557-570.html). Bessembinder (JFE 2018): the best-performing 4% of listed companies explain the US market's entire net gain since 1926, which is why poorly diversified portfolios tend to lag (opened: https://econpapers.repec.org/RePEc:eee:jfinec:v:129:y:2018:i:3:p:440-457). Strength: **Strong**. These argue *against* fewer than about 15-20 names for a book with no proven edge.

Diversification arithmetic (equal weight, illustrative inputs: average stock volatility 28%, average pairwise correlation 0.25 to 0.35; residual = name-specific risk not shared with a 500-name equal-weight book):

| Holdings | Book volatility (rho 0.25 / 0.35) | Name-specific tracking error vs 500-name book (approx.) | Weight per name | A -50% day in one name costs the book |
|---|---|---|---|---|
| 10 | **16.0% / 18.0%** | **7.1-7.6%** | 10% | **-5.0%** |
| 15 | **15.3% / 17.6%** | **5.7-6.2%** | 6.7% | **-3.3%** |
| 20 | **15.0% / 17.3%** | **4.9-5.3%** | 5% | **-2.5%** |
| 25 | **14.8% / 17.2%** | **4.4-4.7%** | 4% | **-2.0%** |
| 30 | **14.7% / 17.1%** | **4.0-4.3%** | 3.3% | **-1.7%** |
| 500 | **14.0% / 16.6%** | 0 | 0.2% | **-0.1%** |

Total volatility barely moves past about 20 names; what concentration buys is *tracking error* (the chance of a large gap to the benchmark, either way). Real tracking error will be higher than this column because the composite also tilts the book toward value, quality and momentum factors.

**Breadth.** CFA Institute's curriculum frames active value added as skill (IC), portfolio structure (transfer coefficient), breadth (independent decisions per year) and aggressiveness (opened: https://www.cfainstitute.org/insights/professional-learning/refresher-readings/2025/analysis-active-portfolio-management). Constraints (long-only, caps) lower the transfer coefficient; a 20-name book uses a small fraction of the universe's breadth (repo: `research/2026-09-21-position-sizing-and-how-much.md` 3.6, citing Grinold 1989 and Clarke, de Silva & Thorley 2002).

**Caps in practice.** US funds' diversification rule (25/5/50) and UCITS (5/10/40) are caps, not targets; S&P's Select Sector indices cap single names at about 24% and constrain names above 4.8% (repo: same sizing note, 4.1-4.2). These are ceilings for funds, much looser than a 20-name equal-weight book needs.

**Active share.** Cremers & Petajisto (RFS 2009): funds with the highest active share beat their benchmarks before and after expenses (opened: https://ideas.repec.org/a/oup/rfinst/v22y2009i9p3329-3365.html). Strength: **Moderate** (later work disputes how much of it survives benchmark choice; not verified here). A 20-name book against a 500-name equal-weight benchmark has active share of about **96%** by construction, so active share says nothing about skill here; it is only worth reporting *between* the agent book and the quant shadow book (overlap), where it measures how much the qualitative layer actually changes.

### 1.5 Rebalancing, turnover and costs

**Frequency.** Vanguard (Jaconetti, Kinniry & Zilbering 2010), 60/40 portfolio 1926-2009: monthly, quarterly and annual rebalancing gave nearly identical return (8.5-8.6%) and volatility (11.9-12.2%) while rebalancing events fell from 1,008 to 83; adding a 5% threshold cut events further with little change; "there is no universally optimal rebalancing strategy" (opened: https://indexacapital.com/bundles/unaiadvisor/docs/papers/2010-Vanguard-Best-practices-for-portfolio-rebalancing.pdf?v=241). Strength: **Strong** for asset-allocation drift; for a stock book the Plyakha result (monthly rebalancing earns the equal-weight reversal premium) cuts the other way. Resolution: rebalance weights monthly but only outside a no-trade zone.

**Overtrading.** Barber & Odean (J. Finance 2000), 60,000+ households 1991-1996: average household turned over more than 80% a year and earned 15.3% net versus 17.1% for the market; the 20% who traded most earned 10.0% (opened: https://faculty.haas.berkeley.edu/odean/papers/returns/returns.html). Strength: **Strong**.

**Attention-driven buying, on the very platform the owner named.** Barber, Huang, Odean & Schwarz (J. Finance 77(6), 2022): the stocks Robinhood users buy most each day earn an average 20-day abnormal return of -4.7%; outages that cut trading show the buying is attention-driven (opened: https://econpapers.repec.org/RePEc:bla:jfinan:v:77:y:2022:i:6:p:3141-3190). Strength: **Strong**. Implication: the agent must not chase names that are "in the news"; v5 already keeps news out of the score (invariant I9), and the agent should keep it out of decisions too.

**Costs for large caps are small, but not zero.** Retail marketable orders in S&P 500 stocks paid an average effective spread of about 4.62 bp at wholesalers (5.22 bp on exchanges), from SEC Rule 605 data (Dyhrberg, Shkilko & Werner 2023, opened: https://conference.nber.org/conf_papers/f187847/f187847.pdf); one-way cost is about half the effective spread. Institutional market impact averaged "just under 9 basis points" in $1.7 trillion of real trades (Frazzini, Israel & Moskowitz; opened: https://papers.ssrn.com/abstract=3229719 and https://alphaarchitect.com/2018/08/14/the-best-research-paper-ever-written-on-trading-costs/). Strength: **Strong**. A paper book of a few thousand dollars has no impact; a conservative 10 bp one-way (already the repo blueprint's assumption) covers spread, fill timing and slippage with room to spare, and errs toward penalising turnover.

**Taxes.** A loss sale followed by buying a substantially identical security within 30 days before or after is a wash sale (opened: https://www.investor.gov/introduction-investing/investing-basics/glossary/wash-sales). Gains on positions held one year or less are short-term (taxed as ordinary income in the US); the one-year line is standard (I did not open the IRS page; **not verified here**, but uncontroversial). Even on paper, a tax shadow makes turnover's real cost visible.

### 1.6 Benchmarks and honest comparison

**What makes a valid benchmark.** GIPS guidance: appropriate to the strategy, specified in advance, relevant, measurable, unambiguous, representative of current investment options, accountable, investable, complete; custom benchmarks must be labelled and their construction disclosed; benchmark changes must be dated and disclosed, and changes made "mainly to lower the benchmark return" violate the standard's spirit (opened: https://www.gipsstandards.org/wp-content/uploads/2023/08/benchmarks_for_firms_2021.pdf). Strength: **Strong** (industry standard).

**How long a record must be.** Bailey & Lopez de Prado's probabilistic Sharpe ratio gives the track-record length needed to reject "skill below a threshold", and it lengthens with negative skew and fat tails (opened: https://ideas.repec.org/a/rsk/journ4/2223785.html). Simple arithmetic shows the problem: with active risk of 6% a year, a true 2%/yr edge (information ratio 0.33) needs about **36 years** to reach t = 2; at 4% active risk and a 2% edge, about **16 years**. A paper book cannot prove skill by its returns within any horizon the owner cares about. It can (a) rule out large damage, and (b) accumulate *decision-level* evidence (hundreds of buys, sells and probability calls), which arrives much faster.

**Decision-level counterfactuals.** Akepanidtaworn et al.'s method (each sell versus selling a random other holding that day; each buy versus a random alternative) is the right unit for grading an agent, because it compares like with like and multiplies the number of observations.

**Factor tilts.** Ken French's library publishes daily Fama/French 5 factors (2x3) and daily momentum (opened: https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html). A regression of book returns on those factors separates "the agent tilted toward quality and momentum" from "the agent picked well within those tilts". Harvey et al. found factors explain about three quarters of equity hedge funds' variance, so this matters.

### 1.7 What retail-scale concentrated investors (and language-model traders) get wrong

| Error | Evidence | Strength |
|---|---|---|
| Trading too much | Barber & Odean 2000 (above) | Strong |
| Holding too few, correlated names, naively | Goetzmann & Kumar: most of 40,000+ accounts under-diversified; investors ignore correlations; young active investors most concentrated (opened: https://www.nber.org/papers/w8686) | Strong |
| Buying what grabs attention | Barber et al. 2022, -4.7% 20-day (above) | Strong |
| Selling winners, keeping losers | Odean 1998 (above) | Strong |
| Selling on price extremes | Akepanidtaworn et al. 2023 (above) | Strong |
| Missing the few big winners | Bessembinder 2018 (above) | Strong |
| Mistaking a short record for skill | Bailey & Lopez de Prado (above) | Strong |
| Rewriting the thesis after the fact | Hindsight bias; decision journals (Farnam Street, above) | Moderate |
| Inside-view optimism | Base Rate Book (above) | Moderate |
| Stated confidence too high (model) | Xiong et al. 2024 (above) | Moderate |
| Name knowledge distorting the read (model) | Glasserman & Lin 2023 (above) | Moderate |
| Language-model live trading | In a widely reported Oct 18 - Nov 3, 2025 live contest, six general-purpose language models each got $10,000 to trade leveraged crypto; four of six ended down about 42-59% (opened: https://forklog.com/en/four-out-of-six-ai-models-suffer-losses-in-trading-tournament/amp; trade counts and leverage not reported) | Weak (anecdote; different asset class and leverage), but a direct warning about unconstrained agent trading |

---

## Part 2. Design principles the rulebook follows

1. **Code decides; the model explains.** Eligibility, ranks, bands, sizes, costs, trigger checks, fills and grading are computed in code from logged inputs. The model writes the thesis, the variant view, the pre-mortem, proposes triggers from a fixed vocabulary, and gives probabilities. It cannot evaluate its own triggers, change a number, or override a rule (Grove; Dietvorst; Akepanidtaworn).
2. **The quant rank is the spine; the qualitative layer adjusts within a bound and vetoes on hard flags only.** The agent's ranking is v5's second-opinion order (each name moved at most 5 places from its quant rank). A qualitative read can never put a name into the book that the quant rank does not already place near the top.
3. **No price-based selling.** No stop-loss, no trailing stop, no profit target. Large moves trigger a *review that must cite new information*; without new information the default is hold.
4. **Attention is scheduled, not drawn by price.** Every holding is re-underwritten at each new filing (when v5 resolves its falsifiers) and on a rotation, so the review set is never "the biggest movers".
5. **Nothing the agent sees at decision time includes cost basis or P&L since entry.** Those exist in the report, never in the decision prompt (Odean).
6. **Low turnover by construction**: monthly trading review, rank bands, confirmation, minimum holding period, re-entry cooldown, a monthly name-change budget.
7. **Every decision is logged before its outcome, append-only, with its inputs' hashes**, and graded later against fixed benchmarks and counterfactuals.
8. **Stand still on bad inputs.** If the screener's run-health gates fail (rank continuity, coverage, price freshness, which the repo already enforces for its rule-based book), or the qualitative read is missing or stale, the agent logs "no action: inputs not trusted" and changes nothing.
9. **Isolation from other systems.** The agent reads published screener outputs and v5's `latest.json`; it writes only its own folder. Nothing it produces reaches the composite, the published rank, `signals.json`, `config.yaml` or the separate rule-based book's repo (mirroring v5 invariant I1).

---

## Part 3. The rulebook (defaults, each with its reason)

Numbers are defaults; items marked **(owner)** are in Part 5. "Meshed rank" = the name's position in v5's second-opinion order of the quant top 25 (moves capped at 5 places); for names outside the quant top 25 meshed rank = quant rank (see dependency D1 in Part 6). "Review day" = the first published run of each calendar month **(owner: cadence)**.

### A. Cadence and timing

| Rule | Default | Reason |
|---|---|---|
| A1 Nightly run | After the screener's data run and v5's evening read have published. Monitoring, trigger checks, log entry every night. | Owner asked for a nightly log; monitoring is cheap, trading is not. |
| A2 Trading days | Entries, band exits, replacements and weight rebalancing only on the monthly review day. Hard-trigger exits (rule D2) may execute on any night. | Strict nightly action implies ~122-141% monthly one-sided turnover vs 24-28% monthly (repo measurement); Novy-Marx & Velikov's ~50% survival line. Monthly also keeps Plyakha's equal-weight rebalancing benefit. |
| A3 Fill price | Decision logged at night with data as of the prior close; paper fill at the **next session's close** plus costs (E1). Total-return (dividend-adjusted) prices for valuation. | No look-ahead; a decision cannot trade at the close it was computed from. |
| A4 Input gates | No action if the screener's run-health checks fail, the payload is older than 36 hours, or v5's `latest.json` is incomplete/older than 36 hours. Log the reason. | The repo already gates its rule-based book this way; acting on a broken run is the most avoidable loss. |
| A5 Methodology changes | When the screener's methodology version changes, log a regime break; report performance split by version. | Comparisons across a methodology change are not like for like (GIPS change disclosure spirit). |

### B. Watch list and entry (when a watch-list name becomes a buy)

| Rule | Default | Reason |
|---|---|---|
| B1 Watch list | Quant top 40 plus every current holding plus names sold in the last 90 days. Each gets a watch record (schema 4.3) with its buy conditions. | Wide enough to cover the hold band and recent exits; small enough to read nightly. |
| B2 Entry band | Meshed rank <= **20** on the review day. **(owner, provisional until the repo's band procedure reports)** | Entry tighter than the hold band (hysteresis). 20 = target holdings, so the book draws from the names both layers like most. |
| B3 Confirmation | In the entry band on the review day **and** on at least 3 of the previous 5 published runs. | Of names crossing a strict top-25 boundary, 31-47% are back across it at the next review (repo); persistence filters rank noise. This is confirmation, not anticipation. |
| B4 No anticipation | A qualitative read can never trigger a buy for a name outside the entry band, however positive. | Mechanical >= judgment (Grove); the bounded-modification design (Dietvorst; v5's 5-place cap). |
| B5 Qualitative read required | Entry needs a v5 read in state `read` (reads shown under v5's "Early read" label count unless the owner says otherwise, C7) whose filing vintage is the latest 10-K/10-Q (`newer_filing_since_read` is null). Otherwise the name waits on the watch list ("awaiting a current read"). If v5 has produced no complete file for 3 nights running, the agent logs "qualitative layer unavailable" and holds entries rather than silently going quant-only. | The agent's purpose is to mesh both layers; entering on a stale read would credit the qualitative layer for a read of an old filing. |
| B6 Hard-flag veto | No entry if v5 shows any of: restatement, going concern, material weakness, late filing; or the screener's value-trap or growth-trap flag is set. | Objective, rare, and costly when missed; the trap flags already exclude names from the screener's own portfolio rule (config `flag_only: false`). |
| B7 Tie-break when more names qualify than slots | Lower meshed rank; then higher quant composite; then fewer names already held in that sector; then ticker order. | Deterministic, reproducible, quant-first. |
| B8 Earnings dates | No blackout. Log the next earnings date and whether it is confirmed or estimated (`isEarningsDateEstimate`, already in the context payload). | Announcement premium (Frazzini & Lamont); a blackout is a timing rule with no support. Rule B5 already delays entries until the new filing is read when a filing has landed. |
| B9 Re-entry cooldown | A name sold cannot be re-bought for 30 calendar days (and 90 days if sold on a thesis-broken trigger, unless a new filing has been read since). | Repo: strict-rule sells round-trip 71% of the time; 30 days also mirrors the wash-sale window for tax realism. |
| B10 Name-change budget | At most **4** new names per monthly review (20% of a 20-name book). | Keeps one-sided monthly turnover well under ~50%. |
| B11 Initial build | At the first review day, buy all qualifying names up to the target count, equal weight. Unfilled slots go to the idle sleeve (C6). | Phasing in over months adds a timing rule that complicates comparison with benchmarks started the same day. |

### C. Sizing and risk

| Rule | Default | Reason |
|---|---|---|
| C1 Target holdings | **20** names **(owner: 15-25)**. | Total volatility is flat past ~20; tracking error and single-name damage fall steadily (Part 1.4 table); Statman/Domian argue against fewer; with no proven edge, concentration only adds noise. |
| C2 Weight at entry | Equal: 1/20 = **5%** each. | DeMiguel et al.: nothing optimised reliably beats 1/N; the repo already chose equal for the same reason. |
| C3 Conviction tilts | **Off.** May be switched on only after rule G5's evidence gate; then at most +/-25% of target weight (3.75%-6.25% at 20 names), never driven by a stated probability alone. | Cohen-Polk-Silli shows conviction helps *skilled* managers; Kelly needs calibrated edges, is hypersensitive to mean errors, and over-betting is dominated; model confidence is overconfident by default. A +/-25% band is far below any Kelly fraction an estimated edge would imply. |
| C4 Single-name cap | Trim to target if a position exceeds **1.5x target (7.5%)** at a monthly review; trim immediately (next close) if it exceeds **10%** on any night. | No-trade zone around equal weight (Vanguard: thresholds cut events at little cost); the 10% line bounds single-name damage at -5% of the book on a -50% day. |
| C5 Sector cap | At most **5 names (25%)** in one GICS sector. A candidate that would breach it is skipped for the next eligible name. | The composite scores within sectors, so the top 20 can bunch; 25% matches the screener's own cap proportionally (8 of 25) and keeps one sector shock bounded. Report sector weights vs the benchmark nightly. |
| C6 Idle slots / cash | Any unfilled slot is held in the equal-weight S&P 500 benchmark proxy (RSP) in the paper ledger; cash from dividends and sales is swept there at the next review. No discretionary cash raising. | Keeps the book fully exposed so its gap to the benchmark measures *selection*, not market timing; holding cash in a rising market is a bet the agent has no evidence for. |
| C7 Volatility weighting | Off. Log each name's trailing volatility and contribution to risk. | Cederburg et al.: no reliable out-of-sample gain. |
| C8 Book drawdown | No automatic de-risking. If the book is down **20%** from its peak, or trails the benchmark by **10 points** over trailing 12 months, the agent writes a "process review" entry and flags it at the top of the log for the owner. **(owner: thresholds)** | Kaminski & Lo; the repo's own stop test made drawdowns worse. A drawdown is a prompt to check the process, not a signal. |
| C9 Factor tilt check | Monthly: regress the book's and the shadow book's daily excess returns on Fama/French 5 factors + momentum; log loadings, R-squared and residual alpha. Flag if the qualitative layer mainly changes factor loadings. | Separates tilt from selection (Harvey et al.; Ken French data). |

### D. Sell, trim and hold discipline

| Rule | Default | Reason |
|---|---|---|
| D1 Band exit | At a monthly review, sell a holding whose meshed rank is **> 35** **(owner, provisional)** on the review day and on at least 3 of the previous 5 runs. | Hold band 1.75x the entry band, inside practice's 1.5x-3x range; the repo forbids copying MSCI's 2x and will choose the narrowest band that halves wasted trades once >= 8 monthly windows exist. Confirmation mirrors B3. |
| D2 Hard thesis-broken exit (any night) | Sell at next close if: a hard flag from B6 appears (restatement, going concern, material weakness, late filing); the name leaves the S&P 500; or **two or more** of the position's *key-driver* triggers resolve "failed" at the same filing. | Objective, information-based, sell at a moment of attention (filings: Akepanidtaworn +150 bp). Two failures, not one, because single metrics are noisy quarter to quarter. |
| D3 Soft thesis trigger | One key-driver trigger failing, or the v5 read turning strongly negative (moved down 4-5 places with at least 3 dimensions agreed), opens a **re-underwrite**: the agent must write the thesis as if buying today. Keep only if the name would pass B2-B6 today; otherwise sell at the next monthly review. | "Would I buy it today?" is the Duke expected-value test in mechanical form; it removes the cost-basis anchor. |
| D4 Time stop | At the thesis horizon (default **12 months**) or after **4 filings**, whichever comes first: re-underwrite as in D3. A holding is not kept by default. | Duke's "state and date"; the composite is dominated by slow value/quality signals, so 12 months fits the signal and avoids short-term capital-gains churn. |
| D5 Price moves | No stop-loss, no trailing stop, no profit target. A move beyond **3 standard deviations** of the name's 60-day daily returns relative to its sector opens an *information check*: the log must name the new information (filing, 8-K, official record) or state "no new information found; hold". A price move alone never sells. | Kaminski & Lo; Lo & Remorov; the repo's stop test; Akepanidtaworn's warning that selling on extremes is the costly heuristic. |
| D6 Attention rotation | Each night re-underwrite **1/20th** of holdings in a fixed rotation (every holding once a month), plus any holding with a new filing. | Spreads attention evenly instead of toward extremes; ties reviews to information arrival. |
| D7 Minimum holding period | 20 trading days, except D2 hard exits. | Short-term reversal and rank noise; prevents round trips inside a month. |
| D8 Add | No discretionary adds and no averaging down. A holding is topped back to target only at a monthly review if below **0.6x target (3%)** and it currently passes B2-B6. | Adds driven by a falling price are the mirror of the disposition error; rebalancing within a band keeps the equal-weight benefit (Plyakha) without churn. |
| D9 Trim | Only by C4 (cap) or D10 (replacement). No profit-taking trims. | Disposition effect (Odean): winners sold beat losers held. |
| D10 Replacement | When the book is full and a confirmed candidate qualifies, it may replace the holding with the worst meshed rank only if that holding's meshed rank is > 25 and the candidate's is at least 10 places better. Counts against B10. | "Significantly better risk-reward" (practitioner) made concrete; prevents swapping near-equals. |

### E. Costs, taxes and realism

| Rule | Default | Reason |
|---|---|---|
| E1 Trading cost | **10 bp one way** on every paper trade, on the agent book and every benchmark book that trades (not on buy-and-hold benchmarks). **(owner)** | About 4x the half-spread retail S&P 500 orders pay (4.62 bp effective spread); covers timing and slippage; errs toward penalising turnover. |
| E2 Fractional shares | Allowed in the paper ledger so equal weights are exact at any starting capital. | Keeps the record about selection, not share rounding. |
| E3 Tax shadow | Report an after-tax NAV beside the pre-tax NAV, using short-term and long-term rates the owner sets and the wash-sale rule; no rule optimises for tax unless the owner says the real account would be taxable. **(owner)** | Makes turnover's real cost visible; the owner's real account type is unknown. |
| E4 Turnover report | Nightly: month-to-date and trailing-12-month one-sided turnover, names added and removed, and costs paid. Flag above 30% in a month. | Novy-Marx & Velikov's ~50%; the repo's open finding F11 notes no turnover report existed for the published top 25. |

### F. Benchmarks and isolating the qualitative layer

All books start the same day with the same paper capital and are valued with total-return prices.

| Book | What it is | Question it answers |
|---|---|---|
| F1 Equal-weight S&P 500 (RSP), **primary** | Buy and hold the equal-weight ETF. | Did the agent beat the investable version of its own universe and weighting? (The repo's rule-based book "lagged an equal-weighted S&P 500 in every period".) |
| F2 S&P 500 cap-weighted (SPY) | Buy and hold. | Did it beat the default alternative the owner could hold for almost nothing? |
| F3 **Quant-only shadow book** | Identical rules A-E, but meshed rank replaced by quant rank, no v5 read required (B5 off), hard-flag veto limited to the screener's own trap flags. Same costs. | **The qualitative layer's contribution** = agent book minus this book. The single most important comparison. |
| F4 Mechanical top-20 | Strict quant top 20, equal weight, rebuilt every review day, no bands, same costs. | Did the process rules (bands, confirmation, cooldowns) help or hurt relative to the naive rule? |
| F5 Decision-level counterfactuals | For each paper buy: a random eligible name not bought that day. For each sell: a random holding not sold that day. Seeded and logged at decision time. | Akepanidtaworn-style skill test with many more observations than monthly returns give. |

Reporting rules: benchmarks fixed in advance and never changed retroactively (GIPS); the difference series F-agent minus F3 is reported with its t-statistic on non-overlapping months and with the years needed for significance at the observed tracking error; overlap (share of names in common) between the agent and F3 is reported monthly, and if it stays above 90% the log says plainly that the qualitative layer is barely changing the book.

### G. Self-grading and how the agent "improves"

| Rule | Default | Reason |
|---|---|---|
| G1 Append-only log | Every night's entry is written once and never edited. Corrections are new entries that reference the old. Inputs are referenced by file hash. | Hindsight bias; honest grading. |
| G2 Probabilities | Each buy, sell, hold-after-review and watch-list decision carries numeric probabilities to the nearest 0.05 for: P(beats RSP over the thesis horizon), and P(each key-driver milestone is met by its date). | Granularity improves accuracy (Friedman et al.); numbers can be scored. |
| G3 Scoring | Code scores every resolved probability (Brier score, calibration by bucket) against a naive forecaster that always says the base rate (share of past top-20 names that beat RSP over 12 months, from the repo's research engine, or 0.5 until that is computed). Decisions are scored against F5 counterfactuals at 21, 63, 126 and 252 trading days. | Separates forecast skill from luck; the naive forecaster is the bar to clear. |
| G4 Resulting check | Each graded decision is classed good/bad process x good/bad outcome (process = rules followed and thesis fields complete with checkable triggers). | Duke's point: judge decisions by process, not outcome alone. |
| G5 Evidence gate for any new discretion | Conviction tilts (C3) or any loosened rule may be proposed only after >= 100 resolved probability calls with a Brier score better than the naive forecaster by a margin whose 95% interval excludes zero, **and** >= 12 months of F5 decision grading with buys beating counterfactuals. | Short records mislead (Bailey & Lopez de Prado); requires the evidence the repo's own engine demands of factor changes. |
| G6 Calibration correction | After >= 50 resolved calls, code fits a simple recalibration (e.g. stated probability mapped to observed frequency by bucket) and logs both raw and recalibrated probabilities. | Model confidence is overconfident by default (Xiong et al.). |
| G7 Rule changes | The agent may *propose* a rule change in a monthly process review, with a pre-registered prediction and the evidence. A change needs the owner's yes, bumps `rulebook_version`, applies only going forward, and is tested on data not used to propose it. At most one change per quarter; no parameter sweeps. | The repo's own rules forbid tuning to a backtest and registering variants of near-misses; GIPS change disclosure. |
| G8 Following the screener's improvements | When the screener's methodology or v5's prompts change version, the agent records it; grading is reported per version. The agent improves "as the screener improves" because its inputs change, not because it re-fits itself. | Keeps the record interpretable. |

---

## Part 4. Schemas (JSON-like; every trigger is machine-checkable)

### 4.1 Position thesis record (written once at entry; amendments are new versions)

```json
{
  "schema": "thesis/1",
  "thesis_id": "AAA-2027-01-04-01",
  "ticker": "AAA",
  "rulebook_version": "1.0",
  "opened_at_run": "2027-01-04",
  "inputs": {
    "screener_payload_sha256": "...", "second_opinion_latest_sha256": "...",
    "methodology_version": "...", "second_opinion_prompt_version": "..."
  },
  "entry_basis": {
    "quant_rank": 9, "quant_composite": 71.4, "meshed_rank": 6, "places_moved": 3,
    "runs_in_band_last_5": 5, "sector": "Industrials", "sector_names_held_before": 2,
    "v5_read": {"vintage": "...", "state": "read", "early": false, "newer_filing_since_read": null,
                "hard_flags": [], "dims_agreed": 4},
    "trap_flags": {"value": false, "growth": false},
    "next_earnings": {"date": "2027-01-28", "estimated": false}
  },
  "variant_view": {
    "consensus_view": "<= 300 chars: what the price appears to assume",
    "our_view": "<= 300 chars: where we differ",
    "edge_source": "behavioral | analytical | informational | technical",
    "who_is_on_the_other_side": "<= 200 chars",
    "what_closes_the_gap": "<= 200 chars: the mechanism and roughly when"
  },
  "base_rate": {
    "reference_class": "S&P 500 Industrials, sales > $10bn",
    "metric": "3-year revenue CAGR", "base_rate_median": "<number from a cited source or the repo engine>",
    "thesis_requires": "<number>", "source": "<file or URL>"
  },
  "key_drivers": [
    {
      "driver_id": "K1",
      "claim": "<= 200 chars",
      "evidence_point_ids": ["v5:bull:P1"],
      "trigger": {
        "trigger_id": "T-K1",
        "kind": "metric",
        "metric": "operating_margin",
        "source": "sec_filing_computed",
        "comparator": "below",
        "threshold": 18.0,
        "unit": "percent",
        "evaluate_at": "next_10Q",
        "deadline": "2027-05-15",
        "on_fail": "count_key_driver_failure",
        "checkable": true
      },
      "p_milestone_met": 0.70
    }
  ],
  "pre_mortem": [
    {"reason": "<= 200 chars", "mapped_trigger_id": "T-K2"},
    {"reason": "<= 200 chars", "mapped_trigger_id": null, "not_checkable_because": "<= 120 chars"}
  ],
  "catalysts": [
    {"what": "Q4 earnings and 10-K", "date": "2027-01-28", "scheduled": true, "estimated_date": false}
  ],
  "horizon": {"months": 12, "max_filings": 4, "time_stop_date": "2028-01-04"},
  "probabilities": {
    "p_beats_rsp_over_horizon": 0.55,
    "p_beats_quant_shadow_over_horizon": 0.50,
    "stated_raw": true
  },
  "kill_criteria_summary": "<= 300 chars, generated by code from the triggers, not free text",
  "data_gaps": ["<= 120 chars each"],
  "sizing": {"target_weight": 0.05, "tilt": 0.0, "reason": "equal weight (C2); tilts off (C3)"},
  "status": "open",
  "amends": null
}
```

Validation done by code before the record is accepted: every number in `claim`, `our_view` and `base_rate` passes v5's number check against the cited text or computed facts; every trigger's `metric` is in the allowed vocabulary (the same one v5's structured falsifiers use, so the same resolver runs); `threshold` and `deadline` are present; at least **2** and at most **4** key drivers, each with a checkable trigger; at least 2 of 3 pre-mortem items mapped to a trigger; probabilities in 0.05 steps within [0.05, 0.95]. A record that fails validation blocks the paper buy ("thesis incomplete"), it does not get waved through.

### 4.2 Trigger vocabulary (what code can evaluate)

```json
{
  "kinds": {
    "rank":      {"fields": ["series: quant_rank|meshed_rank", "comparator", "threshold", "runs_required", "of_last_runs"],
                  "evaluated": "every published run"},
    "metric":    {"fields": ["metric (v5 falsifier vocabulary)", "comparator", "threshold", "unit", "evaluate_at: next_10Q|next_10K|date", "deadline"],
                  "evaluated": "when v5 resolves falsifiers for a new filing"},
    "flag":      {"fields": ["flag: restatement|going_concern|material_weakness|late_filing|value_trap|growth_trap"],
                  "evaluated": "every run"},
    "qual":      {"fields": ["places_moved comparator threshold", "min_dims_agreed"],
                  "evaluated": "when a new v5 vintage is read"},
    "event":     {"fields": ["event: index_removal|merger_announced|ticker_change"],
                  "evaluated": "every run"},
    "time":      {"fields": ["date", "or_filings_count"], "evaluated": "every run"},
    "price_info":{"fields": ["sigma_threshold: 3", "window_days: 60", "relative_to: sector"],
                  "evaluated": "every run", "action_allowed": "information_check_only"}
  },
  "actions": ["log_only", "information_check", "re_underwrite", "sell_next_review", "sell_next_close",
              "trim_to_target", "add_to_target", "buy_next_review", "count_key_driver_failure"],
  "rules": [
    "price_info may never map to a sell or trim action",
    "a trigger is immutable once its thesis is accepted; changes create a new thesis version with a reason",
    "each trigger resolves to exactly one of: pending | passed | failed | not_checkable | expired"
  ]
}
```

### 4.3 Watch-list record (what would make it a buy)

```json
{
  "schema": "watch/1",
  "ticker": "BBB",
  "added_at_run": "2027-01-04",
  "why_watched": "quant_top_40 | recent_sale | holding",
  "buy_if_all": [
    {"kind": "rank", "series": "meshed_rank", "comparator": "at_or_below", "threshold": 20, "runs_required": 3, "of_last_runs": 5},
    {"kind": "qual_read_current", "required": true},
    {"kind": "no_flags", "flags": ["restatement", "going_concern", "material_weakness", "late_filing", "value_trap", "growth_trap"]},
    {"kind": "not_in_cooldown"},
    {"kind": "sector_cap_ok", "max_names": 5},
    {"kind": "slot_or_replacement", "replace_if_worst_meshed_above": 25, "min_places_better": 10},
    {"kind": "review_day"}
  ],
  "current_state": {"meshed_rank": 23, "runs_in_band_last_5": 1, "blocking": ["rank", "review_day"]},
  "distance_to_buy": "needs meshed rank <= 20 on 3 of 5 runs; now 23 (1 of 5)",
  "notes": "<= 200 chars, model-written, number-checked"
}
```

### 4.4 Nightly decision-log entry

```json
{
  "schema": "log/1",
  "run_date": "2027-01-05",
  "rulebook_version": "1.0",
  "inputs": {"screener_payload_sha256": "...", "health": "pass", "second_opinion_status": "complete", "age_hours": 7},
  "market_state": {"momentum_panic": false},
  "review_day": false,
  "decisions": [
    {"ticker": "AAA", "action": "hold", "rule": "D6 rotation", "summary": "<= 240 chars",
     "triggers_checked": [{"trigger_id": "T-K1", "status": "pending"}],
     "probabilities": {"p_beats_rsp_over_horizon": 0.55}, "counterfactual_seed": null},
    {"ticker": "CCC", "action": "sell_next_close", "rule": "D2 hard flag: material_weakness",
     "summary": "...", "counterfactual": {"seed": 12345, "random_hold_not_sold": "DDD"}}
  ],
  "no_action_reasons": [],
  "watch_list_changes": [],
  "book": {"nav": 10234.10, "nav_after_tax_shadow": 10190.55, "holdings": 20, "idle_sleeve_weight": 0.0,
           "sector_weights": {"...": 0.0}, "turnover_mtd": 0.05, "costs_mtd": 1.02},
  "benchmarks": {"rsp": 10198.40, "spy": 10211.00, "quant_shadow": 10220.30, "mechanical_top20": 10175.90},
  "overlap_with_quant_shadow": 0.85,
  "flags_for_owner": [],
  "proposals": []
}
```

Note: `book.nav` and per-position P&L appear in the report section only; they are excluded from the inputs the model sees when it writes decisions (principle 5).

---

## Part 5. Choices only the owner should make (with defaults)

| # | Choice | Default | Why this default |
|---|---|---|---|
| C1 | Number of holdings | 20 (range 15-25) | Single-name and tracking risk fall steadily; total risk flat past ~20; no proven edge to concentrate on. |
| C2 | Paper starting capital | $10,000 notional, fractional shares | Mirrors the "test money" scale the owner mentioned; results are reported in percent, so the figure only affects readability. |
| C3 | Risk tolerance: drawdown and relative-gap flags | Flag at -20% from peak or -10 points vs RSP over 12 months; review only, no de-risking | The flags prompt a process review; selling on drawdowns has no support. |
| C4 | Review cadence | Monthly (alternative: quarterly, as the screener's config states) | Monthly keeps the equal-weight rebalancing benefit with ~a quarter of daily turnover. |
| C5 | Role of the qualitative layer | Bounded adjustment (v5 order, max 5 places) + hard-flag veto + current-read requirement | Alternatives: "agreement required" (quant band and positive read), or quant-only with the read as notes. Default fits the evidence and v5's design. |
| C6 | Rank bands | Provisional entry <= 20, hold <= 35 meshed rank; switch to the repo's pre-registered band procedure when it reports (~2027-04) | The repo deliberately has not committed a band width yet. |
| C7 | Whether "early" v5 reads count for entry | Yes, if the read is current | v5 shows reads under an "Early read" label; excluding them would leave the book idle at launch. |
| C8 | Earnings handling | No blackout; filings drive reviews | Announcement premium; no evidence for blackouts. |
| C9 | Idle slots | Held in RSP | Avoids a market-timing bet. Alternative: T-bills (makes the book's gap partly a cash bet). |
| C10 | Trading cost assumption | 10 bp one way | Conservative vs measured S&P 500 retail costs. |
| C11 | Tax shadow | Report both pre-tax and after-tax; rates set by owner; account type taxable unless the owner says otherwise | Turnover's tax cost is real in a taxable account and zero in a retirement account. |
| C12 | Conviction tilts | Off until the G5 evidence gate | Kelly and calibration evidence. |
| C13 | Who sees the log | Private to the owner | Anything shown on the public site would fall under the repo's wording rules (no advice words, no "portfolio" for the top 25). |
| C14 | Reading budget | v5 reads top 25 plus current holdings (dependency D1) | Costs subscription usage; without it, held names that slip below 25 lose their qualitative monitor. |
| C15 | Start date | First monthly review after the agent passes its test milestone | Benchmarks and rules fixed (pre-registered) before day one. |

---

## Part 6. Dependencies, open items and limits of this note

- **D1. v5 reads only the quant top 25.** Held names that drift to ranks 26-35 (inside the hold band) would keep only a frozen read, and their falsifiers would not be re-resolved by a fresh read. v6 needs either the reading set extended to "top 25 plus paper holdings" (more usage) or the falsifier resolver run on frozen triggers at each new filing (code only, no model call). The second is cheaper and is what D2/D3 actually need.
- **D2. Meshed rank outside the top 25** is defined as quant rank, so the hold band is effectively quant-only below 25. That is acceptable (exits there are band exits) but should be stated in the log.
- **D3. Base rates.** The `base_rate` field needs a source. The repo's research engine (176 months, point-in-time) can produce "share of top-20 names that beat RSP over 12 months" and growth base rates by size bucket; until it does, the field cites the Base Rate Book's published tables and says so.
- **D4. The separate rule-based book.** A separate repo already runs a mechanical book from the screener's rankings. The agent must neither read nor write it (mirroring v5's I1); F3/F4 are computed inside the agent's own folder so the comparison is like-for-like on costs and fills.
- **D5. Power.** Part 1.6 arithmetic: portfolio-level proof of an edge would take decades. The F5 decision-level counterfactuals and G3 probability scores are the realistic evidence within 1-2 years, and even they will be noisy; the log should say so in its monthly summary rather than celebrate a good quarter.
- **Not verified:** the Abis (2020) paper itself (only a CFA Institute summary); the IRS one-year holding-period page (not opened); RSP's expense ratio and index rebalance schedule (Invesco pages opened did not state them; the repo's sizing note says the S&P 500 Equal Weight Index resets quarterly to 0.2%, which I did not re-verify); later critiques of active share (not opened). Repo-relayed figures (S&P DJI caps, Campbell et al. 2001, Clarke et al. 2002, Han, Zhou & Zhu 2016) were read by earlier sessions, not by me.
- **What would change these defaults:** the repo's band procedure reporting a width (C6); the research engine finding a 6-12 month signal (would justify the 12-month horizon more strongly or argue for longer); G5's evidence gate being met (C3); v5's evaluation hiding the second opinion (C5 then falls back to quant-only, logged as a regime break).

---

## Sources opened in this session

- Akepanidtaworn, Di Mascio, Imas & Schmidt, *J. Finance* 2023: https://nber.org/papers/w29076
- Farnam Street, decision journals: https://fs.blog/how-to-improve-the-quality-of-our-decision-making/ and https://fs.blog/decision-journal
- Mauboussin & Callahan, "Who Is On the Other Side?": https://www.eatonvance.com/content/dam/im/assets/publication/thought-leadership/consilient-observer/article_whoisontheotherside.pdf
- CFA Institute, variant perception: https://rpc.cfainstitute.org/blogs/enterprising-investor/2015/the-five-dimensions-of-variant-perception
- Mauboussin, Callahan & Majd, *The Base Rate Book* (third-party copy): https://josephnoko.com/wp-content/uploads/2024/04/The-Base-Rate-Book-Michael-Mauboussin.pdf
- Good Judgment Project practices (secondary): https://aiimpacts.org/?p=1260
- Mellers, Tetlock et al., granularity: https://scholar.harvard.edu/sites/scholar.harvard.edu/files/rzeckhauser/files/improving_the_accuracy_of_geopolitical_risk_assessments.pdf
- Xiong et al., verbalized confidence: https://arxiv.org/abs/2306.13063
- Glasserman & Lin, look-ahead and distraction: https://arxiv.org/abs/2309.17322
- Lopez-Lira & Tang: https://arxiv.org/abs/2304.07619
- Klein, pre-mortem: https://comprobo24.github.io/assignments/performing_a_project_premortem.pdf
- Duke, kill criteria: https://coachingforleaders.com/wp-content/uploads/free/annie-duke-quit.pdf ; https://executiveeducation.wharton.upenn.edu/wp-content/uploads/2023/05/NanoTool-2023-05.pdf
- Practitioner sell reasons: https://insights.latticework.com/the-art-of-the-sale-201903/
- Grove et al. 2000: https://experts.umn.edu/en/publications/clinical-versus-mechanical-prediction-a-meta-analysis/
- Blattberg & Hoch 1990: https://ideas.repec.org/a/inm/ormnsc/v36y1990i8p887-899.html
- Dietvorst, Simmons & Massey 2018: https://ideas.repec.org/a/inm/ormnsc/v64y2018i3p1155-1170.html
- Harvey, Rattray, Sinclair & van Hemert 2017: https://people.duke.edu/~charvey/Research/Published_Papers/P130_Man_vs_machine.pdf
- CFA Institute, quantamental: https://blogs.cfainstitute.org/blog/2022/03/01/bridging-the-fundamental-quant-divide
- Odean 1998: https://faculty.haas.berkeley.edu/odean/papers/disposition/disposition.html
- Barber & Odean 2000: https://faculty.haas.berkeley.edu/odean/papers/returns/returns.html
- Barber, Huang, Odean & Schwarz 2022: https://econpapers.repec.org/RePEc:bla:jfinan:v:77:y:2022:i:6:p:3141-3190
- Goetzmann & Kumar: https://www.nber.org/papers/w8686
- Novy-Marx & Velikov 2016: https://www.nber.org/papers/w20721
- MSCI Momentum Indexes methodology (Jul 2025): https://www.msci.com/indexes/documents/methodology/2_MSCI_Momentum_Indexes_Methodology_20250725.pdf
- Kaminski & Lo 2014: https://dspace.mit.edu/handle/1721.1/114876
- Lo & Remorov and related (secondary): https://www.cxoadvisory.com/equity-premium/stop-losses-on-stock-positions-in-depth
- Daniel & Moskowitz 2016: https://www.nber.org/papers/w20439
- Frazzini & Lamont (NBER Digest): https://www.nber.org/digest/mar08/stocks-rise-around-earnings-announcements
- Bernard & Thomas 1989 (record): https://ideas.repec.org:443/a/bla/joares/v27y1989ip1-36.html
- Katz, McCubbins & McMullin 2018 (PEAD at firm level): https://jkatz.caltech.edu/documents/28622/peads.pdf
- DeMiguel, Garlappi & Uppal 2009: https://ideas.repec.org/a/oup/rfinst/v22y2009i5p1915-1953.html
- Plyakha, Uppal & Vilkov: https://www.spglobal.com/spdji/en/documents/spiva/20120131_2011spiva_award_first_place_winner_paper.pdf
- Cohen, Polk & Silli, "Best Ideas": https://personal.lse.ac.uk/polk/research/BestIdeas.pdf
- MacLean, Thorp & Ziemba, Kelly properties: https://www.stat.berkeley.edu/~aldous/157/Papers/Good_Bad_Kelly.pdf
- Cederburg, O'Doherty, Wang & Yan 2020: https://ideas.repec.org:443/a/eee/jfinec/v138y2020i1p95-117.html
- Statman 1987: https://ideas.repec.org/a/cup/jfinqa/v22y1987i03p353-363_01.html
- Domian, Louton & Racine 2007: https://ideas.repec.org/a/bla/finrev/v42y2007i4p557-570.html
- Bessembinder 2018: https://econpapers.repec.org/RePEc:eee:jfinec:v:129:y:2018:i:3:p:440-457
- CFA Institute, active portfolio management: https://www.cfainstitute.org/insights/professional-learning/refresher-readings/2025/analysis-active-portfolio-management
- Cremers & Petajisto 2009: https://ideas.repec.org/a/oup/rfinst/v22y2009i9p3329-3365.html
- Vanguard rebalancing 2010: https://indexacapital.com/bundles/unaiadvisor/docs/papers/2010-Vanguard-Best-practices-for-portfolio-rebalancing.pdf?v=241
- Dyhrberg, Shkilko & Werner 2023, retail execution: https://conference.nber.org/conf_papers/f187847/f187847.pdf
- Frazzini, Israel & Moskowitz, trading costs: https://papers.ssrn.com/abstract=3229719 ; https://alphaarchitect.com/2018/08/14/the-best-research-paper-ever-written-on-trading-costs/
- Wash sales: https://www.investor.gov/introduction-investing/investing-basics/glossary/wash-sales
- GIPS benchmark guidance: https://www.gipsstandards.org/wp-content/uploads/2023/08/benchmarks_for_firms_2021.pdf
- Bailey & Lopez de Prado, probabilistic Sharpe ratio: https://ideas.repec.org/a/rsk/journ4/2223785.html
- Ken French data library: https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html
- Live language-model trading contest report: https://forklog.com/en/four-out-of-six-ai-models-suffer-losses-in-trading-tournament/amp

## Repo sources used (read in `/tmp/v6repo`, not modified)

- `research/2026-09-14-sell-discipline-and-hold-bands.md` (Akepanidtaworn, Odean and Barber-Odean magnitudes; Kaminski-Lo detail; MSCI/S&P DJI buffers; repo churn measurements)
- `research/2026-09-21-position-sizing-and-how-much.md` (sizing literature, caps in practice, breadth)
- `research/2026-10-22-stop-loss-on-the-bots-rule.md` (the repo's pre-registered stop-loss test)
- `research/2026-11-19-what-the-ranking-is-for.md` and `OWNER_FOCUS.md` (no measured edge; rule-based book vs equal weight)
- `METHODOLOGY_CHANGELOG.md` 2026-09-16 and 2026-11-03 (band pre-registration; turnover by cadence)
- `config.yaml` (portfolio, trap filters, review cadence), `generate_dashboard.py` (earnings-date fields), `factor_engine.py` (panic state)
- v5 spec: `/mnt/project-files/screener-qualitative/v5/START-HERE.md`, `BUILD-SPEC.md` 3.2 (per-name read, falsifier format)
