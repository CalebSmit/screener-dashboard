# How the screener works

**What the screener measures, how it scores and ranks the S&P 500, and why each choice was made.**

---

## Overview

### If you read nothing else

- **What it is.** About 500 companies in the S&P 500 each get 8 category scores – Valuation, Quality, Growth, Momentum, Risk, Revisions, Size and Investment – and one composite score from 0 to 100. The ranking sorts by the composite.
- **Every score compares a company with its own sector.** A utility is measured against other utilities and a bank against other financial companies, and about 50 is the middle of the sector. On all 8, a higher score adds more to the composite: a high Risk score means a calmer price, and a high Size score a smaller company than its sector peers.
- **The composite is points out of 100, and it is not a percentile.** A composite of 70 is 70 points, and it does not mean the stock beats 70% of the others.
- **A trap flag is a prompt to read the detail.** A value trap scores high on Valuation but is weak on at least two of Quality, Momentum and Revisions; a growth trap scores high on Growth but is weak on Quality or Revisions. A flag changes neither the score nor the rank.
- **It has not been shown to predict returns.** Rerun on 176 months of 2012-2026 history, rebuilt from the filings as they stood each month (the rebuild lacks the analyst inputs and the companies that have since left the index), the ranking did no better than chance at putting the next month's returns in order, and no alternative weighting tested beside it did better. Limitation 3 gives the numbers, and the ["Has it been tested?"](https://calebsmit.github.io/screener-dashboard/research.html) page has the whole test. Treat the ranking as a structured place to start research, never as a forecast.
- **Every number can be checked.** Open any stock on the dashboard and "The workings" rebuilds its score from the company's own figures: each metric's value, its sector percentile, the weight it carried and the points it added.

### How to use it

1. **Start with the ranking.** Its key, "What the columns mean", says which way each score runs.
2. **Open a stock.** "Why it ranks here" gives the reasons in a few sentences, and "The workings" shows the arithmetic behind each one.
3. **Read the flags and the context.** "Before you decide" shows the price trend, options, insider trades and the market backdrop beside the score. None of it enters the score.
4. **Compare and follow.** Compare puts up to four stocks side by side. My holdings keeps the names you follow, in your own browser, and shows where each ranks on every run.
5. **Read the limits** at the end of this page before leaning on any number.

### What it cannot do

- **Tell you what to own, or how much.** The dashboard ranks and explains; it shows no portfolio and no position sizes (Limitation 10).
- **Promise a return.** See the line on testing above, and Limitation 3.
- **Compare sectors with each other.** A high Valuation score means low-priced for its sector. It says nothing about whether the sector itself is low-priced.
- **See past its data.** Prices, statements and estimates come free from Yahoo Finance (Limitation 1), analysts' estimate history reaches back only 90 days (Limitation 5), and only S&P 500 companies are ranked.
- **Rely on the recent record of its factors.** Several of the published effects it leans on have earned little since 2014 (Limitation 11).

### What it measures

The 8 category scores are built from up to 31 financial metrics.

No stock is scored on all 31. Most use 27 general metrics; banks, insurers and credit companies draw on a separate set of 4 bank-specific ones in place of the general metrics that do not fit them, so a bank-like stock is scored on 24, and a financial company outside the bank set on 26 (it is never given the Beneish score). In all the screener computes 46 metrics: the 31 that carry weight (27 general and 4 bank-specific) and 15 candidates that are calculated but held at weight 0. A candidate gains weight only through a research note and a changelog entry; the improvement engine records evidence and proposes, but may not change a weight.

No single number describes a company well: a low price can reflect a declining business or high risk. Scoring valuation, quality, growth, momentum, risk, revisions, size, investment separately favours companies that are strong on several of them at once.

### In seven steps

The screener answers one question: **how does each S&P 500 company compare with its sector peers on valuation, quality, growth, momentum, risk, revisions, size, investment, taken together?**

It does this in seven steps:

1. Pull financial data for about 500 stocks from Yahoo Finance.
2. Compute up to 31 metrics across 8 categories (27 general and 4 bank-specific, by company type).
3. Rank each metric within its sector, so a bank is compared with other financial companies and a utility with other utilities.
4. Weight and combine the ranks into a 0-100 composite, with bank-specific weights for banks, insurers and other bank-like financials, and conditional Piotroski weighting.
5. Flag possible value traps (low-priced and weak on two of three checks) and growth traps (fast growth with weak quality or revisions).
6. For the model portfolio in the Excel workbook only, apply a liquidity filter (the ranking itself has none).
7. Report how stable the ranking is when the weights shift.

Every step is deterministic: the same inputs produce the same ranking, and each score traces back to them.

---

## Words this page uses

In the order the page builds them up.

- **Sector percentile** – where a company's value on one metric places it among the companies in its own sector, from 0 to 100. It is turned round for metrics where lower is better, such as a price multiple or volatility, so a higher percentile always means better on that metric. This is what *sector-relative* means here; a sector with too few values to rank is ranked across the whole index instead (Step 3).
- **Category score** – one of the 8 scores, from 0 to 100: the weighted average of the sector percentiles of that category's metrics (Step 4).
- **Composite** – the weighted sum of the 8 category scores, from 0 to 100, and the number the ranking sorts by (Step 5).
- **Points** – what one category adds to the composite: its score times its weight. A Valuation score of 60 at a 22% weight adds 13.2 points.
- **Rank** – a stock's place when the composites are sorted from highest to lowest; 1 is the highest.
- **Coverage** – the share of the metrics that carry weight in a stock's score for which it has a value. Low coverage trims the composite slightly, and very low coverage leaves a stock out of the ranking ("Data quality safeguards").
- **Trap flag** – a warning that a stock's high score on one category comes with weak scores on others that may explain it: a value trap or a growth trap ("Value-trap detection", "Growth-trap detection"). It changes neither the score nor the rank.
- **Bank-like stock** – a bank, insurer or other financial company whose liabilities, such as deposits or insurance float, are part of its business. It is scored on its own Valuation and Quality metrics ("Bank-specific scoring").
- **LTM and MRQ** – the last twelve months (the four most recent quarters added together) and the most recent quarter (the latest balance sheet).
- **Enterprise value (EV)** – the market value of the shares plus debt minus cash: roughly what the whole business would cost to buy.
- **Factor and premium** – a factor is a trait many stocks share, such as being low-priced or profitable. Its premium is the extra return that stocks with the trait earned over stocks without it in a published study.
- **Backtest** – running a method on past data as if it had been used at the time.
- **Look-ahead bias** – a backtest using information that was not yet public on the date it stands for, which can make a method look better than it could have been.
- **Survivorship bias** – a backtest that leaves out the companies that have since failed or left the index, which usually flatters it as well.
- **Rank correlation and IC** – a rank correlation runs from −1 to +1: at +1 a ranking would have put the next period's returns in exact order, and at 0 it said nothing about them. The information coefficient (IC) is that correlation between a ranking and the returns that followed it.
- **Percentage point and basis point** – a percentage point is the difference between two percentages (5% to 7% is 2 percentage points); a basis point is a hundredth of a percentage point.
- **Abbreviations** – EPS: earnings per share. P/E and P/B: price to earnings and price to book value. ROE, ROA and ROIC: return on equity, on assets and on invested capital. EBIT and EBITDA: earnings before interest and taxes, and before depreciation and amortization as well. FCF: free cash flow. NOPAT: net operating profit after tax. CAGR: compound annual growth rate. PEG: price/earnings to growth. FY1: the first fiscal year not yet reported, the year analysts' current estimates are for. GAAP: Generally Accepted Accounting Principles, the US reporting rules. SEC: the Securities and Exchange Commission, where US companies file their accounts. GICS: the Global Industry Classification Standard, the sector scheme. CAPM: the capital asset pricing model.

---

## Data sources

All data is pulled from **Yahoo Finance** via the `yfinance` Python library. For each stock, the screener fetches:

- **Financial statements** – income statement, balance sheet, and cash flow statement, quarterly and annual (the last four quarters for twelve-month figures, the latest balance sheet, and earlier periods for year-on-year and three-year comparisons)
- **Price history** – 13 months of daily closing prices and volume (calendar-based lookbacks for momentum, volatility, and liquidity)
- **Summary statistics** – market cap, enterprise value, P/E ratios, EPS estimates, analyst price targets, number of covering analysts
- **Earnings history** – last 4 quarters of actual vs. estimated EPS (for earnings surprise calculations)

The S&P 500 member list is pulled primarily from a **GitHub-hosted CSV** (`datasets/s-and-p-500-companies`), with Wikipedia as a secondary fallback and a local backup (`sp500_tickers.json`) as a last resort. The local JSON is auto-updated whenever a network source succeeds.

Data is fetched in batches of 30 tickers with 3 concurrent threads per batch and a 3.0-second inter-batch delay to manage Yahoo Finance rate limits. Failed tickers are automatically retried in a second pass with conservative settings (single-threaded, after a 30-second cooldown).

---

## The 8 factor categories

Every stock is scored in 8 categories, each measuring a different aspect of the business or its stock.

**Rerun the research.** The [Factor Lab](https://calebsmit.github.io/screener-dashboard/lab.html) reruns published studies behind these categories on public data and shows how far each rerun lands from its paper: Valuation – [earnings yield](https://calebsmit.github.io/screener-dashboard/lab.html#earnings-yield), [cash-flow yield](https://calebsmit.github.io/screener-dashboard/lab.html#cash-flow-yield), [value and momentum together](https://calebsmit.github.io/screener-dashboard/lab.html#value-and-momentum), [the five factors](https://calebsmit.github.io/screener-dashboard/lab.html#five-factors), [among large companies](https://calebsmit.github.io/screener-dashboard/lab.html#big-and-small), [in the largest fifth](https://calebsmit.github.io/screener-dashboard/lab.html#largest-fifth), [153 published factors](https://calebsmit.github.io/screener-dashboard/lab.html#replication-crisis); Quality – [profitability](https://calebsmit.github.io/screener-dashboard/lab.html#profitability), [accruals](https://calebsmit.github.io/screener-dashboard/lab.html#accruals), [the Piotroski score among high book-to-market companies](https://calebsmit.github.io/screener-dashboard/lab.html#piotroski), [the five factors](https://calebsmit.github.io/screener-dashboard/lab.html#five-factors), [among large companies](https://calebsmit.github.io/screener-dashboard/lab.html#big-and-small), [153 published factors](https://calebsmit.github.io/screener-dashboard/lab.html#replication-crisis); Momentum – [risk-managed momentum](https://calebsmit.github.io/screener-dashboard/lab.html#risk-managed-momentum), [momentum crashes](https://calebsmit.github.io/screener-dashboard/lab.html#momentum-crashes), [value and momentum together](https://calebsmit.github.io/screener-dashboard/lab.html#value-and-momentum), [among large companies](https://calebsmit.github.io/screener-dashboard/lab.html#big-and-small), [in the largest fifth](https://calebsmit.github.io/screener-dashboard/lab.html#largest-fifth), [153 published factors](https://calebsmit.github.io/screener-dashboard/lab.html#replication-crisis); Risk – [volatility](https://calebsmit.github.io/screener-dashboard/lab.html#low-volatility), [stock-specific volatility](https://calebsmit.github.io/screener-dashboard/lab.html#idiosyncratic-volatility), [market beta](https://calebsmit.github.io/screener-dashboard/lab.html#market-beta), [153 published factors](https://calebsmit.github.io/screener-dashboard/lab.html#replication-crisis); Size – [the size effect](https://calebsmit.github.io/screener-dashboard/lab.html#size-effect), [size with profitability held fixed](https://calebsmit.github.io/screener-dashboard/lab.html#size-given-profitability), [the five factors](https://calebsmit.github.io/screener-dashboard/lab.html#five-factors), [153 published factors](https://calebsmit.github.io/screener-dashboard/lab.html#replication-crisis); Investment – [asset growth](https://calebsmit.github.io/screener-dashboard/lab.html#asset-growth), [the five factors](https://calebsmit.github.io/screener-dashboard/lab.html#five-factors), [among large companies](https://calebsmit.github.io/screener-dashboard/lab.html#big-and-small), [153 published factors](https://calebsmit.github.io/screener-dashboard/lab.html#replication-crisis); Analyst Revisions – [analysts' forecast revisions](https://calebsmit.github.io/screener-dashboard/lab.html#revisions), the construction of the category's heaviest measure, across every covered stock rather than large companies; Growth – [Mohanram's growth score](https://calebsmit.github.io/screener-dashboard/lab.html#mohanram), the study this methodology cites for scoring growth companies on more than their growth rates, and [asset growth](https://calebsmit.github.io/screener-dashboard/lab.html#asset-growth), which is Investment's measure, not Growth's own, but is the one the category's revenue growth moves with and scores the other way.

### 1. Valuation (22% of final score)

**Question it answers:** *Is this stock priced attractively relative to what the business generates?*

**Generic stocks:**

| Metric | Weight | What It Measures |
|--------|--------|-----------------|
| **EV/EBITDA** | 25% | Enterprise value divided by earnings before interest, taxes, depreciation, and amortization. A capital-structure-neutral price tag. Lower = cheaper. |
| **FCF Yield** | 45% | Free cash flow (operating cash flow minus capital expenditures) divided by enterprise value. How much cash the business generates per dollar of total value. Higher = cheaper. |
| **Earnings Yield** | 20% | LTM Net Income divided by Market Cap (inverse of P/E). Uses LTM for consistency with other flow metrics. Higher = cheaper. |
| **EV/Sales** | 10% | Enterprise value divided by revenue. Useful for comparing companies with different margin profiles. Lower = cheaper. |

**Bank-like stocks** use a different weight set (see [bank-specific scoring](#bank-specific-scoring) below):

| Metric | Weight | What It Measures |
|--------|--------|-----------------|
| **Earnings Yield** | 40% | LTM Net Income divided by Market Cap (inverse of P/E). Uses LTM for consistency with other flow metrics. Higher = cheaper. |
| **Price-to-Book (P/B)** | 60% | Market value divided by common shareholders' equity at the balance-sheet date. A bank's balance sheet is mostly financial instruments carried near fair value, so book value means something here that it does not elsewhere. Lower = cheaper – but read against ROE in Quality, never on its own: a bank's ROE is its earnings yield times its P/B, so the two tables are one reading (see "A bank's Valuation and Quality scores are one reading, not two"). |

**Rationale.** Traditional P/E ratios are distorted by capital structure, one-time charges, and accounting choices. Enterprise value-based metrics strip away those distortions. FCF Yield gets the heaviest weight because cash flow is the hardest number for management to manipulate – it's cash in the door. For banks, EV-based metrics are meaningless (deposits are both liabilities and the core business), so P/B replaces them.

**How bank P/B is computed.** Market value divided by common shareholders' equity – stockholders' equity less preferred stock – taken from the same balance sheet as the rest of that company's record. Common equity is the basis MSCI's *Fundamental Data Methodology* (section 1.2.5) and S&P DJI's style indices use, because preferred stock is a senior claim the common share price does not buy. It is deliberately a company-level ratio rather than price over book value per share: a per-share ratio needs the price and the book on the same share class's unit, and until 2026-10-20 this metric read the data source's per-share price-to-book, which put Berkshire Hathaway's book value per Class A share ($522,226) against a Class B price (about $532) and published a P/B of 0.0010 instead of 1.52 – the cheapest bank-like stock on the page by a factor of a thousand, in every run from March to that date. The source's figure was also a quarter newer than everything else scored for 18 of the 46 bank-like stocks. There is no fallback: a bank-like stock whose balance sheet does not carry common equity scores no P/B rather than one on a second definition.

**Among large companies.** The value premium of the textbooks is mostly a small-company result. Sorted on book value against price, the largest fifth of US stocks earned 3.7% a year more at the high end than at the low end over 1926-2011 and 2.2% after adjusting for market risk, neither reliably different from zero (Israel & Moskowitz 2013); of a large-company premium on that measure, Asness, Frazzini, Israel & Moskowitz (2015) write "Perhaps there never was." Two findings in the same papers bear on this category. Measures built on earnings and cash flow produced larger premia among the largest stocks than book value did, and those are the measures weighted here; book value carries no weight outside banks. And among the largest stocks nearly all of the premium came from the high-value group running ahead of the market rather than the low-value group falling behind it, which is the part a holder who shorts nothing keeps. The [Factor Lab](https://calebsmit.github.io/screener-dashboard/lab.html#big-and-small) reruns the split between small and large companies; `research/2026-10-12-value-and-momentum-among-large-companies.md` has the review.

---

### 2. Quality (22% of final score)

**Question it answers:** *Is this a well-run business with durable competitive advantages?*

**Generic stocks:**

| Metric | Weight | What It Measures |
|--------|--------|-----------------|
| **ROIC** | 29% | Return on Invested Capital – NOPAT divided by invested capital (equity + debt − excess cash). Excess cash is cash beyond 2% of revenue, but never more than 50% of the cash, and invested capital is floored at 10% of total assets. Tax rate: actual effective rate (clamped 0-50%) when pretax income is positive; 0% for tax-loss positions (negative pretax); 21% default when data is missing. Higher = better use of capital. |
| **Gross Profit / Assets** | 22% | Gross profit divided by total assets. Measures asset-light profitability (Novy-Marx quality factor). |
| **Net Debt / EBITDA** | 20% | (Total Debt − Cash and short-term investments) / EBITDA, the same cash enterprise value nets off. Measures leverage relative to earnings power. Lower = less leveraged = better. Replaces Debt/Equity (negative equity from buybacks distorts D/E). |
| **Piotroski F-Score** | 16% | A 0-9 checklist scoring profitability, leverage, liquidity, and efficiency trends. Higher = healthier fundamentals. |
| **Accruals** | 5% | (Net Income − Operating Cash Flow) / Total Assets. Lower (more negative) = higher earnings quality (Sloan 1996). |
| **Beneish M-Score** | 8% | 8-variable earnings manipulation detection model (Beneish 1999). More negative = lower manipulation risk. Requires ≥5 of 8 variables. Not computed for Financials stocks (Beneish's sample excluded financial firms). |

**Bank-like stocks:**

| Metric | Weight | What It Measures |
|--------|--------|-----------------|
| **Piotroski F-Score** | 15% | A 0-9 checklist scoring profitability, leverage, liquidity, and efficiency trends. Higher = healthier fundamentals. |
| **Accruals** | 10% | (Net Income − Operating Cash Flow) / Total Assets. Lower (more negative) = higher earnings quality (Sloan 1996). |
| **ROE** | 35% | Return on equity – net income over the last four quarters divided by average shareholders' equity (now and a year earlier). Higher = better – but read against P/B in Valuation, never on its own: ROE is earnings yield times P/B, so a high ROE normally comes with a dear book (see "A bank's Valuation and Quality scores are one reading, not two"). |
| **ROA** | 25% | Return on assets – net income over the last four quarters divided by average total assets (now and a year earlier). Key bank efficiency metric. Higher = better. |
| **Equity Ratio** | 15% | Total equity divided by total assets. Solvency measure – higher = more capital = safer. |

**Rationale.** A cheap stock is only a good investment if the underlying business is sound. ROIC measures profitability, the part of quality with the strongest published evidence (Novy-Marx 2013; Hsu, Kalesnik & Kose 2019) – the ROIC formula deducts only *excess* cash from invested capital – cash beyond 2% of revenue, never more than 50% of the cash – and floors invested capital at 10% of total assets, preventing cash-rich companies like AAPL or GOOG from showing artificially inflated returns. For banks, ROIC is meaningless (invested capital = deposits + equity), so ROE and ROA replace it. The Piotroski F-Score catches deteriorating businesses by checking 9 binary signals about whether profitability, leverage, and efficiency are improving or declining. Accruals catch companies whose reported earnings aren't backed by real cash.

**What Quality is for, among large companies.** The published evidence gives quality three jobs and supports them unequally. *A return premium:* real but small among the largest stocks. Sorted on gross profitability, the largest fifth of US stocks earned 0.26% a month more at the profitable end than at the unprofitable end over 1963-2010, a t-statistic of 1.88 (Novy-Marx 2013); on the public data the [Factor Lab](https://calebsmit.github.io/screener-dashboard/lab.html#big-and-small) uses, profitability among big companies has averaged about 0.2% a month since 1963. The larger figures usually quoted are risk-adjusted, and grow because profitable companies tend to be expensive on book value. Less than half of even the small figure is on the side a ranking like this one holds: in the lab's data profitable big companies beat the market by about 0.1% a month, and the rest came from unprofitable ones falling behind it, which a holder who shorts nothing does not collect – so Quality earns its weight mostly by keeping weak companies out of the top of the list. *Holding up in a falling market:* Asness, Frazzini & Pedersen (2019) find their long-short quality factor does well in market crises because junk stocks fall harder than quality ones – a gain to a portfolio that sells the junk, where a holder who shorts nothing keeps only the smaller fall. In this screener that job belongs to Risk. *Telling a stock that is cheap for a reason from one that is cheap by mistake:* the use practitioners state most plainly (the same paper: quality helps an investor avoid the value trap of "buying securities that look cheap but deserve to be cheap"), and the one this screener makes of it – the value-trap flag below reads the Quality score. These are the papers' and the public data's figures, not results of this screener (`research/2026-12-07-what-is-quality-for.md`).

**How bank ROE and ROA are computed.** Net income over the company's last four quarters, divided by the average of shareholders' equity – or of total assets – at the latest balance-sheet date and a year earlier. Average balances are the convention of every source that publishes a definition: the FDIC's *Quarterly Banking Profile* ("average total equity capital", "average total (consolidated) assets"), the FFIEC's UBPR, and JPMorgan's own 10-K. A bank earns its income on the balance sheet it carried *through* the year, not the one it ended with. The year-ago balance sheet is matched by date, within 330-400 days, never by counting back four columns. Until 2026-10-20 both metrics read the data source's own `returnOnEquity` and `returnOnAssets` – two ratios with no published definition anywhere, which measurement showed are built on *consolidated* income and equity including the share belonging to minority holders of subsidiaries. Rebuilt from the companies' own SEC filings, the construction above agrees within 0.5% for 37 of 37 comparable bank-like stocks and the source's agreed within 2% for 21 (ROE) and 12 (ROA) of 35. There is no fallback to either ratio and none to an ending balance, so every bank-like stock is ranked on one construction; this is also the same ROE as the one inside Sustainable Growth, so the screener now has one definition of ROE rather than two. One honest asymmetry remains: ROE compares the shareholders' income with the shareholders' equity, while ROA divides it by the *whole* consolidated balance sheet, as the FDIC's and JPMorgan's ROA do. For a company that consolidates entities it only partly owns – Interactive Brokers, KKR and Apollo here – that states what a shareholder earns per dollar of consolidated assets rather than how productively the group uses them.

---

### 3. Growth (13% of final score)

**Question it answers:** *Is this business growing, and can it sustain that growth?*

| Metric | Weight | What It Measures |
|--------|--------|-----------------|
| **Forward EPS Growth** | 45% | Expected EPS over the next 12 months (current- and next-fiscal-year consensus, weighted by the months left in the current year – MSCI's construction) versus the last four reported quarters, on the same basis. Denominator floored at $1.00. Clamped to [-75%, +150%]. Higher = faster expected growth. Since 2026-10-09; before, it compared a fiscal year 13-24 months out with GAAP trailing EPS. |
| **Revenue Growth** | 25% | Year-over-year revenue increase from financial statements. Higher = growing top line. |
| **Revenue CAGR (3Y)** | 15% | 3-year compound annual revenue growth rate from annual filings. Smooths lumpy single-year revenue growth. |
| **Sustainable Growth** | 15% | ROE × retention rate (1 − dividend payout ratio). Higher = more internally funded growth capacity. |

**Rationale.** Forward EPS Growth gets the most weight because it's forward-looking (the market prices in the future, not the past). Revenue growth and the three-year revenue CAGR measure what has already happened, at two horizons. Sustainable Growth acts as a sanity check – if a company is growing faster than its sustainable rate, it may need external financing to keep it up. The PEG ratio is computed and shown but carries no weight: it divides a valuation by a growth rate, so it would count Valuation a second time inside Growth.

**What the research says, and what this category does.** Growth is the one category here with no published return premium behind it. Index providers treat growth as a *style* – a description of what kind of company this is – not as a factor that has been rewarded: MSCI's factor research sets it aside as one that has not earned a premium over long periods, and MSCI's and S&P's multi-factor indexes are built without it. The studies nearest these metrics are flat to negative. Companies with the fastest past sales growth went on to earn less, including among large companies at the same valuation (Lakonishok, Shleifer & Vishny 1994); earnings growth does not persist beyond chance (Chan, Karceski & Lakonishok 2003); and analysts' one-year growth forecasts added nothing once momentum, revisions and earnings surprises were counted (Da & Warachka 2011). What the category does in this screener is act as a counterweight: fast-growing companies tend to score lower on Valuation, Investment and Size, so Growth's 13% offsets part of the pull of those categories toward companies that are not growing. Read a high Growth score as a description of the company, not as evidence about its return. The full review is `research/2026-10-12-growth-category.md`.

**Why the weight stays at 13%.** Reviewed on 2026-10-13, when a proposal to move 3 of these points to Quality was refused. Growth is the only one of the eight categories whose score runs against the others, so its weight is the dial that sets how far the finished ranking leans toward growing companies or away from them. On the run the review measured, 13% left the ranking taken whole almost exactly neutral (a rank correlation of -0.01 with the Growth score). That balance is not fixed, and reading it over the whole published record rather than over the fortnight after the review changes what it means. The weight that would leave a run exactly neutral sat between 8.8% and 12.0% on all 40 runs published from 2026-08-12 to the morning of 2026-10-09; it moved to 13.6% on the very next run, the evening of the day this screener changed how five of its metrics are computed; and it has come back to 8.8% by 2026-11-03. So the neutrality the review measured was four days old and was this screener's own doing, not a property of 13%, and the movement since is that change wearing off rather than the market drifting away from a neutral point. Moving the weight to wherever the neutral point sits on a given run takes a position on growth rather than removing one, and the evidence above does not settle which way such a position should point: the studies nearest these metrics are flat once momentum, revisions and valuation are accounted for, the negative results are drawn from five-year growth across the whole market in 1968-1990, and MSCI's own estimate for 1995-2016 is slightly positive. A trait whose sign the evidence cannot settle is one to stay neutral on. So the weight stays where the review left it and is not re-fitted run by run – a weight re-fitted to a correlation would have been moved three times in a month, each time following the decay of this screener's own edit. What the page reports instead is the lean itself, dated (`research/2026-11-02-growth-exposure-drift.md`, decided 2026-11-03). The two measurements behind this – the weight at which a run is exactly growth-neutral, and that weight over every published run – are `research/measurements/2026-10-13-growth-weight-sweep.py` and `research/measurements/2026-11-03-neutral-weight-history.py`.

---

### 4. Momentum (13% of final score)

**Question it answers:** *Has the market been rewarding this stock recently?*

| Metric | Weight | What It Measures |
|--------|--------|-----------------|
| **12-1 Month Return** | 40% | Total price return from 12 months ago to 1 month ago. Skips the most recent month to avoid short-term reversal noise. |
| **6-1 Month Return** | 35% | Total price return from 6 months ago to 1 month ago. Also skips the most recent month. |
| **Residual Momentum** | 25% | How much the stock beat what its market exposure predicted, from 12 months ago to 1 month ago, per unit of its own month-to-month noise: 36 monthly returns regressed on the S&P 500 total-return index, the residuals of the 11 months from 12 to 1 month ago summed and divided by their standard deviation (Blitz, Huij & Martens 2011, CAPM version). Skips the most recent month. Replaced Jensen's alpha on 2026-11-24. |

**Rationale.** Decades of academic research (Jegadeesh & Titman, 1993) show that stocks that have gone up tend to keep going up over 3-12 month horizons. The skip-month convention (excluding the most recent month) is the standard academic momentum signal – the last month is excluded because very recent winners tend to experience a brief pullback. Both metrics use calendar-based date targeting instead of fixed index offsets, which ensures consistent lookback periods regardless of holidays or trading day variations.

**Among large companies, and lately.** In the published record momentum is the factor that holds up best in the largest stocks: in the largest fifth of US stocks, past winners beat past losers by 7.5% a year over 1927-2011 (Israel & Moskowitz 2013). Only about 38% of the risk-adjusted gap came from winners running ahead of the market; the rest was losers falling behind it, which a holder who shorts nothing does not collect. The years since 2000 are weaker than anything those studies cover. On the public data the [Factor Lab](https://calebsmit.github.io/screener-dashboard/lab.html#big-and-small) uses, momentum among big companies averaged about 0.6% a month from 1963 to 1999 and about 0.1% a month since 2000 – the lowest stretch of that length in the record – and between 0.3% and 0.4% a month since 2000 outside the panic state the rule below watches for. So this category's weight rests on the long record, on how well momentum has combined with value (Asness, Frazzini, Israel & Moskowitz 2015), and on its place in MSCI's and S&P's factor sets – not on the last quarter-century. `research/2026-10-12-value-and-momentum-among-large-companies.md` has the review.

**Momentum regime rule – currently on.** Momentum strategies crash in what Daniel & Moskowitz (2016) call a panic state: after the market has fallen and while its volatility is still high, when the stocks that fell furthest – the ones a momentum ranking scores lowest – rebound hardest. Each run checks for that state from the S&P 500 total-return index alone, and **both** conditions must hold: the index's return over the past 24 months is negative, and its realised volatility over the past 126 trading days is above 20.6% a year (the 80th percentile of that figure over 1988-2026, fixed in `config.yaml` rather than re-estimated). When they do, Momentum's weight is multiplied by 0.70 for that run and the freed weight is split equally between Quality and Valuation. Otherwise every weight is exactly as configured; the rule never raises Momentum's weight. Counted over 1988-2026, the state held at 33 of 442 month-ends (7.5%): in 2001, 2002-03, 2008-09 and mid-2010. It did not hold in 2020 or 2022, when the two-year return stayed positive. That count says how often the rule would act, not how well; it is not a performance test. The dashboard's Methodology view prints each run's two readings. An earlier version of this rule, in use until 2026-10-09, read the spread of momentum scores across stocks, which does not measure market volatility; it was switched off that day and this rule replaced it on 2026-10-12. Barroso & Santa-Clara's experiment can be rerun, and its conditions changed, in the [Factor Lab](https://calebsmit.github.io/screener-dashboard/lab.html).

---

### 5. Risk (10% of final score)

**Question it answers:** *How bumpy is the ride?*

| Metric | Weight | What It Measures |
|--------|--------|-----------------|
| **Volatility** | 42.86% | Annualized standard deviation of daily returns over about 13 months of trading (the same price history the momentum signals use). Lower = smoother ride. |
| **Beta** | 28.57% | Covariance of stock returns with S&P 500 returns divided by variance of market returns. Requires ≥80% date overlap with market. Lower = less market-driven risk. |
| **Max Drawdown (13M)** | 28.57% | Largest peak-to-trough fall in the closing price over about 13 months. Less negative = smaller worst-case loss. |

**Rationale.** All else equal, less volatile stocks are preferable – the "low volatility anomaly": over long periods, more volatile and higher-beta stocks have not earned reliably more than calmer ones, so the extra risk has not been paid for. Rerun on public data in the Factor Lab ([volatility](https://calebsmit.github.io/screener-dashboard/lab.html#low-volatility), [market beta](https://calebsmit.github.io/screener-dashboard/lab.html#market-beta)), that form of the result holds. The stronger claim sometimes made – that volatile stocks earn much less – shows up mainly among small, extremely volatile stocks, which this screener does not rank. Volatility measures total risk, Beta measures systematic risk, and Max Drawdown captures worst-case loss – a stock that drops 50% needs a 100% gain to recover. All three are *dispersion* measures: they describe how much a stock moves, not how well it did.

**Why not Sharpe and Sortino?** They were scored here until 2026-09-02, at 15% each. Both are `(12-month return − risk-free rate) ÷ some measure of dispersion`, so they share their numerator with the momentum signal. Across the S&P 500 the spread in returns is far wider than the spread in volatility, so the numerator dominates: measured on the published payload, Sharpe correlates **+0.944** with the 12-1 month return but only **+0.025** with volatility. Scoring them inside Risk meant a stock was rated safer because it had gone up – which pushed the Risk and Momentum category scores to a **+0.516** correlation, the highest of any pair in the screener. Removing them drops that to **+0.150**. Both ratios are still computed and shown on each stock's detail page; they are simply no longer scored as risk. See `METHODOLOGY_CHANGELOG.md` 2026-09-02.

**Why not operating leverage?** It was 8% of Quality until 2026-10-09, scored lower-is-better as "more durable earnings". As built it was one year's percentage change in operating profit divided by one year's percentage change in revenue, and that ratio does not measure cost structure: when profit and revenue move in opposite directions it goes negative, and on the 2026-10-09 run **85 of its 95 negative values were companies whose revenue grew while operating profit fell** – shrinking margins – which the score ranked at the 84th percentile of their sectors. A small revenue change also inflates it. The research points the other way too: firms with more operating leverage have historically earned *higher* returns as compensation for the risk (Novy-Marx 2011), and neither MSCI's nor AQR's published quality definitions use it – both measure durability as how variable earnings have been over several years. Its weight went to the other Quality metrics in proportion; it is still computed and shown. See `research/2026-10-09-operating-leverage.md`.

---

### 6. Analyst Revisions (10% of final score)

**Question it answers:** *What do Wall Street analysts think – and are they getting more or less optimistic?*

| Metric | Weight | What It Measures |
|--------|--------|-----------------|
| **FY1 EPS Revision (3-month)** | 48% | Change in the consensus current-fiscal-year EPS estimate over the last 90 days, divided by the share price – so it reads in **basis points of price** and is comparable across a $20 stock and a $400 one. Positive = analysts have raised their forecast. This is the category's only true *revision* metric: it measures analysts changing their minds, not companies beating a past estimate. |
| **Analyst Surprise** | 15% | Median of (Actual − Estimated EPS) / max(|Estimated|, $0.10) over last 4 quarters. Positive = beat expectations. |
| **Price Target Upside** | 13.5% | (Mean Analyst Price Target − Current Price) / Current Price. Clamped to [-50%, +100%]. Higher = more analyst optimism. |
| **Beat Score** | 10% | Recency-weighted beat score: each of the last 4 quarters' beats weighted by recency (Q1=1, Q2=2, Q3=3, Q4=4). Range 0-10. A stock beating all 4 quarters scores 10; beating only the most recent scores 4. With fewer quarters on record the score is the beating quarters' share of the weight of those that are, times 10, so missing data does not cap it; a history whose newest quarter ended over 200 days ago is not scored. |
| **Short Interest Ratio** | 13.5% | Days to cover (short interest shares / average daily volume). Lower = less bearish sentiment from short sellers. Contrarian signal. |

**Rationale.** Estimate revisions and analyst targets are among the most powerful short-term return predictors. **FY1 EPS Revision (3-month) gets the highest weight** because it is the one metric here that measures what the category is named for – analysts revising their forecasts. Chan, Jegadeesh & Lakonishok (1996, *Journal of Finance* 51(5)) found the analyst-revision leg of earnings momentum to be the strongest of the three they tested, a **+7.7% six-month decile spread** on IBES data 1977–93.

The surprise family – Analyst Surprise and Beat Score – is *backward*-looking: it records companies beating a past estimate and bets that the price keeps drifting afterwards. That drift is what the literature calls post-earnings-announcement drift, and Martineau (2022, *Critical Finance Review* 11(4)) finds it has been **absent in large caps since 2006**, with a significantly *negative* coefficient over 2016–19. Since this is an S&P 500 screener, that is exactly this universe – which is why the surprise family was cut from 78% of the category to 45% on 2026-09-10, and to 25% on 2026-10-09 when Earnings Acceleration (the latest surprise minus the one before) left the score: it marked a stock down for having beaten the previous quarter, though surprises tend to repeat. The revision metric now carries nearly half the category.

This category is weighted at only 10% of the composite because coverage can be sparse (not all stocks have active analyst coverage), and when coverage drops below usable levels, the weight automatically redistributes to the other categories.

*Note on the limits of this data: yfinance's estimate history reaches back only **90 days**, so the screener can see a one-quarter revision but not whether a revision trend has **persisted**. Chan, Jegadeesh & Lakonishok's strongest result used a six-month window, which remains out of reach without a paid consensus feed (FactSet, Refinitiv I/B/E/S). The metric itself is not out of reach and has been live since 2026-09-10 – an earlier version of this page said otherwise.*

---

### 7. Size (5% of final score)

**Question it answers:** *Is this company small for its sector, in an index where every company is large?*

| Metric | Weight | What It Measures |
|--------|--------|-----------------|
| **Log Market Cap** | 100% | Negative natural log of market capitalization: -log(marketCap). Smaller companies get higher values. Scored by sector percentile rank, which the log does not affect – see the note below. |

**Why this?** The Fama-French SMB (Small Minus Big) factor captures the historical tendency for smaller companies to outperform larger ones over long horizons. Within the S&P 500 this tilts toward mid-cap names (still large-cap by absolute standards) rather than megacaps.

**What the log does, and what it does not do.** The metric is stored as `-log(marketCap)`, but no stock's score depends on the log. Every metric here is converted to a **sector percentile rank** (see "How scoring works" below), and a rank is unchanged by any transformation that preserves order. Measured on the live universe, `rank(-log mcap)`, `rank(-mcap)` and `rank(-sqrt mcap)` are identical to ten decimal places. The log makes the stored number easier to read; it does not compress the tilt.

**So how strong is the tilt?** Stronger than the metric's name suggests, which is worth stating plainly. Because the score is linear in rank, ordinary market-cap gaps become large score gaps: on the 2026-09-03 universe CAT ($364B) scored 1 and UAL ($35B) scored 59, so a 10x cap ratio became a 57-point gap. For comparison, MSCI's Low Size indexes weight holdings in proportion to 1/ln(mcap), which across that universe turns a **798x** spread in market cap into a **1.295x** spread in weight. This screener runs an equal-weight-style size tilt, not a log-compressed one. That is a defensible design – it is close to the bet the S&P 500 Equal Weight index makes – but it is a *stronger* bet than the name implies, and holding it to 5% of the composite is what keeps it proportionate.

**Known weakness.** No published study establishes a size premium *within* the largest two market-cap deciles, which is the entire S&P 500. Applying SMB here extrapolates from research run on much broader universes, and the payoff is regime-dependent: S&P 500 Equal Weight has returned roughly +63 bps/yr since 1990 but trailed cap weighting by about 32% over 2023-2025. Measured on public data in the [Factor Lab](https://calebsmit.github.io/screener-dashboard/lab.html#size-effect), the ninth size decile has out-earned the tenth by about 0.1% a month over the past century – the same sign in every period checked, and distinguishable from zero only over the full hundred years. That is a small, weak tilt, not a premium to lean on. Detail and citations: `research/2026-08-31-size-factor-in-a-large-cap-universe.md`.

---

### 8. Investment (5% of final score)

**Question it answers:** *Is this company investing conservatively or aggressively expanding its asset base?*

| Metric | Weight | What It Measures |
|--------|--------|-----------------|
| **Asset Growth** | 100% | Year-over-year change in total assets. Lower = better (conservative investment, Fama-French CMA). |

**Why this?** The Fama-French CMA (Conservative Minus Aggressive) factor captures the historical tendency for companies that invest conservatively to outperform those that aggressively expand their asset base. High asset growth often signals empire-building, dilutive acquisitions, or capex that won't generate adequate returns. The screener rewards companies that grow efficiently rather than just growing big.

**Which asset-growth measure, and why it matters.** The metric is the year-on-year percentage change in *total assets*: the construction Cooper, Gulen & Schill (2008) tested, and the same variable Fama & French sort CMA on (*"Inv is the growth of total assets for the fiscal year ending in t-1 divided by total assets at the end of t-2"*). It is **not** the assets-per-share version used in Fama & French's earlier anomaly work, and the difference is not cosmetic: a buyback shrinks assets per share without shrinking the asset base, so a per-share measure scores capital returned to shareholders as conservative investment. This screener scores the asset base itself, which is the measure whose published evidence covers large companies.

**Among large companies.** This is the weaker half of the evidence, and the page should say so as plainly as the Size section does. Fama & French's own big-company investment factor is between 1.03 and 2.00 standard errors from zero across their three constructions, falls to 0.07% a month (t 1.03) once profitability and value are jointly controlled, and they write that *"almost all the average value of CMA is from small stocks"* (2015, Table 4 and p. 8). Rerun on public data in the [Factor Lab](https://calebsmit.github.io/screener-dashboard/lab.html#big-and-small), the large-company investment factor averaged about 0.2% a month over Fama & French's own sample to 2013 – reproducing their figure – and has averaged slightly *below* zero since 2003, with a t-statistic under 1 in absolute terms. Cliff Asness (2014) makes the sharper objection for a screener built like this one: rerun with value measured on today's price and momentum added – which is what happens here – it is the investment factor that becomes the redundant one. The 5% weight is set to that weaker reading, not to the full-market figure. Detail and citations: `research/2026-10-19-revenue-growth-vs-asset-growth.md`.

**What this category does jointly with Growth.** Read on its own, asset growth looks like a second growth measure scored backwards. It is better read as the other half of one position: Growth rewards revenue rising, Investment penalises the asset base rising, and together the 13% and the 5% express a preference for **revenue outgrowing the balance sheet** – that is, for rising asset turnover. That is not a reading of the design; it is measured. Replayed across 40 published runs, the two legs' combined points track the within-sector spread between revenue rank and asset rank at between +0.89 and +0.92 in every one of them, while tracking raw revenue growth at under +0.14. FTSE Russell scores change in asset turnover directly, inside its Profitability factor, rather than scoring the two legs apart.

**Why it is its own category, when most practitioners file it under Quality.** Nine of eleven provider families house asset growth inside Quality: MSCI's FaCS gives Investment Quality a 25% share of its Quality factor group, and Research Affiliates defines quality as profitability *minus* investment. The academic models do the opposite – Hsu, Kalesnik & Kose (2019, p. 57) summarise that *"most models considered in academia include profitability and investment as separate factors"* – and the one index provider that tested the bundle as a single factor rejected it: Scientific Beta measures the investment and profitability factors at **-0.18** correlation on the 500 largest US stocks over 1975-2015 and concludes they *"cannot be combined in a composite manner to represent a single risk factor"*. This screener keeps the category standalone for the reason MSCI keeps the factor visible and groups it only for reporting: folded into Quality the asset-growth leg becomes one row of seven, and the joint position with Growth described above stops being readable. The choice was measured before it was made. Rebuilding every score with asset growth moved inside Quality at the weight that keeps each metric's share of the composite identical, the ranking barely moves – across the eight published runs from 2026-10-22 to 2026-11-04 it left 455 of about 500 composites unchanged and the top 25 untouched every time – so the question is what a reader can see, not what the ranking is. The reviews are `research/2026-11-02-investment-inside-quality.md` and `research/measurements/2026-11-04-investment-fold-review.py`.

When coverage drops below 30% (e.g., many stocks lack prior-year asset data), the Investment category is automatically disabled and its weight redistributes to the other categories.

---

## Bank-specific scoring

Traditional financial metrics like EV/EBITDA, ROIC, and Debt/Equity are meaningless for banks, insurers, and credit companies. Their "debt" is deposits (the raw material of their business), they don't have conventional capital expenditures, and enterprise value metrics break down when liabilities include customer deposits.

The screener decides by **GICS sub-industry** (since 2026-10-09), from the S&P 500 list itself:

1. **Bank set** – Diversified and Regional Banks, Consumer Finance, Mortgage Finance, Life & Health / Multi-line / Property & Casualty Insurance, Reinsurance, Multi-Sector Holdings (Berkshire), Investment Banking & Brokerage and Diversified Capital Markets: businesses whose liabilities – deposits, insurance float, customer funds – are an operating input.
2. **Generic set** – Insurance Brokers, Asset Management, Financial Exchanges & Data, and Payment Processing: fee businesses with conventional profit and loss statements, valued in practice on EV/EBITDA and P/E.
3. **Named exceptions** inside Asset Management & Custody Banks use the bank set, each for a stated reason: the custody banks BNY, State Street and Northern Trust (they take deposits), Apollo and KKR (they consolidate the insurers Athene and Global Atlantic) and Ameriprise (it owns a bank and a life insurer).

A Financials stock in a sub-industry on neither list defaults to the bank set – the safer guess for an unseen lender – and the run logs it by name; a test keeps the current universe at none. Until 2026-10-09 the rule read Yahoo's industry names, and 26 of the 59 stocks scored as banks – asset managers and insurance brokers among them – reached the bank set only through that default. Detail: `research/2026-10-09-bank-like-financials.md`.

Bank-like stocks get an entirely different set of metric weights within the Valuation and Quality categories (see the tables in sections 1 and 2 above). Growth, Momentum, Risk, Revisions, Size, and Investment use the same generic weights for all stocks.

There is no separate blanket flag for the sector beyond this. The sentence here claimed one until 2026-10-27 – "all financial-sector stocks receive a `Financial_Sector_Caveat` flag in the output" – and it was not true of any run this page has described: the column is written by `factor_engine.add_financial_sector_caveat`, which only that module's own legacy end-to-end path calls, so it is absent from the scored output the dashboard and the Excel sheet are built from and the flag reached **0 of 498** stocks. Its only reader was a dashboard function that was never called. Which set a stock is scored on is stated on its own page, and is the distinction that actually changes its score.

### A bank's Valuation and Quality scores are one reading, not two

A bank's return on equity is its earnings yield multiplied by its price-to-book: net income / equity = (net income / market value) x (market value / equity). All three numbers come from the same two statements, so the identity is accounting, not a correlation – it is inexact only because ROE divides by the *average* of total equity now and a year ago while P/B divides by *ending common* equity (preferred stock is a median 2.6% of equity across the 46 bank-like stocks on the run this page was built from).

That makes the bank Valuation and Quality tables **one reading of the same four amounts** – earnings, market value, book equity, assets – and not two independent verdicts. Dividing out scale leaves three independent coordinates: earnings yield (E/P), price-to-book (P/B) and equity per dollar of assets (B/A). ROE sits on the first two (log ROE = log E/P + log P/B) and ROA on all three. Adding up each metric's composite points with its direction, the Valuation + Quality block carries:

| Coordinate | Net composite points |
|---|---|
| Earnings yield (E/P) | **+22.0** |
| Price-to-book (P/B) | **0.0** |
| Equity per dollar of assets (B/A) | **+8.8** |

So the 38.5 points those five metrics carry rank a bank on **its ROE relative to its price-to-book** – which, by the identity above, is its earnings yield – and on how much equity backs each dollar of assets, with **no net weight on price-to-book by itself**. P/B's 13.2 points are offset by ROE's 7.7 and ROA's 5.5, because a bank that earns well on its book trades at a higher multiple of it.

**This is the design, and it is deliberate.** Read alone, each category would mislead: the cheapest big-bank book on this run belongs to the bank earning least on it, which scores high on Valuation and low on Quality *for the same reason*. Read together they say what the people who value banks for a living say. Damodaran derives the justified multiple as P/BV = (ROE − g) / (r − g) and values a bank by regressing P/B on ROE across its peers (*Valuing Financial Service Firms*, 2009, pp. 30-33); Wilcox's P/B-ROE model (*Financial Analysts Journal*, 1984) is the same line; Nissim finds conditioning P/B on ROE is the standard in banking and insurance and improves valuation accuracy (*Review of Accounting Studies* 18, 2013, pp. 326, 338); Mercer Capital's bank-valuation deck reads a persistently low price-to-tangible-book as depressed profitability rather than as cheapness; and MSCI's Diversified Multiple-Factor indexes add book-to-price, earnings yield and profitability into one score with no carve-out for financials. Removing the "overlap" does not remove a double count – it removes the conditioning, and turns the bank set into an unconditional bet on cheap book (or, if P/B goes instead, on expensive book). Six such alternatives were rescored on a published run and none came closer to the P/B-against-ROE reading than the weights above.

The figures in this section are computed from `config.yaml`, and `tests/test_bank_pb_roe_identity.py` fails if a reweight moves the block onto a net price-to-book position, or if the identity stops holding on the published payload. Detail: `research/2026-10-20-bank-quality-valuation-overlap.md`, reviewed and accepted 2026-10-21 (`METHODOLOGY_CHANGELOG.md`). No return, information-coefficient or backtest figure stands behind any of it: it describes what the weights *are*, and that what they are matches documented practice.

---

## How the score is calculated

The scoring pipeline has six steps:

### Step 1: Collect the raw data
For each of the ~500 stocks, the screener pulls quarterly financial statements, price data, earnings history, and analyst estimates from Yahoo Finance. Flow metrics (income statement and cash flow) use **LTM** (Last Twelve Months = sum of 4 most recent quarters); balance sheet items use **MRQ** (Most Recent Quarter). Falls back to annual filings if quarterly data is unavailable. Enterprise Value is cross-validated against computed MC + Debt − Cash; discrepancies > 10% (25% for Financials) trigger automatic correction.

Several inputs arrive from **two places** – Yahoo's summary fields and the filed statements – and the screener prefers one but uses the other when the first is missing: total debt and cash for Enterprise Value prefer the summary figure (it matches Yahoo's own EV definition), while invested capital for ROIC prefers the balance sheet (so equity, debt and cash come from one filing). Since 2026-09-25 those fallbacks actually fire; before that a bug meant they never did, and three S&P 500 companies lost a metric on every run despite the data being present. See `METHODOLOGY_CHANGELOG.md` 2026-09-25. The fully scored dataset is cached locally in Parquet format and reused only on the day it was written (the price data's refresh interval, because the scores carry price-based metrics), so each new day's run fetches prices and statements afresh. Cache files are config-aware – changing weights or settings automatically invalidates stale caches.

### Step 2: Flag outliers, without altering them
Every metric below is scored by its **rank** within its sector, and a rank does not care how far away an outlier is – only that it is last. A company with a Debt/Equity of 50x when everyone else is under 5x ranks worst either way. So the screener does **not** clip extreme values: it records them in the data-quality log (the tails beyond the 1st and 99th percentiles) and scores the number it actually fetched.

Until 2026-09-01 it did clip them, and that was a mistake in two directions. Clipping could not improve a single ranking, because ranking is unaffected by it. What it could do – and did – was flatten several companies onto one identical number, which then made them tie in the ranking, and publish that clipped number as the company's real figure. On the last run before the fix, six companies were all shown with a market capitalisation of $2,802B; Nvidia's true figure was $5,331B.

### Step 3: Rank within sectors
**One company, one line.** The S&P 500 holds about 503 listed lines for about 500 companies, because a few list two classes of common stock. Every figure taken from the company's accounts is identical across a pair – it must be – so ranking both lines would tell you a company is two ideas and would count it twice in its sector's distribution. Each company is therefore scored **once**, on its more-traded class: **GOOGL**, **FOXA**, **NWSA** on this run's configuration. That is S&P DJI's Designated Listing rule (*Equity Indices Policies & Practices*, approach B − "Each company is represented once by the Designated Listing") and FTSE Russell's pricing vehicle (*Russell US Equity Indexes* v7.2, rules 6.5.1-6.5.4), and MSCI computes company fundamentals "on a company level in which all classes (listed and unlisted) of equity are aggregated". The choice of line is declared in `config.yaml` rather than re-picked from each run's trading volume, and a run only reports when the other line leads by more than 20% (S&P DJI's own switching margin): measured over 89 month-ends, Alphabet's two classes were within that margin a third of the time, and the company's rank differs by 78 places depending on which line is used, because the two lines carry different analyst records. The second line is not ranked; search for it and the page names the line that carries the company and the price gap between the two. See `METHODOLOGY_CHANGELOG.md` 2026-10-21.

Each metric is converted to a **sector-relative percentile** (0-100). A stock's EV/EBITDA isn't compared to all 500 companies – it's compared only to other companies in the same GICS sector (Technology vs. Technology, Energy vs. Energy, etc.). This is critical because a "cheap" utility trades at a very different multiple than a "cheap" tech company. Sector-relative ranking makes apples-to-apples comparisons possible.

For metrics where lower is better (like EV/EBITDA, Debt/Equity, Volatility, P/B, PEG Ratio, Asset Growth), the percentile is flipped so that a higher percentile always means "better." The percentile uses the midpoint rule – the k-th lowest of n stocks scores (k − 0.5) / n x 100 – so a metric averages exactly 50 whichever way it points. (Until 2026-10-09 it was k / n, which averaged 50 + 50/n for higher-is-better metrics and 50 − 50/n once flipped, a tilt that grew in small sectors.)

**Small-sector fallback:** When a sector has fewer than 10 stocks with valid data for a metric, ranking within that tiny group produces noisy percentiles. In these cases, the screener falls back to universe-wide percentile ranking for that metric, which provides a more stable signal than the previous approach of assigning a flat 50th percentile.

**Optional percentile transform:** Currently **disabled** (default). Percentile ranks are used as-is without non-linear transformation.

### Step 4: Combine into category scores
Within each of the 8 categories, the individual metric percentiles are combined using the configured weights. For example, the generic Valuation score is:

```
Valuation = 25% × EV/EBITDA_pct + 45% × FCF_Yield_pct + 20% × Earnings_Yield_pct + 10% × EV/Sales_pct
```

For bank-like stocks, the weights come from the bank-specific weight table instead:

```
Valuation (bank) = 40% × Earnings_Yield_pct + 60% × Price-to-Book_(P/B)_pct
```

**Missing data handling:** When a metric has no data for a particular stock, that metric is excluded and its weight is redistributed proportionally across the metrics that do have data. This means a stock isn't penalized for a missing metric – it's scored on whatever data is available. If an entire metric is missing across the full universe (e.g., a data source outage), it is automatically skipped for the category.

This produces 8 category scores (0-100 each).

### Step 5: Combine into the composite
The 8 category scores are combined using the category weights:

```
Raw Composite = 22% × Valuation + 22% × Quality + 13% × Growth + 13% × Momentum + 10% × Risk + 10% × Revisions + 5% × Size + 5% × Investment
```

**A category a stock cannot be scored on counts at 50, the sector median, at its full weight.** Inside a category a missing metric's weight is shared across the category's other metrics, which measure the same thing. Across categories that would be wrong: the eight are built to measure different things, so a stock's other categories say little about the one it lacks, and sharing the weight out would fill the gap with the stock's own average. Until 2026-11-19 that is what the screener did, and that morning a stock whose price history failed to download (Momentum and Risk) went from 7th to 1st on it. Counting the gap at the median means missing data neither costs a stock points nor earns them. Since 2026-11-19; `METHODOLOGY_CHANGELOG.md` has the evidence.

**The weights above are the configured defaults, and an individual run may not use them.** Two rules move them, both described in this document:

1. **The momentum regime rule** cuts the Momentum weight for the whole run when the market is in a panic state (see the Momentum section). In every other state it changes nothing.
2. **A category with no score for a stock** keeps its weight but counts at 50 for that stock, so the stock's points in it are half its weight.

So a stock's momentum score may be multiplied by something other than the 13% printed above. Rather than ask you to take that on trust, the dashboard's stock drilldown shows **the weight each score was actually multiplied by**, and explains any gap against this page – every row there is an equation you can check with a calculator. The run's own weights are also written to `runs/<run_id>/effective_weights.json`.

**The composite is cardinal, and it is not a percentile.** The weighted average above is kept as a 0-100 score with its magnitude intact, and that score is the ranking key – so a stock twenty points clear of the field and one a tenth of a point clear are not both reported as 100. One adjustment is applied after that weighted average: a stock below 80% metric coverage has its composite multiplied by `1 - ((80% - coverage) x 15%)` - the coverage discount described under Data quality safeguards below – so for those stocks the composite sits slightly below the sum of the category contributions. **"Coverage" here means the share of the metrics that carry weight in that stock's score** – 24 for a bank-like stock and 27 for every other (26 for other financials, which are never given the Beneish score); a metric with no weight (a candidate, or one shown for reference) cannot lower it (since 2026-10-09). The drilldown's "Metrics: n/m" badge and its "The score rests on n of m metrics" sentence read **this same figure**, taken from the engine rather than recounted (until 2026-10-07 they counted a fixed 18-metric list, which made 62 stocks look under-covered when only 3 were discounted). The drilldown shows the discount as its own line, so the category points, the discount and the composite add up on screen. The universe percentile is a **separate** column, `Composite_Pct` (`rank(pct=True) * 100`, "better than X% of stocks"), carried for display only. So do not read a composite of 95 as "better than 95% of the universe" – read it as 95 points out of 100. See Limitation 8.

### Step 6: Apply trap flags and rank
After computing composite scores, the screener applies value trap and growth trap filters (see below), then produces the final ranking.

---

## Piotroski conditional weighting

The Piotroski F-Score is a broad checklist of financial health signals. Piotroski (2000) tested it only among cheap stocks (high book value against price), where it separated winners from losers mostly by identifying the losers, and in his sample the effect was weak among the largest third of companies. He argued, but did not test, that it suits expensive stocks less well, because their prices rest on long-term forecasts more than on recent changes in the financial statements. The screener follows the paper's scope rather than claiming more for it: full weight among the cheaper stocks, less elsewhere.

When enabled (current: **on**), the screener reduces the Piotroski F-Score weight by 50% for non-bank stocks with a valuation score below 50 – roughly the more expensive half of non-bank stocks, each judged against its own sector, since the valuation score is built from sector percentiles. That takes the F-Score from 16 to 8 of the Quality category's 100 points. The freed 8 points are split between ROIC and Gross Profit / Assets in proportion to their own weights (29 : 22), so ROIC goes from 29 to 33.55 and Gross Profit / Assets from 22 to 25.45; these are more robust quality signals for expensive stocks. Every other Quality weight is unchanged, and a stock's drilldown shows the table it was scored with.

Bank-like stocks are unaffected – their quality weights are already tailored.

---


## Data quality safeguards

The screener includes several layers of data quality protection:

- **Denominator floors:** Analyst surprise uses a $0.10 floor on estimated EPS; forward EPS growth uses a $1.00 floor on trailing EPS. These prevent near-zero denominators from producing extreme ratios.
- **Output clamping (configurable):** Forward EPS growth is clamped to [-75%, +150%]; price target upside is clamped to [-50%, +100%]. These bounds are configurable in `config.yaml` under `metric_clamps`. They limit the impact of data anomalies (e.g., GAAP vs. normalized EPS mismatches, extreme analyst targets) while still allowing meaningful differentiation among high-growth stocks.
- **Coverage filter:** A stock is excluded from the ranking entirely when it has values for fewer than 60% of the metrics that carry weight in its score, counted in whole metrics and rounded down: it needs 16 of 27 (59.3%), 14 of 24 if it is bank-like (58.3%), and 15 of 26 for another financial (57.7%). This is the same coverage the composite's discount reads.
- **Coverage discount:** Stocks that pass the coverage filter but still have many missing metrics receive a mild composite discount. Below 80% metric coverage, the composite is multiplied by 1 − (80% − coverage) × 15% (e.g., a stock with 20 of 27 metrics, 74.1% coverage, loses 0.89% of its composite; the deepest cut the coverage filter leaves possible is 3.35%, at 15 of 26). It counts missing *metrics*, not missing *weight*, and it is small – a few percent at most. It is not what keeps a stock with a missing category from ranking high on the categories it has: that is done by counting the missing category at the sector median (Step 5). The stock's drilldown marks every category it was not scored on. **Currently enabled.**
- **Auto-disable (category-level):** If fewer than 30% of the values the Revisions or Investment category's weighted metrics need are present across the universe, the entire category's weight is zeroed and redistributed proportionally to the remaining categories. Metrics at weight 0 are not counted.
- **Auto-reduce (metric-level):** If any metric that carries weight is missing for more than 70% of the universe (e.g., a data source outage), its weight is automatically set to zero and redistributed, in proportion, to the other weighted metrics in its category.
- **Metric-level alerts:** A warning is printed, and written to the data-quality log, for any metric that carries weight and is missing for more than 50% of the stocks it applies to (a bank-only metric is counted against banks alone).
- **LTM / MRQ data freshness:** All flow metrics (revenue, net income, EBITDA, cash flow) use LTM (Last Twelve Months = sum of 4 most recent quarters). Balance sheet items use MRQ (Most Recent Quarter). This reduces data staleness from up to 12 months (annual filings) to ~3 months. Falls back to annual filings if quarterly data is unavailable; prior-year comparisons fall back to annual col=1 when quarterly history is insufficient (< 8 quarters).
- **Checked against the filings:** each run compares total assets, equity, revenue, net income, operating cash flow and market value with the companies' own SEC filings (`sec_crosscheck.py`), reports the agreement counts in its health check, and calls attention if a field disagrees for dozens of companies at once – the sign of a source changing a field's scale or meaning. A report, not a refusal: it never stops a run.
- **EV cross-validation:** The API-provided Enterprise Value is cross-checked against computed MC + Debt − Cash. If the discrepancy exceeds 10% (or 25% for Financials, whose "debt" includes customer deposits that legitimately diverge from simple EV math), the computed value is used and the ticker is flagged (`_ev_flag`). This catches known yfinance EV parsing bugs (4x+ discrepancy for some tickers).
- **A quarter the source never published:** when the four most recent quarters cannot be summed because one of them was never served, the twelve months is rolled forward from the last fiscal year instead – fiscal year + the quarters since it − the same quarters a year earlier, the construction the company uses in its own 10-Q. Measured on Berkshire Hathaway, whose Q3-2025 the source does not carry, this reproduces its filed net income, operating cash flow and capital expenditure to the dollar, where the older rule was 14.5%, 6.1% and 0.1% out (2026-10-15). The stock's Data Provenance panel names the lines that were rolled (`_ltm_rolled`). Where even that is unavailable the screener still annualizes 3 of 4 quarters as sum × 4/3 and flags the ticker with `_ltm_annualized = True`, recording which fields were affected, so a reader can tell an extrapolated figure from a complete one. Where neither route is available – the quarters on file are not consecutive, so there is nothing to roll forward and no three adjacent quarters to scale – the latest annual statement is used in place of that quarterly statement. Those figures are then the last fiscal year's, which can be most of a year older than another company's; the stock's Data Provenance panel says so, names the statement, and dates it by the fiscal year the figures cover, never by the newest quarter on file (`_annual_instead`). Where the company's filings give the twelve months to a later quarter, that panel prints the filed net income and operating cash flow beside the fiscal-year figures used, for comparison only: no filing enters a score.
- **Channel-stuffing detection:** Compares receivables with revenue over the last fiscal year, both from the same two annual statements, using Beneish's days-sales-in-receivables index (receivables / revenue, over the prior year's). At **1.465 or more** – the average among the earnings manipulators in Beneish (1999), against 1.031 among the rest – the stock is flagged with `_channel_stuffing_flag = True`. This can indicate aggressive revenue recognition or deteriorating collection quality. Not applied to any Financials stock: Beneish's sample excluded financial firms.
- **Beta overlap validation:** Beta computation requires at least 80% date overlap between the stock's daily returns and the S&P 500 market returns. Stocks with insufficient overlap get no beta at all rather than a potentially misleading value. The overlap percentage is recorded in `_beta_overlap_pct`.
- **Data quality log:** Every data issue (missing fields, stale data, rate-limit failures) is logged to `validation/data_quality_log.csv` with ticker, severity, description, and action taken.
- **Structured pipeline logging:** A Python `logging`-based structured logger (`screener.pipeline`) records coverage statistics, filter actions, and scoring stage completions for machine-parseable diagnostics.

---

## Value-trap detection

A stock can score well on valuation (cheap!) but be cheap for a reason – declining business, negative momentum, or analysts cutting estimates. A stock is flagged as a potential value trap only if it is **cheap** – a Valuation score in the top 30% of the universe – **and** it falls in the bottom 30% of **at least two** of these three categories:

- Quality Score (floor: 30th percentile)
- Momentum Score (floor: 30th percentile)
- Revisions Score (floor: 30th percentile)

The cheapness condition is what makes it a *value* trap: Piotroski (2000) separates the cheap stocks that go on to do well from those that do not using exactly this kind of fundamental weakness, within the cheapest stocks. Without it (before 2026-10-09) the flag fired on about a quarter of the universe, whatever the valuation. The 2-of-3 majority logic tolerates a single weak dimension (e.g., a quality stock with one bad momentum quarter); "any 1 breach" flagged roughly 60% of the universe.

Missing data in any of the three dimensions does **not** trigger a value trap flag – missing data is not the same as poor quality. These stocks receive a separate `Insufficient_Data_Flag`.

Each flagged stock also receives a **Value Trap Severity** score (0-100): for each of the three dimensions, how far below its threshold the stock falls (as a share of the threshold, zero if above it), averaged over the three. A severity of 80 means the stock is deep in trap territory; a severity of 20 means it barely crossed the thresholds. This provides more granularity than the binary flag alone.

By default, value-trap-flagged stocks are **excluded** from the model portfolio (configurable to flag-only mode).

---

## Growth-trap detection

The mirror image of a value trap: a stock can score well on growth but be growing unsustainably – high growth with poor quality and/or deteriorating analyst sentiment. A stock is flagged as a potential growth trap only if its Growth Score is **above** the 70th percentile (high growth) **and** at least one of these holds:

- Quality Score **below** the 35th percentile (low quality)
- Revisions Score **below** the 35th percentile (deteriorating sentiment)

High growth is required (since 2026-10-09; it used to be one of three conditions, so a low-growth stock with low quality and low revisions could be called a growth trap). Mohanram (2005) separates winners from losers within growth stocks using fundamental strength, the mirror of Piotroski's test within value stocks.

This catches "growth at any price" stocks – companies that are growing fast but burning cash, carrying deteriorating fundamentals, or losing analyst confidence.

Each flagged stock also receives a **Growth Trap Severity** score (0-100): how far beyond each of the three thresholds the stock falls (zero where it does not cross one), averaged over the three. Higher severity means deeper in trap territory.

By default, growth-trap-flagged stocks are **excluded** from the model portfolio (configurable to flag-only mode).

---

## Portfolio construction

**This is an Excel/artifact output, not a dashboard feature.** The dashboard was
never the place for it and stopped showing it on 2026-08-26: a named, fixed list
of holdings published to a public site reads as a recommendation, and this tool
is decision support – it shows you *why* a stock ranks where it does and leaves
the buy/sell/size judgement to you. The ranking on the dashboard is the product.
What follows describes the `ModelPortfolio` sheet in the generated workbook, for
research use by the owner.

After scoring and ranking, the screener builds a **model portfolio** from the top-ranked stocks:

- **Number of holdings:** Top 25 stocks (configurable)
- **Weighting:** Equal weight (each stock gets ~4%)
- **Sector cap:** Maximum 8 stocks from any single sector, to avoid overconcentration
- **Position limits:** No single stock above 5.0% – not binding under equal weighting, where every position is 4.00%. It would bind only below 20 holdings.
- **Liquidity filter:** Stocks with less than $10M average daily dollar volume (63-day average) are excluded from the portfolio. Stocks with missing volume data are also excluded (conservative default).
- **Trap exclusions:** Value-trap and growth-trap flagged stocks are excluded (unless configured as flag-only)

If a sector would exceed its cap, the excess stocks are dropped and replaced by the next-highest-ranked stocks from other sectors. Weights are redistributed proportionally.

---

## Outputs

The screener produces an **Excel workbook** (`factor_output.xlsx`) with up to 7 sheets (a ReadMe/Disclaimers sheet leads the workbook):

### Sheet 1: Factor Scores
Every stock in the universe with its 8 category scores, the composite, `Composite_Pct`, a confidence figure and its rank; each category's contribution to the composite in points; the value-trap and growth-trap flags with their severity (0-100); the Beneish flag; the financial-sector caveat; and the bank classification. Raw metric values are not on this sheet: they are in the scored Parquet file below and, for the top 10, on the DataValidation sheet. Score columns use quartile-based coloring (Q1=red, Q2=yellow, Q3=light green, Q4=green) for at-a-glance assessment.

### Sheet 2: Screener Dashboard
The top 25 stocks by composite, formatted for quick review: rank, sector, composite (quartile-colored), the Valuation, Quality and Momentum scores and the value-trap flag. Below them, a sector summary (average composite, number of stocks, number in the top 25) and the distribution of composites in ten-point bands.

### Sheet 3: Model Portfolio
The final portfolio with ticker, sector, composite score, position weights, and portfolio-level statistics (weighted average beta, dividend yield, sector allocation breakdown).

### Sheet 4: DataValidation
The top 10 stocks of the ranking with raw metric values, price and analyst target displayed for manual spot-checking, and their data-quality flags highlighted – see DataValidation Sheet under Defensibility and transparency below. Also includes a sector context table showing 25th/median/75th percentile for 8 key metrics in each of those stocks' sectors.

### Sheet 5: Weight Sensitivity (when available)
Results of the weight sensitivity analysis. For each factor category, the sheet shows what happens to the top-20 ranking when that category's weight is moved 5 percentage points up and down. Jaccard similarity measures how stable the ranking is – higher values (≥0.85) mean the ranking is robust to small weight changes. Color-coded: green (≥0.85), yellow (0.70–0.84), red (<0.70).

### Sheet 6: Factor Correlation (when available)
Spearman rank correlation matrix of the sector-relative percentiles of every metric in the registry, across the universe – metric against metric, not category against category. Highlights potential double-counting: correlations above 0.6 (orange) or 0.8 (red) indicate overlapping metrics. Useful for understanding the effective number of independent signals.

Additional outputs:

- **Parquet cache** (`cache/factor_scores_<hash>_<date>.parquet`) – the scored dataset (every column except the internal ones whose names begin with an underscore) for programmatic access, tagged with a config hash for reproducibility.
- **Data quality log** (`validation/data_quality_log.csv`) – every data issue encountered during the run.
- **Run artifacts** (`runs/<run_id>/`) – raw fetch data, scored data, and config snapshot for each run, enabling full reproducibility via `RunContext`.

---

## Factor-exposure diagnostics

A standalone script (`factor_exposure.py`) is available for analyzing how much of the portfolio's returns are explained by known academic risk factors. It runs a Fama-French 5-factor + Momentum (UMD) regression:

```
Portfolio_ExcessReturn ~ Mkt-RF + SMB + HML + RMW + CMA + UMD
```

This tells you:

- **Alpha** – returns not explained by any known factor (genuine stock selection skill)
- **Factor betas** – how much the portfolio tilts toward market risk, size, value, profitability, investment, and momentum
- **R-squared** – what fraction of portfolio return variation is explained by the factors

Usage:
```bash
python factor_exposure.py
python factor_exposure.py --start 2024-01-01 --end 2025-12-31
```

Requires: `pandas-datareader` and `statsmodels` (listed in `requirements.txt`).

---

## Reproducibility

Every screener run is assigned a unique run ID and tracked via `RunContext`. This provides:

- **Run artifacts:** Raw fetch data, scored results, and the config snapshot used are saved to `runs/<run_id>/`.
- **Config-aware caching:** Cache filenames include a hash of the scoring configuration, so changing weights or thresholds automatically invalidates stale caches.
- **Deterministic scoring:** Given the same input data and configuration, the scoring pipeline produces identical results.

---

## Defensibility and transparency

The screener includes several features designed to make its outputs auditable and defensible:

### Weight sensitivity
After scoring, the pipeline moves each factor category weight up and down by 5 percentage points, one category at a time, with the other categories rescaled in proportion so the weights still sum to 100 – Size's 5% is tried at 0% and 10% – and measures how much the top-20 ranking changes using **Jaccard similarity** (intersection / union of the two top-20 sets). A Jaccard of 1.0 means the ranking is completely unchanged; below 0.70 suggests the ranking is sensitive to that factor's weight. Results are printed to the console and saved in the Weight Sensitivity Excel sheet. This lets you verify that small weight changes don't drastically alter the output – a key requirement for any defensible quantitative process.

### EPS basis mismatches
Yahoo Finance provides GAAP trailing EPS but normalized (non-GAAP) consensus EPS. A stock is flagged with `_eps_basis_mismatch = True` when its GAAP EPS over the last four quarters and the analysts' adjusted EPS for the same four quarters have opposite signs, or the larger is more than 1.5× the smaller (both above $0.10) – the stock sheet then says its reported and normalised EPS disagree. Where the adjusted four quarters are missing, the older test applies: forward EPS over trailing EPS above 2.0× or below 0.3×. Until 2026-11-19 that older test was used for every stock, and because forward EPS is next year's estimate it flagged expected growth rather than a difference in basis (it flagged SanDisk, whose two figures were 125.12 and 118.37, and missed Cincinnati Financial, 17.04 and 9.76). Since 2026-10-09 the scored Forward EPS Growth does not use that pair – it sets the next twelve months' consensus against the last four quarters reported on the same basis – so the flag is a caution about earnings-based metrics, not a change to the growth score. Only where the consensus inputs are missing does the growth metric fall back to forward over trailing EPS, and there an extreme ratio leaves it blank (Limitation 2). Flagged stocks appear highlighted in the DataValidation sheet.

### Factor correlation
A Spearman rank correlation matrix of every metric's sector-relative percentile is computed and written to the Factor Correlation Excel sheet, and pairs above the configured alert level are printed in the run summary. This makes explicit the degree of overlap between metrics – for example, the 6-1 month return's window lies entirely inside the 12-1 month return's (they share five months), and EV-based valuation metrics are structurally correlated. Correlations above 0.6 are highlighted orange; above 0.8 are highlighted red. This transparency allows users to assess the effective number of independent signals.

### Data provenance
Every stock carries three provenance fields: `_data_source` (`quarterly` when the twelve-month flows were built from quarterly statements, `annual` when the quarterly income statement was empty and the latest annual one was used instead), `_metric_count` (how many of the metrics that apply to that stock have a value), and `_metric_total` (how many apply to it: fewer for a bank than for a non-bank). This makes per-stock data completeness visible at a glance, and it is the same count the composite's coverage discount reads. The drilldown also states the date of the balance sheet, income statement and cash-flow statement each figure comes from.

### The workings behind every score
Open any stock and **The workings** section rebuilds its score from the bottom. For each category it lists every metric with a weight: the raw value, the sector percentile it earned, the weight it actually carried for *this* stock (bank weighting, the Piotroski conditional adjustment, and rescaling when a metric has no data all change it), and the points it contributed. The points add up to the category score, the category points add up to the composite, and a coverage discount, where one applies, is shown as its own line. Each metric row opens to its formula, the reported figures behind it (market cap, EBIT, cash flow, prices, and so on), who it was ranked against and where it placed, and a plain note wherever the code does something its name would not suggest.

The page does not ask to be taken on trust. The data run rebuilds every category score and composite from the published weights before it will publish, and refuses to publish a day on which any stock fails to reproduce; `scripts/audit_stock.py` repeats the whole calculation for any stock with code that shares nothing with the scoring engine, reading only the published data file. Since 2026-10-14 it also checks the underlying figures against the companies' own SEC filings: total assets, equity, revenue, net income and operating cash flow are rebuilt from each company's XBRL filing for the same quarters, and every stock's Data Provenance panel says which agree within 2%. Measured that day, total assets agreed within 0.5% for 99.8% of the companies compared, operating cash flow for 98.8% and net income for 94.3%; the larger differences examined were definitions (a bank's revenue, profit belonging to minority shareholders, sales taxes), not wrong numbers (`research/2026-10-14-yahoo-vs-sec.md`). What it still cannot check is a figure with no counterpart in a filing – prices and analysts' estimates – and those are as delivered by Yahoo Finance.

### DataValidation Sheet
The top 10 stocks of the ranking (not the portfolio's holdings) are displayed with their metric coverage count, raw values of twelve headline metrics (EV/EBITDA, FCF yield, earnings yield, ROIC, debt/equity, forward EPS growth, revenue growth, 12-1 month return, volatility, beta, analyst surprise, short interest), price, mean analyst target and number of analysts, for manual spot-checking against external sources (e.g., Bloomberg, SEC filings). The sheet highlights seven types of potential issue: EPS basis mismatches, financial statements older than 165 days, EV cross-validation discrepancies, LTM partial annualization (3-of-4 quarters extrapolated to LTM), channel-stuffing flags (Beneish's receivables index at 1.465 or more), the Beneish M-score flag, and ROIC invested capital held at its floor; each stock's beta overlap with the market is shown beside them. A sector context table shows 25th/median/75th percentile for 8 key metrics in each of those stocks' sectors, enabling quick sanity checks.

---

## Design decisions

| Decision | Why |
|----------|-----|
| **8 factor categories** (Valuation, Quality, Growth, Momentum, Risk, Revisions, Size, Investment) | Captures the 5 Fama-French factors (MktRF, SMB, HML, RMW, CMA) plus momentum and analyst sentiment. Broad coverage reduces reliance on any single factor. |
| **Sector-relative percentiles** (not universe-wide) | A 10x EV/EBITDA is cheap for Tech but expensive for Utilities. Ranking within sectors makes comparisons fair. |
| **Small-sector fallback to universe-wide ranking** | Sectors with <10 stocks produce noisy percentiles. Falling back to universe ranking is more informative than a flat 50th percentile. |
| **Valuation + Quality as the two largest categories** (22% each) | These are the two most robust factors in academic literature. Growth and Momentum get 13% each – they're powerful but noisier. Size and Investment get 5% each as supplementary signals. |
| **FCF Yield as the top valuation metric** (45% weight) | Cash flow is harder to manipulate than earnings. FCF Yield is the purest measure of how much cash a business generates per dollar of value. |
| **Bank-specific metric weights** | EV/EBITDA, ROIC, and D/E are meaningless for banks. P/B, ROE, ROA, and Equity Ratio are the standard bank analysis toolkit. |
| **ROIC excess cash deduction** (cash beyond 2% of revenue, at most 50% of cash) | Deducting ALL cash inflates ROIC for cash-rich companies (e.g. AAPL, GOOG). Keeping 2% of revenue as operating cash provides a more accurate invested capital base; capping the deduction at 50% of cash and flooring invested capital at 10% of total assets stops the denominator collapsing toward zero for the most cash-rich. |
| **ROIC tax-loss handling** (0% tax rate when pretax < 0) | Companies with negative pretax income are in a tax-loss position and would not pay tax. Using the statutory 21% rate would create a fictional tax charge that understates NOPAT. |
| **EV cross-validation** (API vs MC+Debt-Cash) | yfinance has known EV parsing bugs (4x+ discrepancy for some tickers). When the API-provided EV differs from the computed value by more than 10% (25% for Financials), the computed value is used and the discrepancy is flagged. Financials use a wider tolerance because their "debt" includes deposits and other liabilities that structurally diverge from simple EV math. |
| **Momentum skip-month** (12-1 and 6-1, not 12-0) | The most recent month's return tends to reverse. Skipping it improves signal quality (standard in academic momentum literature). |
| **Calendar-based lookbacks** | Using calendar dates (e.g., 182 days ago) instead of fixed index offsets ensures consistent lookback periods regardless of holidays. |
| **Denominator floors** ($0.10 for surprise, $1.00 for EPS growth) | Near-zero denominators produce extreme ratios that dominate rankings. Floors bound the maximum possible ratio. |
| **Outliers flagged, never clipped** (1%/99% tails) | Sector ranking is a rank transform, so clipping cannot change any ordering – it can only create artificial ties and misreport the company's real figure. Extreme values are logged as a data-quality signal instead, which is also how a bad feed gets caught. |
| **Value trap: cheap, and weak on 2 of 3** | A value trap is a cheap stock that is cheap for a reason (Piotroski 2000), so cheapness is required. OR logic (any 1 breach) flagged ~60% of the universe; majority logic tolerates one bad dimension. |
| **Growth trap: high growth, and weak quality or revisions** | Mirror of value trap (Mohanram 2005). High growth is required, so a low-growth stock is never called a growth trap. |
| **Liquidity filter** ($10M daily dollar volume) | Ensures portfolio stocks are tradeable at scale. A stock with no volume figure is excluded conservatively. |
| **Revisions led by the estimate revision** (FY1 revision + Surprise + Beat Score + Target + Short interest) | The 90-day change in the consensus estimate carries the most weight because revisions, unlike surprises, still predict returns in large caps (Chan, Jegadeesh & Lakonishok 1996; Martineau 2022 on the surprise drift's absence since 2006). Earnings Acceleration is computed but unweighted since 2026-10-09. |
| **Momentum regime rule: a cut in the panic state only** | Momentum's crashes cluster after market declines while volatility is high (Daniel & Moskowitz 2016; Barroso & Santa-Clara 2015), so Momentum's weight is multiplied by 0.70 in that state and is never raised. The state is read from the S&P 500 itself, against thresholds fixed in advance from its own long history rather than fitted to this screener's results. |
| **3-metric risk category** (Vol + Beta + MaxDD), dispersion only | Volatility captures total risk, Beta systematic risk, Max Drawdown tail risk. Sharpe and Sortino were dropped from scoring on 2026-09-02: both divide the *same* trailing return by a dispersion measure, so they correlated +0.993 with each other and +0.944 with the momentum signal, but only +0.025 with volatility. They were five metrics in name and three in substance, and the two extras were momentum wearing a risk label. Institutional risk models are built the same way – the Barra US Equity Model's volatility style factors use dispersion descriptors (daily standard deviation, cumulative range, residual sigma), not return/risk ratios. |
| **Quartile-based Excel coloring** | Absolute thresholds (e.g., >80 = green) assume a stable score distribution. Quartile-based coloring adapts to the actual distribution, ensuring roughly 25% of cells in each color band regardless of market conditions. |
| **Trap severity scores** (0-100 continuous) | Binary flags lose information. Severity scores quantify how deep in trap territory a stock is – severity 80 is much worse than severity 20, but both would be flagged as True. |
| **Beta overlap validation** (≥80% required) | Stocks with limited trading history (IPOs, relisted) can produce misleading beta values from sparse overlap with the market index. The 80% threshold ensures the regression uses substantially the same time period as the market. |
| **Channel-stuffing detection** (Beneish's receivables index) | Receivables rising far faster than revenue over the same fiscal year may indicate aggressive revenue recognition; the cut, 1.465, is the manipulators' average in Beneish (1999). The flag is informational (not used in scoring). |

---

## Limitations

Read these before leaning on any number. If you read only three, read 3 (whether the ranking predicts returns), 10 (what the tool is for) and 11 (how the factors behind it have done lately).

1. **Data source:** All data comes from Yahoo Finance (free, unofficial API). Occasional field name changes, rate limiting, or missing data are handled gracefully (the screener records the value as missing and continues), but the data quality is not institutional-grade – individual fields go missing for individual companies, and the screener drops the affected metric rather than guessing at it.

   **Fetch reliability, measured:** the 18 scheduled runs from 2026-09-02 to 2026-09-25 report **0 fetch failures across 9,036 ticker-fetches**. This page previously put the failure rate at 10-25% of the universe per run, attributing it to HTTP 429 rate limiting. That figure dated from the project's launch period and nobody had re-checked it in the months since; *corrected 2026-09-25*. Rate limiting remains possible on a free API, which is why a run that fetches badly is **discarded before publication** rather than shipped: `scripts/check_run_health.py` refuses a run with price coverage below 90%, analyst-target coverage below 50%, or factor dispersion more than 20% below its trailing median. Since 2026-10-22 it also refuses a run that ranks fewer than 490 stocks or leaves more than 2% of the universe unscored for missing data; one where fewer than 95% of prices are dated on the latest NYSE session, or more than 50% are unchanged from the last published run after a session has closed; and one whose ranking breaks from the last published one – a rank correlation below 0.90, more than 8 new names in the top 25, or more than 3 of the top 25 falling below #40 – unless the methodology version changed and the methodology changelog records the change. A number on this site has passed that gate.

2. **GAAP vs. normalized EPS:** Yahoo Finance provides GAAP trailing EPS but normalized forward consensus. For companies with large non-cash charges, write-downs, or unrealized gains (e.g., insurers like CINF), the two bases diverge. Since 2026-10-09 Forward EPS Growth avoids the mix: it sets the next twelve months' consensus against the last four quarters' actual EPS as the same analysts report it, and gives no growth rate at all when those four quarters sum to a loss. Where those inputs are missing it falls back to Yahoo's forward EPS over GAAP trailing EPS, and there, when the ratio is extreme (>2x or <0.3x – the signature of this contamination), `forward_eps_growth` is left blank and its weight is redistributed, rather than scoring a fabricated growth figure.

3. **Point-in-time:** The screener scores the latest available financial data. A backtest that applies today's figures to past dates has look-ahead bias, and for this screener it is large: *measured 2026-10-15*, scoring each month of 2020-2026 on the filings as they then stood, rather than as they stand today, puts **72.5% of stock-months in a different tenth** of the ranking. A research rebuild that reads each month's filings as they were filed now exists (`pit_record.py`, `backtest_v2.py`; `research/2026-10-15-pit-record-validation.md`). It does not set any weight on this page, and nothing it produces will before 2027-02-11. **Tested against history, 2026-10-15:** run on that rebuild over 176 months (2012-2026), the ranking's average monthly rank correlation with the next month's return was **-0.003** in 2012-2019 and **-0.001** in 2020-2026 – indistinguishable from zero – and none of the 28 alternative weightings registered in advance did measurably better (`research/2026-10-15-research-engine-first-batch.md`). That test lacks the analyst inputs and the companies that have since left the index, so it is not the last word – but on public data this ranking has not been shown to predict returns, which is why this page presents it as decision support, not a forecast.

4. **Analyst coverage:** The Revisions category relies on analyst estimate and price target data, which is sparse for some stocks. When individual metrics are missing, their weight is redistributed within the category. When the category cannot be scored for one stock it counts at 50, the sector median; when it is unavailable for most of the universe it is switched off for everyone and its weight redistributes to the other categories.

5. **EPS revisions reach back only 90 days:** the Revisions category *does* include a forward-EPS-consensus-change metric – FY1 EPS Revision (3-month), its heaviest at 48%, live since 2026-09-10. What is still missing is **depth**: yfinance's estimate history covers about 90 days, so the screener can see a recent revision but not whether the trend has persisted over the six-month window in which Chan, Jegadeesh & Lakonishok (1996) measured the effect most strongly. That longer window would require a paid consensus feed (FactSet, Refinitiv I/B/E/S). *Corrected 2026-09-25: this limitation previously said the metric was not possible at all, which stopped being true on 2026-09-10.*

6. **Rebalance frequency:** The model portfolio is a snapshot. It should be re-run at the configured frequency (monthly or quarterly) to stay current.

7. **No covariance / correlation portfolio risk model:** None of the default weighting schemes uses cross-holding correlation. `equal` uses no risk input at all, `score` uses the composite only, and `inverse_vol` uses single-name volatility; none of them accounts for how the holdings move together. Portfolio-level risk may be understated for correlated holdings. An ex-ante covariance-aware risk report (Ledoit-Wolf-shrunk daily-return covariance: portfolio vol, diversification ratio, top pairwise correlations) is now printed in the run summary for transparency, and an experimental minimum-variance weighting exists, but correlation is not neutralized in the default portfolio.

8. **Composite is cardinal; percentile is separate:** The `Composite` column is the cardinal weighted-average of the 0-100 category scores (the ranking key, preserving magnitude/conviction). The `Composite_Pct` column is the universe percentile ("better than X% of stocks"). Do not read the cardinal Composite as a percentile.

9. **Self-improving engine is governed & human-approval-only by default:** The engine can propose factor-weight changes from live IC, but auto-apply is OFF by default (`improvement.allow_auto_apply: false`) and, even when enabled, requires statistical significance (IC information ratio), the correct optimization horizon, an anti-drift cap, and FDR control on candidate-metric activation. All changes are logged with full provenance.

10. **Not investment advice:** This is a screening tool, not a recommendation engine. The output is a ranked list to narrow your research – not a list of stocks to blindly buy.

11. **The published premia behind several categories have been weak since their studies were written:** The Valuation, Quality, Investment and Size categories lean on four well-known factors (value, profitability, investment, size). Rerun on public data in the [Factor Lab](https://calebsmit.github.io/screener-dashboard/lab.html#five-factors), each of them averaged between 0.2% and 0.45% a month over the fifty years to 2013. Since 2014 the value and investment factors have each averaged close to zero, the size factor has averaged below zero, profitability has earned less than it did, and none of the four is statistically distinguishable from zero. That span is too short to settle anything – a factor of this kind needs roughly thirty years to clear the usual bar – but a reader should know the long-run figures are not the recent ones. The screener's weights rest on the long-run evidence.

---

## Running it yourself

```bash
# Run the screener on the full S&P 500
py run_screener.py --refresh

# Run on specific tickers only
py run_screener.py --refresh --tickers AAPL,MSFT,GOOGL,AMZN,META

# Use cached data (no new downloads)
py run_screener.py

# Skip portfolio construction (scoring only)
py run_screener.py --no-portfolio

# Output: factor_output.xlsx (up to 7 sheets, incl. a ReadMe/Disclaimers sheet)

# Run factor-exposure diagnostics on the latest portfolio
py factor_exposure.py --start 2024-01-01 --end 2025-12-31
```
