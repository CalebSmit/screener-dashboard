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

(filled below)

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

Elsewhere the sign differs: in Industrials the 13 stocks with a crude share (airlines, against oil;
chemicals-adjacent names) show Valuation -0.77 and Risk +0.92 against the share, composite -0.16;
in Materials (7) the composite is +0.18. Small samples, quoted only to show that the Energy figure is
not a general property of the method.

**5.3 What this does and does not show.** It shows the ranking's present exposure. It does not show
the exposure is wrong - a cheap, rising, upgraded oil producer may be exactly what the factor
literature says to buy - and it says nothing about returns (rule 4).
