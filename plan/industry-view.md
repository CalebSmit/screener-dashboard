# The industry view and commodity ties

**Owner item, 2026-12-13** (`OWNER_FOCUS.md`). He bought two highly ranked stocks without realising
their prices follow oil; the page gave him no way to know. Version 1 shipped the same night. This
file is the queue for what is left. Evidence and limits: `research/2026-12-13-commodity-ties.md`.

## What exists (v1, 2026-12-13)

- `industry_view.py` - display only. `tie()` is the signed squared partial correlation of a stock's
  weekly move with crude oil's, the market's taken out of both; `attach()` writes `ctx.ot` / `ctx.on`
  per stock, `market.oil`, and the `industries` block (in `dashboard_context.js`).
- Crude oil (FRED `DCOILWTICO`) rides inside `data/market_context.json`, fetched by
  `market_context.build()`. No new published file, no new request per stock.
- Page: `tieNote` (first screen of a tied stock's sheet), `tieCard` and `industryCard` (Before you
  decide), the first item of `ctxBits` (sheet teaser and My Holdings cards), `renderIndustries`
  (home section `sec-industries`), `goToIndustry`.
- Tests: `tests/test_industry_view.py`, `tests/test_industry_view_page.py`. Claims
  `context.oil_tie`, `context.oil_price`, `context.industry_medians`.

## Rules that bind

1. **Context, never score** (settled row "ctx"). No scoring module imports `industry_view` or reads
   `ot`. A tie joins the score only by the route every context signal has: a research note, a
   measured `1m` record at the engine's own observation gate, a changelog entry.
2. **The threshold (0.20, 40 weeks) was set before the flagged list was read and is not tuned** to
   add or drop a name. A different rule is a new rule, argued in a note first.
3. **The page says "moved the same way", never "because of"**, and says a stock without the mark
   can still depend on oil. Do not shorten either away.
4. **No hand-made map of industries to commodities.** A figure a reader can check, or nothing.
5. A new commodity needs a free daily series, the same statistic, and its own look at what it
   flags before it ships. Natural gas spot was tried and flags nothing sensible.

## Queue, in order

1. **First run with the block (Mon 2026-12-14, 02:00).** Read the run's "Industry view:" line and
   the live page. The two published-payload tests in `tests/test_industry_view_page.py` skip until
   then and run in the publish gate after; they were run by hand against a rehearsed payload.
2. **Log the tie per run** in `data/context_log/`, like every other context signal, so its
   stability can be read later (how many flagged names change month to month).
3. **A daily version.** `context_signals.rate_sensitivity` uses ~13 months of daily returns inside
   `run_screener.py`; the same shape for oil has five times the observations. Compare what the two
   flag before switching, and keep one.
4. **Other commodities.** Gold and copper first (miners are unflagged today because only oil is
   measured). Free daily series only; futures-based if spot is as spiky as Henry Hub.
5. **Research (a Monday):** what the literature and practice say about commodity exposure inside a
   sector-neutral score - neutralise, or disclose? Note section 7.
6. **The Industries section:** a "moved together" figure per industry (how much of members' moves
   the industry's median explains), and each industry's median composite - only if a reader can
   act on them; one figure in, one out (owner, fewer words).
7. **Sort or filter the ranking by "moves with crude oil"**, if the owner wants it there.

## Progress

- **2026-12-13 (owner-run):** v1 shipped. 497 stocks measured, 29 at or above 0.20 (16 with, 13
  against); 113 industries. Home page at 375px 4,679px -> 4,781px (one closed section), words as
  loaded 712 -> 723.
