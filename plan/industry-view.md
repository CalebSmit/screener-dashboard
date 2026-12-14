# The industry view and commodity ties

**Owner item, 2026-12-13** (`OWNER_FOCUS.md`). He bought two highly ranked stocks without realising
their prices follow oil; the page gave him no way to know. Version 1 shipped the same night. This
file is the queue for what is left. Evidence and limits: `research/2026-12-13-commodity-ties.md`.

## What exists (2026-12-13: v1, then gold, copper and industry ties the same night)

- `industry_view.py` - display only. `tie()` is the signed squared partial correlation of a stock's
  weekly move with another series', the market's taken out of both; `ties_to()` is the same number
  for every stock at once. `COMMODITIES` lists what is shown: crude oil (FRED `DCOILWTICO`), gold
  and copper (Yahoo front-month futures `GC=F`, `HG=F`).
- `attach()` writes, per stock, `ctx.tie` (`[[commodity, signed share, weeks], ...]`, only at 0.20,
  strongest first), `ctx.io` (share explained by the other stocks in its own industry) and `ctx.ix`
  (another industry at 0.30 that explained more); `market.commodities` (a list, no daily history);
  and the `industries` block, whose rows carry `tie` as `[commodity, +1/-1, count]` when at least
  half the industry is tied one way. All in `dashboard_context.js`.
- The three price series ride inside `data/market_context.json`, fetched by `market_context.build()`
  (`fetch_series` for FRED, `fetch_futures` for Yahoo; each cached under `data/market/`, each may
  fail alone). No new published file, no new request per stock.
- Page: `tieNote` (first screen of a tied stock's sheet), `tieCard` and `industryCard` (Before you
  decide), the first item of `ctxBits` (sheet teaser and My Holdings cards), `renderIndustries`
  (home section `sec-industries`: a commodity table, then sectors and industries), `goToIndustry`.
- Tests: `tests/test_industry_view.py`, `tests/test_industry_view_page.py`. Claims
  `context.commodity_tie`, `context.commodity_price`, `context.industry_tie`,
  `context.industry_medians`.

## Rules that bind

1. **Context, never score** (settled row "ctx"). No scoring module imports `industry_view` or reads
   `tie`, `io` or `ix`. A tie joins the score only by the route every context signal has: a research note, a
   measured `1m` record at the engine's own observation gate, a changelog entry.
2. **The thresholds are not tuned to add or drop a name.** 0.20 and 40 weeks for a commodity were
   set before the flagged list was read. 0.30 for another industry was set from the chance
   arithmetic (the strongest of 69) after 0.20 flagged 362 stocks, before reading which names it
   kept (note section 8). A different rule is a new rule, argued in a note first.
3. **The page says "moved the same way", never "because of"**, and says a stock without a mark
   can still depend on a commodity. Do not shorten either away.
4. **No hand-made map of industries to commodities.** A figure a reader can check, or nothing. An
   industry's mark is a count of its members' marks, for the same reason.
5. **A new commodity** needs a free daily series, the same statistic, at least three stocks at the
   threshold, and must not repeat one already shown. Tried and left out (note section 8): gasoline,
   silver, platinum (repeat crude and gold); natural gas, aluminum, corn, wheat, soybeans (flag
   nothing); lumber (no series). Do not re-propose them as near misses.
6. **A futures bar from a session still trading is not a close** (`commodity_block`: weekend-dated
   bars and bars dated on or after the fetch day are dropped). Every quote says when it was taken.

## Queue, in order

1. **First run with the block (Mon 2026-12-14, 02:00).** Read the run's "Industry view:" line and
   the live page. The two published-payload tests in `tests/test_industry_view_page.py` skip until
   then and run in the publish gate after; they were run by hand against a rehearsed payload.
2. **Log the tie per run** in `data/context_log/`, like every other context signal, so its
   stability can be read later (how many flagged names change month to month).
3. **A daily version.** `context_signals.rate_sensitivity` uses ~13 months of daily returns inside
   `run_screener.py`; the same shape for oil has five times the observations. Compare what the two
   flag before switching, and keep one.
4. ~~Other commodities.~~ **DONE 2026-12-13:** gold and copper; twelve tried (rule 5).
5. **Research (a Monday):** what the literature and practice say about commodity exposure inside a
   sector-neutral score - neutralise, or disclose? Note section 7.
6. **The Industries section:** each stock's tie to its own industry is on its Industry card since
   2026-12-13. Still open: a "moved together" figure per industry in the section itself, and each
   industry's median composite - only if a reader can act on them; one figure in, one out.
7. **Sort or filter the ranking by "moves with a commodity"**, if the owner wants it there.
8. **Shorten the two-commodity card.** Each paragraph repeats "the market's move taken out of both";
   the second could lean on the first. Both sentences are registered claims - edit with their tests.

## Progress

- **2026-12-13 (owner-run):** v1 shipped. 497 stocks measured, 29 at or above 0.20 (16 with, 13
  against); 113 industries. Home page at 375px 4,679px -> 4,781px (one closed section), words as
  loaded 712 -> 723.
- **2026-12-13 (owner-run, late):** gold and copper, and ties to industries. Twelve commodities tried
  under a rule written first; three shown. 36 stocks carry a commodity note (crude 29, gold 5, copper
  5); own-industry share on 385 Industry cards; another industry named on 99. Home at 375px 4,781px ->
  4,760px, words as loaded 723 -> 722.
