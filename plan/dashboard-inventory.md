# Dashboard inventory (as of 2026-10-07, pass 2)

> **2027-01-01, evening (owner-run) - the sheet opens on About, then the analysts' range; Why it ranks here is off the sheet.** Order now: About (+ `#modal-tie`, the commodity note) -> Analyst price targets -> the eight tiles -> The case against -> Second opinion -> How it adds up (folded at every width) -> The workings -> Before you decide -> history and the always-folded three. `#modal-summary` is still rendered and tested but shown only when a case-against row points at it (`goToModal` adds `vf-shown`); its tab carries `hidden`. Do not build a second summary - un-hide this one. My Holdings' shortcut, filter and guide mention sit behind `HOLDINGS_ON_PAGE`.

> **2027-01-01, afternoon (owner-run) - cards, bands, traits on the tiles, a new mark; My Holdings off the page.** All in `_css_visual_first` unless said. **My Holdings is hidden** (`HOLDINGS_ON_PAGE = False`; the section, its nav and palette entries and the sheet's Holdings button; the code and its unit tests remain, four browser tests skip on the flag - finishing the removal is open). **Section tiles are cards** on a darker band: What changed and Track record wide on the top row, the other five in one row (`.sec-grid` is a flex row; an open section takes the row; CSS `order`, the DOM order is unchanged). **Bands**: Leaders and the full ranking sit on `--band-up`, the tiles on `--band-down`; in the sheet every second section is banded. **Stock sheet**: each stands-out/trails trait is printed on its own score tile (`.modal-score-trait`, `is-hi` blue bar, `is-lo` amber, the rest grey; same `traitsOf` rule); the old chip rows stay in the DOM for the claim's tests and are not shown; the 70/30 rule line sits under the tiles. **Notes fold** behind small links (`vfFoldNotes`, `VF_FOLD` in `_js_phone`: chart notes, What changed's paragraph, Industries' method, Reporting's note, the 10b5-1 gloss); the sheet's "which way the scores run" note does not fold (tests). **Industries**: the four commodities are cards across the width. **Market backdrop**: five readings as three and two wide, states as text. **The mark** is a dot distribution with the leader in blue (nav, footer, favicon).

> **2027-01-01, later (owner-run) - the sheet's sentences and the home guide open on request at every width.** `_css_visual_first`: under "Why it ranks here" the lead line and Read with care stay; What drives the score, What changed and Context sit behind "The reasons in words" (`renderSummary` `FOLD_M`, `.summary-more-m`; print shows all). The three-step guide is one line ("New here? How to read this page") with Hide beside it on wide screens. `.case-intro` is not shown. The trap flag in the table is coloured text with no fill. Before rebuilding any of these as always-open text, read the owner's words in `NIGHTLY_LOG.md` 2027-01-01.

**2027-01-01 (owner-run, afternoon): the picture leads.** Owner: "I don't want so many words. Visuals tell a
thousand words", and of the phone's first screen: "Ugly". `generate_dashboard._css_visual_first()`, emitted after
the phone rules. **On a phone the home page opens on the dot chart** (`phoneFoldDist` starts it open; its title
still closes it): date, title (28px), chart, the four figures, then the actions (two buttons, two text links),
the disclaimer and the tested line (amber rule, never hidden). At every width: the hero's description line, the
section tiles' description lines, the leaders' key and the "How it adds up" intro are hidden (`display: none`;
still in the source). Home page at 375px: 4,793px -> 4,916px (the chart is open). Words shown on the home page
at 1440px (text outside tables, six seconds after load): 3,114 -> 2,985.

**2027-01-01 (owner-run): the look was redone - "rules, not boxes".** Owner: "seems sloppy and like an AI made
it... completely revamp it", then "I'm not a fan of these pills". Presentation only (payload byte-identical).
`generate_dashboard._css_revamp()` is a new last layer before the phone rules: the hero figures, the dot chart,
the five leaders, the section tiles, the rankings table and a stock's sheet (score tiles, context cards,
category sections) lose their boxes, fills and shadows and sit under hairline rules; **no pill shapes anywhere**
(`--radius-pill` is 6px; "Stands out"/"Trails" are plain lines of text); a leader's bar is ink and turns accent
only at 70 or more. Across every `_css*` function: sizes snapped to 11/12/13/14/16/20/24/28, spacing to a 4px
grid, radii to 2/4/6/8/12, weight 700 to 600, **no uppercase tracked labels** (50 removed), neutrals moved to one
graphite ramp (text #ededed, not pure white). Pixel-tuned phone rules (row flags, the sheet header) keep their
measured values. Method: the unslop skill's passes (Damir Sokolovsky, github.com/heydamir/unslop, CC BY 4.0).
Not done: `lab.html` and `research.html` still carry the old look.
**Same day: "Analyst price targets" is the first section of a stock's sheet** and the first link in its nav (owner:
"it is near the bottom now, just needs to get moved to the top"); it is no longer folded on a phone (384px there).

**2027-01-01 (owner-run): the second opinion's view is published.** `PUBLISH_VIEW` is true and the branch is merged; the "AI read" button, the view and the sheet section below are on the live page, tracked since 2027-01-01, every card labelled "Early read". The entry below describes them; where it says "switched off", that ended today.

**2026-12-31 (owner-run; the second opinion's view, built and switched off - nothing a reader sees changed;
supersedes "no code in the page loads it yet" below):** with `second_opinion.settings.PUBLISH_VIEW` true the
page gains three things, and with it false (today) none of them is in the page at all (`generate_html`'s
`second_opinion_enabled`). (1) An **AI read** button in the rankings filter row (`#so-toggle`; inside the
Filters fold on a phone). It loads `dashboard_second_opinion.js` once, hides the table, disables Weighting
and shows (2) `#so-view`: the fixed header, "How this read was made", the count and coverage lines, one list
of the 25 in second-opinion order (desktop columns: #, ticker, company, published, shift, three agreement
words, notes; phone: 56 px rows, rank, ticker, name, chip), a flagged block, and a card a name - summary,
bull and bear at equal width, the five parts as -2..+2 strips, agreement with the quant, why it sits here,
how firm, what would change it, what it could not check, what changed. On a phone a row opens its card
under itself and a quote sits behind "Show quote". (3) A folded **Second opinion (AI)** section in the stock
sheet, between The case against and About, for the published 25 only, drawn by the same function (`soCard`).
Every sentence is built in Python (`second_opinion/view.py`) and copied; eight are registered claims
(`second_opinion.*`). The search box gives the button its room (`flex-basis` 170 px), so the filter row is
still one line at 1440 px. Phone heights at 375 px: page 4,789 px off and on-but-unopened; the view itself
about 2,490 px with every card closed; one card with every fold open about 5,190 px. To look at it without
publishing: `python -m second_opinion preview`, then open `data/second_opinion/preview/index.html`.
`tests/test_second_opinion_view.py`, `tests/test_second_opinion_browser.py`.

**2026-12-31 (owner-run; a fourth payload file - nothing a reader sees changed):** `dashboard_second_opinion.js`
(`window.SCREENER_SECOND_OPINION`, keys `so_meta` and `so`) is written by every full run and named by the
page as `SO_SRC`, but **no code in the page loads it yet** - the view is milestone 9 of
`plan/second-opinion/BUILD-ORDER.md`. Until `second_opinion.settings.PUBLISH_VIEW` is true the file is a
907-byte placeholder ("The second opinion is not switched on yet."). Display only: the main payloads and
`signals.json` are byte-identical with and without a read. `second_opinion/view.py`,
`tests/test_second_opinion_payload.py`.

**2026-12-24 (13:00; Reporting soon reads its Last quarter from first paint - nothing a reader sees
changed):** a stock reporting within 14 days of the run carries `lq` (`[date, surprise]`, copied from
`eq4` by `split_detail`; the window is `lq_days`), so opening Reporting soon fetches no detail file -
in earnings season it had fetched all 17 (~1 MB gzipped). `plan/universe-expansion.md` phase 1, step 4;
`tests/test_reporting_last_quarter_copy.py`.

**2026-12-24 (06:00; the detail shard is one file per bucket - nothing a reader sees changed):** the
sheet-only fields ship as `dashboard_detail_<NN>.js`, one per bucket (17 on the 12-24 run), named with
their versions in first paint (`detail_files`); `dashboard_detail.js` is written only for stocks with no
bucket. A sheet fetches its own and its default peers' buckets (one file, ~58 KB gzipped, for nearly every
stock, where it fetched ~1,016 KB); a custom peer and the Reporting soon rows fetch theirs. The page-wide
`data-detail="loaded"` now means every bucket landed - a test waits on `ensureDetail([ticker])` instead.
`plan/universe-expansion.md` phase 1, step 3.

**2026-12-14 (owner-run; researched links - supersedes the tie and card details in the entry below):**

- **`industry_links.json`** (tracked, hand-kept with sources; `industry_view.load_links`): each
  industry's and 119 companies' researched links. In the payload a link is `{d, k, r, w, s, sn}` -
  driver, commodity key or null, role (`sells` / `buys` / `tied`), one sentence, source address, source name.
- **Payload:** `ctx.tie` is now written only for a commodity the stock's links name, at any size, in
  link order. `industries.list[].lk` (the industry's links; `[]` = researched, none found; absent =
  not researched) replaces the count-based `tie` mark; `industries.stocks` (companies set apart; `[]`
  = set apart; listed in `industries.read` too = its own filing read, the card says "No commodity link was
  found in its own filing"; not listed = nothing stated - 2026-12-21), `industries.tied` (companies with a link), `price_only`,
  `researched`. `market.commodities` gains natural gas; its `tied` counts links, not prices.
- **Sheet:** `tieNote(s)` (first screen: "Revenue tied to crude oil and natural gas"), one card
  `movesCard` (`#ctx-tie`, "What moves this stock", every stock with an industry): a row per link
  (`.mv-row`: name, role, bar, share, the commodity's month; then the sentence, a verdict on the
  price, the source link), a row for its industry and for another industry, then - for a company with
  a `sells` link, not a bank - one sentence that its Valuation reads the latest year's flows
  (`sellsValuation`, claim `context.sells_valuation`, 2026-12-14; since 2026-12-16 it names only the
  flows the stock's own score read, from `ctx.vf` / `industry_view.valuation_flows`), the definition folded
  under "How this is worked out" (`.ctx-why`), the caveat always shown. `tieCard` and `industryCard` are gone.
- **Home:** the commodity table's Stocks column counts companies with a link; an industry's row
  carries its links as a tag and, opened, a line per link with its source.

**2026-12-13 (owner-run; commodity and industry ties and the Industries section - the payload as of the
late session; the first version's `ctx.ot` / `market.oil` were never published):**
- **Payload (all in `dashboard_context.js`, built by `industry_view.attach`):** per stock `ctx.tie`
  (`[[commodity key, signed share, weeks], ...]`, only at 0.20, strongest first), `ctx.io` (`[share,
  weeks]` against the other stocks in its industry) and `ctx.ix` (`[industry, share, weeks]`, another
  industry at 0.30 that explained more); `market.commodities` (a list: `k`, `label`, `short`, `unit`,
  `source`, `last`, `date`, `c1m`, `c3m`, `c1y`, `measured`, `tied`); top-level `industries` = `{list:
  [{n, sec, t: [tickers in rank order], r1m, r3m, tie: [[key, +1/-1, count]]}], all: {n, r1m, r3m},
  tie_threshold, ind_threshold, min_weeks, min_others, measured, tied}`. Nothing in `dashboard_data.js`
  changed. The engine applies the thresholds; the page prints what it is given.
- **Sheet:** `#modal-tie` under the Stands out box holds `tieNote(s.ctx)` - "Moves with / against crude
  oil. The score has no input for the price of oil." - a button to the card (`goToTie`); empty for an
  untied stock. Before you decide gains `tieCard` (`#ctx-tie`, tied stocks only) and `industryCard`
  (`.ctx-ind`, every stock with an industry; "See the industry" -> `goToIndustry`). `ctxBits` puts the
  tie first, so the teaser and a My Holdings card carry it.
- **Home:** `#sec-industries` ("Industries"), collapsed like Market backdrop, drawn on first open by
  `renderIndustries` into `#industries-body`: one oil paragraph (`.in-oil`), sectors as
  `details.in-sector`, industries as `details.in-ind` (tag `.in-tag` on a tied industry), members drawn
  when an industry opens (`inMembers`: rank, ticker button, score, one-month move, crude oil; bold at the
  threshold). Tile chart: crude's month beside the two largest tied industries. Nav link and palette
  entry; with ten links "Diagnostics" sits under More at every width. Without the block the section
  says "The industry view arrives with the next data run."
- On a phone the member table is fixed-layout and a long company name ends in an ellipsis. 375px home
  as loaded 4,679px -> 4,781px; words 712 -> 723. `tests/test_industry_view.py`,
  `tests/test_industry_view_page.py`; claims `context.commodity_tie`, `context.commodity_price`,
  `context.industry_tie`, `context.industry_medians`. Queue: `plan/industry-view.md`.
- **Later the same night - gold, copper and industry ties.** The note, card and teaser name every
  commodity a stock is tied to ("Moves with copper and gold", "Moves with gold, against crude oil";
  `tieWords`, card `#ctx-tie`, one paragraph a commodity with its price, unit and date). The Industry
  card adds the share the other stocks in the industry explained (`ctx.io`, from 1%) and, where
  another industry explained more at 30%, names it with a second "See ..." button (`ctx.ix`). The
  section opens with a commodity table (`.in-comm`: price, one- and three-month change, stocks tied)
  in place of the oil paragraph; the member table's last column is "Moves with" (each commodity at the
  threshold, e.g. "+50% copper"; a dash otherwise); an industry's line counts its tied stocks. Tile
  chart: the three commodities' one-month moves. Meta line: "113 industries · 36 stocks tied to a
  commodity". 375px home as loaded 4,781px -> 4,760px; words 723 -> 722.

**2026-12-10 (06:00 session; revenue from the filings):**
- **`kpis.revenue_source`** (`filed_revenue.page_state`): `{"source": "yahoo"}` normally; when the run read
  revenue from the SEC filings because Yahoo served none, `source: "sec"`, `as_of`, `note` (the row
  sentence), `metrics` (the six rows that read revenue) and `left_out` (ticker -> why its revenue is
  empty: the fragment guard, no filing, or - since 2026-12-11, read from the run's own `00_filed_revenue`
  figures - filings with no current revenue in them; since 2026-12-30, a fiscal year but no twelve months,
  `NO_TWELVE_MONTHS_NOTE`: EV/sales and operating margin empty; since 2026-12-30 13:00, two dated
  sentences for a fiscal year that is not the latest filed one - `OTHER_YEAR_NOTE`, the year read and
  the newer 10-K's, and `NO_YEAR_NOTE`, no 10-K for the year the other annual figures are on, each after
  the twelve-month sentence where that is missing too; `filed_revenue.is_page_sentence` accepts exactly
  these). Despite its name `left_out` now also carries stocks whose revenue is filled but a year
  behind. The page writes none of these sentences itself.
  A metric row with no scored value never prints the "Rebuilt from the inputs above" line (2026-12-11).
- With `source: "sec"`: every revenue row's workings carry `.wk-caveat-revenue` "Revenue from the
  filings." (plus the stock's `left_out` sentence); Data provenance carries `#provenance-revenue`; the
  footer's `#foot-src` reads "prices and filings from Yahoo Finance, revenue from SEC filings".
  `renderProvenance` reads the stock from `PROV_TICKER`, set by `renderSheet` (its signature is anchored by five tests). The page's revenue *inputs* come from the run's
  `00_filed_revenue.parquet` (`filed_revenue.overlay`); `00_raw_fetch` stays as Yahoo served it.
  `tests/test_filed_revenue_wiring.py`; claims `drilldown.filed_revenue`, `drilldown.filed_revenue_guarded`.

**2026-12-09 (owner-run, fewer words; and the page says why a run was held back):**
- **The hero's notice explains a missing run.** When a weekday run is overdue the page fetches
  `MORNING_BRIEF.md` (served beside it; `showHeldBack`) and reads its last line, a machine-readable comment
  written by `scripts/write_brief.py` (`run_status`): date, published or not, a kind from a fixed list,
  emptied input keys. The page writes the sentence - "The run of Wednesday, Dec 9 was held back: 4 inputs
  (...) came back empty for every company." - and shows no text from the brief. One overdue run with an
  account is explained the same morning; the "N weekday runs" sentence still needs two. Only over http(s),
  so a browser test stubs the route (`tests/test_page_shell._at(brief=...)`). Claim `page.held_back`.
- **Fewer words (owner).** The stale sentence lost "A new run normally appears every weekday morning";
  the guide is under 100 words (was under 140); the Reporting table's legend is `details.rp-key` ("What
  the columns mean"), opened for print by `preparePagePrint`; its inner paragraph is `.rp-legend`.
  `tests/test_fewer_words.py` is the tripwire. 375px home page as loaded: 4,777px -> 4,755px.
- **"Why it ranks here" is shorter (midday).** `stock_summary.py`: the lead is "Ranks Nth of N, ahead of
  X% of the other N stocks. Composite C out of 100, not a percentile." and names a count only of
  categories that could not be scored and count at 50; the rest are label-and-figure lines ("Top
  contributors:", "Lowest category score:", "Inside Valuation:", "Since Nov 6, 2026 (31 days ago):",
  "Last price ...; analyst target ...", "Ranks 1st of 6 with the 5 closest ... names by market cap.",
  "Reports earnings on ..."). The best peer left the sentence (the peer table has it). "Read with care"
  now says a category with no score "counts at 50, the sector median" where it carries points, and
  "reweighted" only where it carries none. Median 268 -> 192 words a stock.
- **Market backdrop shows the figure and folds the research (afternoon).** A reading card is title, state,
  gauge and `now` (one or two sentences); `details.why-panel.mk-why` "What the research says" holds `why`
  and, for the labor market, the Sahm gloss; it renders `open` when the reading is in the state the
  research is about (`market_context.OPEN_WHEN`: inverted, wide, elevated, triggered). "How this connects
  to the factors" is `details.mk-factors`. Print opens both. The phone's three-line clamp and its "Read
  more" button are gone. `generate_dashboard._market_block` rebuilds the words from the stored numbers
  with `market_context.readings`, so wording follows the code, and ships `now` + `why` (no `text`).
  `tests/test_fewer_words.py` (last four), `tests/test_phone_pass.py`.

**2026-12-08 (owner-run, evening, the phone ranking's first page):** owner - *"Yes, 25 rows"*. Below 760px
the ranking opens on **25** rows, then "Show the next 50" (`PHONE_FIRST = 25`, `PHONE_STEP = 50`, so the
bar counts 25, 75, 125 ...). At 375px the table is 2,901 -> 1,450px and the home page 6,124 -> 4,673px
(5,117 at 320px); 1440px is unchanged. Nothing else about paging moved. **The home page is now short
enough that a fixed scroll offset in a phone test can be past its end** - place a stop from the page's
own height (`tests/test_page_fourth_pass.py`, the Menu button's test, which broke on exactly that).

**2026-12-01 (13:00, a price history that stops early):** a stock whose daily history ends before the day most
stocks' does carries `stock_detail[t].hend` = `{end, mkt, m}` (first paint; 1 stock that day, SNDK; usually none) and
says so, with both days, through one function (`histEnd(s)`): on the eight metric rows measured over the history
(`generate_dashboard.HISTORY_METRICS`), the Trend card, the case against's trend line and Data provenance. Never
scored. `late_histories` is the count, published at 0. `tests/test_history_end.py`.

**2026-12-01 (06:00, the Track record's figures were wrong):** each list is now held to the close the next one
enters at; prices are downloaded whole every run; a list with no day held is `track.pending`
(`{date, entry}`), named in the "Period by period" caption and never a row, a bar or a count. The panel's
method text states the correction with both figures. `research/2026-10-19-track-record.md` section 11.

**2026-11-30 (13:00, a figure the page lacked):** a stock scored on its last fiscal year (`flags.annual_instead`)
now says by how much that differs: "For the twelve months to Sep 30, 2026 its filings give net income of
$134.78B against the $77.67B used here, ..." - appended to "A period behind the filings." in Data
Provenance and to the "Filings" line of Read with care (`filedTwelve(s)`, one function for both). Payload:
`stock_detail[t].filed12` = `{end, ni: [used, filed], ocf: [used, filed]}`, first paint, about 25 stocks, built
by `sec_crosscheck.filed_twelve_months`, never scored. `tests/test_filed_twelve_months.py`.

**2026-11-24 (06:00, a scoring change with its frontend):** the Momentum row "Jensen's Alpha" is now
**"Residual Momentum"** (`residual_momentum`, ratio format, weight 25 unchanged). Its workings line is
the engine's own division, `{rm_sum} ÷ {rm_sd}` (sum of the 11 monthly residuals from 12 months ago to
1 month ago, over their standard deviation), with the 36-month beta (`rm_beta`) and the first month
(`rm_from`) published beside it through `ENGINE_KEYS`; the four `ja_*` terms are gone. The Recent move
card's reversal note now says all three weighted Momentum measures skip the latest month (claim
`context.momentum_skip`). A stock listed under three years shows the metric as missing.
`tests/test_residual_momentum.py`.

**2026-11-23 (owner-run, the phone rows):** owner - *"Yes, simplify rows"*. A phone row in the
ranking carried nine numbers (the composite and eight labelled scores): 450 figures in the first
fifty rows, 80px a row. It is now rank, move, ticker, **the whole company name**, any trap flag
beside the ticker, and the composite - 58px, so the first fifty rows are 4,000 -> 2,900px and the
home page 7,273 -> 6,173px at 375px. Nothing is removed: **"Show the 8 scores"** (`#rows-scores-m`,
phone only, on the line of "What the columns mean") puts the earlier row back exactly
(`.data-table.rows-full`, remembered per device in `localStorage`), and **a list sorted by a category
shows that category's score under the composite** (`data-sortl` on the table, set by
`syncSortLabelPhone` from `tableState.sortCol`; the eight selectors are built from `SCORE_KEY`).
The table is windowed by `--row-h`, so the toggle calls `renderWindow(true)`. Desktop, print and the
row's HTML are unchanged - it is all `_css_phone` / `_js_phone`. A browser test at 375px that reads
a category score off a row calls `tests.phone.show_row_scores(page)` first.
`tests/test_phone_pass.py` (4 new tests).

**2026-11-22 (owner-run, the phone pass):** owner on his phone - *"too much info and it got way too
long and hard to know where to go"*. One rule, phone widths only (`_css_phone`, `_js_phone`, emitted
last; every rule inside `@media screen and (max-width: 760px)` or behind `isPhone()`): **a long part
is a heading that says what is inside it, and it opens with one tap.** Nothing left the page, no
number or sentence changed, desktop and print are untouched (`tests/test_phone_pass.py`, 11).
Measured at 375px, before -> after:

| Surface | Before | After | What folds on a phone |
|---|---|---|---|
| Home, top of the ranking's first row | ~5,000px | 2,687px | the dot chart (`#dist`, its title is the opener; folded by height so it keeps its drawn width) and the guide (`#guide-open-m`) are one line each; leader cards drop the eight bars and the run strip; the seven tiles drop blurb and mini chart; filters other than search and sort sit behind **Filters** (`#filters-more-m`, counts the ones in use - a folded filter is never a silent one) |
| Stock sheet (EXPE) | 9,819px | ~3,500px | How it adds up, The workings, Before you decide, Rank history and Analyst price targets arrive folded like the last three always did (`SHEET_FOLD_M`, once at load - after that the reader's choice stands from stock to stock); every folded heading shows a one-line `data-hint`; score tiles are one line shorter; Why it ranks here folds its "What changed" and "Context" groups behind `#summary-more-m` (**never** "Read with care") |
| Market backdrop, opened | 6,760px | 3,460px | each reading's paragraph shows three lines + "Read more"; the ten charts sit under their three group headings |
| Methodology dialog | 73,020px | 4,956px | every `h2` section folds under its heading, Overview open (its contents rail hides below 900px, so a phone had no way to navigate it); an in-text cross-reference opens its target section first (`methOpenFor`) |

**Before you add a browser test at 375px:** a filter or a panel inside one of those sections is not
in view on arrival. Tap first, as the reader does - `tests/phone.py` (`open_filters`, `open_section`;
both do nothing on a wide screen). `toggleAllWorkings(true)` does not unfold the section it lives in.
The node harnesses run the page script against a stub document, so anything `_js_phone` does at load
must tolerate a bare element (no `closest`, no `classList`).
Not done, deliberately: the KPI row (its Track record tile carries the lesson line), ranking-row
density, and the opened Analytics / Diagnostics / Reporting / Track sections (1,800-2,600px each,
opt-in). **The other two pages got the same rule the same night:** `research.html` 15,518 -> 3,516px
(`research_page.PHONE_CSS` / `PHONE_JS` / `with_phone_reading`: the answer's figures behind one
toggle, six sections fold to their headings, "What this means" and "Limits of the test" never fold;
`tests/test_research_phone.py`) and `lab.html`'s overview 14,249 -> 5,904px (compact experiment rows,
the four sections after them fold with their first sentence kept; `tests/test_lab_phone.py`).
**The Methodology dialog folds at every width since 2026-12-10** (`foldMethodology`, no longer
`phoneFoldMethodology`): the Overview open, every other `h2` a heading that opens, and inside "The 8
factor categories" each numbered `h3` is a heading of its own (`h3.m-acc3`, its elements tagged
`data-msub` and hidden by `.m-folded3`; an element shows only when its section and its category are
both open). A button before the Overview, `.method-all`, is "Open all sections" / "Close all
sections" (`methAll(open)`). The contents rail and any in-text link open what they name
(`methOpenFor` opens the category as well as the section); print lays everything out. Words on
screen at 1440px 15,947 -> 950. The fold's CSS is beside the Methodology's own rules, **not** in
`_css_phone` (whose test keeps that sheet to one media block); the phone's sizes and its sticky open
heading stay there. `tests/test_phone_pass.py::test_the_methodology_opens_to_its_headings_at_every_width`.
**Inside an opened section a long paragraph opens from its own bold lead (2026-12-10, phase 2).**
`METHOD_FOLD` in `generate_dashboard.py` names 21 paragraphs by how their lead starts; the script
(`methFoldPara`) wraps what follows the lead in `span.m-more` and makes the lead a button
(`strong.m-lead`, its chevron on `span.m-tail` so it never wraps alone). Six rules also name the
words that end the first sentence, which then stays on screen. `METHOD_KEEP` names the long
paragraphs that stay whole and why, `METHOD_WHOLE` the sections where nothing folds (Overview,
Limitations), `METHOD_SUBHEADS` the sections whose `h3`s open like the categories (Defensibility; If you run the code, 2026-12-17).
No sentence is rewritten, "Open all sections" opens every paragraph, print shows all. A new
paragraph over 100 words has to go on one of the two lists (`tests/test_overview_reading_order.py`).
**Since 2026-12-10 both folds are at every width** (owner, 2026-12-09 "fewer words"): on
`research.html` the six sections are heading rows on a wide screen too (`PHONE_JS`'s `arm()` runs
always; only the answer's figures, `armAnswer()`, are phone-only), 3,202 -> 778 words on screen at
1440px; on `lab.html` `foldOverview` no longer reads the width and the cards' "What it found" rule is
outside the phone query, 4,638 -> 1,219 words. Names kept (`PHONE_CSS`, `PHONE_JS`) though they are no
longer phone-only. `tests/test_research_phone.py`, `tests/test_lab_phone.py`,
`tests/test_lab_reading_and_access.py`, `tests/test_fewer_words.py`.

**2026-11-06 (owner-run night, the UI audit):** the **insider list** marks where its 90 days end - a
"Before the 90 days" divider (or "Latest trades on file, all before the 90 days") and dimmed older
rows, cut by `insWindowStart` exactly as `summarise_rows` cuts (`tests/test_context_cards_printed.py`);
the **five-year yield panel** drops a month whose filed share count is over 10x from today's
(`valuation_history.SHARE_UNIT_RATIO`; reaches the page with the next data run); the **track record**
marks its last, still-running period (hatched bar, "so far", caption and table; `trPeriodOpen`,
`tests/test_track_open_period.py`) and its period dates wrap rather than truncate on a phone;
**Diagnostics** prints overlap on its own 0-1 scale ("+5pp: 0.82", "Stability moderate (0.77)");
and a rank change of one reads "1 rank". Later the same night: on a phone the **comparison tray** shows
"3 stocks" instead of a clipped chip strip and each **workings row** ends in a chevron (two phone rules
had lost the cascade - found by sweeping every media-query rule against what the browser computes);
a **printed sheet** opens the workings' category tables (`preparePrint`) and leaves the peer search,
remove buttons, Calculation toggles and teaser off paper; **printed rankings** put the five leaders in
one row (`tests/test_page_shell.py` now prints at 1010 px, a landscape page's width).
Last batch: summaries name inputs from the stock's own weight table (`stock_metric_weights`);
`history.last` (a departed name's last rank and date) and `history.renamed` (old symbol -> the symbol
its SEC registrant trades under now) feed search (`notInRunText`), links (`stockFromHash`,
`renamedTo`) and the holdings card; `#sec-...` in the URL opens that section (`openSectionFromHash`).
2026-11-16: the side-by-side's sector label is 10.5px on phones and may break a long word, so four columns never scroll sideways (`tests/test_page_fourth_pass.py`, case `worst`).

**2026-10-29 (owner-run):** context panels' percents keep their sign when they round to zero
(`cPlain`; `tests/test_every_panel_reads_clean.py` opens all ~500 sheets and fails on any
undefined/NaN/signed zero); the methodology glossary spells out its abbreviations; unscored
members are named in search and My Holdings (`unscored`, under "Other payload keys").

**Header, 2026-10-27 (owner):** every section link is shown in full or listed, in order, under a
"More" menu (`_js_page`, priority-plus; re-measured on resize, font load and link visibility).
The "Last updated" line left the bar (the hero and footer state the same time) and the search
shows its icon and shortcut at every desktop width. Before: links clipped at 1024, 1152, 1536, 1680
and 1920 px. `tests/test_header_nav_fit.py` (9) opens the page at seven widths.

**Read this before changing the dashboard.** There is far more in it than a
first look suggests, and the most common failure mode will be rebuilding
something that already exists. Refresh this doc when you materially change the
layout.

Generated from `index.html` (237,952 chars) and `dashboard_data.js`.

**Refresh this file whenever you change the layout.** It went stale on
2026-08-25 because the session that shipped the time dimension could not
edit it - `.claude/` was blocked as sensitive. The plans now live in
`plan/` precisely so that cannot happen again; there is no excuse for
leaving it wrong.

## Club readiness, 2026-10-19 - `plan/club-readiness.md`, `tests/test_club_readiness.py`

A first-year student's walkthrough at 375px (priority 7). Display only, payload byte-identical.
What a later session must know before touching these:
- **"What the columns mean"** (`#score-key`, a `why-panel` `<details>` between the filters and the
  table, closed by default): the composite with the run's median (`kpis.median_composite`), one line
  per category from `generate_dashboard.SCORE_KEY` (direction words; claim `dashboard.score_key`,
  checked against the payload), ▲▼ with the comparison date and noise threshold (`fillScoreKey`, from
  `H`), and the trap rules with thresholds read from `config.yaml` at build (`_trap_rules`; claim
  `dashboard.trap_flag_key`). `openScoreKey(rowId)` opens it from the Trap flags tile's "What a flag
  means" (`a.kpi-more`), the guide's first statement and the palette (`PAL_ACTIONS` entries may carry
  a `keys` string the search also matches). **A category's meaning changes -> change its
  `SCORE_KEY` line and the test's `DIRECTION` row together.**
- **The stock sheet** has one line under the eight scores (`.msr-note`, inside `#modal-score-row`):
  0-100 against the sector, higher adds more on all eight, what high means for Risk, Size, Investment.
- **Flag chips on a phone** read "Value trap" / "Growth trap" through CSS `::after` below 760px; the
  cell's text stays "Value" / "Growth" (`test_dashboard_browser` pins it).
- **A ticker the run did not score** (`notInRunText`, in `_js_table`): the palette, the table's empty
  state and My holdings' add box say "<T> is not in this ranking" and why a stock can be missing. A
  name fragment, or a scored ticker hidden by another filter, keeps the usual message.
- **Side by side below 420px**: company names wrap and score cells tighten so two stocks fit 375px.
- Holdings' rank-change chip prints the date as "Sep 18"; Market backdrop's opening glosses FRED and
  "pp"; `research.html` carries a "Reading the numbers" line (from `research_page.py`).

**Second pass, same day (the first pass's "Open" list):**
- **Phone menu** (`#m-nav-btn` + `#m-nav`, `initMobileNav`/`openMobileNav` in `_js_ux`, CSS at the
  end of `_css_investor`): below 760px a fixed "Menu" pill appears once `scrollY > innerHeight` and
  opens Back to top, Search stocks, Methodology, What the columns mean, then every visible
  `.header-nav` link (read at open, so a new header section appears in the menu by itself). Built on
  open: two elements at first paint. z-index 990 - under every dialog (1000+), lifted above the
  comparison tray by `body.has-tray`; hidden at 761px and up and in print.
- **Score cards** read "7.9 of 22 points" (the category's points of its effective weight, which is the
  most it can add); a category with no score reads "Not scored: no data".
- **Glosses** (`.ctx-gloss`, `.mk-gloss`): implied volatility and put skew under the options table,
  a Rule 10b5-1 plan under the insider pair (SEC source, only when a plan is shown), the Sahm
  indicator under the Labor market reading (`MK_GLOSS`, keyed on the reading's `k`). Each is in its
  claim's `checked_by` (`context.put_skew`, `context.insider_plan`, `context.sahm`).
- **Methodology**: `methodologyRunNote` puts this run's momentum-rule reading after the paragraph
  that states the rule (fallback: before the second `h2`), so the dialog opens on the Overview; the
  Overview no longer names `METRIC_COLS` (`run_screener.build_screener_overview`).
- **Payload, from the next data run**: the weakest-category sentence for Size, Risk or Investment
  below 50 says which way the score runs (`stock_summary.LOW_SCORE_MEANS`, claim `summary.weakest`).

## Ten functional fixes, 2026-10-16 - `tests/test_dashboard_interaction.py`

No number, rank or sentence in the payload changed (payload byte-identical). What a later session must
know before touching these:
- **Section headers are keyboard buttons.** Every `.section-header` (and the drilldown's
  `.collapsible-header`) carries `role="button" tabindex="0" aria-expanded`; the page headers also carry
  `aria-controls="<section>-body"` and each `.section-body` has that id. Enter and Space are one
  delegated listener in `_js_ux` (it also covers `.mover-row`, now `tabindex="0"`). `aria-expanded` is
  kept true to the class by `syncSectionAria` in `toggleSection` plus a `MutationObserver`
  (`watchSectionAria`, called first in INIT), because several paths edit the `collapsed` class directly.
- **A closed section body is `visibility: hidden`**, flipped after the fade by a delayed `visibility`
  transition on the collapsed rule, so it leaves the tab order and the close still animates. The print
  block shows every body (`visibility: visible; transition: none`). Opening is immediate, but a child
  with its own `transition: all` is focusable a frame later - wait on `checkVisibility()` in tests.
- **The holdings add box** works from the keyboard: arrows move through the results
  (`aria-activedescendant`, `.peer-search-item.sel`), Enter adds the picked result, else the exact
  ticker typed, else the first result.
- **My Holdings keeps a saved name this run did not score** (`HOLDING_TICKER_RE`, "." stored as "-") and
  renders it last as an unscored card stating it is not in this run's ranking, with its last rank when
  `history.series` still has one. Only ticker-shaped strings survive a read. `DECISIONS.md` row 5.
- **Fonts never block first paint**: the Google Fonts CSS is `rel="preload" as="style"` swapped to a
  stylesheet on load, with a `<noscript>` stylesheet. Before, a stalled font request held
  DOMContentLoaded past 60 s.
- **The table's change column (`rankDelta`) reads the ~1-month window** (`H.compare.m1`, falling back to
  `prev` only when no such run exists - one window for the whole column), and moves under
  `H.noise.material_threshold` are drawn in neutral ink (`.delta-cell.sub`, no pos/neg). The header
  tooltip names the comparison date and the threshold (`rankDeltaTitle`).
- **Track record tile and section meta** name both benchmarks: equal-weight (RSP) and the S&P 500 (SPY).
- **History**: an opened sheet records `history.state.pushed`; a user close of a pushed entry calls
  `history.back()` (popstate then finds the sheet already closed), a sheet opened from a direct link
  only clears the hash. Three open/close cycles used to leave three dead Back presses.
- **Shortcuts respect the topmost dialog**: "/" does nothing while `topDialog()` is open; Esc closes only
  the sheet when it is on top of Methodology.
- **The context file failing is said, not hidden**: the Context filter's listener is registered in
  `setupFilters`; `ctxFilterState()` disables Uptrend / Downtrend / Insider buying with "(loading)" or
  "(not loaded)" until the file lands or if it fails, while "Reports within 14 days" (main payload) always
  works; Market and Track say "the context data could not be loaded" (`ctxMissing`), not "not available
  for this run". Market/Track toggles are wrapped at script load (`wrapContextSections`).
- **Deep links**: `#stock=BRK.B` resolves to `BRK-B`; a ticker not in the run toasts "No stock T in this
  run" and clears the hash (`rejectStockHash`), on load and on popstate.
- **Footer disclaimer** at full opacity: 5.8:1 (was 4.46:1).

## The investor pass, 2026-10-15 (owner-run, night) - `plan/dashboard-investor-pass.md`

Presentation only (payload byte-identical). What a session must know before touching these:
- **Hero**: title "The S&P 500, ranked on eight factors", `.hero-note` disclaimer; actions are one primary
  button, "How it works", and the two proof pages as `a.hero-link` text links.
  **`#hero-tested`** (2026-11-19) under the disclaimer: the 15-year test's verdict in one sentence, built at
  generation by `generate_dashboard.history_verdict()` from `research/experiments/summary.json` (claim
  `page.hero_tested`), so the bold track-record tile is never the only thing said about performance.
  **Since 2026-11-21 a second sentence follows it** (`hero_tested_line()` = the verdict +
  `screen_verdict()`): what CLAUDE.md 0.15's two pre-registered narrower tests found - whether the top 40
  dodge next month's worst tenth, and 6- and 12-month IC - read by `screen_test_reading()` from
  `research/measurements/2026-11-21-what-the-ranking-is-for.json` and omitted if that run's positive
  control was not seen (claim `page.hero_screen`). The same reading fills `research.html`'s
  `#screen-and-horizon` section (`research_page.purpose_section`, claim `research.screen_and_horizon`).
- **At a glance** (`renderKPIs`): Ranked / Moved materially / **Track record** (`#kpi-track`, filled by
  `contextMetas()` once `dashboard_context.js` lands, "not loaded" on failure) / Trap flags (or the
  momentum weight when the regime rule moved it). Metric coverage lives in Diagnostics.
- **Leading the ranking** (`#sec-top5`, nav "Leaders"): each card's eight scores as a horizontal
  fingerprint (`.t5-fp`, since 2026-10-27; was the column profile `.t5-profile`); a swipe row on a phone.
  **Since 2026-11-05 each card also shows how long it has led** (`leaderRunsHtml` / `leaderRuns`,
  `.t5-runs`): one column per comparable run for the last 20 (`LEAD_RUNS`), height = published rank on a
  #1-#50 scale, filled in the accent where the rank was 25 or better, a dashed line at #25, and the
  caption "Top 25 in N of K runs since D". Claim `history.recent_ranks`.
  **And, since 2026-11-05 (late), what sets it apart, in words** (`traitsHtml` / `traitsOf`, `.traits`):
  "Stands out" names up to three categories scoring 70 or more (highest first), "Trails" up to two at
  30 or less, each as a short phrase in the score key's direction (`TRAIT_WORDS`, e.g. "Stronger price
  trend", "Larger company"); the key under the cards says so. The same strip opens every stock sheet's
  Scores (`.msr-traits`), there with each category's name and published score on its chip, and every
  My Holdings card under its eight scores (`.holding-traits`), and Compare's "What sets it apart" row
  under Composite (`.cmp-traits`, 2026-11-06). Display
  only; `generate_dashboard.traits` is the rule in Python. Claim `dashboard.traits`.
- **My Holdings cards draw where each name has been** (2026-11-05, `holdingPathSvg`, `.holding-path`):
  the published rank in every comparable run on one fixed #1-to-universe scale for every card, a dashed
  line at #25, the end dot coloured only for a change past the material threshold (the movers' rule).
  The line, the change, the composite and the remove button sit in `.holding-end` and wrap as one
  group; on a phone the line spans the card under them. Claim `history.recent_ranks`.
- **Section tiles**: Holdings ... Diagnostics are wrapped in `#sec-grid` - two columns of tiles, each with
  `.sec-meta` (its headline number) and `.sec-blurb`; an open tile spans the row. **Sections that draw
  charts open first and draw second** (the toggle wrappers in `_js` and `initContext`) - a chart drawn
  in a closed tile measures half the width.
- **The full ranking** (`#sec-universe`): score cells carry the heat token since 2026-10-27 (below); until
  then no background and ink that brightened with the score (`--v`). The sector heatmap keeps the ink (`--t`).
- **Stock sheet**: `#modal-score-row` comes **before** `#modal-summary`, and the jump links follow
  (`test_the_drilldown_reads_in_the_order_its_jump_links_promise`); the header adds the last price
  (`.mh-price`, hidden on a phone).
- **First screen at >= 1200px**: `.dashboard-container` is a two-column grid; the hero is column 1 and
  `#kpi-row` a 2x2 in column 2; every other child spans both. A new top-level child spans automatically.
- **Table composite** is a gauge: `<i style="--c:0.714">` on a `::after` track (the fill is `--c` of the track).
- **Section titles are sentence case** (2026-10-16): My holdings, What changed, Reporting soon, Market backdrop,
  Track record, Factor analytics, Diagnostics (formerly "Defensibility & Diagnostics"; same section, `#sec-defensibility`).
- **Company names** are the source's `longName` (full), falling back to `shortName`, which the source caps at
  31 characters (`factor_engine.compute_metrics`; `tests/test_company_name.py`). Display only.
- **Factor Analytics tile** (`#meta-analytics`): filled in `renderKPIs` with the sector carrying the most
  value-trap flags (from `vt_by_sector`).
- **Link previews**: OG/Twitter tags on all three pages; `og-card.png` from `scripts/make_og_card.py` (no live numbers).
- **Lab menu**: experiments grouped by `group` (a field on each `factor_lab.EXPERIMENTS` record): Momentum,
  Value, Quality, Risk, Across the factors. A new experiment needs a `group`.

## The shell, round three, 2026-10-27 (owner-run) - `plan/ui-elevation.md` "Round three", `tests/test_page_shell.py`

Presentation and platform only (payload byte-identical). What a later session must know:
- **`#page-notices`** (inside `.hero-text`, after `.hero-note`) is where the page talks about its own loading:
  `#load-wait` (static, shown by an inline timer 4 s after the shell parses if `window.SCREENER_DATA` has
  not arrived), `#load-fail` (`showLoadFailure(kind)`, kinds `offline` / `network` / `broken` / `empty` /
  `render`), `#stale-note` (`showStaleness`) and `#ctx-fail` (`showContextFailure`, with a working Try again
  that re-runs `loadContext`). `:empty` hides it. All in `_js_page` / `_css_page`.
- **A failed payload sets `html.data-failed`**, which hides every section of `.page-main` except the hero, the
  guide, the header nav, search, the hero's buttons and the Menu pill. The data `<script>` carries
  `onerror="window.SCREENER_DATA_FAILED = true"`. INIT is wrapped: a drawing exception shows the `render`
  notice **and is rethrown**, so `pageerror` checks still see it - do not swallow it.
- **`runInstant(ts)`** reads `kpis.run_timestamp` as US Central wall time (`RUN_ZONE`); the hero eyebrow and
  footer use it. `new Date(run_timestamp)` is wrong outside Central - never use it for a time of day.
- **The priced session** (2026-11-06, `pricedSession()` / `generate_dashboard.priced_session`): the hero
  eyebrow and the footer add "prices at the Nov 4 close" - the `stock_detail[t].price_date` most stocks
  carry, ties to the later one, plus "for N of M stocks" when not all do. On a phone it takes its own line
  (`.eb-px`). The run's own time never said how old its prices were. Claim `dashboard.priced_session`.
- **`runStaleness(ts, now)`** counts weekdays after the run date whose run was due (14:00 UTC); the notice
  shows at >= 2. Claim `page.freshness`. The data loop publishes on NYSE holidays, so it is weekdays, not
  sessions - do not swap in the NYSE calendar.
- **Fonts:** `'Inter Fallback'` (four `@font-face`, local Arial / Arial Bold with size-adjust and Inter's
  ascent/descent) sits between `'Inter'` and `system-ui` in all three font tokens. Re-derive the numbers with
  a canvas measure of the page's text (`plan/ui-elevation.md`) if the Inter version Google serves changes.
- **Print, no sheet open:** `preparePagePrint` / `restorePagePrint` on before/afterprint build **every**
  filtered row (`window.PRINT_PAGE_ON` makes `renderWindow` stand still meanwhile), add `#print-caption`, set
  `html.print-page`; the `@media print` block in `_css_page` undoes the phone's card rows (the printed page is
  laid out at the paper's portrait width) and hides collapsed sections. The sheet's own print path
  (`preparePrint`, `html.print-sheet`) is untouched and wins whenever a sheet is open.
- **New root files (source, not generated, not data artifacts):** `404.html` (hand-written; links rooted at
  `/screener-dashboard/`, rewritten to `/` elsewhere), `manifest.webmanifest`, `icon-180.png` /
  `icon-192.png` / `icon-512.png` / `icon-maskable-512.png` (made by `python scripts/make_icons.py`). No
  service worker, deliberately.
- **Discovery files (2026-11-17, `plan/site-discovery.md`):** `sitemap.xml` and `llms.txt` (hand-written, root);
  every page carries `<link rel="canonical">` equal to its `og:url` (`/` for both `index.html` and
  `dashboard.html`), the dashboard one `WebApplication` JSON-LD block whose description is the meta
  description, and the research page's `<title>` matches its `<h1>`. `tests/test_site_discovery.py`.

## The page, round two, 2026-10-27 (owner-run) - `plan/ui-elevation.md` "Round two", `tests/test_page_round_two.py`

Presentation only (payload byte-identical). What a later session must know before touching these:
- **`<main id="main" class="page-main">`** wraps the hero through the rankings; the header, the dialogs, the
  Menu pill, the compare tray and the footer stay outside it. The >= 1200 px two-column grid lives on
  `.page-main` (hero and KPIs in its row 1); a rule written as `.dashboard-container > .section` no longer
  reaches the sections - write `.page-main > .section`.
- **The rankings window shifts** (`shiftWindow` in `_js_table`): a scroll keeps the rows that stay and adds or
  removes only the edges; `renderWindow(true)` - every sort, filter, profile, resize, row-height or
  column-count change - still rebuilds. `winTotal` / `winH` / `winCols` force the rebuild when they change.
  A row's DOM node now survives scrolling, so never hang per-render state on a row element.
- **Rankings header** background is `--bg-elevated` (AA for muted labels); the rank-change column is headed
  **"Move"** (`#th-rank-delta`, 56 / 52 px, 4 px padding) and the score key's row reads "Move ▲ ▼".
- **Links inside sentences are underlined** (`.tr-caveats a`, `.score-key a`, `#modal-context a:not([class])`).
- **Methodology formulas wrap** (`.methodology-body pre { white-space: pre-wrap }`) - nothing in the dialog
  scrolls sideways; the source text is unchanged. **In-page links in the methodology** go to their heading
  (`methodAnchorClick` / `methodSlug`, bound once in `hydrateMethodology`; TOC links carry `data-m` and are
  left to `goToMethod`).
- **`#correlation-heatmap`** is a named, focusable region (it scrolls on a phone).
- **Phone sector table** (`#sector-matrix`, <= 760 px): one card a sector via CSS grid; every cell carries
  `data-l` (column name), the composite cell `.sm-comp`. Desktop is a table as before.
- **Diagnostics tile**: its chevron is pinned to the title's line (`#sec-defensibility > .section-header`).

## The page, fourth pass, 2026-10-27 (owner-run) - `plan/ui-elevation.md`, `tests/test_page_fourth_pass.py`

Presentation only. What a later session must know before touching these:
- **Phone rankings are paged**: below 760 px the table shows `PHONE_FIRST` (25, since 2026-12-08; it was 50)
  rows of `tableState.filtered`, then `#table-more` ("Show the next 50" / "Show all N", `PHONE_STEP`). `shownRows()` is the count the window renders and
  `aria-rowcount` reports; `sortTable` resets it (so every filter, sort and Weighting change does);
  `focusTableRow` extends it when the arrow keys walk past it. **`tableState.filtered` is still the full
  list** - the sheet's stepping, deep links and the analytics links read it. Desktop is unchanged.
- **The table is one tab stop** (roving tabindex, `rovingT` / `syncRoving` in `_js_table`): the focused row,
  or the first rendered row when that one scrolled out of the window, has `tabindex=0`; the rest `-1`.
- **Spacer rows span the shown columns** (`visibleCols`, recomputed per render and forcing a re-render when it
  changes). Spanning all fifteen while Sector is hidden (< 1180 px) gave the fixed-layout table a phantom
  column. **761-1300 px** carries tighter column widths; **<= 900 px** hides the company column (the ticker
  cell's `title` names it).
- **The dot picture is a keyboard slider** (`#dist-plot`, `role="slider"`, `tabindex=0`): `DIST.order` is the
  dots left to right, `DIST.ki` the current one, `distKey` / `distSetAria` / `distText`. A pointer click sets
  `DIST.ki` too. `.dist-foot` names the axis and, on keyboard focus only, the keys.
- **Reporting soon on a phone** puts Last quarter and Insiders under the name (`.rp-m`, below 640 px).
- **Side by side below 480 px** is a grid per row with the category name as a caption row (`--n` columns).
- **Phone filters**: Weighting and Sort by span the row.
- **Phone Menu pill** tucks (`.tuck`) while scrolling down; `hidden` still means "header in view".
- **Track record tile**: when `D.track.excess.t` is below two the heading becomes "Track record: too
  short to judge" and the `.kpi-caveat` ("It cannot yet tell skill from luck: N standard errors...")
  sits **above** the return (since 2026-11-21, 0.15 answer D; before that it sat under the sub-line).
  Claim `context.track_luck`; `tests/test_page_fourth_pass.py` pins the order.
- **My holdings**: `.holding-remove` has an `aria-label` and a 32 / 44 px target.
- Desktop table header "Trap flags" is now **"Flags"** (tooltip unchanged).

## The UI elevation, the page, 2026-10-27 (owner-run) - `plan/ui-elevation.md`

Presentation only (payload byte-identical; `scripts/rebuild_page.py`). The page's own layer is
`_css_page()` (emitted last) and `_js_page()` (after `_js_context`), so it is in two places, not spread
through the older blocks. What a session must know before touching these:
- **Type**: `--font-display` (Newsreader) on the hero title, the wordmark, `.dist-title`, every section
  and tile title, the guide's three statements, the Methodology and Side-by-side dialog titles and the
  methodology's `h2`s. Figures, labels and controls stay Inter.
- **The whole ranking, one dot per company** (`#dist`, between `#kpi-row` and the guide): a unit histogram
  of the published `Composite`, built by `renderDist()` after first paint as **one SVG of a few paths**
  (`#dist-plot *` < 40 nodes). Blue = rank <= 25, amber ring = a trap flag, dashed line = the engine's
  `kpis.median_composite`, the published #1 labelled. Hover names a dot (`DIST.tip`), a click opens its
  sheet. Redrawn on a width change. `tests/test_dashboard_page_ui.py`.
- **Tile charts** (`renderTileViz()`, one `.tile-viz` per tile header, hidden once the tile opens): What
  changed = movers counts as shares of N; Reporting soon = companies per day for 14 days (first 7 solid);
  Market = curve, VIX and inflation at FRED's `pct_10y`; Track record = the three published totals;
  Factor analytics = `vt_by_sector` rates; Diagnostics = each weight's `avg_jaccard` against the 0.85
  line; My holdings = each saved name's rank on 1..N. Each is drawn from a published number, never a new one.
  **Since 2026-11-06** the Diagnostics bars at or above 0.85 are marked (`.tv-stab i.ok`) under a caption
  saying what the bars are and how many reach the line (claim `dashboard.stability_tile`; on a 0-1 scale
  0.70 and 0.86 were a few pixels apart and the tile said nothing), and the What changed tile ends with the
  panel's last-run figures, "Since the last run: S&P 500 -4.4%, rank correlation 0.987 (typically 0.996)"
  (`changedTilePulse()`, `.tv-pulse`; claim `history.tile_pulse`).
- **Heat**: `.data-table td.sc` background `rgba(57,135,229, 0.03 + 0.25 x score/100)`, ink unchanged.
- **Phone rankings**: a 9-column card, `--row-h: 80px` (was 96): rank over its move in column 1, the
  name and composite on line 1, the eight shaded scores on line 2; a flag takes half the name's width (`:has`).
- **Open sections are uncapped** (`.sec-grid > .collapsible-section:not(.collapsed) > .section-body`):
  the collapse rule's 5,000px cap cut Reporting soon off at ~60% of its 7-day list. Only closed bodies
  carry the cap. Reporting's day headings are sticky on desktop.
- **Track record figures** share one row (`auto-fit`); **Market readings** flow in CSS columns.
- The static `#gen-time` label converts the run's local `start_time` to UTC (it printed 02:00 CDT as
  "02:00 UTC"); the committed page keeps the old string until the next full run.

## Added 2026-10-15 (owner-run, night) - the evidence and the lab, one click from the top

- **`research.html` - "Has it been tested?"** A companion page (like `lab.html`), **generated** by
  `research_page.py` from the research engine's ledger whenever `python v2_experiments.py report` runs:
  the ranking's mean monthly IC per era, every pre-registered alternative against it (a dot plot with
  the detectable band), the trading bot's rule, the months of record needed to prove an edge, what is
  and is not supported. `tests/test_research_page.py` (committed page = regenerated page; numbers =
  `summary.json`; no advice terms; links resolve).
- **Hero buttons:** "Has it been tested?" and "Factor Lab" beside "Browse the rankings" and "How it
  works" (a 2x2 grid under 760px). Not in the header: at 1440px the section nav already fills its row
  (measured: scrollWidth 739 = clientWidth 739), and two buttons there cut "Track record" off.
  Also in the footer links and the search palette; the track record's caveat links the long test.

## Added 2026-10-09 (owner-run)

- **Weighting selector** on the rankings table (`#filter-profile`): Balanced (published) / Value /
  Growth / Momentum. Rankings for each come from `D.profiles` - computed at build time by the engine
  (`generate_dashboard._profiles_block`), never reweighted in the page. Under a non-published
  weighting a note (`#profile-note`) states the weights and that the sheet is Balanced, and the
  Delta column is blank. `tests/test_investor_profiles.py`, browser test in
  `test_dashboard_navigation.py`.
- **What Changed overview** (`#changed-overview`): two or three build-time sentences per baseline
  from `history.overview` (`run_overview.py`, claim `history.run_overview`). **2026-11-05:** beside it,
  **What moved the scores** (`#changed-shares`, `renderChangedShares`) draws the same published
  `shares`, all eight, largest first, the three fundamentals (`run_overview.FUNDAMENTAL`, written in as
  `CHG_FUND`) in the accent. `tests/test_story_visuals.py`.
- **The market and the ranking side by side** (2026-11-05, `#changed-pulse`, `renderChangedPulse`): above
  the overview, the S&P 500 total-return index's move between the closes the two runs were priced at
  (`history.compare[k].market`, from the run's own `market_closes.json`; red for a fall, green for a
  rise) and the two rankings' Spearman rank correlation on a 0.80-1.000 gauge, with the median
  consecutive-run figure in words (`history.overview[k].rho` / `rho_typical`). The overview carries the
  same two numbers as a sentence. No market figure for a run without a start time (snapshots before
  2026-10-20) or one started mid-session. Claim `history.market_move`.
- **Column tooltips** for the six weighted categories fill their weights at load from
  `D.weights.profiles` (`weightList`) - no weight is typed into the page any more
  (`tests/test_header_weights.py`).
- **Workings additions:** beta, Jensen's alpha and volatility now print exact equations
  (engine-published inputs); the three surprise metrics show their four quarters (`eq4`);
  earnings variability (a weight-0 candidate) shows its five years of ROE (`roe5`).
- **Labels:** "6-1M Return", "Max Drawdown (13M)". **Company Snapshot** "YoY" lines compare periods
  exactly a year apart and say which; its EBITDA is the engine's.
- **My Holdings** cards carry the drilldown's context line (trend, options, insiders - `ctxBits`, shared
  with the teaser), re-rendered when the context file lands; the composite tooltip no longer calls the
  composite "a universe percentile" (false since Phase 13).
- **Context panel** research sentences scoped and dated (Faber on indices; Lehmann weekly; XZZ
  1996-2005). **Track Record** caveats name picks the price source no longer serves.
- **Trap flags narrowed to what they name** (no surface change): a value-trap flag now requires the
  cheapest 30% on Valuation, a growth-trap flag the top 30% on Growth. The KPI card, table column,
  Analytics trap chart, Top 5 exclusion and holdings badges read the same two booleans, so all of them
  follow (122/125 -> 43/74 on the morning run). `research/2026-10-09-trap-flags.md`.
- **Against its own five years** (Before you decide, after Recent move; `vhCard`): earnings yield
  and FCF yield at each of the past 60 month-ends from SEC filings, today's percentile in that range,
  a chart with the median dashed. Payload `ctx[t].vh` (`valuation_history.py`, ~456 stocks, +0.25 MB
  to the context file); claim `context.valuation_history`; `tests/test_valuation_history.py`.
  `research/2026-10-09-valuation-vs-own-history.md`.

## The context layer (2026-10-08) - `plan/context-layer.md`

Context is **shown beside the score, never in it** (CLAUDE.md settled row "ctx").

- **Before you decide** - a drilldown section (nav link after The workings) with a one-line teaser
  under "Why it ranks here": **Trend** (weekly price chart with the 50- and 200-day averages, distance
  from each, 52-week range), **Recent move** (5 days / 1 month vs sector median / 3 months, volume
  ratio, a reversal note past +/-15%), **What options imply** (expected move = ATM straddle / the stock's
  price in the same quote response - published as `osp` and printed as the divisor since
  2026-11-03, and a move without one is withheld (`onsp`), with the ATM volatility and the skew,
  which are measured from the same price - on the expiry after the next report, ATM IV vs realised, put skew, put/call OI; since
  2026-11-24 it says whose implied volatilities they are (`ois`: the source's own field today, our
  QuantLib inversion of the mids once `context_signals.PUBLISHED_IV_CONSTRUCTION` flips), and a
  reading built the other way is withheld (`oniv`) - ours is recorded beside it as `_ctx_opt_own_*`
  in the context log, not published; it names the session
  the quotes came from where that is not the run date, and counts days to expiry from today -
  `_ctx_opt_quote_date`, payload key `oqd`. Three ways it says "no number", each meaning something
  different: `quotes-closed` - the run fetched at an hour when the source serves no quotes and the
  after-close cache has nothing recent for this stock (2026-10-09); `stale-quotes` - quotes came back
  but the at-the-money bid/ask were missing or too wide; `no-chain` / `no-atm` - no usable chain at
  all), **Insider trades** (90-day open-market buys and sales, cluster flag, the last five
  trades, link to the SEC filings), **Sensitivity to interest rates** (return per +1pp in the 10-year,
  with R-squared and the sector median). Payload `stock_detail[t].ctx`, rendered by `renderContext()`
  in `_js_context()`.
- **Market Backdrop** (`sec-market`, collapsed) - readings for the yield curve, credit spreads, VIX,
  inflation and the Sahm indicator, each naming its rule or source; ten FRED series with value,
  1m/1y change and 10-year percentile; each sector's median rate sensitivity; three factor notes.
  Payload `market` (from `data/market_context.json`). **2026-11-05 (owner request, visuals):** each
  reading carries a **gauge** (`mkGauge`) - the zones its word comes from, today's value on them and
  the ten-year median, drawn from `market_context.READING_BANDS`, the same table that chose the word
  (written into the page at build as `MK_BANDS`; never a second copy of the cuts). The ten series sit
  in three groups (Interest rates, Risk appetite, The economy) and each card has a **3-year chart**
  (`mkChart`: area, ten-year median line, zero line with the inverted part shaded for the two curve
  spreads, the 2% goal for CPI, hover/drag tooltip by week) and a **ten-year range bar** with its low
  and high at the ends and the median at the middle. The sector rate chart says which side is "falls
  when yields rise". `tests/test_market_backdrop_visuals.py`.
- **Track Record, 2026-11-05:** a **Period by period** strip under the chart (`trackLeadBars`): one bar
  per holding period, top 25 minus RSP, green exactly where the record counts it ahead (`top > RSP`),
  captioned with the published `beat_rsp of periods_compared`. The caveats now show two sentences (the
  standard errors and that the record does not set the methodology); the method notes fold into **How
  the record is measured**. `tests/test_story_visuals.py`.
- **Track Record** (`sec-track`, collapsed) - the ranking's top 25 vs RSP and SPY since the first
  comparable run, the top fifth vs bottom fifth view (in percentage points), every holding period
  (with a "Traded" one-way turnover column), changelog-entry ticks on the chart, and the caveats.
  No current holdings. Payload `track` (from `data/track_record.json`). **2026-10-19:** six stats
  (adds "Traded at each rebalance"; "Periods ahead of RSP" is set against a coin toss); the caveats
  state the day-by-day lead in standard errors and the years to two, which runs entered a day late
  because they were made after the close (`after_close`) or cannot be timed (`untimed`), the
  turnover and the break-even cost per dollar traded, and that no return is annualised; the opening
  says it is a model record with no money invested. Month count from one `trMonths()` for panel and
  tile. Every sentence is a claim (`context.track_record`, `context.track_luck`,
  `context.track_turnover`; `tests/test_track_record_claims.py`;
  `research/2026-10-19-track-record.md`). The new payload fields arrive at the next full run; the
  panel renders without them until then.
- **Context filter** on the rankings: uptrend, downtrend, insider buying in 90 days, reports within 14
  days. It filters; it never reorders or rescores.
- **Reporting Soon** (`sec-reporting`, collapsed, nav "Reporting") - every scored stock whose next
  report (`stock_detail[t].earn.d`) falls within 7 or 14 days **of the run date**, grouped by date and
  ordered by date then rank - **never by the size of the expected move**. Scope: all / top 100 / My
  Holdings. Columns: rank, composite, options-implied move where the chosen expiry spans the report
  (from the context file; "..." until it loads), insiders who bought in 90 days; "est. date" and
  "held" tags. Rows open the sheet. Rendered on first open (`renderReporting`, in `_js_context()`);
  the header meta counts both windows at load. It closes the north-star gap-4 residual "which of my
  candidates report this week". `tests/test_dashboard_navigation.py::test_reporting_soon_is_a_calendar_not_a_leaderboard`.
- **Insider trades from the SEC** (2026-10-08 late): each trade's date links to its Form 4; a sale made
  under a Rule 10b5-1 plan carries a **plan** tag and the sales total states the share on pre-set
  plans; the note names the source (SEC, or Yahoo as a per-stock fallback with "no plan flag").
  Counts are **officers and directors**; 10%+ holders that are neither get their own line and stay
  in the trade list (`insider_activity.holder_only`).
- **Its own file.** All of the above ships in `dashboard_context.js` (`window.SCREENER_CONTEXT`), loaded
  after the page is usable and merged into `D` by `loadContext()`; `dashboard_data.js` carries no `ctx`,
  `market`, `track` or `ctx_weeks`. Anything that reads them must wait for `CTX_LOADED`.

## Final state, 2026-10-07 (the redesign is CLOSED - see `plan/dashboard-redesign-master.md`)

Last owner-run pass, on top of everything below:

- **Shell:** brand mark (SVG, also the favicon), real `<title>` and meta description, content
  centred at 1360px with 32px gutters, a **page title block** ("Factor rankings", data date as the
  eyebrow, two actions: Browse the rankings / How it works), then the **stat strip** - four cells
  that say something: stocks ranked, **moved materially** (n up / n down since the comparison run,
  beyond the measured noise threshold), trap flags (value / growth), and **this run's momentum
  weight** with the volatility rule's adjustment; then the first-visit guide; then Top 5. A footer
  with brand, data date, Methodology / Keyboard shortcuts / How to read this, and the disclaimer.
- **Loading:** `dashboard_data.js` is preloaded in `<head>` and executed at the end of `<body>`,
  so the shell paints first; placeholder cards hold the KPI and Top 5 space. LCP at 10 Mbit/s
  4.8 s -> ~0.3-1.1 s. A tiny `id="guide-early"` script in `<head>` hides the guide before first
  paint for a reader who dismissed it (tests expect exactly one bare `<script>` block).
- **Rank History** is an SVG chart (`rankChartSvg()`): rank over every comparable run, rank 1 at
  the top, the **+/- material-threshold band** around today's rank labelled "ordinary run-to-run
  variation", hover for date and rank; the category changes sit in two columns beneath.
- **History consistency:** `history.build_history` lets the run being published define its own
  date's point even when a same-day snapshot is on disk (it showed a rank 1-3 off for 284 stocks).
- **Keyboard:** Up/Down/PageUp/PageDown/Home/End walk the windowed rankings table; focus is trapped
  in every open dialog (sheet, palette, compare, shortcuts, methodology).
- **Accessibility:** `--text-muted` is `#8e8c86` (was `#898781`, 4.4:1 on raised surfaces).
- **Holdings:** the Concentration block is a `<details>` with a one-line summary; category labels
  shorten below 400px. **Price targets:** marker labels above the bar, range labels below.
- **Narrow screens:** analytics and diagnostics cards no longer run off 375/320px screens;
  the sensitivity table drops its Jaccard bar column on phones (since 2026-11-19; it dropped the
  weight column before), keeping Weight beside **Drives** - each category's share of the composite's
  spread (`D.variance_share`, `generate_dashboard.category_variance_shares`, display only); the
  correlation grid scrolls.

## Top-level views (as rebuilt 2026-10-07)

| Section | Contents |
|---|---|
| **Top bar** | Sticky, full-width: product name, data date, jump links to every section (`goToSection()` opens a collapsed one first; **scroll-spy lights the one you are in**), a **Search stocks** button (the palette, below), Methodology. **The Refresh Data button is gone** - it opened an `EventSource` to `localhost:7720` and could only ever work on the owner's machine (`refresh_server.py` still exists for local use) |
| **First-visit guide** (pass 2; rewritten 2026-10-27, round 2 docs pass) | A first visit's path in three steps, one per column of the existing grid: **Start with the ranking** (the composite, the eight sector-relative scores, which way they run, and the key), **Open a stock** (Why it ranks here, The workings, a trap flag changes neither score nor rank), **Compare and follow** (the sheet's Compare and Holdings buttons, My holdings, and a link into Methodology's summary). Dismissed once per browser (`screener_ux_guide_done`); reopened from the palette. `tests/test_overview_reading_order.py::test_the_guide_walks_a_first_visitor_from_the_ranking_to_one_stock_to_following_it` holds the order, the names it uses and its length (under 140 words) |
| **Stat strip** | One bar, four cells: universe, value-trap flags, growth-trap flags, **metric coverage** (average, on the applicable basis) |
| **Top 5 Stocks** | Five cards in a grid (three across below 1100px, stacked on a phone): rank and sector, ticker and composite, the eight categories as a 4x2 aligned strip. Reads `table_data` directly, excluding trap-flagged names |
| **Full Universe Rankings** | The workhorse. Scrolls **with the page**; header row sticky below the top bar; **windowed rows** (only what is on screen plus a margin is in the DOM; `renderWindow()`, fixed `--row-h`); score cells tinted by value; designed filters (search with `/` shortcut, sector, trap flags, composite minimum, clear); flags as words, blank when none; phone: each row is a 96px card and a "Sort by" select replaces the header. **Section order is pinned by tests: Top 5, What Changed, then this** |
| **My Holdings** | Unchanged in behaviour (every property in the section below is still pinned). The seven cited rationales moved behind "Why this panel works this way". Pass 2: names can be added from any drilldown (**Add to Holdings**, or `H`); cards de-boxed (no per-category accent rules); the collapsed header previews the saved tickers |
| **What Changed** | Five movers each way, "Show all N" for the rest; footnote behind "How to read this". The collapsed header previews "N up, M down materially since <date>" |
| **Factor Analytics** | **Where each sector scores** - a sector x category matrix (median or average, one hue, shading relative within each column; the old bar chart was flat at ~50 for every sector; **2026-11-05:** each factor's single highest sector is marked in the accent and its single lowest underlined, with a key - a tie marks nothing) and **Trap Rate by Sector as HTML bars** (pass 2; rate and "n of N" printed on each row - the Chart.js canvas clipped sector names, and **Chart.js is no longer loaded at all**). **A matrix row or a trap bar filters the rankings table** to that sector (and flag) and scrolls to it |
| **Defensibility & Diagnostics** | Same two analyses; the correlation heatmap is one hue by magnitude with pairs above 0.7 outlined; status colour is only a dot. Its **Metric Coverage** card is the mean of each stock's published `cov.n / cov.of` (`generate_dashboard.average_weighted_coverage`, claim `drilldown.avg_metric_coverage`, payload flag `data_quality.coverage_basis: "weighted"`); until 2026-10-16 it averaged a legacy 18-metric list (95.5% against the engine's 98.9%) |
| **Methodology** | Reading surface: contents rail built from its own headings, ~72-character measure. **Opens on a summary since 2026-10-27**: the Overview's first sub-sections are *If you read nothing else*, *How to use it* and *What it cannot do* (pointing into the Limitations by number), then *What it measures* and *In seven steps* (moved from the end, where it published as one run-on paragraph); the second `h2` is a glossary, **Words this page uses**. The Limitations open with the three to read first. `tests/test_overview_reading_order.py` (claims `overview.at_a_glance_flags`, `overview.at_a_glance_tested`, `overview.glossary`) |

The **stock drilldown** (`openStockDetail`) is a **side sheet** (a bottom sheet on a phone) with a
fixed identity header (ticker, company, sector, rank, composite), a **toolbar** (previous / "N of M" /
next, Add to Holdings, Compare, Copy link), jump links (scroll-spied), and a body that scrolls.
**Pass 2 reordered the body to match its jump links** (they used to skip four sections). In order:
**Why it ranks here** (headline, then grouped: what drives the score / what changed / context /
read with care), About, the score cards (composite banner + 4x2, each with its own bar; a card
opens its workings), **How it adds up** (was "Score Contribution Breakdown": category points as a
quiet ledger, the coverage-discount line when one applies, the composite; each row opens its
workings), **The workings** (was "Category Details"; now with **Download as CSV**), Rank History,
Analyst Price Targets (de-boxed stat row), Company Snapshot (de-boxed), Sector Peers (**no
green/red verdicts; a "Peer median" row**; the old colouring judged "better" on rules the screener
does not use, e.g. a higher dividend yield), Data Provenance (**since 2026-10-14 it says which of the
stock's inputs - total assets, equity, revenue, net income, operating cash flow - agree within 2% with
the company's own SEC filing for the same quarters**, from `stock_detail[t].xchk`, built by
`generate_dashboard._attach_filing_check` with `sec_crosscheck.py`; display-only, claim
`drilldown.filing_check`; absent when the weekly SEC cache is not on the machine). The flag badges gained
**"Annual figures used: the source's quarterly statement had ..."** (2026-10-15) when the fetch
rejected a quarterly statement derived across a restatement (`stock_detail[t].flags.q_rejected`,
from `factor_engine.quarterly_statement_defect`; DuPont on the day it was added). Data Provenance also says **"A period
behind the filings"** (2026-10-15) when the stock's income statement ends a quarter or more before
the newest period the company had filed by the run date (`stock_detail[t].newer_filing`, from
`sec_crosscheck.newer_filings`; 32 stocks on its first day, AMZN among them). **Each statement's "as of" date is the period end of the statement the figures were read from** (2026-11-17): where the quarters on file cannot be summed, rolled forward or scaled, the figures are the latest annual statement's, the date is that fiscal year's end, and the panel says **"Last fiscal year used"** and names the statement (`stock_detail[t].flags.annual_instead`, from the fetch's `_annual_instead`; 15-17 stocks that day, which had been dated by the newest quarter - so the "period behind" note above had been reporting none of them). Metric rows can carry a
second kind of **"Worth knowing"** note (2026-10-15, `ranking_audit.stock_notes` into
`stock_detail[t].fign`, headed "In this company's reported figures"): earnings yield when net income runs above 1.25x after-tax operating income
(46 stocks, HST and WDC in the top 50), sustainable growth when equity is under 10% of assets and the
measure is at its cap (EXPE). Claim `drilldown.ranking_audit`.

**The case against** (2026-10-27, owner-approved proposal in `research/2026-10-27-tradingagents-ideas.md`
section 5; claim `drilldown.case_against`, `tests/test_case_against.py`). A block straight after "Why it
ranks here" and its Before-you-decide teaser, before About, with its own tab ("The case against", between
Why it ranks here and How it adds up). It **only collects** what the sheet already publishes, built in the
browser by `caseItems` / `renderCaseAgainst` (`_js_drilldown`) from `stock_detail[t]` and, once
`dashboard_context.js` lands, `ctx` - so the payload is unchanged. Lines, each opening its section: the two
weakest weighted categories (score and "N of W points" as the score tiles print them, plus the score
row's own gloss for Risk / Size / Investment), and verbatim the summary's flags, target (mean target below
the price), earnings (report 0-14 days after the run - Reporting soon's longer window), confidence (an
unscored category, a stale statement or the EPS disagreement - since 2026-11-18 the sentence speaks of
the income statement the score read, never of "its filings", and names the annual-statement fallback
where that is why it is old) and change + input-churn sentences; the close
against its 200-day average when below it (the Trend card's figure); officers' and directors'
open-market sales over 90 days when there were no purchases or the sales were larger (the Insider card's
figures); filing-check fields beyond its 2%; and Data provenance's newer-filing sentence. A check that ran
clean is named under "Checked, nothing to list", one with no data under "Not available"; before the
context file arrives the block says the trend and insider lines are loading. Amber rule = caveat colour.
No new figure, threshold or verdict; every line goes through `advice_terms_in` and `FORBIDDEN` in the test.

**A metric row can carry a note about this stock's own filings** (2026-10-15). Under the generic
"Worth knowing" caveat, a quieter block headed "In this company's filings" renders
`stock_detail[t].cavs[metric]` - prose built at run time, never derived in JS. Today one metric
uses it: **FCF yield**, for the four companies whose filings report purchases of equipment or
vehicles to lease out worth 10%+ of the capex the run used and which reconcile with it (GM, DE,
CAT, PCAR), decomposing the capex figure and saying the company's own free cash flow covers its
industrial business only. `sec_crosscheck.lease_book` / `lease_capex_note`,
`generate_dashboard._attach_capex_lease_note`, claim `drilldown.capex_lease_note`,
`tests/test_capex_lease_note.py`. Display-only, and the reason it exists is
`research/2026-10-14-capex-definition.md` section 5 - the proposal to change the metric was
refused. `cavs` is a general per-stock, per-metric slot: a new one needs a claim and its own test.

**A metric row can also say where the source's figure and the filing part company for a reason
the filings settle** (2026-11-17). A third block, headed "Against this company's filings",
renders `stock_detail[t].srcn[metric]`. Today one cause uses it: **operating cash flow that
counts part of a year twice**, on the **FCF yield** and **accruals** rows, when the source's
quarterly column carries the company's filed year-to-date figure (DexCom, ranked 8th, from the
2026-11-03 page: $2.2B used, $1.4B filed). The note gives the column, the year-to-date figure
it carries, the quarter alone and the filed twelve months, and says the score was not adjusted.
Data Provenance repeats it in one sentence (`#provenance-ytd-column`, keyed on
`stock_detail[t].xwhy.ocf == "ytd"`) and, where that is the only field that differs, drops the
"a difference usually means the two sources define the line differently" sentence, which is
false for this cause. The payload's top-level `src_notes` is the count, published even at 0.
`sec_crosscheck.ytd_columns` / `ytd_column_note`, `generate_dashboard._attach_ytd_column_note`,
claim `drilldown.ytd_column_note`, `tests/test_ytd_column_note.py`. **`srcn` is its own key, not
`cavs`, on purpose**: each `cavs` note's publish-gate test rebuilds its key from the filings and
compares the whole dict, so a second writer to `cavs['fcf_yield']` would fail the lease note's
test and discard a night's run. Display-only; whether the filing should correct the *score* is
the open proposal in `research/2026-11-17-ytd-in-a-quarterly-column.md` section 7.

## The stock sheet, UI elevation (2026-10-27) - `_js_drilldown()` / `_css_drilldown()`

`plan/ui-elevation.md`. Presentation only; every rule is scoped to `#stock-modal` and emitted
last. `tests/test_drilldown_presentation.py` (10, browser).
- **Masthead:** the identity block is `display: contents`, so ticker, sector, tools and close share
  the top line and the company name (Inter 600, the headline voice) gets the full width. Figures: **Rank, then
  Composite with a strip of every published composite** (`compDistHtml`, 40 bins of
  `stock_detail[*].composite`, this one's bin and a line in the accent, a tick at
  `kpis.median_composite`), then Last price (shown on phones again). **Trap chips** (`#modal-chips`,
  "Value trap" / "Growth trap" from `s.vt` / `s.gt`, the table's words). The header **folds** once
  the body scrolls past 140px (`.is-compact`; back at the top it opens); on a phone the folded
  header drops the name, tools, chips and price.
- **Tabs** are an underline strip; the lit tab is kept in view (`tabFollow`), and at the end of the
  sheet the last section's tab lights (`modalSpy`, it used to stay on Peers) - *superseded by round
  three below: a chosen tab holds, and free scrolling slides the reading line over the last screen.*
- **Score tiles** are a fingerprint: the heat token as the wash, text in ink, a tick at 50 on each bar.
  Tiles, How-it-adds-up rows and the workings' category headers are `role="button"` and work from
  Enter/Space.
- **Why it ranks here:** section titles in the headline voice (Inter 600); the lead sentence as the hero
  statement; on wide screens each group label spans its sentences in a left column (`grid-row:
  span N`). `figEmph()` sets figures with a decimal point, %, $ or an ordinal in ink - it wraps
  characters of the escaped sentence and never changes one (a test renders all ~500 summaries and
  compares them to the payload's text).
- **How it adds up:** a receipt - hairline rows, a double rule, and the total track is a **stacked
  bar of each category's points** (`.ct-seg`, widths from `s.contrib`).
- **Charts:** one language - the accent is this stock (weekly close, the five-year yield line, the
  rank line), the 50-day average is dashed ink, the 200-day and medians grey; strokes do not scale.
  The rank-history band label takes its own line below 560px (it overprinted both dates at 375px).
- **Phone:** the sheet's header drags down to close (`sheetDrag`, from the header only, past 96px;
  a grabber is drawn); tabs and buttons are 40-44px on a touch screen; price targets sit in a
  2-column grid. Stepping between stocks fades the body for 160 ms (Web Animations, skipped under
  reduced motion).
- **`renderFlagsWarnings()` is gone, 2026-10-27** - it wrote to a `#modal-flags` that was never in
  the page, so none of its eleven badges had ever rendered. Each was checked against the live page
  and either found covered elsewhere or rehomed, then the function was deleted
  (`research/measurements/2026-10-27-dead-badge-audit.py`, `tests/test_dead_badges.py`). Seven were
  covered: value trap (46 stocks) and growth trap (66) by the table's flag column, `summary` and
  "The case against"; Beneish (43) and channel stuffing (14) by the last two; stale financials (28)
  by the **Statement age** badge as well (days since the income statement's period end; labelled
  "Filing Age" until 2026-11-18, which it never was); EPS basis mismatch (100) by the provenance badge and the
  data-quality KPIs; bank-like (46) by the ROE/ROIC column label. Three are now sentences in
  **Data provenance**, which the drilldown does call - `#provenance-ltm-annualized` (4 stocks),
  `#provenance-ev-substituted` (18), `#provenance-beta-overlap` (1). The eleventh, the
  financial-sector caveat, was deleted from the payload: `Financial_Sector_Caveat` is set only by
  `factor_engine`'s own legacy end-to-end path, so it published `false` for all 498 on every run.
  Do not re-create a container-less badge sink; a badge that cannot render also cannot fail.

### The drilldown pass, 2026-10-27 night (owner-run) - `tests/test_drilldown_reading.py` (49)

Presentation only; payload byte-identical. What a later session must know before touching these:
- **Headings.** Every sheet section title is a real heading: `h3.summary-title` (`#summary-title`),
  `h3.case-title`, `h3.about-title`, and each collapsible header sits inside `<h3 class="collapsible-h">`
  (a button inside a heading - a heading *inside* `role="button"` is flattened and was unreachable by
  heading). The workings' eight categories are `<h4 class="cat-detail-h">` around the header; the name
  is `span.cat-detail-name` (was an `h3` inside the button). Their headers carry `aria-expanded` /
  `aria-controls` (`cat-body-<cat>`), kept true by `syncWorkingsAria` + an observer; the toggle is
  `closest('.cat-detail-section')`. `syncSectionAria` (shared, `generate_html`) also finds a header
  inside `.collapsible-h`. The dialog is named by `modal-ticker modal-company` ("JPM JPMorgan Chase & Co.").
- **Tabs move focus.** `goToModal` is wrapped (`_js_drilldown`): after the jump, focus lands on the
  section's header button or heading (`sheetFocusTarget`; tabindex -1 added to a heading). The lit tab
  carries `aria-current="location"`.
- **The strip says it overflows.** JS wraps `.modal-nav` in `.mnav-wrap` with two arrow buttons
  (`.mnav-l` / `.mnav-r`, `tabindex=-1`, shown by `more-l` / `more-r` on the wrapper); on a touch screen
  the arrows are hidden and the strip's edge fades instead. Ten tabs overflowed an 880px sheet at 1280
  (Peers and Data off the edge, nothing said so).
- **Stepping** keeps focus on the toolbar control that stepped (it jumped to Close, so a second Enter
  closed the sheet); at the end of the list focus moves to the other arrow. `#modal-announce`
  (`role=status`, polite) says "MU, Micron Technology, Inc. Rank 2 of 498. 2 of 498 in this list." -
  `#mt-pos` is no longer a live region (it said only "2 of 498").
- **Plain words in the workings.** Each category opens with "A higher <Category> score means ..." -
  the score key's own line (`CAT_MEANS` = `SCORE_KEY`, claim `dashboard.score_key`). Each metric card
  opens with **What it measures** (`.wk-plain`) from `generate_dashboard.METRIC_PLAIN`, also the metric
  name's tooltip. Those lines are **definitional only** - the test fails on a digit, a computing verb
  or an advice term; a line that says how a number is computed belongs in `metric_lineage` and needs a
  claim. A new metric needs a `METRIC_PLAIN` line or the suite fails.
- **The research under a context reading** (`.ctx-why`) is **folded** behind a heading that opens
  (2026-12-10; it was three clamped lines with "Read the research" after it): a real button *before*
  the paragraph (`.ctx-why-more`, `aria-expanded`, `aria-controls`), reading "What the research says"
  or the paragraph's own `data-head` ("How this is worked out" on the five-year card's method note,
  "Method and research" on the options card), added by `enhanceWhy` after `renderContext` (wrapped).
  The opened paragraph's own click closes it (`syncWhyMore`). **`.ctx-why.ctx-hend` ("Not up to date")
  is a caveat: always whole, no heading.** Print opens every paragraph. A browser test that reads a
  research sentence from the section's `innerText` opens its heading first.
- **Phone workings** label their figures (the column heads are hidden below 760px) with CSS `::after`:
  "27 pctile", "60% weight", "16.30 pts" - text content unchanged. On a coarse pointer the Calculation
  control and the research toggle are 44px.
- **Print.** Ctrl+P with a sheet open, or the toolbar's print icon (`#mt-print`, `printSheet()`, hidden
  on phones), prints the sheet alone: light tokens, every collapsed section open, research unclamped, no
  tabs/tools. `preparePrint` / `restorePrint` on `beforeprint` / `afterprint` (`html.print-sheet`); the
  sheet is put back exactly as it was. The page's own print rules still hide every overlay otherwise.

### Round three - the sheet, 2026-10-27 late (owner-run) - `tests/test_sheet_round_three.py` (12)

`plan/ui-elevation.md` "Round three - the sheet". What a later session must know before touching these:
- **The scroll-spy has two rules** (`modalSpy` in `_js_ux`). `spyPin(id)` - called by `goToModal` and
  `openWorkings` - holds the chosen tab lit until the reader scrolls by hand (wheel / touchstart /
  pointerdown / a scrolling key on `.modal-body` release it; `modalSpy()` on open clears it). Free
  scrolling uses a reading line 24 px under the top that slides to the bottom over the sheet's last
  screen. Do not go back to "at the bottom, light the last section": it lit Data for Price targets and Peers.
- **Eleven tabs**: Financials (`#section-snapshot`) sits between Price targets and Peers.
- **`renderSheet(ticker, s)`** writes the whole sheet and is what `openStockDetail` calls before showing
  it. **`sheetPrewarm`** (`_js_drilldown`, state in `SHEET_WARM`) calls it once at idle for the #1 stock and
  lays the closed sheet out section by section under `#stock-modal.sheet-warm` / `.warm-skip`; any
  `openStockDetail` ends it. `sheetOpen()` stays false throughout (it reads the inline display, which the
  class overrides with `!important`). A stand-in DOM without `querySelector` gets no warm-up (the node
  harnesses in `test_review_cadence.py` / `test_holdings_concentration.py`).
- **An unscored category** prints `unscoredWhy(cat, s)` (`_js_workings`): `.short` on the score tile,
  `.long` as `.wk-unscored` in the workings. It names the weighted metrics from the published table
  (`weightProfile`), and `flags.px_rejected` - display-only, the engine's `_price_series_rejected` string -
  on Momentum and Risk only (`PRICE_HISTORY_CATS`). Claim `drilldown.unscored_category`.
- **Empty sections say so** (`.sheet-empty`): price targets, Company snapshot, Sector peers.
- **Sector peers**: `.peer-open` buttons open the peer's sheet; a Rank column (`r.rank` from
  `stock_detail[t].rank`, added to `buildPeerRow` and the self row); remove buttons are labelled; the ticker
  column is sticky below 760 px.

## The navigation layer (pass 2, 2026-10-07) - `_js_ux()` / `_css_ux()` in the generator

It wraps `openStockDetail` and `closeModal` rather than copying them, so every way of opening a
stock gets all of this. `tests/test_dashboard_navigation.py` (18).

| Feature | How |
|---|---|
| **Search palette** | Ctrl/Cmd+K or the top-bar button: any stock by ticker, company or sector (ticker match first, then rank), recent stocks when empty, and actions (every section, Methodology, the comparison, the guide, shortcuts). Arrow keys + Enter |
| **Stock links** | `#stock=TICKER` opens that stock on load. Opening from a closed sheet **pushes** one history entry (the back gesture closes the sheet instead of leaving the site); stepping **replaces** it; closing a pushed sheet goes back one entry (2026-10-16), closing one opened from a link clears the hash. `#stock=BRK.B` resolves to BRK-B; a ticker not in the run is named in a toast and the hash cleared. Copy link in the toolbar. Tab title becomes the ticker |
| **Stepping** | `J` / `K` (or the toolbar arrows) move through the table's **current filter and sort**; a stock opened from outside that list steps through the full ranking |
| **Compare** | `C` or the toolbar adds the open stock (up to four, kept per browser in `screener_ux_compare`); a tray at the bottom opens **Side by side**: composite and rank, eight category scores with bars and points (highest per row marked), metric coverage, trap flags, price vs mean target; then **where the composite gap comes from** - per-category point differences (plus a coverage-discount line only when one of the pair is discounted) that add up to the gap. Registered claim `compare.composite_gap`; payload checks in `test_calculation_reproducibility.py` |
| **Workings CSV** | "Download as CSV" in The workings: composite from category points, each category from metric percentile x weight share, and every reported input. A browser test rebuilds the composite and a category from the file alone |
| **Holdings from the sheet** | `H` or the toolbar; same storage and rules as the panel |
| **Shortcuts** | `?` lists them |

Storage keys are prefixed `screener_ux_` and every access is guarded (a test checks it); the page
works with storage blocked.

## The workings - every number behind a score (2026-10-07, extended 2026-10-08)

`plan/calculation-transparency.md`. **Read `DECISIONS.md` 0.8b before changing any of this.**

**2026-10-08: `max_drawdown_1y` moved from `SOURCES` to `EQUATIONS` as exact**, so the
Risk workings now show `($367.70 at the trough - $604.37 at the prior peak) / $604.37 at
the prior peak = -39.2%` with a **Peak close / Peak date / Trough close / Trough date**
input block. The pair is the engine's own (`_mdd_peak` / `_mdd_trough`, published through
`metric_lineage.ENGINE_KEYS`) - the page never recomputes it. Writing that equation is what
exposed the log-return compounding error fixed the same day (`METHODOLOGY_CHANGELOG.md`
2026-10-08). The `date` format code renders through `fmtInput`'s `String(v)` fallback, now
pinned by a test. **Seven history-based metrics still have no equation** - the ordered plan
for them is CLAUDE.md priority 0.10, `jensens_alpha` first.
For each category: a table of every metric with weight in the table this stock was scored with -
raw value, sector percentile, **weight used**, points - totalling the category score. A header note
says which table (bank, Piotroski halved, ...) and why (`weights.profile_labels`). Each metric row
opens: the **formula**, the **reported figures behind it** (`stock_detail[t].inp`, as fetched), the
nine Piotroski signals or eight Beneish indices where it is one, whether the inputs **rebuild the
value** (`inp_bad` lists the stocks where they do not), **who it was ranked against** ("Ranked 3rd
of 47 in Consumer Discretionary", sector median and quartiles, or the universe where a sector has
fewer than `sector_min_peers` values) and the registry's plain **caveat** where the code differs
from the label.

**One click on any row (2026-10-07, owner-run passes 3-4):** rows are quiet (name, value, bar,
weight, points) with a labelled **Calculation** pill at the end and a hint above the table ("Select
any metric to see the numbers behind it"); the whole row opens a card: **Calculation** (the stock's
reported figures through the formula to the value scored, `$4.5B free cash flow ÷ $31.0B enterprise
value = 14.4%`), **Rank** (position, sector median, middle half, percentile) and **Points**
(percentile x weight = points), then the definition, inputs, rebuild check and caveat. Pass 3 put the
line on every row; the owner found it cluttered, so pass 4 moved it behind the click. **Not used in
this score** lists each unweighted metric with why (bank-only / not for banks / removed, with the
documented reason / a zero-weight candidate), grouped so a shared reason is said once - text in
`metric_lineage` (`published_not_used()`, payload key `not_used`), chosen by rule from the weight
tables. Templates are `metric_lineage.EQUATIONS` (26 metrics; 20 exact, which the
suite evaluates against every stock) and `SOURCES` (10 history-based metrics, one plain line);
published as `lineage[m].x / xe / src`. Rendered by `equationHtml()` / `metricDetailHtml()` in `_js_workings()`. On a phone each metric
is a two-line card with a chevron. **A scoring change must update these in the same commit**
(CLAUDE.md 0.8c, `prompts/nightly.md` section 3).

**On every row, without a click (2026-10-07, owner-run pass 3):** a second line under each metric:
the stock's reported figures through the formula to the value scored (`$4.5B free cash flow ÷ $31.0B
enterprise value = 14.4%`), its rank among the peers it was ranked against with the sector median,
and percentile x weight. Templates are `metric_lineage.EQUATIONS` (26 metrics; 20 exact, which the
suite evaluates against every stock) and `SOURCES` (10 history-based metrics, one plain line);
published as `lineage[m].x / xe / src`. Rendered by `equationHtml()` / `metricDetailHtml()` in `_js_workings()`. On a phone each metric
is a two-line card with a chevron. **A scoring change must update these in the same commit**
(CLAUDE.md 0.8c, `prompts/nightly.md` section 3).

New payload keys: `weights.profiles`, `weights.profile_labels`, `weights.coverage_discount`,
`lineage`, `lineage_check`, `sector_stats`, `sector_min_peers`; per stock `wp`, `cov`, `inp`,
`pio`, `bn`, `asof`, `inp_bad`. `peers` is tickers only. All are display-only (asserted absent
from `raw`/`pct`). Payload: 1,268,733 B gzipped (was 1,278,885).

Not yet: equations for the 12 series-based and
provider-ratio metrics (they say so instead); the analyst-history inputs (the per-quarter EPS
actuals and estimates are not retained at fetch).

## Visual design system - stage 1 DONE 2026-10-06, applied across the page 2026-10-07

Owner directive 2026-10-05 (`OWNER_FOCUS.md`): the page read as generated and
did not feel good to use. Stage 1 replaced the *tokens*, not the structure:
`:root` in `generate_dashboard.py` now carries a neutral ramp, one accent, an
Inter-based type stack with `tabular-nums` figures and a 14px base, one radius,
named-property transitions at 120-160ms and `prefers-reduced-motion`. Deleted,
not restyled: the rainbow header rule, per-category and per-sector hue maps,
glows and the entrance animations. Every value and its source is in
`plan/dashboard-design-system.md` - change a token there and in `:root` together.

**2026-10-07** applied it surface by surface (`plan/dashboard-redesign-master.md`). Measured
with `scripts/shot_dashboard.py` (now also reports the feel numbers): **DOM nodes 9,928 ->
2,779; transitioned elements 662 -> 99; row click to paint 70 ms; sort to paint 21 ms; layout
shift 0.001; payload gzipped flat.** `tests/test_dashboard_browser.py` (25 tests, Chromium via
Playwright, skipped where unavailable) holds those budgets.

Presentation-only stages leave `dashboard_data.js` byte-identical (check with
`scripts/diff_payload.py`); 2026-10-07 added payload keys deliberately, listed above.

Still the old structure or not yet judged: the lower drilldown blocks (Rank History, Price Targets,
Company Snapshot, Peers) were re-chromed but not redesigned; the peers table still colours cells
green/red against the stock; the Holdings panel's populated state was not re-looked-at; contrast
was checked for tokens, not every pair in use.

## My Holdings - the sell-side surface (2026-09-15)

Priority 5 / north-star gap 2. A `localStorage` list under
`screener_holdings_v1` holding **tickers and nothing else**, rendered as one
card per name: rank, composite, an eight-category score-and-delta strip, and
the `change` / `change_driver` / `flags` / `confidence` sentences lifted from
`stock_detail[t]["summary"]`. Above it, a concentration line (names, sectors,
largest sector share, count inside the top 25 and top 100, trap-flag count) -
the honest half of "how much / does it fit", since the list holds no weights.

**Changed 2026-10-16:** a saved ticker this run did not score is **kept** in storage and rendered last
as an unscored card ("<T> is not in this run's ranking: it has left the S&P 500 or its data could not be
fetched."), with its last rank where the history still carries one. Until then the read dropped it and
the next write erased it. The fit and concentration lines read the scored names only. `DECISIONS.md` row 5.

**Added 2026-09-17:** the `input_churn` sentence joined `HOLDINGS_FACTS`, and a
cadence note now sits above the concentration line (see the two sections below).

**Added 2026-09-29:** the `earnings` sentence joined `HOLDINGS_FACTS` - the next
scheduled report date, on the row of every name you own. See its own section
below; the membership list is exact and pinned by a test, so adding to it needs
a citation, not a preference.

**Added 2026-09-22:** a **Concentration block** below that line - see its own
section further down. The fit line and the block are different things and both
are needed: the line reports what the list *contains*, the block interprets the
count against published thresholds and reports the risk spread.

**Zero payload cost.** It is a *view* over fields the payload already carried;
nothing was added to `stock_detail` for it.

**Three properties are research constraints, not styling.** All three have
tests, and the sources are in `research/2026-09-14-sell-discipline-and-hold-bands.md`
and `METHODOLOGY_CHANGELOG.md` 2026-09-15:

1. **Every saved name renders, every time** - never a filtered subset.
   Akepanidtaworn et al. (2023, *JF* 78(6)) trace an 80 bp/year institutional
   selling deficit to a restricted consideration set.
2. **Ordered by rank, never by size of move.** The rank change is shown for
   context; it is not the sort key and not a filter. Same source.
3. **No cost basis, share count or P&L anywhere**, in the code or in storage -
   Odean (1998). A hand-edited key containing a position dict is read for its
   ticker and written back clean. This is also why the panel works equally as a
   watchlist.

**There is no exit rule and no hold band, deliberately - and the reason written
here until 2026-09-17 was wrong on both numbers.** Corrected per
`METHODOLOGY_CHANGELOG.md` 2026-09-16 and §8 of the research note, which is where
the working is:

- "A 25/50 band fired zero times" came from walking **one path** through 18 runs.
  Over all comparable pairs a 2x band fires at **1.65-4.50%** of holding-looks.
- "60+ comparable runs" is the **wrong unit**. Pairs from a daily series overlap
  almost completely, so 34 runs are **2 independent monthly looks**, not 34
  observations - the same independence trap as the IC series.

**What is established:** a band *is* warranted (the strict top-25 rule wastes
**31-47%** of the trades it implies, at every cadence measured), but its **width
is not determinable** - at 1.4x the three cadences report 0.0%, 31.2% and 5.9%.
**The pre-registered rule binds:** no width until **>= 8 disjoint observation
windows at the review cadence the band will govern**; today **2 monthly**,
roughly **2027-04**. Do not pick 50 because MSCI doubles, and **do not reuse the
movers panel's threshold** - measured, it fires for a top-25 name 0.15% of the
time.

The empty panel ships **collapsed**; a saved list auto-expands it.
`tests/test_holdings_panel.py`, 61 tests (60 fail against the pre-change
generator); nine drive the emitted script under Node against a stubbed DOM.

## Concentration - "how much / does it fit?" (2026-09-22)

North-star question 4, which had **no surface at all** between the Model
Portfolio's removal on 2026-08-26 and this. `holdingsConcentration(rows)`,
rendered below the fit line inside `#holdings-fit`. Sources and design:
`research/2026-09-21-position-sizing-and-how-much.md` §8.4. Zero payload cost -
`raw.volatility` was already in `stock_detail`, and the thresholds are literature
constants in a `NAME_MARKS` array in the emitted script. Verified: regenerating
left `dashboard_data.js` byte-identical.

Three lines:

1. **Name count against the published counts** - 30-40 (Statman 1987), ~50
   (Campbell et al. 2001), 63 for a 10% shortfall risk over 20 years (Domian et
   al. 2007), with a computed "below all three / above N of the three".
2. **The equal-split slice**, with the published single-position caps for scale:
   UCITS 5% (10%/40%), RIC 25/5/50, S&P Select Sector's 24% re-cap.
3. **The widest risk gap on the list**, in raw annualised volatility.

**Four things not to tidy**, all with tests in
`tests/test_holdings_concentration.py` (33 tests, all 33 fail against the
pre-change generator; 17 drive the emitted script under Node):

- **No target weight for any stock, ever.** The equal-split figure is arithmetic
  on the *length* of the list - identical for every name on it. Printing a
  per-stock weight is what got the Model Portfolio deleted, and sizing by a
  conviction score is the single most error-sensitive thing the estimation
  literature identifies (Chopra & Ziemba 1993 via Ziemba & MacLean 2011: mean
  errors ~20x covariance errors, ~100x near zero risk aversion; DeMiguel,
  Garlappi & Uppal 2009: none of 14 models consistently beat 1/N).
- **The risk line uses RAW annualised volatility, never the volatility
  percentile.** That percentile is sector-relative *and* direction-inverted, so a
  high value means "calm for its sector". Measured by
  `research/measurements/2026-09-22-holdings-risk-comparability.py`: it orders
  the pair **backwards for 23.9%** of the 111,417 cross-sector pairs, worst case
  a name reading as the safer holding while carrying **2.00x** the volatility.
  A test encodes exactly that inversion.
- **The three counts are always quoted with their condition** - all measure
  *randomly selected* portfolios, so they bound the question for a pre-screened
  large-cap list rather than settle it.
- **The caps are described as caps, not targets.** They constrain the top end
  and say nothing about distribution below it.

The risk line is omitted below two holdings with volatility (coverage is 501 of
502, so the absent case is real); the rest of the block still renders.

## Next earnings date - "is today the day to look?" (2026-09-29)

North-star gap 4, open since 2026-08-10. Three `.info` fields captured at fetch
(`earningsTimestampStart`, `earningsTimestampEnd`, `isEarningsDateEstimate`),
carried as `stock_detail[t]["earn"]` = `{"d", "end"?, "est"}`, and rendered as
an `earnings` sentence in the baked summary - so it lands on **both** the
drilldown and every My Holdings row from one implementation. Zero API cost: the
fields ride the `.info` dict the fetch already pulls. Changelog 2026-09-29;
`tests/test_earnings_date.py`, 54 tests, 49 failing against the pre-change tree.

**Why this fact.** Announcement-day sells are the **only** sells in
Akepanidtaworn et al. (2023, *JF* 78(6)) that beat their counterfactual, by
more than **+150 bp/year**, against a -80 bp/year deficit for sells overall.
The same paper is already why this panel refuses to rank by size of move; this
is its positive half. It also matters mechanically: the fundamentals categories
barely move between filings (largest one-month Quality move: **one stock in
500**), so a report is when Valuation, Quality and Growth are actually replaced.
That is why the sentence sits immediately after `confidence`.

**Five things not to tidy**, all measured across all 503 tickers on 2026-09-29
and reproducible with `research/measurements/2026-09-29-earnings-date-coverage.py`:

- **Never scored.** Tests assert the fields are absent from `METRIC_COLS`,
  `METRIC_DIR`, every weight block in `config.yaml`, and from `raw`/`pct`.
- **`est` is always emitted and never defaults to true-looking.** **209 of the
  492 future dates (42.5%)** are provider estimates, not company-announced
  schedules. This is the load-bearing part of the feature, not a footnote.
- **No countdown, no colour ramp, no badge** - the evidence says announcement
  days are when attention is well spent, not that a near report is good or bad
  news. A test asserts the prose is identical bar the day count, and another
  asserts the CSS rule carries no red, amber, bold or uppercase.
- **A past date is dropped, never relabelled.** **11 of 503** carried one.
- **`earningsTimestamp` stays uncaptured.** It equals the *next* date for 27
  tickers and is a *past* date for 56 - no label is true of every row. A test
  greps the fetcher to keep the obvious-looking field unread.

The horizon reads "36 days after this run", not "in 36 days": the summary is
baked at build time and the site rebuilds on weekdays only, so a reader-relative
phrasing would decay into a falsehood over a weekend while reading as current.

Cost: **+7.4 KB gzipped (+0.62%)** on the payload, +0.8 KB on `index.html`.
`end` is omitted when it equals the start - which it did for all 503 - so the
common case carries one date, not two.

## Review cadence, stated on the surfaces that move (2026-09-17)

`config.yaml -> portfolio.review_cadence` (a real key since 2026-09-17; it was a
bare comment before, which is why the page could not state it). Surfaced as
`D.cadence` and rendered by `cadenceText(long)` / `cadenceLine(long)` in three
places: the holdings panel above the concentration line (short form, both empty
and populated states), the What Changed footnote (short form), and the holdings
footnote (long form, with the turnover numbers and the Novy-Marx & Velikov
citation).

**The gap it closes:** the site is rebuilt every weekday and, until this landed,
said nothing about how often acting on it was intended. Acting on the strict
top-25 rule at every run implies **121.8%** monthly one-sided turnover against
**24.0%** at monthly review, where NMV (2016) find few anomalies survive costs
above **~50%**.

**It is a sentence, not a lock** - the tool does not know what a reader is doing.
Read from the *run's own* config snapshot, not the working tree, so a republished
old run states what it was configured for; `configured: false` marks the
quarterly fallback so it is distinguishable from a real setting.
`tests/test_review_cadence.py`, 40 tests (37 fail against the pre-change
generator); eleven drive the emitted script under Node.

## Input-availability churn - "is this move information?" (2026-09-17)

`history.py` records per-ticker metric availability per run and emits
`ch: [lost, gained]` on a delta entry when it changed; `stock_summary.py` turns
`>= 2` into an `input_churn` sentence, shown on the drilldown and on every
holdings row (amber left rule, `.holding-note-input_churn`).

**Why it exists:** when a metric percentile flips between present and absent, its
category renormalises over a different metric set and the score moves as
arithmetic, with no company event. That is `CLAUDE.md` priority 1.5's FCX case,
and it closes the product gap recorded there - the movers panel could not
distinguish "moved on new information" from "moved because two inputs went
missing".

**Three things not to tidy**, all with tests in `tests/test_input_churn.py`
(58 tests, 52 fail against the pre-change code):

1. **Arms at 2, not 1.** One changed metric moves the median rank by 7 against a
   baseline of 6 - noise. Two or more triples it to 21.
2. **Worded as a caveat, never as deterioration.** Churn leaves 52.4% of names
   worse off against a 44.6% base rate; it scatters ranks rather than pushing
   them down, and the sentence reads identically whether the stock rose or fell.
3. **Only columns both runs carry are compared**, and pre-2026-03-09 snapshots
   (15 columns, no percentiles) yield `None` rather than `(0, 0)` - "cannot tell"
   must not render as "nothing changed".

On the 2026-09-17 run it fires for **27 of 502** stocks against the ~1-month
baseline. Payload cost is one optional two-integer key on ~5% of delta entries.

## Why It Ranks Here - the deterministic summary (2026-09-08)

Built by `stock_summary.py` **at run time**, stored per stock as
`stock_detail[t]["summary"]` = `[{"k": kind, "t": sentence}, ...]`, rendered by
`renderSummary()` as the first block of the drilldown. **Thirteen kinds**:
`rank`, `drivers`, `weakest`, `best_inputs`, `worst_input`, `change`,
`change_driver`, `input_churn`, `target`, `peers`, `flags`, `confidence`,
`earnings`. A kind is omitted when it cannot be
stated exactly, so a thin stock gets a shorter summary rather than a hedged one.

**`change_driver` was added 2026-09-15** and says *why* a stock moved, not how
far: the category that moved furthest since the baseline, the direction of its
**score** (stated explicitly, because a high Risk score means low risk), and
what that category now contributes. It and `change` read their baseline from
one place (`_pick_comparison`) so they cannot end up describing different
windows. Measured across the live payload it names Risk 34%, Revisions 29%,
Momentum 26%, Quality 0.2% - the fundamentals categories barely move between
quarterly filings. Cost: **+10.5 KB gzipped (+0.89%)**.

**Every sentence here is now registered in `claims.py` (2026-10-07, stage T0a).**
Each of the thirteen kinds has an entry naming what it asserts about how a number
is computed, the code that makes it true, and the test that checks it. **Adding a
`_sentence_*` function fails the suite until it is registered**
(`tests/test_claims_register.py`, 24 tests, also in the data loop's publish gate).

**The `rank` sentence was false until 2026-10-07** and is the reason the register
exists. It read *"Its composite of 73.7 is a percentile: it scores above 74% of the
universe"* - for the stock ranked **1st of 502** - wrong for 493 of 502 stocks by a
median of 19.6 points. `Composite` has been cardinal since Phase 13 (F1);
`Composite_Pct` is the percentile. It now reads *"Ranks 1st of 502 - ahead of 100%
of the other 501 stocks. Its composite of 73.8 is a 0-100 score computed from its 8
category scores and their weights, not a percentile"*: the share is
`(N - rank) / (N - 1)`, and the category count is the stock's own (two stocks do not
have eight). It survived for months because **a test asserted it** - when correcting
a published claim here, grep the tests as well as the prose.

It stops short of claiming `composite == sum of contributions`, deliberately: the
coverage discount reduces it for 3 of 502 stocks and the payload does not yet carry
the coverage figure that discount reads. **T0b** adds that.

**Known defect, T0b:** `confidence`'s "The score rests on N of 18 metrics" and the
provenance badge's 60/80% colours use `factor_engine`'s hard-coded 18-metric list,
**not** the applicable-metric coverage the discount uses (35 for a bank-like stock,
41 otherwise). 62 stocks read under 80%; 3 were discounted.

**Do not move this into the browser.** Building it here is what makes it
diffable and identical for every reader, which is the entire reason it replaced
the chat.

**Do not let advice language in.** `stock_summary.BANNED_TERMS` +
`advice_terms_in()` are checked against all 502 live summaries by
`tests/test_ai_chat_removed.py`. "Explains why it ranks there, never whether to
buy" is a north-star constraint with teeth, not a style note.

**It says "sector percentile" deliberately** - the percentiles are
sector-relative (`factor_engine.compute_sector_percentiles`), and dropping the
qualifier would publish a false claim about how the number was computed.

## Percentiles are direction-adjusted, and the page says so - 2026-09-11

**Read this before touching any percentile surface.** `compute_sector_percentiles()`
does `ranks = 100 - ranks` wherever `METRIC_DIR` is `False`, so a published
percentile **always means "best in its sector", never "largest"**. That is true
of 13 of the 37 metrics in `metric_meta` - on the live payload HON's EV/EBITDA
of 6.95 is the 99th percentile and AXON's 98.61 is the 0th.

Until 2026-09-11 nothing said so, and the natural reading of the drilldown was
exactly backwards. Three things now state it, and all three must stay:

1. **`metric_meta[m]["dir"]`** - `"higher"` or `"lower"`, **derived in
   `prepare_dashboard_data()` from `factor_engine.METRIC_DIR`.** Do not
   hand-write these. The derivation is what makes it impossible for the page to
   claim a direction the scorer disagrees with, and
   `tests/test_percentile_direction.py` compares the two on every build.
2. **The drilldown metric table** - header reads `Sector Percentile - 100 =
   best`, a `.pctile-convention-note` sits under it, and `dirChip()` renders a
   `↓ better` / `↑ better` chip beside every metric name. The note's "13 of 37"
   count is computed in JS from the payload, not written as a literal.
3. **The summary prose** - `_label_and_value()` appends `, lower is better` for
   inverted metrics only. Higher-is-better metrics are deliberately left plain:
   the ambiguity only exists where percentile and raw value point opposite ways,
   and the prose is ~101 KB gzipped across 502 stocks.

Total cost measured at **+1.2 KB gzipped (+0.1%)**. No score, rank, `raw` or
`pct` value changed - verified cell-by-cell across all 502 stocks.

**The eight category columns also carry definitions now** (`title` on each
`<th>`), naming their scored metrics with weights, the bank carve-out for
Valuation/Quality, and the fact that a **high `Risk` score means low risk**.

**Name only metrics that actually carry weight.** Draft tooltips listed P/B
under Valuation and PEG under Growth; both are weight 0 for non-banks. Read
`config.yaml`'s active weights rather than `CAT_METRICS`, which includes
zero-weight candidates. A test pins this.

## The "Screener AI" chat is gone - DONE 2026-09-08

Owner directive 2026-08-10, priority 4, open 29 days. Removed: the chat FAB and
panel, the Chat Settings dialog (API-key field + model picker), 27 JS functions,
three keyframe blocks and the `AI CHAT PANEL` stylesheet - 891 lines, and 921
lines off `generate_dashboard.py`. The `config_traps` payload key went with it:
its only consumer was the chat's system prompt, and the same thresholds are
already in the Methodology section.

It required each visitor to paste an Anthropic API key into `localStorage` and
called `api.anthropic.com` from the browser - unusable for a student club,
costly per question, a credential-phishing-shaped form on a public page, and
un-reproducible, which is the one that decided it. Changelog 2026-09-08.

`tests/test_ai_chat_removed.py` (75 tests, 58 failing against the pre-change
generator) pins **both halves**: no chat symbol, element id, model id,
`localStorage` key or provider URL survives, *and* the summary block renders. A
partial swap is the dangerous state - a dangling identifier blanks the page with
all four ship gates green.

## The Methodology section is roughly half the file

It embeds a full document (headings as of 2026-10-27): Overview (If you read
nothing else, How to use it, What it cannot do, What it measures, In seven
steps), Words this page uses (a glossary), Data sources, all 8 factor
categories with weights, Bank-specific scoring, How the score is calculated
(six steps), Piotroski conditional weighting, Data quality safeguards,
Value-trap and Growth-trap detection, Defensibility and transparency, Design
decisions, Limitations, If you run the code (since 2026-12-17 one closing section
whose five sub-headings open: the Excel workbook's sheets, the model portfolio,
reproducibility, factor-exposure diagnostics, commands - formerly five sections).
The closing "Summary" moved into the Overview on 2026-10-27.

This is **an asset for the investment-club audience and the main reason the
tool is defensible** - do not delete it.

**Correction, 2026-08-28: it is already generated from config.** The previous
version of this section warned that the weights were "hardcoded into the
prose" and would go stale. They are not: `run_screener.generate_screener_overview(cfg)`
templates the whole document out of `config.yaml` on every run, and all 8
category weights and ~40 metric weights were checked against `config.yaml`
that morning and matched exactly. **Edit the generator, not the file**
(rule 10).

The real failure was one level down, and worse: the document was faithful to
`config.yaml` while the *screener* was not. A run's momentum weight is scaled
by the volatility regime, so the composite was built at 14.95% while every
surface printed 13%. See below and `METHODOLOGY_CHANGELOG.md` 2026-08-28.

## Payload weight

| Key | Size (MB) | Notes |
|---|---|---|
| `stock_detail` | 2.81 -> ~4.3 | **84.3% of the gzipped payload** (measured 2026-11-08). All ~500 stocks. Grew 2026-08-26 with `about`, 2026-09-08 with `summary` (+0.67 raw), 2026-09-15 with `change_driver` (+0.10 raw / +10.5 KB gz); **`about` and `industry` left for `dashboard_detail.js` on 2026-11-08** (-307 KB gz off first paint), `financials` the same afternoon, **`inp` on 2026-11-22** (-217 KB gz), `eq4` and `roe5` that afternoon (-107 KB gz), **`pct` on 2026-11-26** (-121 KB gz), **`raw` on 2026-11-27** (-199 KB gz; volatility stays as `vol`), **`summary` on 2026-11-28** (-68 KB gz; the holdings' six kinds stay as `hsum`). **`db` joined on 2026-12-22** (+1 KB gz): each stock's detail bucket, a sector market-cap run of ~32 (`generate_dashboard.detail_buckets`); since 2026-12-23 the loader keeps its state per bucket and every reader asks about its own stock's (`detailReady(s)`, `detailFailedFor(s)`, `detailPending(s, k)`, `requestDetail(tickers)`, `ensureDetail(tickers)`; `detailFileOf` maps every bucket to the one file until step 3) - bucketing steps 1-2 of `plan/universe-expansion.md`, `tests/test_detail_bucket_loader.py`. Field-by-field gzipped weights: `research/measurements/2026-11-08-stock-detail-field-weights.py` |
| `history` | 0.27 | Added 2026-08-25. 18 accepted run dates, 2 excluded |
| `table_data` | 0.26 | 502 rows, 8 category scores + composite/rank/flags |
| everything else | <0.02 | `portfolio` (0.010) and `spx_weights` removed 2026-08-26 |

**Raw size is the wrong number to optimise.** Pages serves gzip, and the
payload compresses ~4x overall. Measure gzip before calling anything expensive.

**And measure it, rather than assuming a ratio - this paragraph used to say the business
descriptions "add ~0.71 MB raw but only ~60 KB on the wire", which is wrong by a factor of
five** (corrected 2026-11-08, `research/measurements/2026-11-08-stock-detail-field-weights.py`).
Removing `about` from the payload and re-gzipping it takes **298.6 KB off the wire**, 19.3% of
the whole first-paint payload and the largest contribution of any field in it. The descriptions
alone are **0.712 MB raw -> 215.2 KB gzipped, 3.31x**: 499 different companies' prose, each
~1.4 KB, with nothing for gzip's 32 KB window to match far back - the ~11x the old figure
implies belongs to repetitive text, not to English. The field was **split out of the first-paint
payload on 2026-11-08** into `dashboard_detail.js` (CLAUDE.md, Front-end); a figure quoted off
that 60 KB would have called the split worthless.

**But do measure.** The 2026-09-08 summaries compress only **6.6x** (665 KB raw
-> 101 KB gzipped), well short of the ~11x the earlier prose achieved, because
every stock's sentences carry different numbers and gzip's 32 KB window cannot
match far back. Wire payload went **1,078 -> 1,179 KB**; removing the chat gave
back 11 KB of page, so the net was **+90 KB (+8%)**. That was judged worth it -
see `plan/dashboard-north-star.md` - but it is the largest single addition since
`about`, and the next thing added should be weighed against a phone on 4G.

`stock_detail` dominates. Per stock: `raw`, `pct`, `cat_scores`, `contrib`,
`composite`, `rank`, `sector`, `company`, `industry`, `about`, `summary`,
`vt`/`gt`, `price`, `pt_mean/high/low`, `num_analysts`, `eps_mismatch`,
`eps_ratio`, `data_source`, `metric_count`/`metric_total`,
`flags`, `peers`. **`financials` is no longer in the first-paint payload since 2026-11-08
(13:00)** - it ships in `dashboard_detail.js` with `about` and `industry`, fetched when the first
sheet is laid out, and the loader merges it back into `D.stock_detail`, so a reader of
`s.financials` sees no difference once it lands (-62 KB gzipped, -5.1%). A test or script that
reads it out of `dashboard_data.js` must read the union of the two files;
`tests/examples.py::sheet()` is the shared helper. **`inp` (the reported figures behind each
equation) joined it on 2026-11-22: first paint 1,125 -> 908 KB gzipped, -19.3%.** Until the file
lands, an open metric row says "Loading the reported figures…", the provenance panel's
recomputed-EV sentence says "Loading the figure used here…", and the workings CSV waits for it
(`ensureDetail()`); `<html data-detail="loaded|failed">` carries the state. Python readers of the
published payload fold it back with `check_run_health.fold_shards`
(`tests/test_inputs_in_detail_shard.py`). **`eq4` and `roe5` (the four quarters behind the three
surprise metrics, the five fiscal years behind earnings variability) joined it the same afternoon:
first paint 908 -> 801 KB gzipped, -11.8%.** The workings say "Loading the quarterly figures…" /
"Loading the five years of filings…"; the one reader outside the sheet, the Reporting calendar's
*Last quarter* column (and its phone line), prints "…", requests the file itself, and is redrawn by
the loader (`tests/test_quarters_in_detail_shard.py`). **`pct` (each metric's sector percentile)
joined it on 2026-11-26 (13:00): first paint 814,575 -> 693,214 bytes gzipped, -14.9%.** Every
reader is the open sheet (the movers strip and the compare drawer read neither `pct` nor `raw` -
the plan had said they did). Until the file lands each category's workings say "Loading the sector
percentiles…" (the weight-table note and the "Not used in this score" list are already there, since
neither needs a percentile), an unscored score tile says "Not scored: no data" without naming
metrics it cannot yet see, and the CSV waits; the loader redraws the tiles and the workings,
keeping every category the reader had open. **No metric row exists before the file lands**, so the
`inp`/`eq4`/`roe5` row-level waiting text is now reached only by calling `metricDetailHtml` directly.
A failed load is retried by the next sheet that opens - until that day the failure's own redraw
re-requested it in a tight loop (`DETAIL_NO_RETRY`). A browser test that reads a metric row,
a percentile or an unscored reason right after opening a sheet calls
`tests/sheet_warm.detail_loaded(page)` first (`tests/test_percentiles_in_detail_shard.py`). **`raw`
(each metric's value as scored) joined it on 2026-11-27 (13:00): first paint 693,214 -> 493,871 bytes
gzipped, -28.8%.** Its two readers outside the sheet both print one figure, volatility (My Holdings'
concentration line; the context panel's "Realised, past year"), so that figure stays in first paint
as its own field `vol`, copied by `split_detail` (`FIRST_PAINT_RAW`) and read through `volOf`. In the
sheet the peer table is drawn while the file is in flight - tickers and ranks are first paint - with
every figure and the peer median "…"; the "No peer figures were published" sentence is only for a
file that has landed with nothing for the stock (`tests/test_raw_in_detail_shard.py`). **`summary`
(the "Why it ranks here" sentences) joined it on 2026-11-28 (06:00): first paint 494,961 -> 426,815
bytes gzipped, -13.8%.** My Holdings' card prints six of its kinds at first paint, so those stay as
`hsum` (`HOLDINGS_FACTS`, one tuple for the split and the page); Why it ranks here says "Loading why
it ranks here…" until the file lands, and The case against reads `hsum` and waits only for its
analyst-target line (`factsOf`, `summaryPending`; `tests/test_summary_in_detail_shard.py`). **What is
left in first paint:** every remaining field has a first-paint reader; `stock_detail` is 41.3% of
the 445 KB first paint. Phase 1's next step is bucketing the shard. **There is no `self_metrics` since 2026-11-08**: the peer table's nine
columns were built two ways - the open stock's row from that precomputed block, every peer's row
from `buildPeerRow` in JS over `raw` + `financials` - and every stock is on both sides of that
split, so one company's P/E could print two ways on two sheets. Measured before removing it:
**0 of 4,491 cells disagreed** (`research/measurements/2026-11-08-peer-row-two-paths.py`), so no
published figure moved; it cost **16.7 KB of first paint** for figures the payload already
carried. Since 2026-10-22 also `price_date`: the NYSE session the
`price` is from (`factor_engine.published_price_date`) - not shown on the page; the data
loop's health check refuses a run where under 95% of prices are dated on the expected session.

**`raw` is the value as fetched, from 2026-09-01.** Until then the pipeline
winsorized every metric at the 1st/99th percentiles immediately before ranking
it, and `raw` carried the *clipped* number — so the site published AAPL, NVDA,
MSFT, GOOG, GOOGL and AMZN with one identical market cap of $2,802.0B against a
true $5,331.2B for NVDA. 301 cells across 33 metrics on 159 stocks were wrong
the same way. Clipping could never have helped, because `pct` is a rank and a
rank is invariant under monotone transforms. Removed; changelog 2026-09-01,
`tests/test_no_winsorization.py`. If a metric ever again shows a cluster of
identical values at its extremes, that is the defect returning.

`industry` and `about` were added 2026-08-26 (owner request). Both are
**display-only** - `about` is the provider's `longBusinessSummary`, rendered
verbatim in a clamped block under the score cards with a "Show more" toggle and
an attribution line. Neither is scored, ranked, or fed to a metric, and
`tests/test_dashboard_surfaces.py` asserts they never appear in `raw`/`pct`.
Both ride the `.info` dict the fetch already pulls, so they cost no API calls.

Adding history will grow this fast. Lazy-load or downsample - do not ship a
10 MB payload to a phone.

## Weights: what the drilldown shows - DONE 2026-08-28

The stock drilldown shows **per-stock effective weights**, not the configured
defaults. Three surfaces read them (`effWeights()` in the emitted JS): the
score cards, the contribution bars, and the category-detail badges.

Two things move a weight away from the Methodology page's number, and both are
now stated on the page by `weightNote()`:

0. **The Methodology modal is filled on first open** (2026-10-12). Its ~830 elements wait in
   `<template id="methodology-src">` and `hydrateMethodology()` moves them into
   `.methodology-body` when `openMethodology()` first runs. Anything that needs the methodology's
   DOM must call it through `openMethodology()` or call `hydrateMethodology()` first; before
   that, `.methodology-body` is empty **by design**. First paint went from 2,988 elements to
   2,181 against a budget of 3,000 (`tests/test_dashboard_browser.py`). The footer and the
   search palette (Ctrl/Cmd+K) both link to the Factor Lab (`lab.html`).

1. **The momentum regime rule**, run-level (since 2026-10-12 a cut in the market's
   panic state only; it was a two-sided volatility-regime adjustment before). Baked into
   `weights.factor_weights`, with `weights.base_factor_weights` kept alongside
   so the page can show `13% -> 9.1%` rather than just asserting 9.1%. The run's
   reading (`weights.momentum_regime`: the index's 24-month return, its 126-day
   volatility, the threshold, the state) is printed at the top of the Methodology
   modal by `methodologyRunNote()` on every run, whether or not the rule acted.
2. **A category that could not be scored** - since 2026-11-19 it counts at 50 (the sector median,
   `weights.missing_category_score`) at its full weight, and its row says so with its points; before,
   the stock's other categories were renormalised. A payload built before the rule keeps the old
   wording (`fillsMissing()`). The row is never hidden.

**Do not revert these to `D.weights.factor_weights[c]`.** That is the bug:
between February and 2026-08-28 the page printed `Score x 13% = 9.76 pts`,
which is false, for 498 of 502 stocks. `prepare_dashboard_data()` now
reconciles the recorded weights against the published contributions on every
build and will not publish weights that fail to reproduce them.
`tests/test_weight_transparency.py`, 34 tests.

## Other payload keys

`kpis` (since 2026-10-22 with `methodology_version`, the run's `RunContext.config_hash`, which
the health check's rank-continuity gate compares with the published run's), `weights` (factor + metric, plus `base_factor_weights` /
`factor_weights_adjusted` / `factor_weights_derived` since 2026-08-28),
`metric_meta` (36 metrics),
`sectors` (11), `sector_composition`, `histogram`, `vt_by_sector`,
`gt_by_sector`, `sector_distributions`, `factor_correlation`,
`weight_sensitivity` (8), `data_quality`, `history`.

`unscored` (2026-10-29): `{ticker: company}` for the S&P 500 members the run fetched and could
not score - the run's own `universe.json` "failed" list (`_run_unscored`, `_unscored_block`;
display only, `{}` on any failure). Read by `unscoredMemberText`, which the search, the palette
and My Holdings use to say "<name> is in the S&P 500, but this run left it unscored" instead of
"has left the index". `tests/test_unscored_members.py`. Beside it, `share_classes` (2026-10-19)
covers the second listed class of a company the run did rank.

`sec_facts` (2026-11-02): `{rows, filed_through}` - which copy of the weekly SEC cache the build's
filing notes (`xchk`, `cavs`, `newer_filing`) were read from (`_facts_vintage`; `null` without a
cache). Nothing on the page reads it: it lets `test_special_item_note` and `test_capex_lease_note`
compare the committed notes only with the cache they came from, instead of failing `main` when the
data loop refreshes the cache and then refuses its publish.

`portfolio` and `spx_weights` were removed 2026-08-26 - see below.
`config_traps` was removed 2026-09-08 with the chat that was its only consumer.

## What is genuinely missing

Confirmed against the above, not guessed:

1. ~~Any time dimension.~~ **SHIPPED 2026-08-25.** `history.py` builds a
   quality-gated spine from `improvement/snapshots/`, surfaced as: a
   **What Changed** panel under the KPI row (biggest movers each way, inline
   sparklines, category that moved most), a sortable **delta column** in the
   universe table, and a **Rank History** block in each stock's drill-down.
   Payload key `history` (~0.25 MB): `dates`, `series`, `delta`, `movers`,
   `noise`, `compare`, `excluded`, `available`.

   Two things not to undo. **Runs enter the history only if their ranking
   correlates with the previous accepted run at Spearman >= 0.50** - the
   `2026-07-28` degraded run correlates at 0.016/-0.020 and, ungated, reports
   82% of the universe as material movers. And **the default comparison is the
   ~1-month window, not the previous run**: measured on this repo's snapshots,
   every material one-day mover on 2026-08-25 was a round-trip, while 169 of
   193 one-month moves were genuine trends.
2. ~~Any sell-side workflow.~~ **MOSTLY SHIPPED 2026-09-15** - see the My
   Holdings section above. What remains is the **hold band**: the screener
   still has one test (top 25) where the evidence says entry and continued
   holding should use different, asymmetric tests. Blocked on measurement, not
   on design - re-measure the band at 60+ comparable runs (32 today).
3. ~~Time-series valuation context.~~ **SHIPPED 2026-10-09** - "Against its own five years" in
   Before you decide (earnings and FCF yield; context, not scored). EV-based multiples are not in it:
   enterprise value needs debt and cash per month-end, a second set of tags.
4. ~~Catalyst/earnings-date proximity.~~ **SHIPPED 2026-09-29** - see the
   "Next earnings date" section above. What is *still* missing on this axis is
   a **run-level** view of it: nothing answers "which of my candidates report
   this week" without opening names one at a time. 8 of 503 were inside seven
   days on the ship date, so the set is small enough to be useful and the data
   is already in the payload.
5. ~~Per-stock confidence surfaced.~~ **MOSTLY SHIPPED 2026-09-08.** The
   summary's `confidence` and `target` sentences state metric coverage ("rests
   on 12 of 18 metrics"), name any withheld category and the reweighting it
   caused, flag stale filings with their age, flag an EPS-basis mismatch, and
   call out a thin analyst base (<5). What is still not legible anywhere is
   `data_source` (quarterly vs annual).
6. **Charting breadth.** Three charts for a 3 MB payload is thin - though add
   charts only where they beat a table, not for decoration.

## Model Portfolio removal - DONE 2026-08-26

Owner directive 2026-08-05, restated as a priority 2026-08-26 and shipped the
same evening. The recommendation this file made was followed exactly: **the
dashboard surface went, the construction engine stayed.**

**Removed:** the `Model Portfolio` section, the `Portfolio Sector Allocation vs
S&P 500` chart, `renderPortfolio()`, `renderSectorAlloc()`, the `portfolio`
payload key, and the `spx_weights` key - the latter because that chart was its
only consumer, and a sector split of the S&P 500 against itself says nothing.

**Kept, deliberately:** `portfolio_constructor.py`, the `08_model_portfolio`
artifact, the `ModelPortfolio` Excel sheet, and the `in_portfolio` snapshot
column. The warning in the previous version of this section was correct -
`improvement_engine.record_run_snapshot()` writes `in_portfolio` into every
snapshot and computes **turnover** from it, so deleting construction outright
would have silently damaged the evidence base. Three test modules cover it too.

**Top 5 was checked, not assumed.** It had been reading the portfolio holdings.
It now filters `table_data` for trap-free names and sorts by rank. Verified
identical on live data (`HST, EXPE, APA, EIX, CF` both ways): the sector cap is
8-of-25 and cannot bind on five rows.

Pinned by `tests/test_dashboard_surfaces.py` (30 tests, 29 of which fail
against the pre-removal code). A *partial* removal is the dangerous state -
`D.portfolio` undefined at render time takes the whole script down and the page
goes blank with every ship gate still green.

If the owner later wants the construction engine gone too, the open questions
are whether turnover is actually used by anything and whether the Excel sheet
is still wanted.
