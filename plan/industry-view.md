# The industry view and commodity ties

**Owner item, 2026-12-13** (`OWNER_FOCUS.md`). He bought two highly ranked stocks without realising
their prices follow oil; the page gave him no way to know. Version 1 shipped the same night. This
file is the queue for what is left. Evidence and limits: `research/2026-12-13-commodity-ties.md`.

## What exists (2026-12-13: v1; gold, copper and industry ties; then researched links, the same night)

**Since the third pass a link is researched and the statistic is the evidence beside it** (note
section 9). `industry_links.json` pins each of the 113 industries, and 119 companies apart from
theirs, to what a filing or agency page says the business depends on; `industry_view.load_links`
reads it and drops a link without a source. `attach()` writes `ctx.tie` only for a commodity a
link names (any size), counts the price-only ties (`price_only`, not printed), puts the links on
each industry row (`lk`) and the companies set apart under `stocks`. The page has one card, What
moves this stock (`movesCard`, `#ctx-tie`), replacing `tieCard` and `industryCard`; `linksOf`,
`linkWords`, `tieNote`. Natural gas (`NG=F`) is the fourth series. Claim `context.researched_links`.
The bullets below describe the first two passes where they still hold.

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
4. **A link needs a source a reader can open** (owner, 2026-12-13; replaces "no hand-made map"). A
   commodity is named on a stock only where `industry_links.json` carries a link with the page it
   came from; the source has to call it a main driver of revenue or a main cost, not list it. **A
   price pattern alone names nothing** - no rule on the series separates Moderna-gold from
   Exxon-oil (note section 9). A link is added, changed or removed by editing that file with its
   source, never by a threshold. "None found" is printed only for an industry that was researched, or
   (2026-12-21) a company set apart whose own filing was read - `industries.read`, from `checked`.
5. **A new price series** needs a free daily source, the same statistic, and researched links that
   name it (natural gas joined on 20 links). It is not added because it flags stocks. Aluminum,
   corn, wheat, soybeans, lumber, steel: links name them, no series is shown yet - queue item 9.
6. **A futures bar from a session still trading is not a close** (`commodity_block`: weekend-dated
   bars and bars dated on or after the fetch day are dropped). Every quote says when it was taken.

## Queue, in order

0. **A second reader for every source** (opened 2026-12-13). **DONE 2026-12-14:** all 150
   links have had two readers (109 of the last 130 confirmed, 21 partly, none refuted; 25 sentences
   rewritten down to what the page says). ~~Left: the 13 links with a `newer_source_offered`.~~
   **DONE 2026-12-14 (06:00):** all 13 moved to the newer filing (Brown-Forman 3, ADM 3, Casey's,
   Domino's, Masco, McCormick 2, Tyson 2 - Tyson's third-party copy replaced by the filing itself) and
   read by a second reader: 10 confirmed, 2 partly, rewritten down to the page (ADM "results move
   with soy crush margins", McCormick "among its most significant raw materials"); Brown-Forman's agave
   and wood reworded to the newer page first. A verbatim match of the old phrase found 2 of 13 - the
   newer filings restate figures (Casey's fuel 63% -> 60.4%, Tyson's feed 53% -> 52%) - so each was
   read, not matched (`research/measurements/2026-12-14-newer-filings-phrase-check.py`).
   ~~Still left: 14 links cite a filing from 2017-2022.~~ **DONE 2026-12-14 (evening, owner-run):** those
   14 and the 14 on fiscal-2022/2023 filings (Union Pacific, Old Dominion, Packaging Corp 3, Mosaic 4,
   Nucor, Home Depot, Micron, Texas Pacific Land 2) were read on the current 10-K and moved - 28 links;
   every filing cited was filed in 2025 or 2026 (136 links in 2026, 40 in 2025, 9 not on sec.gov).
   ~~Still left: the 40 links on a filing made in 2025 where a fiscal-2025 10-K now exists; the 6
   links on pages not on sec.gov (EIA 3, NAHB, Kinder Morgan 2; Coca-Cola's and General Mills's moved 2026-12-15) checked for a newer
   edition.~~ **DONE 2026-12-16 (13:00)**, note section 16: 33 links (the 40 had shrunk) moved to
   their company's current 10-K and Kinder Morgan's 2 from its PDF to sec.gov; second reader 25
   confirmed, 10 rewritten down, 7 narrowed on a note, 0 refuted. 283 of 286 sec.gov links cite the
   newest 10-K (Freeport's January 2026 release kept). EIA and NAHB pages live and unchanged.
   **Recurring:** re-run `research/measurements/2026-12-16-every-link-on-the-newest-10k.py` once the
   calendar-year 10-Ks are filed (from late January 2027) and read each new page before moving. One request every 1.5 s fetched 51 filings with no refusal. The method, for a new link: work through `industry_links.json` a batch at
   a time: open the page, find the words under `evidence`, replace a filing older than three years
   with the current one, replace the four third-party copies with the filing itself. Record what
   was read in the file. A link whose page does not say it comes out.
1. **First run with the block (Mon 2026-12-14, 02:00).** Read the run's "Industry view:" line and
   the live page. The two published-payload tests in `tests/test_industry_view_page.py` skip until
   then and run in the publish gate after; they were run by hand against a rehearsed payload.
   **What to expect** (a local build of run 77fdad0f93a8): 113 industries; 149 companies with a
   researched link (crude oil 45, natural gas 54, gold 4, copper 15); 15 price-only ties not shown.
   If the gate refuses the run on one of those two tests, ask first whether the claim is false.
   **DONE 2026-12-14 (06:00):** the run (`2cfcd57e48da`) published, HEALTH PASS, claims gate PASS
   (2,611); its line read 113 industries, 149 linked (crude 45, gas 54, gold 4, copper 15) - as
   expected - and 16 price-only ties, one more than the local build's 15 (a day's prices). The two
   published-payload tests now run in the suite (skips 3 -> 1). Live site served the run 63 s after
   the push.
2. ~~**Log the tie per run** in `data/context_log/`, like every other context signal, so its
   stability can be read later (how many flagged names change month to month).~~ **DONE 2026-12-26
   (weekend 06:00):** `industry_view.record`, joined by `context_signals.write_context_log` - 13
   `_ctx_tie_*` columns, every stock, unrounded, plus the link keys in force that day. Starts with the
   first data run after the merge (Mon 2026-12-28); earlier logs are not backfilled (the commodity
   series of those days was not kept with them). **Read it no earlier than 2027-01-28**, with a month
   of runs: how many stocks cross 0.20 in or out, and whether any linked stock's printed tie flips.
3. ~~**A daily version.** `context_signals.rate_sensitivity` uses ~13 months of daily returns inside
   `run_screener.py`; the same shape for oil has five times the observations. Compare what the two
   flag before switching, and keep one.~~ **DECIDED 2027-01-02 (weekend 06:00): keep weekly**
   (`research/2027-01-02-daily-or-weekly-commodity-ties.md`). Same year, same stocks: for oil the two
   rank the linked stocks alike (Spearman 0.97) but daily shares come out about half the size (the Epps
   effect, not the closing-time gap), so at the 0.20 bar nine oil-linked stocks - the refiners and
   airlines among them - would read "has not followed crude oil this year". Daily is steadier half-year
   to half-year; the reopening condition is in the note's section 5.
4. ~~Other commodities.~~ **DONE 2026-12-13:** gold and copper; twelve tried (rule 5).
5. ~~Research (a Monday): neutralise, or disclose?~~ **ANSWERED 2026-12-14:**
   `research/2026-12-14-commodity-exposure-in-a-sector-relative-score.md` - disclose; do not
   neutralise in the score (no practitioner scores commodity beta, its premium changed sign; within-
   industry ranking cannot reach Energy under the 10-peer floor). It ends in an **OPEN proposal**: one
   sentence on the card of a stock that sells a commodity, saying its Valuation reads trailing figures
   that move with that price. **Decided and built 2026-12-14 (13:00), reworded** (note section 8.1;
   claim `context.sells_valuation`). Next Monday candidate: normalised earnings
   for commodity producers (its section 10).
6. **The Industries section:** each stock's tie to its own industry is on its What moves this stock card (the Industry card before 2026-12-14) since
   2026-12-13. Still open: a "moved together" figure per industry in the section itself, and each
   industry's median composite - only if a reader can act on them; one figure in, one out.
7. **Sort or filter the ranking by "moves with a commodity"**, if the owner wants it there.
8. ~~Shorten the two-commodity card~~ - done by the third pass: one card, the definition once,
   behind "How this is worked out".
9. **More price series**, where links name a driver with a free daily price (aluminum, corn, wheat,
   soybeans, lumber): rule 5.
10. **Industries the research left thin:** ~~Specialty Industrial Machinery (17 companies, empty; only
   Eaton and A. O. Smith pinned)~~ **done 2026-12-18 (13:00)**, note section 17: 8 more pinned on their own
   10-K (12 links), 7 in `checked` with none found; ~~Aerospace & Defense~~ **done the same session**,
   section 18: Boeing pinned, 11 checked; ~~Engineering & Construction, data-centre
   REITs' electricity, Berkshire and Loews~~ **done 2026-12-19 (weekend 06:00)**, section 19: Equinix and
   Digital Realty pinned on electricity, the other six checked. **Item 10 is finished.** ~~Left from it: the
   four older links section 17 says read like lists (SWK, VRT steel, CARR x2)~~ **re-read the same session,
   section 20: all four out** (lists; second reader agreed), Vertiv's copper kept. **Next of this kind:** the
   industry rows against rule 4 - Electrical Equipment & Parts carries two list sentences (Vertiv steel,
   Hubbell copper), shown in the Industries section though no member inherits them. ~~And the members that inherit an industry link without
   having been read by name.~~ **2026-12-14 (evening):** 22 of them read on their own 10-K and pinned
   (Trane, Johnson Controls, UPS, CSX, Norfolk Southern, Republic, J.B. Hunt, FedEx Freight, Yum,
   Lowe's, NiSource, CRH, Martin Marietta, PACCAR, Ford, Stanley Black & Decker, Colgate, Church &
   Dwight, Clorox, Monster, PepsiCo, Mondelez) - J.B. Hunt and FedEx Freight had been shown "its
   aircraft and trucks" from FedEx's filing. ~~Still inheriting, not read by name (33)~~ **read and pinned 2026-12-14 (night)** - note section 12; 61 links, second reader 53 confirmed / 8 rewritten down / 0 not found. All 23 utilities' filings say fuel and purchased-power cost is recovered from customers; nine carry pass-through links only. **Still left of this kind:** (a) ~~12 companies in a two-source industry show one sentence from the other company's filing~~ **read and pinned 2026-12-15** (note section 13; 23 links where they showed 31, second reader 22 confirmed / 1 rewritten down / 0 not found) - GM, Coca-Cola, Lennox, Carrier, Vertiv, Hubbell, General Mills, Darden, McDonald's, Nucor, Steel Dynamics, Vistra: read each on its own 10-K and pin it (Darden's, McDonald's and Nucor's are among the filings a session can fetch in one pass at one request every 1.5 s); ~~(b) the 19 in `checked` that show their industry's wording - ONEOK first, whose check says 'weak, indirect' under Kinder Morgan's sentence~~ **done 2026-12-15 (13:00)**, note section 15: 8 of the 19 already read their own company's filing; the other 11 and ConocoPhillips pinned to their own fiscal 2025 10-K (21 links, second reader 18 confirmed / 2 rewritten down / 0 refuted), Diamondback's gas left out (3% of revenue), the E&P row moved to ConocoPhillips's fiscal 2025 10-K; ~~(c) the industry rows no company inherits now - 13 since 2026-12-15~~ **done 2026-12-15 (06:00)**, note section 14: 5 rows changed, the 7 links on a fiscal 2024 filing moved to their company's current link verbatim, Regulated Electric gained the fuel-recovery link every member's filing states; agency rows kept (note section 13 lists them; Regulated Electric and Residential Construction among them) - reword each from the filings read (a second reader first). The list as it stood: Bunge (its soybeans and corn are ADM's), Halliburton,
   Baker Hughes, Targa, Williams, NRG, the four homebuilders (NVR, Pulte, D.R. Horton, Lennar - their
   sentence is the NAHB's), and the 23 regulated electric utilities, which share one EIA sentence about
   generating fuel though several (Con Edison, Eversource, Exelon, PPL, CenterPoint) mostly deliver
   power rather than generate it - read those first.

11. **Re-read the links that may read like lists** (opened 2026-12-19, after note section 20 removed four).
   `research/measurements/2026-12-19-list-like-links-census.py` screens every link for any word that could
   carry rule 4 and flags those with none: **74 of 301** (55 company links, 19 industry rows). The screen is
   loose on purpose - most flagged links plainly meet the rule (Freeport mines copper, Mosaic sells potash,
   Nucor's metal margin) - so it is a queue, not a verdict. Read first the ones that say "among" or "one of":
   Ford (steel, aluminum, copper), Tesla (aluminum, steel), Sherwin-Williams (titanium dioxide), Smucker
   (peanuts), Lennar (lumber), Darden (beef and chicken), and the Restaurants (chicken), Electrical Equipment
   & Parts (steel) and Security & Protection Services rows. Same bar, a second reader, the same scripts.
   **First batch done 2026-12-19** (note section 21): Ford (all three), Tesla's aluminum and steel,
   Sherwin-Williams's titanium dioxide and Lennar's lumber out; Smucker's peanuts kept and re-pinned to "the
   most significant of these materials, based on 2026 annual spend". ~~**Next:** Darden, then the three rows.~~
   **Second batch done the same session** (section 22): Darden, McDonald's (the close call) and Hubbell out;
   the Restaurants, Electrical Equipment & Parts and Security & Protection Services rows empty. **Next:** the
   census's remaining flags, close calls first (Dover's copper); expect most to stand.
   **Third batch done 2026-12-19 (13:00)** (section 23): Dover (steel, copper), Amphenol (copper, gold),
   PulteGroup (lumber), Keurig Dr Pepper (aluminum, corn, and coffee - the reader's close call), Mondelez's sugar,
   Kraft Heinz's meat and the Beverages - Non-Alcoholic row's aluminum out; Mondelez's cocoa and Kraft Heinz's
   dairy (with the Packaged Foods row's) and coffee re-pinned to the words that single them out. 148 companies
   with a researched link; census 49 of 273. ~~**Next:** the "principal raw materials" list sentences the census
   cannot see (General Mills's grains on Packaged Foods, Hormel's pork), Hershey's sugar on Confectioners~~
   **Fourth batch done the same session** (section 24): General Mills's grains (the reader's close call) and
   meat, Hormel's feed grain and the Packaged Foods row's grains out; Hormel's pork (fiscal 2026 margin) and
   Hershey's sugar ("most significant raw material requirements") re-pinned. 147 linked; census 48 of 270.
   ~~**Next:** the utilities' "uses natural gas" links (Duke, Edison, Entergy, Evergy, Pinnacle West, Southern,
   WEC) - each card also carries the fuel-recovery link, so the question is whether the gas line adds anything
   rule 4 allows~~ **Fifth batch done 2026-12-20** (section 25): Duke, Southern, Entergy, Pinnacle West and WEC
   re-pinned to the share that makes gas their largest source (energy, generation or owned capacity); Edison
   and Evergy out. **Sixth batch, the same session** (section 26): FirstEnergy's coal, Alliant's generation
   fuel and PSEG's gas. ~~**Next:** the census's sellers and processors, expected to stand.~~ **Seventh batch done
   2026-12-20 (13:00)** (section 27): 35 of the 39 flags stand on their pinned words (triage committed first); 8 read
   on the page - Procter & Gamble's pulp, Carnival's fuel, Weyerhaeuser, ONEOK's crude, Bunge's corn and wheat, ADM's
   corn, the Chemicals row's gas - all meet the bar and are re-pinned (a figure or a named year); none out. **Item 11
   is finished.** Census 36 of 268, every one read. ~~Left of this kind: the empty-card line (12-20 Next 2).~~
   **Done 2026-12-21 (13:00)** (note section 28): CHRW pinned to diesel, EL and WAB in `checked`; the 14 read
   and found to name none now say so on their card.

## Progress

- **2026-12-13 (owner-run):** v1 shipped. 497 stocks measured, 29 at or above 0.20 (16 with, 13
  against); 113 industries. Home page at 375px 4,679px -> 4,781px (one closed section), words as
  loaded 712 -> 723.
- **2026-12-13 (owner-run, late):** gold and copper, and ties to industries. Twelve commodities tried
  under a rule written first; three shown. 36 stocks carry a commodity note (crude 29, gold 5, copper
  5); own-industry share on 385 Industry cards; another industry named on 99. Home at 375px 4,781px ->
  4,760px, words as loaded 723 -> 722.
- **2026-12-13/14 (owner-run, night):** researched links. 113 industries read; 150 links from 89
  pages; 149 companies carry one; 15 price-only pairs no longer printed (Moderna-gold,
  Nvidia-copper, Micron-copper among them). One card, What moves this stock. Natural gas added.
  Home at 375px 4,760px -> 4,781px (a fourth row in the tile's chart); words as loaded 722 -> 722.
- **2026-12-14 (owner-run, small hours):** second reader for every source. 130 claims on 78 pages:
  109 confirmed, 21 partly, 0 not on the page. 25 sentences rewritten, none removed; 8 links moved
  to a newer filing. Note section 10. No page change; the sentences reach readers with the payload.
- **2026-12-14 (06:00, scheduled):** queue item 1 read (as expected) and item 5 researched - disclose,
  do not neutralise; one OPEN proposal for the card. No page change.
- **2026-12-14 (13:00, scheduled):** the proposal decided - accepted, reworded ("cheap" is banned;
  "rise and fall with this price" overstated HD, LOW, WM, RSG). One sentence on the card of the 32
  stocks that sell a commodity, not for a bank; the gloss loses "from filings and agency sources".
  APA's sheet at 375px 5,738px.
- **2026-12-14 (evening, owner-run):** owner asked for the links waiting on a newer filing (already
  moved at 06:00) and then "keep finding improvements". 28 links moved to the current 10-K, 22
  companies pinned to their own filing (35 links; 185 links, 74 companies, 111 pages). Second reader
  on all 63 with the filing and the sentence only: 54 confirmed, 9 rewritten down, 3 more reworded,
  none refuted; every reader's quote found on its page. The tag on a cost link is "a cost" (was "a
  major cost", which said more than most of the pages). TT's card 793px at 375px.
- **2026-12-15 (owner-run):** the 12 companies in a two-source industry were read on their own current
  10-K and pinned: 23 links where they showed 31 (119 companies, 270 links, 149 pages). Second reader:
  22 confirmed, 1 rewritten down, 2 more reworded, none refuted. Two commodities named in one list share
  one sentence. Note section 13.
- **2026-12-14 (night, owner-run):** the 33 companies still on an industry sentence unread by name
  were read on their own current 10-K and pinned: 61 links (107 companies, 247 links, 143 pages).
  First reader wrote from the filing, second reader had the filing and the sentence only: 53
  confirmed, 8 rewritten down, 3 more reworded, none refuted. Five inherited claims were not in the
  company's filing (FirstEnergy's gas, Williams's crude oil, NRG's wholesale revenue, Bunge's crush
  margins and corn milling). Duke's card at 375px 433px -> 585px, inside a part that opens.
- **2026-12-15 (06:00):** queue item 10 (c), the 13 industry rows no company inherits: 5 changed.
  Regulated Electric now carries Evergy's fuel-recovery link beside the EIA's (all 23 members' filings
  say the cost is recovered; the row did not); 7 links on a fiscal 2024 filing moved to the same
  company's current, already second-read link verbatim. Agency rows kept. No stock's card changes.
  **16:30 (owner-run):** one more moved the same way - Packaged Foods' grains link, from General Mills's
  fiscal 2025 report on its own site to its fiscal 2026 10-K (note section 14, last paragraph).
  Note section 14.
- **2026-12-15 (13:00):** queue item 10 (b). The 11 `checked` companies on another company's sentence
  (ONEOK, five E&Ps, Chevron, two refiners, two airlines) and ConocoPhillips pinned to their own fiscal
  2025 10-K: 21 links (131 companies). Second reader 18 confirmed, 2 rewritten down, none refuted.
  Diamondback's natural gas left out (3% of its revenue); gas ties 53 -> 52. Note section 15. Next:
  queue item 0's 40 links on a 2025 filing.
- **2026-12-16 (13:00):** queue item 0 finished. 33 links moved from a 2025 filing to the current 10-K,
  Kinder Morgan's 2 to sec.gov; second reader on all 36: 25 confirmed, 17 sentences narrowed to the
  page (TE's "connectors" and Hormel's "processed meat" are not in the filings; Kinder Morgan's "slow
  drilling" was not either - confirmed on 12-14, refuted in part by a stricter reader). Aptiv's copper
  evidence was a paraphrase; now the page's words. No tie changed. TE's card +19px at both widths.
  Note section 16. Next: queue item 10's thin industries (Specialty Industrial Machinery, Aerospace &
  Defense) or item 2 (log the tie per run).
- **2026-12-18 (13:00):** queue item 10, Specialty Industrial Machinery. The 15 unread members read on their
  own current 10-K under a bar written first: 8 pinned (12 links: Emerson, Dover, Ingersoll Rand, Illinois
  Tool Works, Parker-Hannifin, Generac, Otis, Pentair), 7 none found and in `checked`. Second reader 9
  confirmed, 3 rewritten down, 0 refuted; a second reader agreed on all 7 none-found. Copper ties 16 -> 20;
  157 companies linked. Generac's card 443 -> 667px at 375. Note section 17, which also flags four older
  links (SWK, VRT steel, CARR x2) that read like lists. Then Aerospace & Defense, section 18: Boeing pinned
  (aluminum and titanium), Howmet and nine more in `checked` (Howmet's "mostly" covers "various other
  metals"; second reader). Next: Engineering & Construction, or re-reading the four list-like links.
- **2026-12-19 (weekend 06:00):** queue item 10 finished. The eight companies it still named read on their own
  current 10-K under a bar committed first: Equinix and Digital Realty pinned on electricity (second reader
  rewrote both down to the page: "primarily electricity", "EMEA cost of revenues", "largest expense
  category"); EMCOR, Comfort Systems, Jacobs, Quanta, Berkshire and Loews in `checked` (second reader agreed
  on all six). The 12-18 passage extractor lost passages (a merge bug); fixed, and the 12-18 none-founds
  re-checked by bar phrase - none changes. 160 companies with a researched link. Equinix's card 464 -> 548px
  at 375. Note section 19. Then the four list-like links (section 20): Stanley's steel, Vertiv's steel and
  Carrier's two come out (second reader agreed on all four); Stanley and Carrier carry an empty list so they do
  not fall back to Snap-on's and Lennox's sentences; Vertiv keeps copper ("Primary commodity exposures ...
  copper and aluminum" - the reader missed that sentence; recorded). 158 companies linked, copper 19. Carrier's
  card 554 -> 262px at 375. Then queue item 11 (opened the same session, a census: 74 of 301 links carry no
  word that could meet rule 4), first batch (section 21): Ford's three links, Tesla's aluminum and steel,
  Sherwin-Williams's titanium dioxide and Lennar's lumber out (second reader agreed, Ford's a close call it
  decided); Smucker's peanuts re-pinned to "most significant ... by 2026 annual spend". 156 companies linked,
  copper 18. Second batch (section 22): Darden's, McDonald's and Hubbell's links and the Restaurants, Electrical
  Equipment & Parts and Security & Protection Services rows out (second reader agreed; McDonald's the close
  call). 152 companies linked, copper 17. Allegion's card 613 -> 436px at 375 and now says no link was found.
  Next: item 11's remaining census flags, Dover's copper first.
- **2026-12-19 (13:00):** item 11, third batch (section 23), on six companies' current 10-Ks under a bar
  committed first: 11 links out (Dover 2, Amphenol 2, PulteGroup, Keurig Dr Pepper 3, Mondelez's sugar, Kraft
  Heinz's meat, the Beverages - Non-Alcoholic row's aluminum), 4 re-pinned (Mondelez's cocoa to "a critical raw
  material", Kraft Heinz's dairy and the Packaged Foods row's to "one of our key commodities", Kraft Heinz's
  coffee to its 2025 North American pricing). Second reader agreed on every verdict, called Keurig's coffee
  "strictly does not meet" (out), and caught "offset" where the page says "mitigate". 148 companies linked,
  copper 15, gold 3. Amphenol's card 715 -> 416px at 375. Next: the "principal" list sentences the census
  cannot see, then the utilities' "uses natural gas" links.
  Then the fourth batch (section 24): General Mills's two links, Hormel's feed grain and the Packaged Foods
  row's grains out; Hormel's pork and Hershey's sugar re-pinned. 147 companies linked. Next: the utilities'
  "uses natural gas" links.
- **2026-12-20 (weekend 06:00):** item 11, fifth and sixth batches (sections 25-26), ten utility links on their
  current 10-Ks under a bar committed first (a share of energy, generation or owned capacity that makes the fuel
  the largest, or a named year, or a main revenue driver). Re-pinned to that figure: Duke, Southern, Entergy,
  Pinnacle West, WEC, FirstEnergy (coal), Alliant (gas share), PSEG (gas sets what generators are paid). Out:
  Edison's and Evergy's gas. Two second readers; the first reversed my WEC (kept, on capacity), the second
  reversed my Alliant (kept, on a printed energy table) and struck my WEC caveat as misleading. 147 linked;
  natural gas 50; census 41 of 268 before batch 6. Cards at 1440 / 375: Edison and Evergy 407 -> 315 / 554 ->
  394, Duke 407 -> 426 / 573, Entergy 407 -> 426 / 554 -> 573, Pinnacle West 407 -> 426 / 554, Southern and WEC
  unchanged (WEC 573 at 375); FirstEnergy, Alliant, PSEG after only (407, 426, 407 / 487, 554, 554). Next: the
  census's sellers and processors, expected to stand.
- **2026-12-20 (13:00):** item 11, seventh batch (section 27) - item 11 finished. Bar and triage committed before
  reading; 35 census flags stand on their pinned words; 8 links read on the current 10-K, all meet the bar, all
  re-pinned (Carnival's to its 2025 $109m fuel-price offset, ADM's corn to 2025's higher European corn costs on the
  second reader's finding, Weyerhaeuser's to its segment's 72% of sales). Second reader reworded four. No link
  added or removed, no role or tie changed. Next: the empty-card line.
- **2026-12-21 (13:00):** the empty-card line (note section 28). The three unread empty lists read on their
  current 10-K: C.H. Robinson **does** meet the bar (2025 NAST revenue and costs fell "primarily due to lower
  fuel surcharges driven by" lower diesel prices) and is pinned `tied`, like Expeditors; Estée Lauder and
  Wabtec name lists only and go to `checked`. Second reader: CHRW confirmed after rewording, EL and WAB
  confirmed. The build publishes `industries.read` (set apart, empty, read) and only those 14 cards say "No
  commodity link was found in its own filing"; a payload without `read` stays silent, so the live page
  says nothing false between the merge and the 02:00 run. 148 companies with a researched link on the
  rehearsed page (the build's own count, CHRW included). Next: none
  queued of this kind; the queue's remaining items above.
- **2026-12-26 (weekend 06:00):** queue item 2 - the ties are logged per run. `industry_view.record` measures
  what `attach` puts on the page (all 599 published `tie`/`io`/`ix` figures of run 74f54b93ca8d match it after
  rounding), for every stock; the log gains 13 columns (158 -> 194 KB a day), 1.8 s. It also closed a gap in
  claim `context.logged_every_run` ("every per-stock field the panel publishes is logged"), whose test read only
  the fetch's fields and could not see these three; a test now fails on any new computed field. No page change.
  Next: item 3 (a daily version) can be compared from the log once a month of it exists.
- **2027-01-02 (weekend 06:00):** queue item 3 decided - keep weekly. It did not need the log: one download of
  the same stocks' daily closes over the published run's year was enough (`research/measurements/2027-01-02-daily-vs-weekly-commodity-ties.py`,
  weekly shares rebuilt from it match the run's at Pearson 0.99+). Note: `research/2027-01-02-daily-or-weekly-commodity-ties.md`.
  No page change. Left: items 6 and 7 (the owner's call) and 9 (rule 5); item 2's log is read from 2027-01-28.
