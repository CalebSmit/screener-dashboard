# A stock tied to a commodity, and nothing on its page saying so

**Date:** 2026-12-13 (owner-run). **Kind:** a documented failure, measured. **Changes the score:** no.

## 1. The failure

Owner, 2026-12-13: *"i just bought a stock (APA and CF), because it looked good from this screeners
standpoint, however i did not realize those are very closely alligned with commodities like oil ...
it should say on each stock like for example if they are heavily tied to how oil does, just so people
know a little more research will need to be done. and then they can look at the indsutry section."*

On the published page that day APA ranked 2nd and CF 11th. APA's page gave its sector (Energy) and,
inside the folded company description, its industry. CF's said Materials. Neither said that the
price of a commodity the score cannot see had moved the stock. The eight categories have no input
for any commodity price (`factor_engine.METRIC_COLS`), and scores are ranked **within sector**, so
an oil producer that is cheap against other oil producers scores high on Valuation whatever oil is
about to do.

## 2. What was measured

`research/measurements/2026-12-13-crude-oil-ties.py`, on the published page's own 53 weekly closes
(2025-12-12 to 2026-12-10) and FRED's daily WTI spot price (`DCOILWTICO`, free, no key).

For each stock: the squared partial correlation of its weekly log return with crude oil's, the
market's weekly move taken out of both, signed by direction. The market is the median weekly return
across the run's stocks. It reads as "the share of this stock's weekly moves that crude oil's
explained, beyond the market".

| | |
|---|---|
| Stocks measured | 497 of 498 (40 common weeks required) |
| Median signed share | 0.00 |
| 5th / 95th percentile | -0.135 / +0.134 |
| At or above 0.20 | **29** (16 with oil, 13 against) |
| APA / CF | **+0.36 / +0.49** |
| Crude oil | $84.21 on 2026-12-08; one month -10.8%, three -10.6%, one year +42.6% |

With oil: LYB, CF, COP, OXY, CVX, DOW, FANG, APA, MPC, EOG, PSX, XOM, VLO, DVN, OKE, ADM.
Against: UAL, SHW, PPG, SN, LUV, DAL, ECL, RKT, GEHC, HD, GE, MTD, LULU.
Industry medians at or above 0.20: Oil & Gas Integrated, E&P, Refining & Marketing, Agricultural
Inputs, Chemicals (one stock); against: Airlines, and two one-stock industries.

The owner's reading of his two stocks is what the data shows: over one month APA fell 3.4% and CF
5.1% while crude fell 10.8%.

## 3. The threshold, set before the list was read

**0.20, at least 40 weeks.** Reason: with 52 weekly observations of an unrelated series, a share
that large appears about 6 times in 10,000 (simulated in the script: 12 of 20,000), so across ~500
stocks well under one flag is expected by chance. It was fixed in `industry_view.TIE_THRESHOLD`
before the flagged list was printed and was not moved after: three pipeline companies (KMI, WMB,
TRGP) fall under it and stay unflagged.

## 4. What it is not

- **Not a cause.** The page says "moved the same way", never "because of". CF sells nitrogen
  fertiliser, whose main cost is natural gas; its price still moved with crude this year. Several
  "against" names (GE, MTD, LULU) have no obvious link to oil: 2026 was a year in which crude rose
  43%, and stocks that fell on the days energy rose show up against it. The per-stock chance
  argument in section 3 assumes independent stocks, which stocks in one sector are not.
- **Not a forecast and not in the score.** Settled row "ctx": context is shown beside the score.
  One year of weekly data says how a price has moved, not how it will.
- **Not a complete list.** Oilfield services sit under the threshold (SLB +0.03, HAL +0.14), as
  do three of four pipeline companies. (Gold and copper were added the same night: section 8.)
  No note is not "no exposure"; the Industries section says so, and every stock's page now names
  its industry beside the note's place.
- **Not stable.** One window, one regime. A tie measured in a quiet year for oil would be weaker.

## 5. Tried and left out

- **Natural gas (Henry Hub, `DHHNGSP`).** One stock clears 0.20 and it is UnitedHealth; no gas
  producer does. The spot series is spiky enough that weekly co-movement finds nothing. Not shown.
- **A hand-made map of industries to commodities** ("Oil & Gas E&P: oil"). Rejected for v1: it would
  be this repo's opinion, it has no number a reader can check, and it would have missed CF, LYB, DOW
  and every airline. A measured figure with its threshold is checkable from the page.
- **The raw correlation.** Without taking the market out, a high-beta stock looks tied to oil in any
  year oil and the market moved together (`tests/test_industry_view.py`, second test).

## 6. What shipped

`industry_view.py` (display only; no scoring module imports it): each stock's `ctx.tie` (and, since
section 8, `ctx.io` / `ctx.ix`), `market.commodities`, and an `industries` block in `dashboard_context.js`. On the page: a note on the first
screen of a tied stock's sheet, a card under Before you decide, an Industry card on every stock, the
note on a tied stock's My Holdings card, and an **Industries** section on the home page. Claims
`context.commodity_tie`, `context.commodity_price`, `context.industry_tie`, `context.industry_medians`.
Queue: `plan/industry-view.md`.

## 7. Open questions for a research day

1. What does the literature say about commodity exposure inside a sector-neutral multi-factor
   score - is it a risk a screen should neutralise, or one it should only disclose? Nothing here
   answers that, and nothing here should change a weight (rule 4). **Answered 2026-12-14:**
   `research/2026-12-14-commodity-exposure-in-a-sector-relative-score.md` - disclose, with one
   OPEN proposal for what the disclosure should add.
2. Is a 52-week weekly window the right one? `context_signals.rate_sensitivity` uses ~13 months of
   daily moves; a daily version would have five times the observations. **Answered 2027-01-02:
   keep weekly** - `research/2027-01-02-daily-or-weekly-commodity-ties.md`.
3. ~~Which other commodities have a free daily series clean enough to use?~~ Answered the same
   night, section 8: twelve tried, gold and copper added.

## 8. Gold, copper, and ties to industries (the same night)

Owner, after v1: *"add gold and copper too. if there are any stocks in there that have significant
ties to any commodity or industry, those should be added and connected to the stock"*.

**Written before the run** (the docstring of
`research/measurements/2026-12-13-commodity-and-industry-ties.py`): twelve candidates, all Yahoo
Finance front-month futures - crude, natural gas, gasoline, gold, silver, platinum, copper, aluminum,
corn, wheat, soybeans, lumber; the statistic and threshold of section 2 unchanged; **a commodity
ships only if at least three stocks reach 0.20**; industries by the same statistic against each
industry's median weekly move, the stock itself left out, for industries with three or more others.

**Commodities, as measured** (498 stocks, 51 weeks of futures):

| Commodity | Stocks at 0.20 | Which | Shown |
|---|---|---|---|
| Crude oil | 28 (19 with, 9 against) | section 3's list | yes (FRED spot, as before) |
| Gold | 5 | NEM +0.67, FCX +0.35, ALB +0.31, MOS +0.31, MRNA +0.22 | **yes** |
| Copper | 3 | FCX +0.49, NVDA +0.27, MU +0.22 | **yes** |
| Gasoline | 19 | every "with" name is also crude's | no: repeats crude (weekly moves correlate 0.76) |
| Silver | 7 | NEM, ALB, FCX; against three insurers and a bank | no: repeats gold (0.85) |
| Platinum | 4 | NEM, ALB, FCX | no: repeats gold (0.76) and silver (0.88) |
| Natural gas | 0 | - | no |
| Aluminum, wheat, soybeans | 0 | - | no |
| Corn | 1 | T | no |
| Lumber | - | Yahoo serves no series | no |

The count rule is a floor, not a selection: gasoline, silver and platinum clear it and are left out
because they would put a second and third note on the same stocks for the same reason. The owner
asked for gold and copper, and both clear the floor on their own.

**Crude stays on FRED spot.** Futures and spot agree (signed shares correlate 0.986; the flag sets
differ on 9 stocks near the line), and the spot series is the one v1 published.

**The shipped build** reads two years of futures and so has all 52 weeks: crude 29, gold 5 (NEM
+0.68, FCX +0.35, ALB +0.31, MOS +0.28, MRNA +0.22), copper 5 (FCX +0.50, NVDA +0.28, MU +0.23, ALB
+0.21, NEM +0.20). 36 stocks carry a note; three carry two.

**What to make of the odd names.** Nvidia and Micron with copper, Moderna with gold: the statistic
says their prices moved together beyond the market, not that one depends on the other. Copper is
read as a gauge of industrial demand and so were chip stocks this year; that is a guess, which is
why the page says "how the price has moved, not why". With three commodities the chance figure is
about 0.3% per stock - one or two accidents in 500 - and Moderna is a fair candidate for one.

**A futures price is not always a close.** Yahoo dates the Sunday-evening session as a bar and
serves today's bar while it trades; the 02:00 run would otherwise print a price from a session
five hours old as the day's. `commodity_block` drops weekend-dated bars and any bar dated on or
after the fetch day.

**Industries.** 69 industries have three or more stocks. A stock's tie to **its own** industry
(385 stocks measurable; median share 0.31) goes on its Industry card as a plain figure - it tells a
reader whether the industry's page is a good guide to this stock (APA 0.83; Boeing 0.004).

Ties to **other** industries are where chance bites: 69 comparisons a stock. At 0.20 the first run
found 1,473 pairs over 362 stocks - most of the list, which is not a note. **The bar for naming
another industry was then set at 0.30, after seeing that count and before reading which names it
kept**: a two-sided 3e-5 a test, so the strongest of 69 reaches it by chance for about one stock in
500, the same standard as section 3. Two more conditions, both structural: the same direction only,
and stronger than the stock's tie to its own industry (otherwise the card already says the more
useful thing). 99 stocks get the line - CF: Oil & Gas E&P 0.53; Exxon and Chevron (two-stock
industry): Oil & Gas E&P 0.79; Caterpillar: Electrical Equipment & Parts 0.53. The same caveat as
section 4 applies with more force: industries in one sector move together, so the true chance rate
is above the independent-stock figure.

**An industry's mark is a count, not a median** (changed from v1): "6 of these 9 moved with crude
oil", marked when at least half are tied one way. A median of figures the page does not print could
not be checked from the page; a count of the marks in the table can.


## 9. A link is researched, not inferred from prices (the third pass, 2026-12-13 night)

**Owner:** *"people shouldnt have to guess at like what commodity drives the stock"*; *"make sure they
are accurate, like this doesnt really make sense, for moderna with gold and nvidia and micron with
copper"*; *"you should do research online and like pin each one, and what it is connected to, based
off what you find online"*.

**He was right, and the statistic could not have told us.** Sections 2-8 named a commodity whenever
a stock's price had moved with it at 0.20. `research/measurements/2026-12-13-which-commodity-ties-hold-up.py`
asks what would have separated the real ties from the accidents among the 39 flagged pairs:

| Rule | Keeps | Drops |
|---|---|---|
| same direction in both halves of the year | 39 of 39 | none |
| weaker half at 0.05 or more | 38 | ADM/oil |
| weaker half at 0.10 or more | 34 | CVX, XOM, DVN, OKE, ADM (all oil) |
| the company's own description uses a word for the commodity | 22 | 17, among them MRNA/gold, NVDA/copper, MU/copper |

Every accident held in both halves (Nvidia-copper 0.27 and 0.42; Moderna-gold 0.21 and 0.31), and
the stability rule that drops anything drops Exxon and Chevron. **No rule on the price series
separates Moderna-gold from Exxon-oil.** What separates them is what the companies do. So the
trigger for stating a link moved from the statistic to research, and the statistic became the
evidence shown beside it.

**Method.** Each of the run's 113 industries (Yahoo Finance's) was researched from company annual
reports and agency pages: what commodity or input price, if any, a source says is a main driver of
revenue or a main cost. Each link in `industry_links.json` carries the driver, a role (revenue,
cost, or tied some other way), one sentence, the page it came from and the words that page uses.
A company whose business differs from its industry's is pinned on its own (EQT: natural gas, not
oil; Tesla: lithium; CF: nitrogen fertilizer and natural gas). An industry with no links was
researched and none found; the page says so.

**Result.** 150 links from 89 distinct pages (137 links cite sec.gov filings; the rest EIA, NAHB,
investor-relations sites and four links to third-party copies of a 10-K). 35 industries carry a link;
52 companies are set apart, three of them with none (a freight broker among carriers, a locomotive
builder among railroads, a cosmetics maker among paper-goods makers). 149 companies carry a link.
Fifteen stock-commodity pairs at 0.20 have no link and are not printed, Moderna-gold,
Nvidia-copper and Micron-copper among them; the researchers found no business reason for any of
them and the file's `checked` block says so per company.

**What was dropped, and why (12 links, each in the file's `dropped` block).** A link stays only
where the source calls the commodity a main driver or a main cost. Out: Sysco's diesel (about 0.5%
of sales), Lululemon's petroleum-based fabric (risk-factor wording), Kroger's and Costco's
gasoline (a side business), Constellation's corn (unconfirmed), railroads' natural gas
(second-order, through coal volumes), LyondellBasell's gas-against-oil advantage (not one-way),
Smurfit Westrock (seen in search results only), Dell (trade press), Corpay (8% of revenue), Sempra
(one company for an industry), and pulp moved from the household-products industry to the two
companies it is true of.

**How far it was checked.** A second reader, given only the address and the claim, re-read 12 of
the 89 pages: 11 confirmed on the page, 1 partly (EIA says ammonia is made from natural gas and its
price follows gas; our sentence claims only the first). **The other 77 were read on 2026-12-14 - section 10.**
Known weaknesses, all recorded by the researchers: about twenty links cite filings from fiscal
2017-2019 where a newer one could not be opened; Carnival and Tyson cite a third-party copy;
several industry links rest on one member's filing (midstream on Kinder Morgan, building materials
on Vulcan, regulated gas on Atmos); the packaged-foods link is a composite of three companies'
filings. Until every page has had a second reader this is researched, not verified, and the page
says "researched".

**What the page does with the statistic now.** Beside a link whose driver has a daily price - crude
oil, natural gas, gold, copper - the card shows the same share as before, at any size, and says
which of three things happened: the price moved with it (0.20 or more), against it, or has not
followed it this year. That third case is the useful one. CF buys natural gas (about a third of
its production costs, its 10-K) and its price did not follow gas at all (0%); it moved with oil
producers (53%, the "another industry" row). APA: crude oil 36%, natural gas 1%. A link with no
price series (lithium, steel, cocoa: 94 of the 150) is stated in words with its source and no bar.

**Natural gas joins as a fourth series** (Yahoo `NG=F`). Section 8 left it out because it flagged
nothing; under the new rule a series is shown because researched links name it (20 do), not because
it flags stocks. The other commodities section 8 tried stay out until a link needs one.

**This replaces `plan/industry-view.md` rule 4** ("no hand-made map"). The objection then was that
a map is an opinion a reader cannot check. A map in which every entry cites a page a reader can open
is checkable; one without sources would still be refused, and `load_links` drops any link without one.


## 10. The second reading (2026-12-14)

Four readers were each given a quarter of the remaining pages - 78 pages, 130 claims - with the
address, the sentence and the first researcher's quote, and told to decide from the page alone.

| Verdict | Links |
|---|---|
| Confirmed on the page | 109 |
| Partly: the page supports less than the sentence said | 21 |
| Not on the page | 0 |
| Could not be read | 0 |

**What "partly" was, every time:** the sentence added a detail the filing does not give. "Aluminum
for vehicle bodies" where Tesla only lists aluminum as a raw material; "rises with oil prices" where
Royal Caribbean says only "fuel prices"; "main" or "largest" where the filing says "among". No link
named a commodity the page does not name. **25 sentences were rewritten down to what the page says**
(the 21, and 4 a reader confirmed with a reservation); none was removed. With the first twelve
pages, all 150 links have now had two readers (`second_reader` on each link; `seen` is the phrase).

**A check on the readers.** A script fetched each cited page and looked for the reader's phrase,
ignoring punctuation and markup. 106 phrases are on their page word for word. 4 are the reader's
summary of two sentences or a table (marked `seen_is`). 7 are on PDFs the script did not read; the
20 links from the first twelve pages have no phrase recorded. **13 were not matched:** the readers
offered a newer filing for 21 links, the phrase was found on the newer one for 8 (kept), and for
the other 13 the link stays on the page the reader read, with the address offered recorded
(`newer_source_offered`). The filings site refused further requests (HTTP 403) before those 13
could be read here.

**What is still weak:** 16 links cite a filing from fiscal 2017-2019; 2 cite a third-party
copy of a 10-K; an industry's link still rests on one member's filing.

**The 13, read on the newer filing (2026-12-14, 06:00 session).** Seven filings fetched once each,
1.5 s apart, no refusal. The old phrase was on the newer page word for word for only 2 of 13 -
expected, since a later 10-K restates its figures (Casey's retail fuel 63% of revenue -> **60.4%**
in fiscal 2026; Tyson's feed 53% of the cost of raising a chicken -> **52%**) and rewords - so each
was **read** against its sentence, and the passage that decided it is the link's new `seen`. All 13
moved (`was_source` keeps the old address); Tyson's two now cite the filing on sec.gov instead of a
third-party copy. A second reader, given only the address, a copy of the page and the sentence:
**10 confirmed, 2 partly** - ADM's "so soybean prices drive margins" (the filing ties results to soy
*crush margins*, a spread, not the bean price) and McCormick's "spices are its core raw materials"
(its list starts with dairy). Both rewritten to the reader's narrower wording; Brown-Forman's agave
and wood were reworded to the newer page before reading. Script:
`research/measurements/2026-12-14-newer-filings-phrase-check.py`. ~~Now weak: 14 links cite a
filing from 2017-2022 with no newer one read yet~~ (moved the same evening, section 11); no third-party copy of a filing remains.

## 11. Current filings, and companies pinned to their own (2026-12-14, evening)

**What was wrong.** 28 links still cited a 10-K filed between 2017 and 2024. And 55 companies showed
their industry's sentence sourced from *another* company's filing without having been read by name -
J.B. Hunt and FedEx Freight, truckers, were shown "its aircraft and trucks burn large amounts of
fuel" from FedEx's.

**Method.** The latest 10-K of 51 companies was fetched from sec.gov (the submissions index, then
the filing; one request every 1.5 s, no refusal). For each link the passage was found and read; the
sentence was kept where the newer page says it and rewritten where it does not; the phrase read is
recorded under `seen` and was checked to be on the page (letters and digits only, every fragment).
Then three second readers were each given the filing and the sentence - not the phrase - and asked
whether the sentence says only what the filing says.

**Result.**

| | links | confirmed | said more than the page |
|---|---|---|---|
| moved to the current 10-K | 28 | 23 | 5 |
| new, a company pinned to its own filing | 35 | 31 | 4 |

None refuted. All 63 of the readers' quotes were found on their pages. The nine: "the main raw
material for the hydrogen it produces" (Air Products says it of its steam methane reformers), "passes"
(Atmos: "generally able to"), "the other base metal" (Ford also names copper), "the main raw
materials" (International Paper lists five), "its largest energy cost" (Martin Marietta: typically,
in its building materials business), "lead" (Monster only lists cans first), "follow" (Packaging
Corp: "influenced by"), "a white pigment" (not PPG's words), "bought at market prices" (UPS: exposed
to changes in them). Three more were reworded to the filing's own words where a reader confirmed but
flagged a step (Mosaic's gas, Norfolk Southern's diesel, Republic's fuel fee).

**What changed for a reader.** 22 companies' cards cite their own filing and say "Links are
researched for this company". Three sentences they had inherited are gone because their own filing
does not say them: Lowe's "staple product", Ford's copper as a *primary* raw material, Monster's corn
syrup. The tag on every cost link reads "a cost", not "a major cost" - most pages say "among its raw
materials", and the tag sat beside all of them.

**Still weak (the 33 were read the same night - section 12).** 33 companies inherit an industry sentence unread by name (Bunge's soybeans and corn, two oil-service firms, two
pipelines, NRG, four homebuilders, 23 electric utilities - several of which mostly deliver power and
are told about generating fuel). 40 links cite a 10-K filed in 2025 where a newer one may exist.

## 12. The 33 companies read against their own filing (2026-12-14, night)

**What was wrong.** 33 companies still showed an industry sentence nobody had read against their own
filing: 23 regulated electric utilities (one EIA sentence, "fuel prices, natural gas among them,
change what it costs to generate electricity"), four homebuilders (the NAHB's "framing lumber is a
major material"), Bunge (ADM's soybeans and corn), Halliburton and Baker Hughes (SLB's), Targa and
Williams (Kinder Morgan's), NRG (Vistra's and Constellation's).

**Method.** The 23 utilities' current 10-Ks were fetched from sec.gov (46 requests, one every 1.5 s,
no refusal); the other ten were already on disk. A first reader had each filing and the inherited
sentence and wrote what the company's own filing says, with the passage copied out (72 links drafted;
every passage checked to be on its page). I kept at most two a company - 61 links. A second reader
then had the filing and the sentence only: **53 confirmed, 8 said more than the page, 0 not found**;
all 61 of the second readers' quotes are on their pages.

| | links | confirmed | said more, rewritten down | not found |
|---|---|---|---|---|
| 23 regulated electric utilities | 46 | 40 | 6 | 0 |
| 10 others | 15 | 13 | 2 | 0 |

**What the filings say that the inherited sentence did not.**

- **Every one of the 23 utilities says the cost of fuel, purchased power or gas is recovered from
  customers** - "no material impact", "minimal impact", "without mark-up", "dollar for dollar" in
  their words. The inherited sentence said only that fuel prices change the cost of generating. 14
  of the 23 keep a cost link for the fuel they burn, beside a second link that says the cost is
  passed on; **nine have pass-through links only** (Con Edison, Eversource, FirstEnergy, Exelon,
  Ameren, PG&E, CenterPoint, PSEG, Xcel).
- **Three say they do not generate the power they deliver** (Exelon: "does not generate the
  electricity it delivers"; Eversource's utilities own no generation used to supply customers; Con
  Edison sold its plants other than those that also make steam). They had been told about generating
  fuel.
- **FirstEnergy names no gas-fired plant** - its generation is coal, in West Virginia; natural gas
  went from its card. **PSEG's generation is nuclear**: natural gas reaches it through the power
  price ("lower natural gas prices often result in lower electricity prices, which could reduce our
  margins"), so the link is tagged "tied", not a cost.
- **Williams says its gathering and processing businesses "do not have material direct exposure to
  crude oil prices"** - the inherited crude oil sentence is gone. **NRG describes itself as a retail
  seller**, not a seller of its plants' output at the wholesale price. **Bunge's filing never names a
  crush margin**, and it sold its North American corn milling in 2025.
- **None of the four homebuilders calls lumber "a major material".** D.R. Horton: lumber, drywall
  and cement "are significant components of home construction costs". Pulte: "especially" of six
  materials. NVR: "any significant changes in material costs, primarily lumber". Lennar names lumber
  once, among imported materials whose tariffs raise costs - the weakest of the 61, kept because the
  page says it.

**The eight rewritten down** each dropped a qualifier the filing attaches: "prudently incurred"
(Ameren, WEC), "unless a commission finds a portion of such costs to have been imprudent" (Duke),
"subject to compliance with those regulations" (CenterPoint), "in general" (Edison International),
the utilities only, not the trading segments (DTE), "generally" and gathering-and-processing volumes
(Targa), and "especially" spread over a list (Pulte). Three more were reworded where a reader
confirmed but named a step: Edison International's own filing gives its own-generation share as 15%
in one place and 18% in another, so the sentence carries no figure; Southern's is scoped to its
traditional electric utilities; Xcel's says changes in the cost, not the cost, have minimal effect.

**What changed for a reader.** 107 companies are pinned to their own links (74 before), 247 links on
143 pages. A utility's card carries two sentences where it carried one (Duke: 14 words to 33; its
card at 375px 433px to 585px, inside a part that opens). The file's sentences total 3,288 words
(2,259 before): the second sentence on a utility's card is the one that says the first does not
reach profit, which is the caveat, so it stays.

**Still weak.**

- ~~**12 companies in an industry sourced from two filings show one sentence from the other
  company's**~~ **read and pinned 2026-12-15 - section 13**: GM (Tesla's aluminum), Coca-Cola (Keurig Dr Pepper's cans), Lennox and Carrier (each
  other's), Vertiv and Hubbell (each other's), General Mills (Hormel's meat, Kraft Heinz's dairy),
  Darden and McDonald's (each other's), Nucor and Steel Dynamics (each other's), Vistra
  (Constellation's). None carries a figure; none has been read against the company it is shown for.
- **19 companies whose relation was documented by name on 2026-12-13 (`checked`) still show their
  industry's wording** - Southwest and United (Delta's), five oil producers (ConocoPhillips's),
  Chevron (Exxon's), ONEOK (Kinder Morgan's, where the check itself says "weak, indirect"), Marathon
  and Phillips 66 (Valero's). The sentences are general and the relation is documented; the words
  are not the company's own.
- **The industry rows** for Utilities - Regulated Electric and Residential Construction still carry
  the EIA and NAHB sentences in the Industries section; no company inherits either now.
- 40 links cite a 10-K filed in 2025 where a newer one may exist.

## 13. The 12 companies in a two-source industry (2026-12-15)

Each sat in an industry whose row was built from two companies' filings, so each showed at least one
sentence written from the other company's. All 12 were read on their own current 10-K - nine fetched
that night at one request every 1.5 s, three already held - by the method of section 12: a first reader
wrote each sentence from the filing with its exact quote, and a second had the filing and the sentence
only.

| | companies | links before | links now | confirmed | rewritten down |
|---|---|---|---|---|---|
| The 12 | 12 | 31 | 23 | 22 | 1 |

None was refuted, and every quote from both readers is on its page. The one rewritten down is Nucor's
steel sentence ("It focuses on metal margin" - the filing calls it "one consistent area of focus"). Two
more were reworded after a confirmed verdict that flagged a step: General Motors' hedge is stated as of
31 December 2025, and Vertiv's exposure includes "and related products".

**Fewer sentences, not more.** Where a filing names two commodities in one list, they share one
sentence: steel and aluminum (GM, Lennox, Carrier), grains and meat (General Mills), beef and chicken
(Darden, McDonald's). Copper keeps its own row because it is the one with a measured tie. 363 words
before, 334 now; the file's sentences total 3,623 (3,288 before - the industry rows these companies no
longer use are still in it).

**What was in the other company's filing and not the company's own:**

- **Coca-Cola**: "can prices follow the aluminum market" was Keurig Dr Pepper's. Coca-Cola's filing
  names aluminum cans as a packaging material and says "metals" in its market-risk section; the link is
  left out.
- **General Motors**: "priced by market conditions" was Tesla's. GM's filing lists six raw materials
  that it "primarily" buys; none is called the main one.
- **Carrier**: "a main raw material" and "uses a lot of copper" were Lennox's. Carrier names the three
  metals as examples ("raw materials such as copper, aluminum and steel").
- **Vertiv and Hubbell**: "wiring and electrical parts use copper" is in neither filing. Vertiv's says
  its primary commodity exposures are purchases of copper and aluminum; Hubbell's lists copper among
  ten raw materials.
- **General Mills**: "milk and cheese are major ingredients" was Kraft Heinz's and "pork, beef and
  poultry" Hormel's. Its filing says "meat", in a list of principal raw materials; dairy appears only
  among the ingredient costs it hedges, and was left out for length.
- **Darden and McDonald's**: each showed the other's wording. Darden's filing says the price and
  availability of seven food commodities affect restaurant margins; McDonald's says the markets for
  beef and chicken are particularly volatile.
- **Nucor and Steel Dynamics**: "profit depends on the gap" was Steel Dynamics's and "primary energy
  source" Nucor's. Steel Dynamics calls electricity "a significant input"; both say scrap **and scrap
  substitutes** together are the largest cost.
- **Vistra**: "gas-fired plants often set the power price" was Constellation's. Vistra's filing says
  wholesale electricity prices "generally move with natural gas prices, except in certain
  circumstances", and that the price of electricity affects its purchased-power costs as well as its
  revenue.

**What changed for a reader.** 119 companies are pinned to their own links (107 before), 270 links on
149 pages. On a phone at 375px the opened card is shorter or level for most (General Mills 562px to
356px, GM 609 to 535, Coca-Cola 543 to 469, McDonald's 449 to 356, Vertiv 649 to 649) and taller for
three whose own filing says more than the borrowed line (Nucor 618 to 657, Steel Dynamics 618 to 677,
Vistra 745 to 764). Nothing passes the right edge; the page is 375 wide.

**Still weak.**

- **13 industry rows no company inherits any more** still appear in the Industries section with their
  older wording, among them the eight these 12 companies left, six of whose sentences cite a 2024 or
  2025 filing (GM's, Coca-Cola's, Carrier's, Hubbell's, General Mills's, Hormel's) and three an agency
  (EIA twice, NAHB). Each should be reworded from the filings now read, with a second reader.
- The 19 `checked` companies on their industry's wording (ONEOK first) and the 40 links on a filing
  from 2025 are as section 12 left them.

## 14. The 13 industry rows no company inherits (2026-12-15, 06:00 session)

Every member of these 13 industries is pinned to its own links, so the industry's row shows only in
the Industries section. Each row's links were set beside its members' pinned, second-read links
(listing printed by a throwaway script over `industry_links.json` and the published payload's
industries). Two kinds of fault, and one kind that is not:

- **A row that left out what every member's filing says.** Utilities - Regulated Electric carried only
  the EIA's "higher fuel prices ... may result in higher costs to generate electricity". All 23
  members' own filings (section 12) say fuel and purchased-power cost is recovered from customers, and
  each member's card says so - the industry row did not. It now carries Evergy's fuel-recovery link
  beside the EIA's, verbatim from Evergy's pinned link ("Changes in its fuel and purchased power costs
  are offset in revenues with minimal impact on net income", Evergy 10-K fiscal 2025, second reader
  confirmed).
- **A row citing an older filing of a company now pinned to its current one** - 7 links: GM's steel
  and copper and Tesla's aluminum (fiscal 2024 filings) on Auto Manufacturers, Coca-Cola's corn and
  sugar (fiscal 2024) on Beverages, Carrier's aluminum (fiscal 2024) on Building Products, Hubbell's
  copper (fiscal 2024) on Electrical Equipment. Each now carries the same company's - or, for
  Carrier's aluminum, Lennox's, already the row's source - current link verbatim: GM's "steel and
  aluminum" and "copper" (fiscal 2025), Coca-Cola's "corn syrup" and "sugar" (fiscal 2025), Lennox's
  "steel and aluminum" (fiscal 2025, replacing the row's steel and Carrier's aluminum), Hubbell's
  "copper" (fiscal 2025).
- **Not changed: the agency sources** (EIA on fertilizer's gas, NAHB on lumber) and every row already
  on a current filing. An agency page describes an industry, which is what an industry row is for;
  section 13 listed them as "older wording", but nothing in them is contradicted by a member's filing
  (all four homebuilders name lumber; CF and Mosaic both name gas as the main raw material).

**Second reader.** No sentence was written today: each link moved is byte-for-byte a link that was
given to a second reader with its page when its company was pinned (sections 11-13), so the
sentence-page pair has been read twice already. A row's sentence still says "it" of the named
company, as every company-sourced industry row did before.

**What changed for a reader:** 5 of 113 industry rows; no stock's card (every member is pinned), no
tie, no count in the "Industry view:" line (ties read a stock's own links). Display only.

**One more of the second kind (16:30, owner-run).** Packaged Foods' grains link cited General Mills's
fiscal 2025 report on the company's own site, so a check keyed to sec.gov addresses passed over it. Its
quoted list named dairy; the fiscal 2026 10-K's list does not. The row now carries General Mills's
fiscal 2026 sentence verbatim (second-read on that page, section 13) under the row's own label, "wheat,
oats and corn"; `was_source` keeps the old address. 6 of 113 rows changed in all. The row at 375px: 735px
before and after. Six links are still on pages outside sec.gov: EIA 3, NAHB 1, Kinder Morgan 2.

## 15. The `checked` companies on another company's sentence (2026-12-15, 13:00 session)

Queue item 10 (b) named "the 19 in `checked` that show their industry's wording". Listed by a
throwaway script over `industry_links.json` and the published payload: 19 checked companies were
unpinned and in an industry with links. **Eight of them were already reading their own company's
filing**, because their industry row was written from it (HD, XOM, COP, VLO, DAL, DOW, FCX, NEM). **The
other 11 read another company's**: Apache, EOG, Occidental, Diamondback and Devon on ConocoPhillips's
fiscal 2024 10-K; Chevron on ExxonMobil's; ONEOK on Kinder Morgan's; Marathon Petroleum and Phillips 66
on Valero's; Southwest and United on Delta's. ConocoPhillips joined them, its row being on its fiscal
2024 filing. All 12 current 10-Ks (fiscal 2025, filed 2026-02-05..02-26) were fetched in one pass at
one request every 1.5 s, no refusal (`research/measurements/2026-12-15-checked-companies-own-filings.py`,
which also checks every `evidence` and `seen` fragment is on its page: 42 of 42).

Method as section 12: a first reader wrote each sentence from the filing, a second (three agents, four
companies each) had the filing and the sentences only.

| | companies | links | confirmed | rewritten down | reworded on a note | refuted |
|---|---|---|---|---|---|---|
| Item 10 (b) | 12 | 21 | 18 | 2 | 4 | 0 |

- **Rewritten down:** Devon's and Marathon's "set" (the prices it realizes; that margin) - the filings
  say supply and demand "impact" realized prices and feedstock prices "influence" the margin.
- **Reworded on a reader's note:** EOG's gas revenue rose on price **and** deliveries; ConocoPhillips's
  "lower crude prices cut 2025 revenue $4.6 billion" now sits beside "which rose on higher volumes" (a
  student could have read a fall); Southwest's 19% is "about"; United's fuel is volatile "partly through
  changes in crude oil prices", not "moves with" them. Every sentence is at most 20 words (the file's
  test), which shortened five more.
- **What the company's own filing changed.** The borrowed sentences were generic ("Revenue is the price
  of the oil it produces"); the companies' own say how much: crude oil 80% and gas 11% of Apache's 2025
  production revenue; oil 86% of Diamondback's; EOG's gas revenue up 80%; Occidental's results follow
  oil "and, to a lesser extent, NGL and natural gas", with no commodity hedges at the end of 2025.
  ONEOK's card no longer borrows Kinder Morgan's "affected by the volumes of natural gas": its own filing
  says its 2025 earnings were about 90% fee-based and that lower commodity prices could reduce the
  production its services handle.
- **Left out: Diamondback's natural gas.** Its own table: natural gas sales $400 million of $13,453
  million oil, gas and NGL revenue (3%), against oil's $11,621 million. Its risk factor names "oil and
  natural gas" prices together, and gas is 22% of its production by volume, but a link has to be a main
  driver of revenue (rule 4); the 0.5% diesel and 8% fuel-card precedents in `dropped` were left out the
  same way. Apache's 11% and EOG's 16% were kept, each sentence stating its share.
- **The refiners** carry two links of their own: the margin on refined products they sell, and crude oil
  as a feedstock that influences it. Natural gas and NGLs appear in Phillips 66's feedstock list only, so
  no gas link (a list is not a main cost).
- **The Oil & Gas E&P row** is inherited by no one now; its two links moved to ConocoPhillips's fiscal
  2025 10-K, each phrase checked on that page (`was_source` keeps the old address).

**What changed for a reader:** 12 cards. One tie fewer (Diamondback-gas; the "Industry view:" line's
natural gas count 53 -> 52 against today's published run, nothing else moved). Card at 1440px / 375px,
published -> rehearsed: ONEOK 407 -> 446 / 581 -> 600px, Apache 463 -> 463 / 637 -> 656, Diamondback
463 -> 371 / 637 -> 516, United 315 -> 335 / 441 -> 480; the page stays 375 wide. Apache's and
Diamondback's Valuation note is still on the card. Display only.

**Still left of this kind:** none on another company's sentence among the `checked`. Queue item 0's 40
links on a 2025 filing where a fiscal-2025 10-K exists, and the 9 pages not on sec.gov, are as before.

## 16. Every filing link on the company's current 10-K (2026-12-16, 13:00 session)

Queue item 0's remainder, re-counted before starting
(`research/measurements/2026-12-16-links-on-a-2025-filing.py`): **33 links on 21 filings made in 2025**
(the plan's "40" had shrunk as sessions 11-15 moved links) and **6 links on pages not on sec.gov**
(EIA 3, NAHB 1, Kinder Morgan 2). Method as section 15, written into the fetch script before any page
was read: the newest form 10-K from each company's submissions, one request every 1.5 s, no refusal.
Every current 10-K was filed between 2025-12-18 (Deere, fiscal year to 2 November 2025) and 2026-12-04
(HP, fiscal 2026).

**Matched, then read.** 22 of the 33 links had every fragment of `evidence` and `seen` on the current
10-K word for word; the other 11 were read on the new page and their phrases replaced with the page's
(Tesla's list lost cobalt; TE's purchases are fiscal 2026's, 194 million pounds of copper where 2025 was
191; Albemarle's and Deere's moved from an earnings release to the 10-K, A. O. Smith's and Copart's from a
10-Q). Kinder Morgan's two Midstream links moved from the company's PDF copy to the same 10-K on sec.gov,
whose words are identical. **Found on the way:** Aptiv's copper link, already on its current filing,
quoted "are copper and resins" where the page says "include copper and resins" - the only one of the 36
whose `evidence` was not the page's own words; corrected. After the move every fragment of all 36 is on
its page (`2026-12-16-links-to-the-current-10k.py verify`: 0 missing).

**Second reader** (four agents; the filing as text and the sentence only):

| | links | sentences read | confirmed | rewritten down | refuted |
|---|---|---|---|---|---|
| Queue item 0 | 36 | 35 | 25 | 10 + 7 narrowed on a note | 0 |

- **Rewritten down (10):** Allegion's two (the page says "market prices", not metal markets, and lists
  steel without saying locks are made from it); Chipotle's avocados ("guacamole" is on the page only as a
  menu item it might stop serving; "fluctuate", not "volatile"); TE's three ("connectors" is not on the
  page - copper is for "cable, contacts, and other parts", gold and silver "for plating"); Hormel's two
  ("processed meat" appears nowhere in the filing - "principal raw materials ... include pork, turkey,
  beef, chicken"); Royal Caribbean ("significant cost" is not there; "increases in fuel prices have ...
  materially and adversely affect[ed] our business" is); Kinder Morgan's crude-oil link (the filing never
  says low prices slow drilling - it says low commodity prices "could result in a slowing of supply to
  our pipelines"). That last one had been **confirmed** on 2026-12-14 against the PDF: the same words, a
  stricter reader.
- **Narrowed on a reader's note (7):** confirmed sentences a reader flagged as broader than the page -
  Deere "its equipment" (the page: agricultural equipment), Eaton's two (the page lists major raw
  materials for the company, not by product line), LyondellBasell ("follow price trends" is said of
  energy costs), P&G's two ("significant exposures", not "significant cost"), Tesla's steel ("products",
  not vehicles).
- **The six pages not on sec.gov:** the two Kinder Morgan links moved (above). The three EIA pages and
  the NAHB page answer (HTTP 200) and still carry their `evidence` words
  (`2026-12-16-agency-pages-still-say-it.py`); EIA's two articles are dated 2011 and 2022 and are the
  agency's explanation of a mechanism (ammonia from natural gas; refining margins), not a figure that
  ages, so they stay.

**What changed for a reader:** 21 companies' cards and the four industry rows that a company inherits
(Allegion, Constellation, FedEx, Kinder Morgan; the Packaged Foods and Household rows show only in the
Industries section). No link added or removed, no commodity tie changed (rehearsed run: crude 44, gas
52, gold 4, copper 16, as published). Display only. Words in every link's sentence 4,006 -> 4,007 (the 15
that changed length 190 -> 191, `2026-12-16-link-words.py`). Card at 1440px / 375px, published ->
rehearsed (`2026-12-16-shot-moves-card.py`): TE 498 -> 517 / 694 -> 713px (the copper sentence is a line
longer), Allegion 478 / 613 and Kinder Morgan 407 / 600 unchanged; the page stays 375 wide.

**Checked across the whole file, not just the links moved:** of 286 sec.gov links (149 companies), 283
cite the company's newest 10-K or a later filing (`2026-12-16-every-link-on-the-newest-10k.py`, one
submissions request per company, no refusal). The other three are the Copper row's, on Freeport's
fourth-quarter 2025 results release (8-K, 2026-01-22), three weeks before its 10-K: the release's cash-flow
sensitivities ($330 million per $0.10 a pound of copper) are the estimate for 2026 that a reader wants, so
they stay. Deere's newest 10-K is the one filed in December 2025.

**Still left of this kind:** none. The next reason to move a link is a new annual filing: Deere's
fiscal 2026 10-K in December 2026, calendar-year companies' from late January 2027 - re-run the
last script by 2027-03-02, when they are all filed, and move a link only after reading its new page.

## 17. Specialty Industrial Machinery, read company by company (2026-12-18, 13:00 session)

`plan/industry-view.md` queue item 10 named this industry first: 17 members in the run, an empty
industry row, only Eaton and A. O. Smith pinned. The other 15 were read on their own current 10-K
(`research/measurements/2026-12-18-specialty-machinery-own-filings.py`; fiscal 2025 for 13, fiscal
2026 for Emerson and Parker-Hannifin, filed 2026-01-29..2026-12-16; one request every 1.5 s, no
refusal). **The bar was written into the script before a page was read** - plan rule 4: the filing
calls the commodity a main, major, principal or primary raw material or its most significant exposure,
or says its price moved results in a named year. A commodity in a list of things used does not count.

| | companies | links | confirmed | rewritten down | refuted |
|---|---|---|---|---|---|
| Pinned | 8 | 12 | 9 | 3 | 0 |
| None found (`checked`) | 7 | - | 7 of 7 agreed by a second reader | - | - |

- **Pinned** (`2026-12-18-apply-specialty-machinery.py`): Emerson ("major requirements for basic raw
  materials include steel, cast iron ... aluminum"), Dover (raw materials "primarily metals"; steel,
  copper, aluminum named as the volatile ones, "our operating results are exposed"), Ingersoll Rand
  ("most significant commodity exposures are to cast iron, aluminum and steel"; copper "a primary
  component of motors"), Illinois Tool Works ("primarily steel, resins and chemicals"), Parker-Hannifin
  (steel and copper among "the principal raw materials in our products"), Generac ("primary raw material
  inputs are steel, copper and aluminum", which affect "our costs of goods sold"), Otis (2024 costs
  "partially offset by ... lower commodity prices, primarily steel"), Pentair ("principal materials ...
  mild steel, stainless steel"). Four copper links carry the copper price series (copper ties 16 -> 20).
- **Rewritten down on the second reader's note (3):** Dover's "mainly metals, and steel prices in
  particular" - the page names metals *and components*, and steel, copper and aluminum together; Generac's
  ordering made plain; Otis's credit is to "commodity prices, primarily steel", not to steel alone.
- **None found (7), each in `checked` with what the filing does say:** AMETEK (base metals from limited
  suppliers), Rockwell (names no commodity), IDEX (names none), Xylem (seven commodities in a list of
  what is "commonly used"), Nordson (its principal materials are parts; gas and electricity named only as
  energy sources), Cummins (forward purchases of platinum, palladium and iridium, $65 million committed,
  never called principal), GE Vernova (commodity groups only). A second reader, given the seven filings
  and the question but not this reading, found the same for all seven; it called Cummins the closest.
- **The industry row stays empty.** Ten of 17 members now carry their own links; the row describes
  none of the seven others, so their cards keep "No commodity link was found for this industry."
- **Found on the way, not acted on:** this reading is stricter than some links written on 2026-12-13/14.
  Stanley Black & Decker's steel ("made from metals including steel, zinc, copper ..."), Vertiv's steel
  ("a variety of raw materials, including steel") and Carrier's two ("raw materials such as") read like
  lists, which rule 4 says do not count, though a second reader confirmed each sentence against its page.
  A later session should re-read those four against the rule, not the sentence.

**What changed for a reader:** 8 cards gain links. 157 companies carry a researched link (149 in the
published run); copper ties 20 (16), crude 44, gas 52, gold 4, as published. Card at 1440px / 375px,
published -> rehearsed (`2026-12-18-shot-moves-card.py`): Generac 344 -> 459 / 443 -> 667px, Dover
273 -> 407 / 310 -> 554px, Xylem 273 / 310 unchanged; the page stays 375 wide. Display only.

**Still left in queue item 10:** Engineering & Construction (4), data-centre REITs' electricity, Berkshire
and Loews (Aerospace & Defense: section 18).

## 18. Aerospace & Defense, read company by company (the same session)

The 12 members of the run, read on their current 10-K by the same script and the same bar
(`2026-12-18-aerospace-defense-own-filings.py`; "titanium" and "fuel" added to the search words before a
page was read). GE was already in `checked` for oil (its customers' fuel, not its own cost); its 10-K
names no main raw material either, so its note stands.

- **Pinned (1): Boeing** - "The most important raw materials required for our aerospace products are
  aluminum ... titanium ... and composites". Second reader: confirmed.
- **Not pinned: Howmet.** The first reading proposed "raw material purchase commitments are mostly
  aluminum, titanium, cobalt and nickel". The second reader found the page says "consist mostly of
  aluminum, titanium, cobalt, nickel, *and various other metals*" - "mostly" covers the whole list, so it
  names no main metal. It goes to `checked` with the page's words; the bar is not bent for a company whose
  business is plainly metal parts.
- **None found (9 more, all in `checked`)**, a second reader agreeing on every one: Lockheed (aluminum,
  titanium, specialty steel are "other important materials ... on which certain of our products rely"),
  RTX (six metals sourced abroad; its 2024 titanium charges came from changing suppliers under sanctions,
  not a price), General Dynamics (expects no material impact from commodity prices), L3Harris (metals in a
  list), Northrop, Huntington Ingalls, TransDigm, Textron (none named), Axon (petroleum-based components,
  not called a main cost).

**What changed for a reader:** Boeing's card gains a link (273 -> 315px at 1440, 310 -> 394px at 375). The
industry row stays empty, so the other 11 cards still say "No commodity link was found for this
industry" - now true of each company's own filing as well as the row. No price series added (aluminum and
titanium have none; plan rule 5). The rehearsal's line: 158 companies with a researched link.

## 19. The last thin industries: Engineering & Construction, the data-centre REITs, Berkshire and Loews (2026-12-19, weekend 06:00)

The eight companies queue item 10 still named, each read on its own current 10-K
(`research/measurements/2026-12-19-thin-industries-own-filings.py`, fetched one request every 1.5 s,
no refusal; fiscal 2025 for seven, fiscal 2026 for Jacobs). The bar was written into the script and
committed before a page was read: rule 4 as on 2026-12-18, plus two clauses - electricity counts for a
data-centre owner only if the filing calls power a main or significant cost or says its price moved
results; for a conglomerate the commodity must move the whole company's results, not one subsidiary's
line (`research/measurements/2026-12-19-apply-thin-industries.py` applies the reading).

| | companies | links | confirmed | rewritten down | refuted |
|---|---|---|---|---|---|
| Pinned | 2 | 2 | 0 | 2 | 0 |
| None found (`checked`) | 6 | - | 6 of 6 agreed by a second reader | - | - |

- **Pinned: Equinix and Digital Realty, electricity** (role "a cost", no price series - plan rule 5).
  Equinix: market risk from "fluctuations in the prices of certain commodities, primarily electricity",
  and 2025's lower EMEA cost of revenues was "primarily due to lower utilities costs as a result of
  decreases in power prices in Germany, Netherlands and the United Kingdom". Digital Realty: "utilities
  expense, which is our largest expense category, the vast majority of the expense is passed directly
  through to our customers". **Both rewritten down** on the second reader's note: Digital Realty's first
  draft said utilities were "chiefly electric power" (the page never says power is most of it) and its
  largest "expense" (the page: "expense category"); Equinix's said "main commodity" and "European
  costs" (the page: "primarily electricity", "EMEA cost of revenues").
- **None found (6), each in `checked`:** EMCOR (copper and steel are examples of its commodity price
  risk; gasoline for its ~14,400 vehicles), Comfort Systems (commodities and finished products are
  40-45% of average project cost, but no commodity is named in that share and the costs are "in many
  cases" recoverable - the closest call, the second reader said), Jacobs (commodity prices move its
  customers' investment), Quanta (copper, steel and aluminum in a list; customers typically supply most
  materials), Berkshire (subsidiaries name their own - BNSF's fuel expense fell $256 million in 2025 on
  lower fuel prices, Pilot's fuel sales, IMC's tungsten - none a main cost or revenue of the whole
  company), Loews (Boardwalk has "little to no direct commodity price exposure"; Altium's resin is an
  unconsolidated subsidiary's). The industry rows stay empty.
- **A defect in the method, found and fixed.** The passage extractor reused from 2026-12-18 merged
  each new window into the last span whenever it began before that span's end - true of every match
  earlier in the page than one already seen - so a later search word's earlier passages were lost
  (EMCOR: 1 passage where there are 18; its Item 7A copper-and-steel sentence was among those lost). My
  first EMCOR note ("raw materials only as an inventory line") was written from the cut passages; the
  second reader, searching the filing itself, quoted the missing sentence, and the note was rewritten.
  The fetch script now carries a correct `spans_of`. **The 2026-12-18 readings were re-checked:** a
  search of all 18 of that day's none-found filings for the phrases that would carry the bar
  ("principal/primary/main/major/most important raw material", "most significant commodit", "largest
  expense/cost", and others - `barcheck`) finds only Nordson's "principal materials" (parts, as section
  17 says) and Huntington Ingalls' "key raw materials" (none named). That day's second readers had also
  searched the filings themselves. No reading changes.

**What changed for a reader:** two cards gain a link. Equinix's card 385 -> 427px at 1440, 464 -> 548px at
375; Digital Realty's 385 -> 427px / 464 -> 567px; EMCOR's unchanged (273 / 310px), still "No commodity
link was found for this industry". The page stays 375 wide. Display only. **Queue item 10 is finished.**

## 20. The four links that read like lists, re-read against rule 4 (the same session)

Section 17 found four links, written 2026-12-14/15, whose sentences a second reader had confirmed were
on their pages - but "is it on the page" is not rule 4's question, which is whether the page calls the
commodity a main cost or shows its price moving results. Each was re-read on the company's current
10-K against the rule (`research/measurements/2026-12-19-apply-list-like-links.py`; the fetch and
`barcheck` from section 19, the bar stated in the fetch script before the pages were fetched).

| Link | What the filing says | Reading | Second reader |
|---|---|---|---|
| Stanley Black & Decker, steel | made from "resins, ferrous and non-ferrous metals including, but not limited to, steel, zinc, copper, brass, aluminum and nickel"; commodity exposure "particularly brass, nickel, resin, aluminum, copper, zinc, steel, and energy" | a list - **out** | agreed |
| Vertiv, steel | "a variety of raw materials and components, including steel, copper, aluminum"; Item 7A the same list | a list - **out** | agreed |
| Carrier, steel and aluminum | "raw materials such as copper, aluminum and steel" (Item 1 and a risk factor); Item 7A names no metal and no hedge | a list - **out** | agreed |
| Carrier, copper | the same two lists | a list - **out** | agreed |
| Vertiv, copper (kept, for comparison) | "Primary commodity exposures are price fluctuations on forecasted purchases of copper and aluminum and related products" (its hedging note); it hedges copper and aluminum | meets "primary ... exposure" - **kept** | called it a close "does not meet": it searched the lists and Item 7A and did not find the hedging-note sentence. The sentence is on the page (`verify`), and it is the one the link quotes, so the link stays; the disagreement is recorded rather than settled by me alone. |

Stanley and Carrier now carry an empty list in `stocks` - `load_links` keeps a company listed with no
links and the page then states nothing for it - rather than falling back to their industry rows, which
were written from Snap-on's and Lennox's filings and do not describe them. What their filings do say is
in `checked`.

**What changed for a reader:** Stanley's card 387 -> 296px at 1440 (547 -> 414px at 375), Carrier's 407 ->
224px (554 -> 262px), Vertiv's 478 -> 426px (687 -> 593px). Copper ties 20 -> 19 (Carrier); 158 companies
with a researched link (160 after section 19). **Found, not acted on:** the Electrical Equipment & Parts
industry row still carries the Vertiv steel sentence and Hubbell's "copper is among the raw materials" -
both lists; no member inherits the row (all three are pinned), but the home page's Industries section
shows it. A re-read of the industry rows against rule 4, as this section did for company links, is the
next piece of this work.

## 21. Queue item 11, first batch: the "among its raw materials" links (the same session)

After section 20, `research/measurements/2026-12-19-list-like-links-census.py` screened every link for a
word that could carry rule 4 (a rank, a share, a dependence, a year's move, a pass-through) and flagged
**74 of 301** with none - a loose screen, most of whose hits plainly meet the rule (a miner's copper, a
fertilizer maker's potash). The first batch read is the links whose own sentence says "among" or "one of",
on five companies' current 10-Ks (`research/measurements/2026-12-19-apply-among-links.py`):

| Link | Strongest page words | Reading | Second reader |
|---|---|---|---|
| Ford, steel and aluminum | "base metals such as steel and aluminum face tariff-related impacts ... Overall, the net impact on us and our suppliers has been higher material costs" | first reading: keep, re-pinned to that sentence | **does not meet (close)**: the cost rise is put on commodities as a group, beside battery metals and palladium - **out**, as Howmet's "mostly" was |
| Ford, copper | Item 7A's list only | out | agreed |
| Tesla, aluminum and steel | "Our products use various raw materials including aluminum, steel, lithium, nickel and copper" | out (lithium kept) | agreed |
| Sherwin-Williams, titanium dioxide | a risk factor's list of raw materials | out (oil-based raw materials kept: "a significant portion ... derived from ... petrochemical ... feedstocks, notably propylene") | agreed |
| Lennar, lumber | a list of five imported materials on which tariffs raised costs | out | agreed |
| Smucker, peanuts | "The most significant of these materials, based on 2026 annual spend, are green coffee, peanuts, oils, fats, flour, sugar, and fruit" | **meets** - re-pinned to this sentence; the card says "among the most significant ... by fiscal 2026 spend", not "second", since the page does not say the list is ranked | meets (close) |

Ford and Lennar keep an empty list so they do not fall back to their industry rows (another company's
filing, or the NAHB's); what each filing says is in `checked`, and Tesla's and Sherwin-Williams's dropped
links are recorded there beside the ones kept.

**What changed for a reader:** Ford's card 459 -> 224px at 1440 (627 -> 281px at 375), Tesla's 550 -> 368px
(714 -> 527), Lennar's 315 -> 224 (394 -> 262), Sherwin-Williams's 478 -> 387 (667 -> 574), Smucker's 407
(487 -> 507 at 375, the longer sentence). 156 companies with a researched link; copper 18. **Left in item
11:** Darden's beef and chicken, the Restaurants, Electrical Equipment & Parts and Security & Protection
Services rows, then the rest of the census's flags, which are mostly expected to stand.

## 22. Queue item 11, second batch: Darden, McDonald's, Hubbell, Allegion and three industry rows (the same session)

`research/measurements/2026-12-19-apply-item11-batch2.py`, on each company's current 10-K:

| Link | Strongest page words | Reading | Second reader |
|---|---|---|---|
| Darden, beef and chicken (and the Restaurants row's chicken, the same sentence) | "food commodities, including beef, pork, chicken, seafood, cheese, butter, and produce"; hedges "principal ingredient, labor, and energy costs, including, but not limited to coffee, butter, wheat, soybean oil, pork, beef, diesel fuel, gasoline, and natural gas" | a list - out | agreed, "not a close call" |
| McDonald's, beef and chicken (and the Restaurants row's beef, the same sentence) | "The commodity markets for some of the ingredients we use, such as beef and chicken, are particularly volatile" | **the close call**: two items, singled out - but "such as" gives examples, and the page ranks them by how volatile their markets are, not by how large a cost they are; no commodity is named behind its 2025 food and paper costs | refuse, leaning; it said this is the one pair that would pass if "named as particularly volatile" were to count. Out, under rule 4 as written. |
| Hubbell, steel and copper (and the Electrical Equipment & Parts row's copper) | "Raw materials used in the manufacture of Hubbell products primarily include steel, aluminum, brass, copper, bronze, zinc, nickel, plastics, elastomers and petrochemicals" - ten items, everything it uses | a list - out (Illinois Tool Works's "primarily steel, resins and chemicals", three items, stays) | agreed |
| Vertiv's steel sentence on the Electrical Equipment & Parts row | section 20 | out | agreed (section 20) |
| Allegion, the Security & Protection Services row's steel, and brass and zinc | "We purchase a wide range of raw material, including steel, zinc, brass and other non-ferrous metals, and are exposed to volatility in the prices of these and other commodities" | a list - out | agreed; "closer than Hubbell" (the three metals recur in Items 1, 1A and 7A) |

**Rows:** Restaurants, Electrical Equipment & Parts and Security & Protection Services are now empty -
"researched, none found". Allegion, which inherited its row, now says "No commodity link was found for this
industry"; the other members carry their own entries (Darden, McDonald's and Hubbell an empty list).

**What changed for a reader:** Darden's card 315 -> 224px at 1440 (414 -> 262 at 375), McDonald's 315 -> 224
(394 -> 262), Hubbell's 498 -> 296 (727 -> 435), Allegion's 478 -> 344 (613 -> 436). 152 companies with a
researched link; copper 17. The census's other flags are expected mostly to stand (they carry words the
screen did not list, or describe a company that sells or processes the commodity); a session reads them as
it did these, the close calls first: Dover's copper ("among the metals whose volatile prices its operating
results are exposed to").

**A note on what the rule now does to the page.** Over sections 20-22, 21 links came out (15 company
links, 6 on industry rows) and one was
re-pinned; none was refuted as false - each sentence was on its page. What changed is the bar: a filing
that lists a metal among ten things it buys has not told a reader that metal moves the stock. A card that
says nothing is the honest result, and plan rule 3 already says a stock without a mark can still depend on
a commodity.

## 23. Queue item 11, third batch: Dover, Amphenol, Kraft Heinz, Mondelez, PulteGroup, Keurig Dr Pepper (2026-12-19, 13:00 session)

The census flags whose sentence was written from a list of materials, Dover's copper (section 22's close
call) first. Same bar as sections 20-22, written into `research/measurements/2026-12-19-item11-batch3-passages.py`
before a passage was read; the current 10-Ks (the filings the links already cited), passages around each
commodity's name, the MD&A searched for a named year. Applied by
`research/measurements/2026-12-19-apply-item11-batch3.py`.

| Link | Strongest page words | Reading | Second reader |
|---|---|---|---|
| Dover, steel and copper | "commodity pricing can be volatile, particularly for various grades of steel, copper, aluminum and select other commodities" (Item 1); Item 7A: "such as aluminum, steel, copper and various precious metals, among others" | a list - out (section 22's close call; the steel link, not flagged, is the same sentence) | does not meet; no year in which a metal moved results |
| Amphenol, copper and gold | "a wide variety of raw materials ... including (i) precious metals such as gold, silver and palladium, (ii) aluminum, steel, copper, titanium and metal alloy products (iii) copper wire and optical fiber, and (iv) plastic materials" | a list - out | does not meet (both); Item 7's "Inflation and Costs" names no metal |
| PulteGroup, lumber | "especially lumber, steel, concrete, resin, copper, and petroleum-based materials" | six items - out, as Lennar's was (section 21) | does not meet; Item 7 puts 2025's margin fall on incentives, land and impairments |
| Mondelez, cocoa | "cocoa, which is a critical raw material for our chocolate and biscuits & baked snacks portfolios" (1A); "higher overall raw material (particularly cocoa)" (Item 7, 2025) | **meets** - re-pinned from the list sentence ("buys and uses large quantities") | meets; sentence supported |
| Mondelez, sugar | the same list; 2025: "partially offset by lower sugar, grains and energy costs" | a list - out | does not meet |
| Kraft Heinz, dairy products (and the Packaged Foods row's dairy, the same sentence) | "hedging our costs for one of our key commodities, dairy products, is difficult" (1A) | **meets** - re-pinned; "major ingredients" was not on the page | meets; sentence supported (dairy costs fell in 2025 - the card does not say they rose) |
| Kraft Heinz, meat | "particularly for coffee, meats, and eggs" (Item 7, 2025) | a "particularly" list of three - out | does not meet (borderline) |
| Kraft Heinz, coffee beans | "Higher pricing was taken in certain categories to mitigate higher input costs, primarily in coffee" (Item 7, North America, 2025) | **meets** - re-pinned from "it hedges coffee bean prices" | meets; **"offset" overstated** (the same paragraph says costs "more than offset higher pricing") - the card says "mitigate" |
| Keurig Dr Pepper, aluminum and corn (and the Beverages - Non-Alcoholic row's aluminum, the same sentence) | "principal raw materials ... approximately 55% of our cost of sales ... green coffee, water, aluminum cans and ends, PET bottles ..." (some fifteen items); Item 7A's "principal commodities risks" names nine | "principal" over everything it buys, as Hubbell's "primarily" over ten (section 22) - out | does not meet (both) |
| Keurig Dr Pepper, coffee (not flagged by the census) | the same lists; Item 1 gives green coffee its own sourcing paragraph, 1A one on "volatility in coffee prices" | first reading: keep, on the subsection | **close call, strictly does not meet**: the filing never calls coffee key or principal outside the lists, and Item 7 puts 2025's U.S. Coffee profit fall on "ingredients, materials, and productivity, inclusive of tariffs" without naming coffee. **Out** - a paragraph on how volatile a price is was refused for McDonald's (section 22) |

**Rows:** Beverages - Non-Alcoholic loses its aluminum link (Keurig Dr Pepper's sentence); its two Coca-Cola
sweetener links stand. Packaged Foods' dairy link was Kraft Heinz's list sentence written up as "major
ingredients"; it is re-pinned to the same words as Kraft Heinz's card.

Dover, Amphenol, PulteGroup and Keurig Dr Pepper keep an empty list and a `checked` line saying what
their filing does say, so none falls back to an industry row written from another company's filing.

**What changed for a reader** (rehearsed page, card height at 1440 / 375): Dover 407 -> 224 / 554 -> 262,
Amphenol 519 -> 336 / 715 -> 416, PulteGroup 315 -> 224 / 414 -> 262, Keurig Dr Pepper 459 -> 224 / 581 ->
262, Kraft Heinz 459 -> 387 / 581 -> 487, Mondelez 368 -> 315 / 487 -> 414. Page 375 wide each time, no JS
error. The rehearsal's line: **148** companies with a researched link (152 before); copper 17 -> 15, gold 4 -> 3.
Census: 49 of 273 links flagged (59 of 284 before).

**Left in item 11:** the 49 flags, which are mostly sellers and processors of the commodity (miners,
refiners, utilities' generating fuel). Two kinds not yet read and likeliest to fall: the "principal raw
materials" list sentences the census does not flag because they carry the word "principal" (Packaged Foods'
General Mills grains, Hormel's pork - five items, kept on section 22's reading of Illinois Tool Works's three,
but read again against Keurig's fifteen), and Hershey's "substantial quantities of sugar, corn products" on
the Confectioners row. Then the utilities' "uses natural gas" links (Duke, Edison, Entergy, Evergy,
Pinnacle West, Southern, WEC), which name a fuel without calling it a main cost - though every one of those
cards also carries the fuel-recovery link section 12 found in all 23 filings.

## 24. Queue item 11, fourth batch: the "principal" list sentences - General Mills, Hormel, Hershey (the same session)

The census cannot flag a sentence that carries "principal", so a list called principal passed it. Same bar,
same passages script (keys added before reading), applied by
`research/measurements/2026-12-19-apply-item11-batch4.py`:

| Link | Strongest page words | Reading | Second reader |
|---|---|---|---|
| General Mills, grains (and the Packaged Foods row's, the same sentence) | "The principal raw materials that we use are grains (wheat, oats, and corn), meat, vegetable oils, sugar, vegetables, fruits, nuts, and other agricultural products" (Item 1); "some of our principal ingredient and energy costs, including grains ..." (1A, 7A); "a grain merchandising operation ... principally wheat and oats" | first reading: keep (close), on the short hedged list and the grain operation | **close call, strictly does not meet**: "including", "some of", and no year in which a grain price moved results (Item 7 says only "input cost inflation"). **Out** - the split Ford's steel (section 21) and Keurig's coffee (section 23) went out on |
| General Mills, meat | only the nine-item principal list | out | does not meet |
| Hormel, pork | "The principal raw materials used by the Company include pork, turkey, beef, chicken, and nuts" (Item 1); "Gross profit as a percent of net sales increased to 16.0 percent from 15.6 percent ... as favorable pork input costs were partially offset by higher beef input costs" (Item 7, fiscal 2026) | **meets** - re-pinned to add the year | meets; sentence supported |
| Hormel, feed grain | "Production costs from raising turkeys are subject to fluctuations in input costs, including grain prices and fuel costs" | a list - out | does not meet |
| Packaged Foods row, meat (Hormel's principal list) | four of the five principal items are meats | kept | meets |
| Hershey, sugar (the Confectioners row, which Hershey inherits) | "Our most significant raw material requirements include cocoa products, sugar, corn products, dairy products, wheat, peanuts and almonds" (Item 7); sugar has its own Item 7 price paragraph | **meets (close)**, Smucker's reading (section 21) - re-pinned; the old sentence's "candy, chocolate and biscuits" was not Hershey's page | close call; sentence supported word for word; Item 1 puts sugar below cocoa, which the card says ("beside cocoa") |
| Hershey, cocoa | "the most significant raw materials we use to produce our chocolate products"; 2025 gross margin 47.3% -> 33.5% on "higher commodity costs from cocoa" | kept as written | meets |

General Mills keeps an empty list and a `checked` line. **What changed for a reader** (1440 / 375): General
Mills 315 -> 224 / 394 -> 262, Hormel 387 -> 315 / 468 -> 394, Hershey 368 / 487 (the same height, a truer
sentence). The rehearsal's line: **147** companies with a researched link. Census: 48 of 270.

**A note on close calls across sections 20-24.** Five times the first reader and the second split, the first
keeping and the second calling it "strictly does not meet" (Ford's steel, Vertiv's copper the other way,
McDonald's, Keurig's coffee, General Mills's grains); each was decided for the stricter reading but Vertiv's,
where the reader had missed a sentence. The rule doing the work is rule 4's "calls it a main ... cost", read
literally. A food company whose 10-K never ranks its ingredients now shows no commodity even where a reader
would guess one (General Mills and grain); plan rule 3's sentence that a stock without a mark can still depend
on a commodity is what covers that, and the 06:00 session's idea of a line on an empty card ("its own filing
names no main commodity") would say it on the card itself.

## 25. Queue item 11, fifth batch: the regulated utilities' "uses natural gas" links (2026-12-20, weekend 06:00)

Seven utility cards (Duke, Edison, Entergy, Evergy, Pinnacle West, Southern, WEC) each carried a gas line
saying the company uses or buys gas, beside a fuel-recovery line saying the cost is passed to customers. The
bar, committed in `research/measurements/2026-12-20-item11-utilities-gas.py` before a page was read: the gas
line stays only where the company's own 10-K singles gas out - names it the primary / largest fuel, or gives a
share of generation, fuel cost or owned capacity that makes it the largest single fuel, or says its price moved
reported results in a named year. A list of fuels or plants does not count, nor does fuel expense or revenue
moving with a pass-through cost; a gas-distribution business counts only if gas prices move its results. The
seven current 10-Ks are the filings the links already cited (one request every 1.5 s, no refusal). Applied by
`research/measurements/2026-12-20-apply-item11-batch5.py`.

| Link | Strongest page words | Reading | Second reader |
|---|---|---|---|
| Duke | "Natural gas and fuel oil 33.5 %", nuclear 27.5 %, coal 14.5 %, purchased power 22.5 % of "Total sources of energy" (Item 1, its electric utilities); price sentences in Item 7 explain fuel expense, which is recovered; gas distribution: "changes in natural gas costs ... have no material impact on operating results" | **meets** (the figure includes fuel oil) - re-pinned from the fuel list ("coal, hydroelectric, natural gas, oil ...") | meets; **reworded**: 33.5% is of all energy sources including power bought in, not of generation, and the table is the electric segment's |
| Southern | "a mix of 20% coal, 51% natural gas, and 19% nuclear in 2025"; Item 1: "Southern Power's supply of electricity is primarily fueled by natural gas"; gas distribution costs "do not affect net income" | **meets** - re-pinned | meets; sentence confirmed |
| Entergy | 2025 sources of generation, Utility row: CT / CCGT 38 %, Legacy Gas 8 %, nuclear 28 %; footnote (b) "Represents natural gas sourced for Simple Cycle Combustion Turbine units and Combined Cycle Gas Turbine units" | **meets** - re-pinned; 46% is the sum of the two, shown with its parts | meets; **reworded**: "legacy gas" is not "turbines", and the table is sources of generation, 18% of it purchases |
| Pinnacle West | Item 2 "Owned Capacity (MW)": Total Combined Cycle 2,014 (both plants gas), Total Combustion Turbine 1,708 (72 MW oil), nuclear 1,146, coal 970, Total Capacity 6,257; its 2025 energy mix is a chart with no text figures | **meets on capacity** - re-pinned from "six natural gas power plants" | meets on capacity; by energy it cannot be confirmed (58% of 2025 supply was "clean resources") |
| WEC | Item 2: "Total natural gas-fired plants 44 4,193", coal 2,695, "We own 8,375 MWs"; by 2025 sales coal 30.5 % is the largest single row (gas combined cycle 24.1 %, steam 0.8 %, gas/oil peakers 7.9 %) | first reading: **out**, on the energy table | **close call, leans meets** on capacity, which is the bar's own arm and Pinnacle West's ground. **Kept.** An energy caveat I added ("coal ... was its largest single 2025 source") was struck by the section 26 reader: the filing's gas rows together are 32.8% of 2025 sales, above coal's 30.5%, so the caveat misled. The card says capacity only |
| Edison | "SCE requires natural gas to fuel its Mountainview and peaker plants"; "approximately 15% of power delivered to SCE's customers in 2025 came from SCE's own generating facilities"; "exposure to commodity prices is not expected to impact earnings" | **out** - a description of plants | does not meet |
| Evergy | 2025 fuel mix: coal 47 %, "Natural gas and oil 7"; 2026 capacity: coal 37 %, natural gas and oil 27 % | **out** - a list, gas a minor fuel | does not meet |

The second reader was given the bar and the filings but not my verdicts; its WEC reading reversed mine, and
taking it keeps one rule for capacity across Pinnacle West and WEC. The 20-word bound on a link's sentence
(`tests/test_industry_view.py`) shortened four sentences after the reader saw them; the shortened ones went to
the sixth batch's reader (section 26). Edison and Evergy keep their fuel-recovery line, so neither card is
empty and neither falls back to the Regulated Electric row (a company's own list replaces its industry's).

**What it does not change.** Every kept card still carries the line saying fuel cost is recovered from
customers; the gas line now says *how much* of the company runs on gas, which is what a reader needs to judge
whether the gas bar beside it means anything. The Regulated Electric industry row (EIA's "fuel prices, natural
gas among them") is an agency row, kept by section 13, and no company inherits it.

## 26. Queue item 11, sixth batch: FirstEnergy, Alliant, PSEG (the same session)

The three other utility links the census flags, under the same bar with an addendum committed before their
pages were read ("could" in a risk factor is not a named year). A fresh second reader took these and the five
section 25 sentences the 20-word bound had shortened. Applied by
`research/measurements/2026-12-20-apply-item11-batch6.py`.

| Link | Strongest page words | Reading | Second reader |
|---|---|---|---|
| FirstEnergy, coal | Item 2, "FirstEnergy controls the following generation sources": "Coal-fired:" Harrison 1,984, Fort Martin 1,098, OVEC 78 - 3,160 of "Total 3,677" MW (net generation 17,277 of 18,028 thousand MWh); "Due to the ENEC, fuel expense has no material impact to earnings" | **meets on capacity** - re-pinned from "owns coal-fired ... facilities", keeping the no-earnings-impact clause | meets; **reworded** "owns" -> "controls" (OVEC is an entitlement) |
| Alliant, generation fuel | "a fuel mix that includes natural gas, renewable resources and coal" (Item 1); "We may not be able to pass on all of the changes in costs" (1A) | first reading: **out** - a list and a "may" | **close call; the gas half meets**: Item 1's printed sources of electric energy for 2025, "Gas 12,440 ... Coal 7,724 ... Total 33,822" (thousand MWh) - gas the largest row (owned and bought wind together 9,535). Checked on the page; **re-pinned to gas's share**, coal named as the next fuel. The sentence is mine on the reader's finding, checked against the table |
| PSEG, natural gas | "In the competitive markets where we operate ... natural gas prices have a major impact on the price that generators receive for their output" (1A, stated as fact); Item 1: "a major influence on the price that generators will receive" | **meets** on rule 4's revenue arm - re-pinned from the risk factor's "could reduce our margins" | **close call, leans meets**; against: the nuclear production tax credit "help[s] to mitigate the exposure to potential downside market volatility" (it paid nothing in 2025: gross receipts were too high), and no named year in which gas prices moved results |

Section 25's shortened sentences: Duke, Entergy, Pinnacle West and Southern confirmed; WEC's caveat struck (row
above). Pinnacle West's sentence understates gas (its gas peakers add 1,636 MW) without being wrong.

**Across sections 25-26.** Ten utility links read: eight kept and re-pinned to a figure on their own page that
makes the commodity their largest source of energy, generation or owned capacity (Duke, Southern, Entergy,
Pinnacle West, WEC, FirstEnergy, Alliant) or calls its price a major driver of what the company is paid (PSEG);
two out (Edison, Evergy). This batch went the other way from sections 20-24, where most list sentences came out:
a utility's 10-K prints its fuel mix, so where a food company's lists gave no ranking, these tables gave one.
Both readers' reversals of a first reading (WEC, Alliant) went toward keeping, on figures the first reading had
not found or had weighed differently; both were checked on the page before they were taken.

## 27. Queue item 11, seventh batch: the sellers, processors and service companies (2026-12-20, 13:00)

The census (`2026-12-19-list-like-links-census.py`) still flagged 39 links after section 26: 26 company links, 13
industry rows. The bar and a triage were committed before any page was read
(`research/measurements/2026-12-20-item11-sellers-processors.py`): a SELLS link needs a segment, a revenue share
or words saying the commodity's price moves results; a BUYS link needs the filing to single it out, a cost share
or a named year; a TIED link needs a reported business whose demand the commodity's price or volume moves. Lists
and a bare "may" do not count.

**Triage - 35 of the 39 flags stand on the words already pinned, not re-read this session:** the company's own
product, processing or margin (ADM soybeans and ethanol, Bunge's soybean processing, Mosaic's product prices, Nucor's metal margin, Phillips 66 and Marathon's
refining margins, Vistra and Constellation's power prices, Packaging Corp's containerboard price provisions, the
Copper and Farm Products rows, the Independent Power Producers row); a customer-spending line that names the
commodity's price (Baker Hughes, Halliburton, the Oil & Gas Equipment & Services and Midstream rows); a
pass-through line (Exelon, Alliant's gas rates, the Regulated Gas row, the Regulated Electric row's EIA sentence,
section 13); figures pinned in section 26 (FirstEnergy, Alliant); a word the census does not list but the bar
accepts (Copart "particularly the per ton price for crushed car bodies", HP "especially ... increasing memory and
storage costs", Royal Caribbean "have ... materially and adversely affect[ed]", Occidental "to a lesser extent"
beside its oil line, Expeditors and FedEx Freight on fuel and surcharges, the Waste Management rows, the
Integrated Freight row, Brown-Forman's "most significant commodities exposures" on the Wineries & Distilleries row,
Dow's "generally follow price trends in crude oil and natural gas" under the Chemicals row's feedstock line).

**Read on the current 10-K (8 links): four census flags (Procter & Gamble, Carnival, Weyerhaeuser, ONEOK) and four
list sentences the census cannot see because they carry "primarily" or "principal" or sit beside a flagged line
(Bunge's corn and wheat, ADM's corn, the Chemicals row's gas). All meet the bar; none comes out.** Applied by
`research/measurements/2026-12-20-apply-item11-batch7.py`.

| Link | Pinned words before | Page words that meet the bar | Second reader |
|---|---|---|---|
| Procter & Gamble, pulp | "resins and paper-based materials like pulp" | "significant exposures to certain commodities ... in particular certain oil-derived materials like resins and paper-based materials like pulp" (bar 2) | meets; rests on "in particular" alone, no cost share |
| Carnival, ship fuel | "Increases in fuel costs ... may adversely impact" | consolidated 2025 operating expenses "partially offset by: $109 million - lower fuel prices including the impact of the cost of emission allowances" (bar 2, named year) | meets; **reworded** - the $109m includes emission allowances, and it offset a $309m rise rather than cutting expenses |
| Bunge, corn | "primarily consisting of corn, wheat, barley, cotton, pulses, and sugar" | 2025: "higher sales prices and volumes in our global corn business"; 2024: "lower average sales prices in our global corn and wheat businesses" (bar 1) | close call, meets; **reworded** to "sales prices" (its own, not the market's). Against: only net sales move (pass-through is mechanical for a merchandiser); the 2025 rise was mainly Viterra |
| Bunge, wheat | the same list | 2025: "partially offset by lower average sales prices in our global wheat business"; 2024 as above (bar 1) | the same close call; **reworded** so 2025 reads as an offset |
| ADM, corn | "principal raw materials: oilseeds, corn, wheat, and other grains" | my reading: corn 13% of 2025 revenue ("Concentration of Revenues by Product") | meets, **on other words**: 13% is sells evidence on a buys link; 2025's "EMEA was impacted by higher corn costs" (bar 2, named year) - checked on the page (MD&A overview, "current year") and taken; wheat kept beside corn, ethanol dropped (it is fermented, not milled) |
| Weyerhaeuser, lumber and wood products | "Some of our wood products, such as lumber ..." | Wood Products "Total segment net sales $ 4,957" of "Net sales $ 6,905"; "$217 million decrease in oriented strand board sales attributable to a 25 percent decrease in sales realizations" (bar 1) | meets clearly. Against: structural lumber, the largest line, rose $131m; $565m is bought-in building products |
| ONEOK, crude oil | "Lower commodity prices could reduce crude oil, natural gas and NGL production" | "Our Refined Products and Crude segment is exposed to volumetric risk due to demand for Refined Products and crude oil" (bar 3) | close call, meets on volume. Against: earnings ~90% fee-based; refined-products demand "historically been stable" |
| Chemicals row (Dow), natural gas | "purchases natural gas, primarily to generate electricity" | "Feedstock and energy costs generally follow price trends in crude oil and natural gas" (bar 2) | close call, leans meets. Against: Dow's feedstocks are NGLs and naphtha, gas is one of six key raw materials, no cost share; one company's page standing for an industry row (the convention since section 13) |

No role changed: Bunge's corn stays "tied" and ADM's corn "buys", so no card gains or loses the sells-valuation
sentence (claim `context.sells_valuation`). Census after: 36 of 268 - Procter & Gamble, Carnival and Weyerhaeuser leave it; ONEOK's re-pinned line has no
word from its list and stays flagged, read.
**Across section 27:** item 11 is finished. The census's remaining flags are what the census was expected to
leave - links whose words meet rule 4 without using one of its listed words. Sections 21-27 read its close calls and the list sentences
it could not see; the 36 it still flags have each been read, here or in an earlier section, against rule 4.

## 28. The empty card: the three set-apart companies never read, and what a read empty list says (2026-12-21, 13:00)

**The gap.** 15 companies were set apart with an empty list. 12 had a `checked` reading of their own filing;
C.H. Robinson, Estée Lauder and Wabtec - the three set apart on 2026-12-13 because their industry's sentence
did not describe them (section 9: a freight broker among carriers, a locomotive builder among railroads, a
cosmetics maker among paper-goods makers) - had none. The page stated nothing for all 15, a rule pinned
that night because those three had not been read. So a reader of Darden's or McDonald's card - where beef
is the first thing a student would expect - could not tell "read, none found" from "never looked".

**Read on the current 10-K** (fetched one page at a time; a second reader given only the addresses, the
bar and the sentences):

| Company | What the filing says | Verdict | Second reader |
|---|---|---|---|
| C.H. Robinson (fiscal 2025) | "NAST total revenues and direct costs decreased primarily due to lower fuel surcharges driven by a year-over-year decrease in diesel fuel prices"; "we believe fuel costs essentially act as a pass-through cost to our truckload business" | **meets the bar** (bar 2, a named year's results moved by the price) - pinned `tied`, diesel, key oil, as Expeditors is | confirmed after rewording: "contract carriers", not "truckers it hires", and pass-through is truckload only. Taken: "It passes truckload fuel through as surcharges; lower 2025 diesel prices cut its North American revenue and costs." |
| Estée Lauder (fiscal 2026) | "The principal raw materials ... are essential oils, alcohols and specialty chemicals" - no cost share, no price effect; commodity prices only in a list of supply risks; gross margin put on "inflation ... as well as tariffs" | none found - `checked` | confirmed; its Item 7A (not reached by the reader) was read here: currency forwards only |
| Wabtec (fiscal 2025) | "We purchase energy, steel, aluminum, copper, rubber and rubber-based materials, chemicals, polymers and other key manufacturing inputs"; results name "metals, energy and other commodity costs" as a group | none found - `checked` | confirmed; Item 7A names interest rates and currencies only |

**The line.** With every empty list read, "none found" is the same finding for a company that the page already
prints for a researched industry, and rule 4's own reason for silence ("none found is a finding; not
researched is not") now points the other way. The card of a company set apart with an empty list says "No
commodity link was found in its own filing." Two guards keep it from outrunning the reading:

- the build publishes `industries.read` - the set-apart, empty companies with a `checked` reading carrying an
  address - and the page prints the line only for those. A company set apart and not read still gets nothing;
- `tests/test_industry_view.py` fails if any empty list lacks such a reading.

The first guard also matters for timing: the published payload still listed CHRW as empty, so a page change
keyed on the empty list alone would have told CHRW's readers "none found" between the merge and the 02:00 run.
Keyed on `read`, an older payload stays silent.

**What changed for a reader.** 14 cards gain one line (Darden 224 -> 273px at 1440; Wabtec 336 -> 385; at 375 the
card sits in a folded section and was read as text). C.H. Robinson's card gains a diesel row with its sentence
and filing; its price has not followed crude oil this year (tie 1%), and the card says so. Word count: one
nine-word sentence on 14 cards, nothing removed; the CHRW sentence is 18 words, inside the 20-word bound.
Display only (settled row "ctx").
