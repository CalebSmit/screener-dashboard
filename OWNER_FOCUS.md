# Owner focus queue

**This is how the owner tells the nightly session what to work on.**

Write what you want in plain English and save the file. That is the whole
process — no formatting rules, no ticket numbers, no need to say where in the
codebase it lives. The next code session (6:00 AM, Mon–Fri) reads this file
**before** it reads the weekly rotation, and open items here outrank the day's
nominal focus.

You do not need to be precise about *how*. "The sector chart is useless" is a
perfectly good item; working out what to do about it is the session's job. If
an item turns out to be a bad idea, the session will say so in
`NIGHTLY_LOG.md` and explain why rather than silently skipping it.

Two things still outrank this file, and neither is negotiable:

1. **A broken data loop or a failing ship gate.** A stalled pipeline means the
   tool stops improving at all, so it gets fixed first. The session will say in
   the log that it deferred your item and why.
2. **The four ship gates.** Nothing here can authorise a push that fails them.

---

## Open

- **2026-12-29 - A second opinion: a qualitative order beside the quantitative one, for the top 25.**
  **Published 2027-01-01** on the owner's word ("ya you can publish", then "yes merge it"): the branch is merged
  to `main`, the "AI read" button is live, the prompts are frozen as `v1` with the audited rubric.
  **Milestone 10 is registered** (`research/experiments/second-opinion-registry.yaml`, 2027-01-01): the knowledge
  probe put each model's price knowledge in late 2025, so Test 1 keeps its July-November window (899 filings);
  the memorization check passed. **Test 1 is on at 30 filings a night since 2027-01-01** (owner: "do whatever
  you need to do"): about 400 model calls a night for two weeks, then about 150. To stop it, set
  `second_opinion.settings.TEST1_FILINGS_PER_NIGHT` to 0. First read made (GE, 17 calls).
  Owner asked for a button that shows a qualitative and a quantitative ranking for the top 25 - *"a
  really good first step"*. His choices of 2026-12-16..17: no API key, run it like the nightly sessions;
  *"bull and bear debate, show it right away"*. The spec is `plan/second-opinion/` (v6, twelve milestones;
  `BUILD-ORDER.md` is the queue). **Display only: it never touches a score, the published Rank,
  `signals.json` or a trade** (`DECISIONS.md`, "The second opinion").
  **Milestone 1 built 2026-12-29 (owner-run), on branch `second-opinion`, not pushed and not merged:**
  the offline core - the filing reader, the evidence pack's pure layer, the quote check, the number check
  and the advice-word list - with no network request and no model call. Nothing a reader sees yet;
  `PUBLISH_VIEW` is `False` and stays so until the owner says otherwise. **Milestone 2 built the same
  day:** filings for the top 30 fetched from SEC by code (381 requests, none refused), cached and
  measured; the pack and section caps set from that; three faults the live filings showed fixed
  (`NIGHTLY_LOG.md`, 2026-12-29 09:50). Still no model call. **Milestone 3 built the same day:** the model
  client, the prompts and schemas, and two calls on one name (MAS) through the CLI with no API key - 8
  findings, every quote exact (`NIGHTLY_LOG.md`, 2026-12-29 12:07). **Milestone 4 built the same day:** the full read (prior, three lenses, two blind advocates, support check, swapped judge runs, plain judge), live on six names - all six read, 55 of 55 advocate quotes exact, the swapped judge runs agreed on 28 of 28 scored parts, and the two-run judge design kept (`NIGHTLY_LOG.md`, 2026-12-29 13:10). **Milestone 5 built 2026-12-30:** the night runner, news and falsifier resolution; one live night capped at 40 calls read 3 names and wrote a complete `latest.json` for all 30 (`NIGHTLY_LOG.md`, 2026-12-30 20:17). **Milestone 6 built 2026-12-30:** official records beside the read (Medicare coverage proposals, Federal Register, FDA device recalls, the 8-K scan), code only and never scored; the live run made 19 requests in 22 seconds and printed 17 lines for the top 30 (`NIGHTLY_LOG.md`, 2026-12-30 22:16). Consumer recalls (CPSC) and the insurers' disaster line stay off until the owner says yes. **Milestone 8 built 2026-12-31:** every full run now writes a fourth payload file, `dashboard_second_opinion.js` - a placeholder while `PUBLISH_VIEW` is off - and a tracked daily log; nothing a reader sees changed. **Milestone 7 built and registered 2026-12-31** on the owner's word ("you may start a scheduled task"): `Screener Second Opinion`, 21:15 Sunday to Thursday, 3-hour limit, first run tonight. **It points at the `second-opinion` worktree until the branch is merged; after the merge, run `scripts/register-tasks.ps1` from the main checkout and move `data/second_opinion/` across.** This branch is owner-run: a scheduled session does
  not pick it up.

- **2026-12-13 - Say when a stock is tied to a commodity, and give an industry view.** Owner, in chat:
  *"i just bought a stock (APA and CF), because it looked good from this screeners standpoint, however i
  did not realize those are very closely alligned with commodities like oil ... it should say on each
  stock like for example if they are heavily tied to how oil does, just so people know a little more
  research will need to be done. and then they can look at the indsutry section."*
  **Version 1 shipped the same night (owner-run).** Measured on the page's own weekly closes: crude oil's
  weekly moves explained 36% of APA's and 49% of CF's beyond the market's; 29 of 497 stocks reach 20%
  either way. A tied stock now says so on the first screen of its page, in a card under Before you decide
  and on its My Holdings card; every stock has an Industry card; the home page has an **Industries**
  section (each industry's companies in rank order, recent moves, crude oil). Context only - the score is
  untouched. **It reaches the live site with the first data run after 2026-12-13.**
  **Later the same night** - owner: *"add gold and copper too. if there are any stocks in there that
  have significant ties to any commodity or industry, those should be added and connected to the
  stock"*. Done: gold and copper beside crude (twelve commodities tried under a rule written first;
  the other nine repeat these three or flag nothing). 36 stocks carried a price-flagged note (replaced the same night, below) - crude 29, gold 5,
  copper 5. Each stock's Industry card now says how much the rest of its industry explained of its
  moves, and names another industry where that one explained more (99 stocks; CF: Oil & Gas E&P 53%).
  What it does not do: one year of weekly data, and "moved with", not "because of". Queue: `plan/industry-view.md`; evidence: `research/2026-12-13-commodity-ties.md`.
  **Third pass, the same night** - owner: *"people shouldnt have to guess at like what commodity drives
  the stock"*; *"make sure they are accurate ... moderna with gold and nvidia and micron with copper"*;
  *"do research online and like pin each one"*. Done: every industry researched from filings and agency
  pages (`industry_links.json`, 150 sourced links); a commodity is named only where a source explains
  it, so the three he named are gone; one card, What moves this stock, with a bar per link.
  **Second reader done 2026-12-14:** all 150 links read twice; none refuted, 25 sentences rewritten down to what the page says (`research/2026-12-13-commodity-ties.md` section 10). ~~Open: 13 links wait on a newer filing~~ - **moved 2026-12-14 (06:00)**, each read on the newer filing
  and by a second reader (2 sentences narrowed to the page). ~~Open: 14 links still cite a 2017-2022
  filing~~ - **done 2026-12-14 (evening):** every link that cites a filing now cites one filed in 2025 or 2026
  (28 moved), and 22 companies that showed their industry's sentence from another company's filing are
  pinned to their own (185 links, 74 companies); second reader on all 63, 12 reworded, none refuted. A cost
  link's tag reads "a cost", not "a major cost". **2026-12-14 (night):** the 33 companies still on a sentence
  nobody had read against their own filing (23 electric utilities, four homebuilders, six others) are read and
  pinned - 107 companies, 247 links; second reader on all 61, 11 reworded, none refuted. A utility's card now
  says its fuel cost is passed to customers, which every one of the 23 filings says. **2026-12-15:** the 12 companies
  that showed a sentence from another company's filing (GM, Coca-Cola, Nucor and nine more) are read and pinned -
  119 companies, 270 links; 23 sentences where they showed 31, second reader on all, 3 reworded, none refuted.
  **2026-12-15 (06:00):** the Industries section's Regulated Electric row now says fuel cost is
  recovered from customers, as all 23 members' filings do; 7 industry-row links moved to their
  company's current filing (queue item 10 c, done).
  **2026-12-15 (13:00):** the 11 companies still showing another company's sentence (ONEOK, Apache, EOG,
  Occidental, Diamondback, Devon, Chevron, Marathon, Phillips 66, Southwest, United) and ConocoPhillips now
  read their own 2025 10-K, and say how much: crude oil is 80% of Apache's production revenue, gas 11%.
  Diamondback no longer shows natural gas (3% of its revenue). Queue item 10 (b), done.
  **2026-12-16 (13:00):** every link that cites a filing now cites the company's newest 10-K (33 moved
  from 2025 filings; 283 of 286 checked against sec.gov) and was read again by a second reader: 17
  sentences narrowed to what the filing says (TE's copper is for "cable and contacts", not
  "connectors"; Hormel's filing never says "processed meat"), none refuted, no tie changed.
  Open: `plan/industry-view.md` queue item 10, the industries the research left thin.
  **2026-12-18 (13:00):** Specialty Industrial Machinery read company by company: 8 more cards say what
  their own 10-K calls a main raw material (steel, copper, aluminum - Generac, Parker-Hannifin, Ingersoll
  Rand, Dover, Emerson, Illinois Tool Works, Otis, Pentair); 7 filings name none, and their cards still say
  so. Then Aerospace & Defense: Boeing's card now says aluminum and titanium are its most important raw
  materials; the other 11 filings name no main commodity. Next in item 10: Engineering & Construction.
  **2026-12-19 (weekend 06:00):** the last thin industries. Equinix's and Digital Realty's cards now say
  electricity is a cost, in their own 10-K's words (Equinix: its commodity price risk is "primarily
  electricity", and lower power prices cut its 2025 EMEA costs; Digital Realty: utilities are its largest
  expense category, mostly passed to customers). EMCOR, Comfort Systems, Jacobs, Quanta, Berkshire and
  Loews name no main commodity; their cards still say so. Queue item 10 is finished. Then four older links
  were read again against the rule they should have met, not just checked for being on the page: Stanley
  Black & Decker's steel, Vertiv's steel and Carrier's steel, aluminum and copper only appear in lists of
  materials, so they are gone; Vertiv keeps copper, which its filing calls a primary exposure. Then the same
  test on every "is among its raw materials" link: Ford's steel, aluminum and copper, Tesla's aluminum and
  steel, Sherwin-Williams's titanium dioxide and Lennar's lumber are gone for the same reason - their filings
  only list them. Smucker's peanuts stay: its filing names them among its most significant materials by
  spend. Then Darden, McDonald's, Hubbell and Allegion the same way: each names beef, chicken or metals only
  as examples in a list, so those links are gone too (McDonald's was the close call - its filing calls beef
  and chicken markets "particularly volatile", which is not the same as a main cost). None of the removed
  sentences was false; the bar is that the filing must single the commodity out. 152 companies carry a
  researched link; the rest of that check is queued (`plan/industry-view.md` item 11).
  **2026-12-19 (13:00):** six more companies the same way. Dover, Amphenol, PulteGroup and Keurig Dr Pepper
  name their metals, lumber, cans, corn and coffee only in lists of what they buy, so their cards no longer
  name a commodity; Mondelez's sugar and Kraft Heinz's meat went for the same reason. What stays now says
  why, in the filing's words: cocoa is "a critical raw material" for Mondelez and drove its higher 2025
  costs; Kraft Heinz calls dairy "one of our key commodities" and raised some 2025 prices because of coffee.
  Then General Mills (its grains and meat are only in a list of everything it buys) and Hormel's feed grain
  went; Hormel's pork now says cheaper pork raised its 2026 margin, and Hershey's sugar says it is among its
  most significant raw materials, beside cocoa. 147 companies carry a researched link.
  **2026-12-20 (weekend 06:00):** ten utilities' fuel lines. Each card already says fuel cost is passed to
  customers; the gas or coal line now says how much of the company runs on it, from its own 10-K: gas was 51%
  of Southern's 2025 generation, 46% of Entergy's, Alliant's largest source; Duke's, Pinnacle West's and WEC's
  largest fuel or plant group; FirstEnergy's plants are mostly coal (fuel cost still does not touch its
  earnings); PSEG's filing says gas prices drive what its power plants are paid. Edison and Evergy only listed
  gas (7% of Evergy's fuel), so those lines are gone. Two second readers; both of their changes are taken.
  **2026-12-20 (13:00):** the last links the list check flagged - eight more read on their own 10-K, all kept and
  now saying why with a figure or a year: Carnival's lower 2025 fuel prices offset $109 million of its costs;
  wood products were $4.96 billion of Weyerhaeuser's $6.91 billion 2025 sales; higher corn costs hurt ADM's
  European sweeteners in 2025; Bunge's corn and wheat prices moved its grain sales. That check is finished.
  **2026-12-21 (13:00):** 14 companies (Darden, McDonald's, Ford, Wabtec, Estée Lauder and nine more) had their
  own filing read and found to name no main commodity, but their card said nothing at all. It now says "No
  commodity link was found in its own filing." C.H. Robinson, read for this, does name one: its 2025 North
  American revenue fell mainly on lower diesel prices passed through as surcharges, so its card now says so.
  **2026-12-26 (weekend 06:00):** each run now records every stock's commodity and industry ties in the daily
  context log, the way every other reading beside the score is kept, so in a month a session can say how often
  a stock's "moves with oil" note comes and goes. Nothing on the page changed. (The page already said every
  reading on that panel was logged; for these three it was not, until now.)
  **2027-01-02 (weekend 06:00):** should the "moves with" figure use daily moves instead of weekly? Measured
  on the same year: no. Daily figures come out about half the size, so the refiners and airlines would have
  read "has not followed crude oil this year", which is not true. The research on currency exposure finds the
  same shrinkage at short intervals. Nothing on the page changed (`research/2027-01-02-daily-or-weekly-commodity-ties.md`).
  **2026-12-14 (13:00):** the card of a company that sells a commodity (32 today) now says its
  Valuation score reads the latest year's revenue, earnings and cash flow, so a strong year for what it
  sells can raise that score - the trap behind APA and CF, from
  `research/2026-12-14-commodity-exposure-in-a-sector-relative-score.md` (score unchanged).
  **Researched 2026-12-14 (06:00): should the score itself correct for commodity exposure?** No -
  `research/2026-12-14-commodity-exposure-in-a-sector-relative-score.md`. No risk model, index or
  manager found scores a stock's commodity beta; the one study pricing it found the sign flipped around
  2004; and ranking within industry cannot reach the oil names here (the largest Energy industry has 9
  members, under the screener's 10-peer floor). But the trap you met is documented (Damodaran: a
  trailing valuation flatters a producer at a commodity peak), and today 6 of the top 10 sell a
  commodity. **Proposed, for a second session to decide:** one sentence on those stocks' cards saying
  their Valuation reads the past twelve months, which move with the commodity's price.

- **2026-12-09 - Fewer words, everywhere.** Owner, in chat: *"there is just way too many words
  everywhere. everything needs to be consise and to the point."* Measured that morning at 1440px, words a
  reader meets: home page as loaded **1,656**; one stock's sheet **2,225**; Market backdrop opened
  **1,241**; the tested page **3,202**; the Factor Lab's front page **4,638**; the Methodology **15,993**.
  **First pass shipped the same day (owner-run):** the prose the page writes itself - the hero's
  sub-line, the first-visit guide (132 -> 95 words), the stale notice, the sheet's notes, the footer, nine
  section notes; the Reporting table's 107-word legend now opens from "What the columns mean". Home
  1,656 -> 1,590, sheet 2,225 -> 2,154: **a start, not the job** - most of the words are in four places
  the first pass did not touch. `tests/test_fewer_words.py` holds every explanatory note to 50 words.
  **The queue, in order, one a session:**
  1. **"Why it ranks here" - DONE 2026-12-09 (owner-run, midday), and live.** Median stock 268 -> 192
     words (-28%, not the half aimed for: what is left is figures and qualifiers with tests of their
     own). Expedia's block on a phone 1,226px -> 1,035px. Two cuts were put back on reading their tests:
     what a moved category now contributes, and "not yet confirmed by the company". **It also fixed a
     false sentence:** for 5 stocks "Read with care" said a category the stock could not be scored on
     had been "reweighted", while the lead said, correctly, that it counts at 50.
     `tests/test_stock_summary.py::test_the_whole_account_stays_short` holds the length.
  2. **Market backdrop - DONE 2026-12-09 (owner-run, afternoon), and live.** Each reading is today's
     figure; its research is behind "What the research says" (open by itself when the reading is in the
     state the research is about); "How this connects to the factors" opens too. Opened section at
     1440px: 1,187 -> 763 words; on a phone 831 -> 431 words and 3,403px -> 2,757px. **The research was
     moved, not shortened** - every clause in it has a test.
  3. **A stock's "Before you decide" - DONE 2026-12-10 (13:00).** The research paragraphs under Trend,
     Recent move, the five-year card and Insider trades rewritten shorter, every source kept: section
     median over 499 stocks **833 -> 747 words** (research text 428 -> 343, -20%). The options card
     barely moved - nearly every clause in it is pinned by a test of its own (the effect sizes, the
     window, the decay figure, the divisor). Height at 375px unchanged (2,849px for Expedia): the
     paragraphs were already clamped to three lines. `tests/test_fewer_words.py` holds the new lengths;
     `research/measurements/2026-12-10-before-you-decide-words.py` re-measures.
     **Folded 2026-12-10 (owner-run, evening), the Market backdrop's treatment:** the three clamped
     lines are gone; each reading's research is behind "What the research says" (or "How this is worked
     out" / "Method and research") and opens in place. Expedia's section, words on screen: **630 -> 354**
     at 1440px, 636 -> 354 on a phone; height 1,730 -> 1,534px and **2,632 -> 2,368px**. No text changed.
  4. **The tested page, the lab's front page, then the Methodology's opening summary - DONE 2026-12-10
     (owner-run, late evening).** Words on screen at 1440px: the tested page **3,202 -> 778** (9,228px ->
     3,089px), the lab's front page **4,638 -> 1,219** (11,550px -> 4,498px). **Nothing on either was
     cut** - both are dense with tested caveats - so a wide screen now reads the way a phone already
     did: on the tested page six sections are a heading that opens (the answer, "What this means" and
     "Limits of the test" are never folded); on the lab a card is its title and count with "What it
     found" under it, and the four tables open from their headings with their first sentence left in
     place. A phone is unchanged on both (617 words / 3,140px; 1,124 / 3,449px). The Methodology's
     opening summary is 576 -> 533 words, a light trim: its two long bullets (the trap flags, the line
     on testing) are registered claims and were left word for word.
  5. **The Methodology's body - PLANNED 2026-12-10 (owner-run, night); phases 1 and 2 BUILT the same
     night, phase 3 (cutting the text itself) open: `plan/methodology-fewer-words.md`.** **Phase 2,
     live:** inside an opened section 21 long paragraphs open from their bold leads (4,137 words
     behind them) - an opened Quality is 530 words, from 1,101; Growth 253, from 804; Investment 165,
     from 795. Caveats and each category's Rationale stay whole. **Phase 1, live:** it opens to **950
     words at 1440px, from 15,947** (3,463px from 39,653px) - the Overview, then a heading per section,
     and each of the eight categories its own heading; "Open all sections" lays it all out again. No
     text changed. Measured before: 15,947 words on screen when it opens at 1440px,
     down 39,653px (a phone opens to 901 words - it already folds); 42 paragraphs over 100 words hold
     7,340 of them; at least 47% of the words are held in place by a test or a registered claim.
     So: **phase 1** folds it on a wide screen as on a phone, each of the eight categories its own
     heading (aim 15,947 -> about 900 on open, no text changed); **phase 2** opens each long
     paragraph from its own bold lead, caveats excepted (an opened category 430-1,100 words -> 110-440);
     **phase 3** cuts the free prose over four sessions (aim 16,345 -> about 14,000 - modest, because
     half is pinned). **One decision is yours, and nothing waits on it:** the page tells the history
     of its decisions in 1,672 words and names the changelog seven times without linking it. Leave
     that history folded on the page (the default), or publish the changelog as its own page and cut
     each passage to a sentence and a link (about 1,100 more words off, a dozen registered claims
     re-pointed)?
     **Phase 3, step 1 - DONE 2026-12-12 (weekend 06:00):** "How the score is calculated" opens to 840
     words, from 1,033; "Data quality safeguards" to 606, from 668. What went was the history of how a
     step used to work and things said twice; no caveat and no tested sentence was shortened.
     **Phase 3, step 2 - DONE 2026-12-12 (13:00):** "Words this page uses" is one line a term, 644 ->
     549 words on screen and a shorter section (1,390 -> 1,267px wide, 2,610 -> 2,242px on a phone).
     The plan's two-column table for the abbreviations was tried and dropped: it made the section
     taller; it is one line with each abbreviation in bold.
     **Phase 3, step 3, Quality - DONE 2026-12-13 (weekend 06:00):** opened, 530 -> 450 words on screen
     (1,562 -> 1,401px wide, 4,040 -> 3,591px on a phone). The Rationale is three sentences; "What
     Quality is for" was left whole - it is the large-company caveat.
     **Growth - DONE 2026-12-13 (13:00):** 832 -> 691 words in the document, 253 -> 214 on screen
     opened (738 -> 693px wide, 1,883 -> 1,601px on a phone). Every tested figure and study kept.
     **The other six categories - DONE 2026-12-13 (owner-run, evening):** opened, Valuation 314 -> 287
     words on screen, Momentum 447 -> 421, Risk 222 -> 196, Analyst Revisions 551 -> 518, Size 310 ->
     303, Investment 165 -> 140; 70 to 220px shorter each on a phone. Small on purpose: what is left is
     figures and large-company caveats with tests of their own. Analyst Surprise's table cell, cut off
     at "max(" since the page began, is whole again.
     **Step 4 - DONE 2026-12-17 (06:00):** Bank-specific scoring 991 -> 924 words, Defensibility 1,026
     -> 919, Design decisions 1,020 -> 922 (on a phone, opened: Bank 3,409 -> 3,115px, Design decisions
     5,408 -> 4,888px). Dated histories the changelog keeps, self-praise and table cells that retold
     another section went; every tested sentence stayed. One false line fixed on the way: the table
     called Valuation and Quality "the two most robust factors in academic literature", which their
     own sections contradict among large companies.
     **Step 5 - DONE 2026-12-17 (13:00):** the five sections about the Excel file and the command line
     are one closing section, "If you run the code", whose five sub-headings open: 917 -> 639 words in
     the document; fully opened 872 -> 614 words on screen, 4,916 -> 3,187px on a phone. One overclaim
     fixed: the factor-exposure regression's alpha was called "genuine stock selection skill".
     **Phase 3 is finished** (document 16,345 -> 15,010 words; the rest is pinned by tests).
     Phase 4 is your choice above - nothing else in this item is open.
  **What a word count may never do:** shorten a caveat until it stops saying the thing. "Read with
  care", the hero's tested line, "too short to judge" and the disclaimers are edited by reading them.

- **2026-12-01 - Fix the measuring instrument first: the back-test's share counts.** Owner, in chat,
  after asking what would make the tool better at picking stocks and being given four things in
  order (fix the back-test, widen the universe, judge over 6-12 months, fewer inputs): *"the fixing
  of the measuring instrument is what i like for now."* About 3% of the research engine's
  stock-months carry a wrong market value (1,992 off by more than 10%, 473 by more than 10x), which
  reaches the Size score and every ratio with market value in it - so today nobody can tell a real
  improvement in the ranking from noise in the test. The diagnosis, the rule and the build order are
  written: `research/2026-11-19-engine-share-counts.md` section 7, `plan/backtest-v2.md`. It has been
  set aside in every log entry since 2026-11-20 because it needs about two and a half hours. **So:
  the next 06:00 session gives itself to it, whatever the rotation says** (the 13:00 slot is too
  short; budget the rebuild and the 32-row rerun before starting, and use the continuation rules if
  it runs long). *[Done overnight 2026-12-02 - see the paragraph dated that day below.]* In that note's own order: decide criterion b in writing before touching code and do
  not lower it; build in `pit_record.market_fields` with the EPS basis moved together; rebuild the
  months, rerun every ledger row, `report`; and say how far the ledger moved as a *Backtest
  observation*, never as evidence (rule 5). **Done looks like:** the shipped market value equals the
  rule's value on the rebuilt months, the criteria are reported as written (pass or fail), and the
  methodology page's research-engine sentence is regenerated from the new summary. **Then** carry on
  down `plan/backtest-v2.md`'s "Next" (the 34.1 free points; the fundamentals half from EDGAR's
  filed dates) - the instrument is the owner's priority until he says otherwise. What stays
  unmeasurable for free (the analyst-estimate inputs, 9.0 points; survivorship) is stated, not
  bought.
  **2026-12-02, owner-run overnight ("do as much work as you can tonight"): the share counts are
  BUILT, the months rebuilt and every experiment rerun.** No market value under $100 million is
  left (494 company-months before), the NVIDIA-style collapse between a split and the next filing
  is gone, and 1,635 company-months have a market value for the first time. **The engine's answer did not move** (a *Backtest observation*, never evidence - rule 5): the current weighting's pooled IC is -0.0021 over 176 months against -0.0023 before, 0 of 27 alternatives better or worse as before, and the look-ahead control is still seen (t 5.68, was 5.74; its arm was rebuilt the same night). Two of the
  rule's four pre-written criteria are met and two are not, and neither was adjusted: Visa and
  Berkshire now have **no** market value in the test (their old ones were wrong by 4x and 2,500x;
  getting right ones needs a new download from the filings), and one month of one company (Simon
  Property, January 2012) still reads absurdly high. Both are written down as open in
  `plan/backtest-v2.md`. **What is next on the instrument, in order:** (1) the class-level share
  count for Visa and Berkshire - criteria first; (2) the plan's "Next": the 34.1 free points, then
  the fundamentals half from EDGAR's filed dates. The 06:00 sessions carry on from there.
  **2026-12-02 (06:00): step (1)'s criteria are written, the build is not.** The companies' own
  filings carry the per-class counts in every year the test covers (checked against the filings,
  not assumed); Berkshire's converts exactly to the figure the live page uses, and Visa's own
  "as-converted" count is filed too. Seven pass/fail criteria are fixed in
  `research/2026-11-19-engine-share-counts.md` section 9 before any code. The build waits on one
  thing outside the routine - see the Smart App Control note in `NIGHTLY_LOG.md` for this date.
  **2026-12-02 (13:00): the design was checked by a second session** against every Visa filing since
  2011 (all 64 carry the count it needs); cleared, with two details pinned. Still waiting on the same
  Smart App Control decision before it can be built.
  **2026-12-02 (22:45, owner-run): the block was not in effect tonight** - all four libraries load
  and the full suite passes (4,643), though Windows still reports Smart App Control as enforcing, so
  it may return. Both sessions' work is merged (owner: *"Yes, merge it"*). The build can go ahead
  whenever the suite is green; the Smart App Control setting is still the owner's to decide.
  **2026-12-03, owner-run overnight ("keep making improvements ... before the next session"): step
  (1) is BUILT.** Visa and Berkshire now have a market value in the test in every one of its 176
  months, read from the share counts in their own filings; nothing about any other company changed
  (checked exactly, all 495 of them). All seven pass/fail checks written for it the morning before
  are met, and the earlier fix's failed check on "values that went missing" now passes as written
  (137 against a limit of 150). One of the original four still fails, by the one Simon Property
  month already described. **The engine's answer did not move** (a *Backtest observation*, never evidence - rule 5): the current weighting's pooled IC is -0.0022 over 176 months against -0.0021 before, 0 of 27 alternatives better or worse, control t 5.69. Rebuilding the test's months is now one resumable
  command (`scripts/rebuild_months.py`). **Next on the instrument is step (2):** the plan's "Next" -
  the 34.1 free points, then the fundamentals half from EDGAR's filed dates.
  **2026-12-03 (06:00): step (2) turned out to be finished already** - the plan's wording predated
  the October build of the honest back-test, which has re-scored those price-based inputs every
  month since 2026-10-15 (checked on all 176 months: none held still; one small input, the
  analysts' price target, was never obtainable free and is openly left out). Nothing to build there.
  **What is actually left inside the stocks the test already covers** is that it reads the companies'
  filings with a shorter list of accounting labels than they use, so for up to 169 stocks it cannot
  find gross profit, dividends, interest, capital spending, EBITDA or long-term debt that the live
  page has. Measured and written up with pass/fail checks before any code:
  `research/2026-12-03-v2-free-points-and-tag-gaps.md`. **2026-12-03 (13:00): measured and not
  built.** Tested against the live page's figures, only one of the seven extra labels gave the same
  numbers (dividends, for 17 companies - about 1% of the gap); the rest read a different or partial
  line. Two hours of rebuilding for that is not worth it on its own, so it waits to ride along with
  the next rebuild. **Next on the instrument:** the stocks that left the index (survivorship).
  **2026-12-03, owner-run evening ("keep making improvements tonight before the next session"): the
  survivorship test is BUILT and RUN.** The back-test has only ever been able to score companies
  that are still in the index today, so about a third of the 2012-2019 record was missing. Tonight
  the missing companies that left the index but kept trading were put back (91 companies, 5,653
  company-months; the test now covers 77% of those years instead of 66%). Companies that were bought
  out or went bankrupt still cannot be put back without paid data. **What it showed** (a *Backtest
  observation*, never evidence - rule 5): the one result in those years that had looked interesting -
  small companies beating the current weighting - shrinks from +0.030 to +0.003 a month once they
  are back. The rule for reading it was written and pushed before anything was built: that outcome is
  "consistent with the earlier result being an illusion of who was left out, but not proof of it".
  The prediction written beforehand (a smaller fall) was wrong, and the page says so. Nothing about
  the live ranking or its weights changed. The research page's paragraph on Size, which said this
  test was "queued", now states the result. **Next on the instrument:** check the sector each company
  is ranked in against the sector it was actually in at the time (the historical sectors were
  collected tonight as a by-product).
  **2026-12-04 (06:00): measured, nothing changed yet.** The test groups companies by a different
  sector scheme from the live screener's (Yahoo's labels where the page uses the official GICS
  sectors), and it also uses today's sectors for every past month. Together that puts 7.5% of the
  test's company-months in a different peer group from the one the live screener would have used
  then, 11% in 2012-2019. In those years about one in nine of the test's top-tenth names would change.
  One company, Fiserv, had no sector at all in the test for all 14 years. The fix is written as a
  proposal with pass/fail checks for the next session to accept or refuse
  (`research/2026-12-04-pit-sector-labels.md`). Expect it to make the test more faithful, not to
  change its answer.
  **2026-12-04 (13:00): accepted by a second session and built.** The test now groups each company
  with the peers the live screener would have used that month, and the whole set of tests was
  rerun. As expected, the answer did not move: the ranking's monthly correlation with next month's
  returns is still about zero, and nothing beats the current weighting. One side result is worth
  knowing. The tested stop-loss version of the bot's rule turns out to have a trap. When a crash
  takes it past its 25% "stop buying" limit, its stops have already put everything in cash, so it
  can never recover and never buys again. In the rerun, March 2020 pushed it 1.3 points past that
  line, and it sat in cash for the remaining six and a half years of the record. The research page now says that plainly instead of
  calling it a smaller loss. This matters only if a stop is ever added to the real bot, which is
  that repo's business.
  **2026-12-04 (owner-run evening, "keep making improvements tonight"): last night's survivorship
  test was checked by a fresh reader.** The rule for which companies to put back was applied exactly
  as written - the reader rebuilt the list independently and got the same 5,675 company-months. But
  96 of the 5,653 rows that went in (1.7%) are flawed: two companies were already in the test under
  the ticker they use today (ACE as Chubb, Tyco as Johnson Controls), one is scored on a company
  that had merged away (FMC Technologies after it became TechnipFMC), and one uses the price of a
  different share class (Under Armour). The test was **not** rerun without them: the rule was fixed
  before the result, and dropping rows after seeing the answer is exactly what that is meant to
  stop. The research page now says all of this beside the result. The reading stands as it was -
  "consistent with, not proof of".
  **2026-12-08 (13:00): two of those flaws fixed at the root, in the test itself.** For 2012 to April
  2014 the index list it is built from carries no company ID numbers, so the test had been reading
  "CB" and "JCI" as the companies that hold those tickers today (ACE and Tyco) rather than Chubb and
  Johnson Controls, and could not score Ingersoll-Rand at all. A rule written and checked the night
  before (it never got a single case wrong in 120 trial runs where the right answer was known) now
  carries each ticker's ID number back over the months it stayed in the index. Rebuilt and every test
  rerun; all five pass/fail checks written in advance were met. The flawed rows on the research page
  fall from 96 to 40, and the page says why rather than letting the number drop quietly. **The
  engine's answer did not move** (a *Backtest observation*, never evidence - rule 5): the current
  weighting's correlation with next month's returns is still about zero, and nothing beats it.
  **Also decided in the same message, recorded so no session guesses:**
  **(1) The universe waits.** *"i plan to widen the universe in a few months i think. once i am
  fully happy with how this is going."* Phase 2 onward (the shadow run, anything published) does not
  start until he says so - see the 2026-10-28 item. **(2) Judging over 6 to 12 months: agreed**
  (*"i agree about the waiting 6-12 months to really tell"*) - nothing to build; do not read a
  one-month or a few-month record as a verdict in either direction. **(3) Fewer inputs: not queued.**
  He was not persuaded (*"with the weightings always getting updated, that should not be the
  case"*); the session's reply was that the weights are in fact not being updated (`allow_auto_apply`
  is false by his 2026-08-20 direction, and the engine has 6 of the 8 observations it needs even to
  propose). Do not prune metrics on the strength of that exchange; it would need its own research
  note first.

- **2026-11-17 - Three decisions only you can make, from the SEO article.** You asked a session to
  take what it could from a search-and-discovery playbook. What fit shipped that night (the live-site
  check after every publish, canonical URLs, a sitemap, `llms.txt`, honest structured data); the full
  triage, including what does not fit a free teaching tool and why, is `plan/site-discovery.md`.
  Left for you: **(1) Google Search Console** - verify the site with your Google account (HTML-tag
  method; send a session the tag and it goes into the page) and submit `sitemap.xml`; nothing about
  search can be measured until this exists. **(2) Who is behind it** - a name and one paragraph on an
  About section would let a reader see who built the tool; your name, your call. **(3) Analytics** -
  there are none, which keeps the site free of trackers; say if you want any. No session will add a
  byline or a tracker without you.

- **2026-10-28 - Beyond the S&P 500: add NASDAQ and NYSE stocks, phased in.** Owner, in chat:
  *"right now we only have the S&P 500 stocks, and that's good. There's been some really good
  testing done on these stocks. But over time, I would really like to get the NASDAQ and the New
  York Stock Exchange tickers in here as well ... we would have to phase it in bit by bit."* A
  long-horizon item; the ordered queue, the measurements behind it and what must not change is
  `plan/universe-expansion.md`. In short: **phase 0** is a Monday research note (which universe
  first - the S&P 1500 is the expectation to test - how professionals handle microcaps, analyst
  coverage and sector percentiles once small companies are in the pool); **phase 1** makes the
  universe a parameter and loads each stock's detail on demand, with the S&P 500 page byte-identical;
  **phase 2** scores the S&P 400 + 600 in shadow, unpublished, and writes the numbers down;
  **phase 3** publishes the S&P 1500 beside the S&P 500; **phase 4** is all NYSE and NASDAQ common
  stocks above a pre-registered floor. **Throughout: the S&P 500 ranking, `signals.json` and the
  bot are unchanged, and each universe keeps its own evidence series.** Phase 0 decided 2026-11-03;
  phase 1 under way (the `config.yaml` universe block is read since 2026-11-19).
  **Paused before phase 2 (2026-11-19, owner-delegated):** first answer what the ranking is for,
  given the 15-year test shows no edge (see the 2026-11-19 item) - scaling it to 1,500 stocks
  comes after. Phase-1 plumbing may continue. **Answered 2026-11-21 (D: a teaching tool, no return
  claim), so the pause is lifted** - with one condition from that note's section 5: whatever phase 3
  publishes carries the same no-return-claim framing. **2026-11-22:** each stock's reported figures now load with the stock's sheet
instead of with the page - the page's first download is 19% smaller (1,125 -> 908 KB), nothing on
it changed. That afternoon the quarterly and five-year figures behind four metrics' workings
followed (908 -> 801 KB). **2026-11-26:** each metric's sector percentile followed too (815 -> 693
KB, -15%); a stock's workings say "Loading…" for the moment before they arrive. **2026-11-27:** each
metric's value as scored followed (693 -> 494 KB, -29%); the peer table shows "…" until it lands, and
My Holdings' risk-gap line keeps the one figure it needs at first paint. **2026-11-28:** the "Why it
ranks here" sentences followed (494 -> 427 KB, -14%); My Holdings keeps the notes it prints. That
afternoon the split into small bundles was measured before building: bundling by ticker would have
made opening one stock fetch five bundles (its peers live elsewhere), while bundling each sector by
company size keeps a stock and its peers together - one stock's opening drops from 1,075 KB to a
median 69 KB, and stays there however large the universe grows. **Next in phase 1:** building that,
in four steps (`plan/universe-expansion.md`). **2026-12-22 (13:00):** step 1 built - each stock carries
its bucket (`db`, +1 KB gzipped); on today's run a sheet with its peers would read one of 17 files
for 461 stocks and two for 37. Nothing reads it yet; step 2 is the loader.
  **2026-12-23 (06:00):** step 2 built - the page keeps the detail file's state per bucket, and a
  sheet, its peer table and the reporting calendar ask only for the buckets their stocks sit in. Still
  one file on the wire, so nothing a reader sees changed. Step 3 (one file per bucket) changes the data
  loop's publish list and wants a 06:00 session of its own.
  **2026-12-24 (06:00):** step 3 built - the sheet-only figures are 17 small files instead of one, and
  a stock's sheet fetches only the file its stock and its peers sit in: on today's run the first sheet
  downloads **52 KB instead of 1,016 KB** (compressed). Nothing on the page changed. It reaches the live
  site with the first data run after this merges; that run is also the first test of the publishing
  script's new lines, and a check after staging refuses the run rather than publish a page whose
  files are not all there. Next: the Reporting soon panel's one figure from that file (step 4).
  **2026-12-24 (13:00):** step 4 built - in earnings season, opening Reporting soon would have fetched
  all 17 of those files (~1 MB) for one figure per row; that figure now rides with the page for the
  companies reporting within 14 days (4.6 KB at the busiest week since October), so the panel fetches
  nothing. Nothing on the page changed. The splitting of the stock details is finished.
  **2026-12-01, owner: phase 2 onward waits for his word** - *"i plan to widen the universe in a few
  months i think. once i am fully happy with how this is going."* The 2026-11-21 "pause is lifted"
  above no longer stands: no shadow run of the S&P 400 + 600 and nothing published beyond the
  S&P 500 until he says so. (A session's reading, his to correct: phase-1 plumbing that leaves the
  S&P 500 page unchanged may continue, but behind the 2026-12-01 item at the top of this list.)
  History to 2026-11-19: `log-archive/OWNER_FOCUS-item-histories-2026-11-19.md`.

- **2026-10-15 - A research engine: test the methodology the way automated research loops do, so it
  can be shown to people and trusted.** Owner: *"we're trying to come up with the best methodology
  to screen stocks by, and it has to be backed up, it has to be proven, so ... I can show this to
  people, and they can trust me that this screener works ... first, it's going to be a good trading
  bot, but then eventually ... the methodology behind a hedge fund type of thing that I want to
  start."* **First version built and run the same night (owner-run):** `v2_experiments.py`, 27
  experiments from the literature, each pre-registered with a prediction before it ran, judged on
  held-out months and on 2012-2019 (built only after the rule for it was committed), against a
  multiple-testing bar. **What it found, plainly: nothing beats the current weighting, and the
  current weighting does not measurably rank next month's returns on public data** (IC ~0 in both
  eras; the same harness fed leaked data finds t 4.7, so it can see a signal when there is one).
  Proving a realistic edge from any monthly large-company record takes years (an IC of 0.05 needs
  about 7½ years at t >= 3). So what can honestly be shown today is the process and the evidence for
  each factor, not a proven return - `research/2026-10-15-research-engine-first-batch.md`. The
  nightly queue is `plan/research-engine.md`.
  **The bot's own rule, run the same way** (registered before it ran; note section 9): it lagged an
  equal-weighted S&P 500 in every period - by 0.72% a month in 2020-2023 (t -2.7), 0.22% in
  2023-2026 and 0.15% in 2012-2019 (neither distinguishable) - mostly because the ranking's top was
  weak in growth-led years. Expect the paper bot to match or lag RSP, not beat it, and always show
  its record next to RSP. Nothing in the bot was changed (its rules forbid tuning to a backtest).
  **Since:** 32 pre-registered experiments; none beats the current weighting. The queue is
  `plan/research-engine.md`; the wrong share counts in ~3% of name-months were fixed 2026-12-02
  (`plan/backtest-v2.md`).
  History to 2026-11-19: `log-archive/OWNER_FOCUS-item-histories-2026-11-19.md`.

- **2026-10-14 - More sessions, faster development.** Owner: *"i want you to be doing more,
  scheduling more runs. I want to speed up the development of these tools please."*
  **Done the same day (owner-run):** two extra scheduled code sessions - 13:00 every day and
  06:00 on Saturday and Sunday - so fourteen a week instead of five, each through the same four
  ship gates. They stand down rather than collide: when an owner session is marked in progress,
  when the tree has someone's work in it, and for a day after a usage limit. Kept open so a
  later session can report whether the extra sessions are producing work of the same standard
  (the next retrospective should look), and so the owner can change the cadence here.
  **Speed, 2026-10-26 (owner-run night):** each session's own clock is faster now - the suite in
  ~1:50 instead of ~6-7 min (gate 1 and in-session runs), an engine rerun in ~18 min instead of
  ~47-63 (`rerun_experiments.py --jobs 4`), the data loop's claims gate in ~71 s instead of ~165 s,
  and ~4 min off the 02:00 run itself (two redundant download passes removed, proven
  output-identical). Every stage of a run is now timed in its `meta.json`.

Add items below. Anything under this heading is unclaimed work.

<!-- Add items here, newest at the top. Free text, one item per bullet. -->

- **2026-10-12 - The Factor Lab: turn the papers the screener cites into experiments a reader
  can rerun. First experiment built by an owner-run session; the nightly sessions grow it.**
  Owner, verbatim, after reading about agents that turned a reading list into a browser lab:
  *"this is something i read today and thought it was a really good idea, dont know how it would
  integrate with these tools (the screener and the trading bot), but it think it would be really
  cool"*, and then: *"do whatever you think would improve these tools please! just keep looking
  for improvements, then have also make a plan for the nightly sessions to dig even deeper!"*

  **The plan is `plan/factor-lab.md` - read it first.** In short: `lab.html` reproduces a cited
  paper's headline result from public data, shows the claim, the conditions, the difference from
  the paper and what is still unverified, and lets the reader change the conditions. The queue
  there is ordered so that every weight on the methodology page ends up with either an
  experiment or an honest "cannot be rerun on free data". **Friday is the lab's day** (one
  experiment, finished); Monday adds to its queue; the context-layer item kept the other days
  until it closed on 2026-10-20 (now under Done). The lab never sets a screener parameter and no scoring module may import it.

  The same plan carries the "dig deeper" half: use replication as an audit of the screener's own
  citations - every effect size the methodology quotes gets tagged *rerun in the lab*, *cannot
  be rerun on free data* or *not yet tried*.

  This item is about the screener. The trading bot is a separate repo that nightly sessions do
  not work on (CLAUDE.md "Downstream consumer"); its own next steps are in its `ROADMAP.md`.
  **Progress:** the dated bullets in `plan/factor-lab.md` are the live record (the health line
  reads them). Twenty experiments to 2026-11-25 (the twentieth: the volatility paper's own
  headline sort - the raw gap does not reproduce, about half of the risk-adjusted one does). Twenty-one since 2026-12-18 (book-to-market, Fama & French 1992's
  other panel: 5 of 11 within; the gap since 2007 is not distinguishable from zero). Twenty-two since
  2027-01-01 (momentum crashes on the authors' own portfolios: 15 of 15 within, where the library's
  version matched 9 - the misses were how the portfolio is built, not the pattern the regime rule uses).
  History to 2026-11-19: `log-archive/OWNER_FOCUS-item-histories-2026-11-19.md`.

---

## Done

Completed items, newest first.

- **2026-12-08 - Yahoo stopped serving companies' "Total Revenue": one decision for you if it does not
  come back.** *Opened by the 06:00 session, not by the owner.* Since the 02:00 run of 2026-12-08
  Yahoo's statements carry no "Total Revenue" line, so four inputs (revenue growth, 3-year revenue
  growth, EV/sales and the Beneish score - about 9 of the composite's 100 points) are empty for every
  stock, and the publish check refuses the run. The site keeps showing the page of 2026-12-07, dated as
  such; the trading bot sees a stale file and stands still. Three stand-ins from Yahoo were measured
  against a bar written before each comparison (the same figure as yesterday within 0.5% for 98% of
  stocks); none came close (86%, 83% and worse), so none was built. Reading revenue from the companies'
  filings is a real research question, not a quick fix.
  **Your decision, only if Yahoo still has no Total Revenue on the 02:00 run of Monday 2026-12-14:**
  (a) **publish without the four inputs** - measured on the refused run: about three times an ordinary
  day's reshuffle of the ranking, once (5 new names in the top 25, median stock moves 15 places), and
  again when the data returns; the page would say so and the methodology version would change so the
  bot can tell; or (b) **keep waiting** while a Monday session researches revenue from the filings.
  Until then nothing changes and no session will loosen the check. The numbers:
  `research/2026-12-08-yahoo-stopped-returning-total-revenue.md` section 6. If Yahoo's series returns,
  a session closes this item.
  **A third option, measured 2026-12-08 late evening (owner-run):** (c) **read revenue from the
  companies' SEC filings** for every stock while Yahoo has none. On the 12-07 ranking that moves the
  median stock **2** places with 2 new top-25 names (publishing without revenue: 13 places, 3 names),
  and it is the only one of the three that still works if Yahoo's figure never returns. It is a
  proposal, not a build: for a few stocks the filed figure is not the company's revenue (Camden's reads
  0.8% of it), and that needs a guard written and tested first. A second reader decides it; if it is
  accepted and built before the 14th, (a) and (b) fall away.
  `research/2026-12-08-revenue-from-the-filings.md`.
  **Second reader, 2026-12-09 (06:00 session, section 9 of that note):** the route accepted, but not
  yet buildable. The first guard against fragments (a filed "revenue" smaller than the company's own
  profit lines is not its revenue) caught Camden, M&T and Huntington, but also wrongly caught 10 fast
  growers such as NVIDIA, against a limit of 5 written beforehand - because it compared last fiscal
  year's revenue with the *trailing* year's profit. One corrected version is written down in advance
  for the next session to run against the same bar; if it fails, (c) is refused. Yahoo still had no
  Total Revenue at 09:50 on the 9th. Nothing about (a) or (b) has changed.
  **13:00 session, 2026-12-09: (c) ACCEPTED.** The corrected guard passed the same bar: it catches
  Camden, M&T and Huntington and wrongly catches nobody, and the ranking still moves only an ordinary
  day's amount (median stock 2 places, 2 new top-25 names). The build is in three steps (note section
  9.5). The first, the filings reader, is done, and the switch is written and was rehearsed on that
  morning's refused run: it fires, covers 96-97% of stocks, and passes the trading bot's continuity
  check against the page you see (median stock 9 places; 15 if published without revenue). What is
  left is wiring it into the run and making the page name its source. **If steps 2 and 3 ship before the
  02:00 run of the 14th, you have nothing to decide**; if not, (a) and (b) are still the choice that
  morning, and the log will say how far (c) got.
  **06:00 session, 2026-12-10: (c) BUILT - steps 2 and 3 shipped together.** While Yahoo serves no
  revenue, the run reads every company's from its own filings; the page says so on each revenue row,
  in Data provenance and in the footer, and says why 6 stocks have none (4 whose filed line is only part
  of their revenue, 2 with no filing). A full test run this morning passed the publish check the 02:00
  run uses (ranking against the page you see: correlation 0.990, 2 new top-25 names). **So today's 18:00 retry
  (or, failing that, the 02:00 run of 2026-12-11) should publish, and you have nothing to decide on the 14th.** The item stays open until a
  switched run has actually published and been checked; when Yahoo's revenue returns, the run switches
  back on its own.
  **CLOSED 2026-12-11 (13:00 session): a switched run published and was checked.** The 18:00 retry of
  12-10 and the 02:00 run of 12-11 published on filed revenue (HEALTH: PASS). Fifth Third, the one case
  the guard could not see, is not scored on a fragment: its filings give no current figure, so its
  revenue rows are empty. The same check found 12 stocks (Exxon, DTE and Xcel among them) with empty
  revenue rows and no reason given; their rows now say why. You have nothing to decide on the 14th.
  When Yahoo's revenue returns, the run switches back on its own.

- **2026-12-08 - "i need the whole thing to look better on the phone, consider making things
  scrollable to the right and left, so it reduces how long everything is" - DONE for the tested page
  and the Factor Lab 2026-12-08 (owner-run, night); the dashboard measured and left, one choice for
  you below.** At 375 px: the Factor Lab's overview 6,040 -> 3,449 px (the 20 experiment cards are two
  rows that scroll sideways); the tested page 3,516 -> 3,140 px on load and 20,423 -> 18,762 px fully
  open (the contents list is a strip of links, the two trading-rule tables scroll sideways under a
  pinned Period column, statistic tiles are short rows). Nothing removed, no word or figure changed,
  no caveat put where it needs a swipe. The dashboard already scrolls its leaders and its sheet tabs
  sideways; what is left of its 6,145 px is mostly the ranking's first fifty rows (2,900 px).
  **Your call, answered 2026-12-08 evening ("Yes, 25 rows") and built:** the phone ranking opens on 25
  rows, then "Show the next 50"; the home page is 6,124 -> 4,673 px at 375 px. `NIGHTLY_LOG.md`
  2026-12-08 (owner-run, night), "Later the same night", and 2026-12-08 (owner-run, evening).
- **2026-12-08 - "please do visual improvements as well ... the words are not centered or
  something, doesnt look professional" (the alternatives chart on the tested page) - DONE 2026-12-08
  (owner-run, night).** Measured first: 8 of 28 labels wrapped to two lines, the value and its
  t-statistic did not line up down the column, and the page's text blocks ended at five different
  right edges. Now every label is on one line and every row the same height, the two figures form
  two columns, and all prose on the page shares one right edge (680 px) under figures that share
  another. `research_page.py` stylesheet only; every number and sentence byte-identical. Seen at
  1440, 760 and 375 px. `NIGHTLY_LOG.md` 2026-12-08 (owner-run, night).
- **2026-11-19 - Fresh-eyes review: five decisions - CLOSED 2026-11-26 (06:00), every part done**
  (owner: *"do whatever you think is best!"*). Findings: `research/2026-11-19-fresh-eyes-review.md`.
  **Done that night:** (1) a category a stock cannot be scored on counts at 50, the sector median,
  instead of borrowing the stock's own average - SanDisk was #1 only because its price download
  failed (`research/2026-11-19-missing-category-at-neutral.md`, changelog); (2) the home page says
  beside the track record that the 15-year test found no measurable edge; (4) the 02:00 publish
  check now publishes with an ATTENTION line when only named layout checks fail
  (`check_published_claims.PRESENTATION`), while any number or sentence failure still blocks; (5)
  `NIGHTLY_LOG.md` archived to `log-archive/` and the long items here trimmed. Also: a failed price
  download is retried, the EPS-mismatch caveat compares like with like, a timed-out check refuses.
  **Still open, for the sessions:** (3) **what the ranking is for, given no measured edge, comes
  before universe expansion phase 2** - a Monday note (is it a screen to narrow 500 to 40, a longer
  horizon, fewer factors?), owner-agreed priority - its criteria pre-registered the same night in
  `research/2026-11-19-what-the-ranking-is-for.md`; the ACCEPTED implied-volatility inversion (2026-11-04) - build it or write down why not
  (queued for a 06:00 session on or after 2026-11-24, the brief's "Coming up": it needs a throwaway full
  run) - **BUILT 2026-11-24 (13:00), not yet published**: every option reading now carries our own
  American-exercise inversion of its own mids beside the source's field (`implied_vol.py`), the fetch
  keeps the ex-dividend date it needs, and the panel says whose volatilities it shows. Checked live on 51
  stocks: ours exists for 45 of the 47 at-the-money figures the source gives and 40 of its 45 skews,
  and puts the skew negative for 2 of 40 (the paper: about 1 in 16) where the source does for 10 of 45.
  **SWITCHED 2026-11-26 (06:00):** counted over all 499 readings of the 11-25 evening refresh, ours
  covers 418 of the 486 at-the-money figures and 327 of the 483 skews the source gave - every missing
  ATM figure is a stock whose options had no usable bid and ask (no expected move either), and the
  missing skews are mostly calm stocks' cheap out-of-the-money puts. From 11-27 the panel shows ours,
  and where it has none it says why instead of showing the source's undocumented number
  (`METHODOLOGY_CHANGELOG.md` 2026-11-26); ~~a note on Jensen's alpha~~ **written 2026-11-20 (13:00)**,
  `research/2026-11-20-jensens-alpha-in-momentum.md` - as built it ranks stocks 0.97-0.98 like the plain
  12-month return and no source uses it; the literature's version is residual momentum (Blitz, Huij &
  Martens 2011), proposed as a like-for-like replacement - **ACCEPTED 2026-11-21** by the weekend
  session (the paper's tables re-read; the longer price history is the same request, +0.04 s a stock;
  495 of 503 have the three years it needs), to be built by the 06:00 session of 2026-11-23 (note
  section 9; the brief's "Coming up") - **BUILT 2026-11-24** (06:00 session; that 11-23 session never ran): residual momentum
  now holds Jensen's alpha's 25 points of Momentum, shown on every stock's workings row as the engine's
  own division, published with the full run that carries it (top 25: three names in, three out; 491
  of 499 have a value - seven listings under three years and FLEX, withheld by the split check), and
  the research engine rerun on rebuilt months (`METHODOLOGY_CHANGELOG.md` 2026-11-24); **(3) answered 2026-11-21** - the pre-registered measurement ran
  (`research/2026-11-19-what-the-ranking-is-for.md` sections 4-5): the test can see a signal when there
  is one, yet the top 40 were as likely as any stock to have one of the worst next months, and at 6 and
  12 months 14 years of history is too short to tell - so by the rule fixed beforehand the ranking is
  **a teaching tool with no return claim** (D). Most of that is already how the page reads; two page
  changes follow (section 5) - **both shipped 2026-11-21**: the hero's tested sentence says the top 40
  were as likely as any stock to have one of the worst months, and the Track record tile now leads
  with "too short to judge" above its return. Universe expansion phase 2 is no longer blocked by it;
  ~~collapse CLAUDE.md's four "->red" rows into one rule~~ (done 2026-11-19, row "premise->red").
  Closed: the last open part, the implied-volatility switch, shipped 2026-11-26; every other part was
  done by 2026-11-24.

- **2026-11-23 - "Yes, simplify rows" (the ranking's rows on a phone) - DONE the same evening
  (owner-run).** A phone row was nine numbers; it is now rank, move, ticker, the whole company name,
  any trap flag and the composite, 58px against 80 (first fifty rows 4,000 -> 2,900px). "Show the 8
  scores" puts the earlier row back on every row and is remembered on the device; sorting by a
  category shows that category's score on the row. Nothing removed, no number changed, desktop and
  print untouched. **The same session found the loops jammed since 02:23** - that morning's data
  run passed every gate and its push failed on a network timeout, after which the 06:00, 13:00 and
  18:00 runs all stood down. The held run was published at 21:25 (live site confirmed) and the
  runner now retries a failed push and never leaves `main` ahead. `NIGHTLY_LOG.md` 2026-11-23
  (owner-run, evening).

- **2026-11-22 - The phone version: "too much info and it got way too long and hard to know where to
  go" - DONE the same evening (owner-run).** One rule on all three pages, phone widths only: a long
  part is a heading that says what is inside it and opens with one tap; nothing was removed and no
  number or sentence changed. At 375px: the ranking's first row 5,000 -> 2,687px down the home page;
  a stock's sheet 9,819 -> ~3,500px; Market backdrop 6,760 -> 3,460px; the Methodology 73,020 ->
  4,956px (it had no contents list on a phone at all); `research.html` 15,518 -> 3,516px; the Factor
  Lab's overview 14,249 -> 5,904px. Record: `plan/dashboard-inventory.md` top entry, `NIGHTLY_LOG.md`
  2026-11-22 (owner-run, evening). **Left for you to judge on your phone:** the four KPI tiles and
  the eight-score ranking rows are unchanged; an opened lab experiment is still 8,000-11,000px; the
  research page lists its sections twice (contents, then the folded headings).

- **2026-10-20 - Fine-tune and test what the 2026-10-20 night built: CLOSED 2026-11-19.** All
  seven sub-items were done (twelve proposals decided, every new lab experiment second-read, the
  claims mutation audit through nine passes, the positive control as a ledger row, experiment 4b,
  backtest v2's two free data fixes, the suite and lab speed-ups); the extended universe it named
  is blocked by the no-paid-data decision and Tiingo's personal-use licence. Full text:
  `log-archive/OWNER_FOCUS-item-histories-2026-11-19.md`.

- **2026-11-03 (night) - "keep finding improvements!! be creative", plus "follow the smart money ...
  or the government, like senators": DONE (owner-run).** Tags `good/2026-11-03-owner-6` onward.
  **Every computed sentence on the dashboard is now checked** against the page's own code for every
  stock - the last 38 of the 77 open on 2026-11-02 closed tonight. **A stale number fixed:** the
  review-cadence note quoted September's turnover as current (122% / 24%); it is 149% / 28% and is
  now measured every run. **The options card** withholds every figure measured from an old price, not
  just the move, and tomorrow 467 stocks show their figures with the price they were divided by.
  **Implied volatility measured our own way:** computed from closing quotes with QuantLib, the put
  skew's sign disagrees with Yahoo's figure for more than half the sample, and Yahoo's says puts are
  cheaper than calls for most of the index - opened as a decision for a scheduled session.
  **Your "smart money" idea, researched:** senators' and representatives' trades - not built (after
  2012 they have not beaten the market, the reports come up to 45 days late, and federal law
  restricts commercial use); hedge-fund 13F filings - copying them gets you the fund's return minus
  its fees, so at most a logged, never-scored line, left as a proposal. The screener's insider panel
  already follows the best-evidenced informed money: executives buying their own company's stock.
  Notes: `research/2026-11-03-following-the-smart-money.md`, `research/2026-11-03-open-source-quant-stack.md`.
  **Later the same night:** your top open item, beyond the S&P 500, moved - phase 1's first slice
  (every size check now reads one universe definition, nothing published changed); the slider idea
  for investor profiles was shown to be buildable without breaking "the page shows the engine's
  numbers" (measured on all four published weightings); the Revisions category's last unresearched
  piece, short interest, now has its research note (weight kept, a test proposed); and the 2 AM
  publish gate was audited so none of tonight's new checks can throw away a good night's run.

- **2026-11-03 (evening) - "Keep finding improvements ... an elite level of detail and precision", plus
  three posts to look into: DONE (owner-run).** Tags `good/2026-11-03-owner` to `-owner-4` (and a
  final one with tonight's log). **The wrong sentence from last night is fixed:** the expected-move
  card now divides by the stock's price in the same quote response as the options and prints that
  price; NOW reads +/-11.5% instead of +/-27%, and a move without its divisor is withheld rather than
  shown against the wrong price. **The routine got sturdier:** the morning session now waits up to
  five minutes for the network instead of skipping the day on one DNS hiccup, a brief that cannot be
  published no longer blocks the 1 PM session, and the morning brief and health line read each run's
  real outcome lines instead of anything echoed into the log. **Credibility:** 10 more computed
  sentences on the page are read back for every stock (28 left), and one test that a fully-scored day
  would have turned red no longer depends on the day's data. **Your links, researched from the papers
  and code:** Kronos and Day Trader - no change (never tested at a one-month horizon; level with a
  linear model on US stocks). The ten-repo stack - one real find: QuantLib could compute option
  volatilities from our own quotes the way Cboe and OptionMetrics do, instead of trusting Yahoo's
  undocumented number; opened as a measurement for a scheduled session. The rest either duplicate
  what the screener already does better or are the "test thousands of variants and keep the winner"
  practice its research engine exists to prevent. Notes: `research/2026-11-03-kronos-candlestick-foundation-model.md`,
  `research/2026-11-03-open-source-quant-stack.md`.

- **2026-11-02 (night) - "Keep finding improvements!": DONE (owner-run).** Tags
  `good/2026-11-02-owner-9` onward. **Gate 5:** the code runner now rehearses the next publish
  itself whenever a branch changes code - and caught a real problem within the hour. **A wrong
  caveat fixed:** the page told readers 320 of 499 stocks had stale filings when their next 10-Q was
  not yet due; the flag now waits for the SEC deadline (about 21 flagged, the real ones). **Lab:**
  experiment 18 second-read and confirmed. **Research:** weight question 3 (fold Investment into
  Quality?) answered - keep it standalone, proposal open. **Routine:** each session now starts with
  its health numbers in its prompt, the brief lists upcoming committed dates, and two timing tests
  that could have discarded a night's run measure the page instead of the machine. **Credibility:**
  37 more of the dashboard's computed sentences are now checked by running the page's own code for
  every stock (40 left), and the sweep found one sentence that is wrong - the expected-move card
  divides by an older price than the one it names (NOW's +/-27% is mostly not an expected move). It
  is measured and queued first for a session that can pull live option quotes to verify the fix.

- **2026-11-02 (evening) - "make as many improvements as you can before the 2 am session ... be
  creative": DONE (owner-run).** Tags `good/2026-11-02-owner-2` onward. **The routine:** the CLI
  login that cost four sessions lasts about 30 days and its end is stored - the data loop now reads
  it and the brief warns a week ahead (next: 2026-12-02), opens with "log in" once it has lapsed, and
  shows the days left; the external watchdog gained "did it do its job" rows (a session that ran, a
  run that published), replayed over six weeks with no false alarm; `scripts/health_numbers.py`
  prints rule 8's five numbers. **Research:** universe-expansion phase 0 written (the scheduled
  Monday could not run) - S&P 1500 first, NYSE-20th-percentile floor, size-band percentiles, OPEN for
  a later session; the filing cross-check's normal range measured and its promotion to a gate
  pre-registered for 2026-11-16. **Credibility:** the claims audit's last open rows on the research
  and methodology pages closed (30 mutations, each caught by a new check), and the dashboard's own
  sentences swept for the first time (84 found, 7 pinned, 77 queued; none false). **Factor Lab:**
  experiment 18, analyst revisions (Chan, Jegadeesh & Lakonishok 1996) - the Revisions category's
  first rerunnable result, 3 of 3 within, second-read the same night. **Speed:** the research
  page builds 5.8x faster with byte-identical output; the suite fell from 4:36 to about 3:00. No
  number, rank, weight or published sentence changed. NIGHTLY_LOG.md 2026-11-02 (owner-run, evening).

- **2026-10-27 (evening, round three) - "please keep making improvements!! anything you can find":
  DONE (owner-run).** Five more passes. **A real defect found and fixed:** the lock that keeps the
  02:00 data loop and the code sessions off the repo at the same time could, under load, be held by
  two processes at once - by two routes, both measured (4 of 5 and 6 of 16 trials) and both now 0
  (`scripts/repo-lock.ps1`; `research/2026-10-27-flaky-tests.md`). Six flaky browser tests fixed at
  their cause. **Stock sheet:** tabs light the section you are reading, a Financials tab, a faster
  first open, an unscored category says which of its metrics had no data, empty sections say so,
  peers open their own sheet. **Page:** a plain message and a reload button if the data fails to
  load, a notice if the figures are two or more weekday runs old, the run time shown correctly
  outside Central time, a print layout for the rankings, a 404 page, home-screen icons, and less jump
  when the web font arrives. **Factor Lab:** "153 factors" opens in about 2 s on a phone instead of
  5; each sort loads only its own data. **Bot (screener-bot `0311be6`):** a run's outcome in one
  glance in the alert, summary and dashboard; a damaged journal named loudly; tables that fit. One
  display-only field added to the payload (`flags.px_rejected`), published from the next data run;
  no number, rank, weight or scored sentence changed. NIGHTLY_LOG.md 2026-10-27 (seventh owner pass).

- **2026-10-27 (evening, round two) - "Keep finding improvements please!": DONE (owner-run).**
  Four more passes on what nobody had measured. **Accessibility:** an axe-core audit of every
  surface - dashboard serious findings 67 -> 0 (moderate 6,293 -> 0), lab and research page to zero,
  bot dashboard to zero. **Speed on a phone:** scrolling the rankings no longer rebuilds every row
  (reading-pace slow frames 183 -> 50 ms); the lab preloads its engine and starts an experiment's
  data on press or hover. **Teaching:** the methodology page now opens with "If you read nothing
  else", "How to use it", "What it cannot do" and a glossary; its lists render as lists; one wrong
  sentence fixed (banks are compared with other financial companies, not with banks only); README
  rewritten as a club's front door with seven stale statements corrected and its figures tested.
  "Has it been tested?" now says in plain words that no edge has been shown. **Leftovers:** the
  sector table on a phone, the Diagnostics chevron, the Delta column is now "Move", methodology
  formulas wrap and its in-page links work. **Bot (screener-bot `e631973`):** REPORT.md opens with
  "Real money: not decided yet" beside the luck band, and H4 is partly checkable. No number, rank,
  weight or scored sentence changed. NIGHTLY_LOG.md 2026-10-27 (sixth owner pass).

- **2026-10-27 (evening) - "Make as many improvements as possible before that next session":
  DONE (owner-run).** Four passes in parallel, each audited at phone and desktop widths before and
  after, all presentation and access - no number, rank, weight or scored sentence changed (payload
  byte-identical). **Dashboard page:** the phone rankings show 50 at a time (page 44,300 -> 8,800 px),
  the four phone residuals fixed (Reporting soon's two hidden figures, the clipped Weighting select,
  Side-by-side without sideways scroll, a keyboard-usable dot picture), the table is one tab stop,
  a tablet-width layout bug that hid the company column fixed, trap badges no longer halve names,
  the Menu pill steps aside, and the Track record tile says plainly that 8 months is too short to
  tell skill from luck. **Stock sheet:** real headings, tabs that move focus, stepping that keeps
  focus, a plain-English "What it measures" for 38 metrics (checked against the engine), labelled
  figures on a phone, a research toggle, and printing the sheet alone; How it adds up now labels
  scores High / Above mid / Below mid / Low instead of Strong / Weak (a low Risk score is a volatile
  price, not a weak company). **Factor Lab and research page:** charts readable by tap and keyboard,
  units on axes, a retry when a data part fails, compact phone cards, contents list, print styles.
  **Trading bot (screener-bot `7f4328f`, CI green):** one-row masthead, an honest first-mark state,
  keyboard-reachable ladder, legible heat map, an ops strip that counts only due days, and ROADMAP
  3.7's go-live health ledger (measurement only). Detail: `plan/ui-elevation.md`, NIGHTLY_LOG.md
  2026-10-27 (owner-run evening), the bot's SESSION_LOG.md.

- **2026-10-27 - Ideas from TradingAgents: DONE (owner-run).** Owner: *"look into this repo to see if
  you can steal any ideas from it"*, then *"Yes make all changes necessary."* The review is
  `research/2026-10-27-tradingagents-ideas.md` (its own results are not evidence; no AI opinion enters
  a score or a trade). Built from it: the evidence base's holiday entry fix (a run on a market holiday
  no longer starts at the close its ranking was built from), "The case against" in every stock's sheet,
  and the bot's swap ledger (what each rebalance's trades were worth, ROADMAP 3.10).

- **2026-10-27 - "A full in depth UI/UX update to all the tools": first pass DONE (owner-run).**
  Owner: *"right now it looks okay, but it can look great. Be creative and look into absolutly
  everything."* All four tools, presentation only - every number, rank and sentence byte-identical
  (payload diffed against the live site). The direction and shared tokens are `plan/ui-elevation.md`:
  one typeface with a confident headline voice (a serif was tried and removed the same day at your
  request - headlines now match the EXPE ticker), the data as the decoration, depth through light. Shipped: the
  dashboard's ranking drawn as one dot per company, leader score fingerprints, a small true chart on
  every home tile, heat-shaded scores, a compact phone list, and a real fix (Reporting soon cut ~100
  companies off at 5,000 px); the drilldown's masthead with its place among all 498, heat score
  tiles, the arithmetic as a receipt, a folding header, keyboard and drag-to-close; the Factor Lab's
  chip wall replaced by a grouped index with verdict charts, and the research page's headline drawn
  as intervals; the bot's page at AA contrast with a calmer tape, a one-row phone masthead and the
  replay unmistakably labelled machinery. What was deliberately left is listed in
  `plan/ui-elevation.md` "Left for a later pass". Nightly sessions still do not take on design work
  (2026-10-07) - those items are owner-run unless you say otherwise.

- **2026-10-24 - The screener's half of phase 1: DONE.** Items 1-4 shipped 2026-10-22; items 5
  and 6 shipped 2026-10-24 (06:00 weekend session) - `signals.json` written only after every
  gate and staged only by the data loop, the four audit identifiers in `kpis`, and each
  published run's raw fetch archived outside OneDrive and verified against the hash the page
  publishes. No score moved. The bot's own halves remain owner-run work in `screener-bot`.
  The original item, with what each sub-item shipped, follows.

- **2026-10-21 - The screener's half of the plan to real money: no wrong or stale ranking reaches the
  trading bot.** Owner: *"I want you to start thinking in the way that you need to make me money in
  the stock market with this tool. And that's going to be through the trading bot."* The plan is
  `screener-bot/ROADMAP.md` (rewritten 2026-10-21 from five audits); its **phase 1** is the input
  side, and these items are this repo's. Measured: on a normal day the top 25 gains at most 4 new
  names and the rank correlation with the previous run is >= 0.981 (the 10-09 overhaul: 6 and 0.935;
  the broken 07-28 run: 24 and 0.016). In order, each with its test:
  1. **Rank-continuity gate** in `check_run_health.py` (bot ROADMAP 1.3): FAIL below 0.90 correlation
     with the last published run, more than 8 new top-25 names, or more than 3 top-25 names below #40;
     override only when the methodology version changed and a changelog entry is dated today. Test: a
     shuffled ranking with normal spread fails, a normal day passes, an overhaul with its entry passes.
  2. **The empty-record hole** (1.4): FAIL below 490 scored or coverage exclusions above 2% of the
     universe, and count them toward the 40% fetch gate. Today `meta.json` shows 2 unscored while the
     log says 0 failures.
  3. **Price freshness** (1.5): publish each price's bar date; FAIL unless >= 95% sit on the expected
     session, or if over half are unchanged across a session.
  4. **Data-loop git hygiene** (1.9): fail closed when `git pull --ff-only` fails; push only the data
     commit, never all of local `main`; put `tests/test_bot_payload_contract.py` in the publish gate.

  **Items 1-4 BUILT 2026-10-22 (on a worktree branch; merged by the session that relays it).** All in
  `scripts/check_run_health.py` / `scripts/data-run.ps1`, tested in `tests/test_input_gates.py`, and
  replayed before shipping against every page the site published since 2026-08-21
  (`research/measurements/2026-10-22-input-gates-replay.py` + JSON; 62 versions, 46 data-loop runs):
  **no ordinary day fails any rule**; the known-bad pages do (07-28: Spearman 0.856, 10 new, 7 fallen;
  08-06 synthetic and 08-07 warm-start: -0.017, 22 new, 23 fallen, no prices; 08-10: no prices).
  - *1:* the baseline is `dashboard_data.js` as committed at HEAD (the working-tree file is the run
    itself by then). "Methodology version" = `RunContext.config_hash` - the scored-cache key, which
    covers every weight, the data-quality/universe/sector/trap/regime/share-class rules and the
    `scoring_schema` counter - recorded in `meta.json` and published as `kpis.methodology_version`.
    **One deliberate change to the wording:** the changelog entry may be dated from the published
    run's day to today, not today only - measured, 6 of the 46 data-loop runs (09-02, 09-03, 09-11,
    10-13, 10-20, 10-22) were the first scored under a change documented the day before, and under
    "today" only a refusal there could never clear (every later run is compared with the same stale
    page). The 10-09 overhaul passes outright (0.935, 6 new, 1 fallen) and had the waiver available.
    Known limit, written in the docstring: a bad page published by a code session (ungated here)
    would make good runs fail until item 5 moves the baseline to the last data-loop run.
  - *2:* `universe.json`'s `failed` (fetch errors + empty records + coverage filter) over 2% of the
    universe, or under 490 ranked; history max 0.4% (HONA, VYLR), min 498 ranked. `data-run.ps1`'s
    40% gate now counts every "Excluded from scoring" ticker, once each.
  - *3:* `stock_detail[t].price_date` (the quote's `regularMarketTime` in Eastern, or the last bar
    when the quote is missing). Expected session from a rule-based NYSE calendar (holidays verified
    2022-2027; an unscheduled closure costs one discarded run). Verified live on a 29-stock run at
    12:45 CT: 29/29 dated 2026-10-22. History cannot replay the dates (they did not exist); its
    unchanged-across-a-session share peaked at 1.2% against the 50% line.
  - *4:* pull failure and a local `main` ahead of `origin/main` both stop the run before the
    screener; the push is `<data commit>:refs/heads/main`, only when it is the single commit ahead;
    `test_bot_payload_contract.py` and `test_input_gates.py` are in `check_published_claims.py`.
  The methodology page states the new refusals from the gate's own constants.
  **5 and 6 BUILT 2026-10-24 (06:00 weekend session) - this repo's half of phase 1 is complete.**
  5. **Only the data loop's run is tradable** (1.2, this repo's half): after every gate `data-run.ps1`
     writes `signals.json` (top 40, run_id, git_sha, raw-fetch sha256, gate verdicts); the code
     runner never stages it (test it beside `tests/test_gate_ordering.py`). Code sessions' full runs
     keep publishing the page; they stop being what the bot trades.
     **DONE.** `scripts/write_signals.py`, called from `data-run.ps1` after the published-claims
     gate and before the commit, with `signals.json` in `$DataArtifacts`. Each gate now records its
     verdict as it passes (`$GateVerdicts`), and the two documented fallbacks - node absent, pytest
     absent - record **`warn`** rather than silence, so `all_gates_ran` tells a consumer a check did
     not run. There is deliberately **no `fail` verdict**: the file is written only after every gate
     accepted, so a failing verdict in it could not be true, and the parser refuses one.
     It is **not** a gate - a failed write leaves the previous `signals.json`, which is stale and
     which the bot's own freshness rule declines; discarding a good run over a 10 KB side file would
     cost a day of evidence. Verified end to end against the 2026-10-23 published run: top 40 in
     rank order beginning EXPE APA HST INCY SNDK, 9,673 bytes.
     `tests/test_tradable_signals.py` (22), in the publish gate.
  6. **Audit trail** (1.10): `run_id`, `git_sha`, a config hash and `raw_sha256` in `kpis` (add them
     to the contract test); archive each published run's raw fetch and log outside OneDrive, never
     pruned.
     **DONE, both halves.** `kpis` carries `run_id`, `git_sha` and `raw_sha256` beside the
     `methodology_version` published since 2026-10-22; `run_fingerprint.py` is the one computation
     and hashes **this run's own** `00_raw_fetch.parquet`, never the copy
     `generate_dashboard._find_raw_fetch` borrows from a neighbouring run for display (right for a
     price target, a lie in an audit trail), and publishes an absent identifier as `null` rather
     than as git's literal `"unknown"`. The rebuilt payload differs from the live one in **exactly
     those three keys and nothing else** - no score, rank or sentence moved.
     `scripts/archive_run.py` then keeps each **published** run's raw fetch, log, config and
     universe in `%LOCALAPPDATA%\ScreenerArchive`, verified by re-hashing the copy against the
     hash the page publishes. Outside OneDrive because the synced tree rewrites mtimes (the reason
     `latest_run_dir` stopped trusting them on 2026-10-16), can leave a file as an on-demand
     placeholder, and has a quota; outside the repo because `prune_artifacts.py` empties `runs/`
     after twenty runs - **about four weeks, after which the published hash pointed at nothing.**
     Never pruned, by design; it reports its size each run instead. ~1.9 MB a run, ~0.5 GB a year.
     Verified on this machine, not just in tests: the 2026-10-23 run is archived and its archived
     parquet re-hashes to the value the regenerated payload carries.
     `tests/test_run_fingerprint.py` (8), `tests/test_run_archive.py` (14), both in the publish gate.
  **What this does not do, and is the bot's half:** nothing in `screener-bot` reads `signals.json`
  yet. Until it does, the file accrues beside the page and changes nothing. The bot's halves
  (fresh-ranking rule, methodology pause, second price source, pre-trade verifier) are owner-run
  work in the bot repo. **None of this changes a score.**
  **The first `signals.json` arrives with the 2026-10-26 (Monday) 02:00 run** - it is deliberately
  not committed by hand, because a hand-written one would assert a gate stack that never ran.

- **2026-10-22 - One pre-registered test of a stop-loss on the bot's rule. DONE the same day
  (06:00 session) - and the prediction failed in two of the three periods.** Registered and built in
  one commit (513c364), so the git history is the pre-registration; all 31 ledger rows rerun in the
  same session. **The result:** the 10% stop cut both the worst month and the deepest fall only in
  2020 - mid-2023, the period containing March 2020 (a -17.27% month became -13.96%, all 25
  positions stopped). In the **held-out** years it made the deepest fall nearly twice as bad
  (-7.52% -> -14.13%) and the worst month half again worse; in 2012-2019 it made both slightly
  worse. Turnover rose 1.4x-1.8x as predicted. Across 176 months the stop changed the result in 174
  and **helped in 82** - fewer than half. A stop pays for the falls it avoids with the rebounds it
  misses, and a run of ordinary 10% dips and recoveries is what it loses on.
  **Why this is a result and not a failure:** the prediction was on the public record before the
  number existed, and the construction was checked against the paper's own frequency figure rather
  than assumed - 8.1% of positions stopped a month in 2012-2019 and 18.5% in 2020 - mid-2023 against
  Han, Zhou & Zhu's 10.05% of winner positions over 1926-2013, higher where the period was more
  volatile, which is what they report too. It is **not** a refutation of the paper: their gain comes
  mostly from the short side ("it seems mainly coming from the losers portfolio") and this screener
  has no short side. Decision-grade for nothing before 2027-02-11, and **one level was registered
  and one was run** - a test now fails if a second stop level is ever registered.
  `research/2026-10-22-stop-loss-on-the-bots-rule.md`; the research page carries the arm beside the
  unstopped rule with a verdict sentence generated from the two summaries, so it can say the
  prediction failed, and does. The original item follows.

  Owner, 2026-10-21, on
  trader-style setups: *"setting price targets on a chart ... the setup and the price target and ...
  the stop loss."* Answered (screener-bot `SESSION_LOG.md` 2026-10-22): chart rules mostly fail after
  costs and fair testing, stop-losses usually lower a diversified book's return (Kaminski & Lo 2014,
  *J. Financial Markets*), and the bot's exit is a rank - so the bot now shows chart context and no
  stop. The one stop with published support is against **momentum crashes** (Han, Zhou & Zhu 2016,
  "Taming momentum crashes: a simple stop-loss strategy"). Test exactly that, once:
  1. **Register before building** a new evaluation in `research/experiments/registry.yaml`,
     `bot-rule-v1.1-stop10`: the existing `bot-rule-v1.1` rule plus a per-stock stop - a holding that
     closes 10% or more below its price at the start of the month is sold at that close and its slot
     stays in cash until the next monthly rebalance (Han, Zhou & Zhu's construction; read their paper
     for the exact rule and cite the page). **One variant only - never sweep the stop level.** Write
     the prediction first: lower maximum drawdown and worst month, mean excess about unchanged or
     slightly lower, turnover higher.
  2. Build it in `simulate_bot` using the daily prices in `cache/v2_daily.parquet`; registry and
     engine edits mark every ledger row stale, so plan the ~47-minute resumable rerun
     (`scripts/rerun_experiments.py`) in the same session, and put both changes in one commit.
  3. Report it beside `bot-rule-v1.1` on the research page. **Decision-grade for nothing before
     2027-02-11** (rule 5); any bot change would still go through the bot's `STRATEGY_LOG.md` first.

- **2026-10-20 (owner-run, evening) - The context layer (opened 2026-10-08): CLOSED. What was
  left is written down, the defects it hid are fixed, and the one thing remaining only time can
  deliver.** Three sessions running had deferred it while its queue was nearly done and nobody had
  said what remained, so the audit came first: every queue item and every context panel against the
  code. **What it found on the live site:** the options panel told readers of **485 of 501** stocks
  that their quotes were "the previous close" when the 13:00 session's live run had taken them in
  the middle of that day's session - fixed, and the panel now says when quotes were taken. **In
  the evidence each signal is building:** the same run had replaced the morning's record with the
  day's unfinished prices (restored, and a run made while the market is open no longer writes it),
  and the evaluation had been mixing the old and new put-skew measures across six days that the
  plan said to leave out (it now leaves them out). **Two sentences said more than the code**
  (a quarter of Momentum does not skip the latest month; the stat strip shows a momentum card only
  when the cut is on) and are corrected, and five more sentences that state how a context number is
  computed now have registered checks that test what the code does, not that a string exists. **No
  score, rank or main-payload byte moved.** `plan/context-layer.md` "CLOSED 2026-10-20".
  **The one remaining item is time, not work:** each signal's first one-month reading arrives with
  the **2026-11-09** run (the put skew's about 11-16), and the evidence bar for any signal to be
  *considered* for the score - 8 independent monthly observations - is about **mid-2027**. Read the
  morning brief's context line then; nothing about it is deferred. One finding to know: 51 stocks
  lost the "against its own five years" chart on 10-19 because the SEC's free data feed has not
  published their July/August quarterly figures (verified for Abbott, Duke and S&P Global); the
  chart returns when it does. The original item and its progress log follow.

  - **2026-10-08 - The context layer: technicals, options, insiders, macro and a track record.
    First draft built by an owner-run session; the nightly sessions now own making it right.**
    Owner, verbatim: *"This is where I want people to come for all of their investing needs ... maybe we should take like technicals into account for timing of investments? Or macro data? Or options data? ... the goal is still long term ... if free somehow ... you would just build the first rough draft of it, then the nightly sessions would really drill into it, and make sure that it is perfect moving forward."* He chose all four (track record, a per-stock "Before you
    decide" panel, a market backdrop, insider buying) and chose **"context only, track them"**: shown
    beside the score, never in it, recorded every run so each signal builds an out-of-sample record.
  
    **The brief is `plan/context-layer.md` - read it first.** Its "Known limits of the draft" list is
    the queue, in order: (1) measure that the context pass costs the core fetch nothing; (2) the share
    of stocks with usable option quotes at 2 AM - **measured and fixed in code 2026-10-09**;
    (3) insider data from the SEC's own filings - **done
    2026-10-08 (late)**: the owner gave a contact email for the SEC's User-Agent, which lives outside the
    repo in `data/sec/user_agent.txt` (gitignored); never copy it into a tracked file; (4) one research note per signal;
    (5) the evaluation harness over `data/context_log/`; (6) track-record hardening; (7) macro data
    vintages. This is product and data work on the new layer - it does **not** reopen the closed
    redesign, and it never moves a score (CLAUDE.md row "ctx").
  
    **Progress (update this line each session):**
    - **2026-10-17 (13:00 slot) - the macro backdrop's research note is done, and reading the sources
      found three sentences on the live page that were wrong about their own evidence.** Queue item 4
      now has one signal left (the track record). `research/2026-10-17-macro-backdrop.md` checks all
      five readings and all three factor notes against the papers themselves, with every DOI resolved
      through Crossref before it was written down. **What it found, in plain terms:** the labour-market
      sentence told you the Sahm rule "has marked **the start** of every US recession since 1970" - on
      the rule's own real-time series the signal arrived **after** the recession had already begun in
      **6 of 8** cases, which is also what Claudia Sahm's own chapter says ("within three months of the
      start"; "the unemployment rate tends to lag the business cycle"), and the page named **no** false
      alarm while the record holds **two**, one of them in **2024** - visible in the very chart printed
      beside the sentence. The yield-curve sentence credited a 1998 paper with two facts it does not
      state: a "6 to 24 month" lag (measured: **6 to 17**) and "at least one false alarm" (the one clear
      case, 1966-67, falls *outside* the period the same sentence names; the New York Fed reports **no**
      false signals from 1968 to 2005). The credit-spread sentence carried **no source at all** and
      explained a widening spread by default risk - the one component the standard paper on the subject
      shows carries no predictive information. All three are corrected, with 13 tests that **rebuild
      each record from the Federal Reserve's own data** rather than trust a stored summary, and the
      corrections reach the live page at the next 02:00 run. **No score, rank or number moved.**
      The note also answers the standing question for good: **no macro reading will ever join the
      score**, because one number a month for the whole market cannot rank 500 companies against each
      other - it can only move the weights, which is a different claim with discouraging evidence
      behind it (AQR's own authors call factor timing "deceptively difficult", and index providers keep
      macro out of factor construction). So the backdrop stays what you asked for: context for timing
      and sizing, beside the score.
      **Next for this item: the track record's note** (queue item 4's last), then item 6,
      track-record hardening.
    - **2026-10-15 (13:00 slot) - deferred, and why, with nothing lost.** The session carried on from
      the owner-run midday entry's Next instead: a measured input defect left open in
      `research/2026-10-14-yahoo-vs-sec.md` section 4b, where the screener invented a quarter the
      source had never published (Berkshire's net income was scored 14.5% below its own filing). It is
      fixed and exact against the filings, and wiring its sentence onto the page turned up a live
      defect - the drilldown function those badges live in is **never called**, so this morning's
      quarterly-rejection badge could never have appeared. **Next for this item is unchanged:**
      item 4's two remaining per-signal notes (macro backdrop, track record), then item 6,
      track-record hardening. Nothing here was started, so nothing is half-done.
    - **2026-10-14 (13:00 session) - queue item 4's three open page-sentence findings are DONE, and
      reading the paper turned up a correction the next session has to carry.** All three were the
      same failure - a figure from a paper printed beside a number the paper did not measure.
      **(a)** The put skew is now Xing, Zhang & Zhao's own construction (the out-of-the-money put
      nearest 95% of the price minus the **at-the-money call**, not the mean of call and put at 90%),
      with both implied volatilities printed beside it so the subtraction is checkable on the row.
      The old measure was their skew *minus half of a different published signal*; measured on 25
      names from the same option chains, the two **disagreed on the sign for 7 of 22 (32%)**, and the
      old one produced +46.6 IV points for one stock where the paper's own 95th percentile is +19.92.
      **(b)** The sentence now quotes the paper at the horizon a monthly reader can act on - 10.9% a
      year held one week **and 6.5% held four** - and gives McLean & Pontiff's 58% post-publication
      shrinkage as an upper bound. **(c)** Put/call open interest is off the page: it was a bare
      *level* with no sentence, where the evidence is about flow and is spent within a week. It is
      still logged, so its record keeps accruing.
      **The correction:** the 10-12 note concluded that *every* option-implied signal decays faster
      than this screener acts, listing XZZ as "weekly rebalanced" - it had the paper second-hand. The
      paper's Table 4 measures the same spread at a **four-week** holding period (6.52% a year,
      t 2.70) and out to 28 weeks with *rising* t-statistics. Withdrawn for XZZ, still standing for
      the other three studies. It does **not** make the skew a candidate for the score, but the first
      `1m` record from `context_eval.py` (window closes 2026-11-07) must be read as a test of a claim
      the paper makes at that horizon - and the five log dates before today hold the old
      construction, so they are excluded rather than spliced.
      **No score moved** (rehearsal: `dashboard_data.js` byte-unchanged; context payload changed 0,
      added 0, removed 941 - the withheld old skews and the open-interest row).
      **Next: item 4's two remaining per-signal notes** - the macro backdrop and the track record -
      then item 6, track-record hardening.
    - **2026-10-14 - deferred, and why.** The 06:00 session's test baseline was red: the source had
      stopped serving one `.info` field and the dividend yield had emptied for 495 of 501 stocks in the
      run published at 02:00, which also put "Dividend Yield: None" on the page for Coca-Cola, J&J and
      Procter & Gamble. A failing gate outranks this queue, so the session spent itself on that, on the
      three further defects it exposed, and on giving the 02:00 loop a gate that would have caught it.
      **One thing landed for this item anyway:** Xing, Zhang & Zhao (2010) was obtained and read from
      the paper, so the put-skew correction in item 4 now has its definition from the primary source
      (`SKEW` = OTM put at 0.95 moneyness minus **ATM call**, 10-60 day options) rather than
      second-hand. **Next is unchanged:** item 4's remaining per-signal notes (macro backdrop, track
      record) and its three open options-panel sentence corrections, then item 6.
    - **2026-10-12 - queue item 2 is CLOSED, and closing it caught a false statement on the live site.**
      Today's 02:00 run was the first scheduled one after a 20:00 refresh: options `ok` **397 of 503**,
      `partial` 59, `quotes-closed` 47, against **0 of 503** before the fix. The after-close cache works.
      But the quotes were stamped **Saturday 2026-10-10** and the page told readers of **455 of 501**
      stocks "Quotes are the close of Oct 10" - the refresh runs at 21:00 ET, already the next UTC day,
      and it stamped the UTC date, so every refresh had named the session *after* its quotes. Fixed
      (`market_session_date`, plus one `is_session_date` predicate shared by the cache and the
      generator), the cache and the run's copy repaired, and the site republished the same session:
      `dashboard_data.js` **byte-identical**, `dashboard_context.js` 455 changes, **all of them the
      date**, and no panel lost. **Queue item 4 advanced:** the options panel's per-signal note is done
      (`research/2026-10-12-option-implied-signals.md`) and concludes the option signals are **not**
      candidates for the score - every supported one decays faster than a monthly review cadence - with
      three page-sentence corrections left open in `plan/context-layer.md` item 4.
      **Next: item 4's remaining per-signal notes** (the macro backdrop and the track record have none),
      then item 6, track-record hardening.
    - **2026-10-09 (owner-run, afternoon) - a new signal, and the evaluation's sector input repaired.**
      "Against its own five years" (each stock's earnings and FCF yield against its past 60 month-ends,
      from SEC filings; `valuation_history.py`) joined the panel and the context log as two signals
      (`_ctx_vh_ey_pct`, `_ctx_vh_fy_pct`) that `context_eval.py` evaluates like the rest. A review found
      the logs had never carried the GICS sector, so the sector-relative signal was always empty; both
      committed logs were repaired. A `--tickers` run no longer rewrites the log or the track record.
    - **2026-10-09 (owner-run, daytime) - the outstanding step is done, and items 4-6 moved.** The
      `Screener Option Quotes` task is registered and verified (`Get-ScheduledTask`: one weekly 20:00
      trigger, no logon trigger; loops still PT3M / PT20M) and a live smoke test wrote the cache at
      08:46 CT. Item 5 (the evaluation harness) is built - `context_eval.py`, a line in the morning
      brief, first window closes 2026-11-07. Item 4 step one: every research sentence on the panel was
      checked against its source, three corrected (`research/2026-10-09-context-panel-claims.md`).
      Item 6 progressed: thin cached price columns are repaired, and picks the price source no longer
      serves are named on the page. **Next: confirm the `ok` share from the first 02:00 log after a
      20:00 refresh, then item 4's per-signal research notes.**
    - **2026-10-09 - item 2 measured and fixed in code; one machine step outstanding.** The options
      panel was empty for **every stock on every scheduled run**: `ok` for **0 of 503** at the 02:00
      loop's hour against **394 of 503** at 21:27 ET the evening before, because the source serves the
      chain overnight with every bid, ask and implied volatility at zero. Fixed by collecting quotes
      after the close (`options_cache.py`, a new weekday-20:00 task defined in `register-tasks.ps1`)
      and having the 02:00 pass **probe** rather than guess the hour - it now spends 3 option requests
      instead of ~1,000, reads the cache, and the page names the session the quotes came from.
      **Outstanding:** the task was not registered on the machine - every PowerShell call, including a
      read-only `Get-ScheduledTask`, is auto-denied in a non-interactive session, so this was out of
      reach rather than skipped (rule 11). Next session: run `scripts/register-tasks.ps1`, confirm all
      three tasks with `Get-ScheduledTask`, then re-measure the `ok` share from the next 02:00 log.
      **Then item 2 closes and item 4 (one research note per signal) is next.** The exact verification
      steps are in `plan/context-layer.md` item 2.

- **2026-10-20 (13:00) - the bank ROE/ROA proposal: REVIEWED and ACCEPTED. Two of the heaviest
  numbers in a bank's quality score were ratios nobody had a definition for.** Raised 2026-10-19
  and decided by the next scheduled session, as the routine requires. ROE and ROA are 60 of the
  bank Quality table's 100 points - about 13 composite points for each of the 46 bank-like
  companies - and they were read straight from the data provider's own two ratios. **Neither the
  provider nor the library documents what those ratios mean**, which is the exact objection that
  got another provider-supplied growth figure thrown out of the engine earlier. Working out what
  they are by trying every candidate construction showed they are built on *consolidated* profit
  and equity, including the share belonging to minority holders of subsidiaries the company only
  partly owns.
  The decisive test was against the companies' own SEC filings: rebuilt from the filings, the new
  construction - profit over the **average** of the balance sheet now and a year ago - agrees
  within **0.5% for 37 of 37** companies that can be checked, where the provider's ratios agreed
  within 2% for **21** (ROE) and **12** (ROA) of 35. Averaging is what the FDIC, the FFIEC and
  JPMorgan's own 10-K all do, because a bank earns its profit on the balance sheet it carried
  *through* the year. It also means the screener now has **one** definition of ROE instead of two:
  the figure inside Sustainable Growth already worked this way, so the page had to carry a note
  warning readers the two were different. They now agree for 46 of 46.
  **It also fixed a live defect.** The provider serves no ratio at all for Morgan Stanley or W. R.
  Berkley, so those two were being ranked on a *different* formula from the other 44 inside the
  same comparison - the very fault the screener removed from its earnings metric once before. The
  original note caught one such company; there were two by today.
  **What the review added**, which is why a second session decides these: availability was
  re-measured on a second day's run and a fresh probe (**46 of 46**, balance sheets exactly 365
  days apart) rather than taken from the note's single morning. And the note left one judgement
  call open - whether the asset ratio should count the minority holders' profit too. **Refused**,
  with the measurement: it would flatter exactly the three unusual companies whose shareholders own
  least of the balance sheet being divided (Interactive Brokers reads 2.3% on group profit against
  0.5% on its shareholders'), and the regulators put that income on a separate line for this
  reason. The asymmetry that remains is now printed on the page instead of hidden.
  Effect, isolated properly: **top 25 unchanged, no company outside the 46 affected**, bank-like
  median move 5 places, IBKR 419 -> 449 the largest. A full run was made in the session, so it is
  live now. `METHODOLOGY_CHANGELOG.md` 2026-10-20 (13:00 session);
  `research/2026-10-19-bank-roe-roa.md` section 9.
  **One proposal from 2026-10-19 is still waiting for a decision:** scoring each company once
  where it has several share classes (`research/2026-10-19-share-classes.md`).

- **2026-10-20 - the bank price-to-book proposal: REVIEWED and ACCEPTED, and it fixes a number the
  site had published wrong since March.** Raised 2026-10-19 and decided by the next scheduled
  session, as the routine requires. Price-to-book is the heaviest thing in a bank's or insurer's
  valuation - 60 of that table's 100 points, about 13 composite points for each of 46 companies -
  and it was read from the data provider's ready-made ratio, which is a **per-share** figure.
  **Berkshire Hathaway's book value is quoted per Class A share ($522,226) against a Class B share
  price (about $532)**, so the screener published its price-to-book as **0.0010** where the company's
  own filed equity over its market value is **1.52** - wrong by a factor of 1,495, which is exactly
  the 1,500-to-1 ratio between the two share classes. That made Berkshire the cheapest bank-like
  stock on the page by a factor of a thousand, in **all 52 snapshots since March**, and it was
  ranked 65th this morning on the strength of it.
  It is now market value divided by common shareholders' equity from the same balance sheet as
  everything else that company is scored on - the construction MSCI, S&P DJI and the banks' own
  filings use, and one with no per-share unit to get wrong. **Berkshire is 139th.** Nothing else
  of consequence moved: the top 25 is unchanged, no company outside the 46 changed at all, and the
  bank-like set moved a median of 1.5 places.
  **What the review added to the proposal**, which is the reason a second session decides these:
  the note's evidence for the one thing that could have sunk it - is the figure actually there for
  every company? - was a single morning's probe. It was re-measured on a fresh probe and a second
  day's run: present and positive for **46 of 46**, at the same balance-sheet date as the run for
  46 of 46. That is precisely the test the earnings-definition proposal **failed** on 2026-10-16
  (23 companies had no figure at all), and it is why that one was refused and this one was not.
  Berkshire's corrected figure was also checked against its own SEC filing rather than against
  another of the provider's rows. A full screener run was made in the session so the fix is live
  now rather than at 02:00. `METHODOLOGY_CHANGELOG.md` 2026-10-20;
  `research/2026-10-19-bank-price-to-book.md`.
  **Two proposals from the same day are still waiting for a decision:** bank ROE/ROA, and scoring
  each company once where it has several share classes.

- **2026-10-16 - The investor pass: done (owner-run, overnight 2026-10-15/16).** Owner, in chat: *"a deep
  ui/ux pass to make it look really nice and expensive, and premium for investors ... guide the users eyes,
  and show things first that makes sense."* Fifteen presentation-only phases, each merged and tagged
  separately with the data files byte-identical, each looked at 1440 and 375 (and 320 at the end). The page
  now reads statement -> four figures beside it (with the track record and its length) -> the leaders as
  score profiles -> tiles that each state a finding -> a quiet table; the stock sheet opens on the eight
  scores; one type scale, one panel radius, one heading voice, and the research page and the lab share the
  front page's bar. Defects found by looking and fixed on the way: charts drawn at half width, a nav that
  clipped below 1340px, default-violet links, overflow at 375 and 320. The record is
  `plan/dashboard-investor-pass.md`; `NIGHTLY_LOG.md` 2026-10-15/16 has the account.

- **2026-10-16 - the earnings-definition proposal: REVIEWED and REFUSED, and the earnings-yield row
  now says what one-off charge is inside the figure.** Raised 2026-10-15 (owner-run) and decided by
  the next scheduled session, as the routine requires. The proposal would have scored earnings yield
  on the data source's "Normalized Income" - net income with its unusual items taken out. **The
  research behind it is good and is not what it failed on**: company earnings without one-off items
  predict next year's earnings far better than the headline figure (0.810 against 0.637), and MSCI
  builds its P/E the same way. It was refused because the *data* cannot be applied evenly: at the
  twelve-month window the screener actually scores, **23 companies have no adjusted figure at all -
  Amazon, Bank of America, Berkshire Hathaway and Boeing among them** - so they would have been
  ranked on earnings including their one-offs while 265 others were ranked without. The screener
  fixed exactly that fault in this exact metric once before. Worse, **the companies left out are the
  ones with the biggest one-offs**: 8 of the 18 checkable ones carry items worth more than 10% of
  net income, Boeing 434% (a $9.7bn gain on selling a business) and General Mills 2,193%. So the
  change would have cleaned up the small distortions and kept the two largest in the index.
  Checking the note's own stated refusal test on all 503 companies rather than the 20 it suggested
  settled it: **120 of 493 companies tag a restructuring or impairment charge in every one of their
  last four years** - whatever those are, "unusual" is not the word. What shipped instead is the
  honest half, and the same remedy the capex refusal got: each affected stock's earnings-yield row
  now says, from that company's own filings, how large a one-off charge sits inside the earnings
  (47 of 501 stocks, 9 of them in the top 100; **37 of the 47 report one every single year**).
  Section 8 of `research/2026-10-15-earnings-definition.md` has the measurements and what would
  reopen it.

- **2026-10-15 - the capex proposal: REVIEWED and REFUSED, and the page now says what the capex
  figure contains.** Raised 2026-10-14 (owner-run) and decided by the next session, as the routine
  requires. The proposal would have taken a captive finance arm's lease purchases out of
  free-cash-flow capex for GM, Deere, Caterpillar and PACCAR - GM's FCF yield 0.3% -> 8.0%, its
  sector percentile 10 -> 90, its composite up 7.9 points on the heaviest metric in the screener.
  **It was refused because its own sources do not construct the ratio that way.** GM's fiscal 2025
  10-K defines adjusted automotive free cash flow from **net automotive** operating cash flow of
  $18.7B; the consolidated figure the screener uses is $26.87B. The proposal removes the finance
  arm's capex and keeps its $8.17B of operating cash flow, which would publish $17.57B of free
  cash flow against GM's own $9.5B - **85% too high**, where today's figure is 81% too low. The
  whole lease cycle, from GM's own tags: $15.79B of vehicles bought, $7.80B of rentals collected
  (inside operating cash flow, so the proposal keeps them), $10.10B received when the vehicles are
  sold at lease end (counted by neither construction). **The clean ratio cannot be computed from
  free data** - a segment-level operating cash flow is MD&A prose, not an XBRL fact - so what
  shipped is the honest alternative: every affected stock's FCF-yield row now says, from its own
  filings, how much of its capex is assets bought to lease out and that its own free-cash-flow
  figure is the industrial business only. Section 5 of `research/2026-10-14-capex-definition.md`
  has the measurements and the two things that would reopen it.

- **2026-10-07 - Premium redesign and calculation transparency: finished.** Owner-run, five
  passes in one evening, verified in a real browser at 1440, 375 and 320px and live on the
  public site. Shipped, beyond the first version: search palette (Ctrl/Cmd+K), stock links,
  J/K stepping, Compare with the composite gap decomposed, workings CSV, Add to Holdings from the
  sheet, analytics that filter the table, every metric's calculation one click away with its
  equation checked against the engine for every stock, reasons for unused metrics, a real rank
  history chart with the ordinary-variation band, brand mark / favicon / page title / meaningful
  stat strip / footer, focus trapped in every dialog, AA contrast on every surface, keyboard
  navigation of the rankings, the shell painting before the data lands (LCP 4.8 s -> ~0.3-1.1 s
  at 10 Mbit/s), and fixes found by looking: the sheet lifting its own header 164px, analytics
  cards running 44px off phone screens, the drilldown's nav order, Peers' green/red verdicts,
  a history rank 1-3 off for 284 stocks. Nightly sessions now return to methodology and overall
  improvement (owner direction, same night).

  <details><summary>Archived text of the two finished items, as they stood when closed</summary>

- **2026-10-06 — Show the numbers that go into every score, and make the
  arithmetic provably right. This builds trust; spend real sessions on it, in
  step with the premium item below.** Owner, verbatim: *"I want it to have more
  data integrity, or calculation integrity - we can see how things score, but we
  don't actually see the numbers going into any calculations in the breakout
  details for each company. This will add trust to the screener."*

  **The full plan is `plan/calculation-transparency.md` - read it first.** It holds
  the goal, the design principles, seven stages (T0a, T0b, T1-T6), the tests and
  the sources. The short version: a reader should be able to follow any number from
  the composite, down through category score, metric percentile and raw value, to the
  company's own reported inputs - see every weight and peer count on the way - and
  recompute it in a spreadsheet and get the same answer.

  **Why this is urgent and not just a feature - three defects, measured on the live
  site 2026-10-06 while writing the plan** (reproduce with the two scripts in
  `research/measurements/2026-10-06-*.py`; do not trust these, re-run them):

  1. **The per-metric weights on the drilldown are not the weights used, for 276 of
     502 stocks (55%).** The page prints the generic configured weight; the engine uses
     bank weights, Piotroski-conditional weights and per-stock renormalisation.
     334 of 4,012 stock-category pairs cannot be reproduced from what is on screen.
     JPM's Valuation panel shows three heavily-weighted metrics as N/A, calls P/B
     (the bank's main metric) "Inactive", and prints a score no arithmetic on the
     page produces. Same class of bug as 2026-08-28.
  2. **"Composite = sum of the points" is false for 2 stocks** (FDXF, L): a coverage
     discount is applied after the weighted average and never shown.
  3. **The first sentence of every drilldown is false.** *"Its composite of 73.7 is a
     percentile: it scores above 74% of the universe"* - for the stock ranked **1st**.
     Off by a median of 19.6 points, by more than 10 points for 75% of stocks. The
     composite has been cardinal since Phase 13; the README, the generated methodology
     page's Step 5 and one plan doc still say percentile, while the same methodology
     page's Limitation 8 says the opposite.

  **Order, and why it outranks the design stages:** these are false statements on a
  public site, so **T0a (fix the false sentences, build the claims register) then T0b
  (true weights, reproducibility test, build-time refusal to publish a page whose
  arithmetic does not add up) come before any presentation stage.** Then T1 (lineage
  registry), then T2/T3 (inputs and percentile context in the payload), then T4 built
  *together with* the drilldown redesign (design stage D3 - do not style the old
  category tables twice), then T5 (an independent checker and a gate) and T6
  (per-input provenance).

  **Constraints that do not move:**
  - **No scoring change of any kind.** This is explanation, not methodology; nothing
    here may be justified by the backtest (rule 5) or the thin IC series (rule 4).
  - **The page shows the engine's numbers, never its own re-derivation.** Refactor
    `compute_category_scores` so weight resolution is one function used by scoring and
    export - a second copy in the generator or in JS is how defect 1 happened.
  - **Say what cannot be shown** ("provider-supplied", "computed from 252 daily
    closes") rather than print a formula that does not reproduce. A false equation is
    worse than none.
  - **Payload budget:** <= +150 KB gzipped inline, else per-ticker shards; measure
    after gzip and log it. Decision support, not advice: `BANNED_TERMS` applies to
    every new sentence. Display-only: inputs enter no metric, weight or rank.
  - **Any discrepancy the new checks find is reported, not smoothed over** - in the
    log and `METHODOLOGY_CHANGELOG.md`. Finding them is the point.

  **Progress (update this line each session):**
  - **2026-10-06 - plan written, nothing built yet.** Next: **T0a**.
  - **2026-10-07 - T0a shipped.** Defect 3 is fixed everywhere and can no longer
    come back. The drilldown's first sentence now reads *"Ranks 1st of 502 -
    ahead of 100% of the other 501 stocks. Its composite of 73.8 is a 0-100
    score computed from its 8 category scores and their weights, not a
    percentile"* - the share is `(N-rank)/(N-1)`, exact for all 502. The plan
    named four places saying the composite was a percentile; there were **six**
    (also `FORENSIC_AUDIT_REPORT.md`, and **a test that asserted the false
    claim**, which is why it survived). `claims.py` + 24 tests now make an
    unregistered or unchecked claim fail the build, and the data loop's publish
    gate runs them. Every number, rank and other sentence byte-identical:
    181,446 payload leaves, **502 changed (all this sentence), 0 added, 0
    removed**; **+309 bytes gzipped** against a 150 KB budget. Dashboard and
    methodology page regenerated, so it is live now rather than at 02:00.
    **A fourth defect was found and recorded, not fixed:** "rests on N of 18
    metrics" and the provenance badge's 60/80% colours use a hard-coded
    18-metric list, not the applicable-metric coverage the discount reads (35
    for a bank, 41 otherwise) - 62 stocks read under 80%, 3 were discounted.
    **Next: T0b** (true per-stock metric weights from the engine, the
    reproducibility test, the build-time refusal to publish) - which now also
    owns that fourth defect. `scripts/diff_payload.py`, which the plan assigned
    to T0b, is already built.
  - **2026-10-07 (owner-run session) - T0b, T1, T2, T3, T4, T5 and most of T6 are built and
    shipped, at the owner's request ("make all improvements right now ... then the nightly
    sessions do an even deeper pass").** The page now prints the weights the engine used
    (bank / Piotroski-conditional / rescaled), every metric opens to its formula, the
    figures behind it, whether they rebuild the value, and who it was ranked against; the
    nine Piotroski signals and eight Beneish indices are listed; the composite chain shows
    the coverage discount. **4,010/4,010 category scores and 502/502 composites rebuild from
    the payload; the build refuses to publish otherwise; `scripts/audit_stock.py --all`
    independently reproduces 502/502.** 24 metric equations rebuild at 99.5-100%. Payload
    gzipped is flat (1,268,733 B vs 1,278,885). **The deep pass - read
    `plan/calculation-transparency.md` "Status, 2026-10-07 evening" for the table - is, in
    order:** (1) the "download this stock's workings" CSV; (2) add the missing inputs at
    fetch (analyst per-quarter EPS, the risk-free rate and market return) so the last 12
    metrics can show an equation; (3) **research the four findings the build surfaced**
    (open item 0.9 in `CLAUDE.md`) - negative `operating_leverage` ranking best is the one
    with a measured effect; (4) put `audit_stock.py --sample 25` in the morning brief.
    **(1) shipped in pass 2 the same night** (Download as CSV).
  - **2026-10-07 (late, owner-run pass 3) - the numbers are on every row, not behind a
    click.** Owner, with a screenshot of the Valuation workings: *"there is nothing like
    showing the actual numbers going into any scores ... make sure the nightly sessions know
    that if something is changed with scoring, that it also updates on there, the frontend
    side of things to match the backend."* Each metric now carries a second line, e.g.
    "$4.5B free cash flow ÷ $31.0B enterprise value = 14.4% · 1st of 46 in sector, median
    4.0% · 100.0 x 45%"; a two-line card on a phone. The equations are templates
    (`metric_lineage.EQUATIONS`) the suite **evaluates against every stock's scored value** -
    19 exact ones reproduce 100% - so a formula changed in the engine without the page fails
    the build, and the data loop's publish gate runs the same check. Standing rule:
    CLAUDE.md 0.8c, `prompts/nightly.md` section 3, `DECISIONS.md` 0.8c.
  - **Commit after every stage.**

  **The test:** a student picks any stock, opens it, and can answer *"where did this
  63 come from?"* three levels down without leaving the panel; downloads the workings;
  a spreadsheet agrees with the page to the displayed precision; and the 02:00 data
  loop would refuse to publish a day on which that stopped being true.

- **2026-10-05 — Make the dashboard look and feel premium. Spend a lot of the
  next two weeks on it.** **The surface-by-surface plan is
  `plan/dashboard-redesign-master.md` (18 surfaces, stages D2-D8, measured budgets,
  order of work) - read it first; the brief below is the owner's words and the
  original measurements.** The calculation-transparency item above takes the first
  code session (T0a, T0b) because those are correctness defects; after that the two
  items interleave as the master plan's order table sets out, meeting at the
  drilldown. Owner, verbatim: *"It looks like AI slop. Make it look
  premium and expensive. Right now it does not look good, and it doesn't feel
  good to move around in it either."* Both halves count: how it **looks** and how
  it **feels to use**. This outranks the day's rotation focus on every day it can
  be worked, Mon-Fri, until the test at the bottom is met; the retrospective
  decides when it is done.

  **What was measured on the live site, 2026-10-05** (the documented failure the
  evidence rule asks for; re-measure before and after, do not trust these):

  - **The palette is GitHub's dark theme, unchanged** - `#0d1117` / `#161b22` /
    `#21262d` / `#e6edf3` / `#7d8590` / `#58a6ff`. That is the default look of
    generated dashboards, which is what "AI slop" is picking up on.
  - **Colour is spent everywhere, so it means nothing.** A rainbow gradient bar
    across the header, blue-gradient headers on the Top 5 cards, eight
    saturated bars per card (one hue per category), coloured sector pills,
    green/red/orange/purple text. Premium reads as restraint.
  - **The type is small and mono-heavy.** 12px is the size of ~2,100 text
    elements and 13px ~770; JetBrains Mono sets **~2,560 elements** - nearly
    every label and number - alongside two other families. Three typefaces with
    no clear role each.
  - **The rankings table is the main thing people use and it is the weakest
    surface.** All 502 rows are in the DOM (~9,900 nodes on the page), the table
    scrolls *inside a box inside the page* (nested scrolling is the single
    worst "doesn't feel good" culprit), scores are bare numbers with no visual
    encoding, and the filters are unstyled native `<select>` controls.
  - **The drilldown has no hierarchy.** "Why it ranks here" is the point of the
    tool and renders as ~11 sentences of identical weight in one block.
  - **Mobile is an afterthought.** Three KPI cards in a two-column grid leave an
    orphan, the header card consumes the first screen, and Top 5 is a sideways
    carousel.
  - **Motion is everywhere and unconsidered** - ~660 elements carry transitions.

  **Direction, not a spec** - you are the designer; argue for what you change:

  1. **A real design system first, in the generator, once.** One neutral scale,
     **one** accent, and colour reserved for *meaning* (better/worse, trap flag,
     stale data) rather than decoration. A deliberate type scale (body 14-15px,
     tabular numerals for every figure, at most two families, each with a job),
     a spacing scale, hairline borders, one radius and one elevation system.
     Tokens as CSS variables so every later change is cheap.
  2. **Then the surface people live in: the rankings table.** Sticky header,
     comfortable row height, proper hover / selected / keyboard states, scores
     shown with restrained visual encoding rather than bare digits, designed
     filter controls, **no nested scroll box**, and rendering that does not put
     502 rows' worth of work in front of the first paint.
  3. **Then Top 5 / KPIs / My Holdings, then the drilldown** (give the summary a
     headline and a hierarchy; a side panel or a well-built sheet, not a dimmed
     wall of text), **then mobile as a first-class layout**, then a polish pass.
  4. **Feel is measurable.** Interactions respond in well under 100ms, motion is
     short and ease-out and honours `prefers-reduced-motion`, scrolling is
     smooth, nothing shifts under the cursor. Record DOM node count and a
     scroll/click responsiveness number before and after.
  5. **Look at it every session.** Open the live page in the browser pane at
     desktop *and* 375px, before and after each change, and say in the log what
     you saw. A design change judged only from the CSS is how this got here.
     References worth studying as documented practice, not copying: Linear,
     Stripe Dashboard, Vercel, Mercury, Apple's financial surfaces.

  **Rotation, so the week still works:** Monday's research day is a design note -
  what premium financial UI actually does and why (type, colour, density, data
  tables) - with sources. Wednesday's synthesis checks that the new look still
  *explains* the eight categories and the sector-relative percentiles correctly.
  Thursday builds. Tuesday and Friday are the product and teach days anyway.

  **Constraints that do not move:**
  - **No number, score, rank or sentence changes meaning.** This is presentation.
    Diff the rebuilt payload against the live one and say it is identical.
  - **Decision support, not advice** - nothing that reads as a recommendation,
    and `BANNED_TERMS` stays enforced. Defensibility features stay (rule 7).
  - **15 test modules pin dashboard markup, ids and JS function names**
    (`test_dashboard_surfaces`, `test_holdings_panel`, `test_stock_summary`,
    `test_dashboard_js` with its `node --check`, and more). Prefer CSS and layout
    changes. If a pinned hook has to move, update its test in the same commit and
    say why - never delete an assertion to get green.
  - **Stay a single static page built by `generate_dashboard.py`** - no
    framework migration, no build step, no new runtime dependency. Edit the
    generator, never the generated files (rule 10).
  - **Keep payload weight flat** (it is ~1.2 MB gzipped; measure after gzip) and
    keep working offline from the file once loaded. If you load webfonts, choose
    them deliberately, subset them, and make the fallback stack look right.
  - Update `plan/dashboard-inventory.md` in the same session (rule 9).

  **Progress (update this line each session):**
  - **2026-10-06 - stage 1 shipped:** design-system tokens in the generator, with the
    written argument in `plan/dashboard-design-system.md` - one neutral ramp and one
    accent, Inter with tabular figures, 14px base, rainbow/glow/entrance-animation
    removed, `color-scheme: dark`. Payload byte-identical. **Next: stage D2, the
    rankings table** (nested scroll box, 502-row DOM, native selects, score
    encoding) - after calculation-transparency T0a/T0b. Baseline to beat: 9,928 DOM
    nodes (8,050 of them in the table), 662 transitioned elements.
  - **2026-10-06 (evening) - full plan written:** every surface audited at 1440 and
    375px and listed with what is wrong and the target; stages D2-D8; budgets for DOM
    nodes, click-to-paint, LCP, CLS and contrast. One finding to act on early: the
    public **Refresh Data button is dead for every visitor** (it connects to
    `localhost:7720`).
  - **2026-10-07 (owner-run session) - a first version of D1 through D7 is built and
    shipped, verified in a real browser at 1440 and 375px.** Measured: DOM nodes **9,928 ->
    2,779**, transitioned elements **662 -> 99**, row-click to paint **70 ms**, sort to paint
    **21 ms**, layout shift **0.001**, payload gzipped flat. `tests/test_dashboard_browser.py`
    (25 tests) holds those budgets. **The deep pass is the work listed per stage in
    `plan/dashboard-redesign-master.md` "Status, 2026-10-07 evening"** - in this order: (1) the
    lower drilldown blocks (Rank History, Price Targets, Company Snapshot, Sector Peers) were
    re-chromed, **not redesigned**, and Peers still colours cells red/green against the stock;
    (2) **look at My Holdings populated** at both widths - never re-inspected; (3) the
    sector matrix has no phone treatment; (4) one shared chart module and alt text; (5) one
    "no data" / "not applicable" vocabulary and a formatting module; (6) D8: a full keyboard
    pass, a real focus trap in the sheet, contrast on **every pair in use**, LCP, 320 and 414px,
    and a side-by-side against Linear / Stripe / Vercel / Mercury. **Be critical:** a first
    version built in one sitting is not "perfect" and the owner asked for perfect - find what
    is still not premium and fix it, and say what you saw in the log.
  - **2026-10-07 (late, owner-run pass 2) - owner, verbatim: *"keep improving the
    UI/UX/Frontend please, it looks alot better now! But do as much as you can right now ...
    and for the fine tunups give that work to the nightly sessions to do and test. Be
    creative!"*** Shipped, presentation only (payload byte-identical): a **search palette**
    (Ctrl/Cmd+K, any stock or section from anywhere); **stock links** (`#stock=TICKER`
    opens it; the back gesture closes the sheet); **J / K stepping** through the table's
    current filter and sort; **Compare** (up to four, side by side, with the composite gap
    taken apart into category points - registered as claim `compare.composite_gap`);
    **Add to Holdings** from any drilldown; **Download as CSV** of a stock's whole workings;
    the drilldown **reordered to match its own jump links** (they skipped four sections);
    **Peers lost its green/red verdicts** (it judged "better" on rules the screener does
    not use, e.g. dividend yield) and gained a peer median; trap rates as HTML bars (the
    canvas clipped sector names); sector matrix and trap bars **filter the rankings** on
    click; section previews on collapsed headers; a dismissible first-visit guide;
    shortcuts sheet (`?`); price targets, snapshot and populated Holdings de-boxed; phone
    filter bar, score grid and contribution rows fixed (two lost the cascade). 18 new tests
    in `tests/test_dashboard_navigation.py`; 3 payload tests for the gap claim in
    `test_calculation_reproducibility.py` (in the data loop's publish gate).
    **The nightly fine-tuning list is now `plan/dashboard-redesign-master.md` "Status,
    pass 2"** - it supersedes the six items above where they overlap. Test what shipped
    tonight first (palette, links, J/K, compare, CSV) on the live site at 1440 and 375px.
  - **Commit after every stage** - the 2026-10-06 session was cut off by a usage
    limit with nothing committed (see `NIGHTLY_LOG.md` 2026-10-06).

  **The test:** the owner opens it and it *feels* like a product someone paid for -
  calm, confident, fast, and obvious where to look. If you would be
  embarrassed to screenshot it next to Linear or Stripe, it is not done.

  </details> The session moves them here with the date and a
pointer to what it did, so this file doubles as a record of what you asked for
and what actually happened.

- **2026-08-26 — Remove the model portfolio.** Removed from the dashboard: the
  Model Portfolio section, its payload key, the sector-allocation chart, and
  the S&P sector-weight table that only that chart used. Top 5 now reads the
  ranking directly and shows the same five names. The `portfolio_constructor`
  engine and its Excel sheet were **kept** — see `METHODOLOGY_CHANGELOG.md`
  2026-08-26 (evening) for why, and say the word if you want those gone too.

- **2026-08-26 — Add "about" sections to the stock drilldown.** Each stock's
  detail view now opens with a plain-English description of what the company
  does, plus its specific industry. Sourced from the same Yahoo Finance
  response the screener already downloads, so it costs no extra requests.
  Descriptive only: never scored, never ranked.

---

## Notes on what this file is for

Good items are about **what the tool should do for you** — a surface that
doesn't help, a question you can't answer, something you find yourself checking
elsewhere. Those are things only you can know.

You do not need to file methodology work here. Deciding what a factor is worth,
which metrics overlap, and how the eight categories fit together is what the
research rotation is for, and it is driven by published research and
professional practice rather than by requests. If you *want* a specific factor
researched, though, say so — that is a legitimate item.

- **2026-08-26 — Layout: Top 5 first, two sections collapsed.** "What Changed"
  moved below "Top 5 Stocks"; both it and "Factor Analytics" now start
  collapsed, so the landing view is the Top 5 plus the full table and
  everything else is one click away.

- **2026-08-26 — Full fresh run to load the descriptions.** Ran with a forced
  refetch; 501 of 502 stocks now carry a real business description on the live
  site.

- **2026-09-01 — General smoothness/reliability pass.** Audited scheduled
  tasks, repo hygiene, and stale documentation claims. Fixed a permanent false
  "High severity" alarm in the data-quality log (bank-only metrics scored
  against the wrong population), closed a synthetic-data-fabrication gap in
  `factor_engine.py`'s own entry point, and made stray git branches from
  interrupted runs self-clean instead of silently accumulating.
