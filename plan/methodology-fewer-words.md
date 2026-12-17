# The Methodology in fewer words

**Opened 2026-12-10 (owner-run).** Item 5 of the owner's "Fewer words" queue (`OWNER_FOCUS.md`,
2026-12-09: *"there is just way too many words everywhere. everything needs to be consise and to the
point."*). The Methodology is the largest count a reader meets on the site by a factor of three.

**Nothing in this plan changes how a stock is scored.** It changes how the page that explains the
scoring is laid out and worded. No phase needs a `METHODOLOGY_CHANGELOG.md` entry.

## What was measured (2026-12-10)

Re-measure before trusting any of it: `python research/measurements/2026-12-10-methodology-words.py`
(the document), and open the dialog in a browser for the on-screen figures.

| | 1440px | 375px |
|---|---|---|
| Words on screen when the Methodology opens | **15,947** | 901 |
| Height of the dialog's column | **39,653px** | 4,809px |

- A phone already folds every section but the Overview under its heading (2026-11-22). **A wide
  screen folds nothing** - it shows all 18 sections in one column beside a contents rail.
- **42 paragraphs are longer than 100 words and hold 7,340 words** - over half the prose (13,641
  words outside tables). The longest are 376, 303, 292, 276 and 273 words. Almost every one starts
  with a bold lead that already says what is inside: "How bank P/B is computed.", "Among large
  companies.", "Why the weight stays at 13%."
- **At least 47% of the words (7,477) are held in place by a test or a registered claim**; at most
  8,294 are free. The script's test is "five consecutive words also appear in a test, `claims.py` or
  the publish gate", so the pinned figure is a floor: a sentence it calls free still has to be read
  with the tests before it is cut. Of the long paragraphs' words, 62% are pinned.
- 1,672 words sit in sentences that carry a date - the history of a decision ("Reviewed on
  2026-10-13, when a proposal..."). 1,137 of them are pinned.
- Sentences are not repeated (51 eight-word runs appear in two sections). What repeats is ideas: the
  two kinds of earnings per share are explained under Defensibility and again as Limitation 2;
  coverage under Step 4 and again under Data quality safeguards.

Where the words are, largest first:

| Section | Words | Free at most |
|---|---|---|
| The 8 factor categories (Quality 1,101; Growth 804; Investment 795; Valuation 663; Momentum 652; Revisions 563; Risk 514; Size 430) | 5,733 | 2,758 |
| How the score is calculated | 1,616 | 858 |
| Limitations | 1,187 | 546 |
| Data quality safeguards | 1,058 | 438 |
| Defensibility and transparency | 1,000 | 429 |
| Bank-specific scoring | 963 | 381 |
| Design decisions (one table) | 944 | 558 |
| Overview | 863 | 454 |
| Words this page uses | 662 | 525 |
| Five sections about the Excel file and the command line (Outputs, Portfolio construction, Factor-exposure diagnostics, Reproducibility, Running it yourself) | 823 | 677 |
| The rest (traps, Piotroski, Data sources) | 903 | 669 |

## What that says about how to do it

Half the words cannot simply be deleted, and the half that can is spread thin. So the order is the
one that worked on Market backdrop, Before you decide, the tested page and the lab: **put the words
behind headings first, then cut what is free, and edit a pinned sentence only by reading it with its
test.** Phases 1 and 2 change no text at all and take most of the words off the screen; phase 3 is
the slower work of actually removing them.

## Phase 1 - the dialog folds at every width. One session, no text changes.

A wide screen gets what a phone has: the Overview open, every other section a heading that opens.

- `generate_dashboard`'s phone accordion (`h2.m-acc`, `.m-folded`) runs at every width. The contents
  rail stays on wide screens and opens the section it names; an in-text link opens its target, as it
  does on a phone now.
- **"The 8 factor categories" opens to eight headings, not 5,700 words**: each category (`h3`) is
  its own heading that opens. This is new on a phone too.
- Print shows everything. Ctrl+F: say plainly in the log that a folded section is not found by the
  browser's own search unless "Open all" is used - so add an **Open all / Close all** control beside
  the contents, as the workings have.
- Limitations stays folded, as on a phone today: the Overview's "What it cannot do" and its line on
  testing are on screen without a tap and point to it. *If the owner would rather Limitations stand
  open on a wide screen, that is one line.*

**Aim:** words on open at 1440px 15,947 -> about 900; height 39,653px -> under 5,000px.
**Tests:** 9 modules open the Methodology in a browser (`tests/test_page_round_two.py` has 14 uses).
Each wide-screen test that reads a section's text has to open it first - the change made to the lab's
table test on 2026-12-10. Add a wide-screen budget to `tests/test_fewer_words.py`.

## Phase 2 - inside a section, a long paragraph opens from its own lead. One session, no text changes.

After phase 1 an opened category is still 430 to 1,100 words. Most of that is two or three long
paragraphs under the table.

- A paragraph that starts with a bold lead and is longer than 100 words shows the lead as a heading
  that opens - the treatment "What the research says" has elsewhere. What stays on screen in a
  category: the question it answers, the table, the Rationale.
- Three kinds get folded: **evidence** ("Among large companies", "What the research says"),
  **how an exception is computed** ("How bank P/B is computed", "A quarter the source never
  published", "One company, one line") and **why a decision stands** ("Why the weight stays at 13%",
  "Why not Sharpe and Sortino?", "Why it is its own category").
- **A caveat is never folded.** Size's "Known weakness", Revisions' "Note on the limits of this
  data", every item under Limitations and the Overview stay whole, whatever their length.
- **"Among large companies" keeps its first sentence on screen.** Those paragraphs are where the
  page says a textbook premium is mostly a small-company result. With the Rationale above them
  citing the textbook, folding the whole paragraph would leave the claim on screen and its qualifier
  behind a tap. The verdict stays; the figures behind it open. (The lab's tables keep their first
  sentence for the same reason.)
- So the rule is two named lists in the generator, not a word count alone: leads that fold and leads
  that are kept. **A test fails when a paragraph over 100 words is on neither list**, so the next
  long paragraph someone writes has to be classified.

**Aim, words on screen in an opened section:** Quality 1,101 -> about 440; Growth 804 -> 250;
Investment 795 -> 130; Valuation 663 -> 340; Momentum 652 -> 240; Risk 514 -> 110; Defensibility
1,000 -> 130; How the score is calculated 1,616 -> 870.

## Phase 3 - cut what is free. Four sessions, two or three sections each.

This is where words are removed, and where the aim has to be modest: **about 2,000 to 2,500 words,
taking the document from 16,345 to roughly 14,000.** "Why it ranks here" aimed for half and got 28%
for the same reason - what is left after the free prose goes is figures and qualifiers with tests of
their own.

In this order, most free words first:

1. **How the score is calculated** (858 free) and **Data quality safeguards** (438): the six steps
   say what happens; the story of how a step used to work goes.
2. **Words this page uses** (525 free): one line a term. The 116-word abbreviations entry becomes a
   two-column list.
3. **The eight categories' Rationale paragraphs and tables** (about 2,750 free across eight): one
   category a time, the Rationale to three sentences.
4. **Design decisions** (558 free), **Defensibility** (429), **Bank-specific scoring** (381), and the
   ideas said twice - the second telling becomes a link to the first.
5. **The five sections about the Excel file and the command line** (823 words, 677 free): they
   describe a tool the reader of this page is not using. Put them under one closing heading, "If you
   run the code", and trim them there. Not deleted: rule 7's features (weight sensitivity, factor
   correlation, provenance) are described in them.

For each: count the section's words before and after, write both in the log, and set the section's
budget in `tests/test_overview_reading_order.py` - the module the 02:00 publish gate runs, which is
where a check on this document has to live (gate 1 refused one in `test_fewer_words.py` on
2026-12-10). Edit `build_screener_overview()` in `run_screener.py`, never the `.md`.

**Limitations is edited by reading, not by count.** It is the page's caveat section; 641 of its
1,187 words are pinned. Its 217-word "Fetch reliability, measured" block is a measurement record and
may fold under phase 2; the numbered limits themselves stay whole.

## Phase 4 - the history of decisions. Not started until the owner chooses.

1,672 words tell when and why something changed. A methodology says what the screener does; a
changelog says how it got there. But **`METHODOLOGY_CHANGELOG.md` is not linked from the page** - the
Methodology names it seven times and a reader cannot open it. So moving the history there today
would hide it, and phase 2 folds it instead.

The choice, which is the owner's: **(a)** leave it folded on the page (what phases 2 and 3 do, and
the default); or **(b)** publish the changelog as a page of its own, link it, and cut each dated
passage to one sentence and a link. (b) takes about 1,100 more words off but rewrites or re-points a
dozen registered claims, one at a time, each with its test - two or three sessions.

## What no phase may do

- Shorten a caveat until it stops saying the thing: Limitations, "Known weakness", the trap-flag
  definition, "It has not been shown to predict returns", the lines on large companies.
- Edit a registered claim (`claims.py`, 36 `overview.*` entries) without reading its test, or bring
  back anything in `claims.FORBIDDEN`.
- Quote an all-stock premium for Momentum or Growth, or the words `tests/test_large_company_evidence.py`
  keeps out.
- Fold the Overview, or remove a section rather than fold it.
- Hand-edit `SCREENER_OVERVIEW.md`, `index.html` or `dashboard.html`.

## Progress

- 2026-12-10: measured and planned. The opening summary was already trimmed that evening (576 -> 533
  words). Nothing else built.
- **2026-12-10 (owner-run, late night): phase 1 BUILT.** Words on screen when the Methodology opens
  at 1440px **15,947 -> 950**, the column 39,653px -> 3,463px. A phone is as it was (901 -> 904 words,
  4,809px -> 4,871px: the "Open all sections" row). "The 8 factor categories" opens to its two lead
  paragraphs and eight headings (260 words) where it was 5,733; an opened Quality is 1,100.
  `generate_dashboard`: `foldMethodology` (was `phoneFoldMethodology`), `methSetSub`, `methAll`,
  `h3.m-acc3`, `.m-folded3`, `.method-all`; the fold's CSS sits with the Methodology's own, outside
  the phone stylesheet. No text changed; payload byte-identical.
  `tests/test_phone_pass.py::test_the_methodology_opens_to_its_headings_at_every_width` (both
  widths), `tests/test_fewer_words.py`.
  **Left for phase 2, seen while looking:** "Rerun the research" (193 words of links) sits between
  the categories' heading and the eight category headings; it is the first long paragraph to fold.
  **Not done from the phase 1 list:** nothing. Limitations is folded on a wide screen, as on a phone.
- **2026-12-10 (owner-run, near midnight): phase 2 BUILT.** 21 long paragraphs open from their bold
  leads, 4,137 words behind them; six keep their first sentence on screen. Words on screen in an
  opened part, at both widths:

  | | before | after | the plan's aim |
  |---|---|---|---|
  | "The 8 factor categories", before a category is opened | 260 | 70 | - |
  | Quality | 1,101 | 530 | 440 |
  | Growth | 804 | 253 | 250 |
  | Investment | 795 | 165 | 130 |
  | Valuation | 663 | 314 | 340 |
  | Momentum | 652 | 447 | 240 |
  | Risk | 514 | 222 | 110 |
  | Defensibility and transparency | 1,000 | 29 and six headings | 130 |
  | How the score is calculated | 1,616 | 1,033 | 870 |
  | Data quality safeguards | 1,042 | 668 | - |
  | Bank-specific scoring | 970 | 761 | - |

  The Methodology as it opens is unchanged (950 words at 1440px, 904 at 375px). No text changed.
  **Where it parts from the plan, and why:**
  - Momentum's "Among large companies, and lately." stays whole (185 words). Its first sentence is
    the favourable figure (7.5% a year) and what qualifies it follows, so keeping one sentence would
    have left the claim on screen and the caveat behind a tap - the thing this phase forbids.
  - The Rationale stays, as the plan says, which is why Risk and Quality sit above their aims.
  - Eight long paragraphs have no bold lead to open from (three in How the score, Bank-specific and
    Revisions among them). They are named in `METHOD_KEEP` and left whole: giving one a lead is
    writing, which is phase 3.
  - Defensibility reaches its aim because its six sub-headings open like the categories
    (`METHOD_SUBHEADS`); its paragraphs have no leads of their own.
  `generate_dashboard`: `METHOD_FOLD`, `METHOD_KEEP`, `METHOD_WHOLE`, `METHOD_SUBHEADS`,
  `methFoldPara`, `methSetPara`. `tests/test_overview_reading_order.py` (+4, in the publish gate),
  `tests/test_phone_pass.py::test_inside_a_section_a_long_paragraph_opens_from_its_bold_lead`.
  **For phase 3:** when a cut takes a folded paragraph under about 80 words, take it off
  `METHOD_FOLD` (the browser test asks that a fold hides at least 80).
- **2026-12-12 (weekend 06:00): phase 3, step 1 BUILT** - How the score is calculated and Data
  quality safeguards. In the document: **1,665 -> 1,453** and **1,062 -> 999** words. On screen when
  the section is opened (both widths): **1,033 -> 840** and **668 -> 606**. Cut: the stories of how a
  step used to work (clipping kept as one sentence with its Nvidia figure; the k / n percentile; the
  flat-50 fallback; the 2026-09-25 fallback bug; the 18-metric badge), Step 1's EV sentence (Data
  quality's bullet says it in full), the LTM/MRQ definition said twice, the "Structured pipeline
  logging" bullet (a developer's log, not a safeguard a reader meets). No registered claim edited, no
  caveat touched. Budgets: `tests/test_overview_reading_order.py::METHOD_SECTION_BUDGETS`.
  **Found doing it:** the cut "(< 8 quarters)" had made the claims sweep (`tests/test_claims_register.py`,
  `computed_sentences`) read 11,100 characters of the page as one HTML tag, so the value-trap
  thresholds and the liquidity filter had never been swept. The markdown sweep now ends a tag at its
  line and drops table rows before splitting; both sentences have verdicts, the liquidity bar a new
  check (`test_the_liquidity_filter_on_the_page_is_the_one_the_workbook_portfolio_applies`).
  **Next: phase 3, step 2** - Words this page uses.
- **2026-12-12 (13:00): phase 3, step 2 BUILT** - Words this page uses, one line a term. In the
  document **667 -> 572** words (`_h2_block(...).split()`; 662 -> 572 by the measurement script). On
  screen when opened (both widths) **644 -> 549**; the opened section **1,390 -> 1,267px** at 1440px
  and **2,610 -> 2,242px** at 375px, no sideways scroll. The abbreviations entry 116 -> 98 words.
  **Where it parts from the plan:** the "two-column list" for the abbreviations was built as a table
  and measured - prose words fell further (to 573) but the section grew to 1,769px at 1440px and the
  table alone was 839px at 375px. A longer page on a phone is what the owner's 2026-11-22 direction
  counts against, so it is one line with each abbreviation in bold instead
  (`test_every_abbreviation_the_page_uses_is_spelled_out_in_bold`); under 100 words, so its
  `METHOD_KEEP` entry went. No registered claim edited (`overview.glossary`'s figures and its
  `*sector-relative*` and "information coefficient (IC)" phrases kept). Budget 585.
  **Next: phase 3, step 3** - the eight categories' Rationale paragraphs and tables, one category a
  session, largest first (Quality, 1,101 words in the 2026-12-10 count - re-measure).
- **2026-12-13 (weekend 06:00): phase 3, step 3, the first category - Quality.** In the document
  **1,101 -> 1,051** words; on screen when opened (both widths) **530 -> 450**; the opened category
  **1,562 -> 1,401px** at 1440px and **4,040 -> 3,591px** at 375px, no sideways scroll. Cut: the
  Rationale to three sentences (its restatement of ROIC's excess-cash rule is the table row's, and
  the row is what `test_methodology_claims_audit` reads); the bank ROE/ROA paragraph's history said
  once, its claims kept (no fallback to the source's ratios or to an ending balance, the same ROE as
  Sustainable Growth, 37 of 37, the honest asymmetry); three table rows lost "Key bank efficiency
  metric", "Solvency measure" and Debt/Equity's superseded name, and ROIC's tax rule is one clause.
  **"What Quality is for, among large companies" was not touched** - it is the large-company evidence
  the 2026-12-07 note settled, and the plan forbids shortening it. So the cut is small: of Quality's
  415 free words most are in table cells that say how a number is computed. Budget 1,065:
  `tests/test_overview_reading_order.py::METHOD_CATEGORY_BUDGETS` (new, keyed "2. Quality").
  **Next: phase 3, step 3 continued** - Growth (804; its "Why the weight stays at 13%" is the longest
  paragraph on the page at 376 words, 240 pinned - re-measure), then Investment, Valuation, Momentum,
  Revisions, Risk, Size.
- **2026-12-13 (13:00): phase 3, step 3, Growth.** In the document **832 -> 691** words (re-measured:
  the 804 above was the measurement script's count; `_category_block(...).split()` gives 832). On
  screen when opened (both widths) **253 -> 214**; the opened category **738 -> 693px** at 1440px and
  **1,883 -> 1,601px** at 375px, no sideways scroll. Cut: the Rationale 91 -> 72; "What the research
  says" 202 -> 178; "Why the weight stays" 376 -> 298 (the rhetorical "reading it over the whole
  published record..." and "four days old" go; every figure, path and phrase `tests/test_growth_category.py`
  holds stays, and "not the market drifting" keeps the attribution the 2026-11-03 review corrected);
  the forward-EPS table cell loses its pre-2026-10-09 history, which the changelog carries. Both long
  paragraphs stay above 100 words, so they stay on `METHOD_FOLD`. Budget 700.
- **2026-12-13 (owner-run, evening): phase 3, step 3, the other six categories - step 3 is done.**
  Words in the document, then on screen when opened, then the opened category's height at 375px:

  | Category | document | on screen | height at 375px |
  |---|---|---|---|
  | Valuation | 704 -> 677 | 314 -> 287 | 2,536 -> 2,366px |
  | Momentum | 676 -> 650 | 447 -> 421 | 2,397 -> 2,175px |
  | Risk | 538 -> 512 | 222 -> 196 | 1,448 -> 1,350px |
  | Analyst Revisions | 594 -> 552 | 551 -> 518 | 2,991 -> 2,851px |
  | Size | 446 -> 439 | 310 -> 303 | 1,478 -> 1,453px |
  | Investment | 811 -> 776 | 165 -> 140 | 1,034 -> 961px |

  Whole document 15,723 -> 15,560. What went: glosses in table cells that repeat the column ("A
  capital-structure-neutral price tag", "Contrarian signal"), the Rationales' second tellings, and
  sentences about the page itself ("and the page should say so as plainly as the Size section does").
  What stayed is nearly everything else, because it is pinned: Investment's 811 words are held almost
  word for word by `tests/test_investment_standalone.py`, and the large-company paragraphs by
  `tests/test_large_company_evidence.py`. **Step 3 as a whole came to 354 words (Quality 50, Growth
  141, these six 163) against this plan's estimate of about 2,750 free** - the estimate counted a
  sentence as free when no test quoted it whole; most are quoted in part. The 14,000-word aim is not
  reachable by steps 4 and 5 alone; what a reader meets on opening a category is the number that
  moved (phases 1 and 2), and that is the one to keep reading.
  Two kept first sentences were reworded, so their `METHOD_FOLD` markers moved with them (Investment's
  "Among large companies.", Size's "So how strong is the tilt?"). Budgets for all eight categories are
  in `METHOD_CATEGORY_BUDGETS`.
  **Found by looking:** Analyst Surprise's table cell had stopped at "max(" since the page's first
  commit - the bars of `|Estimated|` were read as two more columns. It now says "the larger of the
  estimate's absolute value and $0.10", and `test_no_table_row_is_cut_short_by_a_stray_bar` holds every
  row to its header's cell count. (`max(abs(Estimated),` as one token pushed the table 6px past the
  column at 375px; the phone test now asserts the opened Methodology never scrolls sideways.)
  **Next: phase 3, step 4** - Design decisions, Defensibility, Bank-specific scoring, and the ideas
  said twice. Run `pins`-style greps first: count as free only a sentence no test quotes any part of.
- **2026-12-17 (06:00): phase 3, step 4 - DONE.** Pins measured first
  (`research/measurements/2026-12-17-step4-pins.py`: free at most Bank 381, Defensibility 451, Design
  decisions 542), then every candidate phrase grepped in the tests. Words in the document (the test's
  `_h2_block` count): **Bank-specific scoring 991 -> 924, Defensibility and transparency 1,026 -> 919,
  Design decisions 1,020 -> 922**; whole document 15,560 -> 15,288. On screen opened
  (`research/measurements/2026-12-17-step4-on-screen.py`): Bank 761 -> 694 words, 1,883 -> 1,761px at
  1440 and 3,409 -> 3,115px at 375; Design decisions 943 -> 845 words, 2,280 -> 2,176px and 5,408 ->
  4,784px; Defensibility opens to its sub-headings (29 -> 16 words; METHOD_SUBHEADS). No sideways
  scroll at either width. What went: two dated histories the changelog carries (the bank rule before
  2026-10-09; the EPS flag's test before 2026-11-19, with its SanDisk/Cincinnati figures), sentences
  praising the page ("a key requirement for any defensible quantitative process"), and "Why" cells
  that retold Step 2, Step 3 or Bank-specific scoring - each now names the section. The bank P/B-ROE
  subsection, every registered claim and Limitation 2 untouched. Budgets in `METHOD_SECTION_BUDGETS`.
  **Found by reading, fixed:** the Valuation + Quality row said they were "the two most robust factors
  in academic literature" and Momentum "powerful but noisier", against the page's own large-company
  sections; it now points to them (`tests/test_large_company_evidence.py`).
  **The ideas said twice:** EPS basis now tells its fallback once, as a pointer to Limitation 2;
  coverage under Step 4 and Data quality safeguards was not re-examined (step 1 already cut it).
  **Next: phase 3, step 5** - the five sections about the Excel file and the command line under one
  closing heading, "If you run the code" (rule 7's features are described there: fold, never drop).
- **2026-12-17 (13:00): phase 3, step 5 - DONE.** Pins measured first
  (`research/measurements/2026-12-17-step5-pins.py`: 917 words in the five sections, 175 pinned).
  Portfolio construction, Outputs, Factor-exposure diagnostics, Reproducibility and Running it
  yourself are one closing section, **"If you run the code"**, whose five sub-headings open
  (`METHOD_SUBHEADS`): words in the document **917 -> 639**; whole document 15,288 -> 15,010. On screen
  (`research/measurements/2026-12-17-step5-on-screen.py`, committed page vs rebuilt): the section opens
  to 34 words and five headings; everything opened, **872 -> 614 words, 3,089 -> 1,933px at 1440 and
  4,916 -> 3,187px at 375**; no sideways scroll. What went: what Defensibility already says about the
  Weight Sensitivity, Factor Correlation and DataValidation sheets (each now points to it), run
  artifacts said twice (Outputs and Reproducibility), the workbook's sheet count said twice, and the
  regression's code block. **Fixed on the way:** the factor-exposure alpha was "genuine stock selection
  skill" - an overclaim on a page whose framing is no return claim (0.15); it is now "the return those
  six do not explain". Every pinned sentence kept word for word (the workbook claim, the correlation
  claim, the liquidity bar); rule 7's features stay described in Defensibility, unchanged. Budget in
  `METHOD_SECTION_BUDGETS` (650).
  **Phase 3 is done** (five steps). The document is 15,010 words against the plan's ~14,000 aim, for
  the reason step 3 recorded: what is left is pinned. **Next: nothing in phase 3; phase 4 waits on
  the owner's choice** (the history of decisions: leave it folded, or publish the changelog as a page).
