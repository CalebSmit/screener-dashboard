> **v5 background copy.** Research input for the v5 spec, copied into `research/` as background only; where it and the spec files differ, the spec files win. Paths such as `/tmp/v4/build/` and `/tmp/v5/` refer to the research workspace; in this folder, v4's files are the spec files beside `research/`, and `/tmp/v5/mockup.html` is `VIEW-MOCKUP.html`.

# Second-opinion view: design for phone (375 px) and desktop

Written 2026-12-17. Research and design only; nothing in the repo or in `/tmp/v4/build/` was changed.
It builds on BUILD-SPEC.md section 13 (the view), 3.7 (the payload), 9 (combine), 10 (flags, news,
insider, results due) and TRIAL-READS.md. Where this file adds a field, a label or a block, it says
what it adds and which spec section it amends. Anything not mentioned here stays as the spec says.

Companion file: `/tmp/v5/mockup.html` (static, self-contained, built from the hand-trial reads of
APA, EXPE, EG, MU, DXCM and ED in `/tmp/v4/trials/`).

---

## Part 1. Research findings

### 1.1 How products show an opinion next to a model or quant score

| Product | What it does | What we take | Source (opened) |
|---|---|---|---|
| Morningstar, analyst vs quantitative ratings | Machine ratings carry a superscript **Q**; quant-rated stocks "won't feature analyst reports"; quant data points are "updated daily as new data flows into the model". | Mark every machine-written element with one fixed label ("AI read") and never mix it into the published row. | https://www.morningstar.com/stocks/introducing-morningstars-quantitative-equity-ratings |
| Morningstar, Uncertainty Rating | Five levels (Low to Extreme); "the higher the Uncertainty Rating, the greater the margin of safety we demand". Uncertainty changes how big a signal must be before the star rating moves. | Our agreement factor `a` already shrinks a move when the two judge runs differ. Show that on the page (the "How the shift is worked out" receipt) so the reader sees uncertainty acting on the result, not just a caveat. | https://morningstar.co.uk/uk/news/227180/what-is-the-morningstar-uncertainty-rating.aspx ; https://www.morningstar.com/investing-terms/fair-value-uncertainty |
| Morningstar, change notes | A change in view is stated with old and new values in the opening lines ("to 'Wide' from 'Narrow'", "to $150 per share from $130"). | "What changed since the last read" states old and new per part, first line. | https://morningstar.co.uk/uk/news/231153/weve-upgraded-apples-fair-value-estimate-and-economic-moat.aspx |
| Seeking Alpha | A "Ratings Summary" shows Quant, SA Analyst and Sell-Side ratings side by side; the help pages say nothing about explaining disagreement between them and show no track record on the page ("a useful input, not a guarantee"). | Side by side is not enough: say **where** quant and the read lean differently and why the constructs differ. | https://help.seekingalpha.com/premium/how-to-assess-any-stock-using-premium-features-on-symbol-summary-pages ; https://help.seekingalpha.com/how-accurate-are-seeking-alpha-quant-ratings ; https://help.seekingalpha.com/what-exclusive-stock-ratings-does-seeking-alpha-offer |
| Simply Wall St | Snowflake: five areas, six pass/fail checks each, shape and red-to-green colour; "not a buy or sell signal". A company page lists **Rewards** but only "**Risks (failing only)**", and shows "Data as of" dates. | Keep the colour-free dot strip (the repo forbids red/green scoring). Keep the two sides symmetric (their lists are not). Copy the "data as of" habit: every card says which filings, filed when. | https://support.simplywall.st/hc/en-us/articles/360001740916-How-does-the-Snowflake-work ; https://simplywall.st/NasdaqCM:EXAS/ |
| Bloomberg earnings-call summaries | Each summary point can be clicked "to easily jump to the corresponding excerpts in the call transcript". | Each quote links to its filing; add a **text fragment** so the browser scrolls to and highlights the quoted words on sec.gov (1.4). | https://www.bloomberg.com/company/press/bloomberg-launches-ai-powered-earnings-call-summaries |
| AlphaSense Smart Summaries | "Clickable citation links that bring you to the exact places within the document". | Same as above. | https://www.alpha-sense.com/blog/product/smart-summaries-earnings-analysis/ |
| Koyfin transcript summaries | Sectioned by event type; the only stated limit is "Summaries only summarize data and context from the transcripts". No per-point citation described. | State the boundary of what was read ("it saw no prices or quant scores"; "Filings read"), which the spec already does. | https://www.koyfin.com/help/release-notes/v3-69-transcript-summaries |
| WSJ "Key Points" / Yahoo / Bloomberg "Takeaways" | WSJ labels its AI bullets with a "What's this?" button: "An artificial-intelligence tool created this summary ... checked by an editor." Yahoo's are opt-in. Bloomberg: "not a substitute for the depth ... our reporters provide". | One short disclosure line that never folds, plus a "How this read was made" fold for detail (1.2 says why short-plus-optional). Opt-in matches the spec's button. | https://niemanlab.org/2025/06/lets-get-to-the-point-three-newsrooms-on-generating-ai-summaries-for-news |
| Perplexity Finance | Linked citations inline; a competitor's review says it is "broad but shallow on deep fundamentals" and advises clicking through. | Nothing new; confirms citations are table stakes. (Secondary source, written by a competitor.) | https://walnutinvest.com/resources/perplexity-finance-for-investing |
| Fiscal.ai (FinChat) | Searched; no first-party page describing citation display was opened. **Not verified.** | — | — |

### 1.2 Research on trust in AI explanations

1. **Explanations raise acceptance whether or not the AI is right.** Bansal et al. (CHI 2021): explanations "increased the chance that humans will accept the AI's recommendation, regardless of its correctness". So more explanation is not automatically better. Every block below must also show where the read is weak (contested parts, what it could not check, how firm it is), not only why it is right. https://arxiv.org/abs/2006.14779
2. **Citations raise trust even when they are random; checking them lowers it.** Ding et al. (AAAI 2025): "a significant increase in trust when citations were present ... even when the citations were random", and "a significant decrease in trust when participants checked the citations". Our quotes are code-verified, which is the honest version of a citation, and the spec's fixed line "A quote shows the text is in the filing. It doesn't prove the point." is the right counterweight. Also show "partly supported" where the support check said so. https://arxiv.org/pdf/2501.01303
3. **Cognitive forcing reduces over-reliance, and people like it less.** Buçinca et al. (CSCW 2021): forcing functions "significantly reduced overreliance", but the most effective designs got "the least favorable subjective ratings". Mild version for us: in each card, show the evidence (both cases, the five parts) **before** the arithmetic that turns it into a shift. https://arxiv.org/abs/2102.09692v1
4. **Confidence information helps calibrate trust; it is not sufficient.** Zhang, Liao & Bellamy (FAT* 2020): "confidence score can help calibrate people's trust", but "trust calibration alone is not sufficient". https://arxiv.org/abs/2001.02114v1
5. **Stated uncertainty reduces over-reliance.** Kim et al. (FAccT 2024, N=404, pre-registered): uncertainty expressions "decrease participants' confidence in the system" while "increasing participants' accuracy"; first-person phrasing worked better than impersonal phrasing. We use impersonal code-written lines, so the effect may be weaker; the design leans on visible structure (contested, could not assess) rather than phrasing. https://www.arxiv.org/abs/2405.00623
6. **Two disagreeing outputs help understanding; three hurt.** Lee et al. (2024, N=252): inconsistency between outputs "lowered the participants' perceived AI capacity" while "increasing their comprehension", most clearly with two passages; three passages reduced comprehension. The judge runs twice. When they differ, show **both** readings (two marks), never a third derived marker and never hide the split. https://arxiv.org/html/2405.05581v1
7. **Debate beats a single advisor for human judgment.** (2025): "debate consistently improves human judgment accuracy and confidence calibration, outperforming consultancy by 4-10%". Supports the bull/bear format with equal treatment. https://arxiv.org/html/2506.02175v2
8. **Detail of disclosure.** A small lab study (34 analysed): one-line AI disclosure scored close to none on trust; a detailed one lowered trust and subscriptions somewhat, but about two-thirds preferred detail, and most of the rest wanted detail "on demand". So: one fixed line always, detail behind a fold. https://arxiv.org/html/2601.09620v1
9. **Design guidelines.** Microsoft's 18 human-AI guidelines include "Make clear how well the system can do what it can do", "Make clear why the system did what it did", "Update and adapt cautiously" and "Notify users about changes". https://www.microsoft.com/en-us/research/blog/guidelines-for-human-ai-interaction-design . Google PAIR: "data sources have to be part of your explanations"; "If it doesn't make an impact on user decision making, consider not showing it"; "Numeric confidence indicators are risky"; categorical confidence should say what each category means. https://pair.withgoogle.com/chapter/explainability-trust/

### 1.3 Practices from analysis and research disclosure

- **US intelligence analytic standards (ICD 203).** Standards include "Properly expresses and explains uncertainties", "Properly distinguishes between underlying intelligence information and analysts' assumptions and judgments", and "Explains change to or consistency of analytic judgments": products "should state how their major judgments ... are consistent with or represent a change" and "should avoid using boilerplate language". Maps to: quote (information) styled apart from claim (judgment); a per-name "what changed"; no stock change notes. https://irp.fas.org/dni/icd/icd-203.pdf
- **Indicators or signposts of change** (CIA Tradecraft Primer, 2009, p. 12): "Periodically review a list of observable events or trends"; ACH: "Focus on disproving hypotheses rather than proving one". This is the falsifier watch list. https://www.cia.gov/resources/csi/static/955180a45afe3f5013772c313b16face/Tradecraft-Primer-apr09.pdf
- **FINRA Rule 2241** (research reports): (c)(2)(A) requires "the percentage of all securities rated by the member" in each rating category, and (c)(3) a price chart that must "depict each rating or price target assigned or changed", for up to three years. Regulators already require the two things this view lacks: the **distribution** of opinions (so a reader sees the opinion is not uniformly favourable) and the **history** of changes. We can show both without any return figure. https://www.finra.org/rules-guidance/rulebooks/finra-rules/2241
- **Public track records.** Metaculus publishes a track record page with Brier scores, filters and a score histogram (https://www.metaculus.com/news/2018/02/20/track-record-improvements/). FiveThirtyEight's "Checking our work" calibration pages now redirect away and could **not** be opened; not cited. EVALUATION-SPEC.md section 6 already forbids outcome figures until 12 monthly observations exist and the owner agrees, so the record below shows only counts and the pre-registered test, never returns.

### 1.4 One technical finding: highlight the quote on sec.gov

URL text fragments (`#:~:text=textStart,textEnd`) make the browser scroll to and highlight the quoted words. MDN: strings "need to be percent-encoded", "the URL-safe dash character '-'" must be encoded too, matches are case-insensitive, and "If the provided text fragment does not match any text ... the whole text fragment is ignored and the top of the document is linked". Cross-origin links should open `noopener` (the spec already sets `rel="noopener"`). https://developer.mozilla.org/en-US/docs/Web/URI/Reference/Fragment/Text_fragments

Fit with the spec: the URL still starts `https://www.sec.gov/Archives/edgar/data/`, so the generator's URL rule holds. Failure is harmless (top of the filing). **Not verified:** whether inline-XBRL filings on sec.gov render the quoted text inside one block element often enough to match; measure the hit rate in milestone 8 by opening 20 links.

---

## Part 2. What the design adds, in one list

Each item says what it answers and where its data comes from. Items marked **v1** fit the current build with small payload additions; **v1.1** needs one more stored field from the evening job; **later** waits on data or the owner.

| # | Element | Answers | Data | When |
|---|---|---|---|---|
| A | Shift distribution line | "Is this opinion mostly favourable?" (FINRA-style distribution) | `so_meta.dist` | v1 |
| B | "Since the last read" line | What changed tonight across the list | `so_meta.since` (from the previous daily log) | v1 |
| C | Agreement columns in the list and per card | Where quant and the read lean the same way or opposite | `so[t].agree` (from `stock_detail[t].cat_scores` + dims) | v1 |
| D | "Why it sits here" receipt | Why this name moved, and whether it moved only because neighbours did | `so[t].shift` | v1 |
| E | Contested parts as two marks | The two reads disagreed, shown honestly | `so[t].dims[].runs` | v1 |
| F | Quote deep links + support marks | Check the exact words in the filing | `so[t].bull/bear[].url` with text fragment; `.support` | v1 |
| G | Filing freshness | How old the evidence is | `so[t].filings[].filed`, `.period`, `.age_days` | v1 |
| H | Dates line (events) | Filings, news, results due, newer filing, on one line | `so[t].events` | v1 |
| I | How firm this read is | Categorical, code-computed strength of the read | `so[t].firm` | v1 |
| J | What would change this read | Falsifier watch list with code status | `so[t].watch` | v1 (status "not yet tested" only); v1.1 (tested at next read) |
| K | What changed since the last read (per name) | Old vs new per part, new points, filings | `so[t].changed` | v1.1 |
| L | Its own record | Pre-registered test, ledger of past reads, counts | `so_meta.record` | v1 (counts + ledger); later (outcomes) |

Things deliberately **not** added, with reasons: a single summed score or grade (the spec forbids a total; PAIR warns numeric confidence is risky); red/green colouring of scores (design system: colour is for meaning, and the repo's red/green mean direction of change); a "which case was better supported" badge (it would anchor the reader before they read either case, and `better_supported` is a monitor of side leakage, TRIAL-READS item 12); a slopegraph of published vs second order (25 crossing lines at 375 px would not read, and the chip already carries the number); outcome figures in the record (EVALUATION-SPEC section 6).

---

## Part 3. The view, desktop (761 px and wider)

Inside `<section id="so-view" class="so-view" hidden>`, top to bottom. Widths follow the page column
(max content width of the ranking section). Every label below is the exact wording.

### 3.1 Wireframe

```
+------------------------------------------------------------------------------------------------+
| SECOND OPINION                                                    [ Back to published ]        |
| Written by an AI language model from SEC filings; it can be wrong. A second look for research.|
| It is not investment advice. It read each company's latest 10-K, 10-Q and earnings release and |
| argued both sides; it saw no prices or quant scores. Last read: Dec 16, 2026, 11:02 PM CT.     |
| Tracked since Dec 16, 2026; too early to judge.  Early read: the prompts are not final yet.    |
|   > How this read was made                                                     (fold, closed)  |
+------------------------------------------------------------------------------------------------+
| Since the read of Dec 15: 2 names read again (MU, DXCM); 4 names changed place.                |
| Of 25: 2 higher, 1 lower, 3 about the same place, 19 not read yet.  Checked 6 of 25.           |
+------------------------------------------------------------------------------------------------+
|  #  Ticker  Company            Published  Shift              Quality  Direction  Investment  Notes      |
|                                                              (read and quant lean)                      |
|  1  APA     APA Corporation       #1      About the same     Mixed    No read    Same        1 contested|
|  2  EXPE    Expedia Group         #3      1 place higher     Same     Same       Same                   |
|  3  HST     Host Hotels           #2      Not read yet       -        -          -                      |
|  4  MU      Micron Technology     #6      2 places higher    Same     Same       No read     Results due Dec 17 |
|  5  BBY     Best Buy              #5      Not read yet       -        -          -                      |
|  6  EG      Everest Group         #4      2 places lower     Mixed    Mixed      Same                   |
| ...                                                                                                     |
| 11  DXCM    DexCom                #11     About the same     Same     Same       Opposite    News Dec 3 |
| ...                                                                                                     |
| 20  ED      Consolidated Edison   #20     About the same     Mixed    No read    Opposite               |
+------------------------------------------------------------------------------------------------+
| Moves are counted in the second-opinion order and capped at 5 places. A name can shift when    |
| names around it move. Quality, Direction and Investment compare the read's part with the       |
| related quant category; they measure different things (see a card).                           |
+------------------------------------------------------------------------------------------------+
| FLAGGED IN FILINGS                                                                              |
| No restatement, late-filing, going-concern or material-weakness flag found in the filings      |
| checked.                                                                                       |
+------------------------------------------------------------------------------------------------+
| [card per name, in second-opinion order; see 3.3]                                              |
+------------------------------------------------------------------------------------------------+
| ITS OWN RECORD   (see 3.4)                                                                     |
+------------------------------------------------------------------------------------------------+
| News headlines: GDELT Project                                                                  |
+------------------------------------------------------------------------------------------------+
```

This amends spec 13.3 item 2: **one table in second-opinion order** with a `Published` column
instead of two columns aligned by position. Reason: with two columns a reader has to find the same
ticker twice to see a shift; one row per name puts the published place, the shift and the reason
markers on one line. The published order is one tap away ("Back to published"), and a `Published`
sort on the table header restores that order inside the view. If the owner prefers the two columns,
everything else here still applies.

### 3.2 List columns

| Column | Content | Source field | Empty / state |
|---|---|---|---|
| `#` | second-opinion position | `so_meta.order` index + 1 | always set |
| Ticker | link-styled, opens the card | key of `so` | - |
| Company | from tonight's `table_data` Company (spec 3.7 rule) | `table_data` | - |
| Published | `#N` | `so[t].pub` | - |
| Shift | chip, spec 9.4 wording | `so[t].chip` | `Not read yet`, `Not read tonight`, `Flagged in filings` |
| Quality / Direction / Investment | one word per pair: `Same`, `Opposite`, `Mixed`, `No read` | `so[t].agree[i].match` | `-` when state is not `read` |
| Notes | at most two short markers, in this order: `Flagged in filings`, `Newer filing waiting`, `Results due {Mon D}`, `{n} contested`, `News {Mon D}` | `flags`, `stale`, `due`, `contested_count`, `news` | blank |

Row height 44 px; the whole row is a button (`role="button"`, Enter and Space open the card). The
`Opposite` word gets the amber left rule (the design system's caveat colour, `--amber`), because a
disagreement is a reason to look closer, not good or bad news. `Same` and `Mixed` stay in
`--text-secondary`; `No read` and `-` in `--text-muted`. No other colour in the table.

### 3.3 One card (desktop)

Order matters (research 1.2 item 3): evidence first, then the arithmetic, then the doubts.

```
+--------------------------------------------------------------------------------------------+
| 4  MU  Micron Technology, Inc.                        [2 places higher]   Published #6      |
| AI read, Dec 16, 2026 - filings to Oct 9, 2026 - Early read                                |
| Results due Dec 17, 2026; this read is from filings before them.            (amber rule)   |
|                                                                                            |
| Filings show fiscal 2026 revenue and cash flow up sharply; the clearest filed risks are a  |
| China purchase restriction and Taiwan production.                         <- summary       |
|                                                                                            |
| BULL CASE - 3 points                         | BEAR CASE - 3 points                         |
| Fiscal 2026 revenue was $133.19 billion,     | China's CAC decided critical information     |
| about 3.6 times fiscal 2025's $37.38 billion.| infrastructure operators in China may not    |
|   "Revenue of $133.19 billion versus $37.38  | purchase Micron products.                    |
|   billion for the prior year"                |   "the CAC determined that critical ..."     |
|   8-K filed Sep 30, 2026, Ex. 99.1 ->        |   10-K filed Oct 9, 2026, Item 1A ->         |
|   Recent direction                           |   Risks and red flags                        |
| ...                                          | ...                                          |
|                                                                                            |
| THE FIVE PARTS            -2   -1    0   +1   +2     Quant, related category              |
| Business quality          .----.----o-*--.----.     Quality 78 of 100 - Same lean         |
|   Cloud-unit growth against half of revenue from ten customers; reads differed by one.     |
| Financial strength        .----.----.----*----.     No quant counterpart                  |
| Risks and red flags       .----*----.----.----.     Not the quant's Risk (price swings)   |
| Recent direction          .----.----.----*----.     Growth + Revisions 94 - Same lean      |
| Capital allocation        .----.----o----.----.  ?  Contested: one read gave 0, the other  |
|                                                     could not assess.  Investment 2 - No read |
|                                                                                            |
| > Why it sits here: own read 1 place higher; shown 2 higher because EG moved past it.      |
|   (open: the receipt, 3.3.4)                                                               |
| > What would change this read (3)                                                          |
| > Dates                                                                                    |
| > How firm this read is: Mixed                                                              |
| > What it could not check (4)                                                              |
| > What changed since the last read                                                         |
| > If this goes wrong                                                                       |
| A quote shows the text is in the filing. It doesn't prove the point.     (never folded)    |
+--------------------------------------------------------------------------------------------+
```

On desktop the seven `>` lines are `details` folds, closed by default, each with a summary line that
says what is inside (CLAUDE.md "a heading that says what is inside"). The first fold's summary is
the one-line reason itself, so the shift is explained without opening anything.

#### 3.3.1 Header lines

| Line | Wording | Source | States |
|---|---|---|---|
| Title | `{pos}  {TICKER}  {Company}` | order, `table_data` | - |
| Chip | spec 9.4 | `chip` | - |
| Published | `Published #{pub}` | `pub` | - |
| Sub-line | `AI read, {Mon D, YYYY} - filings to {Mon D, YYYY}` + ` - Early read` | `read_date`, `max(filings[].filed)`, `early` | `Not read yet` card: `Not read yet. It is read on a coming night.`; failed: `Not read tonight: {reason phrase}. The read from {date} is shown.` or `No earlier read.` |
| Due / stale | spec 10.4 and 13.3 wording, amber left rule | `due`, `stale` | omitted when null |

#### 3.3.2 Cases

Same as spec 13.3 with four changes:

1. **Header counts.** `Bull case - {n} points` / `Bear case - {n} points`, so an uneven count is visible instead of looking like an omission. When `n` is 0: `No point on this side passed the checks.` (spec wording).
2. **Part tag.** Each point ends with its part in `--text-muted` (`Recent direction`), so the reader can tie a point to a row of the five parts. Field `dim` (already stored as `dimension`, spec 3.2.1).
3. **Support.** When `support == "partly"`: a muted line `The quote supports this in part.` under the quote. Field `support` (stored, spec 3.2.1; add to payload).
4. **Deep link.** `url` carries a text fragment built by code from the verified quote (first 5 words as `textStart`, last 3 as `textEnd`, percent-encoded, `-` encoded as `%2D`; quotes of 8 words or fewer use the whole quote as `textStart`). Link text: `{label}` + ` ->`. Title attribute: `Opens the filing at this quote where the browser supports it.`

Equal treatment, measured: both columns use the same component, width, font, cap (3) and sort key;
the bull column is left only because the spec says bull first. A browser test asserts equal column
widths and equal max point count.

#### 3.3.3 The five parts

Rows as spec 13.3, with these changes:

- **Contested (`split`, both runs scored):** two hollow rings at `runs[0]` and `runs[1]`, joined by a dotted line, no filled dot. Text: `Contested: the two reads gave {a} and {b}.` One run could not assess: one hollow ring and the text `Contested: one read gave {a}, the other could not assess.` (Research 1.2 item 6: show exactly the two outputs.)
- **One apart:** the filled dot at the half point (as spec) plus two 1 px tick marks at the two run values, in `--text-muted`. Text appends `The two reads differed by one.` when the model reason does not already say so.
- **Cannot assess:** empty track, text `Could not assess from the filings read.` (spec).
- **Quant column** (agreement, item C). Three of the five parts have a related quant category:

| Read part | Quant category shown | Quant number | Why only loosely related (shown in the card's legend) |
|---|---|---|---|
| Business quality | Quality | `cat_scores.quality` | Quality is ROIC, gross profit to assets, net debt to EBITDA, Piotroski, accruals, Beneish, ranked in the sector |
| Recent direction | Growth and Revisions (mean) | `(growth + revisions) / 2` | Growth uses forward EPS and revenue growth; Revisions uses estimate changes and surprises |
| Capital allocation | Investment | `cat_scores.investment` | Investment is asset growth only; a high score means slow asset growth |
| Financial strength | none | - | `No quant counterpart.` |
| Risks and red flags | none | - | `Not the quant's Risk score, which measures price swings.` |

The quant number is printed (`Quality 78 of 100`) so the comparison is checkable on the page (CLAUDE.md "every number ... checkable"). Lean rules, code only, registered as a claim:
- quant lean: `high` if >= 67, `low` if <= 33, else `middle` (thirds of the 0-100 sector-relative scale);
- read lean: `positive` if combined >= 0.5, `negative` if <= -0.5, else `neutral`; no read if status is `split` or `cannot_assess`;
- match: `Same` for high/positive, middle/neutral, low/negative; `Opposite` for high/negative or low/positive; `Mixed` otherwise; `No read` when the read has none.
Words: `Same lean`, `Opposite lean`, `Mixed lean`, `No read on this part`.

#### 3.3.4 Why it sits here (receipt)

Summary line (always visible as the fold's summary), code-written, chosen by case:

| Case | Wording |
|---|---|
| own places 0, net 0 | `Why it sits here: the read gave no shift.` |
| own places 0, net != 0 | `Why it sits here: the read gave no shift; shown {n} place(s) {higher/lower} because {T1}{, T2} moved past it.` |
| own != 0, net == own | `Why it sits here: the read gave {n} place(s) {higher/lower}.` |
| own != 0, net != own | `Why it sits here: the read gave {k} place(s) {higher/lower}; shown {n} {higher/lower} because {T1} moved past it.` |
| places forced 0 | `Why it sits here: no shift while {a newer filing waits / a filing flag stands / the reordering is paused}.` |
| fewer than 3 usable parts | `Why it sits here: no shift; only {n} of 5 parts could be scored.` |

Open, it shows the arithmetic (the repo's "How it adds up" receipt style, tabular numerals):

```
Part                 Weight   Reads     Used     Counts as
Business quality      0.25    +1 / 0    +0.5     half (reads one apart)
Financial strength    0.15    +1 / +1   +1       full
Risks and red flags   0.20    -1 / -1   -1       full
Recent direction      0.20    +1 / +1   +1       full
Capital allocation    0.20     0 / ?    -        left out (contested)
Net lean   +0.34 (of -2 to +2)  x  agreement 0.84  x  2.5  =  0.73  ->  1 place higher (cap 5)
```

Fields: `shift.q`, `shift.a`, `shift.scale`, `shift.cap`, `shift.own`, `dims[].runs`, `dims[].weight`.
Every figure here is computed in `view.build_payload` by `combine` and copied, never recomputed in the browser (CLAUDE.md "the page shows the engine's numbers"). Claim `second_opinion.shift_receipt`.

#### 3.3.5 What would change this read (falsifier watch, item J)

Up to 3 entries, chosen by code: the falsifier (`what_would_prove_it_wrong`) of the judge's deciding point for each scored part, ranked by `weight x |combined|`, then forced to include at least one bull and one bear entry when both exist (equal treatment). Each falsifier must already have passed the word check and the number check (spec 8.2; TRIAL-READS item 11 found an outside number in one); a failing falsifier is dropped, not shown.

```
What would change this read (3)
  Recent direction - from the bull case
  "A later filing restating fiscal 2026 revenue, or quarterly revenue in fiscal 2027 falling
   below the $54.23 billion of Q4 fiscal 2026."
  [Not yet tested; next results due Dec 17, 2026]
  Risks and red flags - from the bear case
  "A later filing stating the CAC decision was lifted ..."
  [Not yet tested; next results due Dec 17, 2026]
```

Status, code only (no model judges whether the event happened):
- `Not yet tested; next results due {date}{ (estimated)}` - no filing since the read; from `stock_detail[t].earn`.
- `Not yet tested` - no date known.
- `Can be tested now: newer filing waiting` - `newer_filing_since_read` is set.
- (v1.1) `Tested at the {date} read: this part {held / changed from +1 to 0}` - after a new vintage, compare that part's combined value with the previous vintage's.

The text is the advocate's own sentence, shown in quotation marks with the side named, so it reads as a stated test, not as a fact. Label wording: `What would change this read`.

#### 3.3.6 Dates (events line, item H)

Chronological, oldest first, read date marked. Desktop: one horizontal line of dated dots that wraps
(never scrolls sideways). Phone: a vertical list.

```
Feb 12 10-K filed  -  Oct 29 10-Q filed  -  Oct 29 Earnings release  -  Dec 3 News: regulatory or
legal (not weighed)  -  Dec 16 This read  -  Feb 11, 2027 Results due (estimated)
```

Kinds and wording: `{form} filed`, `Earnings release`, `News: {category phrase} (not weighed)`,
`This read`, `Newer filing: {form}`, `Results due` (+ ` (estimated)`), `Filing flag: {flag text}`.
Field `events: [{d, k, t, est}]`, sorted by code. Insider trades are a 90-day window, not a date;
they stay as the spec's insider line under the list.

#### 3.3.7 How firm this read is (item I)

One category, code-computed from stored fields, with the reasons listed. PAIR: categorical, each
category says what it means.

| Level | Rule (first that applies) | Meaning line |
|---|---|---|
| `Thin` | usable parts < 3, or no 10-Q/10-K main section was read (code gap), or 2+ parts contested | `Thin: too little was scored to lean on.` |
| `Mixed` | 1 part contested, or 2+ parts one apart, or 1+ part could not be assessed, or more than a third of points were dropped by the checks | `Mixed: parts of this read disagree or are missing.` |
| `Firm` | otherwise | `Firm: the two reads matched or nearly matched on every part. It can still be wrong.` |

Reasons under it, each a count: `The two reads agreed on {n} of 5 parts; {m} differed by one; {k} contested; {j} could not be assessed.` and `{kept} of {total} points passed the quote and support checks.` Then the spec's gaps list under the subheading `What it could not check` (kept as its own fold on phone).

Fields: `firm: {level, agreed, one_apart, split, cannot, kept, total}`. Claim `second_opinion.firm_level` (thresholds fixed in `settings.py`, tested). This adds no colour; `Thin` uses the amber rule like other caveats.

#### 3.3.8 What changed since the last read (item K, v1.1)

ICD 203 standard 7, Morningstar's "to X from Y" form. Code-written from the previous frozen vintage.

| Case | Wording |
|---|---|
| no earlier read | `First read of this name.` |
| same vintage | `Same filings as the read of {date}; nothing changed. This read has stood since {first_date} ({n} nights).` |
| new vintage | `Read again after {form} filed {date}. Previous read {date}.` then one line per changed part: `{Part}: {old} to {new}` (old/new as `+1`, `0`, `Contested`, `Could not assess`), then `{n} new point(s); {m} point(s) no longer shown.`, then `Shift: {old chip} to {new chip}.` |
| new vintage, nothing changed | `Read again after {form} filed {date}; every part held.` |

Fields: `changed: {prev_date, first_date, nights, trigger_form, trigger_date, parts: [{key, from, to}], added, removed, chip_from}`. Requires one new stored block per name in `latest.json` (Part 5).

#### 3.3.9 If this goes wrong

Spec pre-mortem, folded, closed. Unchanged.

### 3.4 Its own record (item L)

Replaces spec 13.3 item 6. No outcome figure until EVALUATION-SPEC section 6 allows it.

```
ITS OWN RECORD
Second-opinion order tracked since Dec 16, 2026; too early to judge.
The test that decides whether this reordering stays was fixed on {prereg date}, before any
result. If the reordered list lines up with worse outcomes, the reordering is switched off and
this page says so.
> Past reads (last 10 nights)
  Date      Read   Higher  Lower  About the same  Not read
  Dec 16      6       2      1          3            19
  ...
  Each night's record is kept in the repository: data/second_opinion_log/{date}.json
```

Fields: `record: {tracked_since, prereg_date, nights, ledger: [{d, read, higher, lower, same, unread}]}`.
The ledger comes from the tracked daily logs (spec 3.6) passed to `build_payload` as an argument (keep it pure). The repository path is printed as text, not a link, because spec 3.7 allows only sec.gov and GDELT URLs; making it a link needs the owner to widen that rule. Once outcomes may show, the FINRA-style form is: per month, names placed higher vs lower, count and median one-month return each, with a registered claim.

### 3.5 How this read was made (header fold)

Closed by default, under the never-folded header. Five short lines, fixed copy:
`Code fetched each company's filings from SEC EDGAR and cut them into sections.` /
`One AI pass argued the bull case and another the bear case, each only from quoted filing text.` /
`Code checked that every quote appears word for word in the filing; points that failed were dropped.` /
`A judge pass scored five parts twice, with the cases in swapped order. Where the two passes differ, the page says so.` /
`The shift is worked out by code from those scores and capped at 5 places. Nothing here changes the published rank.`
(Wording passes the spec word list; "AI pass" names no model or provider.)

---

## Part 4. The view on a phone (375 px)

Rules held: page never scrolls sideways; tap targets >= 44 px; header note never folded; with the
view off, page height unchanged; bull and bear equal; long parts arrive folded under a heading
that says what is inside; quote line never folded.

### 4.1 List

```
+-------------------------------------------+
| SECOND OPINION         [Back to published]|
| Written by an AI language model from SEC  |
| filings; it can be wrong. ... Last read:  |
| Dec 16, 2026, 11:02 PM CT. Tracked since  |
| Dec 16, 2026; too early to judge.         |
| > How this read was made                  |
|-------------------------------------------|
| Since Dec 15: 2 read again; 4 changed     |
| place.                                    |
| Of 25: 2 higher, 1 lower, 3 about the     |
| same place, 19 not read yet.              |
|-------------------------------------------|
|  1 APA  APA Corporation   [About the same]|
|    Published #1 - 1 contested           v |   <- row 56 px, whole row is the button
|  2 EXPE Expedia Group     [1 place higher]|
|    Published #3                         v |
|  3 HST  Host Hotels &...    [Not read yet]|
|    Published #2                           |
|  4 MU   Micron Techno... [2 places higher]|
|    Published #6 - Results due Dec 17    v |
| ...                                       |
|-------------------------------------------|
| Moves are counted in the second-opinion   |
| order and capped at 5 places. A name can  |
| shift when names around it move.          |
+-------------------------------------------+
```

Row: line 1 = position, ticker, company (ellipsis), chip; line 2 (13 px, muted) = `Published #N`
then at most one note marker (same priority as desktop Notes). The spec's phone rule (pos, ticker,
name, chip) is kept; the published rank moves to line 2 because without it the chip is not
checkable on the row. Agreement columns are not in the phone row (no room); they appear in the card.

### 4.2 Card (opens under its row; several may be open)

```
+-------------------------------------------+
| 4 MU  Micron Technology  [2 places higher]|
| Published #6                              |
| AI read, Dec 16 - filings to Oct 9, 2026  |
| | Results due Dec 17, 2026; this read is  |  <- amber rule, never folded
| | from filings before them.               |
| Filings show fiscal 2026 revenue and cash |
| flow up sharply; the clearest filed risks |
| are a China purchase restriction ...      |
|                                           |
| BULL CASE - 3 points                      |
| Fiscal 2026 revenue was $133.19 billion,  |
| about 3.6 times fiscal 2025's ...         |
| Recent direction                          |
| [ Show quote                          ]   |  44 px
| [ 8-K filed Sep 30, 2026, Ex. 99.1 -> ]   |  44 px, full width
| ...                                       |
| BEAR CASE - 3 points                      |
| (same component, same order of parts)     |
|                                           |
| THE FIVE PARTS                            |
| Business quality                          |
|  -2   -1    0   +1   +2                   |
|  .----.----.--*-.----.   full width strip |
|  Cloud-unit growth against half of ...    |
|  Quant Quality 78 - Same lean             |
| ... (5 rows)                              |
|                                           |
| > Why it sits here: read gave 1 higher;   |  44 px heading, opens the receipt
|   shown 2 higher because EG moved past it |
| > What would change this read (3)         |
| > Dates (6)                               |
| > How firm this read is: Mixed            |
| > What it could not check (4)             |
| > What changed since the last read        |
| > If this goes wrong (3)                  |
| A quote shows the text is in the filing.  |  never folded
| It doesn't prove the point.               |
+-------------------------------------------+
```

The receipt table on phone becomes stacked rows (part name on one line, `weight 0.25 - reads +1 / 0 - used +0.5 (half)` on the next), so nothing scrolls sideways. Dates become a vertical list. Strip SVG uses `width: 100%` with a fixed `viewBox`.

Height budget (estimate, to be measured in the browser test): list of 25 rows at 56 px = 1,400 px plus header about 420 px; one open card with folds closed about 1,700 px (cases with quotes folded about 900, parts about 600). Per CLAUDE.md, record the measured numbers in the log.

---

## Part 5. Payload fields (amends spec 3.7) and stored fields (amends 3.2)

### 5.1 `so_meta` additions

```json
"dist": {"higher": 2, "lower": 1, "same": 3, "not_read": 19, "flagged": 0, "of": 25},
"since": {"prev_date": "2026-12-15", "read_again": ["MU", "DXCM"], "changed_place": ["EXPE", "MU", "EG"],
          "newer_filing_waiting": []},
"last_filing": "2026-11-05",
"record": {"tracked_since": "2026-12-18", "prereg_date": "2026-12-20", "nights": 1,
           "ledger": [{"d": "2026-12-16", "read": 6, "higher": 2, "lower": 1, "same": 3, "unread": 19}]}
```
`since` is `null` on the first night (the line is omitted) and when the previous daily log is missing (`Since line not available: no earlier log.` is not shown; the line is simply omitted). `ledger` holds at most 10 rows.

### 5.2 `so[t]` additions

```json
"shift": {"own": 1, "net": 2, "q": 0.34375, "a": 0.84375, "scale": 2.5, "cap": 5, "forced": null,
          "because": ["EG"], "usable": 4},
"dims": [{"key": "business_quality", "name": "Business quality", "score": 0.5, "status": "one_apart",
          "runs": ["+1", "0"], "weight": 0.25, "w_used": 0.5, "reason": "...", "contested": null}],
"agree": [{"dim": "business_quality", "cat": "Quality", "q": 78.0, "q_lean": "high", "r_lean": "positive", "match": "same"},
          {"dim": "fundamental_momentum", "cat": "Growth and Revisions", "q": 94.1, "q_lean": "high", "r_lean": "positive", "match": "same"},
          {"dim": "capital_allocation", "cat": "Investment", "q": 2.0, "q_lean": "low", "r_lean": null, "match": "no_read"}],
"bull": [{"claim": "...", "quote": "...", "label": "...", "url": "https://www.sec.gov/Archives/...#:~:text=...",
          "dim": "fundamental_momentum", "support": "yes"}],
"filings": [{"label": "10-K filed Oct 9, 2026", "url": "...", "form": "10-K", "filed": "2026-10-09",
             "period": "2026-09-03", "age_days": 68, "sections": "Items 1 and 1A, partly"}],
"events": [{"d": "2026-09-30", "k": "release", "t": "Earnings release"},
           {"d": "2026-12-17", "k": "due", "t": "Results due", "est": false}],
"watch": [{"dim": "fundamental_momentum", "side": "bull", "text": "...", "status": "due",
           "status_text": "Not yet tested; next results due Dec 17, 2026"}],
"firm": {"level": "mixed", "agreed": 2, "one_apart": 1, "split": 1, "cannot": 0, "kept": 6, "total": 10},
"changed": null
```

`changed` (v1.1) is `null` until the evening job stores the previous read (5.3). `runs` uses the
strings `"-2".."+2"` and `"?"` for cannot assess. `age_days` is filing date to read date.

### 5.3 `latest.json` per-name additions (evening job, v1.1)

```json
"previous": {"vintage": "...", "read_at_utc": "...", "first_read_at_utc": "...",
             "dims": {"business_quality": {"status": "agreed", "combined": 1.0}},
             "point_keys": ["<sha256 of verified quote>"], "places": 0,
             "watch": [{"dim": "...", "side": "bull", "text": "..."}]},
"falsifiers": {"bull:P1": "...", "bear:P1": "..."}
```

`previous` is copied from the prior frozen vintage file when a new vintage is read; when the vintage
is unchanged it is carried as is. `falsifiers` carries `what_would_prove_it_wrong` for kept points
after the word and number checks (dropped ones absent).

### 5.4 Size

Measured from the trial display files: a full card is about 3.0-3.6 KB of JSON. The additions above
come to about 1.3 KB per read name (watch 0.6, events 0.25, agree 0.25, shift and firm 0.2) and about
0.4 KB in `so_meta`. For 25 read names: about +33 KB raw, roughly +8-10 KB gzipped (estimate; JSON
of this kind compresses about 3.5-4x). The file loads only on demand (spec 13.2), so first paint and
`FIRST_PAINT_BUDGET_GZ` are untouched.

---

## Part 6. States

| State | List | Card | Header area |
|---|---|---|---|
| Payload not loaded yet | - | - | Button reads `Second opinion...`, disabled (spec 13.1) |
| Payload failed to load | - | - | `The second opinion did not load.` + `Retry` button (44 px) |
| Placeholder `none` (missing, stale >36 h, incomplete, error) | hidden | hidden | header + `No second opinion tonight.`; record block still shows `Tracked since ...` |
| Placeholder `disabled` | hidden | hidden | `The second opinion is not switched on yet.` |
| Reorder hidden (pre-registered rule fired) | every chip `About the same place`; `Published` equals `#` | cards, flags show; receipt summary `no shift while the reordering is paused` | header sentence per spec 13.3 item 1 |
| Name not read yet | chip `Not read yet`; agreement `-` | `Not read yet. It is read on a coming night.` only | - |
| Name failed tonight, older read exists | chip `Not read tonight` | older read shown; sub-line `Not read tonight: {reason}. The read from {date} is shown.` | - |
| Name failed, no older read | chip `Not read tonight` | `Not read tonight: {reason}. No earlier read.` | - |
| Stale (newer material filing) | note `Newer filing waiting`; shift forced 0 | amber line (spec 13.3) + receipt `no shift while a newer filing waits`; watch status `Can be tested now` | `since.newer_filing_waiting` |
| Hard flag | chip `Flagged in filings` | flag rows on top of the card, receipt `no shift while a filing flag stands` | Flagged block lists it |
| Fewer than 3 usable parts | chip `About the same place` | receipt `only {n} of 5 parts could be scored`; firm `Thin` | - |
| One side empty | - | `No point on this side passed the checks.`; the other side shows normally; header counts make the asymmetry visible | - |
| News not checked | - | Dates line has no news item; card line `News not checked tonight.` (spec 14) | - |
| No earnings date | - | watch status `Not yet tested` | - |
| First night (no previous log) | - | `changed`: `First read of this name.` | `since` line omitted; ledger one row |

Reason phrases for failed names: `a filing could not be fetched`, `no usable 10-K or 10-Q text`,
`a step failed twice`, `the night's limit was reached`.

---

## Part 7. Wording

New fixed labels (all checked against `BANNED_TERMS` and `words.ADDITIONS`; none contains "move" as a
label, "rating", "pick", "top", "best", "portfolio", "valuation", "upside" or "downside"):

`Published`, `Shift`, `Notes`, `Quality`, `Direction`, `Investment`, `Same`, `Opposite`, `Mixed`,
`No read`, `Same lean`, `Opposite lean`, `Mixed lean`, `No read on this part`, `No quant counterpart.`,
`Not the quant's Risk score, which measures price swings.`, `Bull case - {n} points`,
`Bear case - {n} points`, `The quote supports this in part.`, `The five parts`,
`Why it sits here`, `What would change this read`, `Not yet tested`, `Can be tested now: newer filing waiting`,
`Tested at the {date} read`, `Dates`, `This read`, `How firm this read is`, `Firm`, `Mixed`, `Thin`,
`What changed since the last read`, `First read of this name.`, `Its own record`, `Past reads`,
`How this read was made`, `Since the read of {date}`, `Of {n}: {a} higher, {b} lower, {c} about the same place, {d} not read yet.`

Two wording notes for the owner: (1) `Shift` is new as a column header; the spec forbids `Move` as a
label but uses "Moves" in its fixed note, so this keeps the note and avoids the label. (2) `Direction`
abbreviates the part `Recent direction` in the narrow list header only.

Claims to register (spec 13.7 pattern; all offline, clock-free tests):

| id | Asserts | made_true_by | checked_by |
|---|---|---|---|
| `second_opinion.shift_receipt` | the receipt's Q, a, product and places equal `combine` output; "because" names exactly the names that crossed it | `second_opinion.combine:second_order` | `tests/test_second_opinion_view.py::test_receipt_matches_combine` |
| `second_opinion.agreement_lean` | each agreement word follows the stated thresholds from the printed quant number and the part's combined value | `second_opinion.view:agreement` | `::test_agreement_words` |
| `second_opinion.firm_level` | the level follows the stated rules from the shown counts | `second_opinion.view:firm_level` | `::test_firm_level_rules` |
| `second_opinion.distribution_line` | the counts equal the chips | `second_opinion.view:build_payload` | `::test_distribution_counts` |
| `second_opinion.watch_status` | status text follows `newer_filing_since_read` and `earn` only | `second_opinion.view:watch` | `::test_watch_status` |

Browser tests to add (375 px and 1440 px): no horizontal overflow with every card open; every
interactive element in the view >= 44 px tall on phone; bull and bear columns equal width on
desktop and equal component structure on phone; page height with the view off equal to the
baseline; quote masking before the word check (spec 13.5); the header note and the quote line are
never inside a closed `details`.

---

## Part 8. What was verified and what was not

- Verified by reading files: repo CSS tokens and fonts (`generate_dashboard.py` `:root` at about line 7346; Inter and JetBrains Mono from Google Fonts at about line 2592), the ranking table and phone row CSS (about lines 8022-8215), "The case against" styles (about line 15478), CLAUDE.md phone and fewer-words rules (about lines 638-685), the north star and context-layer "Things not to do", and the trial reads. Category scores and earnings dates in the mockup come from the repo's `dashboard_data.js` (run of 2026-12-16 02:00).
- **Not verified:** text-fragment hit rate on sec.gov inline-XBRL pages; the mockup's layout in a real browser at 375 px (no browser was available in this environment; the CSS was written to the rules and should be measured with `tests/phone.py`); news outlet counts for DXCM and EG in the mockup (trial outlets were not on the spec's allowlist, so those lines are illustrative); EXPE and ED filing URLs (the trials did not record document URLs, so the mockup links those two to the company's EDGAR folder); the "since" line, ledger and `changed` blocks in the mockup (no earlier night exists; illustrative and marked so); Fiscal.ai's citation display; FiveThirtyEight's calibration pages (redirected away).
- **Mockup files.** `/tmp/v5/mockup.html` is built by `/tmp/v5/tools/build_payload.py` (sample payload from the six trial reads, combine rules per spec 9, written to `/tmp/v5/tools/sample_payload.json`, about 56 KB raw and 10 KB gzipped for six read names) and `/tmp/v5/tools/mockup_template.html`. In the mockup, `tracked_since` is set to the trial read date (Dec 16, 2026). Point counts in "How firm this read is" are measured from the trial support-check files, not made up.
- **Checked without a layout browser:** the mockup's scripts were run in jsdom at both widths (no script errors; 25 cards; on phone every card sits under its row, on desktop in the card list; the header note and the quote line are never inside a `details`). The rendered text at both widths and every 12+ character string in the template were scanned with `BANNED_TERMS` plus `words.ADDITIONS` minus phrase exceptions, with tickers, company names and verified quotes masked first (spec 13.5): no hits. The spec's extra fixed-copy words were scanned too: "move" appears only in the spec's own fixed note; "top" appears only inside a model-written MU claim ("top ten customers"), which passes the word check; "score" appears only in "the quant's Risk score", the repo's own name for that category.
- **Still to measure in a real browser:** sideways overflow at 375 px with every card open, 44 px targets, and page height with the view off (spec 13.6 tests). A Chromium download was not possible here.

