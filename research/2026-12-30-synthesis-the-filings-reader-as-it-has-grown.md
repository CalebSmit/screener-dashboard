# Synthesis, 2026-12-30: the filings reader as it has grown - four rules, read together on the first page that carries all of them

**Session:** 06:00 scheduled, Wednesday (synthesis). **Subject:** every change to the methodology since
the last full synthesis (2026-12-16; the 2026-12-23 one was given away, nothing to synthesise), read
back through `METHODOLOGY_CHANGELOG.md`:

| Date | Change | Kind |
|---|---|---|
| 2026-12-27 | The reader reads a utility's total, `RegulatedAndUnregulatedOperatingRevenue` (rule R1-R3) | input definition |
| 2026-12-27 (13:00) | A "latest fiscal year" is one a 10-K reported, not a 10-Q's trailing column (AMZN) | input definition |
| 2026-12-29 | The weekly SEC refresh reads a successor registrant's predecessor (Sysco) | data source |
| 2026-12-29 (13:00) | ExxonMobil read with its predecessor registrant too | data source |

All four are about one thing: where revenue comes from while Yahoo serves none (the 2026-12-10
switch, now 20 days on; `kpis.revenue_source` still says `sec` this morning). None changed a weight,
formula or category. The 2026-12-16 synthesis had left two questions for later - the reader's concepts
and Piotroski's missing signals - and both were taken (12-26/27 and 12-27 13:00), which is where two
of the four came from. Today's page, the 02:00 run of 2026-12-30 (`a1a7422`, run `9d7c659fdf20`), is the
first that carries all four.

Measurements: `research/measurements/2026-12-30-*.py`, each read-only against published pages (all
shards folded, `check_run_health.fold_shards`) or the run's own artifacts; one asks the SEC two
questions through the repository's client, a second apart.

## 1. The two 12-29 entries, confirmed on the page

Both entries predicted their effect "from the 2026-12-30 run". Read against the page before them
(`97954b0`, 12-29) and the last page before Sysco's ticker moved (`4fdba2e`, 12-25)
(`2026-12-29-first-run-under-revenue-reader-changes.py`, the 12-29 script, given the two tickers):

- **Sysco.** All six revenue-fed figures are back and equal the 12-25 page's: revenue growth 2.82%,
  3-year growth 3.47%, Beneish -2.580, operating leverage 0.0579, Piotroski 6 (it had fallen to 5).
  Only EV/sales differs (0.599 -> 0.604), and that is the enterprise value moving with the price. Rank
  #279 (12-25) -> #218 (12-29, the registry gap) -> **#265** (today): "near its pre-move position,
  moved only by prices", as predicted. It has left `left_out`.
- **ExxonMobil.** EV/sales 1.747, 3-year growth -7.05% a year, Beneish -2.711 - against the entry's
  offline re-score of the 12-22 run (1.68, -7.1%, -2.71; EV/sales differs by eight sessions of price).
  Rank 221 -> **215** (the entry: 230 -> 218 on the 12-22 prices). It has left `left_out`.

Recorded under each entry in the changelog.

## 2. Did the page tell a reader the move was the registry, not the business?

Sysco moved 61 places on 12-29 for a change in the SEC's ticker file. The screener has exactly one
mechanism for that - the input-churn caveat (settled row 1.5; `stock_summary._sentence_input_churn`,
arming at two or more metrics gained or lost against the comparison run). It worked
(`2026-12-30-registry-moves-on-the-page.py`): on 12-29 Sysco's "moved up 50 places" was followed by
*"Caution on that comparison: 7 of the metrics behind this score could be computed for the run of Nov
30, 2026 ... and cannot be now ... part of the move measures the change in inputs rather than a change
in the company."* XOM carried the same caveat (5 metrics) on both pages before its fix. Today neither
does, nor do DTE, XEL or AMZN, because their inputs are whole again against the comparison run.

So the defensibility feature caught the failure the day it shipped, worded as a caveat and not as a
deterioration - as the 2026-09-16 rule requires. 17 stocks carry it today: 14 are stocks in section 3
(left out, or without twelve months), and three (CIEN, HRL, KIM) gained or lost two inputs for other
reasons - analyst fields for CIEN and HRL, EV/sales gained for KIM - not examined here.

## 3. Who is still scored without revenue, and a sentence the page was missing

`kpis.revenue_source.left_out` names 13 stocks today, down from 18 on 12-25. By cause, from the notes
that established each and today's measurements (`2026-12-30-partial-revenue-gaps.py`,
`2026-12-30-why-no-twelve-months.py`):

| Cause | Stocks | Status |
|---|---|---|
| Bank profile (no revenue metric weighted) or guard | FITB, RF, SYF, TFC; HBAN, IBKR, MTB (guard) | nothing to fix (2026-12-22 note, table) |
| Filings start in 2026 | HONA, VYLR, VMRK | nothing to fix |
| No us-gaap revenue concept since 2021 | APA | stays; the page says why (2026-12-26 note, section 6) |
| The filer tagged its full year on a 90-day period | LHX | the cache is faithful to the filing (2026-12-22 note) |
| Filed revenue below its own profit (guard) | CPT | the guard, not re-tuned |

**Not on that list, and with an empty row:** comparing today with the last Yahoo-revenue page
(2026-11-30, `7c8431b`), seven non-financial stocks lost EV/sales (`2026-12-30-roic-without-twelve-
months.py`). Four are above. **CLX, FERG and SKYD are not** - they have a filed fiscal-year revenue and
no twelve-month one, and the 2026-12-11 sentence (`NO_CURRENT_NOTE`) names only a stock with *neither*
("one is enough" was that test's deliberate case). Their EV/sales rows printed the enterprise value
and the generic source note, and no reason - the 2026-12-11 defect, for the stocks that sentence does
not describe. Why each has no twelve months, read from the facts cache:

- **FERG** - no 340-380-day fiscal year after 2025-07-31 in the cache, and calendar quarters from
  2025 (2025-01-01 -> 2025-06-30, 2026-07-01 -> 2026-09-30): the shape of a change of fiscal year. The
  twelve-month rule (year-to-date + prior fiscal year - prior year-to-date) has no prior fiscal year that
  ends where the current year-to-date begins.
- **SKYD** - a 10-K period of 2025-08-08 -> 2025-12-31 (145 days) after a 2025-01-01 -> 2025-08-06 stub:
  a successor's first period after a combination. Same consequence.
- **CLX** - **its fiscal-2026 10-K is missing from the SEC's own record.** The cache holds no Clorox
  filing between 2026-04-30 and 2026-11-02. Asked directly
  (`2026-12-30-clorox-fiscal-2026-10k.py`): the submissions record lists the 10-K, filed 2026-08-07,
  report date 2026-06-30, accession 0000021076-26-000034; the companyfacts record carries every other
  Clorox periodic filing since 2025-06 and **not that one**. It is the same kind of gap as Citigroup's
  2026 10-Qs (2026-11-18 note), in the SEC's data and not in what the refresh keeps of it.

**Fixed today (display, not methodology):** `filed_revenue.NO_TWELVE_MONTHS_NOTE`, named by
`without_twelve_months` from the run's own figures, so the sentence is true by construction: *"The
run's reading of its filings finds no revenue for its latest twelve months, so EV/sales and operating
margin, which divide by it, are left empty. Figures that need a fiscal year read the latest full one
those filings report."* The list is disjoint from `without_current` by construction; the guard and
no-filing sentences still win. A test removes only the twelve months from a record the engine scores
and checks that exactly EV/sales and operating margin, of the revenue metrics, go empty - so the
sentence names every metric that reads the twelve months and no other (ROIC reads it too, for its 2%
operating-cash allowance; see section 4b). Registered in claim `drilldown.filed_revenue_guarded`.

On this morning's run it names four: CLX, FERG, SKYD and **BNY**. For BNY, a bank, EV/sales was empty
before the switch too (the bank rule); the sentence is true for it but not the whole reason - exactly
as the 2026-12-11 sentence already is for FITB, RF and TFC. Not worth bank-awareness in `page_state`.

Words: the sentence is 39 words and appears only on those four stocks' revenue rows and Data
provenance; nothing on any other stock's page changed (the rehearsal: only `dashboard_data.js`
differs, in `kpis.revenue_source.left_out`).

## 4. How the four rules fit the rest of the screener

### 4a. The one assumption nothing checks: that a filed year is Yahoo's year

Under the switch, three things combine a **filed** fiscal-year revenue with **Yahoo's** fiscal-year
lines: Beneish (`_beneish_revenue`, `_beneish_revenue_p` beside Yahoo's receivables, cost of goods,
SG&A...; 8 points of Quality), Piotroski's gross-margin and asset-turnover signals, and the fragment
guard (filed revenue against Yahoo's profit lines "for the same fiscal year"). All three assume the two
are the same year, and nothing checks it by date. The 12-27 (13:00) fix made the *filed* side date its
year correctly; it could not see the other side.

Measured on today's run (`2026-12-30-filed-vs-yahoo-fiscal-year.py`): the run records no date for
Yahoo's annual column, but it records Yahoo's `nextFiscalYearEnd`; one year before it is Yahoo's
latest completed fiscal year on Yahoo's calendar. Of 497 scored stocks, **6** differ from the filed
fiscal year by more than the reader's 10-day tolerance:

- **CCL, LEN, ADBE** (November years): fiscal 2026 has ended and its 10-K is not due until late
  January. Both sources are still on fiscal 2025 - the script's stated caveat case, not a mismatch.
  ADBE's Beneish is identical across the switch, which confirms it.
- **FERG, SKYD**: the fiscal-year changes of section 3. Beneish identical across the switch for both,
  so Yahoo's annual columns are on the same year the reader dates.
- **CLX: a real mix.** Read from the archived 11-30 raw fetch and today's run
  (`2026-12-30-clx-beneish-inputs.py`): Yahoo's annual lines are fiscal 2026 (Yahoo's own revenue for it
  was $6.720B); the filed revenue scored is fiscal 2025 ($7.104B) against fiscal 2024 ($7.093B).
  Recomputed with the engine's own function: Beneish **-2.456** as scored, **-2.424** with the revenue
  of the year the other lines are on. Across the switch CLX's 3-year growth reads 0.0% a year (fiscal
  2022 -> 2025) where Yahoo's page read -3.1% (2023 -> 2026), and its F-score rose 3 -> 4. Its composite
  rose 7.3 points (#483 -> #437) between the two pages, of which Momentum is +5.6 and Growth and Quality
  together +1.35 - the most the year mix can account for.

**Not decided here; a proposal for a second reader.** One stock, at most 1.35 composite points, at
#437; caused by a gap in the SEC's data that the page now discloses (section 3). A dated check is
possible but is an engine change (the fetch would record the date of Yahoo's annual column) that the
publish rehearsal cannot see, and its rule - leave the filed fiscal-year fields empty when the filed
year ends more than 10 days before Yahoo's, as the guard leaves a fragment empty - trades a year-old
figure for a missing one, which the screener elsewhere declines to do (the "Last fiscal year used"
route keeps a year-old statement and says so). The case for it is that a *mixed* formula is not a
year-old figure but a figure of no year at all. See section 6.

### 4b. ROIC reads the twelve months too, and barely notices

ROIC's invested capital deducts excess cash = min(cash - 2% of twelve-month revenue, 50% of cash).
With no twelve months the allowance is 0 and the cap decides. Across the switch, for the seven stocks
that lost EV/sales: CLX 0.1429 -> 0.1443, FERG 0.1572 -> 0.1599, APA 0.2577 -> 0.2586, the other four
unchanged (`2026-12-30-roic-without-twelve-months.py`) - and those moves include a new quarter. The
cap binds; nothing to change.

### 4c. Two tables of predecessor registrants, deliberately

Production now has `sec_fundamentals.PREDECESSOR_REGISTRANTS` (SYY, XOM - each entry cites the SEC
record) and backtest v2 has its side file (`facts_predecessor.parquet`, from the point-in-time
membership's CIK history). Two places hold the same kind of fact, which this project usually refuses
(row 0.8: one computation). Here it is the 2026-12-22 refusal's explicit design - production owns its
fetch, refreshed with `facts.parquet`, and the side file is in no production path - and both apply the
same admission rule (only filings made before the successor's first report). Kept as it is; noted so
a later session does not "discover" the duplication.

### 4d. A judgment that expired without anyone re-reading it

The Clorox gap was found on 2026-11-18 and recorded as "not followed further", correctly: that day
the only scored reader of the facts cache was `earnings_variability`, at weight 0. On 2026-12-10 the
revenue switch made that cache the source of four weighted metrics' inputs for every stock, and the
gap list was not re-read - so a stock has been scored on a year-old fiscal year for 20 days. **The
transferable rule: when a module becomes a scored reader of a data source, re-read that source's list
of known gaps.** The others on the 11-18 list are harmless today: Citigroup's twelve months are its
fiscal 2025 (its 2026 10-Qs are in no record), but it is a bank and the bank profile weights no revenue
metric; FirstEnergy's missing June 10-Q and Cardinal Health's missing May 10-Q fall inside periods the
twelve-month rule now reads from later filings (both have twelve-month and fiscal-year figures this
morning, quarters to 2026-09-30).

## 5. What it implies for each category

- **Valuation (22).** EV/sales is the only revenue reader. Four non-financial stocks lack it for want
  of twelve months, now each with a reason. The within-category share rule (kept 2026-12-16, its
  premise +0.57 for EV/sales) covers them.
- **Quality (22).** Beneish and two Piotroski signals read the filed fiscal year; for one stock (CLX)
  against a different year's other lines (4a). The 12-16 reopening conditions for the share rule
  (`2026-12-30-share-rule-reopening-conditions.py`): non-financial stocks without Beneish **6**
  (APA, HUM, ELV, LHX, CPT, VMRK; was 10, reopen above 25), and none within 0.77 points of the top-25
  cut (APA is #1, well above it). Not met.
- **Growth (13).** Revenue is 40 of its 100. The four changes restored it to DTE, XEL, AMZN, SYY and
  XOM and corrected NEE's and SRE's - the category the 12-16 note called "the one to watch if the
  outage lasts and the reader's gaps are not closed". They have mostly been closed. CLX's 3-year
  growth is a year old (4a).
- **Momentum, Risk, Revisions, Size, Investment.** No revenue input; untouched.

**Is the screener coherent after the fortnight?** Yes, and more so than on 12-16. Each of the four
changes was a *rule*, not a patch for a named stock: a concept admitted by a definition written before
the count (R1-R3), a fiscal year defined as what an annual report reports, and a registry table whose
entries cite the SEC and retire themselves. The reader that began as a stop-gap on 2026-12-10 now has a
concept family, a dating rule, a fragment guard and two registry rules, each with a test and a
measured check against an independent source. What it has not got is a check that its years line up
with the other source's - one stock today (4a). What the screener is betting on is unchanged: nothing
here moved a weight, and the composite's factor exposures moved by at most 0.0051 for any of the four
(the utility concept's Growth row, -0.0449 -> -0.0398; AMZN's within 0.0011, XOM's within 0.0003, by
each entry's own change-alone measurement; Sysco's entry measured none, its figures returning to
the 12-25 page's).

The switch-back bound (2026-12-10 entry) is unchanged: when Yahoo serves revenue again, the run is
judged by the continuity gate as it stands. The more the reader is relied on, the more that day will
move ranks for stocks like CLX in the *other* direction - which the input-churn caveat (section 2) will
say on each one.

## 6. Proposal

**Proposal status: OPEN** - record the date of Yahoo's annual statement column in the fetch
(`_stmt_date_annual`, display and provenance only) and, while the revenue switch is on, leave a stock's
filed fiscal-year revenue fields empty (with a sentence, as the fragment guard does) when the filed
latest fiscal year ends more than `filed_revenue.TOL` (10 days) before that date. Today: CLX alone
(the CCL/LEN/ADBE cases are excluded by construction, because the rule compares with the column
Yahoo served, not with its calendar). **For:** a formula mixing two years is a figure of no year, and
the guard's own premise ("the same fiscal year") is currently unchecked. **Against:** one stock, at
most 1.35 composite points at #437, already disclosed on its page; it trades a year-old 3-year growth
for none; it is an engine change the publish rehearsal cannot see. A second reader should decide;
**pre-written criterion if built:** on the first run under it, every stock it empties must be one whose
filed and Yahoo fiscal years differ by about a year in `2026-12-30-filed-vs-yahoo-fiscal-year.py`'s
sense *and* whose Yahoo annual column is dated after the filed year - and no stock's Beneish may move
except those.

## Not decided here

- **Reading the missing 10-K from the filing itself** (its XBRL instance in the EDGAR archive). It would
  close CLX's gap and Citigroup's at the source, and is a new parser of a new format in production for
  two companies. Not today; reopen if the SEC's record omits a third.
- Whether `NO_CURRENT_NOTE` / `NO_TWELVE_MONTHS_NOTE` should be silent for a bank whose profile weights
  no revenue metric (section 3, BNY). Cosmetic; true as written.

## Sources

None beyond the screener's own notes and the SEC's records; this is a synthesis of measured state, and
no methodology changed. The SEC records read: `https://data.sec.gov/submissions/CIK0000021076.json` and
`https://data.sec.gov/api/xbrl/companyfacts/CIK0000021076.json` (2026-12-30, through
`insider_activity.Edgar`). The notes: `research/2026-12-16-synthesis-filed-revenue-and-the-commodity-card.md`,
`research/2026-12-22-xom-revenue-under-its-former-registrant.md`,
`research/2026-12-26-which-concepts-are-revenue.md`, `research/2026-12-27-the-latest-fiscal-year.md`,
`research/2026-12-29-a-ticker-moved-to-a-successor-registrant.md`,
`research/2026-11-18-combined-filings-under-a-co-registrant.md`,
`research/2026-09-14-sell-discipline-and-hold-bands.md` (input churn, section 8.3).
