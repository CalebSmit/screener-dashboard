# Do the numbers the screener scores agree with the companies' own filings? (2026-10-14, owner-run)

**Question.** Every fundamental the screener scores comes from Yahoo Finance through `yfinance` -
a scraper of a website, which this week silently stopped serving one field (`dividendRate`, 402 of
501 stocks to 6; changelog 2026-10-14). A college investment club, or anyone else, is entitled to
ask how often the inputs are simply right. This note answers it for the main inputs by rebuilding
each one from the company's own XBRL filings and comparing. No returns are read (rule 4).

**Finding.** **The inputs are overwhelmingly right where they are comparable**: total assets agree
with the filing to within 0.5% for 99.8% of companies, operating cash flow 98.8%, equity 97.9%,
net income 94.3%, revenue 88.5% (92.7% within 2%). Nearly every larger disagreement examined has a
definitional cause - bank and broker revenue, profit attributable to minority interests, revenue
net of excise taxes - not a wrong number. **The one input that is materially different by
construction is capital expenditure**, and it feeds free-cash-flow yield, the heaviest metric in
the composite (45% of Valuation, 9.9 points): Yahoo's "Capital Expenditure" adds purchases of
intangibles and, for companies with a finance arm, the vehicles and equipment bought to lease out.
For the published top 25 that changes nothing that matters (at most 0.5 composite points); for a
handful of companies it changes a great deal (GM's free-cash-flow yield 0.3% against 8.0%). That is
a methodology question, queued with a precise statement below. **Nothing was changed tonight.**

---

## 1. Method

`research/measurements/2026-10-14-yahoo-vs-sec.py`, on the run published 2026-10-14 02:00 and the
SEC `companyfacts` cache of 2026-10-09 (`data/sec/pit/facts.parquet`, 502 companies, refreshed
weekly by the run - `sec_fundamentals.refresh_companyfacts`).

- **The Yahoo side** is exactly what the run scored with: `stock_detail[t].inp` in the published
  payload, with `asof` giving the quarter each statement ends.
- **The SEC side** is rebuilt for that same quarter from the company's own tags: a trailing-twelve-
  month flow is the fiscal year if the quarter ends one, otherwise year-to-date + prior fiscal year
  - prior year-to-date (how a 10-Q's cumulative columns combine); a balance is the instant value.
- **Each figure is taken as first filed.** The first version took the latest filing and was wrong
  for FIX: its Q1 2026 10-Q tags the quarter's revenue ($1.83B) with fiscal 2025's dates, which made
  the rebuilt trailing revenue $4.0B against Yahoo's (correct) $11.2B.
- **Revenue takes the largest revenue concept a company reports at that date**, because the others
  are components (Camden's `RevenueFromContractWithCustomer...` is its $12.6M of non-rental income).
- **Not compared** (about 15-20% of stocks per field, more for gross profit): the quarter is newer
  than the weekly cache, a prior-year column is missing, or the company uses a tag outside the
  cached set. These are gaps in the check, not findings about the data.

## 2. Results

| Input | Compared | Within 0.5% | Within 2% | Within 10% | Over 10% |
|---|---|---|---|---|---|
| Total assets | 426 | 99.8% | 99.8% | 100.0% | 0 |
| Operating cash flow | 411 | 98.8% | 99.3% | 99.8% | 1 |
| Equity | 426 | 97.9% | 98.6% | 99.5% | 2 |
| Net income | 421 | 94.3% | 95.7% | 98.3% | 7 |
| Gross profit | 156 | 94.2% | 95.5% | 98.7% | 2 |
| Revenue | 410 | 88.5% | 92.7% | 96.8% | 13 |
| Capital expenditure | 343 | 79.9% | 83.4% | 86.6% | 46 |

**What the disagreements over 10% are** (excluding capex; from the filings' own tags, not a
separate reading of each 10-Q):

- **Financials' revenue (MTB, IBKR, BX, RJF; NDAQ's and CBOE's gross profit).** Banks, brokers and
  exchanges report several "revenue" lines - gross of interest expense, net of it, or net of
  routing fees - and Yahoo's choice differs from the tag. The screener does not use revenue for
  banks' valuation (they score on P/B), but revenue growth applies to them.
- **Minority interests (IBKR, FCX, CF, SPG, IVZ net income; AT&T equity).** The filing's
  `ProfitLoss` includes profit belonging to minority holders; Yahoo reports what belongs to common
  shareholders, which is the right figure for per-share valuation. Yahoo is right; the rebuild
  falls back to the wider tag where the narrower one is missing.
- **Excise taxes (MO, BF-B).** Revenue net of excise taxes (Yahoo) against gross (the tag).
- **Three-quarter annualisation (BRK-B revenue).** The screener itself annualises three quarters by
  4/3 when Yahoo is missing one (`_stmt_val_ltm`, `partial_labels`) - the $428,529,333,333.33 gives
  it away. Documented behaviour, flagged as approximate in the run.
- **Not yet explained:** RSG, HAS, APTV, WMB and DD revenue (11-21%), VMRK and BRK-B net income,
  VMRK equity, COIN operating cash flow. Each needs a look at the filing itself; until then they
  are disagreements, not errors on either side.
- **Explained 2026-10-15 (owner-run), from each company's own revenue tags for the same quarters:**
  **WMB** - Yahoo's $12.204bn is the filing's `Revenues` exactly; the check's "largest revenue tag"
  rule picked the larger contract-revenue tag. **RSG** and **HAS** - Yahoo equals the filed
  contract-revenue tag exactly; the `Revenues` tag is the larger, gross figure. **APTV** - both tags
  agree with each other; the gap is the check's first-filed rule against restated quarters.
  **BF-B** - net of excise tax (as MO). **DD - a real data defect, now fixed:** the source derived
  Q4-2025 revenue as the restated year less the un-restated nine months (-$1.871bn), so the screener's
  trailing revenue read $4.70bn against ~$6.99bn filed. The fetch now rejects a quarterly statement
  with a negative-revenue quarter in its window and uses the annual statements (METHODOLOGY_CHANGELOG
  2026-10-15; 1 company of 503 affected, measured live).
- **The check's revenue rule changed the same day** (`sec_crosscheck.sec_value(near=...)`): revenue is
  compared with the company's filed revenue line *nearest* the run's figure, not the largest line -
  which a corrupted figure still fails, because it matches no line the company filed. On the run of
  2026-10-15: within 0.5% **363 -> 371 of 410** (88.5% -> 90.5%), over 10% **13 -> 8**. The eight:
  MO (excise tax), MTB / IBKR / BX (financials' several revenue lines), BRK-B (three quarters
  annualised), CPT (Yahoo's statement a quarter stale), DD (fixed from the next run) and **APTV - a
  second restatement case, not fixable from Yahoo alone.** Aptiv's trailing revenue of $18.725bn is
  the post-separation Q2-2026 ($3.274bn) plus three pre-separation quarters ($5.086bn, $5.153bn,
  $5.212bn); its own Q2 10-Q restates Q1-2026 to $3.032bn. No quarter is negative, so the fetch's
  rule cannot see it; the filing check does, and Aptiv's Data Provenance panel already says its revenue
  differs from the filing. A general fix would read the filings inside scoring, which is a separate
  decision (scoring deliberately never reads the weekly SEC cache) - left as a finding.

**So: no evidence tonight of Yahoo serving a wrong number for any comparable input**, which is the
reassuring result - with the honest qualifier that the check covers the inputs that have a clean
XBRL counterpart, and the cache is up to a week behind.

## 2b. Share counts and market value

`research/measurements/2026-10-14-shares-vs-sec.py`. Market value feeds enterprise value, earnings
yield, free-cash-flow yield and the size tilt, so it is checked as scoring uses it: market value /
price (the share count Yahoo's market value implies) against the latest filed weighted-average
diluted shares, for the 486 stocks with a filing from the last nine months.

- **Within 5% for 91.8%**; 22 over 10% apart, 13 over 25%.
- **Every gap over 10% examined has a cause other than a wrong market value:** splits after the
  filed quarter (KLAC 10-for-1 on 2026-06-12, MNST 2-for-1 on 2026-08-11, APH 2-for-1 on
  2026-09-03 - Yahoo has applied them, the filed counts predate them); partnership-unit structures
  where market value counts every economic unit and the filing only the listed class (IBKR, TKO,
  BX, CVNA); and two filers' own tagging errors (MCD's count tagged ~1,000,000x too small, WAT's
  1,000x too large).
- **The three 2026 splits are handled consistently downstream**: trailing EPS matches net income
  over shares, analyst targets sit near the post-split price, and the 90-day estimate revision
  compares post-split figures with split-adjusted ones (KLAC fy1 EPS 5.44 against 5.17 ninety days
  earlier, a 0.15% revision). The split-scale guard (CLAUDE.md row 1.5) is doing its job.
- Yahoo's *displayed* share count (Company Snapshot) is per share class for multi-class companies
  (GOOGL 5.87B of 12.3B); market value is the whole company. Display only - nothing scores it.

This check now runs in the data loop's health note beside the others, with its own attention line
(60 stocks over 10%, about three times that day's resting count).

## 3. Capital expenditure: one definition, large effects for a few companies

The screener's free cash flow is operating cash flow minus Yahoo's `Capital Expenditure` row
(`factor_engine.py` around line 1201), and `fcf_yield` = FCF / enterprise value. A probe of
Yahoo's quarterly cash-flow lines (2026-10-14) shows the row is a **sum**:

| Company | Yahoo capex | of which PP&E | of which the rest | The rest is |
|---|---|---|---|---|
| GM | $22.6B | $8.8B ("reported") | $13.8B | vehicles bought for GM Financial's leases |
| BSX | $2.7B | $0.9B | $1.8B | purchases of intangibles |
| DE | $4.0B | $1.2B (filed) | $2.8B | equipment on operating leases (John Deere Financial) |
| MA, NTRS, FICO | $1.46B, $0.75B, $41M | $0.7B, $84M, $6M | about half or more | capitalised software |

`research/measurements/2026-10-14-capex-definition.py` rebuilds FCF yield with capex = the PP&E
purchases each company files, for the same period, on 337 stocks with both:

- Yahoo's capex exceeds filed PP&E by more than 10% for **45** stocks, by more than a third for **25**.
- FCF yield moves more than 0.5 points for **17** stocks, more than 1 point for 10, more than 2 for 4.
- The sector percentile of FCF yield moves more than 10 points for **14** stocks and more than 25
  for 3: **GM 10th -> 90th** (yield 0.3% -> 8.0%), **DVN 23rd -> 69th**, **BSX 15th -> 59th**. At
  FCF yield's weight (0.099 of the composite) the largest composite move is 7.9 points.
- **Of the published top 25, 17 were compared; none would move by more than 0.5 composite points.**

**It cuts both ways, so neither source is "the right one".** For EXR (a REIT) the filed
`PaymentsToAcquireProductiveAssets` includes buying properties ($438M) where Yahoo's capex is $20M:
there the filed tag is the one inflating capex.

**The question this leaves, for a Monday:** what should capital expenditure in a free-cash-flow
yield include? Three candidate rules, each with a practice behind it that needs reading rather
than recalling: (a) PP&E only - the narrow reading of the cash-flow line; (b) PP&E plus capitalised
software - the economic reading, since companies that capitalise development would otherwise look
better than ones that expense it; (c) consolidated, including a finance arm's lease assets - which
matches the consolidated enterprise value in the denominator. The screener today is (c) with
intangible purchases on top, by accident of which Yahoo row it reads. Whatever the answer, it
should be a written choice with a source, not the row that happened to be there. Queued as
`plan/factor-lab.md` question 6.

## 4b. Two checks that came back clean, and one small gap

- **Revenue growth compares like with like, including across spin-offs.** The worry was that after
  a spin-off the latest quarter would be set against last year's larger, pre-spin quarter.
  `research/measurements/2026-10-14-revenue-growth-same-basis.py` rebuilt the year-ago quarter as
  re-presented in the latest filing for 394 stocks: for all 8 whose year-ago quarter was restated
  by more than 5% (DD -46%, APTV -39%, IFF -31%, OXY, BDX, MLM, HON, IP), the scored growth equals
  the same-basis growth exactly - Yahoo serves the re-presented quarter. The 5 gaps over 10 points
  with no restatement (CPT, PEG, VST, NTRS, EQT) are revenue-definition cases like those above.
- **Three-quarter annualisation is rare and mostly harmless**: 4 stocks (BRK-B, V, COST, GIS). For
  BRK-B it is material - revenue 10% high, net income 15% low against the filed twelve months -
  and the filed quarter that Yahoo is missing is in the SEC cache. Filling it from the filing
  instead of multiplying by 4/3 is a small, well-defined data fix for a later session (it changes
  inputs, so it needs a changelog entry).

## 3c. When the source is behind: fall back to the filings, stock by stock? Measured: no (2026-10-15)

On the run of 2026-10-15, **32 of 501 stocks were scored a quarter behind their own filings**, 16 by
more than 70 days (AMZN, BAC, BA, BNY, TFC ...): the source lists the newer quarter as an empty
column (`research/measurements/2026-10-15-statement-lag.py`). The obvious repair - score those stocks
from their filings (`pit_record`) - was measured before anyone built it
(`research/measurements/2026-10-15-staleness-stakes.py`, 30 of the 32 rebuildable):

| The same 30 stocks, each rescored with everyone else unchanged | Median rank move |
|---|---|
| The **freshness gain**: filings as of the stale quarter -> filings as of the run date | **17.5** places (a third move 25+; CPRT 113, BAC 89; MU 28th -> 2nd) |
| The **definitions cost**: the source -> the filings, for the *same* quarter | **20.5** places |
| Both together: the source as served -> the filings as of the run date | 44 places |

**So a per-stock fallback would add more noise than it removes**: the definitional gap between the
source and the filings (the composite agrees at 0.88 across the universe, `research/2026-10-15-pit-record-validation.md`)
is as large, stock for stock, as a quarter of staleness. Mixing two sources inside one cross-sectional
ranking also breaks what a percentile means. The two coherent options are one source for every stock
(a far larger decision, which the filings could support - section 2 of the validation note) or the
source for every stock with the lag **disclosed**, which is what ships: Data Provenance says "A period
behind the filings" and the morning health note counts the ones over 30 days old. Not proposed.

## 4. What this suggests building

**Built the same night (2026-10-14):** the standing check below runs in the data loop's health
check, and each stock's Data Provenance panel now says which of its inputs agree with its own
filing - "Checked against the company's own SEC filing for the same quarters: total assets,
equity ... agree within 2%; revenue (83%) differs from it", with the usual reasons for a
difference. 427 of 501 stocks carry the check on the run of 2026-10-14. The panel used to end
"it cannot check that they are true"; for those stocks that is no longer the whole story.

**A standing check of the inputs against the filings, in the data loop.** The dividend outage was a
field vanishing; the next one could be a field changing scale or meaning, which the
availability check added on 2026-10-14 cannot see. Measured tonight, a healthy run has **0** total-
assets disagreements over 10% and **1** operating-cash-flow one. A loop note when either count
jumps (say, above 10 stocks) would catch a mis-scaled field the morning it appears. It should be a
**note, not a gate**, until a few weeks of counts show its normal range - the precedent the health
gate's weight-0 rule follows - and it needs no network: the cache is already refreshed weekly.

## 5. The check's normal range, measured (2026-11-02, owner-run evening)

Every data-run log carrying the check's line, stocks disagreeing with the filing by **over 10%**
(read from `logs/datarun-*.log`; the ATTENTION line's pre-registered bar is 25, and 60 for market
value):

| Field | Runs | Min | Median | Max |
|---|---|---|---|---|
| total assets | 11 | 0 | 0 | 0 |
| equity | 11 | 2 | 2 | 2 |
| operating cash flow | 11 | 1 | 1 | 3 |
| net income | 11 | 6 | 6 | 11 |
| revenue | 11 | 7 | 8 | 9 |
| market value / price vs filed shares | 11 | 20 | 22 | 22 |

Eleven runs, 2026-10-19..11-02, spanning two refreshes of the weekly SEC cache (the 11-02 run is the
first after the 10-30 refresh, which is where every count except total assets and equity moved).
The ATTENTION line never fired. Counts are near-constant between refreshes because the statements
on both sides change only when a company files.

**What this settles, and the promotion rule, pre-registered here so a later session does not pick
it after seeing a number:** total assets, equity and operating cash flow sit at 0-3 against a bar
of 25 - an order of magnitude of headroom - and net income and revenue at 6-11. That is two weeks,
not the "few weeks" this section asked for, and only two cache refreshes, so **nothing is promoted
tonight**. On the first data run on or after **2026-11-16** (four cache refreshes), a session
re-runs this table; if total assets, equity and operating cash flow have each stayed at or below
**5** on every run, those three - and only those three - become a gate at the existing bar of 25
(a run with more than 25 stocks over 10% on any of them is discarded, like the health check's
other source-outage rule). Net income and revenue stay notes: their counts move with filing
season and with real definitional differences (`DECISIONS.md` 0.14). Market value stays a note at
60. If any of the three exceeds 5 before then, the rule is not met and the note says why.

## 6. The pre-registered re-run (2026-11-17, 06:00 session): the rule is NOT met, and the reason is ours

Section 5 committed to re-running its table on the first data run on or after 2026-11-16 and to
one rule. Re-run from every `logs/datarun-*.log` still on disk that carries the check's line
(`research/measurements/2026-11-17-filing-crosscheck-range.py`; 18 runs, 2026-10-30..11-17 - the
logs before 10-30 have been pruned, so the first eight of section 5's eleven runs are represented
by section 5's own table), stocks over 10% from the filing:

| Field | Runs | Min | Median | Max |
|---|---|---|---|---|
| total assets | 18 | 0 | 0 | 0 |
| equity | 18 | 1 | 1.5 | 2 |
| operating cash flow | 18 | 1 | 10 | **10** |
| net income | 18 | 6 | 17 | 18 |
| revenue | 18 | 8 | 11 | 12 |
| market value / price vs filed shares | 18 | 0 | 19 | 22 |

(Market value's minimum of 0 is the 2026-11-09 run, when the check compared nothing -
`CLAUDE.md` settled row "gates".)

**Verdict, applied as written:** total assets (max 0) and equity (max 2) stayed at or below 5 on
every run. **Operating cash flow did not**: 1, 3, then **8 on 2026-11-03, 9 through 11-09 and 10
on every run since 11-10**. The rule required all three, so **nothing is promoted to a gate.**

**Why it moved - measured, not inferred.** For nine of today's ten the source's quarterly
cash-flow statement carries 2026-09-30, 2026-03-31, 2025-12-31, 2025-09-30, 2025-06-30 - **the
June 2026 quarter is absent** (`research/measurements/2026-11-17-ocf-off-the-filing.py`, a live
fetch of all ten). Four quarters cannot be summed; the fiscal year cannot be rolled forward,
because the stub after it is not consecutive; no three adjacent quarters exist to scale; so the
fetch reads the annual statement, correctly. But it dated the figure by the quarterly statement's
newest column, so this check compared **fiscal 2025 with the filed twelve months to 2026-09-30**.
The disagreement is real - the page's figure for those stocks is three quarters old - but it is
not the source disagreeing with the filing about the same period, which is what this check
exists to count. Across the run: 15 of 418 stocks on operating cash flow and 17 of 427 on net
income (`research/measurements/2026-11-17-annual-figures-under-a-quarterly-date.py`).

The tenth is a different thing and a genuine source error: **DexCom's quarterly column for
2026-09-30 holds $1.120bn, which is the nine months to that date** (its 2025-09-30 column holds
$1.147bn likewise). Summed as a quarter it gives $2.209bn; replacing it with the quarter it
implies ($1.120bn - $0.526bn - $0.269bn = $0.325bn) gives **$1.414bn, the filed figure to the
dollar**. DexCom ranked 8th on the 2026-11-17 run. Not acted on today: a detector for a
cumulative figure in a quarterly column needs its false-positive rate measured across the
universe first, and scoring may not read a filing to find out.

**What shipped the same morning:** the statement dates are now those of the statement the
figures were read from, and the stock's page says when that is the annual one
(`METHODOLOGY_CHANGELOG.md` 2026-11-17). This check reads `asof`, so from the next run it compares
those stocks' fiscal year with the same fiscal year.

**The promotion question, re-registered before any post-fix count exists:** on the first data run
on or after **2026-12-15** (four further weekly cache refreshes), re-run the script above over the
runs from **2026-11-18** onward only. If total assets, equity and operating cash flow have each
stayed at or below **5** on every one of those runs, those three - and only those three - become a
gate at the existing bar of 25. The bar, the fields and the window are section 5's; only the start
date moves, to the first run made with the corrected dates. If operating cash flow is still above
5, say which stocks and why before proposing anything else.

## 7. What the check cannot see (2026-11-18, 06:00 session)

Added for whoever applies section 6's rule on 2026-12-15. **The rule is not changed.**

On 2026-11-18 the SEC cache was rebuilt the same morning ("0 days old") and **20 of 499 scored
companies had no 10-K or 10-Q in it filed in the last 165 days** - fourteen utilities, five REITs
and Citigroup, nineteen of them last filed between 2026-04-23 and 2026-05-08. The check compares
no field at all for 15 of the 20. The gap is in the SEC's `companyfacts` record itself: asked
directly, Regency Centers' carries no fact of any kind filed after 2026-05-04 and Citigroup's
nothing from a 10-Q in 2026 (`research/measurements/2026-11-18-filings-the-sec-cache-does-not-hold.py`,
`--ask REG C`). Why was not established.

So the section-2 agreement rates are rates **among the companies the SEC's record covers**, and a
gate built on this check cannot fire for those twenty. The health line now prints the count every
morning (`sec_crosscheck.no_recent_filing`; the 165-day bar is the filing calendar's - two
periodic filings are never more than about 142 days apart - plus two weeks), and the brief's row
carries it. It is a count, not an ATTENTION line: it read 20 on its first morning. A session
promoting the three fields should state the denominators beside the decision (total assets:
440 of 499 that morning) and say whether twenty unseeable companies changes it.
`research/2026-11-18-synthesis-what-the-screener-knows-about-its-inputs.md` section 5.

**Same day, 13:00 session - the cause, and 19 of the 20 recovered.** The SEC holds a jointly filed
report's facts under one of the other registrants on it since mid-May; the weekly refresh now
follows them there (`research/2026-11-18-combined-filings-under-a-co-registrant.md`). On the
rebuilt cache the count is **1** (Citigroup) and total assets compares **459 of 459** within 0.5%,
from 440 of 440. **The rule in section 6 is still not changed**, but its window (runs from
2026-11-18) now has one run on the old cache and the rest on the new: the denominators step up by
up to 19 on 2026-11-19, and a count over 10% that rises that day should be read against that
before it is read as drift. On the rebuilt cache, against the 2026-11-18 payload, the three
fields' counts over 10% are unchanged: total assets 0, equity 1, operating cash flow 1.

## 8. The re-registered re-run (2026-12-15, 06:00 session): the rule is MET, and the three are a gate

Section 6's rule, applied as written to the runs from 2026-11-18. Two sources, because `logs/`
keeps about two weeks and the oldest log carrying the check's line is 2026-11-30's:

- **2026-11-30 .. 2026-12-15, 17 runs, from the logs** (`research/measurements/2026-11-17-filing-crosscheck-range.py`):
  total assets **0** over 10% on every run (of 456-459 compared), equity **1** (457-460), operating
  cash flow **1** (443-446).
- **2026-11-18 .. 2026-11-30, 10 published runs, rebuilt** (`research/measurements/2026-12-15-filing-crosscheck-gap-runs.py`):
  each data commit's payload, all three shards folded back, against today's SEC cache with every fact
  filed after the run's day dropped. Total assets **0** (456 compared), equity **1** (457), operating
  cash flow **1** (442-443) on every one. This is a rebuild, not the logged line: the cache is a later
  download. The committed morning briefs for the same days carry the logged "within 0.5%" counts and
  agree with it - total assets n/n within 0.5% on every brief 11-18..11-30 (so 0 over 10%), operating
  cash flow (n-1)/n (so at most 1). The briefs never carried equity; for it the rebuild is the record.

| Field | Runs | Max over 10% | Bar |
|---|---|---|---|
| total assets | 27 | **0** | 5 |
| equity | 27 | **1** | 5 |
| operating cash flow | 27 | **1** - DexCom on every run, the year-to-date column of `research/2026-11-17-ytd-in-a-quarterly-column.md` | 5 |

**Verdict: met.** Total assets, equity and operating cash flow - and only those three - are now a
gate at the existing bar of 25 (`check_run_health.CROSSCHECK_GATE_FIELDS`, built the same session):
a run with more than 25 stocks over 10% on any of them **fails the health check and is discarded**,
like the other source-outage rules. Net income (5 today) and revenue (14) stay ATTENTION notes, and
market value stays a note at 60. A check that cannot run (no cache, an exception) is still a note:
it never refuses a run.

**The denominators, as section 7 asked:** on the 2026-12-15 02:29 run total assets was compared for
458 of 498 scored stocks, equity 459, operating cash flow 445; **2** stocks had no 10-K or 10-Q in the
cache filed in the last 165 days (20 on 2026-11-18, before the co-registrant fix). The gate cannot
fire for stocks it does not compare - about 40 on total assets, mostly banks and companies whose
statement dates do not line up with a filed period - and the bar of 25 is 5% of the ~460 it does.
That does not change the decision: the gate exists for a source changing a field's scale or meaning
across the universe, which would show in the ~460, and its headroom is 25 against a resting 0-1.

**What would make it wrong:** a field the source serves correctly but the filings tag differently
for a whole sector at once (a new XBRL taxonomy year, say). The resting counts have not moved across
eight cache refreshes since 2026-10-14; if one does, the move is to read which stocks and why before
the next run, never to raise the bar.

## Sources

- SEC EDGAR `companyfacts` for each company, cached 2026-10-09 (`sec_fundamentals.py`).
- Yahoo Finance via `yfinance`: the run's own inputs (published payload), and a quarterly cash-flow
  probe of BSX, GM, FICO, DE, MA and NTRS on 2026-10-14 (`Capital Expenditure`, `Purchase Of PPE`,
  `Purchase Of Intangibles`, `Capital Expenditure Reported`).
