# Revenue from the companies' filings while Yahoo serves none: measured on the ranking (2026-12-08)

**Proposal status: ACCEPTED 2026-12-09 (13:00 session, section 9.5)** - read every stock's revenue from its SEC filings while Yahoo serves no "Total Revenue" for the universe. Conditions 1 and 3 accepted by the second reader (section 9); condition 2 met by section 9.3's one revised guard, run unchanged by a third session: G1, G2 and G3 all pass (CPT, MTB, HBAN caught; 0 false alarms; C1-C3 hold). **Build in progress** - section 9.5 lists its steps and which are done.

*Owner-run session, 2026-12-08 (late evening). The fourth route for the revenue outage, and the first
that is not a stand-in from Yahoo. It is the research option (b) of the owner's 2026-12-14 decision
names (`OWNER_FOCUS.md`, 2026-12-08 item); it turns out to be a third option, not a way of waiting.
Read `research/2026-12-08-yahoo-stopped-returning-total-revenue.md` first: this note continues it.*

## 1. The question, and why it is not the question the first three routes were asked

Yahoo's statements have carried no "Total Revenue" row since the 02:00 run of 2026-12-08; it was
still absent at 22:29 CST that evening (`financials` and `quarterly_financials` for AAPL, MAR, JPM,
MRNA), and both the 02:00 and the 18:00 data runs were refused. Three other figures Yahoo still
serves were each asked one question - *is this yesterday's number?* - and judged by one bar, 98% of
stocks within 0.5% on four horizons. Operating Revenue: 86%. The quoteSummary modules: 73-83%.
Refused, correctly: a stand-in that is a different number for one stock in seven is not a stand-in.

One more fact from tonight belongs with those. **`info["totalRevenue"]` is no longer the old figure
either**: for Marriott it reads $7.58bn, which is the Operating Revenue (0.27 of the $26bn total),
not the trailing Total Revenue the first note took it for from Apple alone. So that route would not
have restored `ev_sales` cleanly, and it is closed too.

The filings cannot pass the stand-in bar and were never going to: a rebuild from SEC XBRL agreed
with Yahoo's revenue within 0.5% for 88.5% of companies when it was first measured
(`research/2026-10-14-yahoo-vs-sec.md`), for definitional reasons that note lists. The first revenue
note said what follows from that (section 5): scoring revenue from filings "is a change of input
definition ... needs its own note with a criterion written first". **So the question here is
different: not "is it yesterday's number" but "if the screener read revenue from the filings, would
the ranking be the ranking?"** Three of the four revenue metrics are growth rates and index ratios,
in which a consistent difference of definition cancels; only EV/sales reads the level.

## 2. What was measured

`research/measurements/2026-12-08-filed-revenue-rescored.py`, output in the `.json` beside it.

**The rule - nothing chosen tonight.** `pit_record.statement_fields(facts, ticker, "2026-12-07")` as
it stands on `main`: the research engine's reading of the filings, written in October and used for
176 months. For revenue it takes, per period, the largest of six us-gaap revenue tags. Its nine
revenue fields replace the same-named fields of the published 2026-12-07 run's raw fetch
(`runs/d6b47dd892a7`); the two Beneish revenue fields take its fiscal-year figures, as the live fetch
fills them. A field the filings do not give is left empty, never filled from Yahoo. Everything else
in every record - prices, every other statement line, analyst data - is the run's own.

**The comparison - one day, one thing changed.** Three rankings of the same day:

- `base`: the run's own metrics;
- `filed`: the same, with every metric that reads revenue recomputed from the swapped records;
- `none`: the same, with the revenue fields empty - what the two refused runs scored.

Eight metrics read a revenue field (found by emptying the fields and seeing what moved): the four
the health check named, plus `roic`, `piotroski_f_score`, and the unweighted `operating_leverage` and
`operating_margin`.

**Controls, both exact.** K1: `compute_metrics` on the run's unmodified raw records reproduces the
run's own `01_raw_metrics` on all eight - 0 rows differing. K2: the research engine's `rank_month`
on the run's metrics reproduces the run's `05_final_scored` - 499 ranked, largest composite
difference 0.0, 0 ranks differing. (K2 as first written failed, 502 ranked against 499, before any
comparison had run: the live run sets aside the second share-class lines FOX, GOOG and NWS, and the
control now does what the run did, from the run's own `share_classes.json`.)

**The criterion** was committed with the script (`198799a`, 22:33 CST) before the comparison ran.
Filed revenue is worth proposing only if all three hold for `filed` against `base`:

- **C1, coverage**: each of the four weighted revenue metrics has a value for at least 95% as many
  stocks as before.
- **C2, the ranking moves no more than an ordinary day does** - the five day-to-day changes of
  12-01..12-07 the 06:00 session measured: Spearman >= 0.993, new top-25 names <= 2, top-25 names
  falling below 40: none, median rank move <= 7, 90th percentile <= 26.
- **C3, no sector is hit harder than the alternative hits everyone**: median rank move <= 15 in each
  of the eleven sectors (publishing without the four moved the median stock 15 places).

Failing any meant REFUSED, with no threshold revisited and no second rule for choosing the revenue
line tried as a near miss.

## 3. Result: all three hold

| | `filed` against `base` | Needed | `none` against `base` |
|---|---|---|---|
| Spearman of composites | **0.9989** | >= 0.993 | 0.9838 |
| New names in the top 25 | **2** (EOG, ES) | <= 2 | 3 (EOG, GDDY, NUE) |
| Top-25 names now below 40 | **0** | 0 | 0 |
| Median rank move | **2** | <= 7 | 13 |
| 90th percentile rank move | **6** | <= 26 | 43 |
| Largest single move | 60 (TFC) | - | 95 (SBUX) |
| Worst sector's median move | **4** (Consumer Staples) | <= 15 | 22 (Utilities) |

| C1, coverage | Before | With filed revenue | Share |
|---|---|---|---|
| `revenue_growth` | 499 | 489 | 98.0% |
| `revenue_cagr_3yr` | 498 | 483 | 97.0% |
| `ev_sales` | 451 | 442 | 98.0% |
| `beneish_m_score` | 420 | 412 | 98.1% |

**C2 passes at its bound on one of five parts**: two new top-25 names, where two is the most an
ordinary day brought. Every other part passes with room. Read it as "inside an ordinary day", not
"indistinguishable from no change".

The `none` column is the same-day version of the 06:00 session's measurement (which compared across
a day of prices and found 0.980, 5 names, median 15): publishing without revenue reshuffles the
ranking about **six times** as much as reading it from the filings, by the median move.

**And as a stand-in it fails, as expected** - reported with the bar unchanged so the four routes can
be read side by side:

| Within 0.5% of Yahoo's Total Revenue | Yahoo had | Filings have | Within 0.5% | Share | Over 10% |
|---|---|---|---|---|---|
| Latest fiscal year | 503 | 489 | 442 | **87.9%** | 14 |
| The year before | 503 | 490 | 439 | **87.3%** | 13 |
| Three years before | 501 | 488 | 437 | **87.2%** | 18 |
| Trailing twelve months | 502 | 485 | 384 | **76.5%** | 23 |

Five sectors are under the 90% floor on every horizon: Financials (57-71%), Energy (62-67%),
Utilities (47-77%), Real Estate (66-87%) and Consumer Staples (63-88%). So the levels disagree about as often as Operating Revenue's did - and the ranking
does not care, because where a company's filed revenue is a wider or narrower line than Yahoo's it
is the same wider or narrower line in every period, and three of the four metrics are ratios of one
period to another.

## 4. What the ranking-level result hides: per-stock figures that are wrong

The criteria were about the ranking. The page prints each stock's own numbers and shows the
equation behind every metric (`CLAUDE.md` rows 0.8 and 0.8c), so a build is held to a second
standard the criteria did not test. Three kinds of stock fail it, all counted in the `.json`.

**(a) A filed figure that is not the company's revenue at all.** The six tags do not always contain
the top line, and "the largest of what is there" then returns a fragment:

| | Filed / Yahoo, latest fiscal year | |
|---|---|---|
| Camden Property (CPT) | 0.008 | the only one of the six it files is a $13m contract-revenue line; its $1.57bn of rental income is tagged outside them |
| M&T Bank (MTB) | 0.172 | contract (fee) revenue, $1.66bn; its `Revenues` tag stops at 2023 |
| Huntington (HBAN) | 0.192 | contract (fee) revenue, $1.56bn, the only one of the six it files |
| Fifth Third (FITB) | 0.073, three years back only | not looked at |
| Interactive Brokers (IBKR) | 0.607 | `RevenuesNetOfInterestExpense`, $6.2bn; Yahoo's $10.2bn is before interest expense |

(Checked in the cached facts for each, latest fiscal year.) Camden's EV/sales on such a figure would
be more than 100 times its real one, printed on its page.

**(b) A wider or narrower line, consistently** - 33 stocks differ from Yahoo by more than 10% on at
least one horizon; beside the five above, most sit at 1.1-1.4 times in every period: Brown-Forman
1.27-1.29 and Altria 1.14-1.21 (the filed line includes excise taxes, Yahoo's is net of them),
Williams 1.20-1.62 (Yahoo's figure is the filing's `Revenues` to the dollar and "the largest" picks
the bigger contract-revenue tag), Republic Services 1.14-1.16 and Hasbro 1.14-1.15 (the reverse:
Yahoo's is the contract-revenue line and `Revenues` is their gross figure) - all four explained on
2026-10-15 in `research/2026-10-14-yahoo-vs-sec.md` - and Blackstone 1.16-1.21, Raymond James
1.17-1.27. For these the growth metrics are sound and EV/sales is 12-30% low. Which line is *right*
for each is the question that note left partly open; nothing here settles it.

**(c) Revenue for a different period from the rest of the statement.** The filings cache is
refreshed weekly, and companies file on their own calendar:

| Filed revenue quarter against the quarter Yahoo's statement was for | Stocks |
|---|---|
| The same quarter | 444 |
| The filings are a quarter **ahead** (Yahoo had not yet picked up the 10-Q: WMT, TGT, CRM, ADI ...) | 32 |
| The filings are a quarter **behind** (ES, PEP, PCG, WMB ...) | 12 |
| Further behind (Citigroup, 273 days) | 1 |
| No filed revenue quarter with its year-ago pair (COST, TFC, XEL, AZO ...) | 12 |
| No filed record (RKT, SN) | 2 |

For 45 stocks, then, revenue and the other statement lines would describe different quarters. The
revenue-only metrics are unharmed (growth is growth, a quarter fresher or staler); Beneish mixes a
revenue year with another year's receivables and costs for the handful whose fiscal year turned over
between the two sources (Analog Devices' "latest fiscal year" reads 1.377 times Yahoo's, most likely
the next fiscal year's figure; not checked further).

None of (a)-(c) moved the ranking outside an ordinary day. All three would put a number on some
stock's page that a reader checking it against the company's report would find wrong or mismatched.

## 5. The two earlier refusals this has to answer

**`research/2026-10-14-yahoo-vs-sec.md` section 3c (2026-10-15)** refused a *stock-by-stock*
fallback to the filings for stocks whose Yahoo statement was a quarter behind: the definitions cost
(20.5 places, median, for the stocks swapped) was as large as the freshness gain, and "mixing two
sources inside one cross-sectional ranking also breaks what a percentile means". It named the
coherent alternative itself: "one source for every stock (a far larger decision, which the filings
could support)". This proposal is that alternative for one field: **every** stock's revenue from the
filings, or none - never Yahoo for some and filings for others. The 20.5 places was the cost of
swapping a whole statement for 30 stocks while 470 stayed put; swapping one field for all 499 costs
a median of 2, because every stock's percentile is then taken among figures defined the same way.

**`research/2026-11-30-a-hole-in-the-quarterly-series.md` section 10** refused patching a hole with
the source's trailing statement because the replacement was a different thing from what it replaced
on several lines, and the criterion had not said which line. Here one line is replaced, the
criterion named the metrics it reads, and the comparison is on the ranking those metrics produce.

**What it does mix, and should be said plainly:** sources *within* a stock. EV/sales would divide
Yahoo's enterprise value by filed revenue; Beneish would set filed revenue beside Yahoo's
receivables, cost of sales and gross profit. For the (b) stocks that makes a margin-based index a
ratio of unlike things in both years at once, which is why the index survives and the level does not.

## 6. What a build has to settle first - each with its criterion written before it is measured

The rule as measured is not shippable as it stands, for the reasons in section 4. It is proposed
with three conditions. None was designed tonight: after a result, a guard chosen by the same hand
the same night is a second rule tried as a near miss.

1. **One switch, for the whole universe.** Filed revenue is read when Yahoo serves no Total Revenue
   for most of the universe (the health check's own "more than half", `history.universe_wide_changes`),
   for every stock; when the row is there, Yahoo's is read for every stock, as today. The builder says
   in advance what happens on the day it returns (a second small reshuffle, measured the same way),
   and the methodology version moves on each switch so the bot's continuity gate can tell
   (`CLAUDE.md` row 0.5/0.7).
2. **A guard for section 4(a), written before it is tested**: some rule, reading only what the run
   has, that leaves a stock's revenue metrics *empty and explained* rather than computed on a
   fragment. It must catch CPT, MTB and HBAN at least, and C1-C3 must be re-measured with it in
   place and still hold. If no such rule can be written without Yahoo's old figure to compare with,
   that is a finding, and the proposal fails on it.
3. **The page says what it is showing.** Each revenue row names the filing as its source and the
   period the figure is for; where that period is not the rest of the statement's (section 4(c)) it
   says so, in the manner of `srcn` (a caveat names the statement and the field, never the company).
   The footer's "prices and filings from Yahoo Finance" and Data Provenance are made true in the same
   commit. The reading lives in production code beside `sec_fundamentals.roe_history` - production
   already reads these same `companyfacts` for two inputs - and **must not import `pit_record` or
   `backtest_v2`**; a test holds it to this measurement's nine fields on the 2026-12-07 raw fetch.

A `METHODOLOGY_CHANGELOG.md` entry before it ships, as for any input definition (`DECISIONS.md`
"0.14, the three input definitions settled against the filings" is the precedent to read first).
`factor_engine.py` is one of the research ledger's `RESULT_PATHS` files, so the build carries a full
ledger rerun.

## 7. What this means for the decision dated 2026-12-14

The owner's choice was framed as (a) publish without the four revenue inputs or (b) keep waiting
while a session researches the filings. This is that research, and it adds a third:

| | Ranking against 12-07, same day | Site | Needs |
|---|---|---|---|
| (a) Publish without revenue | median stock moves **13**, 3 new top-25 names, twice (out and back) | current | a decision to publish on a smaller metric set; page and changelog say so |
| (b) Keep waiting | no change | stays at 2026-12-07 | nothing |
| (c) Revenue from the filings | median stock moves **2**, 2 new top-25 names | current | a second reader, the three conditions above, a build of perhaps two sessions |

(c) is the smallest disturbance that brings the site back, and it is the only one of the three that
is more than a stopgap: it is also the answer if Yahoo's series never returns. It is not ready -
section 6 - and a session that builds it without meeting condition 2 would be publishing Camden's
EV/sales on a fee line.

**Evidence class** (`CLAUDE.md`, "Your mandate"): a documented failure (the source outage, two
refused runs) and a measured result on the screener's own published run. No return, no information
coefficient and no backtest figure is used anywhere in this note; `pit_record` is used as a reader of
filings, not as a backtest.

## 8. For the second reader

Re-run the script (about four minutes; `controls` alone takes two) and check: both controls exact;
the tables in section 3 against the `.json`; that the criterion in the script's header at `198799a`
is the one judged here (the later commit changes only the descriptive `periods` and
`over_10pct_on_any_horizon` blocks and the header's timestamp - the verdict, scenarios and levels
are byte-identical between the two runs, which was checked). Then decide whether section 6's three
conditions are the right ones. Twice tonight the script exited without output or error after its
controls and ran clean when repeated unchanged; it did not recur with `python -X faulthandler -u`.

## 9. Second reader (scheduled session, 2026-12-09): the route accepted, condition 2 not met

*A different reader from the one who measured sections 2-4. Yahoo still served no "Total Revenue" at
about 09:50 CST on 2026-12-09 (AAPL, MAR, JPM, MRNA, annual and quarterly; Operating Revenue still
served), and the 02:00 run was refused on the same four metrics - the third refusal.*

### 9.1 The re-run

`research/measurements/2026-12-08-filed-revenue-rescored.py` was re-run unchanged. Both controls
exact (K1: 0 rows differ on all eight revenue-reading metrics; K2: 499 ranked, 0 ranks differ), and
the rewritten `.json` is **byte-identical** to the committed one (`git status` clean after the run),
so every table in section 3 stands as printed. The criterion in the script is the one at `198799a`;
the later commit `13ee426` changes only the header's timestamp, three progress lines to stderr and
the two descriptive blocks, as section 8 says (read in the diff).

### 9.2 The decision on section 6

- **Condition 1 (one switch, every stock) - ACCEPTED as written.** It is what answers the refusal of
  2026-10-15 (section 5): a percentile means something only among figures defined one way. One
  addition: the switch's state belongs in `kpis` as well as in the methodology version, so the page
  and the bot read the same fact; and the day Yahoo's series returns, the switch back is measured the
  way section 3 was, against a bound the builder writes first (section 3's C2 is the natural one).
- **Condition 3 (the page says what it shows; no `pit_record` import) - ACCEPTED as written.** A
  revenue row naming a source its number did not come from would break the rule that every number on
  the page is checkable from the page (owner, 2026-10-06).
- **Condition 2 (a guard for fragments) - NOT MET.** The guard below was written by this reader and
  committed with its criterion before it ran (`6224e8f`), and it failed.

**The guard as written.** Revenue is the top line, so no company's revenue is smaller than its gross
profit, operating income, pretax income or net income. A stock failed if its filed fiscal-year or
trailing-twelve-month revenue was below the largest of Yahoo's `grossProfit`, `_gp_a0`, `ebit`,
`ebit_annual`, `pretaxIncome`, `netIncome`, `_ni_a0`, or its filed prior-year revenue below the
largest of the prior-year lines; a failing stock has all its revenue fields left empty. Every one of
those Yahoo lines is still served in the outage - checked on the refused 02:00 run of 12-09 before
the guard was written (the same count for every line as on 12-07; totalRevenue 0).

**Criterion:** G1 it fails CPT, MTB and HBAN; G2 at most 5 false alarms (stocks failed whose filed
figure is within 10% of Yahoo's on every horizon); G3 section 3's C1-C3 still hold, thresholds
unchanged. Result (`research/measurements/2026-12-09-filed-revenue-fragment-guard.json`):

| | Result | Needed |
|---|---|---|
| G1: CPT, MTB, HBAN failed | **all three** | all three |
| G2: false alarms | **10** - APP, INCY, LLY, NVDA, PLTR, RDDT, REGN, SNDK, TPL, VICI | <= 5 |
| G3/C1: coverage, worst metric | `revenue_cagr_3yr` **94.2%** | >= 95% |
| G3/C2: Spearman; new top-25; median / p90 move | 0.9986; 2 (EOG, ES); 2 / 8 | as section 3 |
| G3/C3: worst sector's median move | 4 | <= 15 |

**FAILED on G2 and on C1.** It also failed IBKR, whose filed line is net of interest expense (section
4a) - not a fragment, and counted neither way by G2 because it is more than 10% from Yahoo's figure.
It cannot see Fifth Third's three-years-ago fragment (no referee for that year), and it lets through
every consistently wider or narrower line of section 4(b), as intended.

**Why it failed, read from the output, not tuned.** All ten false alarms fire on the
*latest-fiscal-year* comparison and on **trailing-twelve-month** profit lines only - `grossProfit`,
`ebit`, `pretaxIncome` (the record's unsuffixed lines are trailing; `factor_engine.py` ~1500-1615).
These are fast growers: NVIDIA's trailing gross profit ($229.7bn) exceeds its last fiscal year's
revenue ($215.9bn); Palantir's is 1.38 times it. No fiscal-year line (`_gp_a0`, `ebit_annual`,
`_ni_a0`) exceeded fiscal-year revenue for any of the ten. The guard compared two different
twelve-month periods: a construction error in the guard, not evidence that revenue cannot be
refereed by the profit lines.

### 9.3 What remains: one revision, specified here so nobody chooses it after seeing its result

This session's rule holds - no second guard was run today. Because the failure is a period mismatch,
the next session may run **exactly one** revised guard, defined now:

- filed **latest fiscal year** revenue against the largest positive of `_gp_a0`, `ebit_annual`,
  `_ni_a0` (the fiscal-year lines);
- filed **prior fiscal year** revenue against the largest positive of `_gp_a1`, `ebit_prior`,
  `_ni_a1` (`ebit_prior` is the annual statement's column 1, `factor_engine.py` ~1594);
- **no** trailing-twelve-month comparison, and nothing else changed: a stock failing either
  comparison has all its revenue fields left empty, as before.

Judged by **G1-G3 unchanged** (the script's constants; only `NOW_LINES`, `PRIOR_LINES` and the
horizons `guard_fails` reads change). If it fails, the proposal fails condition 2 and is REFUSED, with
no third guard. If it passes, condition 2 is met and the build may start - the note's author, this
reader and the guard's runner then being three different sessions. Whether the revision catches the
fragments is not known here; that is the measurement's job.

### 9.5 The revised guard, run (13:00 scheduled session, 2026-12-09): condition 2 MET

*A third session: neither the note's author nor the second reader.* Section 9.3's revision was
copied to `research/measurements/2026-12-09-filed-revenue-fragment-guard-fiscal-year.py` with only
`NOW_LINES`, `PRIOR_LINES` and the trailing comparison changed, and **committed before it ran**
(`6fc3ab7`). Result (`...-fiscal-year.json`, committed as written):

| | Result | Needed |
|---|---|---|
| G1: CPT, MTB, HBAN failed | **all three** | all three |
| G2: false alarms | **0** | <= 5 |
| G3/C1: coverage, worst metric | `revenue_cagr_3yr` **96.2%** (growth 97.2%, EV/sales 97.8%, Beneish 97.9%) | >= 95% |
| G3/C2: Spearman; new top-25; top-25 below 40; median / p90 move | 0.9988; 2 (EOG, ES); 0; 2 / 7 | 0.993; 2; 0; 7 / 26 |
| G3/C3: worst sector's median move | 4 (Consumer Staples) | <= 15 |

**PASSED on all three.** The guard fails four stocks: the three fragments, and Interactive Brokers,
whose filed line is net of interest expense (0.61 of Yahoo's; section 4a called it definitional) - so
IBKR's revenue metrics would be empty and explained rather than computed on a net line, which is the
guard doing what it says. NVIDIA and the nine other fast growers are no longer caught: no fiscal-year
profit line exceeded fiscal-year revenue for any of them, as section 9.2 found. **It still cannot see
Fifth Third's three-years-ago fragment** (0.073 of Yahoo's; no fiscal-year line three years back to
referee it): FITB's `revenue_cagr_3yr` would be computed on a fragment and read as very fast growth.
That is a known residual, and no further guard is added for it here: one designed after seeing this
result would be the near-miss variation the rules forbid. **The build states it instead** - the Growth
panel names the source and period of each revenue figure - and the session that reads the switch's
first published run checks FITB's `revenue_cagr_3yr` row by hand and writes what it found here. 29 of the
33 stocks over 10% on some horizon pass the guard, as section 4(b)'s consistently wider or narrower
lines were meant to.

**The decision: ACCEPTED, build in steps.** With conditions 1-3 met, section 9.3 lets the build
start. It does not fit one session (a production reader, the switch, the guard, the page, the
changelog and a full research-ledger rerun, since `factor_engine.py` is a `RESULT_PATHS` file), so:

1. **The production reader** - revenue's nine fields from `data/sec/pit/facts.parquet` in a module
   beside `sec_fundamentals`, importing neither `pit_record` nor `backtest_v2`, pinned by a test to
   `pit_record.statement_fields` on the 2026-12-07 run; plus the fiscal-year guard as a function. Not
   wired into scoring, so it moves nothing on the page.
2. **The switch** (condition 1): in the fetch, when more than half the universe has no Yahoo Total
   Revenue, every stock's nine fields (and Beneish's two) come from the reader, a guard failure leaves
   them empty; the state goes in `kpis` and the methodology version. Changelog entry first; ledger
   rerun in the same branch.
3. **The page** (condition 3): each revenue row and the Growth panel name the filing and its period;
   footer and Data Provenance true in the same commit; claims registered.

Steps 2 and 3 ship together (row 0.8c: a scoring change ships with its frontend).

**Progress (13:00 session, 2026-12-09).**

- **Step 1 DONE** - `filed_revenue.py`, unwired. Against `pit_record.statement_fields` on all 503
  stocks of the 2026-12-07 run: **5,533 field comparisons, 0 differ**, on the production cache and on
  the backtest's predecessor-joined one alike; about 8x faster (22 s against 169 s for the universe).
  `tests/test_filed_revenue.py` (11) pins the reader on a sample, the guard's constants to the
  measurement's, its four failures on that run, and the import ban.
- **Step 2's switch written, not wired** - `filed_revenue.switch_state` (more than half the universe
  without Yahoo revenue -> every stock from the filings) and `apply_filed` (a guarded or unfiled stock
  has every revenue field emptied, never Yahoo's left in place). **Rehearsed on the run it exists for**,
  the refused 02:00 run of 2026-12-09 with no Yahoo revenue at all, against a criterion committed
  before it ran (`research/measurements/2026-12-09-filed-revenue-switch-on-the-outage-run.py`, `4ecf554`):

  | | Result | Needed |
  |---|---|---|
  | S1: switch on the outage run / off on 12-07 | on (503 of 503 missing) / off (0) | on / off |
  | S2: coverage against 12-07 | growth 96.8%, 3-yr 96.0%, EV/sales 97.3%, Beneish 97.4% | >= 95% |
  | S3: the bot's continuity gate against the page the site shows | Spearman 0.990; 4 new top-25 (CAH, CF, EOG, ES); 0 below #40 | 0.90; 8; 3 |
  | S4: guarded stocks | CPT, HBAN, IBKR, MTB | no others |

  **All four pass.** Against the published page the median stock moves 9 places (p90 30) - this spans a
  new price session as well as the switch; published *without* revenue the same run moves it 15
  (p90 49). RKT and SN have no filings in the cache and are left empty, as designed.
- **Still to do, steps 2 and 3 together, in one branch:** call `switch_state` / `revenue_for` /
  `apply_filed` in `run_screener.py` between saving `00_raw_fetch` (keep that as fetched: the bot's
  `raw_sha256` names Yahoo's file) and `compute_metrics` (~line 2088); record the state and the guarded
  and unfiled tickers in the run's `meta.json` and `kpis`; move `kpis.methodology_version` when the switch
  is on (it is `RunContext.config_hash`, so fold the state into it - changing `config.yaml` would also
  stale the research ledger); the page's revenue rows and Growth panel name the filing and period, the
  footer and Data Provenance say so, claims registered; changelog entry with
  `scripts/exposure_shift.py`; then a throwaway full run read through `check_run_health` before pushing,
  because gate 5 cannot see an engine change.

**Progress (06:00 session, 2026-12-10): steps 2 and 3 DONE, in one branch.** Wired in
`run_screener.run_factor_engine` after `00_raw_fetch` is saved (that file stays as Yahoo served it) and
before `compute_metrics`; the state is in `meta.json` and `kpis.revenue_source`; the methodology
version and the scored-cache key move while the switch is on (`filed_revenue.versioned`); the filed
figures are the run's `00_filed_revenue.parquet`, which the page reads its revenue inputs from; every
revenue row, Data provenance and the footer name the filings, and a guarded or unfiled stock's rows say
why they are empty (claims `drilldown.filed_revenue`, `drilldown.filed_revenue_guarded`). No
`RESULT_PATHS` file was edited, so no ledger rerun was needed (the note's section 6 expected one,
assuming the switch would live in `factor_engine.py`). **A throwaway full run under the change passed
`check_run_health.py`** (Spearman 0.990 against the live page, 2 new top-25, 0 below #40; the switch
fired, 481 filled, the same four guarded and two unfiled as the rehearsal) and gate 5's rehearsal on it.
Changelog 2026-12-10, which also writes down the switch-back's bound. **Still to do:** when a switched
run first publishes, check FITB's `revenue_cagr_3yr` row by hand and write it here.

**The first switched runs, read (13:00 scheduled session, 2026-12-11).** The 18:00 retry of 12-10 and
the 02:00 run of 12-11 (`77fdad0f93a8`) both published on filed revenue (HEALTH: PASS; Spearman 0.999
between them; `kpis.revenue_source.source` = `"sec"`; 483 of 503 filled, the same four guarded, none
unfiled - RKT and SN are in the cache now).

- **FITB: the feared residual did not happen.** Its filed record carries only the three-years-back
  fragment (`totalRevenue_3yr_ago` 589,000,000, 0.07 of Yahoo's) and **no** twelve-month or fiscal-year
  figure, so `revenue_cagr_3yr` has no numerator and is empty, as are its other revenue metrics. It is
  not scored as fast growth; it is not scored on revenue at all (coverage 22 of 24). Nothing to correct.
- **What the read found instead:** FITB is one of **12** stocks (APA, DTE, FITB, HONA, LHX, RF, SYF, TFC,
  VMRK, VYLR, XEL, XOM) whose filings, as `revenue_fields` reads them, give no current revenue, so
  EV/sales, Beneish and 3-year growth are empty - and the page gave no reason, because `left_out` named
  only the guard's failures and the unfiled. **Fixed the same session, display only:**
  `filed_revenue.page_state` now names them from the run's own `00_filed_revenue` figures
  (`NO_CURRENT_NOTE`, claim `drilldown.filed_revenue_guarded` widened). The reader is not widened: why
  XOM's or XEL's fiscal-year revenue is not read is a tag question, and the reader is pinned to
  `pit_record.statement_fields` (step 1); a session that wants it back researches the tags first. Five
  more (AMZN, FDXF, Q, SKYD, SN) lack only the three-years-back figure - spin-offs and recent listings,
  for which a 3-year rate does not exist under either source. *(Corrected 2026-12-27: not AMZN, which is
  neither - its 10-Qs' trailing-twelve-month columns dated its fiscal year to a quarter-end; fixed,
  `research/2026-12-27-the-latest-fiscal-year.md`.)*

### 9.4 Synthesis: what filed revenue does to the rest of the screener

Wednesday's subject is whatever has changed the methodology since the last synthesis (2026-11-25).
The changelog holds one entry since then (2026-11-26, the options panel's own implied volatilities:
context only, scored nowhere), so the one change on the table - this proposal - is the subject.

**Where revenue sits in the composite** (`config.yaml` weights on 2026-12-09):

| Metric | Category, weight in it | Composite points | What filed revenue does to it |
|---|---|---|---|
| `revenue_growth` | Growth, 25% | 3.25 | a ratio of one period to another: a consistent difference of line cancels (section 3) |
| `revenue_cagr_3yr` | Growth, 15% | 1.95 | the same over three years - and the one horizon no guard here referees (FITB) |
| `ev_sales` | Valuation, 10% | 2.2 | the only level: Yahoo's EV over a filed figure, so section 4(b)'s 1.1-1.4x stocks read 12-30% cheap |
| `beneish_m_score` | Quality, 8% | 1.76 | its sales and gross-margin indexes are year-on-year ratios; banks already excluded |
| `piotroski_f_score` | Quality, 16% | part of 3.52 | two of nine signals (gross margin, asset turnover), both year on year: Yahoo's gross profit over filed revenue, which cancels where the line is consistent |
| `operating_leverage`, `operating_margin` | weight 0 | 0 | shown on the page only |

That is **9.16** of 100 points directly, plus two of Piotroski's nine signals. Three findings:

1. **Growth is the category this decides.** 5.2 of Growth's 13 points are revenue; the other 7.8 are
   forward EPS growth (analysts, via Yahoo) and sustainable growth (Yahoo's ROE and payout). Under the
   switch Growth mixes a filed top line with Yahoo's bottom line and analysts' estimates in one score.
   That is acceptable for section 3's reason - every stock is mixed the same way, and each growth rate
   is a ratio within one source - but for the 45 stocks of section 4(c) it changes what the category
   says: their revenue growth would describe a quarter fresher or staler than their earnings. **The
   build's condition 3 therefore reaches the Growth panel, not only the revenue rows.**
2. **EV/sales is the one place the source difference is a level, not a ratio**, and it is
   Valuation's only revenue metric (10% of 22). The stocks whose filed line is wider (excise taxes:
   MO, BF-B; gross of pass-through: WMB - `research/2026-10-14-yahoo-vs-sec.md`) are exactly the ones
   whose EV/sales would flatter them. Valuation keeps EV/EBITDA (25%), FCF yield (45%) and earnings
   yield (20%) unchanged, so the distortion is bounded by EV/sales' 2.2 points and confined to roughly
   the 33 stocks section 4(b) counts. That is not an argument against the switch; it says EV/sales is
   the first row to check the day it flips, and the build's test should pin one such stock's row to
   its source.
3. **Nothing becomes redundant and no overlap grows.** The switch changes an input's source, not what
   a metric measures or how categories combine, so the factor-correlation and weight-sensitivity
   surfaces need no change, and section 3 already shows the composite moving inside an ordinary day.
   Momentum, Risk, Revisions, Size and Investment read no revenue (`asset_growth` reads total assets).

**One property of the screener the outage has made visible.** Since 2026-11-19 a *category* a stock
cannot be scored on counts at 50; but four *metrics* missing for every stock have their weight shared
within their categories, which is why the health gate refuses the run rather than letting 9 points
move unannounced. The gate and this route are two halves of one design - the gate stops a
measurement change publishing unannounced, and the filings route, once guarded, is the announced
one. Neither should be loosened to make the other unnecessary.
