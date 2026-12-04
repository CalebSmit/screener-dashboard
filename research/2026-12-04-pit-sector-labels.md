# Backtest v2's sector labels against point-in-time GICS (2026-12-04)

*`plan/research-engine.md` item 8(e): "v2 assigns each historical member today's sector (the engine
ranks within sector, so this sets every peer group). Measure ... how many members change sector and
how far their within-sector percentiles move. Change nothing until that number is in a note."
This is that note. Nothing in the engine, the ledger or the live screener was changed.*

Measurement: `research/measurements/2026-12-04-pit-sector-labels.py`, output in the `.json` beside it.
It computes **no return and no information coefficient**. Nothing below is an outcome of any
experiment, and nothing here is a *Backtest observation* about returns either (rule 5): it measures
how the instrument is built, not what it says.

## 1. What the measurement found that the item did not expect

The item assumed v2 uses *today's* sector where it should use the sector *of the time*. That is
true, but there is a second difference underneath it: **v2 and the live screener do not use the same
taxonomy at all.**

- **The live screener ranks within GICS sectors.** `factor_engine.compute_metrics` writes Yahoo's
  `sector` into `Sector`, and both live entry points then overwrite it from the S&P 500 list
  (`run_screener.py` ~line 2112, `factor_engine.py` ~line 4909: *"Always use Wikipedia GICS sector
  names ... Sector-relative percentile ranking depends on consistent sector groups"*). Today's page:
  11 sectors named "Information Technology", "Financials", "Health Care" and so on.
- **Backtest v2 ranks within Yahoo's sectors.** `backtest_v2.rank_month` calls
  `compute_sector_percentiles` on the cached months' `Sector`, which is Yahoo's label borrowed from
  one live run's raw fetch ("Technology", "Financial Services", "Consumer Cyclical"...). The GICS
  overwrite was never ported. Yahoo's eleven sectors are not GICS's eleven with other names. They
  put companies in different groups.

So v2's peer groups differ from the live engine's for **two** reasons, which the measurement
separates:

| Comparison | What it isolates |
|---|---|
| **A** (as built: Yahoo today) vs **B** (GICS today) | **taxonomy**: what v2 does against what the live engine would do *today* |
| **B** (GICS today) vs **C** (GICS of that month) | **time**: reclassifications and companies that changed business |
| **A** vs **C** | **both**: v2 as built against what the live engine *would have done in that month*, since it reads GICS from the S&P list current on the day it runs |

**C is the faithful replication.** The live screener has always taken its sector from the
constituents list current when it ran. A back-test of it should use the list current in each month.

## 2. The source of point-in-time GICS, and why not SEC SIC codes

The item suggested SEC SIC codes by filing date. Each monthly revision of Wikipedia's "List of S&P
500 companies" is the better source here, for three reasons:

1. **It is the same source the live engine reads**, `factor_engine.py` lines 93-108. A different
   taxonomy (SIC) would replace one mismatch with another.
2. **The revisions are already the engine's membership record.** `universe_history.load_cache()`
   names one revision per month, and the survivorship build of 2026-12-03 read the departed
   members' sectors from the same revisions through a registered label table (`SECTOR_LABEL` in
   `research/measurements/2026-12-03-extended-inputs.py`), which this measurement reuses unchanged.
3. **It is checkable against the GICS changes whose dates are public.** It passes the three
   largest:

   | Reclassification (S&P / MSCI, effective date) | Expected in the revisions | Seen |
   |---|---|---|
   | Real Estate split from Financials (after close 2016-08-31) | SPG, AMT: Financials in 2015-12, Real Estate in 2016-12 | yes |
   | Communication Services formed (after close 2018-09-28) | GOOGL, META, NFLX: IT; DIS, CMCSA: Discretionary in 2018-08, all Communication Services in 2018-10 | yes |
   | Payments companies moved to Financials (after close 2023-03-17) | V, MA: IT in 2023-02, Financials in 2023-04 | yes |

   The bracketing months were checked, not the exact month-end after each change. A lag of a few
   days in Wikipedia's editing would show up as one month mislabelled. That is negligible against
   the counts below, but it is not measured.

Coverage: 68,159 of 68,160 stock-months (176 months, 2012-01 to 2026-08) matched a revision row,
by symbol or, for renamed members, by SEC registrant number. The one miss is a revision that spelt
the sector "Communications Services", which the registered table does not map. It was left
unmapped rather than adding a label after the fact.

## 3. How many stock-months are in a different peer group

| | 2012-2019 | 2020-2026 | all |
|---|---|---|---|
| **A vs C**: v2's label differs from the label of the time | **11.1%** (3,623 of 32,643) | 4.2% (1,504 of 35,516) | **7.5%** (5,127) |
| A vs B: taxonomy only (Yahoo vs GICS, both today) | 3.3% | 4.3% | 3.8% (2,587) |
| B vs C: time only (GICS today vs GICS then) | 11.1% | 2.0% | 6.3% (4,327) |

**85 of the 497 companies** v2 scores are in a different peer group from the one the live engine
would have used in at least one month.

**The taxonomy difference** is concentrated in a few clear cases (companies by engine label ->
GICS label):

- Consumer Cyclical -> Materials: packaging (AVY, BALL, IP, PKG, AMCR, SW), 751 stock-months.
- Technology -> Industrials: payroll and outsourcing (ADP, PAYX, BR, LDOS), FTV and UBER, 711.
- Technology -> Financials: payments processors (FIS, CPAY, JKHY, XYZ), 383.
- Industrials -> Financials: GPN (125). Technology -> Consumer Discretionary: GRMN (165).
  Basic Materials -> Industrials: DD (176). Consumer Cyclical -> Staples: CASY. Consumer Cyclical
  -> Industrials: ROL.
- **Fiserv (FISV) is "Unknown" in every one of the 176 months.** The live run's raw fetch carries
  no Yahoo sector for FISV today. The live page is unaffected, because the GICS overwrite gives it
  "Financials". In v2 FISV forms a sector of one. `compute_sector_percentiles` sends a group below
  ten peers back to its size band, and today there is one band, the whole universe. So for 14
  years v2 ranked Fiserv against every company and never against a peer.

**The time difference** is mostly the three reclassifications above. GICS Financials -> Real Estate
accounts for 840 stock-months of REITs before September 2016, IT -> Financials for 818 (V, MA,
payments before March 2023), and the 2018 Communication Services move for about 650. The rest are
companies whose classification changed with their business (Technology -> Industrials 437,
Consumer Discretionary -> Staples 391, Industrials -> Technology 298). That is why 2012-2019 is
hit five times as hard as 2020-2026.

## 4. How far the ranking moves

Each ranking is the engine's own `backtest_v2.rank_month` under the published weighting
(`v2_experiments.base_config()`), on the cached months, with only `Sector` replaced. "Percentile"
is the stock's composite percentile within its month.

| | Spearman, median month (worst) | Median move, percentile points | Stocks moving 10+ points | Top tenth kept, mean (worst) |
|---|---|---|---|---|
| **A vs C, 2012-2019** | **0.966** (0.940, 2014-02) | 1.89 | **7.9%** | **88.8%** (73.5%) |
| A vs C, 2020-2026 | 0.993 (0.982) | 0.71 | 2.1% | 94.6% (89.1%) |
| A vs B (taxonomy), all | 0.992 (0.980) | 0.68 | 2.4% | 95.0% (87.8%) |
| B vs C (time), 2012-2019 | 0.967 (0.940) | 1.87 | 7.9% | 89.3% (79.3%) |

Read plainly: in 2012-2019 about **one in nine of the stocks v2 puts in its top tenth would not be
there** if each company were ranked among the peers the live screener would have used that month.
In the worst month it is about one in four. In 2020-2026 it is about one in twenty. The rank
correlation stays high (0.97 and 0.99) because most companies never move. The top of the ranking
is what an IC and a top-tenth spread are computed from, and that is where the difference is.

**What this does not say:** whether the engine's verdicts would change. That would mean computing
ICs on ranking C, which is an outcome. Under the engine's rules it is registered before it is run,
or it is not run (section 6).

## 5. Second-order effects, named and not measured

- **The bank rule and Beneish.** Inside `compute_metrics`, v2 reads `_gics_sector` / `_gics_sub`
  from the borrowed live run, which is **today's** GICS. So V and MA are treated as Financials,
  with Beneish M-score not applied, in all 176 months. The live engine would have applied it while
  they were IT (to March 2023). Similarly, the bank set is decided by today's sub-industry. Fixing
  this changes the metrics themselves, so it needs a rebuild of the months, not a re-rank.
- **Size bands.** Percentiles are within (sector, size band). A company that changes sector also
  changes which band-mates it has. That is included in section 4's numbers, not separated.
- **Wikipedia's accuracy before 2014.** The early revisions are older community edits. The
  reclassification checks pass, but individual early labels were not checked against S&P's
  records, which are not free.

## 6. Literature and practice

- **Why the peer group matters, and why GICS:** Bhojraj, Lee & Oler (2003), "What's My Line? A
  Comparison of Industry Classification Schemes for Capital Market Research", *Journal of
  Accounting Research* 41(5), 745-774, doi:10.1046/j.1475-679X.2003.00122.x. GICS groups explain
  more of the cross-sectional variation in valuation multiples, forecast growth and returns than
  SIC, NAICS or the Fama-French groups, by a clear margin for large companies. - **not read in this
  session** (known at abstract level; the effect sizes are not quoted here for that reason).
- **Point-in-time classification as documented practice:** Compustat carries a separate
  *historical* GICS table (`co_hgic`) alongside the current-only header classification. The reason
  for keeping both is that back-filling today's classification puts a company
  in a peer group it was not in at the time, which is a look-ahead. MSCI and S&P announce each
  structural GICS change in advance with an effective date, and index-tracking products rebalance
  on it (the Real Estate and Communication Services announcements, 2014-2016 and 2017-2018). -
  **not read in this session** (practitioner documentation known second-hand; WRDS needs access
  this project does not have, owner 2026-10-15).
- **Where they agree:** both treat classification as data with a date, like a filing. That is
  `pit_record.py`'s rule for every other input, and v2 already applies it to membership. Sector
  is the one static field it still borrows from today.

## 7. Proposal

**Proposal status: ACCEPTED 2026-12-04 (13:00 session, second reader) - built; see section 8** - make backtest v2 rank each month within the GICS sector of that month
(ranking C), so its peer groups match what the live screener would have used: substitute the
month's revision's GICS sector, through the registered `SECTOR_LABEL` table renamed to the
*live engine's* GICS names, for `Sector` at rank time in `backtest_v2.rank_month`'s caller, for
current and extended months alike.

What a second reader should decide, and the criteria to hold the build to, written before it exists:

1. **Re-rank, not rebuild.** The change is to `Sector` before `compute_sector_percentiles`, so the
   cached metrics stand. Section 5's bank/Beneish half needs a rebuild and is **not** part of this
   proposal. It can ride with the next rebuild made for another reason, like the dividends tag.
2. **The labels come from the cached revisions only**, keyed by the month's `revid` that
   `universe_history.load_cache()` already names. They are read from a committed or cached file,
   never fetched during a ranking. A stock-month with no label keeps the engine's and is counted.
3. **Criteria for "built right" (pass/fail):** (a) the A-vs-C label differences equal this note's
   5,127 within ±1%; (b) every month's peer groups use the live engine's names (no "Technology",
   no "Unknown"); (c) FISV is "Information Technology" through 2023-02 and "Financials" from 2023-03 (the
   revisions' own dates for it, measured: 134 and 42 months);
   (d) the 2016, 2018 and 2023 reclassification checks of section 2 pass in the built labels;
   (e) the extended months' existing `_gics_sector` agrees with the new labels for every admitted
   month.
4. **Cost:** `backtest_v2.py` is in `v2_experiments.RESULT_PATHS`, so the edit stales all 32
   ledger rows and the universe test. That means a full rerun (`scripts/rerun_experiments.py
   --jobs 4`, about 25 minutes) and `report`. Whatever the reruns show is a *Backtest observation*
   and decides nothing (rule 5). **Register the expectation before rerunning:** the published
   weighting's pooled IC moves by less than one standard error (it is ~0 and the change touches
   7.5% of stock-months). Any verdict that changes is reported as changed, not explained away.
5. **The argument against, for the reader to weigh:** the instrument says IC ~0 and nothing beats
   the baseline. A fix touching 7.5% of stock-months will almost surely not change that, so this
   buys fidelity, not an answer. The case for it anyway is the owner's: the instrument is the
   priority, and an instrument that ranks within a different taxonomy from the thing it tests
   cannot be cited as testing it.

## 8. Second reader's decision (2026-12-04, 13:00 session): ACCEPTED, and built

I did not write sections 1-7. What I checked before deciding, rather than taking the note's word:

1. **The mechanism is a pure peer-group change.** Inside `backtest_v2.rank_month`, `Sector` is read
   in exactly three places: the `(Sector, size band)` groups of `compute_sector_percentiles`, the
   `exclude_sectors` filter (empty in `config.yaml`), and a display-only `Composite_Pct` branch that
   the published configuration does not take. No weight profile, bank rule or Beneish switch keys
   on it at rank time - those read `_gics_sector` / `_gics_sub` inside `compute_metrics`, which this
   change does not touch (section 5 stands as written). So renaming the labels cannot change a
   weight by accident; only the partition matters.
2. **The live engine really does rank within GICS.** `factor_engine.py` ~4909-4916 overwrites
   `Sector` from the S&P list ("Always use Wikipedia GICS sector names"). Confirmed by reading.
3. **The counts reproduce.** An independent recount over the same cached revisions (my own script,
   not the measurement's aggregation) gives the joint breakdown:

   | | A=B, A=C | A=B, A!=C | A!=B, A=C | A!=B, A!=C, B=C | all three differ |
   |---|---|---|---|---|---|
   | 2012-2019 | 28,566 | 3,008 | 454 | 454 | 161 |
   | 2020-2026 | 33,691 | 307 | 321 | 1,121 | 76 |

   A!=C = 3,623 + 1,504 = **5,127**, as section 3 says. The identical 3,623 for "A vs C" and "B vs C"
   in 2012-2019, which looked like a slip, is a genuine coincidence: 454 stock-months where Yahoo's
   label happens to match the GICS of the time but not today's, and 454 the other way.
   Fiserv: 134 months "Information Technology", 42 "Financials", as criterion (c) says.
4. **The label table is one-to-one except Telecommunication Services**, whose two spellings map to
   one group - historically right, and a partition, not a name, is what ranks.

**Why accept, given section 7.5's argument against.** The argument against is correct that this buys
fidelity, not an answer. But the engine's whole claim is that it tests *the screener as published*;
a back-test that groups peers in a different taxonomy from the live engine is testing a different
screen, and one company (Fiserv) was a peer group of one for 14 years. Treating classification as
dated data is the rule v2 already follows for membership and filings (`pit_record.py`), and the
owner's standing item puts the instrument first. The cost is one rerun.

**What was built** (criteria from section 7, written before the code; all five pass,
`tests/test_pit_sectors.py`):

- `research/measurements/2026-12-04-pit-sectors-build.py` writes `research/experiments/pit_sectors.json` (committed, 41 KB,
  run-length encoded per ticker) from the cached revisions only, through the registered table,
  in GICS names. 73,813 stock-months across the current and extended builds; **one unlabelled**,
  the "Communications Services" spelling, which keeps the engine's label as the proposal says.
- `backtest_v2.with_pit_sectors` substitutes it at rank time, in `build_month` and in
  `v2_experiments.load_months` (so every experiment, evaluation and universe test). The cached
  monthly metrics are unchanged - a re-rank, not a rebuild.
- The file is in `v2_experiments.DATA_SOURCES` **and** `SOURCES_READ_AT_RUN`, so a change to a label
  stales every ledger row, as a change to a month file does.
- Criteria: (a) **5,127** relabelled, exactly the note's; (b) every month's groups are GICS names;
  (c) Fiserv 134 / 42; (d) all nine reclassification checks; (e) **5,653** admitted stock-months of
  the extended build checked against the GICS sector their admission recorded, 0 disagreements.
- The expectation was registered in `research/experiments/registry.yaml` ("PEER GROUPS") and
  committed before the rerun. The rerun's result is recorded in section 9.

## 9. The rerun (2026-12-04, 13:00 session) - a *Backtest observation*, decides nothing (rule 5)

All 33 ledger rows were rerun on the point-in-time peer groups (`scripts/rerun_experiments.py
--jobs 4`, ~16 minutes) and the report rewritten. Against the expectation registered in
`registry.yaml` ("PEER GROUPS") before the run:

**(1) Held.** The baseline's IC moved by a small fraction of its own standard error:

| Period | Before | After | Move in standard errors |
|---|---|---|---|
| 2012-2019 | -0.00319 | -0.00275 | +0.05 |
| 2020-2026 | -0.00098 | -0.00139 | -0.03 |
| pooled | -0.00219 | -0.00213 | +0.01 |

Still 0 of 27 alternatives better or worse; the positive control still sees its signal (+0.054,
t 5.69, inside its band).

**(2) Did not fully hold. Two readings changed, and are reported as changed:**

- `orthogonalised-categories`, held out: t **2.15 -> 1.98**, so its verdict moves from "different
  only in the held-out months - not confirmed" to "not distinguishable from the baseline". Neither
  reading cleared the multiple-testing bar (|t| >= 3.37 over 38 months), before or after.
- **`bot-rule-v1.1-stop10`, 2020-2026.** The stopped rule's month from the February 2020 ranking
  (March 2020's crash) went from -14.6% to -15.2%. After three falling months in a row, that took
  the book to 73.8% of its peak, past the rule's 25% drawdown halt. The previous path bottomed at
  75.1%, just short of it (both compounded from the ledger rows' own monthly returns). Once halted, the rule buys nothing; the stops had
  already moved every position to cash, and cash earns nothing in this engine, so the halt can never
  lift. The book then sat in cash for 40 of 42 months (2020 to mid-2023) and all 38 held-out
  months. **That is a property of the rule as registered, not of the peer groups.** A halt that is
  lifted only by a recovery, together with a stop that sells into cash, has no way out. The sector
  change only decided which side of a cliff the 2020 path landed on, by 1.3 points of peak equity. The
  unstopped rule (`bot-rule-v1.1`) keeps its holdings through a halt, so it recovers. Its readings
  moved by small amounts only. The research page's generated verdict misread the halted periods
  ("cut the deepest fall", "turnover rose, to 0.0x"). That was fixed in the same session
  (`research_page.stop_verdict`, claim `research.stop_verdict`): such a period is now named and
  judged neither way.
- The universe test's reading is unchanged: Size's 2012-2019 lead goes +0.031 -> +0.004 (change
  -0.027, t -4.46; before, -0.027 and t -4.67), "consistent with survivorship, not confirming".

**For the bot's own repo, not this one:** any future rule that pairs a stop with a drawdown halt
needs a way for the halt to lift (a cash return, a time limit or a re-entry rule). As registered,
one deep month decides the rest of the record. This session records that and does not act on it.
Nightly sessions here do not work on the bot.
