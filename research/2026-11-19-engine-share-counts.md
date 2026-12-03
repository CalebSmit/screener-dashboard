# The research engine's share counts: four causes, three candidate rules - version 3 built 2026-12-02; Visa and Berkshire given their class-level count 2026-12-03, and three of the four criteria now met

**Date:** 2026-11-19 (13:00 session). **Scope:** `pit_record.market_fields`, which only backtest v2
and the research engine read. Nothing here touches the live screener, whose market value comes
from the data source and is cross-checked against filings every morning (`sec_crosscheck`).
**No code changed.** Nothing below is evidence about returns (CLAUDE.md rule 5); it is a
measurement of a data defect.

**Status: BUILT 2026-12-02 (section 8), exactly as version 3 states it; Visa's and Berkshire's
class-level count BUILT 2026-12-03 (section 9f), meeting all seven of its own criteria (e-k).** On
the months as they now stand the original four read: **b met (137 against 150), c and d met, a not
met by one name-month** (Simon Property, January 2012). Nothing was tuned to change any result.
Sections 1-7 are the record as written on 2026-11-19 and are not edited; section 8c's table is the
record as measured on 2026-12-02.

Scripts: `research/measurements/2026-11-19-engine-share-counts.py` (`--trace`, `--sweep`,
`--evaluate --version 1|2|3`) and `...-readout.py`. The per-name-month tables are written to the
gitignored `logs/`; rerun to regenerate.

## 1. What the morning found, and what it left

The 06:00 session found 16 tickers with a point-in-time market value under $100M somewhere in
the engine's history and Berkshire Hathaway under $2B in all 176 months, and wrote: "follow each
ticker's count to its filing fact before choosing a rule". This note does that.

The engine builds market value as price x a share count, the count being **the more recently
dated of the latest balance-sheet count (`CommonStockSharesOutstanding`) and the latest
cover-page count (`EntityCommonStockSharesOutstanding`)**, multiplied by the split ratios dated
after the month-end.

## 2. Four causes, each traced to the filed fact

| Cause | Example, as filed | Why the rule picks it |
|---|---|---|
| **A stale tag.** The filer stopped using the concept and the last value is still "the latest". | Simon Property: balance-sheet count **8,000**, dated 2012-12-31, picked in every month to August 2026 (its weighted average is ~303-326 million). Fox: cover count **1**, dated 2019-03-18 (the pre-spin shell), picked for 90 months. Baker Hughes: **100**, dated 2017-06-30. Berkshire: **941,481** (Class A), dated 2011-04-29. | No age limit on "latest". |
| **A units slip in the count.** The figure is filed in thousands or millions without the scaling. | Stryker 2011-2015: balance sheet **383**, cover page 382,672,989, same date. Public Storage 2016: cover **173**, balance sheet 173,078,782. Roper 2014-15: balance sheet **100,126**, cover 100,356,523. LabCorp 2012: cover **97**. | A tie on date goes to the balance sheet; otherwise the later date wins, whichever is wrong. |
| **The same slip, upward.** | Garmin (16 months over $4 trillion; $9.6 **quadrillion** in December 2016 against about $9bn), Packaging Corp ($16.4 quadrillion in June 2024), CenterPoint, Seagate, Yum, AMD, Oracle, Clorox, Carnival, Edison, Qualcomm. | The morning's check looked only for values that were too small. |
| **The split basis is taken from the month-end, not from the filing.** A count filed before a split, read after it, is multiplied by nothing, while the price is already on the new basis. | NVIDIA: **$2,697bn** in May 2024, **$304bn** in June, **$288bn** in July, **$2,928bn** in August - its 10-for-1 split was 7 June and the next 10-Q arrived in late August. | `split_after(splits, ticker, as_of)`: only splits after the month-end are applied. |

The last one is the only cause that is a logic error rather than a property of the filings, and
its signature is exact: where the candidate rule below uses the *same* source as the shipped
rule, the two counts differ by more than 1.4x in **194 name-months across 77 tickers**, and the
ratios are split ratios - 2.0 (85 name-months), 1.5 (23), 4.0 (20), 3.0 (14), 10.0 (12), 5.0 (10).
Brown-Forman 20 months, Nike 11, Monster 7, Apple 3, NVIDIA 3.

**The rule for which basis a filing is on is the SEC's, not ours.** Staff Accounting Bulletin
Topic 4.C, "Change in Capital Structure": for a stock split occurring after the latest balance
sheet but before the financial statements are released, "Such changes in the capital structure
must be given retroactive effect in the balance sheet."
(https://www.sec.gov/interps/account/sabcodet4.htm - fetched 2026-11-19; that sentence read
verbatim, the surrounding Facts paragraph read in fragments only.) So a filing is on the share
basis of the day it was **filed**: it reflects every split up to then and none after.

## 3. A reference that turned out not to be one

The obvious guard is to compare the count with the company's own weighted-average share count
from the same filings. Measured over 76,618 ticker-months (`--sweep`): the picked count is under
half the weighted average in 941 ticker-months (22 tickers) - and over twice it in 877 (70
tickers), **598 of them (56 tickers) by more than 10x, at ratios of about 1,000 or 1,000,000.**
In those the *weighted average* is the figure filed in thousands or millions (the remaining 279
are mostly share-class and partnership structures at 2-4x): ConocoPhillips for 97 months, Garmin 70, McDonald's 31 (in
millions), Coca-Cola 12, Host Hotels 12. A guard that trusted the weighted average would have
replaced ConocoPhillips' correct count with one a thousand times too small for a decade.

No single share-count concept is reliable. That is the finding that shaped everything below.

## 4. Three candidate rules, in the order they were written

Version 1 was written and committed before any evaluation was run (commit `280b983`). **Versions 2 and 3 were each written after reading the result before them, and
are labelled so here.** Version 3's four acceptance criteria were committed before it was run
(commit `8adeb3f`).

Common to all three:

1. Three sources, each the latest visible on the day: balance-sheet count, cover-page count,
   weighted-average basic count of the latest period.
2. A source dated more than **460 days** before the month-end is not used.
3. Each count goes onto today's share basis by the splits dated after its filing was **filed**
   (section 2).
4. A market value under **$50M** is unknown, never a small company.

They differ in how a disagreement is settled:

- **Version 1 - a vote.** Preference order: the later-dated instant, the other instant, the
  weighted average. Take the first that agrees within 1.5x with another source. One source alone
  stands. Several and no two agreeing: unknown.
- **Version 2 - a referee** (after reading 1). R = net income / diluted EPS for the latest
  period reporting both (|EPS| >= 0.10), which carries no share-unit scaling. Take the first
  source within 3x of R. Plus one declared exception: Berkshire reports its count in Class A
  equivalents and the line scored is Class B, 1,500 to 1.
- **Version 3 - vote, then referee** (after reading 2). Version 1's vote; the referee decides
  only where the vote gives nothing or gives a value under the backstop.

### Results (65,458 name-months with a market value in the engine's cache)

The emulation of the shipped rule is exact: the price implied by cached market value / emulated
count is within 0.1% of the engine's own close in **65,381 of 65,458 (99.88%)**.

| | Shipped | v1 | v2 | v3 |
|---|---|---|---|---|
| Name-months under $100M | 494 (16 tickers) | 0 | 0 | **0** |
| Name-months over $4T | 84 (15 tickers) | 32 (4) | 32 (4) | **32 (4)** |
| Count jumps over 5x, month to month | 97 | 3 | 2 | **3** |
| Count jumps over 1.5x | 292 | 45 | 51 | 52 |
| Newest month within 10% of the live fetch's count | 454 of 481 | 474 of 489 | 476 of 491 | **476 of 491** |
| Newest month off by more than 2x | 14 | 5 | 5 | **5** |
| Had a value, now unknown | - | 766 | 559 | **436** |
| Put under the $50M backstop | - | 66 | 152 | **21** |

The 32 name-months over $4T that remain are real: Apple from November 2025, Alphabet's two
lines from January 2026, NVIDIA from July 2025 (to $5.32T).

Why each version was superseded: version 1 turned ConocoPhillips' 97 correct months into
"unknown" (two sources, one slipped, a vote of two cannot say which) and kept Garmin's two
instants that agree with each other and are both in thousands. Version 2 fixed both and broke
Halliburton for 43 months, where the referee is the figure that is wrong. Each mechanism fails
where the other holds, hence version 3.

### Version 3 against its criteria - **NOT ACCEPTED as written: three of four**

| | Criterion (committed before the run) | Result |
|---|---|---|
| a | None under $100M; none over $4T but Apple, Alphabet, NVIDIA | **met** - 0, and exactly those four lines |
| b | "Had a value, now unknown" at most 150 name-months | **NOT met - 436** |
| c | At most 3 jumps over 5x | **met - 3** (Keurig Dr Pepper June 2022, Lennar April 2012, Simon February 2012) |
| d | Newest month: at least 474 within 10%, at most 5 off by 2x | **met - 476 and 5** |

Criterion b fails and is not being rewritten. What it counted, though, matters for whoever
builds this: **368 of the 436 are three tickers whose shipped value was wrong** - Visa (176
months; shipped count 0.25x the live count), Berkshire (123; 0.0004x) and Simon Property (69;
0x). For those, "unknown" replaces a wrong number, which the criterion did not distinguish from
losing a right one. The other 68: Fox's two lines 30, Everest Group 11, Viatris 6, Ares 5,
Smurfit Westrock 4, and 3 each for Baker Hughes, Amcor, ICE and Eaton - mostly the months around
a merger or redomicile when the only filed count belonged to a shell.

**What no rule over this cache can fix:** Visa and Berkshire (after 2013) have **no usable count
in the SEC's `companyfacts` at all** - no fresh instant, no weighted average, no EPS - because
they tag them per share class, and the facts cache holds only untagged-by-class facts. The live
fetch's five remaining 2x disagreements in the newest month are the standing structures the
2026-11-09 review already named (Carvana, Interactive Brokers, TKO: partnership units) plus
Blackstone and Waters. Getting Visa and Berkshire right needs the class-level facts from the
filings themselves, which is a fetch change, not a rule.

## 5. How large this is

The morning sized it at 494 name-months (0.75%), 655 counting Berkshire. Measured against
version 3: **1,992 name-months (3.06%) across 135 tickers have a market value that moves by more
than 10%**, 1,073 by more than 2x, 473 by more than 10x; **1,635 gain a market value they did
not have**; 436 lose one. It is spread evenly - between 2.6% and 3.5% of every year from 2012 to
2026 - so it is not a presample artefact.

What it reaches in the engine: `size_log_mcap` (the Size score) and every ratio with market
value in it - earnings yield, FCF yield, price-to-book, the enterprise-value multiples.
**Not sized:** how far any ledger statistic moves. That needs the rebuild.

## 6. What I did not do, and what is uncertain

- **No build.** See Status.
- The rule was iterated three times against the same data. It is a cleaning rule judged on
  plausibility, continuity and agreement with an outside count, not on returns, but the
  thresholds (460 days, 1.5x, 3x, $50M) were each chosen once and not swept, and three passes is
  still three passes: a build session should run the committed criteria on the rebuilt months
  and not tune further to pass b.
- The live-fetch comparison is one cross-section, with the engine's newest month (August) set
  against a November count. Charter, Kimberly-Clark and Fox's differences are the acquisitions
  the 2026-11-09 note documents, not rule errors.
- The 460-day staleness bound was reasoned (a 10-Q arrives every quarter; an annual-only tag is
  at most ~15 months old), not measured from the distribution of count ages.
- EPS has the same split-basis error as the count (`trailingEps = eps / split`, same `split`).
  Not measured here; the build should move both together.
- `sharesBS` / `sharesBS_prior` (the statement fields behind dilution metrics) read the same
  balance-sheet concept and were not examined.
- The referee uses `NetIncomeLoss` over diluted EPS. Where a company has material preferred
  dividends R overstates the count slightly; at a 3x tolerance that does not matter, and it is
  why R is a referee and never a count except as a last resort (73 name-months in version 3).

## 7. For the build session

1. Decide criterion b first, in writing, before touching code: either build version 3 and record
   that it fails b for the reason in section 4, or add the class-level count for Visa and
   Berkshire so that it passes. Do not lower the bar to 436.
2. Implement in `pit_record.market_fields` (and the EPS basis), with a unit test per cause using
   the filed values in section 2's table as fixtures.
3. Rebuild the months (`python backtest_v2.py --shard k/4`, both eras), rerun all 32 rows
   (`python scripts/rerun_experiments.py --jobs 4`), `python v2_experiments.py report`. Budget
   about two and a half hours end to end.
4. Re-run `--evaluate --version 3` logic against the rebuilt cache: the shipped column should now
   equal the candidate column.
5. Report how far the ledger moved as a *Backtest observation*, never as evidence.


## 8. The build (2026-12-02, owner-run)

Owner, 2026-12-01, asked what would make the tool better at picking stocks: *"the fixing of the
measuring instrument is what i like for now"*, then *"do as much work as you can tonight"*.

### 8a. Criterion b, decided before the rule was run on a single real filing

Written after the rule was coded and passing its fixtures (`tests/test_share_count_rule.py`), and
before it was run on real data or a month was rebuilt. Section 7 gives two choices.

**Decision: build version 3 exactly as section 4 states it. Criterion b stays at 150 and is
recorded as NOT MET.** The rule goes in as a repair of a measured data defect that met three of its
four pre-written criteria, and every place that describes it says three of four.

Why not wait for the class-level counts that would let it pass: that is a fetch change (the SEC's
`companyfacts` carries no per-class facts, so Visa's and Berkshire's counts have to come from the
filings' own XBRL instances), it has no design yet, and until it exists every number the engine
prints rests on 1,992 name-months with a market value more than 10% wrong. Of the 436 name-months
that go from a value to "unknown", 368 are Visa, Berkshire and Simon Property, where the value
lost was wrong by 4x, 2,500x and without bound. Replacing a wrong number with an honest blank is
the better record; it is still not what criterion b asked for, and b is not rewritten to say so.

What follows from recording it as failed, so that it is not forgotten: **the class-level share
count for Visa and Berkshire is an open item** (`plan/backtest-v2.md`), and until it is built
those two companies have no market value, no Size score and no valuation ratios in the engine for
most of 2012-2026. That is a stated hole, the same kind as the analyst inputs with no free history.

**Nothing in the rule was tuned in the build.** The five numbers (460 days, 1.5x, 3x, 0.10, $50M)
and the one exception (Berkshire, 1,500 to 1) are pinned by a test to this note.

### 8b. What was built beyond the count, and why it is one change

Section 6 said EPS has the same split-basis error and "the build should move both together", and
that `sharesBS` / `sharesBS_prior` read the same balance-sheet concept and were not examined.
The filed-date basis is one fact about a filing, so it is applied in one place: `pit_record.Filed`,
given the company's splits, puts **every share-count fact** (balance-sheet count, cover-page
count, the weighted averages) **and every per-share fact** (the two EPS concepts) on the share
basis of the day being scored by the splits dated after that fact's own filing. So a trailing EPS
is no longer the sum of a pre-split fiscal year and post-split year-to-dates, and the two
balance-sheet counts a year apart that the share-issuance signal compares are on one basis. The
vote, the referee, the staleness bound and the backstop apply to the market value's count only -
`sharesBS` is still a single filed figure and can still carry a units slip; that was not examined
here either and is not claimed fixed.

### 8c. The four criteria on the rebuilt months

All 176 months rebuilt on 2026-12-02 from commit `0c59bc8` (68 minutes: 96 months in 32, 81 in 37,
two-month shards six at a time) and read by
`research/measurements/2026-12-02-engine-share-counts-built.py --before <the months as they were>`.
68,160 name-months; **66,657 have a market value, against 65,458 before.**

| | Criterion (committed 2026-11-19, before version 3 was run) | On the rebuilt months |
|---|---|---|
| a | None under $100M; none over $4T but Apple, Alphabet, NVIDIA | **NOT MET, by one name-month.** Under $100M: **0** (494 before). Over $4T: 33 - the 32 real ones and **Simon Property, January 2012, at $39.9 trillion** |
| b | "Had a value, now unknown" at most 150 name-months | **NOT MET - 436**, the number section 4 predicted to the unit: Visa 176, Berkshire 123, Simon 69, Fox's two lines 15 each, Everest 11, Viatris 6, Ares 5, Smurfit Westrock 4, and 3 each for Baker Hughes, Amcor, ICE and Eaton |
| c | At most 3 jumps over 5x | **met - 2** (Keurig Dr Pepper June 2022; Simon February 2012, the other side of the month above). 97 before |
| d | Newest month: at least 474 within 10%, at most 5 off by 2x | **met - 475 and 5**, of 491 compared, against the live fetch of 2026-12-01 (the reference moves; it was 476 on 2026-11-19). 453 and 12 before |

**So two of four, not the three section 4 reported, and the difference is one name-month.** It is
worth being exact about why, because it is a limit of how the rule was measured rather than a
change in the rule:

- The design's measurement had no price of its own. It took each month's price as *the engine's
  cached market value / the shipped rule's count*, so where the shipped rule had **no** count it had
  no price, and so no market value to test against criterion a or the $50M backstop. That is 2,674
  name-months, and the built rule gives 1,635 of them a value for the first time (Estee Lauder,
  Ralph Lauren, McCormick, Lennar, Tyson and Hormel in all 176 months; Meta in 153; Universal
  Health 144; Expedia 94 - companies with more than one share class, whose only untagged count is
  the weighted average).
- One of those 1,635 is wrong and stands: in January 2012 the only share fact Simon Property had
  filed within 460 days was its Q3 2011 weighted average, **293,735,663,000** - a thousand times
  the 293,504,064 its 10-K gave a month later. One source alone stands (step 3), there was no net
  income / EPS pair to referee it, and the backstop is a floor. From February 2012 the 10-K's
  figure is the latest and the value is right.
- The same real price also *corrected* three name-months the measurement had passed: Lennar,
  January to March 2012, where a count of 205,054 standing alone is now under the backstop and the
  referee's 201.8 million replaces it. That is why c counts 2 jumps where section 4 counted 3.

The built rule is otherwise the measured one: over the 66,497 name-months where both have a value
or both have none, **66,418 agree within 0.1%**; 35 differ by more than 1%, from `Filed` preferring
the annual report's version of a fiscal-year fact where the measurement took the latest filed, and
from a different choice among same-day EPS facts for the referee (Baker Hughes, 7%).

Everything else implausible was looked for and not found: nothing under $1.09bn in any month (the
smallest are First Solar in mid-2012 and AMD in October 2012, both real), and every market value
over $1 trillion but that one is a company that was worth it.

**What is not done about January 2012, and why.** A ceiling, or "a source standing alone needs a
second opinion", would remove it. Either is a fourth version written after reading a result, on a
rule whose instructions were "run the committed criteria on the rebuilt months and not tune
further" (section 6), and either needs its own criteria written first and another rebuild. One
name-month in 66,657 does not justify skipping that. It is recorded here and in
`plan/backtest-v2.md` as known and standing.

### 8d. How far it reaches (not a criterion)

Market value moved by more than 10% in **1,993 name-months across 135 tickers** (section 5 said
1,992), by more than 2x in 1,106 and by more than 10x in 481; 1,635 gained one and 436 lost one.
Through it: `size_log_mcap` changed in 4,825 name-months (7.1%), earnings yield in 4,753,
EV/sales 4,428, FCF yield 3,758, EV/EBITDA 3,652, price-to-book 278 (the banks, where it is
scored). **And `piotroski_f_score` changed in 649**, with none lost or gained: that is 8b's wider
change - the share-issuance signal compares two balance-sheet counts a year apart, and where a
split fell between their filings it had been comparing two share bases.

### 8e. The rerun (a *Backtest observation* - not evidence, CLAUDE.md rule 5)

All 32 ledger rows rerun on the rebuilt months (`scripts/rerun_experiments.py --jobs 4`, 16
minutes), and the look-ahead control's arm rebuilt first so the control does not set a new
baseline against an old arm (`--diagnostic-filings-as-of 2026-10-25`, as registered).

| | Before | After |
|---|---|---|
| Current weighting, pooled IC over 176 months | -0.0023 | **-0.0021** |
| 95% interval | -0.0182 to +0.0137 | -0.0179 to +0.0136 |
| 2012-2019 / 2020-2026 | -0.0031 / -0.0013 | -0.0031 / -0.0011 |
| Smallest IC the test could detect | 0.0311 | 0.0307 |
| Alternatives better / worse, of 27 | 0 / 0 | 0 / 0 |
| Look-ahead control (must be seen) | t 5.74, IC +0.0523 over baseline | t 5.68, +0.0533 |

**The answer did not move.** A market value wrong in 3% of name-months, some by a million times,
was not what stood between this ranking and a measurable one-month edge, and it was not what made
the control visible. What the fix buys is that the next number the engine prints is not resting
on Garmin at $9.6 quadrillion - not a different number today.

## 9. Visa and Berkshire: the class-level count, criteria before the build (2026-12-02, 06:00)

The owner's item (`OWNER_FOCUS.md`, 2026-12-01) puts this next on the instrument, "criteria
first". This section is the criteria and the design they bind, written **before any code**. It
was written on a morning when the build could not have been run anyway: Windows Smart App Control
had switched to enforcing overnight and blocked pyarrow's parquet library (`NIGHTLY_LOG.md`, this
date), so nothing that reads the engine's cache could run.

### 9a. Whether the source exists - measured, not assumed

Three read-only probes against the EDGAR archive, each reading a filing's own XBRL instance
(`research/measurements/2026-12-02-class-share-counts-probe.py`, `-visa-conversion-probe.py`,
`-class-eps-probe.py`):

- **Every XBRL-era 10-K/10-Q of both companies carries a per-class cover count**
  (`dei:EntityCommonStockSharesOutstanding` on `StatementClassOfStockAxis`). Visa files A, B and C
  (B split into B1/B2/B3 by 2026); Berkshire files A and B. 2009-2026; the 1999-2008 filings
  have no instance, which the engine (from 2012) does not need.
- **Visa's instances carry no conversion-rate fact.** Its B and C classes (and since 2016 its
  preferred series) convert into A at rates that move with the litigation escrow, so A + B + C on
  the cover cannot be put on the listed line's basis from the instance alone.
- **Visa does file its own as-converted count, per class:** class A's diluted weighted average
  (`WeightedAverageNumberOfDilutedSharesOutstanding` on `CommonClassAMember`) assumes every B, C
  and preferred share converted. Checked by its arithmetic: FY2026 class A diluted EPS 12.32 x
  1,907M = $23.49bn against total net income $23.504bn; FY2019 5.32 x 2,272M = $12.09bn against
  $12.080bn. The cover's class A count alone is 7.5% short of that in 2026 and about 25% short in
  2013 (506.6M against 656M).
- **Berkshire's cover counts convert at a fixed 1,500 to 1** (since the January 2010 class B
  split, before the engine's first month).

### 9b. What the count must equal: the live fetch's own definition

The engine's market value is compared with the live screener's (criterion d), so it must mean
the same thing. On the 2026-12-01 run, market value / price for the two lines is:

- **BRK-B: 2,124.5M**, which is cover B 1,403,805,594 + cover A 480,476 x 1,500 =
  2,124,519,594 - equal to the share.
- **V: 1,865.8M**, between the cover's class A (1,724.5M) and the FY2026 as-converted average
  (1,907M): the live figure is all classes as-converted at a point in time.

So the definition is **every class, converted into the listed line**, which is also how index
providers state a multi-class company's total market value before float adjustment.

### 9c. The design these criteria bind

- **Berkshire:** at each filing, cover A x 1,500 + cover B, dated by the cover's own date, on the
  filing's share basis like every other count (section 8b). Point-in-time and exact.
- **Visa:** the class A diluted weighted average of the newest period filed - the company's own
  as-converted count. It lags a point count by half a period and includes dilution, about +2% on
  the 2026 figures; that is the price of not inventing conversion rates.
- **Where it goes:** a side file of these facts, fetched from the instances by a script under
  `research/measurements/` and joined in `backtest_v2._load_facts` the way the predecessor side
  file is (2026-10-24) - absent is "no class-level facts", never an error, and
  `v2_experiments.DATA_SOURCES` records it. It carries its own concept name, read by
  `pit_record.share_count` as a listed-line count, so it is **not** multiplied by
  `EQUIVALENT_UNITS` (Berkshire's 1,500 is already applied in it). Scope: **V and BRK-B only**,
  by name - the other multi-class companies in the index (Alphabet, Fox, News Corp, Brown-Forman)
  list each class separately and are a different question, not opened here.
- A data fix, so every ledger row reruns and the change is reported as a *Backtest observation*
  only (rule 5).

### 9d. The criteria - fixed now, not to be adjusted after the build

On the rebuilt 176 months:

| | Criterion | Bar |
|---|---|---|
| e | **Coverage** | V and BRK-B each have a market value in **at least 170 of 176** months |
| f | **Section 4's criterion b, re-measured** | "had a value, now unknown" across the whole engine **at most 150** name-months (436 today; recovering all 299 Visa and Berkshire months predicts 137) |
| g | **The newest filing against the live count** | BRK-B within **1%** of 2,124.5M; V within **5%** of 1,865.8M (the 2% averaging lag plus a year of buybacks) |
| h | **Continuity** | no month-to-month change in either count over **1.25x**, except Visa's 4-for-1 split of March 2015, which must read **4.0x within 2%** - or 1.0x if the month straddles it on the same basis |
| i | **Range** | Visa between **$50bn and $1.5T**, Berkshire between **$150bn and $1.5T**, in every month that has a value (Visa was about $70bn in January 2012, Berkshire about $195bn) |
| j | **Blast radius** | **no other ticker's** market value, `size_log_mcap` or valuation ratio changes in any month - exact equality, not a tolerance |
| k | **Traceability** | for three filings of each company, a test fixture holds the filed facts verbatim and reproduces the count the record uses |

**What a miss means.** If e, g, h or i fails, the side file does not ship: the companies stay
"unknown" (the honest blank section 8a chose) and the miss is written up here. j failing means
a bug, fixed and re-measured. f is reported as met or not met exactly as written; it is not
re-argued for the two companies' sake.

**Second reader wanted on 9c before the build**, in particular on Visa: whether the company's
as-converted *diluted average* is closer to what the engine should mean than an as-converted
point count built from the conversion rates printed in the 10-Q text (not in the XBRL). My
reason for the average: it is a filed fact with a date, which a rate read out of prose is not.

### 9e. Second reader on 9c (2026-12-02, 13:00 session - did not write 9a-9d)

**Verdict: the average stands, with two things 9c must specify before the build.** Read 9a-9d
cold, then measured what 9c's Visa choice rests on rather than its three spot checks: every Visa
10-K and 10-Q filed 2011-2026, each instance's class A diluted weighted average with the length
of the period it covers, beside the cover's class A point count
(`research/measurements/2026-12-02-visa-diluted-average-series.py`, 64 filings, read-only).

What it shows:

1. **Coverage is complete.** All 64 filings carry the fact on `CommonClassAMember` with no other
   axis. From the 2011-11-18 10-K, the first the engine's January 2012 month can read, there is no
   gap, so criterion e is not at risk from the source. (Since 2019 each fact appears twice in the
   instance with the same value - a deduplication, not a conflict.)
2. **The point-count alternative would have had to model a real event, the average does not.**
   Visa's 2024 class B exchange offer moved shares between classes: the cover's class A count
   jumps 1,574.2M (March 2024) -> 1,670.4M (June) -> 1,728.1M (September), +9.8% in two quarters,
   while the as-converted diluted average moves 2,039 -> 2,029 -> 2,029, as buybacks should. The
   cover-to-as-converted ratio drifts from 1.36 (FY2011 10-K) through 1.29 (FY2016) to 1.11 (FY2026). A point
   count built from conversion rates read out of 10-Q prose would have to get every one of those
   rate changes, and the exchange offer, right by hand; the company's own as-converted figure
   already has. That is the answer to 9c's question, and it agrees with 9c's reason.
3. **The split reads as criterion h expects.** Quarter ending 2014-12-31: 619M; quarter ending
   2015-03-31: 2,460M - 3.97x, inside "4.0x within 2%". The quarter that straddles the
   March 2015 split is already stated on the post-split basis, so the engine's filing-basis step
   (section 8b) must not apply a second factor of 4 to it - **a test the build should carry.**

What 9c must add, both from this table:

- **Which period.** A 10-Q carries two averages ending on the same date - the quarter (89-91 days)
  and the year to date (181-273 days) - and they differ (June 2026: 1,898M against 1,916M). **Take
  the shortest period ending on the newest period end**: the quarter in a 10-Q, the year in a
  10-K (which files no fourth-quarter figure). "The newest period filed" in 9c does not decide
  this, and the year-to-date figure lags by up to four and a half months more.
- **The 10-K sawtooth is real and small.** Because the 10-K offers only the year, the count steps
  *up* at most 10-K filings against the preceding quarter (FY2016: 2,414M against 2,386M,
  +1.2%, the largest in sixteen years; usually 0.2-0.5%). It is well inside criterion h's 1.25x
  and g's 5%, and it is the cost of not deriving a fourth quarter by subtraction - which would be
  a number Visa never filed, so the sawtooth is the right trade. State it in the build's write-up
  so nobody later reads it as a defect.

Not checked by this reader: Berkshire's half (9c's arithmetic is exact to the share on the live
figure and needs no judgement), and criteria f and j, which only the build can measure.
**9c is cleared for the build, with the two specifications above.**


### 9f. The build, and criteria e-k on the rebuilt months (2026-12-03, owner-run overnight)

Owner, 2026-12-02 ~23:15: *"keep making improvments and finding updates tonight please before the
next session"*. Built to 9c with 9e's two specifications, by a session that wrote neither.

**What was built.** `research/measurements/2026-12-03-class-share-facts.py` reads each company's
10-K and 10-Q instances from 2011 on - **64 filings each, none without the facts it needs** - and
writes one row per filing to `data/sec/pit/facts_class.parquet` under one concept,
`pit_record.LISTED_LINE`: Berkshire `berkshire_listed_line` (cover A x 1,500 + cover B, dated by
the cover), Visa `as_converted_average` (class A's diluted weighted average for the shortest
period ending on the newest period end). `backtest_v2._load_facts` admits those rows for the two
tickers by name and by concept; `pit_record.share_count` takes the listed-line count where one
dated within 460 days exists and applies no unit to it; `Filed` puts it on the filing's share
basis like every other count. The rule's five numbers are untouched. All 176 months and the
control's arm rebuilt (`scripts/rebuild_months.py`, new this night), every ledger row rerun.

| | Criterion | Bar | On the rebuilt months |
|---|---|---|---|
| e | Coverage | each >= 170 of 176 months | **met - 176 and 176** |
| f | Section 4's criterion b, re-measured | <= 150 name-months | **met - 137**, the number predicted: Simon 69, Fox's two lines 15 each, Everest 11, Viatris 6, Ares 5, Smurfit Westrock 4, and 3 each for Baker Hughes, Amcor, Eaton and ICE |
| g | The newest filing against the live count | BRK-B within 1%, V within 5% | **met** - Berkshire 2,124,519,594 against 2,124.5M (+0.00%); Visa 1,907.0M against 1,865.8M (+2.21%). In the newest rebuilt month (August 2026): +0.76% and +1.73% |
| h | Continuity | no change over 1.25x; Visa's split 4.0x or 1.0x | **met** - Visa's largest moves x1.0117 up and x0.9741 down, Berkshire's x1.0006 and x0.9797; across March 2015, on one basis, 2,476M, 2,476M, 2,476M, 2,460M |
| i | Range | V $50bn-$1.5T, BRK $150bn-$1.5T | **met** - Visa $71.2bn (January 2012) to $720.9bn; Berkshire $194.1bn to $1,150.4bn |
| j | Blast radius | no other ticker changes, exactly | **met** - 67,808 name-months of 495 other tickers, 50 columns: none differs in any column, and no row is in one build only |
| k | Traceability | filed facts verbatim for three filings each | **met** - `tests/test_class_share_count.py` holds four Visa and three Berkshire filings and reproduces the record's count |

**All seven met; nothing adjusted.** In the two companies' own 352 name-months, market value and
earnings yield changed in all 352, EV/EBITDA, EV/sales and price-to-book in 176 (Berkshire is
scored as a financial) and FCF yield in 279.

**The original four criteria, as the months now stand** (same script as 8c): **a not met, by the
same one name-month** (Simon Property, January 2012, $39.9T - untouched by this, and still
standing on purpose); **b met - 137**; **c met - 2**; **d met - 477 within 10% and 5 off by 2x,
of 493 compared**. Three of four. b is met because the two companies' counts were found in their
filings, not because the bar moved: it is the 150 written on 2026-11-19.

**Three things about Visa's figure, so nobody later reads them as defects** (9e asked for this):

- It is an **average over a period, with dilution**, not a count on a day: about +2% against a
  point count on the 2026 figures. That is the price of using a number Visa filed rather than
  conversion rates read out of prose.
- It **steps up at most 10-Ks** - the 10-K offers only the year, the 10-Q before it the quarter.
  The largest such step in the rebuilt months is +1.17%.
- The quarter that straddles the **March 2015 split** was filed already on the new basis, and the
  filing-basis rule (8b) leaves it alone; the quarter before it, filed in January, is multiplied
  by four from the split date. A test holds both.

**What this does not do.** It is two companies by name. The side file is **not** part of the
weekly filings download: it holds filings to November 2026, which covers every month the engine
scores today, and **it must be re-run before any rebuild that adds months** - a count is stale at
460 days, so a side file left alone would quietly return both companies to "unknown" about
fifteen months later. And a checkout without the side file builds months with no market value for
either, exactly as before; `v2_experiments.DATA_SOURCES` records which file a result ran on.

### 9g. The rerun (a *Backtest observation* - not evidence, CLAUDE.md rule 5)

All 32 ledger rows rerun on the rebuilt months, with the control's arm rebuilt first as in 8e.

| | Before (2026-12-02) | After |
|---|---|---|
| Current weighting, pooled IC over 176 months | -0.0021 | **-0.0022** |
| 95% interval | -0.0179 to +0.0136 | -0.0180 to +0.0136 |
| 2012-2019 / 2020-2026 | -0.0031 / -0.0011 | -0.0032 / -0.0010 |
| Smallest IC the test could detect | 0.0307 | 0.0307 |
| Alternatives better / worse, of 27 | 0 / 0 | 0 / 0 |
| Look-ahead control (must be seen) | t 5.68, IC +0.0533 over baseline | t 5.69, +0.0535 |

**The answer did not move, again.**

Two companies of about five hundred, in every month. As in 8e, what the fix buys is that the
engine's next number is not missing its twelfth- and sixteenth-largest companies (by market
value in August 2026) from Size and Valuation - not a different number today.

### 9h. Second reader on the build (2026-12-03, 13:00 session - did not write 9f)

Read `pit_record.share_count`'s listed-line branch, `Filed`'s split and filed-date handling,
`backtest_v2._load_facts`'s admission rule, the side file itself and the 22 tests. **The build holds**;
nothing below changes a criterion or asks for a rebuild.

- **Point in time: yes.** Every side-file row carries its filing's own date (`filed` minus period
  end: median 22 days, 127 of 128 rows under 70), `Filed` drops rows filed after the month, and the
  concept is in `SHARE_COUNT_CONCEPTS`, so Visa's March 2015 4-for-1 split is applied by filing date
  like every other count (`test_visas_split_is_applied_once`).
- **Admission: only the two tickers and the one concept** reach the record, and `facts.parquet`
  carries no `ListedLineSharesOutstanding` row of its own. Checked on the files, not only the tests.
- **Against the live run `6336c3509735`** (the source's market value / price, the count the page
  values them at): Berkshire 2,124,519,594 against 2,124,519,277 (the latter is a rounded market
value divided by a price, so a 317-share gap is rounding, 0.00002%); Visa 1.907bn against
  1.866bn, the +2.2% of criterion g. The source's `sharesOutstanding` for Visa (1.724bn) is class A
  alone and is *not* the right comparison - a later reader should not "discover" a 10% gap there.
- **One filer error found, immaterial, left alone.** Berkshire's FY2011 10-K (filed 2012-02-27,
  `brka-20111231.xml`) dates its cover counts 2011-02-15 - a year early; the counts themselves are
  the February 2012 ones (2,476,342,156 B-equivalents, not FY2010's 2,472,772k). Because
  `latest_dated` orders by period end, the record uses the third-quarter 10-Q's count (2,476,139k)
  for February-April 2012 instead: a 0.008% difference in three name-months. Correcting a filer's
  date by hand is a rule written after a result for no measurable gain, so it is not done.
- **One design consequence worth knowing:** Visa files no fourth quarter, so after each 10-K the
  count is the fiscal *year's* average (1.907bn) and steps back up from the third quarter's
  (1.898bn) - buybacks make the year's average the older figure. About 0.5% for three months a
  year; the alternative (a fourth quarter backed out of the year and three quarters) is not additive
  for weighted averages and is not proposed.
- **Berkshire's trailing EPS in v2 is per Class A equivalent** (the filed EPS; the 1,500 unit is
  applied to the count, not to EPS). Checked whether that reaches a score: `trailingEps` is read only
  by `forward_eps_growth` and the EPS-basis flag, both of which need analyst figures v2 sets to NaN,
  so it reaches nothing in v2. If an analyst panel is ever wired in, this must be fixed first.
