# Whose filings a ticker meant before the membership list carried a registrant number (2026-12-08)

**Proposal status: ACCEPTED 2026-12-08 (06:00 session, second reader; section 8) - BUILT 2026-12-08
(13:00 session; section 9).** The first registrant number a membership revision gives a ticker is
carried back to the earlier months it was continuously a member (`backtest_v2.carry_first_ciks_back`,
applied as the month registrants load). Section 5 is the criteria, written before the build; section 9
reports them.

*Owner-run session, 2026-12-08 (night). This is the "mislabelled CB and JCI rows for
2012-01..2014-04" that `CLAUDE.md` priority 3 says "ride with the next rebuild"
(`research/2026-10-20-free-survivorship-sources.md` section 11). That sentence named the rows and not
the rule that removes them. This note supplies the rule and measures it.*

Measurement: `research/measurements/2026-12-08-cik-before-2014.py`, output in the `.json` beside it.
It computes **no return and no information coefficient**. Nothing here is an outcome of any
experiment and nothing here is a *Backtest observation* about returns (rule 5): it measures how the
instrument is built.

## 1. The defect

For each month, `backtest_v2.build_month` decides whose filings a member's ticker means. It compares
the registrant number (SEC CIK) the S&P 500 list gave that ticker **at the time** with the one the
ticker has **today**:

- the same number: the ticker's own record;
- a different number that today trades under another ticker: that record, under the old name
  (`renamed:<ticker>`);
- a different number with no record today: the ticker has been reused by another company, and the
  member is not scoreable from current data (`symbol_reused`).

The membership history is rebuilt from Wikipedia's revisions of the S&P 500 list, and **the list
carries a CIK column only from the revision of 2014-05-31**. For the 28 months 2012-01-31 to
2014-04-30 there is no number "at the time", the comparison cannot be made, and every ticker falls
through to "own record". A ticker that has changed hands since is then scored on the filings of a
company that was not the member.

## 2. The rule measured

> In a month before the first revision with a CIK column, a ticker's registrant is the one that first
> revision gives it, **if the ticker was a member in every month from that month to the first
> revision**. Otherwise the month is left as it is today.

The condition is what makes it safe: a ticker that sat in the index without a break is, with rare
exceptions, the same company throughout. A ticker that left and came back gets nothing carried.

## 3. What it changes

Three tickers, 84 member-months, all 28 gap months each. Between 90.4% and 99.6% of each gap
month's members receive a number; for all but these three it is the number they have today and the
decision does not move.

| Ticker | Number in the 2014-05-31 list | Number today | Decision now | Decision under the rule |
|---|---|---|---|---|
| CB | 20171 (The Chubb Corporation) | 896159 (the former ACE Limited) | own record | `symbol_reused` |
| JCI | 53669 (Johnson Controls, Inc.) | 833444 (the former Tyco International) | own record | `symbol_reused` |
| IR | 1466258 (Ingersoll-Rand plc, now Trane Technologies) | 1699150 (the former Gardner Denver) | own record | `renamed:TT` |

CB and JCI are the two the second reading found on 2026-12-04. **IR is a third it did not find**:
for those 28 months the engine scores "Ingersoll Rand" on the filings of the compressor company that
took the name in 2020, when the member was the company now called Trane Technologies. The rule sends
it to Trane's record.

## 4. Does the rule invent anything? A test on the months where the answer is known

From 2014-05-31 on, the real number is known. So the rule can be tried where it can be marked:
pretend the CIK column began later, hide 28 months of real numbers behind that pretend start, apply
the rule, and compare with the truth. Every pretend start that leaves 28 real months behind it was
tried: **120 windows**, 2016-09-30 to 2026-08-31.

| | |
|---|---|
| Ticker-months where the rule gave a number | 1,597,226 |
| ... and it was the real one | 1,589,055 (99.488%) |
| Decisions compared (`build_month`'s branch, copied line for line) | 1,694,045 |
| ... the same as with the real numbers | 1,692,942 (99.935%) |
| **Decisions the rule invented** (a rename or a reuse that was not one) | **0** |
| Decisions the rule missed (left as "own" where the truth was otherwise) | 1,103 |

Every one of the 1,103 disagreements runs the same way: the truth was a reuse (616) or a rename
(406 to TT, 81 to IQV) and the rule left the ticker on its own record - which is what the engine
does today for every ticker in the gap. **In 120 windows the rule never made a month worse than it
is now.** It is a partial repair, and the note does not claim more: a ticker that changed hands
*and* broke its membership inside the gap would still be mislabelled, and this measurement cannot
say whether one exists in 2012-2014.

## 5. Criteria for the build, written before it exists

With the **same base run** as the cached months (`ee8d481c489c`, `cache/v2_metrics/_build.json`):

1. CB and JCI are absent from each of the 28 months 2012-01-31..2014-04-30 and counted under
   `symbol_reused` in those months' census.
2. IR is present in those months and scored from Trane Technologies' record.
3. **No other row is added, removed or changed** in any of the 176 months, `_stmt_age_days` apart
   (it is the wall clock at build time - `v2_experiments.UNIVERSE_IGNORED_COLUMNS`).
4. The validation in section 4, re-run against the built code path instead of the script's copy of
   it, still shows 0 invented decisions.
5. After `rebuild_months.py extended`, no gap month holds both ACE and CB, or both TYC and JCI.

If 3 fails, the change is not this rule and does not ship as it.

**On criterion 5 and the survivorship test.** The 56 duplicate rows of the 96 the second reading
found flawed are ACE and TYC put back beside a CB and a JCI that were already (wrongly) there. The
fix is to the *current* months and removes the wrong half of each pair; the admission rule of
`only-size-extended` is untouched. Rebuilding the extended months afterwards is what `CLAUDE.md`
already requires after any rebuild of the current ones. **The result recorded on 2026-12-03 keeps
its reading** - "consistent with survivorship, not confirming" - whatever the re-run after a rebuild
prints, and the re-run is reported beside it, not in place of it.

## 6. Why it was not built tonight, and what a rebuild needs first

A rebuild edits `backtest_v2.py`, which stales every ledger row (nine `RESULT_PATHS` files), and
then needs the months rebuilt (176 months took 68 minutes on 2026-12-02), the extended months, and
the 32-row rerun. That is one session's whole budget, it builds **in place** under `cache/`, and a
half-built cache leaves `tests/test_ledger_is_level_with_the_code.py` red for whichever session
starts next. Between a 02:00 data run and a 06:00 code session there was no window that could not
overrun. Two things found while preparing it:

- **`scripts/rebuild_months.py` does not pass `--base-run` for the `presample` and `main` eras.** A
  rebuild today would read the newest run's prices and current records, not `ee8d481c489c`'s, and
  criterion 3 could not be told apart from ordinary data movement. The rebuild needs that
  passthrough (or the criterion needs a second, unchanged build beside it as the control).
- **`runs/ee8d481c489c` is an ordinary run directory.** It exists today (27 directories under
  `runs/`); whether the data loop's prune will keep it was not established. Copy it somewhere the
  prune does not reach before relying on it.

**A rebuild can be rehearsed outside the live checkout.** Tested tonight: a detached worktree
outside OneDrive (`git worktree add --detach`), with `cache/`, `runs/`, `data/sec`,
`data/universe_history` and `data/survivorship` copied in with `cp -rp` (1.1 GB), ran
`backtest_v2.py --shard 0/48 --base-run ee8d481c489c` on the unchanged code. The two months that
shard builds (2012-01-31 and 2016-01-31, 289 and 337 rows) came back **identical to the cached
months in every cell except `_stmt_age_days`**, in about two and a half minutes. What was tested is
one shard of 48 on unchanged code; a full isolated rebuild was not run.

## 7. The other two riders, for whoever runs the rebuild

- **Dividends from `PaymentsOfOrdinaryDividends`** - `research/2026-12-03-v2-free-points-and-tag-gaps.md`
  section 7. Needs the tag added to `sec_fundamentals.FACT_CONCEPTS`, a forced refresh of
  `companyfacts`, and the tag appended **after** the existing family in `pit_record`. About 0.07
  weight-points.
- **The bank rule and Beneish on the sector of the time** - `research/2026-12-04-pit-sector-labels.md`
  section 5. Both read today's GICS inside `compute_metrics`. The committed label file carries
  sectors; the bank rule needs a sub-industry of the time, and no source for one has been found.
  Without it this rider is not ready.

One change at a time still applies: each rider has its own pre-written criteria in its own note, and
a rebuild that carries more than one has to be able to show each separately.

## 8. Second reader - ACCEPTED (2026-12-08, 06:00 code session)

Read by a session that did not write sections 1-7. What was checked, not assumed:

- **The three cases are real.** The registrant numbers in section 3 are the right companies: 20171 is
  The Chubb Corporation (acquired by ACE in 2016, which took the name and the symbol), 896159 ACE
  Limited, 53669 Johnson Controls, Inc. and 833444 Tyco International (the 2016 inversion kept Tyco's
  registrant under the JCI symbol), 1466258 Ingersoll-Rand plc (renamed Trane Technologies in 2020,
  same registrant) and 1699150 Gardner Denver (renamed Ingersoll Rand Inc. the same year). In
  2012-2014 the member under each symbol was the first company of each pair, so each changed decision
  is a correction, and Trane's record for those years is Ingersoll-Rand plc's filings as filed - the
  member's own.
- **The measurement tests the code it claims to.** `decisions()` in the script is
  `build_month`'s branch (`backtest_v2.py`, the `cik_then != cik_now` block) line for line, including
  the order in which a rename claims a symbol. The JSON's figures are the note's: 120 windows,
  1,694,045 decisions, 1,692,942 alike, `invented_by_the_rule` empty, the 1,103 misses all "left as
  own".
- **Why "0 invented" holds even where the carried number is wrong** (0.51% of ticker-months, e.g. GOOG
  and WBA across their holding-company reorganisations): a wrong carried number changes a decision
  only if it differs from today's *and* names a company that is a member under another symbol or
  trades today under another symbol. The branch's third case (a reorganisation: today's symbol stands)
  absorbs the rest, which is why the validation never saw an invention. The rule can only be wrong
  for a ticker that changed hands twice, once inside the gap; the real gap's effect is exactly the
  three tickers above, each checked by hand.

**Accepted as written, with two amendments:**

1. **The measurement read today's numbers from run `d6b47dd892a7`; the criteria pin `ee8d481c489c`.**
   Today's registrant for a symbol does not move between those runs for these three, so the result
   stands, but criterion 4's re-run is to use `ee8d481c489c`, the build's own base, so the two are
   compared on one input.
2. **The base run is now kept outside the prune.** `runs/ee8d481c489c` is the sixth-newest of the
   twenty runs the data loop keeps, so it would have been deleted around 2026-12-24. It was copied
   on 2026-12-08 to `%LOCALAPPDATA%\ScreenerRebuildBase\ee8d481c489c` (20 files, 14.6 MB, compared
   byte for byte with the original). A rebuild after the prune reads it from there.

The build order does not change: `--base-run` in `scripts/rebuild_months.py` first (section 6) -
**built the same morning**: `python scripts/rebuild_months.py presample main --base-run ee8d481c489c
--name <change>` hands the run to every shard, puts a pruned run back into `runs/` from the kept copy
(file times kept, so it never becomes the engine's "newest"), and refuses before any shard starts if
the run exists in neither place (`tests/test_rebuild_months.py`, four tests) - then the rebuild with
this rule alone, criteria 1-5, then `rebuild_months.py extended`, the 32-row rerun
and `report`. It needs a whole session and is not this one's: the data loop is refused today for a
source outage (`research/2026-12-08-yahoo-stopped-returning-total-revenue.md`), and that outranks it.

## 9. Built - and the five criteria as written (2026-12-08, 13:00 code session)

**What was built.** `backtest_v2.carry_first_ciks_back(month_ciks, months, members)` is section 2's rule
as a pure function: walking back from the first revision with numbers, a symbol keeps that revision's
number while it was a member in every month between. `_load_month_ciks` applies it as the month
registrants load, so `build_month`'s three-way branch is untouched and reads a number where it had
none. It has no fallback: a build that silently skipped the rule would differ from one that applied it
by exactly the rows the rule exists to correct. Two tests in `tests/test_backtest_v2.py` (the
unbroken-membership condition; CB counted `symbol_reused` in a gap month with the carried number and
not without it). On the real data: 452 of 2012-01's members get a number, and CB, JCI and IR get 20171,
53669 and 1466258 in all 28 months.

**What was rebuilt, and why only that.** The rule can only change months before 2014-05-31, so only
the `presample` era (96 months, 30 minutes) and then `extended` (96 months) were rebuilt, both on
`--base-run ee8d481c489c`; `main` (2020 onward) reads the same registrants as before by construction
and was not rebuilt. The cached months were copied aside first (`logs/registrant-before/`, gitignored)
so criterion 3 compares the build with what it replaced. Script and output:
`research/measurements/2026-12-08-registrant-rule-criteria.py` / `.json`.

| # | Criterion (section 5, unchanged) | Result |
|---|---|---|
| 1 | CB and JCI absent from all 28 months, counted `symbol_reused` | **met** - 28 of 28 |
| 2 | IR present and scored from Trane's record | **met** - `renamed: IR -> TT` in 28 of 28; the row is labelled `TT`, as every renamed member's row is (WLP -> ELV, and so on) |
| 3 | No other row added, removed or changed, `_stmt_age_days` apart | **met** on the cached metrics: the 68 months from 2014-05 are identical in every cell; each of the 28 gap months differs by exactly CB and JCI removed and TT added |
| 4 | Section 4's validation on the built code path: 0 invented | **met** - `carry_first_ciks_back` carried and `build_month` itself decided (record building stubbed, its branch untouched), on `ee8d481c489c`: 120 windows, 1,694,045 decisions, 1,692,942 alike, **0 invented**, the misses the same 616 / 406 / 81 as section 4 |
| 5 | After `extended`, no gap month holds both ACE and CB, or TYC and JCI | **met** - 0 pair-months, against 56 before |

**Two corrections to sections 1-3, found by the build.**

- **IR was not scored on Gardner Denver's filings before; it was not scored at all.** Its census
  reason in all 28 months was `no_price`: today's IR is the compressor company, listed in 2017, so
  there was no price for the symbol in 2012-2014. The rule turns 28 missing member-months into 28
  scored ones (on Trane's record, the member's own). Criterion 2 is met as written; the "decision now"
  column in section 3 described what the branch would decide, not what the month ended up with.
- **Criterion 3 read on the ranks rather than the figures** cannot hold inside the gap, and was never
  going to: when two members leave a sector's peer group and one joins, the others' percentiles move.
  In the 28 gap months 230-265 stocks' scores differ, by a median 0.01 composite points (largest 1.01,
  median rank move 1, in 2013-06), in Financials, Consumer Discretionary and Industrials and what
  spills from them. **Outside the gap the scores are identical** - checked against the kept months'
  metrics ranked by today's code, because the scores file kept from before was merged on 2026-12-03,
  a day before the build began ranking within each month's own GICS sector, and differs from today's
  everywhere for that reason alone. The research engine re-ranks from the metrics, never from that file.

**What it did to the research engine** - a *Backtest observation*, not decision-grade (rule 5). All 34
ledger rows were rerun on the rebuilt months. The current weighting's pooled IC moved from -0.00213 to
-0.00218; 0 of 28 alternatives better or worse, as before. The survivorship test and the look-ahead
control: see the next paragraph. Nothing about the live ranking changed.

**What it did to the survivorship test's stated flaws.** The 2026-12-04 second reading counted 56 of
the 5,653 put-back rows as duplicates - ACE and TYC beside a CB and a JCI that were the same
registrants. Those rows are unchanged; the CB and JCI rows they duplicated are gone, so the 2026-12-04
script, rerun unchanged on the rebuilt months
(`research/measurements/2026-12-08-extended-second-read-after-registrant.py`), finds **40** flawed rows
of the same 5,653 (36 FTI after its merger, 4 UA-C priced as UAA). The research page prints that, and
says what became of the other 56 rather than letting the count fall silently. The test's admission rule
and the reading "consistent with survivorship, not confirming" are untouched. Per section 5, the
re-run is reported **beside** the 2026-12-03 result: the page now prints the test's first-run figures
and date next to the latest whenever they differ at the printed precision.
