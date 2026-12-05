# The research engine - plan and queue

**Opened 2026-10-15 (owner-run).** Owner: build the methodology the way automated research loops are
being built - many ideas from the literature tested against each other - so the screener can be
shown to people and trusted (a trading bot first, a fund's method later). First version built and
run the same night: `v2_experiments.py`, `research/experiments/` (registry, ledger, results),
`research/2026-10-15-research-engine-first-batch.md`. **Read that note before anything here.**

## What it is for, and what it is not

It turns "I think this weighting is better" into a pre-registered, held-out, multiple-testing-adjusted
comparison on point-in-time history (backtest v2, 2012-01 .. 2026-08). It is **not** a way to set
weights: under CLAUDE.md rules 4 and 5 nothing it reports moves a weight before 2027-02-11, and even
then a result is a research question that a note and a changelog entry must answer.

**Its first answer, which governs how to read every later one:** none of 27 ideas beats the current
weighting; the baseline's IC is ~0 in both eras; the design can see an IC difference of about 0.040
(2012-2019) to 0.070 (held-out months) and no smaller (Student's t since 2026-10-16); a live record needs about 7½ years to show an IC of
0.05 at t >= 3. "Not distinguishable" here means "not large enough to see", never "equal".

## The rules (enforced by `tests/test_v2_experiments.py` where code can enforce them)

1. **Register before running.** An entry in `research/experiments/registry.yaml` - hypothesis,
   source (a paper or documented practice), prediction - committed and pushed before its first run.
   `run` refuses an unregistered id. A prediction is never edited after a run; a changed idea is a
   new id. A broken experiment is marked `void:` with the reason, prediction untouched.
   **An idea whose result is already on file is not pre-registered** (2026-10-16): `run` refuses an
   id whose statistic appears in a committed `research/measurements/*.json` older than the id's
   registration commit, unless the entry discloses it with `outcome_known_at_registration`
   (`v2_experiments.refuse_known_outcomes`). Disclosure fields may be added to an entry after it ran;
   its hypothesis, prediction and transform may not change.
2. **Every run is kept** (`ledger.jsonl`, append-only, with the data version it used). The
   significance bar counts every experiment ever registered (p < 0.05/N, |t| >= 3).
3. **A data fix reruns everything.** Rows from different data versions do not compare; the report
   says so when they are mixed. **Run a rerun with `python scripts/rerun_experiments.py`**
   (2026-10-19): it runs only the rows not yet current, so a rerun that was cut off resumes instead
   of restarting; `--limit 4` (about 8 minutes) fits one foreground call, `--status` changes nothing.
   A full rerun is about 47 minutes - never start one in the background and end the reply, which is
   how 2026-10-18 and 2026-10-19 lost theirs (`research/2026-10-19-session-ended-on-a-background-job.md`).
   **`--jobs 4` (2026-10-26) runs it in four worker processes**, rows reaching the ledger in the
   serial order through the parent only, so a cut-off run still resumes. Measured on 10 ids: every
   field identical to the serial run's except `run_at`; 754 s against 1,109 s serial on a heavily
   loaded machine; ~2.0 GB per worker (`MAX_JOBS` 4). The full 32 extrapolate to ~27 minutes at
   `--jobs 4` against ~63 serial under that load (the script's docstring has the arithmetic) - still
   longer than one 600-second call, so it is waited on in the foreground like any other.
4. **Never register a variation of a near-miss.** If size or momentum looked good, the next entry
   is not "size, but 70%". That is the forking path the rules exist to close. A new entry needs its
   own source.
5. **Periods are fixed in code**: discovery 2020-01..2023-06, held out 2023-07..2026-08, before the
   sample 2012-01..2019-12 (registered before it was built). Do not move them; add a period only by
   registering it, with its rule, before its data exists.

6. **The public page quotes the engine** (2026-10-15, claim `overview.research_engine`): the
   methodology page's point-in-time paragraph reads `research/experiments/summary.json`, which
   `python v2_experiments.py report` writes. After any rerun, run `report` and commit the ledger,
   `RESULTS.md` and `summary.json` together - the claims gate fails if the summary and the ledger
   disagree.

7. **A result names the code that produced it, or it is not a result** (2026-10-18, item 8b).
   `run` and `evaluate` refuse to start from an edited tree, over the files that can change a
   number (`v2_experiments.RESULT_PATHS`) - so commit first; the commit is also the
   pre-registration proof rule 1 rests on. Every row carries `code_version`, `code_hash`,
   `content_hash` and `base_config_hash`, and `report` flags a mixture of any of them the way it
   flags mixed data or method versions. **Do not add an override flag.** The one legitimate escape
   is the one already there: where git itself is absent the run proceeds and records `?`, because a
   gate that can only fail closed jams an unattended loop.
   **`code_version`'s `-dirty` marker is scoped to `RESULT_PATHS`, like the refusal, and is never
   asked of `git describe`** (fixed 2026-10-18 - see item 8(b)): the whole-tree version fires on
   the engine's own `ledger.jsonl` and `RESULTS.md`, so every second entry point in a rerun was
   branded unreproducible. The guard and the marker say the same thing about the same tree, or one
   of them is wrong.
   **And since 2026-11-05 the rows are compared with the live tree, which nothing did before.**
   The refusal above guards a *run*; between runs, the only checks were that the newest rows agree
   **with each other** (`test_every_ledger_row_the_report_reads_names_its_code_and_its_baseline`)
   and that `base_config_hash` matches `config.yaml`'s *parsed* contents - so an edit to any of the
   other seven `RESULT_PATHS` files left the page quoting results from superseded code with a green
   suite. Measured: all 32 rows were stale from **2026-11-03** (`universe_history.py`), two data
   runs published from them, and `tests/test_v2_experiments.py` reported **57 passed** with any of
   three of those files edited. `tests/test_ledger_is_level_with_the_code.py` now compares all four
   provenance keys with `scripts/rerun_experiments.py`'s own `current_provenance` - one definition,
   so the suite cannot be green while `--status` says stale - and is **kept out of the 02:00 publish
   gate on purpose**, because a stale ledger is a code session's missed rerun and should block that
   merge rather than discard a night of the data loop's evidence.

## Queue (in order)

1. **DONE 2026-10-15 - and the guard refined** (note section 2: a mismatch is excluded only when today's
   filer was another member that month). Kept for the record: **Per-month CIKs for 2020-2026** (`ticker_ciks.json` has the revids): fetch each revision's CIK
   column into `ciks_by_month.json`, rebuild 2020-2026 (`python backtest_v2.py --shard k/4`, then
   `--merge 4`), rerun every experiment. The reuse guard covers 2014-2019 only today; IR in
   2020-01/02 is the known case it would catch. Expect no change in any verdict - which is the point
   of checking.
2. **DONE 2026-10-15: every comparison in `RESULTS.md` prints what it could see (`; sees`,
   `v2_experiments.detectable`).** Kept for the record: Add a column to `RESULTS.md`: the smallest IC difference
   each comparison could detect at the bar (from its own paired standard error). A reader should not
   be able to read "not distinguishable" without seeing what that excludes.
3. **DONE 2026-10-15 (note section 10): median lag-1 autocorrelation +0.002; no Newey-West t reaches
   3; `t_nw` and `ac1` are recorded on every run.** Kept for the record: The t-statistics assume months are independent. Measure the
   autocorrelation of the paired IC differences; if any lag-1 exceeds ~0.2, report Newey-West
   t-statistics beside the plain ones. A block bootstrap of the baseline's IC is the cross-check.
4. **DONE 2026-10-15 (note section 9): the bot's rule lagged the equal-weighted universe in every
   period.** Kept for the record: Register the trading bot's selection rule (read it from
   `CalebSmit/screener-bot`'s `STRATEGY_LOG.md` - do not change the bot) as an evaluation: its top-N,
   equal weight, monthly, against the equal-weighted universe, with a stated cost assumption, on
   both periods. Predicted before it runs. This answers "what should the owner expect from the bot"
   in the same honest frame. Nightly sessions read the bot repo; they never edit it.
5. **Survivorship** is v2's binding limit (58% of 2012 members present). **The owner decided
   2026-10-15: no paid data** - not the $199/yr feed, not any other. Free routes only: SEC filings
   are free for departed companies too (the fundamentals exist; it is prices that are missing), so
   look for free end-of-period prices of departed members (e.g. the last close a merger or
   delisting announcement states in an 8-K, or a deal price), and measure how much of the gap a
   free source closes before building anything on it. *Tried 2026-10-15:* Stooq's CSV download now
   answers every request (delisted or not) with a browser challenge page - not usable, and getting
   around a bot check is off-limits. *Measured 2026-10-20 for 2012-2019:* item 8(d) below - free
   routes give monthly returns for 37% of the departed member-months and ~1% of the acquired ones.
6. **New ideas come from Monday notes.** Each Monday research note that ends with a testable claim
   registers one experiment for it. That is the route by which the engine grows - one sourced idea
   at a time - and the multiple-testing bar tightens as it does, which is correct.

   **First one landed 2026-10-19: `drop-revenue-growth`**, from
   `research/2026-10-19-revenue-growth-vs-asset-growth.md` (sections 7, 9 and 10), registered and
   committed before it ran. Result: held-out difference **-0.007 at t -2.5**, pre-sample -0.001 at
   t -0.69 - **not confirmed**, and **the sign came out opposite to the registered prediction**.
   *(2026-10-19, after the `pit_record` record fixes and a full rebuild and rerun: -0.0072 at
   t -2.45; verdict unchanged - `research/2026-10-19-pit-fix-rebuild-effect.md`.)*
   The note reports that against itself rather than around it, which is what registering a
   direction is for. Nothing was changed on the strength of it (rule 5 bans citing it either way,
   including keeping a weight because of it).

   **Budget for this: registering one experiment costs a full rerun of all of them.**
   `research/experiments/registry.yaml` is in `RESULT_PATHS`, so adding an entry changes
   `code_hash`, and rule 3 plus `test_every_ledger_row_the_report_reads_names_its_code_and_its_baseline`
   then require every id's newest row to have been produced by that code - i.e. all of them rerun.
   On 2026-10-19 that was 30 runs (29 registry entries plus the evaluation), ~1.6 minutes each -
   and the 06:00 session that registered it ran out of time after 15, so its gates failed and an
   owner-run session finished the other 15. It is the right behaviour and should not be weakened: the
   multiple-testing bar moves for every row anyway when N changes (p < 0.05/27 -> 0.05/28, |t| >= 3.35
   -> 3.37), so a mixed ledger really would be incomparable. But a session that registers an
   experiment must plan for the rerun **and run `report` afterwards**, or it hands the runner a red
   gate 1 - and `research.html` cannot even represent a registered-but-unrun entry, because
   `research_page.display_label` labels anything carrying a `construction_note` and the page lists
   only rows the ledger has.

   **And check first that the engine can measure the idea at all** (2026-11-05). Three proposals
   have now asked to register a `short_interest_ratio` test - two of them from the same metric's two
   opposite directions - and all three were refused on one fact: v2's baseline zeroes the metric and
   the record leaves its column NaN in all 176 months, so **Revisions is the only category v2 does
   not score**. Measured for the latest refusal
   (`research/measurements/2026-11-05-short-interest-registration.py`): the "drop it" arm ranks
   **0 of 67,113 stock-months** differently from the baseline. A row like that publishes a null that
   is a property of the missing panel, not of the weighting.
   `tests/test_registry_can_measure_what_it_registers.py` now fails the suite on any registered
   transform that leaves v2's configuration unchanged, weights an `UNMEASURABLE_METRICS` column, or
   leaves nothing measurable carrying weight.
   **DONE 2026-12-04 (13:00, in the sector rerun): `v2_experiments.refuse_unmeasurable`.** The
   original queue entry follows. **Queued: fold the same three conditions into `v2_experiments.run` as a refusal**, beside
   `refuse_known_outcomes` and `refuse_edited_tree`, so the engine declines before ~45 minutes of
   compute rather than at the gates. Not done on 2026-11-05 because `v2_experiments.py` is in
   `RESULT_PATHS` and the edit stales all 32 ledger rows for a rerun whose numbers provably cannot
   change - **do it in a session that is already paying for a rerun** (registering a real
   experiment, or a data fix). The helper to move is `_measurable_weight` in that test module, and
   the test keeps its fixtures either way.
7. **DONE 2026-10-16 (audit of `research.html`): the page now claims only what the ledger supports.**
   Size's lead is stated as a survivorship hypothesis the data cannot separate from time (the
   sentence is generated, `research_page.size_coverage_relation`); the seven `only-*` entries whose
   2020-2026 outcome was committed before registration carry `outcome_known_at_registration` and a
   dagger, and `run` refuses an undisclosed case (`refuse_known_outcomes`); the pairing is described
   as by month; headline ICs carry 95% intervals and a pooled 176-month estimate; the chart separates
   the detectable band from the pass bar; the trading-rule sentence is generated from each period's
   sign and t; within-sector screens say so (`construction_note`); p-values and critical values are
   Student's t (no verdict changed). Tests: `tests/test_research_page.py`, `tests/test_v2_experiments.py`.
8. **Queued by the same audit, specified, NOT built.** In this order:

   **(a) DONE 2026-10-17 - method version 2.** Both sides of every comparison are now recomputed on
   each month's ticker intersection before the difference is taken, so a difference is a difference
   in ranking and not in which companies were ranked. `per_month(scores, fwd, baseline_scores=...)`
   returns `base_ic` / `base_top_minus_universe` / `n_common` beside the experiment's own figures;
   `summarise` differences only within one frame and has **no parameter for another configuration's
   frame**, which is what version 1 did. Every ledger row carries `method_version`,
   `n_common_by_month` and `base_ic_by_month`; `report` refuses to mix method versions
   (`method_note`) exactly as it does data versions, and `summary_for_page` drops a row of either
   mismatch. All 28 experiments and the one evaluation were rerun (rule 3) and the public page is
   regenerated. The record is `research/2026-10-15-research-engine-first-batch.md` section 11.
   *Kept for the record:* under version 1 each configuration's IC was computed on the stocks *it*
   ranked (`backtest_v2.rank_month` filters on coverage of that configuration's own weighted
   metrics), so a narrow screen was judged on fewer stocks - free-cash-flow yield alone ranks 348 a
   month against the baseline's 440 in 2020-2026, and 213 against 327 in 2012-2019
   (`research/measurements/2026-10-16-stocks-ranked-per-config.json`).

   **(b) DONE 2026-10-18 - provenance hardening.** Built by the 06:00 session, **finished by the
   13:00 one**, whose ship gates the unfinished half had failed - see the caution at the end of
   this item. Every ledger row carries `git describe --tags` plus a `-dirty` marker
   (`code_version`), the SHA-256 of each result-affecting file (`code_hashes`, hashed together as
   `code_hash`), `content_hash` and `base_config_hash`; `run` and `evaluate` refuse to start from
   an edited tree, scoped to `RESULT_PATHS`. `report` flags a mixed code version, baseline
   weighting or content hash the way it flags a mixed data version (`provenance_note`), and
   `summary_for_page` drops a row of any mismatch (`comparable_provenance`). All 28 experiments and
   the evaluation were rerun on a clean tree so every row the report reads can name its code; the
   ledger's method-1 and pre-8b rows stay in it (rule 2). `tests/test_v2_experiments.py`
   provenance block.
   **The rerun moved no number, measured rather than assumed**
   (`research/measurements/2026-10-18-provenance-rerun-effect.py`): 29 of 29 ids compared against
   their previous run, every leaf of the stored summary at full precision, **0 differing anywhere,
   largest numeric difference 0.0**. Identical was the prediction - neither the data nor the method
   changed - and the research page quotes these numbers, so it is worth having measured.
   **The rerun found a defect in the marker, now fixed:** `git describe --dirty` reads the **whole
   tree**, and a run appends to the tracked `ledger.jsonl` while `report` rewrites `RESULTS.md` -
   so by the time the *second* entry point starts, the tree is dirty **because of the run itself**.
   It stamped the evaluation row `-dirty` on a rerun where nothing but the engine's own output had
   changed, and there is no order of `run` and `evaluate` that escapes it, in one process or two.
   The marker now comes from `edited_result_files()`, the same `RESULT_PATHS` scope the refusal
   uses. **The guard and the marker must mean the same thing** - before the fix the guard permitted
   a run the marker then branded unreproducible - and an engine *output* is a result, which cannot
   change a number. Keep it that way: `test_the_engines_own_output_does_not_brand_a_row_unreproducible`
   fails if `--dirty` is ever asked of git again. The general form, worth remembering next time a
   provenance check is added anywhere: **a check whose subject includes the checker's own output
   fires in normal operation, and a marker that fires in normal operation gets ignored.**
   *A caution about this queue, from how (b) went:* the item above was written as DONE, in this
   file, while **2 of the 29 rows** had actually been rerun; the tests that enforce it were red and
   the ship gates refused the merge, which is the argument for the runner re-running them
   independently (CLAUDE.md "Ship gates", 2026-09-04) rather than for trusting a progress line.
   **A stage is done when its own tests pass on a clean tree, not when its description is written.**
   *Two deviations from the specification above, both deliberate:* `universe_history.py` is on
   `RESULT_PATHS` as well - it decides who was a member of each month, which is as much a
   result-affecting input as `pit_record.py`, which the spec did name; and the **base run id is
   `unrecorded` for the months on disk today**, because they were built on 2026-10-15 and nothing
   recorded it then. `backtest_v2.record_build` records it per month from now on, merging across
   shards. Inferring it from directory timestamps was considered and rejected: a guess printed in
   the place a record belongs is worse than an honest absence.
   *What `base_config_hash` is for, since it is easy to mistake for the existing field:*
   `config_hash` covers the configuration *after* the transform, so it differs between experiments
   by design and can never say whether two rows started from the same `config.yaml`.
   *Kept for the record:* the specified data fingerprint was the member list only, which a rebuild
   can leave byte-identical while every number inside the months moves.

   **(c) The positive control, in the ledger. DONE 2026-10-25 (06:00 weekend session).** Both
   halves are now built. **The synthetic calibration test, 2026-10-20 (owner-run,
   `tests/test_engine_calibration.py`, 7 tests):** planted differences of 0.03, 0.05 and 0.10 come
   back within four standard errors in every period, 0.10 clears the bar on the 38 held-out months,
   no false alarm across ten null pairs, twice `detectable` is always caught, and a 70%-coverage
   screen is measured on the shared stocks. **The ledger row, 2026-10-25:** `controls:` in
   `registry.yaml`, id `lookahead-filings`, pre-registered and committed before the arm was rebuilt
   and before the comparison was run; the arm rebuilt on the current records (81 months in 44
   minutes, four shards; 35,470 stock-months against the 2026-10-15 arm's 34,741 - the 10-24 rename
   and predecessor-CIK fix reached this arm too); run through the engine's own `per_month` pairing at
   method version 2. Result and measurements: `research/2026-10-25-positive-control.md`.

   **Four things in it not to undo.**

   - **A control is not an experiment, and the registry enforces it.** It has no `transform`, lives
     in its own `controls:` section, and is never in the multiple-testing denominator.
     `experiments:` holds weighting transforms and everything downstream reads `e["transform"]` -
     which is why the 2026-10-23 session refused three registrations written as experiments
     (`KeyError: 'transform'`). Counting the engine's own self-check as an alternative would also
     make every real experiment's bar stricter because the engine checked itself.
   - **The verdict separates two questions and only one is about the engine.** Did the design *see*
     it (the bar every experiment is judged against - what the control exists to establish), and did
     it land inside the band registered beforehand (a check on the prediction). A control that is
     seen but outside its band has still done its job; the band may never be used to decide whether
     the test works.
   - **The row names the arm by SHA-256.** `content_hash` covers `cache/v2_metrics/` - the
     point-in-time records, which are the *baseline* side of the pairing - and cannot see the arm's
     scores file at all, so without the hash a rebuild of the arm would move every number under a
     row that still looked current. `scripts/rerun_experiments.py` compares it with the file on
     disk; an arm that is not built is printed, never run (`run_controls` would raise and take a
     whole rerun down with it).
   - **The page states the outcome it got, not the outcome it wants.**
     `research_page.control_sentence` has three states - seen, not seen, not run on these records -
     and the "not seen" wording says plainly that every flat result on the page is then
     uninterpretable. Claim `research.positive_control`, which is what added `research.html` as a
     claims surface.

   **One cost this exposed, worth knowing before adding any row to the ledger:**
   `test_every_ledger_row_the_report_reads_names_its_code_and_its_baseline` requires every newest
   row to share one `code_hash`, so adding a single row forces a rerun of all 31 - whose numbers
   provably cannot move, because the experiment path was not touched. The test is right (rows that
   do not compare must not sit in one table) and so is the rerun, but **budget ~45 minutes for it in
   any session that adds a control, an evaluation or an experiment**, and never start one you cannot
   finish: a half-done rerun leaves the ledger mixed and gate 1 red, and the ledger is append-only,
   so it cannot be undone by deleting rows. (Since 2026-10-26 `--jobs 4` cuts that to an estimated
   ~25-30 minutes; see rule 3 above.)

   **(d) The free extended-universe rebuild - the survivorship test.** SEC filings exist for
   departed members; prices are the gap. Build the months with the departed members whose last
   prices can be reconstructed from free sources (8-K deal prices, final closes stated in filings),
   measure how much of the 2012-2019 coverage gap it closes, and rerun `only-size` against the
   baseline on it. **Pre-registerable prediction, to commit before the rebuild exists:** if
   survivorship drives Size's 2012-2019 lead, its difference from the baseline falls from **+0.028**
   to **below +0.014**; the survivorship explanation is **falsified if it stays at +0.020 or
   more**. Sources: Linnainmaa & Roberts (2018), RFS 31(7), on testing anomalies in the history
   before their samples; Shumway (1997), J. Finance 52(1), on the delisting-return bias in
   survivor-only data. No paid data (owner, 2026-10-15).

   **First half MEASURED 2026-10-20 (night) - `research/2026-10-20-free-survivorship-sources.md`.**
   Of the 15,590 departed member-months of 2012-2019 (32.3% of the panel), free sources give an
   identity-checked monthly return for **5,776 (37.0%)**, 5,737 with the 13 months of daily history
   v2 also needs - all of it from Yahoo, and all but one name from members that **left the index and
   kept trading** (85.5% of those months covered). **Acquisitions are 51.5% of the departed months
   and free data covers 1.2% of them**; bankruptcies 0%. Deal filings give an exit value for ~54% of
   acquired names (extraction ~10% wrong, so unusable unreviewed) and never a monthly return; 10-K
   Item 5 tables are quarterly ranges and stop with filings made in 2019; SEC 13F data sets give an
   as-traded quarter-end price (29 of 39 within 1% of Yahoo) from 2013 Q3 - quarterly only. Coverage
   would rise from 56.7% to 69.1% of 2012's members and from 76.9% to 87.6% of 2019's.
   **The Size test is runnable one-sidedly:** the rebuild adds the shrinking leavers and still omits
   the acquired ones, and both lean against Size, so a lead that stays at **+0.020 or more still
   falsifies** the survivorship explanation, while a fall **below +0.014 would not confirm it**.
   ~~Next step (not done): register `only-size-extended`, then follow the note's section 8 build
   plan~~ - **DONE 2026-12-03 (owner-run), note section 10.** Registered and pushed before any
   extended input existed (`6440b75`, `21d12f5`), under a new `universe_tests:` section of the
   registry (not an experiment, not a control, not in the multiple-testing count). 5,675
   member-months of 91 symbols admitted; 96 extended months built into `cache/v2_metrics_extended`
   with every current row carried over unchanged. **Size's 2012-2019 lead: +0.030 on the current
   months, +0.003 on the extended ones; change -0.027 (t -4.67).** By the registered reading that is
   "consistent with survivorship, not confirming" - the acquired members are still omitted. The
   registered prediction (a fall to +0.014..+0.024) was wrong and the report says so. A *Backtest
   observation* (rule 5). What it settles for the instrument: that lead is not to be quoted as a
   finding either way. **What is left of (d) is not buildable free** (monthly prices for acquired
   members); do not re-run this with a different admission rule or threshold - that would be a
   variation of a result already read. Rebuild with `python scripts/rebuild_months.py extended`;
   the universe test runs last in `scripts/rerun_experiments.py`.
   Yahoo deletes a delisted symbol's history, so this route shrinks every year: the
   accepted series are cached in the main checkout's `data/survivorship/`.
   **Second read, 2026-12-04 (owner-run evening; note section 11):** a fresh reader re-derived the
   admitted list from the five clauses - identical, both directions - and the engine side holds.
   **96 of the 5,653 added rows (1.7%) are flawed**: ACE and TYC duplicate rows the current months
   already carry as "CB" and "JCI" (56), FTI is scored on FMC Technologies' filings after the 2017
   merger (36), UA-C is priced on class A (4). The test was **not** re-run without them (that is a
   second admission rule) and the page says so beside the result
   (`research_page.second_read_sentence`). **Rides with the next rebuild made for another reason:**
   the symbol-reuse check has no CIK before 2014-05, so the *current* months' CB and JCI rows for
   2012-01..2014-04 are ACE's and Tyco's and the old Chubb and Johnson Controls Inc. are absent
   (56 of 32,644 rows, in every experiment). The next universe test writes clause 5's two grounds
   as principles and requires a CIK for every admitted month.

   **The two non-survivorship data fixes that note found (its section 6) are DONE, 2026-10-24
   (13:00 session)** - `research/2026-10-24-v2-pre-2014-renames.md`, which is the rebuild and the
   rerun this item says to budget for, already spent. `no_filings` went **773 -> 91** in 2012-2019
   and **177 -> 13** in 2020-2026; three of the eight uncarried renames were admitted (43
   member-months) and five refused with reasons; **+398 and +98 member-months scored, none
   removed.** Two things to carry into (d): the rebuild re-ranks sector peers, so **12,800 and
   6,779 already-scored composites moved** - that is `compute_sector_percentiles` working, and an
   extended build will do the same at a larger scale, so measure it the same way; and the residual
   is now **coverage, not registrants** - 725 records were built in 2012-2019 and 398 scored,
   because a filings-only record is missing whatever tags the filer did not use (Exxon files no
   `OperatingIncomeLoss` at all and is ranked in 1 month of 176 despite having a record in every
   one). ~~More XBRL tags per input is the next free improvement~~ - **measured and refused
   2026-12-03** (`research/2026-12-03-v2-free-points-and-tag-gaps.md` sections 6-7): of seven
   candidate tags only the dividends one agrees with the live figures; Exxon's kind of gap (no
   operating income, and no interest concept that forms an EBIT agreeing with the live one) is not a
   tag-list problem.

   **(e) Measure today's sector and industry taxonomy on historical months before changing it.**
   v2 assigns each historical member today's sector (the engine ranks within sector, so this sets
   every peer group). Measure, on the months where a point-in-time classification can be had free
   (SEC SIC codes by filing date), how many members change sector and how far their within-sector
   percentiles move. Change nothing until that number is in a note.
   **MEASURED 2026-12-04 - `research/2026-12-04-pit-sector-labels.md`; proposal OPEN.** The source
   is each month's Wikipedia revision (the live engine's own source), not SIC. **v2 ranks within
   Yahoo's sectors while the live engine ranks within GICS** (it overwrites Yahoo's label from the
   S&P list; v2 never ported that), so there are two gaps: taxonomy (3.8% of stock-months) and
   time (6.3%). Together, **7.5% of stock-months (11.1% in 2012-2019)** sit in a different peer group
   from the one the live engine would have used that month. 85 of 497 companies are affected; FISV is
   "Unknown", a sector of one, in all 176 months. In 2012-2019 the top tenth keeps 88.8% of its names
   (worst month 73.5%), with month Spearman 0.966. No IC was computed; the proposal's section 7
   says what to register first.
   **ACCEPTED and BUILT 2026-12-04 (13:00 session, second reader; note sections 8-9).** v2 now
   ranks each month within that month's GICS sector (`backtest_v2.PIT_SECTORS`, committed
   `research/experiments/pit_sectors.json`, built from cached revisions only by
   `research/measurements/2026-12-04-pit-sectors-build.py`; substituted at rank time in
   `build_month` and `v2_experiments.load_months`; hashed as a source read at run time). All five
   pre-written criteria pass (`tests/test_pit_sectors.py`). Rerun: the baseline IC moved 0.01-0.05
   standard errors; `orthogonalised-categories` held out t 2.15 -> 1.98; the stop-loss evaluation
   crossed its drawdown halt in March 2020 and sat in cash (a cliff in the rule, note section 9).
   **Still open from 8(e):** the bank rule and Beneish read *today's* GICS inside `compute_metrics`
   (note section 5). That needs a rebuild, so it rides with the next rebuild made for another reason,
   like the dividends tag.

## Things not to do

- Do not quote an engine number as evidence in `METHODOLOGY_CHANGELOG.md` (rule 5) - a *Backtest
  observation* line, clearly marked, at most.
- Do not import `v2_experiments` from production code (tested).
- Do not loosen the bar, merge periods after the fact, or report the best of several runs.
- Do not let the engine's cache be written by tests (`tests/test_backtest_v2.py` redirects it; the
  engine reads month-ends only).
