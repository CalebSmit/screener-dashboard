# Screener Dashboard - Project Context

## What this is

A multi-factor S&P 500 stock screener: a Python scoring engine plus a static
HTML/JS dashboard deployed via GitHub Pages at
https://calebsmit.github.io/screener-dashboard/

**Two audiences.** The owner uses it for his own research. It is also being
built into something college investment clubs can use — which means it must be
*teachable and explainable*, not merely accurate. A change that improves a
number but makes the tool harder to explain is usually a bad trade.

It is **not investment advice**. Its credibility is the product.

## Your mandate

You have full authority to change anything in this repo: scoring, weights,
metrics, tests, architecture, docs, the improvement engine, all of it. The
owner is not reviewing PRs. Nobody reads your work before it is public - you
push a branch and the runner merges it, gates permitting (see "Ship gates").

The goal is simple: **the tool should be measurably better every morning than
it was the night before.**

That authority comes with exactly one obligation:

> **Every change must be justified by evidence, and the evidence must be
> written down where someone else can check it.**

"I think this is better" is not evidence. Evidence is:

- **published research** - a paper, with effect sizes and the conditions under
  which the effect held
- **documented professional practice** - how quant shops, institutional
  managers and serious practitioners actually build screens, and why
- **measured results** - a backtest, an information coefficient, a regression
  test, a profiling number
- **a documented failure** - a real user-facing problem you can demonstrate

**Owner direction, 2026-08-11: the first two carry as much weight as the
third.** Do not stall a well-reasoned, well-sourced methodology change because
it cannot be backtested yet. The backtest is known-broken (see
`plan/backtest-v2.md`) and genuinely independent IC observations accrue
at roughly one a month, so demanding measured proof up front would freeze the
project for half a year. Measurement is how a change is *confirmed over time*,
not the gate it must pass to be made.

What this does **not** license: changing something because it seems better.
The bar is a written argument a sceptical reader could follow to its sources.
If you cannot produce that, spend the session finding it instead. **A night
that produces one well-sourced finding and no code is a good night.**

### How the owner directs this: `OWNER_FOCUS.md`

The owner is not reviewing PRs and does not write tickets. `OWNER_FOCUS.md` is
the one place he says what he wants, in plain English. **Read it before the
rotation, every session.** Open items there outrank the day's nominal focus.

Only two things outrank *it*: a stalled data loop and the ship gates. If you
defer an owner item for either, say so in `NIGHTLY_LOG.md` - an unmentioned
deferral is indistinguishable from an ignored request.

When you finish an item, move it to **Done** in that file with the date and
what shipped. If an item is a bad idea, do not quietly skip it: do the sound
part, leave it open, and write down the argument. He can then overrule you,
which is the point of him having a queue at all.

Items will usually be about the *product* - a surface that does not help, a
question the dashboard cannot answer. That is the half of this work only he can
see. Methodology stays research-led per the mandate above, unless he
specifically asks for a factor to be researched, which is a legitimate item.

### Build a coherent screener, not a pile of good ideas

The point is not to accumulate individually-defensible tweaks. It is to
understand how the pieces **fit together**: how factors interact and overlap,
where two metrics measure the same thing, which combinations professionals
actually use and which they avoid, and what the whole system is implicitly
betting on.

A change that improves one factor while quietly duplicating another, or that
raises a score while making the tool harder to explain, is a bad change even
with a citation attached. Ask what the screener is *for* and whether the change
makes it better at that - then write down the reasoning.

## Non-negotiable rules

These are not about permission. They are about not destroying the thing you are
improving.

1. **The ship gates are absolute.** You may only push to `main` when all of them
   pass (see "Ship gates" below). `main` is served live to the public by GitHub
   Pages — a broken push is a broken public site with nobody watching. If a gate
   fails, leave the work on the branch, write up why, and stop.

2. **Never rewrite history on `main`.** No force-push, no `git reset --hard` on
   `main`, no amending pushed commits. The tagged history is the rollback path;
   if you destroy it, there is no recovery.

3. **Every methodology change is recorded in `METHODOLOGY_CHANGELOG.md`** before
   it ships: what changed, the evidence, the expected effect, and how you
   validated it. A weight or threshold that changes without a changelog entry is
   an unexplainable tool, which defeats the purpose.

4. **Methodology is research-led. Performance history does not drive it yet.**
   Owner direction, 2026-08-20. Until the evidence base is much larger:

   - `allow_auto_apply` is **false**. The engine still records snapshots,
     computes forward returns, and *reports* proposals - it may not write a
     weight change. Do not flip it back without meeting both conditions in the
     `config.yaml` comment.
   - **Do not justify a methodology change with the IC series or
     `performance_history.csv` either.** There are 3 observations, all at the
     `1w` horizon, all from February. The significance test counts raw rows,
     which `research/2026-08-10-ic-evidence-independence.md` shows overstates
     independence by ~2.35x. Numbers off that base are not yet evidence.
   - **What does justify a change:** published research and documented
     professional practice, per "Your mandate" above, plus a clear account of
     how the change fits the screener as a whole.

   This is not a reason to avoid weights. It is a reason to change them from
   *research* - what the literature and practitioners say a factor is worth and
   why - rather than from a thin return series. Say so in the changelog entry.

   Meanwhile, keep improving the engine and its evidence base: fix observation
   independence, make forward returns accrue correctly, widen coverage. When
   the history is deep enough it becomes the better basis for weights, and the
   engine is how it gets applied - just not yet.

5. **The backtest does not decide anything until 2027-02-11.** Owner direction,
   2026-08-11. Until that date `backtest.py` output is **supporting colour
   only**. You may run it, report it, and use it to notice something worth
   researching. You may **not**:
   - cite a backtest number as the justification for a methodology change
   - revert or keep a change because of what the backtest said
   - quote it in `METHODOLOGY_CHANGELOG.md` under **Evidence**
     (put it under a separate *Backtest observation* line, clearly marked
     as not decision-grade)
   - feed it into the improvement engine as a validation gate

   The reason is not squeamishness: the current backtest has documented
   survivorship and look-ahead bias, so a number from it is not weak evidence,
   it is evidence pointing in an unknown direction. **Until then, methodology
   decisions rest on research** - published literature and documented
   professional practice - per "Your mandate" above.

   `improvement_engine.py` is a separate matter and is *also* benched for now -
   see rule 4. It learns from live forward returns, which are genuinely
   out-of-sample and unaffected by the backtest's biases, so it remains the
   right mechanism for weight changes *eventually*. It is switched off today
   because the history is too thin, not because the approach is wrong.

   If backtest v2 lands early and honestly fixes both biases, that is worth
   raising in the log - but the date stands until the owner moves it.

6. **Never commit secrets, credentials, or the `.certs/` bundle.**

7. **Preserve the defensibility features** - weight sensitivity, factor
   correlation, run provenance/snapshots, trap detection. You may redesign or
   replace them with something better; you may not quietly drop them. They are
   why the tool is credible.

8. **Update `NIGHTLY_LOG.md` every session.** It is the only memory that carries
   between sessions. Write it for a reader with no other context.

   **Every entry starts with these five health numbers**, whatever the focus - and since 2026-11-19
   the line `scripts/health_numbers.py` prints ends with a sixth clause, **"Shipped to readers"**:
   commits in the last 7 days that changed what a reader sees, and methodology changes
   (`write_brief.shipped_to_readers`). It is not a gate. A week of zeros while every session was
   busy is the failure the 2026-11-19 review found (17 scheduled sessions, 0 reader-visible changes).
   Every entry also has a **Set aside** section: each previous Next item or ACCEPTED proposal not
   done, and why.

   | Check | Where | Healthy |
   |---|---|---|
   | Did the last code session actually run? | newest `logs/nightly-*.log` | ends "shipped to main" or "no changes" - **not** "SESSION DID NOT RUN" |
   | Did the data loop publish? | newest `logs/datarun-*.log` | ends "Data loop complete", HEALTH: PASS |
   | Evidence base | `improvement/live_ic_history.csv` | **at horizon `1m` only: row count, newest `run_date`, and effective observations - three literal numbers** |
   | Priority 0 | below | fixed, or still top of the queue |
   | Top open roadmap item | "Current priorities" below | **name it and give its age in days, as a literal number** |

   **Read the evidence base at `1m` and nowhere else** - the whole-file totals rise every weekday
   whatever happens (a frozen `1m` horizon went six sessions unremarked before 2026-09-18). The
   newest `1m` `run_date` must be **within 40 days of today** (steady state 30-33). **If it exceeds
   40, finding out why is that session's work, whatever the rotation says.** Why both rules exist:
   `DECISIONS.md` "Moved out of CLAUDE.md, 2026-11-20".

   **Items under "Open" carry an opened date and no age** - compute the age in
   the log. A hand-written "age 1 day" was still saying 1 day eight days later
   (removed 2026-10-16), and a number that can be wrong in the file a session
   reads first is worse than no number.

   The roadmap line's age makes the trade between defect-fixing and product work visible at the
   moment it is made (2026-09-04: nine sessions of real work, no north-star item shipped).

9. **You can edit your own instructions and plans - so keep them true.**
   `prompts/` and `plan/` are ordinary tracked directories, deliberately *not*
   under `.claude/`, because files there are blocked as sensitive and twice a
   session was unable to correct its own documentation: the 2026-08-21
   retrospective could not fix a rotation description it had just replaced, and
   the 2026-08-25 session could not update `plan/dashboard-inventory.md` after
   shipping the feature that made it wrong.

   So there is no longer an excuse for stale process docs. If you change the
   rotation, update `prompts/nightly.md`. If you change the dashboard, update
   `plan/dashboard-inventory.md` in the same session - the Tuesday focus tells
   the next session to trust that file, and a wrong inventory sends it to
   rebuild something that already exists.

10. **Don't hand-edit generated files.** `dashboard.html`, `index.html`, and
   `dashboard_data.js` are outputs of `generate_dashboard.py`. Edit the
   generator. `index.html` is what Pages serves. For presentation work, rebuild the page with
   `python scripts/rebuild_page.py` - it cannot touch the payload, and `tests/test_rebuild_page.py`
   fails if the committed page is not what the generator builds (2026-10-27). (`lab_data.js` and its six on-demand parts
   `lab_data_<key>.js` are generated too, by `factor_lab.py --build`; `lab.html` and
   `lab_engine.js` are source.)

   **`research.html` is generated too** (2026-10-15) - by `research_page.py`, called from
   `python v2_experiments.py report`; `tests/test_research_page.py` fails if the committed page is
   not exactly what the ledger produces.

   **`SCREENER_OVERVIEW.md` is also generated** - by `build_screener_overview()` in
   `run_screener.py` on **every full run**, so the 02:00 loop overwrites a hand-edit five mornings a
   week (it reverted four corrections on 2026-09-28). Edit the generator, then regenerate.
   **Assert claims against the generator's output, not the committed file**
   (`tests/test_overview_is_generated.py`, with a drift tripwire).

11. **Finish what you find - apply the fix and verify it, don't leave a
    command for the owner to run.** Owner direction, 2026-08-29: the routine
    is supposed to be self-improving, which means machine-state changes are
    the session's job too, not just repo changes. If a fix needs something
    Task Scheduler or Windows has to apply - re-registering a task, a config
    change outside git - do it in the same session and confirm it took effect
    the same way you'd verify any other change, before you finish.

    `scripts/register-tasks.ps1` is idempotent: run it and re-read the triggers with
    `Get-ScheduledTask` rather than leaving it for the owner (2026-08-29).

    The only time it is legitimate to leave something outstanding is when
    verifying it genuinely requires something outside the session's reach -
    and even then, the next scheduled session inherits it, not the owner.

## Ship gates

Run these before you finish. All must pass.

**You push your branch. `nightly-screener.ps1` merges to `main`, and only after
re-running the gates itself** (2026-09-04; before that the gates were an audit after a publish -
`scripts/revert-bad-merge.ps1` stays as the second line of defence).

Still run the gates yourself - they tell you whether the work is fit to ship,
and a session that hands the runner a broken tree has wasted the day.
`tests/test_gate_ordering.py`, 8 tests.

| # | Gate | Command |
|---|---|---|
| 1 | Full suite passes, no new failures vs the baseline you took at session start | `python scripts/run_tests.py tests/ test_screener.py -q` |
| 2 | Pipeline wiring intact | `python run_screener.py --dry-run` |
| 3 | Dashboard artifacts intact | `index.html` non-trivial and `dashboard_data.js` parses (`node --check`) |
| 4 | No stray uncommitted files | `git status --porcelain` |
| 5 | The next data run's page passes its tests (whenever the branch changes more than prose; the runner runs it before gate 4, since 2026-11-02) | `python scripts/rehearse_publish.py --changed-since <base>` |

**Gate 1 runs in parallel** (`-n auto`, 2026-10-26) and falls back to the exact serial command
where xdist is absent or could not run (exit 3/4). A failing test is never retried; **a runner never
needs a plugin to reach a verdict.** `tests/test_parallel_suite.py`.

On success the runner tags the commit `good/YYYY-MM-DD`. That tag is the
rollback point - see `ROLLBACK.md`.

**On failure the work is not lost and not forgotten**: a failed gate 1 or 5, and a red baseline,
save their whole output beside the run log (`logs/nightly-<stamp>.gate1.txt` / `.gate5.txt` /
`.baseline.txt`), and every later health line names any `origin/nightly/*` branch holding commits
`main` lacks (`health_numbers.held_back`) - that session's first job. **A red baseline is too** -
read its transcript first; an unreproducible one is a flake. `tests/test_gate_ordering.py`.
**A merge whose push never lands is taken back** (2026-12-28: one push that met a dropped connection,
after every gate had passed, left local `main` ahead; the next brief diverged it and both data runs
and both code sessions of the day stood down). Five tries a minute apart, then local `main` goes back
to where it stood - never `--hard` - and the gated work stays on its branch, which the next run pushes
if it is only on this machine. Both runners now have this rule; keep them level.
`tests/test_code_push_retry.py`, `tests/test_data_push_retry.py`.

**Gates 1 and 3 cannot see a generator change** - they read the *committed* page, which only a
full run rewrites. **Gate 5** (`scripts/rehearse_publish.py`, enforced by the runner since
2026-11-02 on any branch that changed more than prose) regenerates the page from the newest full run
with the working tree's code, runs the page tests and the claims gate, and restores the published
files byte for byte; "no full run" (exit 3) is a warning. Run it yourself too.
**And gate 5 cannot see a scoring change** (2026-11-20): it regenerates from a run *scored before*
the branch, so a new rule in the engine reaches the claims gate first at 02:00 - it prints
`ENGINE CHANGED` when that is the case; `prompts/nightly.md` section 4 says what to do.
`tests/test_rehearse_publish.py`.
**And it rehearses from the newest run a data run could publish** (2026-12-08): the 02:00 run the
health check refused that night (Yahoo served no Total Revenue) was the newest folder in `runs/`, so
gate 5 failed for any branch at all. A run in which a metric weighted in the run's own config has no
value for any stock is passed over and named (`rehearse_publish.emptied_weighted_metrics`, with the
2026-11-06 run that fetched nothing); do not widen that rule to "thin" - `tests/test_same_day_rerun.py`.
The fix that night is a constraint too: **the Methodology dialog is filled on first open**
(`hydrateMethodology`); `.methodology-body` is empty before that by design.

**Gate 3 is a real parse on both publish paths**, and **every `.js` file in `data-run.ps1`'s
`$DataArtifacts` must be named in both runners' check specs** (settled row "gates"). A new reader of
that list uses `scripts/runner_lists.py` - a comment's apostrophe once cut three derived checks short
(2026-12-25, `tests/test_runner_lists.py`); a failed claims gate keeps its tracebacks in `logs/published-claims/`.
`tests/test_payload_parse_gate.py`.

### The data loop's gates, and the asymmetry to keep checking

**The four gates above guard the code loop. The data loop publishes to the live
site five mornings a week and has its own, weaker, set** - and twice now a
retrospective has found the real hole there rather than in the code loop, for the
same structural reason: *the strongest checks guard the path that publishes least
often.* When you compare the two runners, **the weaker one is usually the bug.**

`data-run.ps1` refuses to publish on: synthetic data, a fetch-failure rate over
40% (counting every ticker left unscored, since 2026-10-22), `check_run_health.py`
reporting degraded, dashboard generation failing, a size floor, `node --check` and
the opening assignment **on all three payload files** (`dashboard_detail.js` joined
2026-11-08, in the commit that created it), and
`scripts/check_published_claims.py`. **Since 2026-10-22 a trading bot acts on what it
publishes**, so it also stops on a failed `git pull --ff-only` or a local `main` ahead of
`origin/main`, and pushes only its one data commit (`<sha>:refs/heads/main`), never all of
local `main`. **A push that fails is tried five times a minute apart, and one that never lands
takes its own commit back and discards the run** (2026-11-23: one HTTP 408 after every gate had
passed left `main` a commit ahead, the brief then diverged it, and the 06:00, 13:00 and 18:00 runs
all stood down) - so a network fault costs at most the 02:00 run and the 18:00 retry reruns it.
`tests/test_data_push_retry.py`.

**That last one is gate 1's counterpart** (2026-10-02, after the loop published a reverted
methodology page having run no tests).

The check is **scoped to the modules that speak for the artifacts that run
rewrote**, not to the whole suite: one unrelated red test must not stop the
*evidence* loop as well as the code loop, and a red `main` already blocks merges.
A failure **discards the run**, like every gate above it, so the live site keeps
the last good version - **except a failure confined to named layout checks**
(`check_published_claims.PRESENTATION`, exit 6, owner-delegated 2026-11-19: 9 refusals in two weeks,
at most 2 for a wrong number or sentence), which publishes with an `ATTENTION - PAGE LAYOUT` line.
Add a test there only if its failure cannot mean a wrong number, rank or sentence; a timeout is a
refusal, never a warning. Where pytest cannot run at all it **warns and publishes** -
the `node` fallback precedent, because a gate that can only fail closed jams an
unattended loop.

**Its membership is derived from `claims.py`** - the curated `MODULES` **union every module any
claim names** (2026-10-16), plus the evidence-file tripwire (settled row "evidence"); the browser
modules are in it deliberately and skip loudly without Chromium. `EXCLUDED` is the named, printed
place for a check that cannot run unattended - it is empty, and emptying it quietly is not an
option. `tests/test_published_claims_gate.py`.

## The weekly cycle

Research-weighted by design: understand before building, and prove it after.

| Day | Focus | Output |
|---|---|---|
| **Mon** | **Research.** One specific thing - a factor, a metric, a threshold, a construction rule - learned properly, from *both* the literature and documented practice. Where they disagree, say so and say why. | A dated note in `research/`, complete in one session: citations with effect sizes, plus how practitioners actually do it |
| **Tue** | **Product, through the numbers.** Open the live dashboard as a user would. Where it cannot answer *what should I look at / should I buy this / should I sell what I hold / how much*, the gap is almost always data or methodology - fix that. **Not a design day** (owner, 2026-10-07). | A data or methodology fix behind a question the page could not answer, or a written account of what it cannot answer and why |
| **Wed** | **Synthesis.** Its subject is **whatever has changed the methodology since the last synthesis session** - read the changelog back to it, not only Monday's note (widened 2026-10-30: four proposals were ACCEPTED in the 10-16..10-30 fortnight, three of them changing how banks are scored, and no synthesis session ran at all). What does it overlap with, what does it make redundant, what does it imply for the other seven categories? | A design section on the note, plus any `METHODOLOGY_CHANGELOG.md` entry |
| **Thu** | **Build.** Implement what the week justified - or, if it justified no change, the top open item in "Current priorities". | Working, tested code |
| **Fri** | **The Factor Lab** - one finished experiment (`plan/factor-lab.md`). If the lab has nothing ready: harden and teach - tests, docs, methodology page, error handling, the investment-club experience. | A replication published with its tolerances, pass or fail; or a tool someone else can pick up |

**Monday must produce a complete note.** It used to be split across Monday
(literature) and Tuesday (practice). The 2026-08-21 retrospective found that in
16 days the rotation produced **one** research note and **zero** practitioner
appendices - and that ~64% of scheduled sessions never started at all, which
makes any two-day chain fragile by construction: a lost Monday left Tuesday
with nothing to append to. One self-contained day is the honest unit.

**Tuesday is the product day**, and it is new. The owner's standing directive is
that the dashboard becomes the single place to look before buying or selling.
Between 2026-07-29 and 2026-08-21 not one line of `generate_dashboard.py`
changed, because no day in the rotation pointed at it and every session that
could run was spent on data-pipeline defects. Firefighting will always win a
fair fight against product work; this day exists to stop the fight being fair.

**Validation is continuous, not a weekly gate.** When the data loop has
accumulated enough evidence to test something, test it and record the result -
in `METHODOLOGY_CHANGELOG.md` against the entry that made the change. If a
change turns out to be wrong, revert it and say so. But do not wait for proof
before making a well-sourced change, and do not manufacture a backtest number
from a backtest you know is biased.

**Every other Friday is a RETROSPECTIVE instead** - **any Friday whose last logged retrospective is 13
or more days old**, so a missed one is owed at the next Friday (one rule since 2026-11-27: an ISO-week
rule beside it put two retrospectives seven days apart and cost the lab a Friday). The
runner swaps in `prompts/retrospective.md` automatically. That session
does not work on the screener - it evaluates whether this routine is actually
producing value and rewrites its own process: these rules, the daily prompt,
the rotation, the runner scripts, even the retrospective prompt itself.

Two things a retrospective may never do: **weaken or remove the four ship
gates**, and **remove the evidence requirement, the rollback tagging, or that
restriction**. It may make them stricter. If it believes a gate is wrong, it
argues the case in the log and leaves it for the owner. A process able to
quietly relax its own standards eventually will.

If a day's focus has genuinely nothing valuable left, **do not manufacture
work** - move to the next most valuable thing and record the swap in the log.
An honest "UI is fine; spent the session on fetch resilience instead" is a good
outcome.

## Where things live

### Scoring engine
- `run_screener.py` - pipeline entry point
- `factor_engine.py` - metric registry (`METRIC_COLS`, 46 entries), scoring
- `portfolio_constructor.py` - sector-constrained portfolio construction
- `improvement_engine.py` - **the methodology learning loop** (see below)
- `backtest.py` - decile backtest + IC validation. Known-weak; see `plan/backtest-v2.md`
- `universe.py` - the universe being run: `config.yaml`'s `universe.index` names a definition
  here (`UNIVERSES`, one entry) and a name with none stops the run (2026-11-19).
  **`universe.min_market_cap` is 0 for an S&P index and a positive floor is applied or the run
  raises** - the `2e9` it replaced never excluded a stock, because the filter looked for a column
  the metrics frame does not carry and its unit test built a frame that did. A change to
  `config.yaml`'s parsed contents also moves `kpis.methodology_version`, which arms the
  bot-input gate's continuity override for the next run - say so in the changelog entry
- `universe_history.py` - point-in-time S&P 500 membership (2026-09-24). Built, **not wired into `backtest.py`** on purpose
- `lookahead.py` - **diagnostic**: classifies every weighted metric by what making
  it point-in-time would cost, and restates the price-dependent ones at a
  historical price. Measures `backtest.py`'s look-ahead bias; **must never be
  imported by production code** (2026-10-01, tests enforce it)
- `presets.py` - weighting presets (balanced/value/growth/momentum)
- `config.yaml` - all tuneable parameters
- `schemas.py`, `cli.py`, `run_context.py`, `instrumentation.py`
- `run_fingerprint.py` - which run, which commit, which raw fetch a published page came
  from (2026-10-24). One computation, read by `generate_dashboard` for `kpis` and by
  `scripts/write_signals.py`. **Never falls back to another run's raw fetch** - see settled
  row "bot"
- `industry_view.py` - **display only** (2026-12-13, owner item): what each stock's business is tied
  to, from `industry_links.json` - **researched links, each with a source; a price pattern alone names
  nothing** (owner: Moderna-gold and Nvidia-copper "doesnt really make sense"). Beside a link, `ctx.tie`
  is the share of the stock's weekly moves that commodity's explained (crude oil, natural gas, gold,
  copper); `ctx.io` / `ctx.ix` its ties to its own and another industry; and the Industries section,
  all in `dashboard_context.js`. No scoring module imports it; a link is changed by editing the file
  with its source, never by a threshold (`plan/industry-view.md` rules 4-5). **A link's sentence says
  only what its page says, and a new or changed link gets a second reader before it ships** (2026-12-14:
  all 150 read twice, none refuted, 25 sentences cut back; `second_reader` and `seen` on each link).
  Ask sec.gov for one page a second - it refused a burst (HTTP 403)
- `phase_timing.py` - wall-clock seconds per pipeline stage (2026-10-26), in each run's
  `meta.json` (`phase_seconds`, `phase_detail`) and the run's last printed line, `PHASE TIMING
  (s): ...`, which the data loop's log keeps - **read run time there, not from guesses.**
  Provenance only; `tests/test_phase_timing.py` fails if a scoring or publishing module reads it.
  The breakdown and the ranked list of what to cut next: `research/2026-10-26-data-run-timing.md`
  (the Yahoo fetch is ~450 s, the SEC Form 4 refresh ~335-400 s; **leave fetch concurrency
  alone** - no 02:00 run has been throttled, every throttle was a second full run within hours)

### Front-end
- `generate_dashboard.py` - **source of truth**; writes `dashboard.html` + `dashboard_data.js`
- `stock_summary.py` - the deterministic "Why it ranks here" sentences, built at
  run time into `stock_detail[t]["summary"]`. Never advises; see priority 4 below
- `dashboard_data.js` - `window.SCREENER_DATA`. `table_data` holds all ~500 stocks
  with all 8 category scores; `stock_detail` covers **all ~500 stocks** (raw
  values, percentiles, per-category `contrib` attribution, peers, price
  targets, financials, provenance) and is 84.3% of the gzipped first-paint weight -
  **measured 2026-11-08**, `research/measurements/2026-11-08-stock-detail-field-weights.py`,
  which also ranks every field in it. Check
  `plan/dashboard-inventory.md` before building anything "new".
- `dashboard_context.js` - `window.SCREENER_CONTEXT`, **the second payload file**, written by
  `generate_dashboard.split_context()` and loaded after the page is usable. The whole context
  layer lives here: each stock's `ctx` plus the top-level `market`, `track` and `ctx_weeks`.
  It was split out 2026-10-08 to keep ~0.4 MB gzipped off the first paint. **Both publish paths
  carry three data files** - if you are looking for a field and `dashboard_data.js` does
  not have it, that is by design, not a bug (a 2026-10-12 session lost time concluding the
  context layer published nothing). In a browser, wait on `window.SCREENER_CONTEXT`; the
  `CTX_LOADED` flag is closure-scoped and not visible from `page.evaluate`.
- `dashboard_second_opinion.js` - `window.SCREENER_SECOND_OPINION`, **the fourth payload file**
  (2026-12-31; `plan/second-opinion/`), written by `generate_dashboard.write_second_opinion_payload`
  from `second_opinion/view.py`: an AI read of the top 25's filings, shown beside the ranking and
  **never in it**. **Published since 2027-01-01** (`second_opinion.settings.PUBLISH_VIEW`, the owner's word); a placeholder on a day with no fresh read. Nothing that scores, ranks or writes `signals.json` may import `second_opinion`; the main
  payloads are byte-identical with and without a read (`tests/test_second_opinion_payload.py`). It is
  named in every list the other payload files are in (both runners, the claims gate, the rehearsal,
  the live-site check, the health fold); the page names it as `SO_SRC` and loads it only on demand.
  The 02:00 run also writes `data/second_opinion_log/<day>.json`, a tracked record of what it said.
- `dashboard_detail_<NN>.js` - `window.SCREENER_DETAIL`, **the third payload, one file per
  bucket since 2026-12-24** (a sector cut into ~32-stock market-cap runs, `detail_buckets`; the
  addresses, each with its version, are in first paint as `detail_files`; `dashboard_detail.js`
  remains for a stock with no bucket and is swept otherwise - `split_detail_files`,
  `write_detail_files`, `scripts/check_detail_files.py`, `tests/test_detail_bucket_files.py`).
  Find the files by pattern or from `detail_files`, never by a hand-written name
  (`tests/examples.payload_files`); a page test waits on its stock's files (`ensureDetail([t])`),
  not on the page-wide "every file loaded". First written (2026-11-08) by
  `generate_dashboard.split_detail()`: the fields only an open sheet reads, today
  `DETAIL_KEYS = ("about", "industry", "financials", "inp", "eq4", "roe5", "pct", "raw", "summary")` (slice by slice,
  with first-paint sizes: `plan/universe-expansion.md` phase 1 - 1.547 MB gzipped before the first,
  693 KB after `pct`, 494 KB after `raw`, whose volatility stays in first paint as `vol` for My Holdings, 427 KB after `summary`, whose six holdings kinds stay as `hsum` - `FIRST_PAINT_COPIES`; since 2026-12-24 also `lq`, Reporting soon's one quarter for stocks reporting within `lq_days`, so that panel fetches no file). Loaded by the first sheet laid out (on an untouched page, the idle pre-warm),
  after `dashboard_data.js` and `dashboard_context.js`, and merged into `D.stock_detail`. Because
  `pct` is in it, **no metric row exists until the file lands**, and its arrival redraws the sheet: **a browser
  module that opens a sheet calls `tests/sheet_warm.detail_loaded(page)`, or carries a `# detail:`
  note saying why nothing it reads needs it** (2026-12-11; the race cost gate 1 or a baseline three
  times in six days, `tests/test_sheet_warm_is_settled.py`). A Python reader of the
  published payload folds it back with `check_run_health.fold_shards`. **Membership rule: every reader
  in the open sheet, and every panel that prints it can say it is waiting** - where a first-paint
  surface reads part of a field, that part stays behind as a copy (`vol`, `hsum`); each field needs its
  own read-site audit before it moves.
  `tests/test_detail_payload_split.py`, `tests/test_percentiles_in_detail_shard.py`, `tests/test_summary_in_detail_shard.py`,
  `tests/test_quarters_in_detail_shard.py`, `tests/test_inputs_in_detail_shard.py`.
- **The Factor Lab** (2026-10-12; `plan/factor-lab.md`): `lab.html` reruns a paper the
  screener cites on public data and lets the reader change the conditions. `factor_lab.py` is
  the reference implementation and builds `lab_data.js` (**generated**: `python factor_lab.py
  --build`); `lab_engine.js` is the same arithmetic for the browser and must reproduce the Python
  (`tests/test_factor_lab.py`). The heavy series are built as `lab_data_<key>.js` - one part per key in `factor_lab.LAZY_KEYS` (15 since
  2026-10-27: 153 factors split by universe, each sort its own part; `LAZY_INTO` says where a part goes back),
  and `lab.html` loads one only when an experiment that reads it opens
  (`PARTS`) - a new experiment kind that reads one needs a `PARTS` entry; `lab_data.js` has a
  200 KB gzipped budget (`FIRST_PAINT_BUDGET_GZ`; phone-profile menu 6.3 s -> 0.95 s, 2026-10-26).
  `lab.html` is hand-written source. The library's own files live
  in the gitignored `data/lab/`. **The lab never sets a screener parameter and no scoring module
  may import it**; a tolerance is never widened to turn an "outside" into a "within".
- **Downstream consumer: `CalebSmit/screener-bot`** (separate private repo,
  2026-10-09) trades a simulated/paper account from `dashboard_data.js` as Pages
  serves it. It reads `kpis.run_timestamp`, `table_data[].{Ticker, Rank,
  Composite, Sector, Value_Trap_Flag, Growth_Trap_Flag}` and
  `stock_detail[t].price`, and refuses to trade if any is missing.
  `tests/test_bot_payload_contract.py` pins them. Nightly sessions here do not
  work on the bot; it has its own `CLAUDE.md` and `ROADMAP.md`.
  **Since 2026-10-24 the page is not what it should trade: `signals.json` is** - written by
  `scripts/write_signals.py` from the gated payload, only by the 02:00 loop, only after every
  gate. See settled row "bot". **The bot reads it since 2026-10-25** (screener-bot `signals.check_tradable`): a rebalance
  trades only when `signals.json` names the page's own `run_id`, `run_timestamp` and top 40 by
  (rank, ticker) - so keep `write_signals.py`'s fields and its ordering, or the bot defers every
  rebalance.

### Docs (public-facing - keep truthful)
- `SCREENER_OVERVIEW.md` - canonical methodology reference. **Generated** by
  `build_screener_overview()` in `run_screener.py`, rewritten every full run -
  edit the generator, never this file (rule 10)
- `METHODOLOGY_CHANGELOG.md` - every methodology change, with evidence
- `Multi-Factor-Screener-Blueprint.md`, `SCREENER_DEFENSIBILITY_SPEC.md`, `README.md`

### Internal record
- `DECISIONS.md` - the full reasoning behind every **settled** decision, moved out
  of this file 2026-10-02. "Current priorities" keeps the constraint and the test
  that enforces it; the archaeology lives there. Read the entry before you
  weaken a row.

### Tests
- `tests/` (70+ modules) + `test_screener.py`. Run: `python scripts/run_tests.py tests/ test_screener.py -q`
  (parallel where pytest-xdist is installed, else exactly `python -m pytest tests/ test_screener.py -q`).
  In a fresh worktree copy the gitignored `runs/`, `cache/` and `data/` subfolders with **`cp -rp`**
  - without `-p` the copy loses mtimes and "the newest run" becomes arbitrary; tests that need
  `runs/` skip loudly (`MISSING DATA: ...`) when it is absent.
- `conftest.py` at root is a **tripwire**: it restores published artifacts and fails the
  session if any test wrote one (isolation landed 2026-10-09; priority 8).

### Routine
- `prompts/nightly.md`, `scripts/nightly-screener.ps1` (6:00 AM code loop); `prompts/continuation.md`
  (the one resume of a session that ended dirty); `scripts/wait_for.py` (foreground waits) and
  `scripts/rerun_experiments.py` (resumable engine reruns; `--jobs 4` runs them in parallel worker
  processes, rows identical to serial and appended in serial order - all 32 in ~18 min under load
  on 2026-10-26 against ~47-63 serial, still longer than one 600 s call)
- `scripts/data-run.ps1` (2:00 AM data loop; after the push `scripts/check_live_site.py` confirms the live
  site serves the run, **asking each file the way a browser does** (compressed - on 2026-12-13 the site sent
  browsers an empty `dashboard_data.js` for five hours while the uncompressed copy was whole) - a note, never a gate, `ATTENTION - LIVE SITE` in the brief otherwise, 2026-11-17); `scripts/write_signals.py` (the tradable
  ranking, after every gate) and `scripts/archive_run.py` (the published run's inputs,
  outside OneDrive, never pruned)
- `NIGHTLY_LOG.md`, `research/`, `ROLLBACK.md`, `logs/` (gitignored)

## The two loops

The tool only improves if **both** run. This was broken before 2026-08-05:
the improvement engine had 3 IC observations since February because nothing
was running the screener.

**Data loop (2:00 AM, Mon-Fri)** - `scripts/data-run.ps1` runs the screener
live, regenerates the dashboard, records an improvement-engine snapshot, and
pushes. Daily on weekdays to accumulate evidence as fast as possible. **A run its
gates refuse is retried at 18:00 the same day** (`Screener Data Retry`, 2026-11-10), so a fault the
06:00 session fixes reaches the site on that day's close rather than the next morning.
**Repo growth is a non-issue - do not "fix" it** (measured 2026-09-18: ~0.36 MB per payload
version in-pack; `data-run.ps1` runs a non-fatal `git gc --auto` at `gc.auto=200`). Re-measure with
`git count-objects -vH` before believing any claim here. This loop is what accumulates the
evidence: forward returns, live ICs, dispersion history.

**Code loop (6:00 AM, Mon-Fri)** - your session. Improves the system that
produces and uses that evidence.

**Extra code sessions (13:00 every day, 06:00 Sat-Sun) - owner direction 2026-10-14:** *"i want
you to be doing more, scheduling more runs. I want to speed up the development of these tools
please."* The same runner (`scripts/nightly-screener.ps1 -Slot midday|weekend`), the same four
gates, the same merge and tag; fourteen code sessions a week instead of five. The 13:00 session
carries on from the morning's `Next` (focus `QUEUE`); weekends work the top open item. So **a
session may not be the first one today: read today's earlier entry before choosing work, and do
not redo or quietly reverse a decision made a few hours earlier.**

**Owner-run sessions share this folder with the scheduled ones.** An owner-run session creates
`logs/.owner-session` when it starts (any content) and deletes it when it finishes; while it
exists, and is under 8 hours old, every scheduled code session stands down before running a
single git command. The extra slots also stand down on their own if they find the tree dirty or
off `main`. Without the marker, a 13:00 session starting while an owner session sits on clean
`main` between commits would switch branches underneath it.

If you find the data loop has not run or is failing, **fixing it is the highest
priority work available**, ahead of any feature. A stalled data loop means the
tool stops getting better in the way that matters most.

## Improvement engine

`config.yaml -> improvement:` gates weight changes on statistical significance:
`min_observations_for_proposal: 8`, `min_ic_ir_for_auto_apply: 0.5`,
`max_change_per_cycle: 3.0`, `shrinkage: 0.5`.

`allow_auto_apply` is **false** (owner direction 2026-08-20 - see rule 4 and
`METHODOLOGY_CHANGELOG.md`). The engine records snapshots, computes forward
returns and reports proposals; it may not write a weight change. Re-enable only
when both conditions in the `config.yaml` comment are met. Those statistical
gates are the safety mechanism - if you weaken them, you must justify it in
`METHODOLOGY_CHANGELOG.md` with a reason better than "it wasn't firing."

**Read the count that matters.** The gates read *effective* (non-overlapping)
observations, not rows: `analyze_ic_trends()` returns `_n_observations` (effective) and
`_n_raw_observations` (rows). Quote the effective number - the health line prints it (54 rows,
5 effective at `1m` on 2026-11-20).

Good work here: more/faster evidence, better IC estimation, regime handling,
smarter proposals. Every engine-applied change should also land in the
changelog.

## The dashboard is the product

Owner directive, 2026-08-05: **the dashboard should become the single place to
look when considering buying or selling a stock.** You have authority to add
and to delete features. Research before building.

**Read `plan/dashboard-inventory.md` before touching the dashboard.**
There is much more in it than a first look suggests - 501-stock detail
payloads, contribution attribution, sector peers, price targets, provenance,
and a very large embedded methodology document. The most likely failure mode is
rebuilding something that already exists. The governing plan is
`plan/dashboard-north-star.md`. In short: every element must help answer one of *what
should I look at / should I buy this / should I sell what I hold / how much*.
The dashboard is already strong at evaluating a single name; its real gaps are
the **absence of any time dimension** and the **absence of a sell-side
workflow**.

And the line that keeps it defensible: **decision support, not a
recommendation engine.** Show why, with sources and uncertainty visible. Never
emit a bare "buy". That distinction is what makes it appropriate for a college
investment club rather than a liability.

**That line has teeth, and it cost a feature.** The Model Portfolio panel was
removed 2026-08-26 because a fixed 25-name sector-capped list on a public site
is the closest this tool came to emitting a recommendation. It also turned out
to carry no column `table_data` did not already have, and no position weights -
so it did not answer "how much" either. The construction engine stays (the
Excel sheet, and `in_portfolio` feeds turnover in the snapshots); only the
dashboard surface went. Changelog 2026-08-26 (evening);
`tests/test_dashboard_surfaces.py`.

**Display-only fields are legitimate and must stay display-only.** The same
session added each stock's business description and industry to the drilldown,
because the tool could score a company on 44 metrics without telling a student
what it sold. They ride the `.info` dict the fetch already pulls, so they cost
no API calls, and a test asserts they never enter `raw`/`pct`. Prose is never
scored.

**How it looks and feels is part of whether it is correct** - owner direction,
2026-10-05: *"It looks like AI slop... make it look premium and expensive... it
doesn't feel good to move around in it either."* Measured that day: GitHub's dark
palette verbatim, a hue per category, ~2,560 elements set in monospace, 12px as the
dominant size, 502 table rows in a nested scroll box, ~9,900 DOM nodes. The full
brief is the open item in `OWNER_FOCUS.md`. The standing rules that outlive it:
**look at the live page at desktop and 375px before and after any dashboard change
and say what you saw** (judging from the CSS is how it got here); colour is for
meaning, not decoration; every figure uses tabular numerals; and presentation work
must leave every number, rank and sentence byte-identical, which you verify by
diffing the rebuilt payload against the live one.

**On a phone, a long part is a heading that opens** - owner direction, 2026-11-22, after reading
the dashboard on his phone: *"there is too much info and it got way too long and hard to know where
to go."* Measured at 375px that day: the ranking began 4,514px down the home page, one stock's sheet
was 9,819px, Market backdrop opened to 6,760px and the Methodology was a 73,020px column with no
contents list. The rule that outlives the pass (`generate_dashboard._css_phone` / `_js_phone`,
`tests/test_phone_pass.py`, `plan/dashboard-inventory.md` top entry): **anything new that is long on
a phone arrives folded under a heading that says what is inside; nothing is removed, every link that
targets a folded part opens it, print shows everything, and "Read with care" and the disclaimers are
never folded.** Measure the page's height at 375px before and after a dashboard change and write both
numbers in the log - a section that is fine at 1440px can be eight screens on a phone. A browser test
at 375px taps first (`tests/phone.py`). **A ranking row on a phone is rank, ticker, name and
composite** (2026-11-23; "Show the 8 scores" restores the rest, and a list sorted by a category shows
that score) - do not add a figure to the compact row without taking one off.

**Fewer words** - owner direction, 2026-12-09: *"there is just way too many words everywhere. everything
needs to be consise and to the point."* A note under a heading says one thing in a few lines
(`tests/test_fewer_words.py`: 50 words, tighter where a pass has cut); the rest goes behind a heading
that opens, or goes. **A new sentence has to earn its place; a session that adds one looks for one to
take off,** and logs the word count before and after. **A word count never shortens a caveat until it
stops saying the thing** - "Read with care", the hero's tested line, the disclaimers and a registered
claim are edited by reading them, with their tests - and **research with tests of its own is folded,
not shortened** (`market_context.readings`: `now` printed, `why` under "What the research says",
`text` the two joined and what the claims read; Before you decide: `.ctx-why` behind `.ctx-why-more`,
`.ctx-hend` never). **`research.html`, `lab.html` and the Methodology dialog fold at every width**
(2026-12-10) - never move a fold back inside a phone-only rule. What never folds: a lab card's "What
it found", "What this means", "Limits of the test", the lab's weights sentence, the Methodology's
Overview and Limitations. A link opens what it targets and print shows all. In the Methodology,
every section and each category is a heading (`foldMethodology`, `h3.m-acc3`), a browser test that
reads a section opens it first (`methAll(true)`), and a long paragraph opens from its bold lead:
`generate_dashboard.METHOD_FOLD` / `METHOD_KEEP`, and **a paragraph over 100 words on neither list
fails `tests/test_overview_reading_order.py`**. Phase 3: `plan/methodology-fewer-words.md`; the queue
is `OWNER_FOCUS.md`'s 2026-12-09 item.

**A row of like things may scroll sideways on a phone** - owner direction, 2026-12-08: *"consider making
things scrollable to the right and left, so it reduces how long everything is."* First used on
`research.html` (the contents strip, the trading-rule tables under a pinned first column) and `lab.html`
(the experiment cards, two rows). What binds: **the page itself never scrolls sideways**; the row scrolls
inside its own box and an item cut off at the right edge is the sign there is more; **a caveat never goes
sideways** - a figure that qualifies another, a disclaimer, "Read with care", "What this means" stay in
the column, because a caveat a reader has to swipe to is a caveat hidden; print and wide screens lay
everything out; each item keeps its own height so the per-item bounds in the tests still measure an item.
`tests/test_research_phone.py`, `tests/test_lab_phone.py`, `tests/test_lab_reading_and_access.py` (last test).

**Every number on the page must be checkable from the page** - owner direction,
2026-10-06: *"we can see how things score, but we don't actually see the numbers
going into any calculations... This will add trust to the screener."* Writing the plan
for it turned up three defects on the live site (`plan/calculation-transparency.md`):
the drilldown printed the generic metric weight for **276 of 502 stocks** where the
engine had used bank, Piotroski-conditional or renormalised weights (so JPM's
Valuation panel showed a score no arithmetic on screen produces); the composite line
omitted the coverage discount (2 stocks); and the first sentence of every drilldown
called the composite a percentile ("scores above 74%" for the stock ranked **1st**),
wrong by a median of 19.6 points, because the composite has been cardinal since
Phase 13. **All three were fixed on 2026-10-07** (the sentence by the 06:00 session; the weights and the composite line by an owner-run session). The standing rules that outlive the plan: **the page shows the engine's
numbers and never its own re-derivation of them** (one weight-resolution function
feeds both scoring and display); **a sentence that says how a number is computed
needs a registered check against the code that makes it true**; and **a build that
cannot reproduce its own published scores from its own payload does not publish.**

## Current priorities (rewrite this section as things land)

**Restructured 2026-10-02.** This section had reached **551 lines - 52% of this
file** - and most of it was narrative about work already finished, sitting in
front of the few items actually open. The reasoning moved verbatim to
`DECISIONS.md`. What stays here is the **constraint** each settled decision
imposes and the test module that enforces it, because a session reads this file
before it starts work and the constraint is what it needs in front of it.

**Before you undo, weaken or "simplify" anything in the table below, read its
`DECISIONS.md` entry.** Every row is there because the failure it prevents
already shipped to the live public site.

### Settled - do not weaken

| # | The constraint | Enforced by |
|---|---|---|
| -1 | Scheduled-task definitions stay in version control (`scripts/register-tasks.ps1`). The two loops keep **different** logon delays (data `PT3M`, code `PT20M`), and the loser of the shared repo lock **waits** - it must never exit instead. The third task, `Screener Option Quotes` (weekdays 20:00), **publishes nothing**: no repo lock, no mutating git command, writes only the gitignored `data/options/`, no logon trigger - that is what makes a third task safe without gates of its own. **`Screener Second Opinion` (21:15 Sun-Thu, 2026-12-31) is the same shape** - no lock, no git command, writes only the gitignored `data/second_opinion/`, exits 0 - but spends Claude quota and stands down for 24h after a usage limit (`tests/test_second_opinion_task.py`). `register-tasks.ps1 -Only <name>` registers one task and leaves the rest; from a linked worktree never run it without `-Only`. **Two extra code sessions (owner, 2026-10-14): `Screener Midday Session` 13:00 daily and `Screener Weekend Session` 06:00 Sat-Sun** - the same runner with `-Slot`, so the same four gates, lock, merge and tag; each slot has its own once-a-day marker; no logon trigger, no late catch-up; **an extra slot never stashes or switches branches** - a dirty tree or one off `main` stands it down untouched; `logs/.owner-session` stands every slot down; a 429 stands the extra slots down for 24h. **`Screener Data Retry` (18:00 Mon-Fri, 2026-11-10) reruns `data-run.ps1 -Retry`** after a refused 02:00 run - three in five weekdays were refused for a test's premise and fixed by 06:00, and the site still waited a day; the success marker makes it a no-op on a day that published, and it **stands down on an owner session, a dirty tree or a branch off `main`** (under the lock, before the stash and checkout the 02:00 run uses, writing no brief). And the code runner **updates the CLI and retries the session once** when the API says it is too old for the model (the 11-10 13:00 session died on it), and **reinstalls a missing CLI once before its tool check aborts** (11-11..16: eleven sessions aborted because an owner session had updated the CLI inside the desktop app's sandboxed AppData - **never install global tools for the loops from a desktop-app session**) | `tests/test_loop_mutual_exclusion.py`, `tests/test_option_quote_refresh_task.py`, `tests/test_extra_sessions.py`, `tests/test_data_retry.py` |
| -1 | The watchdog runs **outside** the machine it watches, and must not alarm faster than two *consecutive* missed weekdays, nor judge a day before its 18:00 retry has run (2026-12-11; the cron's bound is derived from the retry's trigger). A watchdog that cries wolf gets muted, and a muted watchdog still looks like coverage. **Since 2026-11-02 it asks two questions per loop** - did it fire, and did it do its job (a session that actually ran; a data run that published) - from the same commits under the same rule, because four sessions in a row fired and died on a lapsed CLI login with every row green. The CLI login lasts about **30 days** and its end is stored (`refreshTokenExpiresAt`); the 02:00 data loop reads that one field as a note (`scripts/check_cli_login.py` - never `claude auth status`, which may rotate the tokens of a live session) and the brief says "log in" a week ahead, and the glance table how long is left | `tests/test_loop_watchdog.py`, `tests/test_cli_login_check.py` |
| -1 | The morning brief is published as a single-file commit built on `origin/main`. **Never go back to pushing a local ref** - from `finally`, that publishes work the gates just refused. A brief that **cannot** be published is set aside (`logs/MORNING_BRIEF.unpublished.md`, only where git ignores it) and the file restored, so a failed publish never leaves the tree dirty for the 13:00 slot to stand down on; and the code loop **waits for the network** (10 tries, 30 s apart - the data loop's budget) before skipping the day (2026-11-03: one DNS failure at 06:00:01 would otherwise have cost both of the day's sessions) | `tests/test_brief_publish_safety.py`, `tests/test_code_loop_network_wait.py` |
| -1 | The `nightly/*` branch sweep keeps its `--merged origin/main` filter, and a failed delete stays non-fatal | `tests/test_branch_sweep.py` |
| -1 | **A session never ends its reply while a background job runs or the tree is dirty** - under `claude --print` that reply *is* the end, the job dies with the CLI, and "you will be notified" never arrives (2026-10-18 and 10-19 both ended this way mid-rerun, no 429, and failed gates 1 and 4). Waits are foreground (`scripts/wait_for.py`, under the Bash tool's 600 s ceiling); engine reruns resume (`scripts/rerun_experiments.py`); the prompt states a `{{DEADLINE}}` inside the 4-hour task limit. The runner resumes a session that still ends dirty **once**, turn-capped, **before** the gates (`prompts/continuation.md`) - never instead of a gate, never merging, never after a session that did not run | `tests/test_session_ends_clean.py`; `research/2026-10-19-session-ended-on-a-background-job.md` |
| 0 | `_effective_observations()` gates every proposal; `allow_auto_apply` stays **`false`**; quote `_n_observations`, never `_n_raw_observations`. Independent 1-month observations accrue about **one a month** - say that plainly rather than engineering around it | `tests/test_evidence_integrity.py` |
| 0.5/0.7 | `check_run_health.py` discards a run **before publishing** on: missing fetch evidence, price coverage <90%, analyst-target coverage <50%, category dispersion >20% below the trailing median, or (2026-10-14) **a weighted metric that went missing for most of the universe since the last run** - the source-outage case dispersion cannot see, because renormalisation preserves the spread; or (2026-12-15) **more than 25 stocks over 10% from their filings on total assets, equity or operating cash flow** (row 0.14 below). A weight-0 metric is a note, a *regained* metric is never a failure, and unreadable weights are a note: a gate that can only fail closed jams an unattended loop. **It judges only the run's own artifacts** (2026-10-16): no fallback to the published payload, the payload's run_timestamp must equal the run's meta.json, the newest snapshot must be this run's (exit 2 otherwise); the latest run is `run_context.latest_run_dir` (meta.json start_time) for the gate and the generator alike **The trading bot's input gates (2026-10-22, screener-bot ROADMAP phase 1):** rank continuity against the committed ranking (Spearman >= 0.90, <= 8 new top-25 names, <= 3 top-25 names below #40; override only when `kpis.methodology_version` - `RunContext.config_hash` - changed and a changelog entry is dated from the published run's day to today), >= 490 ranked and <= 2% unscored, and >= 95% of prices dated on the expected NYSE session (`stock_detail[t].price_date`) with <= 50% unchanged across a session. **Replayed against every published page since 2026-07-28: all four known-bad runs fail, no ordinary day does** (`research/measurements/2026-10-22-input-gates-replay.py`); do not tighten a threshold without re-running that replay | `tests/test_run_health.py`, `tests/test_cache_freshness.py`, `tests/test_input_gates.py` |
| 1 | The pipeline **never fabricates data**. Both entry points refuse without `--allow-synthetic`. Metric-drift severity is scored against the population a metric applies to, not the whole universe | `tests/test_no_synthetic_by_default.py`, `tests/test_metric_drift_scoping.py` |
| 1.5 | The split-scale guard keeps its **measured** 25% arming floor, and `MIN_CATEGORY_COVERAGE = 0.90` bounds the blast radius. Input churn arms at **>= 2** metrics, is worded as a caveat and never as deterioration, and compares availability **sets**. It is a statement about one stock **relative to its peers**, so a metric whose availability changed for **more than half** the universe is excluded as a source event (`history.universe_wide_changes`, 2026-10-14 - the rule the mechanism already stated for columns a run does not carry, which it could not keep for a column the source had emptied). **One definition, shared with the health gate above** | `tests/test_price_series_integrity.py`, `tests/test_input_churn.py` |
| 2 | A run enters the rank history only at Spearman **>= 0.50** against the last accepted run. Do **not** reuse `check_run_health`'s dispersion rule here - it excluded 16 of 20 real runs | `tests/test_history.py` |
| 4 | Per-stock summaries are baked **at build time**, advice language is blocked by `BANNED_TERMS` / `advice_terms_in()`, and metric percentiles are labelled **sector**-relative because that is what they are | `tests/test_stock_summary.py`, `tests/test_ai_chat_removed.py` |
| 5 | **Off the page since 2027-01-01** (owner: "get rid of the my holdings section. I dont need that"; `generate_dashboard.HOLDINGS_ON_PAGE = False`, the code kept until the removal is finished - if it ever returns, this row binds). My Holdings renders **every** saved name every time - including one that has left the run, as an unscored card (2026-10-16; it had been silently erased), ordered **by rank and never by size of move**, and stores **no cost basis, share count or P&L**. The review cadence is read from the **run's own** config snapshot and stated, never enforced | `tests/test_holdings_panel.py`, `tests/test_review_cadence.py` |
| 0.8 | **The page shows the engine's numbers and refuses to publish if they do not add up.** Metric weights are resolved in one place (`factor_engine.metric_weight_profiles`) and published, never re-derived; `generate_dashboard` rebuilds every score from its own payload (`calc_trace`) and raises `CalculationMismatch`; an equation is shown only if it reproduces (`metric_lineage.RECOMPUTE`); `scoring_schema` keys the scored cache. Do not widen the tolerances to pass a build | `tests/test_calculation_reproducibility.py`, `tests/test_metric_lineage.py`, `tests/test_dashboard_browser.py` |
| 0.8m | **A category a stock cannot be scored on counts at 50, the sector median, at its full weight** (`factor_engine.MISSING_CATEGORY_SCORE`, 2026-11-19). Sharing its weight across the stock's other categories fills it with the stock's own average - SanDisk went 7th -> 1st on a failed price download. Within a category a missing metric's weight is still shared (the metrics measure the same thing); a category switched off for everyone is still redistributed. The payload states the rule (`weights.missing_category_score`) and `calc_trace` checks each payload by the rule it states. Do not go back to renormalising across categories without answering `research/2026-11-19-missing-category-at-neutral.md` section 6 | `tests/test_missing_category_neutral.py`, `tests/test_weight_transparency.py`, `tests/test_calculation_reproducibility.py` |
| 0.8c | **A scoring change ships with its frontend in the same commit** (owner, 2026-10-07). Opening any metric row shows the stock's figures through the formula (`metric_lineage.EQUATIONS`), and an unscored metric says why (`NOT_USED_BECAUSE`); the suite evaluates each exact equation against every stock's scored value at a 99% bar, and a weighted metric with no line fails. Change a formula -> update `LINEAGE`, `RECOMPUTE` and `EQUATIONS` together. Never satisfy it by loosening the bar or marking a template `exact=False` | `tests/test_metric_lineage.py` (equation tests), `tests/test_dashboard_navigation.py::test_every_metric_row_shows_its_own_numbers`; `prompts/nightly.md` section 3 |
| ctx | **Context is shown beside the score, never in it** (owner, 2026-10-08: "context only, track them"). Trend, options, insider, rate-sensitivity, macro, own-history valuation and track-record data live in `context_signals` / `context_fetch` / `insider_activity` / `market_context` / `valuation_history` / `track_record` and the payload's `ctx`, `market`, `track`; none may reach `raw`, `pct`, a category score or the composite, and no scoring module may read a `_ctx_` field. Option and insider requests run in a separate, time-budgeted pass **after** the core fetch (inside it they tripped the rate limiter). Every signal is logged per run in `data/context_log/`; one joins the score only with a research note **and** a measured `1m` record meeting the engine's own observation gate, then a changelog entry. The track record lists no current holdings (the Model Portfolio decision) and is not methodology evidence (rule 4) | `tests/test_context_layer.py`; `plan/context-layer.md` |
| bot | **Only the gated run is tradable** (2026-10-24, owner item 2026-10-21 items 5-6; bot ROADMAP 1.2/1.10). `dashboard_data.js` is published by **two** paths and the seven data-loop gates stand in front of only one of them, so `data-run.ps1` writes **`signals.json`** after the last gate and before the commit, and **`nightly-screener.ps1` never writes or stages it** - that asymmetry *is* the mechanism, and a second writer anywhere reopens the hole. Each gate records `pass`, or **`warn`** where node or pytest was absent; there is no `fail` verdict, because the file exists only after every gate accepted. It is **not a gate**: a failed write leaves the previous file (stale, which the bot declines) rather than discarding a day of evidence. `kpis` carries the four audit identifiers - `run_timestamp`, `methodology_version`, `run_id`, `git_sha`, `raw_sha256` - computed once in `run_fingerprint.py`, which hashes **this run's own** `00_raw_fetch.parquet` and never the copy `_find_raw_fetch` borrows for display, and publishes an absent one as `null`, never as git's `"unknown"`. `scripts/archive_run.py` keeps each published run's raw fetch where the prune cannot reach it (`%LOCALAPPDATA%\ScreenerArchive`, outside OneDrive, **never pruned**), verified by re-hashing against the published hash - without it the hash names a file deleted after four weeks | `tests/test_tradable_signals.py`, `tests/test_run_fingerprint.py`, `tests/test_run_archive.py` |
| gates | Both publish paths parse **every payload file** (`node --check`) and check each one's opening assignment - `dashboard_data.js`, `dashboard_context.js` and `dashboard_detail.js` (the third, 2026-11-08, guarded in the commit that created it); **every `.js` in `$DataArtifacts` must be named in both runners' specs** (2026-10-16, after the context payload published unguarded for eight days), **and installed by `scripts/rehearse_publish.py`**, or gate 5 rehearses the committed copy of the file the change altered (`tests/test_rehearse_publish.py`, derived from `$DataArtifacts`, 2026-11-08). The data loop also verifies the **claims** in what it is about to publish (`scripts/check_published_claims.py`), and **that gate's membership is derived from `claims.py`'s `checked_by`, never transcribed** (2026-10-16: 15 modules, 64 claim checks, were outside a hand-kept list). **And a gate that *reads* the payload must read all of it** (2026-11-09): `check_run_health.load_payload` read `dashboard_data.js` alone, so when `financials` joined the shard on 2026-11-08 `sec_crosscheck.market_value_check` - the share count every valuation ratio rests on, against the companies' filed count - compared **0 stocks of 485** and printed `0/0 within 5% (0 over 10%)` every morning, which an ATTENTION line at 60 can never reach. It folds every shard back now, derived from the generator's own constants. **The transferable half is why nothing saw it:** the check's test built the payload by hand with `financials` inline, and the membership rule for the shard is written in terms of the *page's* read sites - so **grep for a field outside the page too, and assert the check of a moved field against the generator's own split.** Where node or pytest is absent both fall back with a `WARN` rather than jamming; a check left out goes in `EXCLUDED` with a reason that is printed every run. **The overview tripwire counts both routes to the page's text** - the committed `SCREENER_OVERVIEW.md` *and* a call to `build_screener_overview` (2026-10-13) - and `PUBLISHED_ARTIFACTS` is checked in **both** directions against `$DataArtifacts` | `tests/test_payload_parse_gate.py`, `tests/test_published_claims_gate.py`, `tests/test_health_reads_every_shard.py` |

| premise->red | **A test's verdict may not depend on anything that moves without a commit: today's data, the clock, a cache the data loop refreshes, a page still painting, or the machine's internet connection** (2026-12-15: a connection that dropped for minutes discarded the 02:00 run)**.** Formerly four rows - `data->red`, `cache->red`, `clock->red`, `paint->red` - merged 2026-11-19 (owner-delegated, the fresh-eyes review's decision 5); each row's story is verbatim in `DECISIONS.md` "The four ->red rows". The rules that bind: a test that reads the published payload **asserts its own premise** and never names which stock or run behaved a certain way; **take a rank from its row, never a list position**; a browser test opens a stock by name only through `tests/examples.py`; the advice ban masks the data's own proper nouns (`stock_summary.without_data_names`); the research ledger's verdict reads `v2_experiments.DECIDING_PARTS`, not every cache that moves; every `.now()`/`.today()` in a test carries a `# clock:` note (better: a fixed date); a browser test that writes into the sheet calls `tests.sheet_warm.settle(page)`; one that asserts wording the page picks by `navigator.onLine` pins it, and a wait for a web font ends when the font's request fails. **When a data-dependent gate fails, ask first whether the claim is false.** And since 2026-11-19 a failure confined to named layout checks (`check_published_claims.PRESENTATION`) publishes with an ATTENTION line rather than discarding the run | `tests/test_gate_ordering.py`, `tests/test_browser_examples.py`, `tests/test_advice_ban_scope.py`, `tests/test_ledger_is_level_with_the_code.py`, `tests/test_tests_do_not_read_the_clock_unguarded.py`, `tests/test_sheet_warm_is_settled.py`, `tests/test_page_tests_survive_no_connection.py`, `tests/test_published_claims_gate.py` |
| evidence | **The evidence files the data loop appends to are gated, not just reported.** `improvement/dispersion_history.csv`, `improvement/snapshots/` and `factor_vol_history.csv` are staged every weekday and the publish gate could not see them, because its membership derives from `claims.py` and `claims.py` registers published *sentences* (2026-10-30). `factor_vol_history.csv` is read by `factor_engine.adjust_momentum_weight`, so a duplicated row changes the **next** run's momentum weight - a methodology change with no changelog entry, which rule 3 forbids - and a double-counted day in `dispersion_history.csv` moves `check_run_health`'s own trailing-median bar. Do not "simplify" the gate back to page text, and do not assert in a comment that `check_run_health` covers these: it does not | `tests/test_one_observation_per_run_date.py` (in the publish gate), `tests/test_published_claims_gate.py` |

**One constraint with no test, kept here because it governs how you spend the
session:** a weekly usage ceiling exists and silently killed the 2026-08-14
session with a 429. There is no per-session dollar cost to optimise - the owner
runs Claude Max, so this is included subscription usage (owner correction
2026-08-21; do not reintroduce the "~$6/session" figure). **Since 2026-10-14 there are up to two
code sessions a day plus weekends**, by the owner's choice, and they share that quota with his own
sessions. The runner records a 429 in `logs/.usage-limited` and the extra slots stand down for a
day after one, so the 06:00 session keeps first call. A code session is still the scarce resource
and a data run is always affordable - **more sessions is not a licence to do things shallowly; it
is more sessions each doing one thing properly.**

### Open

**0.13. The Factor Lab (opened 2026-10-12; a standing programme, progress in `plan/factor-lab.md`).**
Owner item; `OWNER_FOCUS.md` has it and
`plan/factor-lab.md` the ordered queue and the rules. **Friday is the lab's day** - the next one
that is not a retrospective - one finished experiment a session. **It has no end, so its age
since opening measures nothing and a non-Friday session that does not work it has not deferred
it** (2026-11-17: six sessions in a row logged it "deferred" while it shipped on schedule, and the
deferral-streak rule was about to make one of them "resolve" a programme that was not late). The
number to read is the health line's **"last advanced N days ago"**, derived from the newest dated
bullet under that plan's Progress (`health_numbers.last_advanced`): **past 21 days it is late, and
then the streak rule applies** - so keep adding a dated Progress bullet when an experiment ships, and
**write "not an experiment" in the first line of one that records upkeep** (a refresh, a re-read): it
does not reset the clock (2026-12-11).
The per-experiment record is in `DECISIONS.md` (all eight categories have one since 2026-11-06).
Every new experiment needs a **second reader** before it counts as checked (`OWNER_FOCUS.md`,
2026-10-20 item 2). The lab overview's phone budget is **per row**
(150 px) and is measured only after the web font settles (`tests/test_lab_reading_and_access.py`).

**The rules, which do not move:**

- The lab **never justifies a screener parameter by itself** and no scoring module may import
  it; tolerances are written into `factor_lab.py` **before** a comparison is run; a replication
  that fails is a research finding to publish, not a number to tune away.
- **The route from the lab to a weight is `plan/factor-lab.md`, "From the lab to the weights":**
  the lab raises a question (the front page's scorecard, `factor_lab.scorecard`, carries
  `config.yaml`'s weights and fails a test if they part company), a research note answers it from
  the literature and from practice, a changelog entry makes **one change at a time**.
- **A note proposing a change for someone else to decide carries `**Proposal status: OPEN** -
  <what>`.** The morning brief lists every open one with its age
  (`write_brief.open_proposals`); whoever decides rewrites the line.
- A new experiment moves five things together or the suite fails: `EXPERIMENTS`, `TAKEAWAYS`,
  `CATEGORY_MAP`, the methodology's "Rerun the research" paragraph, and `ASSET_VERSION` with the
  two `?v=` tags in `lab.html`. A paper with no DOI carries a stable `url`.
- `prompts/nightly.md` section 3 carries the lab, the route to a weight and how to read a paper -
  keep it true when any of them changes.

**Three of the five weight questions are answered. Read `DECISIONS.md` "The four weight
questions the lab raised" before reopening any of them** - each answer rests on a measurement,
and the reasoning is there rather than here.

- **Growth 13 stays** (REFUSED 2026-10-13). The open Growth question is **composition, not
  weight** - and, since 2026-11-02, **how to hold the ranking near growth-neutral at all**: the
  exposure at 13% drifted from -0.009 to +0.058 in three weeks (neutral point 13.5 -> ~10), the
  publish gate refused that run as designed, and the page now states the drift instead of a
  standing neutrality (old sentence in `claims.FORBIDDEN`). `research/2026-11-02-growth-exposure-drift.md`
  was DECIDED 2026-11-03 (the drift is the decay of a step the screener caused on 2026-10-09; nothing
  re-fitted); the brief reports the lean daily. **Do not re-fit the weight to the day's neutral point
  without answering that note's sections 4 and 6.**
- **Momentum's weight stays** (2026-10-13). Lab and literature disagree, so it stands: **do not
  cut Momentum on the lab's number alone, and never quote an all-stock premium for either category
  on the methodology page** (`tests/test_large_company_evidence.py`).
- **Size stays at 5%** (2026-10-20). The trigger to reopen it is lab experiment 4b, criterion
  pre-written in the note.
- **Investment stays standalone** (fold REFUSED 2026-11-04,
  `research/2026-11-02-investment-inside-quality.md`; the practitioner convention is on the page).
  **Question 5 (what Quality is for) was researched 2026-12-07 - weight and composition kept**
  (`research/2026-12-07-what-is-quality-for.md`; leverage is where literature and practice
  disagree, so it stays; its wording proposal, section 9.1, was ACCEPTED and built the same day -
  `tests/test_large_company_evidence.py` fails if "single best measure" or "already priced in
  quality" returns).

**0.14. The inputs against the companies' own filings (opened 2026-10-14, owner-run).**
The narrative to 2026-11-19 is in `DECISIONS.md` "0.14, the filings cross-check - the record"
(moved 2026-11-19 to keep this file to what binds). **The rules that bind:**

- **Three input definitions are settled** (capex's lease subtraction REFUSED; operating income on the
  source's pre-special-items row; earnings yield on net income as reported) - read `DECISIONS.md`
  "0.14, the three input definitions settled against the filings" before reopening one.
- `sec_crosscheck.py` is a **note**, display-only (a test fails if it or `xchk` reaches a scoring
  module): ATTENTION at 25 stocks over 10% per field, 60 for market value. **Total assets, equity
  and operating cash flow are a publish gate at 25 since 2026-12-15** (`check_run_health.CROSSCHECK_GATE_FIELDS`):
  the pre-registered rule was met - max 0, 1, 1 over 10% on every run 2026-11-18..12-15
  (`research/2026-10-14-yahoo-vs-sec.md` section 8). Net income and revenue stay notes; do not
  raise the bar or add a field without a rule written before its counts are read.
- **A statement's date is the period end of the statement the figures were read from**
  (`_annual_instead`, claim `drilldown.annual_instead`) - keep it that way.
- **DexCom's year-to-date column**: the page says so (`srcn`, its own key - never `cavs`); the score
  is **not** corrected - DECIDED (a) 2026-12-15: over 42 pages the identity fired on DexCom alone,
  so condition 1 of `research/2026-11-17-ytd-in-a-quarterly-column.md` section 7 is not met. Reopen
  only when it names two more stocks. Do not build a statement-only detector at all.
- **A caveat names the statement, column or field that is impaired, never the company**; when a
  change moves a population into an existing flag, re-read the flag's sentence for that population.
- **Co-registrant filings**: `sec_fundamentals.refresh_companyfacts` follows a >150-day gap to the
  co-registrants' records only for a filing the listed company leads. Read the refresh's "still
  gapped" line in February 2027, when the first combined 10-Ks arrive.
- **A ticker the SEC moves to a successor registrant** (a holding-company reorganisation: SYY,
  2026-12-29) is read with its predecessor through `sec_fundamentals.PREDECESSOR_REGISTRANTS`: an
  entry cites the SEC record, and only filings made before the successor's first report are read. The
  refresh log names any registrant with no 10-K or 10-Q and no entry; add one from the SEC's records,
  never by guessing. SYY's entry retires itself with Sysco Holdings' first 10-Q (about February 2027); XOM's
  (2026-12-29 13:00, the XOM refusal's reopening condition met) reads Exxon Mobil Corp's filings before 2026-08-03.
- **Do not patch a hole in the quarterly series** with a filings fallback (refused 2026-10-15,
  section 3c) **or with the source's trailing statement** (refused 2026-11-30,
  `research/2026-11-30-a-hole-in-the-quarterly-series.md` section 10: it is *not* the sum of the same
  quarters - where they differ the filings back the quarters, 7 of 7; the reopening condition is there).
  The stock's page prints the filed twelve months beside the fiscal year scored
  (`sec_crosscheck.filed_twelve_months`, display only).

**3. Backtest v2 - step 1 DONE on both halves, step 3's record layer BUILT, step 4's harness
BUILT (2026-10-15).** `plan/backtest-v2.md` governs; **the measurement record is `DECISIONS.md`
"3. Backtest v2"** - the two bias sizes, what `pit_record.py` validated at, and the research
engine's first 27 experiments (none beat the current weighting; the baseline's IC is ~0). Read it
before quoting any number here, and remember nothing either produces decides anything before
2027-02-11.

*The constraints:*

- **Nothing in v1 or v2 may be imported by production**, `lookahead.py` included - it is a
  diagnostic, and a half-fixed backtest is what the plan forbids.
- `compute_metrics` may not read a raw field without a class in `pit_record.FIELD_CLASSES`
  (`tests/test_pit_record.py` fails on either of these).
- `backtest_v2.py` takes its price fields from the live fetch's own
  `factor_engine.price_history_fields` - **one function for both, keep it that way** - and is the
  filings-and-prices screener, no analyst inputs (`v2_config`).
- **A research-engine experiment is registered in `research/experiments/registry.yaml` and
  committed *before* it runs**, with a source and a prediction; never a variation of a near-miss.
  A data fix reruns them all, and so does a change to *how* a comparison is measured - that bumps
  `METHOD_VERSION`, every ledger row carries it, and `report`/`summary_for_page` refuse to mix
  versions. The methodology page states the result (claim `overview.research_engine`, read from
  `research/experiments/summary.json`, which `report` writes - **commit it with the ledger**).
- **Any edit to any of the nine `v2_experiments.RESULT_PATHS` files - even a comment - stales every
  ledger row**, and `tests/test_ledger_is_level_with_the_code.py` stays red until
  `python scripts/rerun_experiments.py --jobs 4` (15-30 min, 32 rows) and `python v2_experiments.py
  report` are committed. Budget the rerun before you start such an edit. That module is
  deliberately **not** in the 02:00 publish gate (a stale ledger blocks a code session's merge, not
  a night of evidence); the *data* half of staleness reads `v2_experiments.DECIDING_PARTS` only
  (row "premise->red"). The code half fires on a comment, and it should.
- `price_target_upside` is rebuilt from `pt_mean`, never by inverting the clamped metric;
  enterprise value is restated as `ev + mc*(r-1)`, never `ev*r`;
  `universe_history.validate_membership` refuses a universe outside 495-515; and availability of a
  delisted price is tested by **coverage of the months the caller will read**, never by row count
  (`INFO`'s series begins October 2024, two years after IHS Markit was absorbed).
  `tests/test_lookahead.py` (43), `tests/test_universe_history.py` (59).
- **Two defects in `backtest.py`, recorded and deliberately not patched:** `dynamic_cols`
  recomputes **four** metrics where momentum and risk carry **six**, so `residual_momentum` (which
  replaced `jensens_alpha` 2026-11-24) and `max_drawdown_1y` are frozen; and v1 omits `adjust_momentum_weight()`, so it backtests a
  weighting the site does not publish. v2 must apply it **per rebalance month from that month's
  regime** - reading the current run's regime is a third look-ahead vector, inside the weights
  rather than the metrics.

*The December builds* (share counts 12-02, Visa/Berkshire 12-03, free survivorship 12-03, point-in-time
GICS 12-04, the registrant rule 12-08; narrative verbatim in `DECISIONS.md` "3. Backtest v2, the December
builds"). What binds:

- **Share counts** (`pit_record.share_count`): "three of four" pre-written criteria, none adjusted; the
  rule's numbers are pinned (`tests/test_share_count_rule.py`) and **not tuned**; never guard with the
  weighted-average count alone (the slipped figure for 56 tickers); Simon Property's January 2012 $39.9T
  stands. **Visa and Berkshire** read per-class facts from `data/sec/pit/facts_class.parquet`, which is
  **not** in the weekly download - re-run `research/measurements/2026-12-03-class-share-facts.py` before
  any rebuild that adds months (`tests/test_class_share_count.py`). A rebuild is `python
  scripts/rebuild_months.py presample main`, then `lookahead`, **then `extended`** (or the universe
  test's "only rows were added" check reports the two builds apart).
- **Do not queue again:** the "34.1 free points" (33.11 recomputed monthly; `price_target_upside` was
  never free) or the filed fundamentals half. **XBRL tag coverage is REFUSED** - only
  `PaymentsOfOrdinaryDividends` passed, and it rides with the next rebuild made for another reason;
  do not re-propose the failed tags as near misses (`research/2026-12-03-v2-free-points-and-tag-gaps.md`).
- **Survivorship's free half:** Size's 2012-2019 lead +0.030 -> +0.003 is "consistent with
  survivorship, **not confirming**", and the registered prediction was wrong. Do not quote the lead as a
  finding, do not call the fall a confirmation, and **do not re-run the test under another admission
  rule, threshold or row-drop** - the page states its 40 flawed rows (56 of the first 96 fixed by the
  registrant rule, `backtest_v2.carry_first_ciks_back`). `tests/test_extended_universe.py`.
- **v2 ranks within that month's GICS sector** (`backtest_v2.PIT_SECTORS`, `tests/test_pit_sectors.py`);
  do not go back to the cached months' own `Sector`. The bank rule and Beneish still read today's GICS
  inside `compute_metrics` and ride with the next rebuild. The analyst-estimate metrics (15.85 points)
  stay reportable only as unmeasurable. **No paid data**, the $199/yr delisted-price feed included
  (owner, 2026-10-15).

**5's residual: the hold band - settled 2026-09-16 as "not yet", with a date**
(`research/2026-09-14-sell-discipline-and-hold-bands.md`). A band is warranted - the strict
top-25 rule wastes 31-47% of the trades it implies - but its **width is not determinable** yet.
**The pre-registered rule binds:** do not commit to a width until there are **>= 8 disjoint
observation windows at the review cadence the band will govern** (today **2** monthly; roughly
**2027-04**), then take the narrowest band clearing half the strict rule's waste and Novy-Marx &
Velikov's 50% turnover bound. Do **not** pick 50 because MSCI doubles, and do **not** reuse the
movers panel's threshold. `review_cadence` is a **sentence, not a lock** - do not gate, hide or
delay a number behind it.

**One measurement to carry forward:** the largest one-month category move is Risk
34%, Revisions 29%, Momentum 26% and **Quality 0.2% - one stock in 500**. A
deterioration trigger keyed to the fundamentals categories would essentially
never fire at monthly cadence.

**2's residual:** per-category trend lines over the full history (only the two
comparison baselines carry category deltas today, to keep the payload at +8%).
Time-series valuation (north-star gap 3) **SHIPPED 2026-10-09** as context:
`valuation_history.py`, "Against its own five years" in Before you decide.

**1's standing instruction:** the fetch-failure rate is **measured, not
assumed** - 0 across 9,036 ticker-fetches over 18 logs to 2026-09-25, against a
"10-25%" figure that was stale for months. Re-verify periodically and update the
record here in either direction.

**6. Investor profile selector - M1-M3 SHIPPED 2026-10-09 (owner-run).** A Weighting selector on
the rankings table; profiles from `presets.py`, composites computed at build time by the engine with
the run's own regime (`apply_momentum_regime`), withheld unless Balanced reproduces the published
ranking. M4 (custom sliders) is open; its prior question - can a client-side reweight meet row 0.8? - was
answered by measurement on 2026-11-03: **yes**, if the port rounds the composite to two decimals
*before* ranking (the engine's order) and carries the momentum regime rule. Whether sliders belong on
the page is the owner's call. `plan/investor-profiles.md`.

**7. Investment-club readiness** - can a student open this on a phone and
understand what they're looking at?

### Closed - the constraints that still bind

Each item's record is in `DECISIONS.md`; what is here is what a session must not undo.

**Revenue when Yahoo serves none - BUILT 2026-12-10** (record: `DECISIONS.md` "Revenue from the
filings"; changelog 2026-12-10). **"Operating Revenue" is not a stand-in** (refused: 86% against a
98% criterion), nor is any of the three Yahoo routes, and **do not loosen the health gate to publish
without the four revenue metrics.** The filings route (`filed_revenue.wire`) is one switch for every
stock, on only when Yahoo serves no revenue for more than half the universe; the fragment guard
(`research/measurements/2026-12-09-filed-revenue-fragment-guard-fiscal-year.py`) **is not re-tuned**;
production never imports `pit_record` or `backtest_v2` for it; **`00_raw_fetch` stays as Yahoo served
it** and the filed figures go to the run's `00_filed_revenue.parquet`; the switch moves
`kpis.methodology_version`; the page states it from `kpis.revenue_source`. The switch-back's bound is
in the changelog entry. **A concept joins the reader's revenue family only by rule R1-R3 of
`research/2026-12-26-which-concepts-are-revenue.md`** (a total by the taxonomy's definition, read as a
total by both standardizers, current) - never for named stocks; `RegulatedAndUnregulatedOperatingRevenue`
was admitted that way 2026-12-27, and every list of the family is pinned equal (`tests/test_filed_revenue.py`). `tests/test_filed_revenue_wiring.py`, `tests/test_filed_revenue.py`.

**0.8 and 0.9 are CLOSED** (2026-10-07 and 2026-10-09). Calculation transparency, the premium
redesign, and the four methodology questions the transparency build surfaced. The record and the
numbers moved to `DECISIONS.md` ("0.8/0.9, closed") on 2026-10-16. What still binds:

- **Nightly sessions do not take on design or fine-tuning work** (owner, 2026-10-07). Rows 0.8
  and 0.8c above are correctness rules and still apply; `plan/dashboard-redesign-master.md` is
  history, not a queue.
- The navigation layer **wraps** `openStockDetail`/`closeModal` (`_js_ux()`) - keep it that way,
  or some routes to a stock lose links and stepping.
- Before touching `operating_leverage`, `revenue_growth`, Piotroski 3/8/9, EBITDA or
  `forward_eps_growth`, read the changelog's **"Measured: the day's changes"** entry
  (2026-10-09 evening) and the five `research/2026-10-09-*` notes behind them.

**T0a's standing constraint:** `claims.py` registers every sentence that says how a
number is computed, with the code that makes it true and the test that checks it.
**A new `_sentence_*` in `stock_summary.py` fails the suite until it is registered**,
and `FORBIDDEN` keeps the four false statements fixed that day from being republished.
Defect 3 survived for months because **a test asserted it** - when you correct a
published claim, grep the tests as well as the prose. `tests/test_claims_register.py`,
24 tests, in the data loop's publish gate.

**0.11. The context layer - CLOSED 2026-10-20** (record: `DECISIONS.md` "0.11, closed";
`plan/context-layer.md` "CLOSED 2026-10-20"). **The one remaining item is time, not work** - do
not count it as deferred: the engine's gate of 8 effective observations is about mid-2027; read the
brief's `context_eval` line. Three constraints survive it, beyond settled row "ctx":

- **A claim whose check tests the plumbing instead of the assertion is an unchecked claim.** Every
  computational sentence on a context panel has a `context.*` claim checked by behaviour
  (`tests/test_context_layer_claims.py` renders the generator's own page).
- **Every quote says when it was taken** (`options_cache.market_session_date` / `is_session_date` /
  `live_quote_stamp`, one rule for the cache, the live pass and the generator); **a mid-session run
  never writes `data/context_log/`** (`context_signals.mid_session_reason`); the skew before
  2026-10-16's log is excluded from `context_eval`, never spliced. Do not loosen `MAX_REL_SPREAD`
  or the IV bounds to raise coverage.
- The option-implied signals and the macro backdrop are **not** score candidates (findings, not
  pending); the track record is never methodology evidence.

**0.12. Metric audit residuals - CLOSED 2026-10-12** (`DECISIONS.md` "0.12, closed";
`research/2026-10-09-metric-audit.md`). Two constraints survive it:

- **The momentum panic rule's three numbers are set in advance and are never re-fitted** -
  S&P 500 total-return 24-month return negative **and** 126-day volatility above a fixed
  20.6%, momentum x0.70, freed weight split to Quality and Valuation, never raised
  (`factor_engine.market_panic_state`, `tests/test_momentum_panic_rule.py`). Do not tune them
  to recent data or to results; change `research/2026-10-09-momentum-regime.md` and the
  changelog first. The run's reading is in `effective_weights.json`.
- **Accruals are counted three times inside Quality** (0.49 with Beneish, 0.00 with Piotroski,
  13 points in all) - measured, deliberately unchanged. Do not "discover" it again.

**0.15. What the ranking is for - CLOSED 2026-11-21: D, a teaching tool with no return claim**
(`research/2026-11-19-what-the-ranking-is-for.md`, criteria pre-registered in section 3; the
record is in `DECISIONS.md` "Moved out of CLAUDE.md, 2026-11-27"). **No surface may present the
ranking's return as a result** (claims `page.hero_screen`, `context.track_luck`); phase 3's universe
inherits the framing. **Do not reopen A on survivorship** (section 4c) **and do not read the
2020-2026 twelve-month +0.038 as a finding.**

**0.6. One observation per run date - CLOSED 2026-10-08.** The record moved to `DECISIONS.md`
("0.6, closed") on 2026-10-16. The constraint: **every append-once-per-run file holds one row
per run date** - `dispersion_history.csv`, `improvement/snapshots/` and
`factor_vol_history.csv`, the last of which feeds *scoring* through
`adjust_momentum_weight`. A fourth such file gets its tripwire in the same module.
`tests/test_one_observation_per_run_date.py`, 11 tests.

**0.10. Keep the inputs the history-based metrics need, at fetch - CLOSED 2026-11-27** (retrospective:
open 51 days with only two weight-0 metrics left, which the item itself called low value, and listed
"also open" on every health line). **(a)-(d) were BUILT** 2026-10-09: beta prints its covariance /
variance, volatility its daily standard deviation x 252^0.5, the three surprise metrics their four
quarters (and Jensen's alpha its CAPM terms, until residual momentum replaced it 2026-11-24). Sharpe
and Sortino are **not owed**: at weight 0 the page gives them no row - `categoryWorkings` lists a
weight-0 metric by name under "Not used in this score" - so an equation would never be seen (built and
reverted 2026-12-31 13:00; redo it only if a weight or preset puts them back on a row).
What binds is the pattern, for any new history-based metric:

**The pattern to copy is `max_drawdown_1y`:** the two closes the fall was measured between are
computed **where the metric is computed**, stored as `_mdd_peak` / `_mdd_trough`, published
through `ENGINE_KEYS`, and divided on the row - one computation, published, never a second one in
the generator or in JS (row 0.8). The argument for finishing it at all: writing that equation down
is what exposed the log-return compounding error - *you cannot write a metric's arithmetic down
without checking it.* Coverage measured 2026-10-08 at 15 exact equations of 29 weighted metrics,
58.0% of composite weight (`research/measurements/2026-10-08-equation-coverage.py`) -
**re-measure rather than trusting that number.**
