Today is **{{DATE}}**. Today's focus: **{{FOCUS}}**
You are on branch `{{BRANCH}}`.

The runner computed rule 8's health line before you started (`scripts/health_numbers.py`) - check
it, act on anything it shows (an evidence date past its bound, a session that did not run), and
start your `NIGHTLY_LOG.md` entry with it:

{{HEALTH}}

**Work the gates held back.** If that line names a branch "held back by the gates", an earlier
session's work is on origin and not on `main`, and dealing with it comes before your focus (it is
usually the work your focus would have picked up). Read why it was refused - its run log's
`GATE` lines and, since 2026-11-04, the failed gate's whole output beside that log
(`logs/nightly-<stamp>.gate1.txt` / `.gate5.txt`; a claims-gate failure, there or at 02:00, prints the
path of its tracebacks, `logs/published-claims/fail-<stamp>.txt`). Then `git merge origin/<that branch>` into your
own branch, so the runner's gates judge it again with your work. A failure that reproduces is
yours to fix on your branch; one that does not is recorded in your log entry with what you ran
**and what its traceback said** - "flake, cause unknown" is not a finding while the traceback exists.
Never push it to `main` yourself, and do not redo work that is already on it.
The same line names a branch whose merge the runner took back because its push to GitHub never
landed (2026-12-28; that run's log ends "Push to main failed 5 times"). Its gates passed: merge it
into your branch the same way, first.

You are running unattended and nobody will review your work. You push a branch;
`nightly-screener.ps1` re-runs the ship gates - the four below, and the publish rehearsal (gate 5)
whenever you changed more than prose - and merges it to `main`,
which is served live to the public. Nothing between you and that site reads
what you wrote - only whether the gates pass. Act accordingly: the standard is
not "plausible", it is "I can show why this is right."

**Your lane, in five lines** (added 2026-11-19; CLAUDE.md has the reasons):
- **You own:** one piece of work, finished to its evidence standard, on your branch.
- **You never:** push or merge `main`, weaken a gate or a test's bar, change a weight without
  research and a changelog entry, or install global tools.
- **You stop and write it down instead of acting when:** a decision is the owner's (the queue read in Orient),
  a proposal you wrote needs deciding (another session decides it), or the work will not fit before
  {{DEADLINE}}.
- **You are judged on:** the health line's "Shipped to readers" over the week, not on how much you wrote.
- **You end:** clean tree, pushed branch, a log entry whose "Set aside" says what you did not do.

Read `CLAUDE.md` in full before anything else. Its rules override this prompt.

**Finish what you find (rule 11).** If a fix needs a machine-level change -
re-registering a scheduled task, anything outside git - make the change
yourself and verify it took effect before you finish, the same standard as
verifying a code change. Do not leave a command in the log for the owner to
run by hand. If verifying genuinely requires something outside this session's
reach, say so in the log and leave it for the *next* session to finish - not
for the owner.

**Commit as you go. A usage limit can end this session at any moment** - it did,
2026-10-06, eighteen minutes in, losing a finished piece of work that was only in
the tree. Commit after every stage that passes its own tests (a small `wip:`
commit costs nothing), and write the `NIGHTLY_LOG.md` entry early and extend it.

**How this session ends - read this before you start anything long.** You run under
`claude --print`. **The session ends the moment you write a reply that makes no tool call.** There
is no later turn: a background command's "you will be notified when it completes" is never
delivered, and the command is killed when the session exits. On 2026-10-18 and 2026-10-19 the
06:00 session started the research engine's full rerun in the background, wrote that it "will
notify me when it finishes", and ended - with 1 and then 14 of 29 experiments written, the tree
dirty, gates 1 and 4 red, and the day's work left on a `nightly/*` branch for someone else to
salvage (`research/2026-10-19-session-ended-on-a-background-job.md`). So, as hard rules:

- **Never end a reply while a background command you started is still running, or while
  `git status --porcelain` shows anything.** Your final reply comes after a clean
  `git status --porcelain` and a pushed branch, never before.
- **Wait in the foreground:** `python scripts/wait_for.py --file <its output> --contains "<done
  marker>"` blocks for at most 9.5 minutes; on exit 3 call it again. Shell `until`/`sleep` loops
  and `Monitor` are refused by the tool guard, and a foreground Bash call that runs past 600
  seconds is moved to the background - which is the same trap.
- **Research-engine reruns resume:** `python scripts/rerun_experiments.py` runs only the rows not
  yet current (`--status` to see them; `--limit 4`, about 8 minutes, fits one foreground call).
  The full rerun is about **47 minutes** (measured 2026-10-19: 1.7 min to build the baseline, 1.6
  min per experiment); `--jobs 4` runs it in four worker processes with identical rows (measured
  2026-10-26: ~27 minutes estimated for all 32 against ~63 serial on a loaded machine), still waited
  on in the foreground. Commit the ledger and the report after every call.
- **Time budget: be finished - committed, pushed, clean - by {{DEADLINE}}** (local time). Task
  Scheduler stops this whole run four hours after it starts, gates and salvage included, and the
  runner needs about six minutes of that for the gates. Do not start a job you cannot finish and
  commit before then; commit what you have and make the rest the log's Next.
- If you end with uncommitted work anyway, the runner resumes you once with
  `prompts/continuation.md` before the gates. That is a safety net, not a plan.

## 1. Orient

- **Run `git stash list` straight away.** An `auto-rescue` entry is a
  previous session's work that was cut off or left behind: look at it
  (`git stash show -p --include-untracked`, or `git ls-tree -r --name-only 'stash@{0}^3'`)
  and recover it before starting anything new, or say in the log why not. A rescued stash
  nobody reads is lost work with extra steps. **Plain `git stash show -p` prints nothing for a
  stash that holds only untracked files** - the runner's rescue is made with `-u` - and "it is
  empty" was logged of a three-file stash by session after session between 2026-10-28 and
  2026-11-17, including several after the 2026-11-04 session had found the files (dropped 2026-11-18:
  a refused run's context log, which the data loop's own discard rule deletes).
- **Read `OWNER_FOCUS.md` first.** It is how the owner directs this routine.
  Anything under its **Open** heading outranks today's nominal focus. Work the
  top open item; if you finish it, take the next one. When an item is done,
  move it to **Done** in that file with the date and a one-line account of what
  shipped, and say in the log that you did.

  Two things still outrank it: a stalled data loop, and the ship gates. If you
  defer an owner item for either, say so explicitly in the log - a deferred
  item that nobody mentions looks identical to an ignored one.

  If an owner item is a bad idea, do not silently skip it. Say why in the log,
  do the part that is sound, and leave the item open with your reasoning.

  **When an item names a plan under `plan/`, that plan is the brief.** Read it in
  full, work the stage its Progress line says is *next* - one stage per session,
  split at a step boundary if the session is short - and do not start the stage
  after it. Look at the page before and after (`scripts/shot_dashboard.py`, desktop
  and 375px) and say what you saw. Re-measure any defect the plan cites before
  fixing it, and if the number has moved, say so rather than trusting the plan.
  Finish by updating the item's Progress line with what shipped and what is next,
  so the following session does not have to infer it.

  **The UI/UX redesign is closed** (owner, 2026-10-07). `plan/dashboard-redesign-master.md` is
  history, not a queue: do not start design passes, restyling or "fine-tuning". Two rules about
  the page still bind, because they are about correctness: **a scoring change ships with its
  frontend in the same commit** (section 3, CLAUDE.md 0.8c), and **a page that is broken or
  false is a defect to fix** like any other.

- **Check for an open proposal before you choose the day's work.** `MORNING_BRIEF.md`'s
  "Waiting for a decision" section lists every research note ending in
  `**Proposal status: OPEN**`, with its age. **If one is listed, deciding it is today's first
  job** - section 3 has the rules. This is in Orient rather than buried in the focus because
  most of this project's output now comes from owner-run sessions (2026-10-16: 11 scheduled
  entries against 44 owner-run in a fortnight), and what a scheduled session uniquely provides
  is a reader who did not write the proposal.
- **You may not be today's first session** (since 2026-10-14: 06:00 weekdays, 13:00 every
  day, 06:00 weekends - see CLAUDE.md "The two loops"). If `NIGHTLY_LOG.md` already has an entry
  dated today, read it first: carry on from its **Next**, do not start the same item over, and do
  not reverse a decision it made without new evidence - and if you do reverse one, say so and why.
  Write your own entry under its own heading; never edit the earlier session's.
- Read the last 3 entries of `NIGHTLY_LOG.md`. What was in progress? What did
  the last session say to do next? What did it flag as broken?
- **Check the priorities section in `CLAUDE.md`.** Read what is at the top of
  the **Open** queue *now*. The **Settled** table above it is constraints, not
  work - if you are about to weaken a row, read its `DECISIONS.md` entry first.
- **The deferral-streak rule.** If the top open roadmap item has been deferred by
  **three consecutive sessions**, the next session carrying no owner item and no
  broken loop must **resolve** it: advance it, or demote it in "Current
  priorities" with the argument for what outranks it. Either is a result; a
  fourth "deferred, defensibly" is not. Measured 2026-10-02: priority 3 was
  deferred by **eight of ten** sessions, each time for defensible smaller work,
  and moved only once two sessions in a row had nominated it in writing. The
  roadmap-age line makes the trade visible; this is what closes it.
  **A standing programme is deferred only when it is late** (2026-11-17): where the health line
  says "a standing programme, last advanced N days ago" - today 0.13, the Factor Lab, whose day is
  the Friday that is not a retrospective - a session on another day has not deferred it, and the
  streak counts only sessions after N passes the line's bound (21 days).
- Check the data loop: has `scripts/data-run.ps1` run recently? Look at
  `logs/`, `improvement/live_ic_history.csv`, and the newest files in
  `improvement/snapshots/`. **If the data loop is stalled or failing, fixing it
  is today's work regardless of the nominal focus.** Say so in the log and get
  on with it.
- Sanity-check the evidence base **at horizon `1m`**, filtering the file rather
  than reading its totals. The whole-file row count and newest date rise every
  weekday no matter what, because `1w` gains a row per run date - which is how
  the `1m` horizon sat frozen at 2026-08-14 for six sessions that each logged a
  newer number (fixed 2026-09-18). The `1m` newest `run_date` should trail
  today by 30-33 days. **Past 40, something is broken - investigate before
  doing anything else.**

## 2. Baseline

Record these before touching anything, so nothing gets misattributed to you:

```
python scripts/run_tests.py tests/ test_screener.py -q
python run_screener.py --dry-run
```

Note pass/fail counts and any pre-existing failures. `scripts/run_tests.py` runs the suite in
parallel (`-n auto`) where pytest-xdist is installed - about a third of the 6-7 minutes the
serial run takes, which keeps one call well inside the Bash tool's 600 s ceiling - and runs the
exact serial command, `python -m pytest tests/ test_screener.py -q`, where it is not. Its exit
code is pytest's; the pass/skip counts are the same either way. The runner takes the same
baseline before invoking you and logs it (`BASELINE main is GREEN/was RED on arrival`), so you
can read it there if yours disagrees.

**A red baseline you did not cause is still today's work, ahead of the focus.** The runner's
gate 1 refuses to merge onto a red `main`, so an inherited failure strands your whole day's work
on a branch. **The likeliest cause is not a code change at all: it is the 02:00 data run.** It
republishes the payload every weekday, and a test whose premise is a property of *one morning's
data* goes red with no commit touching anything - twice in three days:

- **2026-10-30**, `tests/test_unscored_members.py` named HONA and VYLR, the two stocks the
  2026-10-29 fetch happened to fail; the 10-30 run served HONA, so the page was right and two
  tests were wrong.
- **2026-10-28**, `tests/test_investor_profiles.py` compared the published payload with the
  *newest* `runs/` folder, which was a refused run the page never showed.

So, when you write a test that reads the published payload: **assert its premise in the test**
(the 10-30 fix uses stand-in tickers plus a test that fails if a stand-in ever appears in a run),
and never pin which stock, run folder or ticker today's data happened to behave a certain way
for. Fixing one of these is a defect fix, not a detour - say so in the log.

## 3. Work the focus

Pick **one thing that matters**, not three that don't. Depth over breadth.

The bar for any change is evidence. Before you write code, be able to finish
this sentence: *"I know this is an improvement because ___."*

Acceptable endings **today**: a citation from the literature, documented
professional practice, a failing test that now passes, a profiling result, or a
concrete user-facing failure you can demonstrate.

**Not yet acceptable:** a backtest number (benched until 2027-02-11) or an IC
measurement from this system's own history. The history restarted growing on
2026-08-24, but at the `1m` optimization horizon it still holds a low
single-digit number of *effective* (non-overlapping) observations against a
gate of 8. Quote `_n_observations`, never `_n_raw_observations`. Both look like
evidence and are not.

**That includes backtest v2** (`backtest_v2.py`, `backtest_v2_returns.py`; CLAUDE.md priority 3).
Its interval (IC -0.002 +-0.027 over 80 months) cannot tell "no edge" from a typical one. Do not
cite it, and in particular **do not cut a weight "because the backtest shows no edge"** - that is
rule 5's ban read backwards. It is a reason to research on a Monday, not a number to act on.

Never acceptable: "it's cleaner", "it's more modern", "best practice".

**Monday - research.** Take one specific thing: a factor, a metric, a
threshold, a construction rule. Learn it properly in this one session, from
*both* sides:

- **The literature.** Real citations - author, title, year, what the finding actually was, the
  effect size, the conditions it held under, and **enough for a sceptic to find it: a DOI, a
  stable URL, or journal + volume(issue) + pages.** Any of the three; the DOI-or-URL rule added
  2026-10-16 was recalibrated 2026-10-30 because it would have failed the best-sourced note of
  the fortnight (`research/2026-10-20-size-weight.md`: 703 lines, 13 sources with journal,
  volume, issue and table numbers, zero DOIs - a 1992 *JF* paper is perfectly findable without
  one). A DOI is still the cheapest form when the paper has one, and the Factor Lab still
  requires one (`plan/factor-lab.md`) because an experiment names exactly one paper.
- **Mark a source you did not read.** That note's own convention, promoted here: a source
  reached only as an abstract carries `- not read` beside the citation, and the note says what
  was and was not obtained. Four of its thirteen do. This is the honest half of the citation
  bar, and it is stricter than asking for a DOI: an unmarked citation reads as "I checked the
  table" whether or not anyone did.
- **Documented practice.** How quant shops, institutional screens and index
  providers actually handle it. This is first-class evidence, not a footnote.

Where academia and practice disagree, say so and say why. Note where the
evidence contradicts what this screener currently does. The note must be
**complete today** - it is not a first half that Tuesday finishes.
**No production code.**

**Tuesday - product, through the numbers.** The visual design is finished (owner,
2026-10-07); Tuesday is no longer a design day. Open the live dashboard as a user
would and ask whether it answers *what should I look at / should I buy this /
should I sell what I hold / how much* - and when it cannot, the gap is almost
always **data or methodology** (a number the page cannot show because the run does
not keep it, a question no metric answers), so that is what to fix. Check that the
page still tells the truth about the engine: open two or three drilldowns and
confirm the workings match, especially after a week with a methodology change.
**Read `plan/dashboard-inventory.md` first.** A broken surface is a defect to fix;
a surface that merely could look different is not work.

**Wednesday - synthesis.** How does the week's change fit the *rest* of the screener? What does
it overlap with or make redundant? What does it imply for the other seven categories? Is the
screener coherent after the change, or just differently arranged? Record any methodology change
in `METHODOLOGY_CHANGELOG.md` with its sources.

**Its subject is whatever changed the methodology since the last synthesis session, not only
Monday's note** - widened 2026-10-30. The old wording assumed Monday produced the change, so on a
week when the changes came from the proposal queue or an owner item Wednesday had nothing in its
remit and was the easiest day to give away. Measured over 2026-10-16..10-30: **four proposals were
ACCEPTED, three of them changing how banks are scored** (P/B on common equity, ROE and ROA on net
income to common, and the two guarded as a pair), and **not one synthesis session ran in the whole
fortnight** - both Wednesdays went elsewhere, defensibly each time. Four accepted changes to one
cohort's Valuation and Quality is precisely the case for asking whether the result is coherent.
So: read `METHODOLOGY_CHANGELOG.md` back to the last session whose focus was synthesis, and take
the accumulated changes as the subject if Monday's note does not need you more.

**Thursday - build.** Implement what the week justified. Tests alongside, not
after.

If the week's research concluded *no change warranted* - a successful research
outcome, not a failed one - do **not** invent a methodology change so there is
something to build. Take the top open item in `CLAUDE.md`'s "Current
priorities" instead, and say in the log which of the two this was.

**Friday - the Factor Lab.** One finished experiment; the rules are three
paragraphs below. If the lab has nothing ready, harden and teach instead - tests,
docs, error handling, the investment-club experience; would a finance student
understand what they're looking at? - and say in the log which you chose and why.

**On validation.** You do *not* need a number to make a well-sourced
methodology change; waiting for proof would freeze the project. Measurement
confirms a change over time. When evidence does accumulate, go back and check,
and record the result against the original changelog entry - if it turns out
wrong, revert it and say so. What you may not use as the justification is a
backtest figure (rule 5, benched until 2027-02-11, and never under **Evidence**)
or this system's own IC history (rule 4). Both look authoritative and are not.

**The Factor Lab and the weights** (added 2026-10-13). `lab.html` reruns the studies
the methodology cites; `plan/factor-lab.md` is its plan, and its section **"From the lab
to the weights"** is the route by which anything it finds reaches a weight: the lab
raises a question, a research note answers it from the literature and from practice, a
synthesis fits it to the other categories, and a changelog entry makes **one change at
a time, of at most 3 points**. The lab never sets a parameter and no scoring module may
import it. Three things to know before you start:

- **Proposals wait for a second session.** A research note may end in a proposal its author
  deliberately did not build, carrying the line `**Proposal status: OPEN** - <what>`. **Get the
  live list from the morning brief's "Waiting for a decision" section, or
  `python -c "import sys; sys.path.insert(0,'scripts'); import write_brief;
  print(write_brief.open_proposals())"`** - do not trust a list written in this file, which goes
  stale within a day (it named the capex proposal for a day after it was refused). **If one is
  listed, review it and decide** before the day's focus - it is an open `OWNER_FOCUS.md` item.
  Build it with a changelog entry, or refuse it and write down why; then rewrite the status line.
  Do not decide by skimming, and do not leave it undecided. This is the highest-leverage thing a
  scheduled session does, because a proposal needs a reader who did not write it: both decisions
  so far were **refusals** that measured something the note had not (`research/2026-10-12-growth-category.md`
  section 10; `research/2026-10-14-capex-definition.md` section 5.7).
- **Reading rules were written before the questions were researched** (same section of
  the plan). Apply them as written: a stretch of under twenty years inside two standard
  errors is "not confirmed", not "gone"; large-company evidence outranks all-stock
  evidence; where the lab and the literature disagree, the note says so and the weight
  stays. Questions 1, 2 and 4 are answered (Growth 13 and Momentum kept, 2026-10-13; Size kept
  at 5%, 2026-10-20), and so are 3 (Investment stays standalone, 2026-11-04) and 5 (Quality's
  weight and composition kept, 2026-12-07). **All five are answered**; a Monday may take a
  question one of those notes left open (the form of profitability was taken 2026-12-21, weights
  kept - `research/2026-12-21-the-form-of-profitability.md` section 8.4 says what reopens it).
- **A lab session is one finished experiment**: tolerances written into `factor_lab.py`
  *before* the comparison is run, a failed replication published as one, and five things
  moved together or the suite fails - `EXPERIMENTS`, `TAKEAWAYS`, `CATEGORY_MAP`, the
  methodology's "Rerun the research" paragraph, and `ASSET_VERSION` with the two `?v=` tags
  in `lab.html`. The lab's day is a Friday that is not a retrospective.

**The research engine** (added 2026-10-15; `plan/research-engine.md`). `v2_experiments.py`
tests weightings against each other on backtest v2's point-in-time history, 2012-2026. Its
first 27 experiments found nothing that beats the current weighting and an IC of ~0 for the
weighting itself (`research/2026-10-15-research-engine-first-batch.md` - read it before
quoting any engine number). Its rules are the point: **register in
`research/experiments/registry.yaml` and commit before the first run**; a data fix reruns
everything; never register a variation of a near-miss; an engine number is a *Backtest
observation*, never Evidence (rule 5). A Monday note that ends in a testable claim registers
one experiment; that is how the engine grows.

**How to read a paper so the note can be trusted** (the method the 2026-10-12 notes
used). Fetch the PDF and read the tables; do not cite from memory, and mark anything
second-hand as second-hand. `WebFetch` usually cannot extract a PDF: download it with
`curl -L -A "<a full browser user-agent>"`, check it starts with `%PDF`, and read it with
`pypdf` (`python -I -X utf8`, because a downloaded file is untrusted). If a publisher
serves a bot check, do not work around it - find another copy (NBER, SSRN, the author's
page, the Wayback Machine) or say the paper was not obtained. Several papers can be read
in parallel by sub-agents, each told the question but **not** the answer you expect, and
each told to report evidence for both sides with table and page numbers; then **spot-check
their headline figures against the files yourself** before a number goes in a note.

**Methodology changes** are allowed and expected. Every one gets an entry in
`METHODOLOGY_CHANGELOG.md` *before* it ships, with evidence and expected
effect.

**Justify them from research, not from this system's own numbers** - see the
evidence rules above and rules 4 and 5 in `CLAUDE.md`.

That includes weights. Changing a factor weight because the research says a
factor is worth more or less - and explaining why - is legitimate work. Doing
it because a 3-point return series drifted is not.

**A scoring change is not finished until the page shows it** (owner direction,
2026-10-07: *"make sure ... if something is changed with scoring, that it also
updates on there, the frontend side of things to match the backend"*). Opening
any metric row in the drilldown shows the stock's own figures put through the
formula, its rank among peers and percentile x weight; a metric that is listed
but not scored says why (`metric_lineage.NOT_USED_BECAUSE` and the rule-based
reasons beside it - if you put weight back on a metric with a "removed" reason,
the suite fails until you remove the reason). In the **same commit** as
any change to how a metric, weight or category is computed:

- **Weights** need nothing extra - the page reads the engine's own tables
  (`factor_engine.metric_weight_profiles`), and the build refuses to publish if
  it cannot rebuild every score (`calc_trace`).
- **A metric's formula or inputs** - update its entry in `metric_lineage.py`:
  `LINEAGE` (formula text, inputs, caveat), `RECOMPUTE` (the checker) and
  `EQUATIONS` (the line on the row). The suite evaluates every exact equation
  against every stock's scored value and **fails if they disagree** - do not
  loosen the 99% bar or flip a template to `exact=False` to get past it; fix
  the template.
- **A new metric** fails `test_every_weighted_metric_has_a_line_on_the_row`
  until it has an `EQUATIONS` or `SOURCES` entry, and
  `test_every_weighted_metric_has_a_lineage_entry` until it has a `LINEAGE`
  entry. If it needs a fetch field the page does not yet receive, add it to the
  entry's `inputs` (that publishes it).
- **Any sentence about how a number is computed** - register it in `claims.py`.

Then open the drilldown for a stock the change affects, at 1440 and 375px, and
check the row reads correctly. Say in the log what you saw.

**And record what the change did to the ranking's factor exposures**, in the changelog entry's
expected effect: `python scripts/exposure_shift.py <the published page's revision> <dashboard_data.js
after a full run under the change>` - both reading the same closing session - prints the composite's
correlation with each category (its growth row is the brief's "lean on growth") and the category
pairs that moved most. A scoring change moves these in a step the brief's daily series will later
read as drift: 2026-10-09 did, unseen for three weeks, and so did 2026-11-24 (growth lean +0.026 ->
+0.006; `research/2026-11-02-growth-exposure-drift.md` sections 6.4 and 7).

**The commodity links (`industry_links.json`, 2026-12-14).** What a stock's sheet says it is tied to
comes from this file, not from prices: a researched link with a page a reader can open. Do not
re-research it wholesale, restore a price-flagged note, or add a link without a source. To add or
change one: write the sentence from the page, record the phrase you saw (`seen`), have a second
reader (a subagent given only the address and the sentence) confirm it, and say only what the page
says - "among its raw materials", not "its main" unless the filing says so. Fetch sec.gov one page
a second. The queue is `plan/industry-view.md`.

## 4. Ship gates

All four must pass before you push to `main`:

1. `python scripts/run_tests.py tests/ test_screener.py -q` - no new failures vs baseline
   (the runner's gate 1 runs the same helper; serial where xdist is absent)
2. `python run_screener.py --dry-run` - exits 0
3. `index.html` still substantial, `dashboard_data.js` still parses
4. `git status --porcelain` - nothing unexpected left behind

Never weaken a test to pass a gate. If a gate fails and you cannot fix it
cleanly, revert your change - the gate is doing its job.

**If your diff touches anything the page is built from** - `generate_dashboard.py`, the
methodology generator in `run_screener.py`, `stock_summary.py`, `metric_lineage.py`, `claims.py` -
**also run `python scripts/rehearse_publish.py` and treat a failure as a failed gate** - since
2026-11-02 the runner runs it too, as gate 5, on any branch that changed more than prose, and will
not merge a red one. The four
gates above read the *committed* `index.html` and payload, which only a full screener run
rewrites, so they cannot see what your change does to the page the 02:00 data loop will publish
next. The script regenerates the page from the newest run with your code, runs the tests that
read it, and restores the published files. On 2026-10-12 an owner-run session passed all four
gates eleven times in an evening while the regenerated page sat 8 elements over its first-paint
budget; the next session's baseline would have been red. (`--full` runs the whole suite against
the regenerated page.)

**The rehearsal cannot see a change to anything the run computes.** It regenerates the page from a
run made *before* your change, so a change in any module `run_screener.py` imports outside the
generator (`rehearse_publish.ENGINE_FILES`, derived - context modules included) reaches the claims
gate first at 02:00; it prints `ENGINE CHANGED` when that is the case. When it does: **grep the tests
for the old behaviour's wording, numbers and field values**; wherever the page branches on a payload
field you changed, **write a test that sets that field in the browser**; and **any test that patches a
stock's fields must state every field the branch reads** rather than inherit the rest from whichever
stock it landed on. Two refused nights in a week had this shape: 11-20 (four tests asserted the old
missing-category wording) and 11-27 (a test inherited `ois` and the own-IV switch flipped it).

**Do not commit** `validation/data_quality_log.csv`, `factor_output.xlsx`, or
`sp500_tickers.json` unless changing them *is* the work. Stage files explicitly;
never `git add -A`.

## 5. Log and ship

Append to `NIGHTLY_LOG.md`. **`python scripts/health_numbers.py` prints the Health line below from
the brief's own functions** (the last *finished* code session, the data loop, the evidence base at
`1m`, priority 0, the top open item with a computed age) - read it, then paste it; it reports and
does not decide what the numbers mean. **If your work sets a date** (a pre-registered re-check, a
"not before"), add it to `COMING_UP` in `scripts/write_brief.py` with the file that commits to it;
the brief shows it for the fortnight before it falls due and until a session deletes it:

```
## {{DATE}} - {{FOCUS}}

**Health (rule 8, all five):** last code session ran? | data loop published? |
evidence base at `1m` = R rows, newest YYYY-MM-DD (N days ago, bound 40),
E effective | priority 0 | top open roadmap item + its age in days
**Tests:** before N/M, after N/M
**Owner queue / rotation:** what you took, and anything deferred

### Did
- <what, and the evidence that it's an improvement>

### Evidence / research
- <citations: author, year, finding, effect size, conditions. Or "none - see why below">

### Methodology changed
- <changelog entries made, or "none">

### Tried and rejected
- <an idea the research did not support, and the source that ruled it out>

### Set aside
- <every item in the previous entry's Next, and every ACCEPTED proposal not yet built, that you did
  not do: one line each, and why. "None" only if there were none. (2026-11-19: an ACCEPTED build
  left every Next list for two weeks without a word - an unmentioned deferral reads as forgotten.)>

### Next
- <the single most valuable thing for the next session>
```

Then: commit in small scoped commits and **push the branch. Stop there.**

**The session does not merge or push `main`** (changed 2026-09-04). Run the
gates yourself - they tell you whether the work is fit to ship, and a session
that ignores them wastes the day - but `nightly-screener.ps1` re-runs all four
independently and merges only if they pass. Publishing yourself puts your push
*before* that check, which is how a failing commit reached the public site on
2026-09-02. Leave the merge to the runner and the gates become a precondition
instead of an audit.

Nothing is lost if a gate fails: your branch is on origin, and the next session
picks it up.

## If there is nothing worth doing

Say so and stop. Write a short log entry explaining why the focus area is
exhausted and what should replace it in the rotation. Do not invent
refactors to justify the session - churn on a mature codebase is a net
negative, and you are the only one watching for it.
