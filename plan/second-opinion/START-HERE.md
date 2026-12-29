# START HERE: build spec v6 (two tracks)

This folder is a build-ready spec for two things, built by Claude Code on the owner's PC:

1. **The second opinion** (track M, in the screener repo `screener-dashboard`): a display-only button showing a second, filings-based opinion on tonight's published top 25. A blind bull case and bear case are argued from verified SEC filing quotes; a judge scores five parts twice (a third time only on close calls); code moves each name at most 5 places; the page shows the reordered list with the quoted evidence, under an "Early read" label. Nothing in it touches a score, the published rank or `signals.json`. The owner approved this design (Dec 16-17, 2026: "bull and bear debate, show it right away"; no API key; run like the nightly sessions). v6 keeps all of that and improves it.
2. **The paper investor** (track I, new in v6, in its own folder **outside** the repo): a nightly program that reads the screener's quant outputs and the second opinion's private feed, meshes them by fixed rules, keeps a **paper** portfolio, and writes a private nightly log the owner reads on a phone: what it would buy, sell, add, trim or hold, why, and what would change each call; what would make each watch-list name a buy; proposed orders; and an honest scorecard. **It never places, changes or cancels an order and never moves money.** Real-account lines appear only as "proposed - not placed", for the owner to place by hand if the owner agrees.

`plan/dashboard-north-star.md` and `research/2026-10-27-tradingagents-ideas.md` in the repo say an LLM's opinion should not set an order. The owner explicitly chose the display-only second order on Dec 16-17, 2026 (it never touches the published Rank or any score); milestone M1 records that choice in the repo's `DECISIONS.md`, so do not stop on that conflict. The paper investor sets no real order either: its orders are paper, and its real-account lines are proposals the owner places or ignores.

Where these documents leave a gap, follow the screener repo's `CLAUDE.md` for track M and `INVESTOR-SPEC.md` for track I.

## What's new in v6, in one paragraph

The repo moved on (198 commits since Dec 17): the one detail payload is now 17 per-bucket files, and new rules govern lists of run artifacts and the revenue family; v6 fixes every row of the plan that depended on the old shape. The second opinion gains more CLI hardening, prepared-remarks exhibits from earnings 8-Ks (no transcript source is both free and allowed), the repo's own researched commodity links as fixed context, a skew monitor, a rubric-wording audit and a knowledge-boundary probe before Test 1, and a private one-way feed and follow list for the investor. The paper investor is new, with its rulebook, ledger, grading, change control and safety tests. An optional, later Phase 2 reads (never trades) the owner's Robinhood positions under strict, tested limits. `WHATS-NEW-V6.md` is the one-page summary.

## Reading order

1. **START-HERE.md** (this file).
2. **WHATS-NEW-V6.md**: what changed and why, and what only the owner decides. One page.
3. **OPEN-QUESTIONS.md**: the owner's choices, each with a default (Q1-Q13 for the second opinion; Q14-Q31 for the investor).
4. Track M:
   - **BUILD-ORDER.md**, first part: milestones M1-M12 (M11 optional; M12 new). Build in order; stop after each.
   - **BUILD-SPEC.md**: every file to add or change in the repo, the data shapes, the pipeline, the view, failure handling, settings, and section 17 (the investor feed).
   - **PROMPTS.md**: the second opinion's prompts and schemas, verbatim (7.1 is the rubric audit).
   - **EVALUATION-SPEC.md**: pre-registration, the knowledge-boundary probe, Test 1, the forward track, the hide rule, logging.
   - **VIEW-MOCKUP.html**: the look of the view, sample data only, not code to paste.
5. Track I:
   - **BUILD-ORDER.md**, second part: milestones I1-I10 (I10 optional).
   - **INVESTOR-SPEC.md**: the investor's architecture, inputs, meshing rule, rulebook with every number, triggers, ledger, grading, change control, nightly log with a worked example, safety rails and tests.
   - **INVESTOR-PROMPTS.md**: the analyst's prompts and every schema.
   - **BROKER-READ-ONLY.md**: optional Phase 2. Read it before deciding Q18; build it only on the owner's word.
6. Background only (the spec files win where they differ): **WHATS-NEW-V5.md**, **TRIAL-READS.md**, **background-plan-v3.md**, **research/** (four v5 notes and five v6 notes), **CHANGES-LOG.txt**.

## The rules that never bend

**Both tracks**
- **No trades, ever.** Nothing in either track places, changes or cancels an order or moves money. No brokerage library, order code or trading tool is added anywhere. The optional Phase 2 reads positions only, under the limits of `BROKER-READ-ONLY.md`: a small program with no model in it calls seven read tools by exact name, and no model session ever holds the broker connection.
- **No API key.** Model calls run through the owner's Claude Code sign-in (`claude -p`), on the owner's plan, inside one shared cap of about 150 calls a night (second opinion at most 130, investor at most 20), outside the Test 1 weeks; while Test 1's backlog runs, stage H adds up to about 400 a night on its own count (EVALUATION-SPEC.md 4.5), and the investor's 20 are unchanged.
- **No terms accepted for the owner**, no account opened, no sign-in done, no setting changed in any outside service by a build session. Those steps are the owner's.
- **No model call outside the scheduled jobs and the milestone steps that name them.** Tests use fakes and never touch the network, the clock or the real CLI.
- **Privacy.** No personal name, email address, account number or credential in any tracked file, log line, prompt or brief.

**Track M (the screener repo)**
- **Display-only.** Nothing from the second opinion reaches the composite, the published Rank, `signals.json`, `config.yaml`, an engine module or the `screener-bot` repo. Every payload file except the new one stays byte-identical with and without it (a test). The investor feed is private and one-way (BUILD-SPEC.md invariants I10, I11).
- **No new test failures before every commit** (CLAUDE.md gate 1). Take the baseline in the new worktree first: `python scripts/run_tests.py tests/ test_screener.py -q`, and record it in that session's `NIGHTLY_LOG.md` entry. Never weaken an existing test; change only the tests BUILD-SPEC.md section 2 names.
- **Context stays context** (I9). Official records, news, the industry block, the prior read and the plain judge never change a score or the order.
- **Payload files by pattern.** Find detail files from `detail_files` or by the pattern `dashboard_detail_*.js`, never by a hand-written name; read `$DataArtifacts` only through `scripts/runner_lists.py`; no apostrophe and no `)` inside a comment in that list; the new file's name must not start with `dashboard_detail`.
- **Filing text comes from code only**, by direct HTTP to sec.gov with the declared contact string (read from `data/sec/user_agent.txt`), paced and cached. A model never fetches anything.
- **PowerShell scripts:** ASCII, UTF-8 with BOM, only the cmdlets on `tests/test_scripts_static.py`'s allowlist, never `Move-Item`, `Rename-Item`, `Start-Process`, `Stop-Process` or `Wait-Process`; braces balanced; the evening script ends `exit 0` and runs no mutating git command.
- **Words on the page:** no advice words (`BANNED_TERMS` plus `second_opinion/words.py`); no "pick", "top pick", "recommendation", "rating" or "Move"; never call the list a portfolio; no model or provider name or model id anywhere in the page or a payload; do not reuse "The case against"; mask data names and verified quotes before checking words.
- **Banned identifiers** (`tests/test_ai_chat_removed.py:102-120`): use the `so-` / `so_` / `second_opinion` prefixes.
- **Phone rules** (375 px): nothing scrolls sideways; tap targets at least 44 px; the header note is never folded; with the view off, page height is unchanged; bull and bear get equal treatment.
- **Git:** work in the worktree `.claude/worktrees/second-opinion` on branch `second-opinion`; never leave anything untracked in the main checkout (the 02:00 run sweeps it with `git stash push -u`); keep the owner-session marker `<main checkout>/logs/.owner-session` fresh while working and delete it at the end; never `git push`, never merge to `main`, never change the Windows scheduled tasks unless the owner says so in words; never commit anything under `data/second_opinion/`.
- **`PUBLISH_VIEW` stays False** until the owner's go-ahead after one local preview (Q1). The view keeps "Early read" until the owner says otherwise.
- **Records:** `OWNER_FOCUS.md`, `DECISIONS.md`, `NIGHTLY_LOG.md`, `plan/second-opinion/` and `plan/dashboard-inventory.md`, as BUILD-SPEC.md 16 lists.
- **Quota:** make only the live calls a milestone names, and report how many you made.

**Track I (outside the repo)**
- **Its own folder, `C:\Investor\`** (outside the repo and OneDrive). It never writes into the screener repo, never runs git there, never writes `signals.json`, never reads or imports `screener-bot`, and never imports a screener module.
- **The clerk holds the pen.** Code writes every file and number; the model gets a brief on stdin, has **no tools**, and returns schema-checked JSON. A Python audit hook blocks writes outside `C:\Investor\`, unlisted network hosts and unlisted programs.
- **Paper only.** Every action in the log says paper; real-account lines say "PROPOSED - NOT PLACED".
- **The model never sees its scorecard, its P&L, cost basis or past log text, and never edits a rule.** Rules change only on the owner's yes, one parameter at a time, at most one change a quarter.
- **Private.** The log, ledger and proposals are never published.

## The first prompts to give Claude Code

Before either track (the owner does this by hand): download every file of this folder (the `.md` documents, `VIEW-MOCKUP.html`, `CHANGES-LOG.txt` and the `research/` subfolder with its nine files) into one local folder **outside** the screener repo, for example a `spec-v6` folder in Downloads, keeping `research/` as a subfolder. Note its full path; it replaces `<SPEC FOLDER>` below.

**Track M.** Open Claude Code in the screener repo on the owner's PC and paste:

> Create a worktree at .claude/worktrees/second-opinion on a new branch second-opinion (git worktree add .claude/worktrees/second-opinion -b second-opinion), and work only inside it from now on. Copy every file from the spec folder at <SPEC FOLDER>, including the research/ subfolder and VIEW-MOCKUP.html, into the worktree as plan/second-opinion/. Put nothing in the main checkout except the owner-session marker at logs/.owner-session. Then read plan/second-opinion/START-HERE.md and build milestone M1 from plan/second-opinion/BUILD-ORDER.md. Follow BUILD-SPEC.md and the repo's CLAUDE.md. Make no network request and no model call in this milestone. Stop after M1's checks pass and show me the results: the test baseline and the full test run, the extract output for the fixture, the quote-test table, the records you wrote, and git status in the main checkout. Do not push or merge.

For each later M milestone:

> Build milestone M<N> from plan/second-opinion/BUILD-ORDER.md in the worktree at .claude/worktrees/second-opinion. Stop after its checks pass and show me the results it lists. Do not push or merge.

**Track I.** Create the folder `C:\Investor\paper\` by hand, open Claude Code **in that folder** (not in the screener repo), accept the folder-trust prompt, and paste:

> This folder is the paper investor, a program that is separate from the screener repo. Initialise a local git repository here with no remote. Copy every file from the spec folder at <SPEC FOLDER>, including research/, into spec/ here and commit it. Read spec/START-HERE.md, then build milestone I1 from spec/BUILD-ORDER.md (the investor track) following spec/INVESTOR-SPEC.md. The screener repo at <SCREENER REPO PATH> is read-only: never create, edit or delete anything in it and never run git in it. This program never places, changes or cancels an order and never moves money; add no brokerage library and no MCP configuration. Make no network request and no model call in I1. Stop after I1's checks pass and show me the results it lists.

For each later I milestone:

> Build milestone I<N> from spec/BUILD-ORDER.md (the investor track) in C:\Investor\paper. Stop after its checks pass and show me the results it lists.

The tracks are independent. The investor can be built first; it runs on quant-only inputs, labelled, until milestone M12 gives it the second opinion's feed.

## When something doesn't fit

- If a requirement conflicts with an existing test or a `CLAUDE.md` rule, stop and tell the owner which two things conflict and what you suggest; do not pick silently.
- If a live step fails (an SEC refusal, a sign-in problem, a usage limit), stop that step, report it with the log path, and do not retry in a loop. No session ever runs a sign-in or auth command for the owner.
- **The Claude CLI login on the PC was recorded to run out on 2026-12-30 20:32 local time.** After that, every scheduled Claude session (the screener's, the second opinion's and the investor's analyst) fails until the owner signs in again (`claude.cmd auth login` in a terminal). Only the owner can do this.
