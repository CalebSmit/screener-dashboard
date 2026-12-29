# What's new in v6, and why (one page)

**What the owner asked for (Dec 29, 2026):** keep improving the qualitative second opinion, and add a nightly "personal investor" agent that meshes the quant screener with the qualitative read, keeps a paper portfolio and a nightly decision log with reasons and triggers, and improves as the screener improves. Plan only; nothing is set up tonight. Connecting Robinhood may be part of the plan, for **reading** positions only.

## What changed

1. **The second opinion is fixed for today's repo.** 198 commits landed since v5. The one detail payload became 17 per-bucket files, so every v5 row that named `dashboard_detail.js`, said "three payloads" or edited a hand-written file list is rewritten around `generate_dashboard.payload_file_names()` (BUILD-SPEC.md 2). New repo rules are followed: `$DataArtifacts` is read only through `runner_lists.py` (and no apostrophe in its comments); revenue concepts come from `filed_revenue.REVENUE`, never a local list; the screener's own `xchk` and `revenue_source.left_out` are reused so the pack never disagrees with the published score.
2. **The second opinion gets better** (each item, its evidence and strength in `research/qual-update.md`):
   - CLI hardening: three more variables stripped (an effort variable outranks `--effort`; alias redirects), the refusal fallback switched off, a version check and an init-event check that no MCP server and no tool beyond the structured-output tool loaded.
   - Prepared-remarks exhibits from the earnings 8-K, with any Q&A cut off. **No earnings-call transcript source is both free and allowed for automated or public use**, so none is used.
   - The repo's own researched commodity links go into the pack as fixed context and the card links to the existing "What moves this stock" card, because 8 of the top 25 were commodity sellers when the repo measured it and the read must not mistake a commodity bet for company quality.
   - A skew monitor (independent model reads can share one bullish lean), a rubric-wording audit before the prompts are frozen, a behavioural knowledge-boundary probe that can move Test 1's start later, and a gate report on what the pipeline's own acceptance rules drop.
   - Resolved: the CMS report endpoint works; OpenFEMA's credit wording and the NHC storm file name are known; CPSC has no terms page to read and stays off until the owner says yes.
3. **A private, one-way feed** (BUILD-SPEC.md 17, new milestone M12): the second opinion tells the investor what it read, its flags, falsifiers and facts; the investor sends back only a follow list of tickers, so held and watched names outside ranks 1-30 keep being watched (code checks nightly, a full read on a new filing). Followed reads are never published and never evaluated. Nothing about the paper book reaches a prompt.
4. **The paper investor** (INVESTOR-SPEC.md, INVESTOR-PROMPTS.md, track I1-I10), outside the repo.
5. **Optional Phase 2** (BROKER-READ-ONLY.md): reading Robinhood positions with a small program that has no model in it, under a separate Windows user.

## Key design choices, in plain words

- **It never trades.** No order code, no broker library, no trading tool, in any phase. Real-account lines are "proposed - not placed". Tests check the tool list, the code and the files outside its folder every night, and a planted-instruction canary runs weekly.
- **Code decides; the model explains.** A deterministic clerk writes every number and file. The model gets a text brief, has no tools at all, picks trigger thresholds from code-built menus, and gives probabilities in 0.05 steps that code scores.
- **The quant rank leads.** The read moves a top-25 name at most 5 places, hard flags block entry, and a read can never bring in a name the quant rank does not already put near the top. Until the second opinion exists, the investor runs quant-only, labelled.
- **Built not to lose money to process.** 20 names, equal weight, monthly review, a hold band, no price stops, no profit-taking, no averaging down, 10 bp costs, fills at the next close. The evidence behind each number is in INVESTOR-SPEC.md 7; the screener itself has no measured edge yet, and the log says so.
- **Honest grading.** A hash-chained ledger; shadow books that separate the screener, the rules, the qualitative layer and the model's own judgment; a "too early to judge" banner for the first 12 months; and plain power math (beating the market convincingly would take many years).
- **Improves without fooling itself.** The model never sees its own scorecard and keeps no lessons. Rule changes are proposed by code, one parameter at a time, approved by the owner, tested forward on a candidate book, at most one a quarter. When the screener's method changes, grading starts a new segment and nothing trades on the change alone.
- **Robinhood, read-only, later and optional.** Robinhood has no read-only mode, so read-only is enforced on the PC and backed on Robinhood's side by an agent account kept at $0 with trade approvals on. **No model session ever holds the Robinhood server.** A small program built on the official MCP Python SDK, running as a separate Windows user from an administrator-owned folder, checks the tool list against a pinned copy and calls only seven read tools by exact name from a hard-coded list; anything else is refused in code. Administrator-only deny rules and fail-closed hooks stay as a second layer for any Claude session. Whether that program can sign in and refresh unattended is confirmed first; if it cannot, Phase 2 is not built. The default is no connection and an optional `holdings.csv`.

## What only the owner decides (OPEN-QUESTIONS.md; each has a default)

Number of holdings (20); paper capital ($10,000); whether to keep a `holdings.csv`; whether ever to do Phase 2 (default no; not before 4 clean weeks); the separate Windows user and the $0 agent account with approvals on (required for Phase 2); the monthly review day; the provisional bands (enter 20, exit 35) until the repo's own measurement lands around April 2027; drawdown flags; tax treatment; where rule-change proposals reach the owner; where the ledger hash is anchored; plus v5's open choices (publishing the view, the evening slot, usage share, the five view choices, CPSC and the insurer line).

## One thing to do soon

**The Claude CLI login on the PC was recorded to run out on 2026-12-30 at 20:32 local time.** After that, every scheduled Claude session (the screener's nightly sessions now; the second opinion and the investor's analyst later) fails until the owner signs in again with `claude.cmd auth login` in a terminal. Only the owner can do it, and doing it before then loses nothing.
