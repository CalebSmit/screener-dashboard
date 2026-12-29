# Screener second opinion: a qualitative ranking for the top 25

Build plan for Claude Code, version 3 (2026-12-17; terms section rechecked the same morning). Version 3 builds in the owner's two choices (the bull and bear debate sets the order, and the reordered list shows right away) and a further round of research. It comes from an overnight research pass with several rounds of research agents and two critical reviews, checked against the screener-dashboard repo at commit 37f1d90 (2026-12-16). Nothing in the repo was changed.

## Morning overview (for the owner)

**What changed since version 2 (your two choices and a further research round)**
- **Your two choices are now decisions.** The bull and bear debate sets the second order, and the reordered list shows as soon as the button ships (you said "I think bull and bear debate, show it right away" on Dec 17).
- **The debate is built the way the research supports.** Each side writes its case blind, without seeing the other: at most 5 points of about 200 words, each with a filing quote and what would prove it wrong. There's no back-and-forth, because 2025-2026 studies found later rounds pull agents toward agreement and lower accuracy. The judge sees the two cases as "Case A" and "Case B" in random order and reads them twice with the order swapped. Any dimension where its two reads differ by 2 or more is marked contested and doesn't move the order.
- **The plain version stays, as a check.** It costs one extra call per read and is logged, never shown. Studies keep finding that much of debate's gain comes from simple averaging, so this is how you'll know whether the debate earns its extra usage.
- **"Show it right away" replaces the month-long private trial.** The button now ships together with the reader. I suggest about a week in which it runs, the automatic checks pass and you read a handful of cards before it goes public. It can also go live the first night if you'd rather; the first week's cards are then labelled as early and reread once the prompts are frozen. The post-cutoff test still runs alongside, and if it shows a clearly harmful signal, the reordering is hidden (the cards and flags stay) until a fix passes the same test.
- **A two-step quote check.** First the quote must appear in the filing word for word, then a separate quick check asks whether it actually supports the point. A 2026 study found models quote accurately, but only 34-79% of claims were fully supported by their quotes, so the first check alone catches the smaller problem. Points that fail are dropped before any judge sees them, in both the debate and the plain version, so the comparison stays fair.
- **Guards against agents going along with the crowd.** Analyst ratings, price targets and upgrade or downgrade headlines stay out (in a 2026 study, models agreed with the analyst's rating 87-91% of the time even with the rating removed). Nightly checks track how often the bear side concedes, how closely the judge just repeats the quant order, and whether longer cases win.
- **More live track records, and they're sobering.** The one ETF confirmed to pick stocks with an LLM (ticker LIVR, now GPT) trailed the S&P 500 by about 4 points in its first nine months. In a two-week live US stock contest, 6 of 32 model results made money. Two late-2026 studies found that when tests use only data after a model's training cutoff, most of the edge disappears. The closest match to your setup, an LLM screen on top of an S&P 500 quant model, lifted the Sharpe ratio from 1.01 to 1.09. That supports a small nudge capped at 5 places.
- **A concrete screen design** (section 4.7), drawn from Morningstar's "Bulls Say / Bears Say", Seeking Alpha's side-by-side ratings and others: the published order and the second-opinion order side by side, moves in words ("2 places higher") because your page already uses arrows for 30-day moves, an AI label on every card, a "Contested" marker, and a coverage line on the Flagged group.
- **Exact Claude Code settings** from Anthropic's docs (section 4.3): a JSON schema for each answer, all tools and connectors off, your CLAUDE.md files kept out, and no saved sessions. Two habits of the screener's own runner shouldn't be copied for this job (section 3.9).
- **Two repo catches.** The page's banned-word list includes "recommendation", which version 2's own page header used. Filing quotes also often contain words like "sell", so the plan now checks the AI's own words and handles verbatim quotes separately (section 2, rule 3).
- **The terms question is settled: running Claude Code on a schedule with your plan is allowed.** I read the current pages myself. The consumer terms bar scripted access "except when you are accessing our Services via an Anthropic API Key or where we otherwise explicitly permit it", and Anthropic's own Claude Code docs give that explicit permission: `claude setup-token` is "for CI pipelines, scripts, or other environments where interactive browser login isn't available", and "This token authenticates with your Claude subscription and requires a Pro, Max, Ultra, Team, or Enterprise plan." The restrictions on that page are aimed at outside developers who let other people sign in through their apps or run requests on other people's plans, which this job doesn't do. Two limits remain, both in section 5: plan limits "assume ordinary, individual usage", so the nightly cap stays; and if the screener becomes a product you offer others (a paid app), the docs point developers to an API key.
- **A fresh reviewer checked version 3,** and its fixes are in. A contested dimension now truly drops out of the order. The debate gets a forward record of its own, not only the plain version. The first week stays off the public site, because anything the site publishes is public. Test 1's read-out moves to late January, since it starts after the first week and runs five nights a week (section 3.10).

**What changed from version 1 to version 2** (where version 3 changed one of these, the list above wins)
- **It now runs through Claude Code on your PC, with no API key**, the same way the screener's nightly sessions run (your note on Dec 16). It uses your Max plan's usage, not money. The $100 monthly API credit in Max is real (confirmed on Anthropic's docs page), but it doesn't cover Claude Code, so it plays no part now.
- I added a test on filings made after Claude's training cutoff (June 2026). It scores every S&P 500 company's July-November quarterly reports, as they stood on each filing date. The returns it needs are all in by early January 2027 (one month) and February (three months). It runs on the frozen version after the month-long private trial. It mainly catches a signal that is clearly harmful or clearly strong; it is too small to prove a modest edge.
- Every S&P 500 company is now scored whenever it files, not just the top 25. That gives the evaluation 20 times more data. The full debate still runs only on the top 25.
- A plain version with no debate (one judge reading the three lens cards) now runs beside the debate and sets the order, because it's the version being tested. The debate is shown as reading material and takes over the order only if it does better going forward. Two 2026 studies found debate no better than averaging independent agents.
- I added more projects and live benchmarks (StockBench, LiveTradeBench, AI-Trader, DeepFund, a live test by Spain's market regulator, and others), plus 2025-2026 papers. A fixed scoring rubric did best in that live test, and red-flag reading by AI is still weak, so only hard filing facts can put a name in the Flagged group.
- Data: I checked about 20 data providers' terms. EDGAR and GDELT stay. StockNewsAPI ($20-50 a month) is an optional cleaner news feed that allows display. No source at hobby prices lets you show analyst revisions, so they stay out.
- A second reviewer checked this version (section 3.8). The main fixes:
  - the history test now uses only what was public on each filing date;
  - it is timed and sized honestly, with a real pass bar;
  - the setup shown on the page is the one being tested;
  - two build steps that would have broken the nightly run are corrected;
  - routine filings no longer trigger a new read.
- No extra money, apart from an optional $20-50 news feed. The cost is usage on your Max plan, shared with the screener's own sessions. The job caps its work each night and stands down when the plan's usage limit was hit, so the 06:00 session keeps first call. The one-time test runs a few dozen filings a night over two to three weeks.

**The recommendation.** Build a "second opinion" reader for the top 25. It reads each company's latest SEC filings, earnings release and news headlines. A bull advocate and a bear advocate each write their case blind, and a judge scores what the quant model can't see: business durability, management, what changed in the filings, and events. The judge's scores set the order, as you chose. Python then nudges the quant order a little, never past 5 places, and puts any name with a hard filing red flag (a restatement, a late filing, a going-concern doubt) in a separate Flagged group. It shows behind a "Second opinion" button beside the quant ranking, and it never touches the score, the rank, signals.json or the bot.

**What I researched.** Over 20 open-source agent projects and live trading benchmarks, around 110 papers (AI stock picking, agent debate and judging, herding, quote checking, filing signals, fake-news attacks, look-ahead bias), the terms of about 20 data providers, Claude's API features and prices, how other products show AI opinions, Claude Code's headless settings, and your screener's code and rules. More than 17 research agents worked in several rounds, and two more argued against the drafts.

**What I found.**
- The evidence for AI stock picking is real but small, and weakest in big companies. The best live test (MarketSenseAI on the S&P 500, Sep 2024 to Mar 2026) beat the index by about 1 point a month. Its authors say to use it as a filter on a list, which is your setup. A live 10-month test by Spain's market regulator on Spanish large caps found plain prompts added nothing, while a fixed scoring rubric added about 2 points a month. That was a long-short test of the top 5 against the bottom 5, before trading costs, so the real-world edge would be smaller.
- Almost every impressive backtest is contaminated, because the models remember what happened. The fix is to test only on data after the model's cutoff, which is now possible for July to December 2026.
- Agents arguing helps less than people think. Recent studies found debate no better than averaging independent agents, and long debates drift toward agreement. That's why the debate is one blind round, the judge reads it twice, and a no-debate version is logged beside it as a check.
- A quote can be real and still not support the point. A 2026 study found only about a third to four fifths of claims fully backed by their quotes, so each point gets a second check.
- In large caps, the text that matters most is rare hard events in filings. AI is still poor at spotting misleading writing (best F1 score 0.39 on SEC fraud cases), so only hard facts can flag a name.
- One planted fake news story can flip an AI's call, so news is only used to spot events, and a news-only event can't move a name far.

**Why it's a good first step, and how far to trust it.** It gives you what you asked for: a second, explainable ranking where every reason links to the filing it came from. It's built the way the evidence supports: a capped nudge on a strong quant list, a fixed rubric, and a red-flag catcher. It also keeps your site's rule that AI opinion stays out of the engine's numbers. Alongside the first weeks live, the post-cutoff test shows whether the scores lined up with returns on roughly 1,000 recent filings. It can catch a clearly harmful or clearly strong signal. It can't prove a small edge, and it covers one market period. Until the forward record builds, treat the reordering as a careful second look, and weigh the hard red flags most.

**Cost and your part.** No extra money: it runs on your Max plan through Claude Code, like the screener. The first week measures how much usage it takes beside the screener's sessions, and the nightly cap is set from that. Your part is keeping Claude Code signed in on your PC (that login expires Dec 30) and reading a handful of cards in the first week. Claude Code does the rest in phases:
1. Free filing red flags.
2. The AI reader and the button together, with about a week of checks before it goes public (or right away, if you prefer).
3. The post-cutoff test, run alongside on the frozen version, with a read-out in late January.
4. Monitoring, then experiments one at a time.

---
## 1. What we're building, in one paragraph

A separate nightly job reads the top 30 names of the last published quant run through three lenses (filings and accounting changes, business and management, events). It does a full read of a name only when that name has a new filing, a new event or has newly entered the list. A bull advocate and a bear advocate each make the case from the same evidence, and a judge scores a small rubric of things the quant engine can't see, quoting the filing behind every point. The debate judge's scores set the order (the owner's choice, Dec 17), and a plain single-judge score is logged beside them as a comparison. Python, not the model, turns the rubric into a small adjustment to the quant composite (in the engine's own units, at most 5 places) and moves names with hard filing red flags into a Flagged group. The 02:00 data run reads the finished result and publishes it as a display-only "Second opinion" view. The quant composite, `table_data.Rank`, `signals.json` and the screener-bot repo never see any of it. Every read is logged by filing vintage, so it can be judged forward over time. Separately, an **evaluation track** scores every S&P 500 company with a cheaper single-judge setup whenever it files a 10-K or 10-Q. That gives the evaluation enough companies to learn something, and a one-time **post-cutoff test** runs the same rubric on filings made after the model's training cutoff.

## 2. Ground rules from the repo

Claude Code should treat these as fixed:

1. **Context is shown beside the score, never in it.** This rule is in the CLAUDE.md settled row `ctx` (around line 735) and in `plan/context-layer.md`. This is a context-layer module. Nothing it produces may reach `raw`, `pct`, a category score, the composite, `table_data.Rank`, `signals.json` or the bot.
   - Name its fields with the `_ctx_so_` prefix so the existing isolation test catches them (`tests/test_context_layer.py:699-703` matches `_ctx_` names), and add a test of its own as well.
   - Log every published signal in `data/context_log/`, as the ctx row requires.
2. **This changes an earlier owner decision, so record it.**
   - The earlier position: `research/2026-10-27-tradingagents-ideas.md` section 7 says "Leave: LLM analysts and debates as a signal", and OWNER_FOCUS.md (2026-10-27) says "no AI opinion enters a score or a trade".
   - The owner's new request (voice, evening of 2026-12-16): *"I would really like there to be a button on the screener, somewhere on the dashboard where people can go and like look at both the qualitative and the quantitative analysis of the stocks and then have a different ranking of them"*. The owner limited it to the top 25 and wants it as "a really, really, really good first step", not something to trust all the way.
   - These fit together as long as the second ranking stays separate and display-only.
   - Record the change in OWNER_FOCUS.md, DECISIONS.md and a research note (this plan). Also record why the old AI chat was removed (answers couldn't be reproduced, `tests/test_ai_chat_removed.py:11-13`) and how this design answers that: text is frozen per filing vintage, and inputs and outputs are logged.
3. **Advice words can throw away a whole run.**
   - Anything published goes through `check_published_claims` (data-run.ps1:531-553). One banned word discards the run, and the bot's signals.json then goes stale. The precedent is "Buy" in Best Buy's name on 2026-11-10 (`tests/test_advice_ban_scope.py`).
   - Verbatim 10-K quotes will often contain "sell", "opportunity", "avoid" or "buy back" (`stock_summary.BANNED_TERMS`, :89-95).
   - So `second_opinion.py` checks every sentence the model wrote with `advice_terms_in()` and drops or regenerates a point that fails. Verbatim quotes are the filing's own words and are already verified, so a check over rendered text masks them and company names first, the way `without_data_names` (stock_summary.py:108) does for names. Claude Code should find every test that scans rendered text and extend the masking there, rather than dropping every point whose quote says "sell".
   - Mask by the character spans the code verified against the filing, never by quotation marks, or the model could slip advice words into a fake "quote". The new mask must be added where `tests/test_advice_ban_scope.py` (:138-200) checks the argument of every rendered-text `advice_terms_in` call, beside `without_data_names`; `tests/test_page_shell.py:118` scans the whole page.
   - Fixed page text must pass too: write "It is not investment advice", never "not a recommendation" ("recommendation" is on the list). `generate_dashboard` drops any card that still fails rather than raising.
   - **Not** in `check_published_claims.PRESENTATION`. That list is layout-only (scripts/check_published_claims.py:250-263), and `tests/test_published_claims_gate.py:536-544` forbids advice or claim checks there. Instead the generator checks its own output and drops anything that fails, so the gate only ever sees clean text. **No second-opinion failure may ever fail the data run.**
4. **Registered claims.** Sentences the page computes, like "moved up 3 places", need `claims.py` entries and behaviour tests. Model prose is shown as quoted AI text, never as the engine's statement.
5. **No provider or model id in page HTML** (`tests/test_ai_chat_removed.py:125-150`). The disclosure "Written by an AI language model; it can be wrong" passes that test. Keep model ids in the log only.
6. **Tests may not touch the network or the clock, or assert what a model wrote on a given night** (settled row `premise->red`, around CLAUDE.md:739). All model calls go through a client interface with a `FakeClient`.
7. **Count slow-changing signals by vintage** (`plan/context-layer.md`, "Things not to do"). The vintage is the hash of the filing inputs.
8. **Model calls go through Claude Code on the owner's PC, not an API key** (the owner, 2026-12-16: "I don't want to use an api key. I can just set it up similar to the screener"). The client shells out to `claude --print --output-format json` the way `scripts/nightly-screener.ps1:721` and the headless probe in `scripts/finish-setup.ps1:195` do. There is no key to store.
   - Run every call from a working folder **outside the repo** (for example under `%LOCALAPPDATA%`), so the repo's CLAUDE.md isn't loaded into the reader's context and the reader can't touch the repo.
   - Turn every tool off for these calls and allow one turn only (check the current flag names with `claude --help`; the reader only reads the evidence it is given on stdin and answers).
   - Use the model flag with the full model id where the CLI accepts it, and log the model the JSON output reports.
9. **The payload must never trip the size check.** `$OutputChecks` refuses to publish any listed file under its size floor (scripts/data-run.ps1:451-464). Give `dashboard_second_opinion.js` a small floor (for example 200 bytes) and always write a valid placeholder payload ("No second opinion tonight") when there is nothing to show.
10. **Commit the .gitignore line first.** The 02:00 run runs `git stash push -u` (scripts/data-run.ps1:262). If `data/second_opinion/` isn't ignored in a commit that lands before the task's first run, the data run stashes the whole folder away. Add a test like the option-quotes one that checks the folder is ignored.
11. **Isolation test that bites.** `tests/test_context_layer.py:699-703` only catches reads in four scoring modules. Add a test that `signals.json` and `table_data` come out byte-identical with and without `latest.json` present.
12. **No provider name in the page.** `tests/test_ai_chat_removed.py:140` bans "anthropic" anywhere in `generate_html()`, so no string the generator emits may name the provider or a model.
13. **Inject the clock.** The 36-hour freshness check takes "now" as an argument, so tests never read the clock (CLAUDE.md around 739).
14. **Tests never call the `claude` CLI.** The real `ClaudeCodeClient` sits behind the `LLMClient` interface; tests use `FakeClient` only.
15. **Prove scores came before outcomes.** The evaluation scores sit in a gitignored folder, which proves nothing about timing. Each night the 02:00 run writes the SHA-256 of every new score file into the tracked context log, so the commit history timestamps them.
16. **Share the plan's usage politely.** Copy the screener's usage-limit marker: stand down if `logs/.usage-limited` is under 24 hours old, and write that marker if a call fails with a usage limit (`scripts/nightly-screener.ps1:314-331`, `:749-753`). The 06:00 session keeps first call on the quota.

## 3. What the research says, and how each finding shaped the design

### 3.1 The honest evidence on LLM stock picking

- **The edge is small, it is decaying, and it is weakest in large caps.** Lopez-Lira & Tang (arXiv 2304.07619, v6 2025): a large OpenAI model's news scores earned a high Sharpe before costs, but mostly in small stocks and on bad news, falling from 6.5 (late 2021) to about 1.2 (2024), and unprofitable at about 20 bps of trading costs. Tetlock, Saar-Tsechansky & Macskassy (JF 2008, S&P 500): news tone predicts next-day returns but costs of 8-10 bps erase it.
  - **Design consequence:** don't use the LLM as a news-tone engine. Use it to read filings and catch problems.
- **The best live evidence is modest but real.** Fatouros & Metaxas, "Signal or Noise in Multi-Agent LLM-based Stock Recommendations?" (arXiv 2604.17327, Apr 2026): MarketSenseAI's four agents (news, fundamentals, price dynamics, macro) plus a synthesis agent, generated live each month after the models' cutoffs. On 467 S&P 500 stocks, Sep 2024 to Mar 2026, strong-buy names returned +2.18% a month vs +1.15% for the equal-weight universe (p = 0.003 vs random portfolios; gross of costs). On the S&P 100 the result was not significant (p about 0.17). The authors call it a modest signal best used as a **universe filter** upstream of portfolio construction.
  - Anic, Barbon, Seiz & Zarattini (arXiv 2510.26228): ChatGPT news scores used to adjust a long-only S&P 500 momentum portfolio raised out-of-sample Sharpe from 0.79 to 1.06 after costs; alpha about 3.3% a year, significant only at the 10% level.
  - **Design consequence:** an LLM layer as an overlay on a quant list is the setup with the best evidence, and the effect to expect is small. Cap its influence.
- **Backtests of LLM strategies are contaminated.** Models remember prices and events from before their cutoff, and telling them to "ignore" later data doesn't work (Lopez-Lira, Tang & Zhu "The Memorization Problem", arXiv 2504.14765; Sarkar & Vafa, NBER; Gao, Jiang & Yan arXiv 2512.23847; Engelberg et al. arXiv 2612.05165, bias larger for large firms and longer horizons). FINSABER (arXiv 2505.07078) reran FinMem, FinAgent and FinCon over 20 years and 100+ symbols and their advantages "deteriorate significantly". "The Alpha Illusion" (arXiv 2605.16895) finds 35 of 40 surveyed system-by-cost cases never modelled costs.
  - **Design consequence:** no historical backtest of this layer. Evaluate it forward only, from the first close after each night's publish.
- **LLMs make up facts and numbers when they work from memory.** FinanceBench (arXiv 2311.11944): a large OpenAI model with retrieval got 81% of filing questions wrong or refused. Li, Shen, Tu & Zhou (arXiv 2412.01069): the same model family's EPS direction calls were right about 48% of the time vs analysts' 71%, and its stated confidence was poorly calibrated.
  - **Design consequence:** code computes every number; the model only reads documents we hand it and must quote them; its stated confidence is not trusted.
- **Known biases.** Models favour large caps, tech, contrarian calls and buying, and rarely change their minds (Lee et al. "Your AI, Not Your View", arXiv 2507.20957). They copy analyst ratings put in front of them, even fake ones about 30% of the time (arXiv 2605.09106). Knowing the company's name distracts them (Glasserman & Lin, arXiv 2309.17322). Telling a model the stock is a top pick invites agreement (sycophancy, Sharma et al. arXiv 2310.13548).
  - **Design consequence:** analysts never see the quant rank, the composite, analyst ratings or price targets. Monitor the adjustments for size, sector and momentum tilt.
- **Two withdrawn papers.** Kim, Muhn & Nikolaev's "Financial Statement Analysis with LLMs" and "Bloated Disclosures" were withdrawn by their authors. Don't cite them.

### 3.2 What the agent-debate projects actually do

| Project | Agents and flow | Evidence quality | What we borrow |
|---|---|---|---|
| TradingAgents (github.com/TauricResearch/TradingAgents, arXiv 2412.20138) | 4 analysts -> bull vs bear researchers -> trader -> risk team -> manager; cheap "quick" vs strong "deep" model tiers | 3 mega-caps, 3 months; authors call their own Sharpe 5.6-8.2 implausible | bull/bear step, two model tiers, decision log scored later |
| virattt/ai-hedge-fund | 13 investor personas + valuation/fundamental/sentiment agents -> risk and portfolio managers | no honest out-of-sample record | little; persona prompts proved unreliable elsewhere |
| FinRobot (AI4Finance) | orchestrator, data/analysis/modelling agents, bull/bear with judge | no performance figures | **"code computes, the model reasons"**, every number tagged with its source |
| MarketSenseAI 2.0 (arXiv 2502.00415, live 2604.17327) | news, fundamentals, dynamics, macro -> synthesis | live, post-cutoff, S&P 500: modest and significant | specialist lenses, running news narrative, "use as a filter" |
| BlackRock AlphaAgents (arXiv 2508.11152) | fundamental, sentiment, valuation agents debate to consensus | 15 tech stocks, 4 months | risk-profile prompting found unreliable |
| FinCon (arXiv 2407.06567), FinMem, FinAgent | manager-analyst hierarchy, layered memory | test windows inside training data | memory decay windows by document type |
| Anthropic financial-services plugins (github.com/anthropics/financial-services) | earnings reviewer, thesis tracker, catalyst skills; human approves every output | workflow tools, no backtests | prompts for earnings review and thesis tracking can be adapted as lens briefs |
| thesis-cli, ai-trading-claude (Claude community) | gated pipeline, bull -> bear -> rebuttal -> judge; 5 parallel agents -> 0-100 score | no backtests | early "fail" gate; never let a 0-100 score stand alone |
| LLM listwise tournaments (ICLR 2026 workshop, Yuksel et al.) | LLM ranks small shuffled subsets, Plackett-Luce turns them into scores | claims post-cutoff test; paper not fully readable | a ranking experiment for phase 5 |

Common weaknesses across all of them: test windows inside the model's training data, tiny cherry-picked samples, no trading costs, number errors, run-to-run noise and unmeasured cost.

### 3.3 Does agents arguing help?

- General-task evidence: debate rarely beats simply sampling the same model several times and taking a vote or median, and extra rounds can make it worse because wrong agents talk right ones out of correct answers (Zhang et al. arXiv 2502.08788; "Debate or Vote" arXiv 2508.17536; "Should we be going MAD?" (2023) arXiv 2311.17371; "Talk Isn't Always Cheap" arXiv 2509.05396).
- What does help: distinct roles (ChatEval), mixing different models (Zhang et al. found heterogeneous debate improved every framework), a strong judge, and stopping early.
- Against fake news, open-ended debate between peers did not help (74% attack success), while a hierarchical pipeline (independent analysts, one judge) cut it to 9% (Wang & Saxena, arXiv 2610.26438).
- **2026 finance-specific evidence points the same way.**
  - Huang et al. (arXiv 2609.29701), 35 quarterly scenarios: debate (Sharpe 1.01) did worse than simply averaging the role agents (1.07). A 4-agent, 5-round debate lost money as the agents drifted toward agreement. A step that kept their disagreement added +0.14 Sharpe.
  - Hou et al. (arXiv 2612.01126): a single analyst reading prices beat a full TradingAgents-style team for 6 of 8 models, and 20-day momentum beat all 11 LLM setups. That test ran inside the models' training data.
  - Shi & Hollifield (arXiv 2511.13614): how good the conversation looked did not predict returns (r = 0.04).
  - Agent Market Arena (arXiv 2510.11695): the framework mattered far more than the model.
- **Design consequence (version 3):** one blind round, no rebuttals. The owner chose the debate to set the order (Dec 17), so the judge's scores drive it. A **plain setup with no debate** (the three lens cards read by one Sonnet judge) is logged beside it on the same names and in Test 1, so the record shows whether the debate earns its extra usage. Section 3.9 has the version 3 research on running and judging it.
- **The flow:** independent lenses, then a bull advocate and a bear advocate written in parallel, then one judge. No rebuttal loops. The judge reads the cases as Case A and Case B, twice with the order swapped, and a 2-point disagreement marks a dimension as contested.

### 3.4 Which text actually carries information about large caps

From the filings literature, the inputs that hold up best are **rare, severe events**, not continuous tone:

| Input | Evidence | Role |
|---|---|---|
| 8-K Item 4.02 non-reliance (restatement) | Palmrose, Richardson & Scholz (JAE 2004): large negative reactions, worse for fraud | hard red flag |
| NT 10-K / NT 10-Q late filings | Bartov & Konchitchki (Accounting Horizons 2017): about -2% over 5 days, over -4% if the extension is missed, drifting for months | hard red flag |
| SEC comment letters (CORRESP/UPLOAD) on revenue recognition | Dechow, Lawrence & Ryans (TAR): -1% to -5% drift over 50 days; abnormal insider selling before | flag for the filings lens |
| Activist short-seller reports | Appel, Bulka & Fos: about -4% over 20 days, below -12% by day 100 | flag, needs 2 sources or a filing |
| Opportunistic insider purchases | Cohen, Malloy & Pomorski (JF 2012): about 82 bps a month value-weighted; routine trades about zero | already shown; compute "opportunistic" in code |
| Risk-factor and legal-proceedings changes vs last 10-K | Cohen, Malloy & Nguyen "Lazy Prices" (JF 2020): risk-factor changes most informative; a non-peer-reviewed S&P 100 replication finds no effect 2009-2026 | feed the *added and removed paragraphs* to the LLM, not a similarity score |
| Earnings release (8-K Ex-99.1): guidance change, non-GAAP gap, recurring "one-time" items | Doyle, Lundholm & Soliman (RAS 2003) on exclusions; Jha et al. (NBER w32161) narrow LLM questions beat "overall sentiment" | filings lens |
| CFO/CEO deception cues on calls | Larcker & Zakolyukina (JAR 2012): -4% to -11% annual alpha | not available: transcripts aren't on EDGAR and licensed ones can't be shown publicly |
| News tone | dies after costs in large caps | use news for **event detection only** |

**Design consequence:** the LLM is mainly a careful reader of filings and a red-flag detector. Most of the value may come from catching the rare bad event in a top-25 name, not from re-ordering good names.

### 3.5 Risks we have to guard against

- **Fabricated or recycled news flips LLM judgments.** A 30-word fake CEO-arrest story flipped decisions on all 15 stocks tested; information injection succeeded 62% of the time vs 14% for classic prompt injection (Wang & Saxena, arXiv 2610.26438). One fake article reversed 82% of forecasts (Zhang & Stadie, arXiv 2611.15102). About 21% of live articles repackaged old disclosures as new (arXiv 2607.20645). Tetlock (RFS 2011): prices react to stale news and then reverse.
- **Prompt injection** in article text (Greshake et al. arXiv 2302.12173; OWASP LLM01:2025). With no tools, the worst case is a skewed score or rationale, but that is still a wrong number on the page.
- **Run-to-run noise.** Even "deterministic" settings vary by up to 15% in accuracy (Atil et al. arXiv 2408.04667). On current Claude models, temperature can't be set at all, so stability has to come from sampling several times and taking the median.

### 3.6 What the critical review changed

A separate reviewer read the first draft against the repo. These changes came from it, and each is now in the plan:
- **Nightly-run clash.** The 02:00 run stashes any modified tracked file before it pulls (data-run.ps1 around 245-262), so a tracked file written earlier would never be published. The job now follows the Option Quotes pattern: gitignored output, no git commands, no repo lock (register-tasks.ps1:133; .gitignore:31-34).
- **Cost.** The first estimate was 4-5 times too low, because it left out thinking tokens and assumed perfect caching. Rereading every name every night would have cost about $235-295 a month at API prices. A full read now runs only when a name's filings or events change.
- **Overlap with the quant factors.** About 65% of the draft rubric re-scored factors the engine already uses: accruals, Beneish, Piotroski, net debt/EBITDA, valuation, revisions and CMA (config.yaml:43-77, 132). Those dimensions are cut.
- **Sector anchors.** Absolute anchors misread insurers, utilities and REITs. The 2026-12-16 top 25 had seven of them, and the engine is sector-neutral (config.yaml:254-255). Anchors are now sector-relative.
- **Fixed-place nudges.** A fixed ±5 places is noise at the bottom of the 25 and a big override at the top, where gaps between names are large. The nudge is now in composite points, capped at 5 places.
- **Flag rules.** Item 4.01 is usually routine auditor rotation, Item 3.01 can be a voluntary exchange move, and comment letters are routine and released months late. These are now info only.
- **News text.** GDELT returns headlines and links, not article text, so news is used for headlines only.
- **Trust labels.** Tier labels and confidence shading read as a rating and imply a calibration the system doesn't have. Both are removed.
- **Time to a verdict.** A returns verdict at 25 names takes far longer than the draft said (section 7).

### 3.7 Live benchmarks and look-ahead bias (third round)

**Live and after-cutoff tests found since version 1:**
- **Crisóstomo & Mykhalyuk 2026, CNMV** (arXiv 2603.19944). A live 10-month test on the IBEX-35, long the top 5 and short the bottom 5, no costs:
  - plain prompts: +0.35% a month, not significant;
  - a fixed 6-driver rubric: +2.24% a month;
  - a reviewed chain of reasoning: +3.04% a month.
  - Adding filings helped most platforms. This is the strongest support for a fixed rubric.
- **StockBench** (arXiv 2510.02209), 20 large DJIA stocks, Mar-Jun 2025: the best models made +1.9% to +2.5% vs +0.4% for buy-and-hold. No costs were modelled.
- **LiveTradeBench** (arXiv 2511.03628), 50 days live: model leaderboard scores didn't predict trading results (correlation about 0.05).
- **AI-Trader** (arXiv 2512.10971) and **DeepFund** (arXiv 2505.11065): short live windows with mixed results. In DeepFund only 1 of 9 models made money in its first month.
- **Chen & Pu 2026** (arXiv 2601.11958): LLM daily scores on the Russell 1000. The top 20 showed alpha, the **bottom 20 showed none**.
- **Chen, Tang, Zhou & Zhu** (arXiv 2502.10008): good news is absorbed slowly, while bad news is priced at once and predicts nothing.
- **Lehner & Lopez-Lira 2026** (arXiv 2604.21433): outlook scores from frozen model snapshots predicted analyst revisions and 1-month returns, more strongly for heavily covered firms.
- **Red-flag reading is weak.**
  - AuditFraudBench (arXiv 2606.08345): F1 of 0.39 or lower for every model at spotting misleading MD&A in SEC enforcement cases.
  - Efe et al. (arXiv 2611.01123): call text added nothing over public data for predicting restatements.
- **Design consequences:**
  - Use a fixed rubric.
  - Only hard filing facts can put a name in the Flagged group; a soft AI concern can only nudge.
  - Don't read much into the order of the names nudged down.

**Look-ahead bias, and a clean test you can run now:**
- **Masking company names doesn't work on filings.** Models still identified the firm in 85-100% of masked earnings calls for big tech (arXiv 2504.14765), and 61-70% in Sarkar & Vafa (NBER). Assume Claude recognizes any S&P 500 10-K.
- **Memorization checks only give a lower bound**, and the token-probability tests (arXiv 2512.23847) need data the Claude API doesn't provide.
- **The accepted fix is to test only after the model's training cutoff** (Levy & Merchant, arXiv 2612.03106; survey by Wu & Yang, arXiv 2612.13003).
  - Anthropic's models page lists the training data cutoff for the current Haiku, Sonnet and Opus models as **June 2026** (https://platform.claude.com/docs/en/models/overview).
  - That leaves July to mid-December 2026 clean: the Q2 10-Qs (late July-August) and Q3 10-Qs (October-November) for about 500 companies, roughly 1,000 filings.
- **Point-in-time models** (PIT-4B, ChronoGPT, DatedGPT) are credible but about 100 times smaller than Claude. They could only show whether this kind of signal worked historically. They are optional and not in the main plan.
- **Point-in-time rules:**
  - Time each filing by its EDGAR acceptance time (`acceptanceDateTime` in the submissions JSON; check the field name live).
  - Enter at the first regular-session close after acceptance.
  - Use the filing as first filed, not later amendments.
  - Use S&P 500 membership as of each decision date.
  - Build every input as of the decision time: only documents accepted before it, XBRL facts filtered by their `filed` date (later restatements leak otherwise), engine facts and the quant composite as published on that date.


### 3.8 What the second review changed

A second reviewer, starting fresh, read version 2 against the repo. These changes came from it:
- **Point-in-time inputs for the history test.** A pack built today would pick up the latest 8-K, earnings release and Form 4s, and later restated XBRL facts. Every input is now built as of the decision time (section 7).
- **Timing and power.** "About a week" was wrong: 21-day returns for late-November filings complete around Dec 21, and 63-day returns for Q3 filings in February 2027. The test also has low power for a modest effect, and the plan now says so.
- **A pass bar that means something.** "Not negative" would pass a useless signal about half the time. The bar is now a positive estimate whose interval rules out clear harm.
- **Test what's shown.** The test used a cheaper setup than the page. Version 2 made the plain setup order the page; version 3 follows the owner's choice of the debate and tests the debate directly on a sample of 300 (section 7).
- **Controls.** Earnings surprise, the announcement-window return, size, momentum and the engine's category scores, so Q doesn't get credit for post-earnings drift. Cohort-based standard errors, and an IC inside the top quintile.
- **Two repo gates.** PRESENTATION is layout-only and its own test forbids claim checks there, so the generator checks its own output instead. `$OutputChecks` would refuse a small placeholder, so the payload gets a small floor.
- **Other repo details.** Commit the .gitignore line first; a byte-identical isolation test; no provider name in the page; injected clock; a 3-hour task limit; nightly score hashes in a tracked log.
- **Usage.** Form 4s and routine 8-Ks no longer change the vintage; with them, reads would have been about 100-150 a month.
- **Contradictions fixed.** Unevidenced dimensions are left out of Q (not scored 0); the 4.01 flag is code-only and info-level; every flag has a lookback window; the phases are in build order.
- **Overtrust.** The page says what an empty Flagged group covers and that a quote shows only that the text exists. The CNMV result is described with its setup (long-short, Spanish large caps, before costs).

### 3.9 Version 3 research: running and judging the debate, herding, quotes, live records, screens and Claude Code

Five research agents worked in parallel on what version 2 left thin. Sources are in section 11, under "Version 3 research round".

**How to run and judge the debate**
- Khan et al. (ICML 2024, arXiv 2402.06782) is the strongest evidence for this design. Two opposed advocates, short speeches, and a tool that marked each quote verified or unverified raised an LLM judge's accuracy from 48% to 76%. It worked because the judge couldn't read the source itself. Kenton et al. (arXiv 2407.04622) found the same: debate beat a single advocate, and beat answering directly only when the judge lacked the source. So the judge gets the verified points with their quotes and speakers, plus the code-computed flags and engine facts, not the evidence pack itself.
- Later rounds hurt. Yao et al. (arXiv 2509.23055) measured disagreement collapsing in 82-86% of same-model debates, rising after round 1. Wynn et al. (arXiv 2509.05396) found agents switched from right to wrong answers more often than the reverse, and that telling them correctness is rewarded didn't stop it. Bertalanič & Fortuna (arXiv 2605.00914) found agents conformed up to 85.5% of the time. Huang et al. (arXiv 2609.29701) found reasoning quality peaked in round 1 in a trading debate. **Decision:** both cases are written blind and in parallel, with no rebuttal. A rebuttal round is a Phase 5 experiment at most.
- Debate gains are mostly voting gains ("Debate or Vote", arXiv 2508.17536; "Stop Overvaluing MAD", arXiv 2502.08788). **Decision:** the judge's two order-swapped runs are averaged, and the plain setup is logged as the baseline.
- Judges favour one position (arXiv 2406.07791), longer answers (Dubois et al., arXiv 2404.04475), their own model's text (Panickssery et al., arXiv 2404.13076) and known identities (Choi et al., arXiv 2510.07517, where anonymizing cut conformity sharply). **Decisions:** the cases are labelled "Case A" and "Case B" with the order randomized and then swapped; each side gets the same cap (5 points, about 200 words); the judge is told that more or longer points don't count; the judge is a different tier (Opus) from the advocates (Sonnet).
- Score each dimension on its own with anchored definitions, require the judge to name the point that decided each score, and allow "cannot assess" (Autorubric, arXiv 2603.00077). LLM judges are weakest at checking evidence (REFLECT, arXiv 2605.19196), so quote checks stay in code.
- Steelmanning and pre-mortem prompts are common practice but untested in controlled studies. The pre-mortem stays as info only; judge any other prompt idea by the logs.

**Herding and the crowd's view**
- In "Fin-Bias" (arXiv 2605.09106), models agreed with the analyst's rating 87-91% of the time with the rating removed, 95% with it present, and adopted a randomly faked rating about 30% of the time. The pack already excludes ratings and targets (section 4.2, item 7); version 3 adds a planted fake-rating test (guardrail 19).
- Monitors go in the nightly log (guardrail 18): how often the bear concedes, how closely Q follows the quant composite, judge score against the length gap, and how often the two judge runs disagree.

**Quotes that exist but don't support the point**
- Zhang et al. (ML4H 2026, arXiv 2609.15964): most models quoted verbatim over 90% of the time (a Haiku model at 69%), but only 34-79% of claims were fully supported. The main failure was "unsupported additions", not invented quotes. ALCE (arXiv 2305.14627) found the same gap earlier.
- Hagar et al. (arXiv 2509.25498): a common error is a speaker's opinion restated as fact. Each quote now carries who is speaking.
- **Decisions:** a two-step gate (word-for-word match in code, then a Haiku support check that answers yes, partly or no per point), a speaker field, and a measured quote-match rate per stage in the first week. If the Haiku lenses' match rate is poor, move the lenses to Sonnet. MiniCheck (arXiv 2404.10774), a small local model, is a later option for the support check that uses no plan usage.
- Anthropic's API Citations feature returns guaranteed quote pointers, but it isn't available through the Claude Code CLI and needs an API key, so the Python checker stays.

**Live and post-cutoff track records**
- Intelligent Livermore ETF (LIVR, renamed Intelligent Alpha Atlas, ticker GPT) says in its annual report that it uses large language models with human oversight. From Sep 17, 2024 to Jun 30, 2025 it returned +7.52%, against +11.26% for the S&P 500, with a 0.69% fee. Later returns weren't found in a fund document.
- AIEQ (IBM Watson, not an LLM, since 2017) has roughly half the S&P 500's return since inception (247 Wall St, Aug 2026).
- Alpha Arena Season 1.5, about two weeks of US stocks in late 2025: 6 of 32 model-by-mode results were profitable, with no index comparison. Season 1 (leveraged crypto) had most models losing heavily.
- Post-cutoff tests: "The Only Edge Was Memorized in Training" (arXiv 2611.22177, Nov 2026 preprint, 56 large US stocks, with costs) found no agent beat buying them all or a plain logistic regression on events after every model's cutoff. Look-Ahead-Bench (arXiv 2601.13770) saw a model's alpha fall from +20.7% inside its training window to -1.0% outside it. Gao, Jiang & Yan (arXiv 2512.23847) found the memorization effect vanished after the cutoff.
- What survives: Caner, Capponi et al. (arXiv 2603.23300) used vintage GPT models after their cutoffs as a screen over a quant S&P 500 strategy, with costs, and lifted the best Sharpe ratio from 1.01 to 1.09, mostly where the quant baseline was weak. Chen, Kelly & Xiu (arXiv 2612.17923) found news-embedding signals survive the cutoff but fade within 1-2 days in large firms.
- **Decision:** keep the 5-place cap and D fixed, show "too early to judge", and treat Test 1 as a check against clear harm.

**Screen design** (detail in section 4.7)
- Seeking Alpha puts its Quant rating, its authors and Wall Street side by side, each labelled with its source. Morningstar marks algorithm-made ratings with a "Q" so they're never confused with analyst ratings, and its reports use "Bulls Say / Bears Say" with three short points each. Bloomberg's AI earnings summaries link each point to its spot in the transcript. Simply Wall St shows named dimensions separately.
- Research on explanations (Bansal et al., arXiv 2006.14779) found they raise acceptance of AI suggestions, wrong ones included. Showing uncertainty calibrated trust better than explaining each prediction (Zhang, Liao & Bellamy, arXiv 2001.02114). So the cap stays, there's no single "AI score", the bear case shows with the bull case, and contested points are marked.
- FINRA's Notice 24-09 says its communications rule applies to text written by AI tools. It doesn't bind a public site run by someone who isn't a FINRA member, but "fair and balanced" is a useful standard, and the SEC's 2024 "AI washing" cases are a reason to describe exactly what the AI did.

**Claude Code headless details** (from code.claude.com, read 2026-12-17; confirm each flag with `claude --help` on the PC)
- `--json-schema` returns the answer in `structured_output`; the docs say to check the field is present. `--tools ""` turns off built-in tools but not connector (MCP) tools, so add `--disallowedTools "mcp__*"`. `--system-prompt-file` replaces Claude Code's default prompt. `--no-session-persistence` saves nothing to disk.
- CLAUDE.md files in folders above the working folder, and the user's own, load even outside a repo. `CLAUDE_CODE_DISABLE_CLAUDE_MDS=1` keeps them out. A project's `.claude/settings.json` hooks and `.mcp.json` servers load too, so run from an empty folder.
- `--bare` would skip all of that in one flag, but it doesn't use the subscription login; it needs an API key. So it's out.
- Caching is automatic. On a subscription, `-p` calls get a one-hour cache scoped to the machine and folder, and each model keeps its own. Put the evidence pack first and the role instructions last, and run every call from the same folder.
- **Two runner habits not to copy.** `Get-SessionOutcome` in `scripts/nightly-screener.ps1` (:217) treats `num_turns <= 1` as a session that never started, but every call here is a one-turn call. The usage-limit match `'429|rate.?limit|usage limit'` (:751, :805) may miss the documented messages, which read "You've hit your session limit" and "You've hit your weekly limit". The new client should match those too, and use `is_error`, `subtype` and `api_error_status` from the JSON. The screener's own runner may have the same gap, which is worth a separate look.
- Usage limits are rolling session and weekly allowances shared across models, and the docs warn that "a single burst of heavy activity, such as a large workflow fanout, can exhaust the weekly allowance". That's another reason Test 1 is spread over weeks at about 50 filings a night.
- The Python `claude-agent-sdk` wraps the same CLI and maps the same options. Its docs don't plainly say it runs on a Max login, so test that before choosing it over plain subprocess calls.

### 3.10 What the fresh review of version 3 changed

A fresh reviewer read version 3 against version 2 and the repo:
- **Contested really means out.** Q and a now leave contested dimensions out, so a 2-point split between the judge's two reads can't move the order (4.5).
- **The debate gets its own forward record.** A random fifth of the evaluation track's reads also get the debate, so the debate-vs-plain decision has data across the index (4.1, section 7).
- **The judge reads verified points, not the pack,** which matches the Khan et al. finding that debate helps when the judge doesn't read the source.
- **The same quote gate on both setups,** with "partly" defined, so the comparison is fair.
- **The first week stays off the public site,** as a local preview; a flag wouldn't keep a published file private.
- **Honest timing and load.** Test 1 starts after the first week and runs Sunday to Thursday, so its read-out comes in late January, at about 340 calls a night.
- **A hide rule that can fire,** judged on the debate's own result.
- **Repo details.** The quote mask uses verified spans and joins `tests/test_advice_ban_scope.py`; on the phone the chip replaces the composite; the new section needs an id `goToModal` can open.

## 4. The design

### 4.1 Where and when it runs

- **New scheduled task "Screener Second Opinion"**, registered in `scripts/register-tasks.ps1`. It runs Sunday to Thursday evenings at a time that doesn't overlap the code sessions (check the existing slots; about 21:00-22:00 CT is the intent).
  - Copy the "Screener Option Quotes" pattern exactly: it touches no tracked file, runs no git command and takes no repo lock (scripts/register-tasks.ps1:133). Give it a time limit of 3 hours, not that task's 30 minutes (scripts/register-tasks.ps1:136). Its description should say it uses Claude quota, unlike the data run.
  - It reads the top 30 of the last published run, so a 5-name buffer covers overnight churn.
- **Output goes to gitignored `data/second_opinion/`**, added to .gitignore beside `data/options/`.
  - `runs/<run_id>/`: every raw request and response, the evidence packs, usage and cost.
  - `latest.json`: written atomically (temp file, then rename) and only when the run completes, with `status: complete`, `run_id`, `finished_at`, and per name the vintage, scores, flags, quotes and summary.
  - `vintages/<ticker>/<vintage>.json`: frozen output per filing vintage, so unchanged filings show the same text every day.
- **The 02:00 data run (schedule unchanged).** `generate_dashboard` reads `latest.json` only if it is complete and less than 36 hours old. It joins the file to tonight's quant top 25, computes the second order in Python (4.5), writes the tracked log row into `data/context_log/` (or a sibling log), and publishes the payload.
  - Ship the payload as its own lazily loaded file, `dashboard_second_opinion.js`, so a fault there can't touch the main payloads. Add it to `$DataArtifacts` in both runners, `$OutputChecks` (data-run.ps1:451-456, `test_payload_parse_gate`), `rehearse_publish` and the shard fold. Also add the new tracked log to `Undo-RunArtifacts`' clean list (data-run.ps1:96-99).
  - If anything goes wrong, write the valid placeholder payload that says "No second opinion tonight" (rule 9 in section 2).
- **Evaluation track (same task, separate output).** Score every S&P 500 member each time it files a 10-K or 10-Q, about 2,000 reads a year.
  - It uses a cheaper setup: the same evidence pack, the three Haiku lenses and one Sonnet judge, with no debate. A random fifth of these reads also get the debate setup, so the debate builds a forward record across the whole index, not only on the top 25.
  - It is never shown on the page. It writes to `data/second_opinion/eval/` and exists only so the evaluation has enough companies (section 7).
- **New names.** A name newly in tonight's top 25 without a read shows "Not read yet", keeps its quant place, and is read the next evening.
- **Model calls** go through `claude --print` one at a time, or two at once at most, in this order: the news screen, top-25 reads, then the evaluation track, then any Test 1 backlog. A nightly cap (number of calls and tokens, set from the first week) stops the rest, which waits for the next night. A call that fails with a usage limit writes the marker and ends the run. Log the model each call reports, so a silent model change is visible.
- **Output format.** Each call passes `--json-schema`, so the answer comes back in `structured_output`. Python still checks the field is there, validates it against a Pydantic model and retries once with the error; a second failure logs the name as "not read tonight".

### 4.2 Evidence pack per name (built by code, no model)

Module `second_opinion_data.py`. It uses only sources that may be shown publicly.

1. **SEC EDGAR submissions JSON** (`data.sec.gov/submissions/CIK##########.json`). Follow fair access: at most 10 requests per second, and reuse the `SEC_USER_AGENT` header.
   - The `items` field in `filings.recent` is a comma-separated string, so split it on ",".
   - Read 8-K items from the last 24 months.
   - Form types to watch: `NT 10-K` and `NT 10-Q` (with `/A` variants), and `CORRESP`/`UPLOAD` for comment letters.
   - The latest 8-K with Item 2.02, plus its Exhibit 99.1 earnings release and the prior quarter's.
2. **10-K sections.** Item 1 (business, summary only), Item 1A (risk factors), Item 3 (legal proceedings) and Item 9A (controls). Also the latest 10-Q Part II Item 1A.
   - Use **edgartools** (MIT license, active): `tenk.risk_factors` and 8-K `press_releases`. Check how it handles Item 3 and 9A. Keep a BeautifulSoup heading fallback.
   - Diff Item 1A and Item 3 against the prior 10-K paragraph by paragraph, and pass only added, removed or substantially changed paragraphs.
3. **Hard flags computed in code** (4.6).
4. **Insider activity** from the existing `insider_activity.py`, plus a new routine-or-opportunistic flag following Cohen, Malloy & Pomorski: an insider who traded in the same month in prior years is routine. Pass only opportunistic open-market purchases.
5. **Engine facts for context only.** Key ratios from the engine's own data, labelled "engine fact, not scored here". The rubric doesn't score them; they keep the model from inventing numbers.
6. **News headlines from GDELT DOC 2.0** (`api.gdeltproject.org/api/v2/doc/doc`).
   - Request settings: `mode=artlist`, `format=json`, the company name in quotes, `sourcelang:english`, and a `domainis:` allowlist of major wires and financial outlets.
   - The window is the rolling 3 months the API supports. Requests are serial, at least 6 seconds apart (GDELT asks for one every 5 seconds), with backoff.
   - Guard against errors that return plain text with HTTP 200. Companies with common-word names need context terms.
   - The API returns titles, links and dates only, so no article text is fetched or shown. Drop headlines about analyst ratings or price targets (they leak analyst opinion), and de-duplicate by title similarity.
   - The page must credit and link https://www.gdeltproject.org/ (GDELT's terms).
6b. **Other news, optional.**
   - The SEC press release RSS feed (https://www.sec.gov/news/pressreleases.rss) for enforcement news.
   - Optionally StockNewsAPI (Basic $19.99 or Premium $49.99 a month) for cleaner ticker-tagged headlines. Its FAQ allows showing its links as long as you follow the linked source's terms; its terms ask for text-only links that open in a new window (https://stocknewsapi.com/pricing). Check the terms before buying.
   - Massive/Polygon, Alpha Vantage, Finnhub, FMP, Tiingo, EODHD and Marketaux don't allow public display at hobby prices, or their terms are unclear.
7. **Never in the pack:** the quant rank, composite or category scores, analyst ratings, price targets, estimates or revisions. Also nothing from Yahoo, Google News, Finnhub or FMP, which have no public display rights.
   - **Analyst revisions can't legally be shown on a public page at this budget**, whether raw or as a derived score. FMP and Massive say outright that derived scores are still covered, and Tiingo's derived-data exception doesn't help because Tiingo sells no estimates.
   - The legal stand-in is the "company guidance change" read from the 8-K earnings release on EDGAR, labelled as company guidance.

**Filing vintage** is a hash of the accession numbers of the material filings only: the 10-K, the 10-Q, and 8-Ks with Items 1.05, 2.02, 2.05, 2.06, 3.01, 4.01, 4.02 or 5.02. Form 4s and routine 8-Ks (Items 7.01, 8.01, 9.01 alone, 5.07 and the like) don't change the vintage. Large caps file those weekly, and counting them would roughly double the reads and the cost. Insider activity still refreshes nightly in the pack's facts, and a name is reread at most once a week unless a hard flag fires. News is screened separately every evening (4.3, stage 0), and only a qualifying news event triggers a reread.

Each document gets a `source_id` such as `8K-2026-11-04-EX99`, a date and its sec.gov URL. A pack is capped at about 40,000 tokens.

### 4.3 Agent flow (one round; Python orchestrates)

Module `second_opinion.py`. It calls Claude Code headless (`claude --print --output-format json`, tools off, one turn, run outside the repo) through an `LLMClient` interface, and validates each answer against a Pydantic model.

| Stage | When | Model | Calls | Output |
|---|---|---|---|---|
| 0. News screen | every evening, every name | the current Haiku model | 1 | per headline: material event? injection or promotional text? repackaged old news? A material event triggers a full read |
| 1. Lenses | full read | the current Haiku model | 3 (filings changes; business and management; events) | a card per lens: findings, each with `evidence_quote` and `source_id` |
| 2. Advocates | full read | the current Sonnet model | 2 (bull, bear), in parallel and blind to each other | at most 5 points of about 200 words a side; each point a claim, a verbatim quote, its `source_id`, who is speaking (company, auditor, regulator, journalist) and what would prove it wrong |
| 2b. Support check | full read, after the code's word-for-word check | the current Haiku model | 1 per side, and 1 over the lens cards | for each verified quote: does it support the point (yes, partly, no)? "No" points are dropped before either judge; "partly" points stay, tagged, and the judge is told they count for less. The same gate runs on the lens points the plain judge reads. In the first week, test a Sonnet checker against Haiku |
| 3. Judge | full read | the current Opus model (take the id from the models overview page) | 2 (the cases labelled Case A and Case B, order randomized, then swapped) | per-dimension scores, each naming the point that decided it or "cannot assess"; flags, data gaps, a pre-mortem, a 60-word summary |
| Plain judge | full read, and the evaluation track | the current Sonnet model | 1 | rubric scores from the three lens cards alone; logged as the comparison, never shown |

**Two setups on every top-25 read.** The **debate setup** (lenses, two advocates, the support check, and the Opus judge run twice) sets the order on the page, as the owner chose on Dec 17. The **plain setup** is the three lens cards read by one Sonnet judge, with no advocates. It costs one extra call, is logged on every read, and is the setup the evaluation track scores across all S&P 500 filers. Test 1 scores both (section 7). The advocates are told to argue their side even when the evidence leans the other way, because agreement-seeking hurt results in arXiv 2609.29701. They never see each other's case, the quant rank or any analyst view, and the judge is told that more or longer points don't count.

**Headless call settings** (code.claude.com CLI reference and headless pages, read 2026-12-17; confirm each with `claude --help` on the PC before relying on it):
- `claude -p --output-format json --json-schema <schema> --model <model> --max-turns <n>`; test whether `--json-schema` needs more than one turn.
- `--tools ""` and `--disallowedTools "mcp__*"` (the first alone leaves connector tools on).
- `--system-prompt-file <file>` to replace Claude Code's default prompt, and `--no-session-persistence`.
- Environment `CLAUDE_CODE_DISABLE_CLAUDE_MDS=1`, and one empty working folder (for example under `%LOCALAPPDATA%`), so no CLAUDE.md, project hooks or `.mcp.json` servers load.
- Not `--bare`: it doesn't use the subscription login.
- The evidence pack on stdin (capped at 10 MB; a pack is about 160 KB), placed first, with the role instructions last, so the cache serves one name's calls to the same model.
- Log `is_error`, `subtype`, `api_error_status`, `usage`, `model_usage` (its keys name the model) and `total_cost_usd` (an estimate; the plan charges no money).

A **full read** happens when a name's filing vintage changes, stage 0 finds a material event, the name is new to the top 30, or the prompt version changes.

Every prompt follows these rules:
- Documents come first, in labelled blocks, and the question comes last.
- Untrusted text is JSON-encoded inside its block. The system prompt says nothing inside a document is an instruction.
- "If the documents don't support a score, give 0 and list the gap."
- No "show your step-by-step reasoning" fields; ask for a short rationale instead.
- Sector notes go into the prompt for Financials (combined ratio, reserves, capital), Utilities (allowed ROE, rate cases, capex plans) and Real Estate (FFO, occupancy, lease terms). The model judges each against its own sector's norms, never against absolute ratio anchors.

### 4.4 Rubric: only what the quant engine can't see

Integer scale from -2 to +2, with written anchors. Each anchor is judged relative to the company's sector peers.

| Dimension | Weight | -2 looks like | +2 looks like |
|---|---|---|---|
| Business durability | 30% | the filing describes losing share, a disrupted core product, or a key customer or contract at risk | durable advantages the filing backs up (scale, network, switching costs, regulation) and a stable or improving position |
| Management and capital allocation | 25% | stated plans for big debt-funded deals or buybacks, heavy dilution, unexplained executive exits | spending and returns sized to cash flow, stable leadership, clear stated priorities |
| What changed in the latest filings | 30% | new serious risk factors or legal proceedings, guidance cut or withdrawn by the company, a growing gap between adjusted and GAAP results | risks removed or resolved, guidance raised by the company, a cleaner adjusted-to-GAAP bridge |
| Events and controversies | 15% | a serious, corroborated event (an investigation, a major recall, a short-seller report backed by a filing) | none, or a corroborated positive event (a major contract or an approval) |

- A news-only event can't push **Events** below -1 without a filing or a second allowlisted outlet.
- "Guidance" here means the company's own statements, not analyst revisions, which the engine already scores.
- **Info only, not scored:** near-term events (earnings date, pending deals), and a pre-mortem: "a year from now this fell 30%; the three likeliest reasons".

### 4.5 Turning scores into the second order (Python only)

1. **Verify.** This runs between the advocates and the judge (stage 2b), so the judge sees verified points only, and again on the judge's own quotes. Drop any point whose `evidence_quote` isn't found (normalized substring match) in the cited document, and any point the support check marks as not supporting its claim. Check any number the model states against XBRL company facts, not Yahoo inputs. A dimension left without verified evidence is left out of Q (step 3), not scored as 0. A verified quote shows the text exists, not that it supports the score, and the page says so.
2. **Score.** The order uses the debate judge's scores (4.3), averaged over its two runs. Agreement weight per dimension: 1 if the two runs agree, 0.5 if they differ by 1, and 0 if they differ by 2 or more, which also marks the dimension "Contested" on the card. This weight only damps the nudge. It is not calibrated and is never shown as a confidence. The plain setup's scores are logged beside them for the comparison and never shown.
3. **Q** = the rubric-weighted mean of the dimensions that have verified evidence and are not contested, from -2 to +2. **a** = the rubric-weighted mean agreement weight (1 or 0.5) of those same dimensions. A contested dimension is out of both, so it can't move the order. With fewer than 3 such dimensions there is no nudge.
4. **Blend in the engine's own units.** second_opinion_score = composite + D × (Q/2) × a.
   - D is fixed at launch as 3 × the median gap between neighbouring composites in ranks 6-25, measured over the last 20 published runs. It is recorded in the pre-registration and never changed without a new one.
   - Because the nudge is in composite points, it can reorder names that are close and can't override large quant gaps near the top.
   - Sort by the score, then apply a bounded-displacement pass so that no name moves more than 5 places from its quant rank. Unit-test that cap, including chains of names jumping over each other.
5. **Flagged group.** Names with a hard flag (4.6) are listed under the ordered list with the reason and the filing link. Nothing is deleted.
6. **Log** quant rank, composite, both setups' Q, a, every dimension, D, the second order, flags, vintage, prompt version and model ids.

### 4.6 Filing flags (free, Phase 1)

| Flag | Source | Level |
|---|---|---|
| Non-reliance on past statements (restatement) | 8-K Item 4.02; `dei:DocumentFinStmtErrorCorrectionFlag` | hard |
| Late-filing notice | NT 10-K / NT 10-Q | hard |
| Going-concern doubt | `us-gaap:SubstantialDoubtAboutGoingConcernWithinOneYear` and auditor report text | hard |
| Material weakness in internal control | Item 9A text and the auditor's ICFR opinion (no XBRL tag exists); code looks for the phrase with a negation check, and a section it can't parse shows "not checked" | hard |
| Auditor change | 8-K Item 4.01; code checks the text for "disagreement" or "reportable event" and shows the sentence | info, marked "read this" when either phrase is present and not negated |
| CFO or CEO departure | 8-K Item 5.02 | info |
| Cybersecurity incident | 8-K Item 1.05 | info |
| Delisting notice | 8-K Item 3.01 | info (often a voluntary exchange move) |
| SEC comment letter thread | CORRESP/UPLOAD, released with a lag | info |

All flags are computed in code, with no model. Each has a lookback window: restatement and late-filing notices 24 months; going concern and material weakness until a later annual filing no longer reports them; info flags 12 months. The page lists what was checked and over what window, so an empty Flagged group reads as "none of these found", not "clean".

These flags go into the existing **"The case against"** block on each stock sheet (claim `drilldown.case_against`, `tests/test_case_against.py`) straight away, before any model work. The hard ones may fire rarely in the top 25, which is fine: they're cheap and they're the evidence-backed part.

### 4.7 The dashboard button and view

Version 3 follows the screen research (section 3.9) and fits the components already on the page.

- **The button.** "Second opinion", beside the Weighting selector in Full Universe Rankings. It loads `dashboard_second_opinion.js` on click. When it's on, reuse the Weighting selector's banner pattern (around `generate_dashboard.py` L3805): "Reordered by a second opinion. Back to published".
- **What it opens to (the owner's choice: show it right away).** On desktop, two columns side by side: "Published order" and "Second-opinion order". The published rank stays in every row, so the engine's order is always the anchor.
- **Moves in words, not arrows.** Show "2 places higher", "1 place lower" or "Same place", with a small "moves capped at 5" note. Don't use ▲▼ or the word "Move": the page already uses them for the change in rank over about 30 days (around `generate_dashboard.py` L2983). Morningstar marks its algorithm-made ratings with a "Q" for the same reason: two kinds of rating must never be confused.
- **The header,** checked against `advice_terms_in()`: "Written by an AI language model from SEC filings and news headlines; it can be wrong. A second look for research. It is not investment advice. An AI read each company's latest 10-K and 10-Q and recent headlines and argued both sides; it saw no prices and no quant scores. Last read: [date, time CT]. Tracked since [date]; too early to judge." Don't write "not a recommendation": "recommendation" is on the banned list (`stock_summary.py:89-95`). No model or provider name anywhere.
- **The Flagged group** sits below the ordered list. Each flagged stock shows the type of flag, the filing and its date with its sec.gov link, and keeps its published rank. A coverage line says what was checked, for example "Checked 24 of 25; 2 flagged; 1 not checked (no 10-Q found)". "Not checked" is never shown as clean.
- **Each name's card,** with the AI label and run date in its heading, not only in the footer:
  - a one-line summary;
  - "Bull case" and "Bear case" with equal space, up to 3 points each (the points the judge cited most), both visible together, never one side behind a tap. Don't reuse the name "The case against", which is the engine's own block;
  - under each point, the verbatim quote in quotation marks, set apart from the AI's words, and a link named by form, date and section ("10-K filed Feb 3, 2026, Item 1A");
  - the four rubric scores as a dot strip from -2 to +2 centred on 0, one row per dimension with a one-line reason, in a neutral colour, never summed into one "AI score";
  - a "Contested" marker on any rubric row where the judge's two reads differed by 2 or more, with one line such as "The two reads differed on the debt maturities"; the list row shows a count such as "1 contested";
  - "Filings read" (each form and filed date), a stale warning when a newer filing exists, and "What it could not check" (the data gaps);
  - the pre-mortem, folded;
  - one line: "A quote shows the text is in the filing. It doesn't prove the point."
- **Its own track record,** separate from the engine's Track record tile and in the same honest wording: forward returns of the second order against the published order from the first night, "too short to judge" until the observation gate is met, and no projection.
- **No tier labels or confidence shading,** such as "supports" or "concerns". Both read as a rating.
- **Credits:** "News headlines: GDELT Project" with a link.
- **On a phone (375px),** one list, not two side by side. Each row keeps rank, ticker and name plus one short chip ("+2" or "Flagged"), which takes the composite's place in this view, since CLAUDE.md (around L654-657) allows no new figure in the compact row without taking one off. On the stock sheet, a folded "Second opinion" section comes after "The case against", with an id that `goToModal` can unfold, so `tests/phone.py` `open_section` (:25-27) can reach it. Each point shows its claim, "Show quote" opens the quote, and the sec.gov link is full width and at least 44px tall. Measure page height before and after, as CLAUDE.md requires.
- **Wording that passes the ban:** Second opinion, Published order, Second-opinion order, places higher, places lower, Bull case, Bear case, Contested, Flagged in filings, Not checked, Filings read, What it could not check.

## 5. Cost and how it's paid

- **It runs on the owner's Max subscription through Claude Code**, like the screener's 06:00, 13:00 and weekend sessions. There is no API key and no per-read bill. The cost is usage against the Max plan's limits, which the screener's own sessions and the owner's own use share.
- **The $100 monthly API credit doesn't apply.** Anthropic's docs page "API credits for subscribers" (https://platform.claude.com/docs/en/about-claude/api-credits-for-subscribers, read 2026-12-17) says Max includes $100 a month of API credit, but that it covers the Claude API, Managed Agents, the Agent SDK and the Console playground, **not Claude Code**. It would only matter if this job ever moved to an API key.
- **The login.** The job depends on Claude Code staying signed in on the PC, as the screener's sessions do. That login expires on Dec 30, 2026.
- **Terms, checked against the current pages (Dec 17, 2026).** This is allowed, with two limits.
  - The rule: Anthropic's Consumer Terms (https://www.anthropic.com/legal/consumer-terms, effective Oct 8, 2025), which the Claude Code legal page says govern "Free, Pro, Max, and Ultra users", list as a prohibited use: "Except when you are accessing our Services via an Anthropic API Key or where we otherwise explicitly permit it, to access the Services through automated or non-human means, whether through a bot, script, or otherwise."
  - The explicit permission: the Claude Code authentication page (https://code.claude.com/docs/en/authentication#generate-a-long-lived-token) says "For CI pipelines, scripts, or other environments where interactive browser login isn't available, generate a one-year OAuth token with `claude setup-token`" and "This token authenticates with your Claude subscription and requires a Pro, Max, Ultra, Team, or Enterprise plan." The headless page (https://code.claude.com/docs/en/headless) documents `claude -p` "for scripts and CI/CD". Scripted use of Anthropic's own Claude Code on your own subscription is therefore permitted, which is how the screener's nightly sessions already run.
  - What the legal page actually restricts (https://code.claude.com/docs/en/legal-and-compliance): "Anthropic does not permit third-party developers to offer Claude.ai login into their own applications, or to route requests through Free, Pro, Max, or Ultra plan credentials on behalf of their users." This job runs the unmodified Claude Code on the owner's own machine, signed in as the owner, and no visitor's action triggers a call, so it isn't that.
  - Limit 1, volume: "Advertised usage limits for Pro, Max, and Ultra plans assume ordinary, individual usage of Claude Code and the Agent SDK." That governs how far the plan's limits stretch, not whether the use is allowed. Keep the nightly cap, log usage from the first night, halve the evaluation track if the week's limit gets tight, and let the owner's own interactive use come first.
  - Limit 2, if it becomes a product for others: the same page says "Developers building products or services that interact with Claude's capabilities, including those using the Agent SDK, should use API key authentication through Claude Console." While the dashboard is the owner's own free research page, the subscription route fits. If the screener becomes an app the owner offers or sells (the App Store idea), move this job to an API key first, or ask Anthropic's sales team, which the page offers "For questions about permitted authentication methods for your use case".
  - Don't use `--bare` (it ignores the subscription login) and don't copy or share the login token; run it only on the owner's own PC.

Rough usage, to compare against the screener's own sessions in the first week. Each `claude --print` call also carries Claude Code's own instructions, so measure the real figure from the JSON usage it reports.

| Item | Calls | Rough tokens in / out per item | Volume |
|---|---|---|---|
| Top-25 full read (3 Haiku lenses, 2 Sonnet advocates, 3 Haiku support checks, 2 Opus judge runs, 1 Sonnet plain judge) | 11 | about 300k / 45k | 50-90 a month (material filings only, at most one reread a week per name) |
| First read of the top 30 | 11 each | as above | 30, once |
| Evaluation track (3 Haiku lenses + 1 support check + 1 Sonnet judge; a fifth also get the debate) | 5, or 11 with the debate | about 145k / 20k, or about 300k / 45k | about 170 a month on average; about 400 in Feb-Mar |
| Nightly news screen (Haiku) | 1 per name with new headlines | small | every evening |
| Post-cutoff test (about 1,000 Q2-Q3 2026 10-Qs on the plain setup, plus the debate setup on a random 300 of them) | about 6,800 (the debate reuses the lens calls) | as above | once, about 50 filings a night (roughly 340 calls) Sunday to Thursday, about four weeks after the first week; halve it to 25 a night over eight weeks if usage is tight |
| StockNewsAPI (optional) | | | $20-50 a month, the only money this plan can cost |

- **If usage is tight:** run the evaluation track only on the top 100 composite names first, give the evaluation track a filings-diff-only pack (about half the tokens), shrink Test 1's debate sample to 150, or have a Sonnet judge run the top 25's debate instead of Opus (the judge then shares a tier with the advocates, which raises self-preference), or move the job to Friday and Saturday nights for the backlog.
- Rereading every top-25 name every night instead would multiply usage several times over. The design avoids that.
- **Hard limits:** a nightly call and token cap in code, the usage-limit marker shared with the screener, usage logged from every call's JSON, and last night's usage in the morning summary.

## 6. Guardrails checklist

1. The model never sees the quant rank, composite, analyst ratings or price targets. LLMs copy ratings they're shown (arXiv 2605.09106), and telling them a stock is a top pick invites agreement (sycophancy, arXiv 2310.13548).
2. Untrusted text is JSON-encoded in labelled blocks with a no-instructions rule, and a Haiku screen checks news for injection (Anthropic's guide to mitigating jailbreaks and prompt injections; OWASP LLM01:2025; Hines et al. arXiv 2403.14720).
3. News comes from allowlisted outlets, headlines only, Unicode-normalized and de-duplicated, with repackaged old news marked as not new (Wang & Saxena arXiv 2610.26438; arXiv 2607.20645; Tetlock RFS 2011).
4. A news-only event can't trigger a veto or push a dimension below -1 (Zhang & Stadie arXiv 2611.15102).
5. Output is checked against a Pydantic model, including ranges and allowed values, with one retry on a bad answer.
6. Every point carries a quote and a source, and Python verifies the quote.
7. Numbers are checked against XBRL company facts.
8. The judge sees the cases as Case A and Case B (no bull or bear label, no model names), runs twice with the order swapped, and a dimension whose two runs differ by 2 or more is contested and doesn't move the order (position bias, arXiv 2406.07791; identity bias, arXiv 2510.07517). Each side gets at most 5 points of about 200 words, and the judge is told more or longer points don't count (verbosity bias, arXiv 2306.05685 and 2404.04475).
9. Model ids, prompts and schemas are pinned. A change starts a new evaluation series.
10. Every string passes `advice_terms_in()` before it is written, and nothing in the second opinion can fail the data run.
11. Text is frozen per filing vintage, so readers see stable reasons.
12. Each evening a pass-or-fail record is written for every ticker. A ticker is never silently missing.
13. A monthly red-team run feeds fixture packs with planted fake, stale and injection news.
14. Tilt is monitored: the correlation of nudges with sector, market cap and momentum. LLMs favour large caps, tech and contrarian calls (arXiv 2507.20957).
15. The reader runs headless from a folder outside the repo, with every tool off and one turn, so it can only read the evidence it is given.
16. Advocates write blind and in parallel, with no rebuttal round (conformity grows in later rounds: arXiv 2509.23055, 2509.05396, 2605.00914).
17. A two-step quote gate: a word-for-word match in code, then a support check. Each quote names who is speaking, so a journalist's or analyst's opinion is never shown as the company's (arXiv 2609.15964, 2509.25498).
18. Herding monitors in the nightly log: how often the bear concedes, the rank correlation of Q with the quant composite, the judge's score against the length gap between the cases, and how often the two judge runs disagree. Alert when the bear concedes on more than about 70% of names or swap disagreement passes 20%.
19. A fake-rating test in the monthly red-team run: plant an analyst upgrade or a price target in a fixture pack and confirm the pack builder strips it, and that forced through, it doesn't shift the scores (arXiv 2605.09106).

## 7. How we'll know whether it works

**Pre-register first.** Before any scoring, commit the following to `research/experiments/registry.yaml` with a git hash:
- the prompts, pinned model snapshot ids, rubric, weights and D;
- the universe rule, the **one primary horizon (21 trading days)**, the secondary horizon (63 days), the primary metric, the controls and the decision rule;
- every variant that will be compared (debate vs no-debate, the two horizons, any D), so the multiple-testing count is fixed in advance;
- the rule that the second opinion never joins the composite without a new research note, a measured record and a changelog entry (CLAUDE.md `ctx` row).

Every score is logged with its timestamp and input hash before any outcome is known, and the nightly hash commit (section 2, rule 15) dates it.

**Test 1, post-cutoff, run on the frozen v1 prompts alongside the first weeks live**
- **What it scores.** Every S&P 500 member's Q2 and Q3 2026 10-Q (about 1,000 filings), on the plain setup (three Haiku lenses, one Sonnet judge, no debate), plus the debate setup, which orders the page, on a random 300 of them.
- **Strictly as of the decision time.**
  - Only documents accepted before the filing's own acceptance time, XBRL facts filtered by their `filed` date, and engine facts and the composite as published that day.
  - Use the published composite where the repo has it for that date. Otherwise recompute it with the methodology of that date, and say so in the write-up.
  - The pack is filings-only, because GDELT's 3-month window can't reach back to July. The write-up says the Events lens had no news.
  - S&P 500 membership as of each filing date. Include delisting returns, which Yahoo history can miss.
- **Entry and horizon.** Enter at the first regular-session close after EDGAR acceptance.
  - The 21-day horizon is primary on all filings. Late-November filings reach 21 days around Dec 21, so the returns are in by early January 2027. The run itself starts after the first week freezes v1 and takes about four weeks at five nights a week, so the read-out comes in late January.
  - The 63-day horizon is secondary and only on the Q2 filings. Q3 filings don't reach 63 days until February 2027.
- **Metric.** The rank IC of Q against returns after removing what is already known:
  - the quant composite and the engine's category scores as of that date;
  - sector, size, beta and momentum;
  - the earnings surprise (seasonal change in XBRL EPS) and the return over the earnings 8-K's announcement window. The 10-Q usually follows the earnings release by days or weeks, so without these Q would get credit for post-earnings drift.
- **Standard errors.** Group filings into non-overlapping filing-week cohorts, average within each, and report the effective number of observations, as CLAUDE.md row 0 requires. Don't rely on Newey-West with about 60 lags on a year of data.
- **Report the IC within the top composite quintile too.** An IC across all 500 names says little about reordering a list that is already high on the composite.
- **Power, stated plainly.** Pooled over about 1,000 filings the standard error is at least about 0.032, and about 0.04 with cross-correlated returns. Detecting an IC with 80% power at 5% therefore needs about 0.09-0.13. Plausible incremental ICs are 0.01-0.04, so the test has maybe a 10-20% chance of detecting a real but modest effect. It is a check for a **clearly harmful** or **clearly strong** signal, and for a working pipeline. It is not proof either way.
- **The debate on its sample.** The debate orders the page, so it gets its own read-out on its 300 filings: its incremental IC with the same controls (standard error about 0.06-0.07, so a rough look only), how far it moves Q from the plain setup (rank correlation and mean shift), and both setups' ICs on the same 300, which is the fair comparison.
- **Memorization check first.** Ask the model for August-November 2026 closing prices and earnings of a sample of names, and confirm it can't recall them.
- **Report it honestly** as one market period (July-December 2026) and one prompt version.

**Test 2, forward evaluation track (ongoing)**
- The same metric and controls on every new 10-K and 10-Q for all S&P 500 members, counted by vintage, with non-overlapping cohorts. The plain setup covers every read; the debate covers a random fifth, which is the forward debate-vs-plain comparison.
- For the live track, entry is at the close after the score was **written**, not after the filing's acceptance, because that is when it could have been used.
- If more variants are tried than pre-registered, use the t > 3 hurdle (Harvey, Liu & Zhu, https://www.nber.org/papers/w20592) or a deflated Sharpe ratio, counting every variant, horizon and D tried.

**Test 3, the top 25 itself (descriptive)**
- Forward 1-month returns of names nudged up vs down, the second order's top 10 vs the quant top 10 after a nominal cost, and what happened after flags.
- With 25 names one month's IC has a standard error near 0.2, so this is shown with "too early to judge" until the engine's own observation gate is met. The existing `context_eval.py` needs `MIN_STOCKS = 30` (:46), so write a sibling evaluator.

**Quality checks (after the first week, and at 3 months live)**
- The owner's weekly grading: zero invented facts, and at least 80% of cards they'd call fair.
- Quote verification pass rate, contested rate, tilt within bounds, reliability and cost.

**Decision rule to pre-register**
- **Go public** after about a week in which the automatic checks pass every night (no unverified point shown, no banned words, a valid payload) and the owner has read a handful of cards and found no invented facts. The owner may skip the week (their Dec 17 choice was "show it right away").
- **Hide the reordering** (keep the cards and flags) if Test 1 shows a harmful sign for what's shown: the debate's 21-day incremental IC on its 300 filings has a point estimate below -0.03. With a standard error of about 0.06-0.07, a stricter "interval below zero" bar would almost never fire. The plain setup's result is context, not a trigger. Bring the reordering back only with a new prompt version that passes the same test.
- **Otherwise keep it,** with "too early to judge", since Test 1 can't prove an edge either way.
- **Allow D to rise** only if Test 2 shows a positive incremental IC with t above 3, counting every variant tried, after at least 12 months.
- **Debate vs plain.** The debate orders the page by the owner's choice. If after 12 months Test 2 shows the plain setup significantly better (t above 3, counting every variant), or the debate no better for its extra usage, bring the choice back to the owner with the numbers.

## 8. Build phases for Claude Code

**Phase 0: setup and records (the owner plus one session)**
- The owner: nothing to buy or set up beyond keeping Claude Code signed in on the PC. Claude Code checks that a headless `claude --print` call works for the scheduled task's Windows user, as `scripts/finish-setup.ps1` step 5 does.
- Claude Code: the OWNER_FOCUS.md entry quoting the request, a DECISIONS.md row, the research note (this plan), the pre-registration, and the `.gitignore` line for `data/second_opinion/` with its test, committed before anything writes there (section 2, rule 10).

**Phase 1: filing flags, no model (1-2 sessions; can ship on its own)**
- `second_opinion_data.py`: EDGAR submissions, 8-K items, NT forms, XBRL going-concern and error-correction flags, Item 9A material weakness, 4.01 phrases, each with its lookback window (4.6).
- The flags go into "The case against", with claims and tests on saved fixture filings, and no network in tests.

**Phase 2: the reader and the button together (4-5 sessions, then about a week of checks)**
- The rest of the evidence packs: 10-K diffs, the Ex-99.1 release, the opportunistic-insider flag and GDELT headlines. Every pack builder takes an "as of" time, so the same code serves the live run and Test 1.
- `second_opinion.py`: an `LLMClient` protocol with `ClaudeCodeClient` (the headless settings in 4.3) and `FakeClient`; stages 0-3 with the support check; the nightly cap and usage-limit marker (matching "session limit" and "weekly limit" too); JSON schema and Pydantic validation with one retry; verification; the blend; vintage freezing; usage logging; the herding monitors.
- The scheduled task (3-hour limit) and the gitignored output, including the evaluation track, both setups and the nightly score hashes.
- `dashboard_second_opinion.js` and the view (4.7): claims, the generator's own advice and claim checks (not PRESENTATION), quote and name masking for any check over rendered text, the small size floor and placeholder, the phone layout, browser tests, the byte-identical isolation test, and confirmation that `test_ai_chat_removed` still passes.
- **The first week (the owner may skip it).** The job runs nightly, but nothing goes on the site: the site is GitHub Pages from a public repo, so any published file is public and stays in git history. Instead the job writes a local HTML preview on the PC that isn't in `$DataArtifacts`, and the owner opens it there. If the owner skips the week, the first week's cards are labelled as early, and every vintage is reread on v1 once the prompts are frozen. Measure usage beside the screener's sessions and set the nightly cap. Measure each stage's quote-match and support rates. The owner reads a handful of cards. Fix the prompts on December filings only (never the July-November test filings), then freeze prompt version v1.

**Phase 2b: the post-cutoff test, alongside the first weeks live (1-2 sessions, then about 50 filings a night for three to four weeks)**
- Run Test 1 (section 7) on the frozen v1 setups, with point-in-time S&P 500 membership, EDGAR acceptance times, as-of packs and the engine's price history: the plain setup on all filings and the debate setup on a random 300.
- Write up the result as a research note, whatever it shows. The 21-day returns are complete by early January 2027 and the 63-day ones in February; at about 50 filings a night after the first week, the read-out comes in late January. If it meets the "hide the reordering" rule in section 7, hide the reordering and keep the cards and flags.

**Phase 3: go public (part of a session)**
- After the first week's checks pass (or at once, if the owner skips the week), turn the button on for everyone. The disclosure, the "too early to judge" line and the separate track record ship with it.

**Phase 4: evaluation and monitoring (1 session)**
- The sibling evaluator for section 7.
- A morning-summary line: usage, failures, new flags, contested rate, and any herding alert.
- The monthly red-team run.

**Phase 5: experiments, one at a time, each pre-registered and run in shadow first**
- A listwise tournament ranking: shuffled subsets of 5-6 names, each name appearing 6-8 times, fitted with Plackett-Luce in the `choix` library.
- An anonymized-names pass.
- A second model vendor as the bear advocate (mixed-model debate helped in arXiv 2502.08788).
- A change to D.

## 9. Open decisions for the owner

1. **Settled:** it runs through Claude Code on the subscription, with no API key (the owner, Dec 16).
2. **Settled: show it right away** (the owner, Dec 17: "show it right away"). I suggest about a week of checks before it goes public; it can go live the first night if you'd rather. The AI disclosure and the "It is not investment advice" line stay.
3. **Settled: the bull and bear debate sets the order** (the owner, Dec 17: "I think bull and bear debate"). A plain single-judge version is logged beside it, so the record can show whether the debate earns its extra usage.
4. **Optional StockNewsAPI** ($20-50 a month) for cleaner headlines, or GDELT only (free) to start. I suggest starting with GDELT and adding it only if the first weeks show noisy news.
5. **The morning summary.** Should the "Screener morning summary" routine's devil's-advocate check of the top 10 read this pipeline's output instead of doing its own news search?
6. **A point-in-time model for history tests** (optional, later). Research models trained only on data up to a date (PIT-4B, ChronoGPT, DatedGPT) could let us test further back than mid-2026. They are much weaker than Claude, so I suggest skipping them unless the post-cutoff test is promising and we want more history.
7. **Settled: the reordered list shows** (the owner, Dec 17), with small capped moves in words, the cards and flags, and "too early to judge". It's hidden only if the post-cutoff test shows a clearly harmful signal.
8. **Settled: the terms allow it** (checked Dec 17 against the current pages; section 5). Anthropic's Claude Code docs explicitly permit scripted Claude Code on a Pro or Max plan. Two limits carry forward: keep within ordinary individual usage (the nightly cap), and switch this job to an API key before the screener becomes an app offered to others.

## 10. What others built, in short

| Project | What it does | How good the evidence is | What this plan takes from it |
|---|---|---|---|
| [TradingAgents](https://github.com/TauricResearch/TradingAgents) ([paper](https://arxiv.org/abs/2412.20138)) | analysts, then bull vs bear, then trader, risk team and manager | 3 mega-caps over 3 months; the authors call their own Sharpe implausible | the bull/bear step, cheap and strong model tiers, a decision log |
| [ai-hedge-fund](https://github.com/virattt/ai-hedge-fund) | 13 famous-investor personas, then risk and portfolio managers | no honest out-of-sample record | little |
| [FinRobot](https://github.com/AI4Finance-Foundation/FinRobot) | an orchestrator with data, analysis and modelling agents | no performance figures | code computes, the model reasons; every number tagged with its source |
| MarketSenseAI ([2.0](https://arxiv.org/abs/2502.00415), [live results](https://arxiv.org/abs/2604.17327)) | news, fundamentals, price and macro agents, then synthesis | live and after the models' cutoffs: S&P 500 significant, S&P 100 not | specialist lenses; use it as a filter on a list |
| [AlphaAgents](https://arxiv.org/abs/2508.11152) (BlackRock) | fundamental, sentiment and valuation agents debate | 15 tech stocks over 4 months | debate to a consensus; risk-profile prompts proved unreliable |
| [FinCon](https://arxiv.org/abs/2407.06567), FinMem, FinAgent | manager-analyst hierarchy with memory | test windows inside the models' training data; [FINSABER](https://arxiv.org/abs/2505.07078) found the gains fade | memory windows by document type |
| [Anthropic financial-services plugins](https://github.com/anthropics/financial-services) | earnings reviewer, thesis tracker, catalyst calendar; a human approves | workflow tools, no backtests | prompt ideas for the lenses |
| Claude community repos (thesis-cli, ai-trading-claude) | gated bull, bear, rebuttal and judge; parallel agents scoring 0-100 | no backtests | an early "fail" gate; never let a bare 0-100 score stand |
| [StockBench](https://arxiv.org/abs/2510.02209) | LLM agents trade a fixed set of large US stocks over recent months | after the models' training; the best models beat buy-and-hold over a short window, with no costs modelled | judge against a simple baseline, not against zero |
| [LiveTradeBench](https://arxiv.org/abs/2511.03628) ([code](https://github.com/ulab-uiuc/live-trade-bench)) | live trading across markets with streaming data | live, so no look-ahead; general model rankings did not predict trading results | run it forward and log every call; don't assume a stronger model picks better |
| [AI-Trader](https://arxiv.org/abs/2512.10971) | autonomous agents trade live markets | live; general ability did not carry over to returns | same lesson as above |
| [DeepFund](https://arxiv.org/abs/2505.11065) | live fund-management benchmark, built to stop "time travel" | live; only 1 of 9 models made money in its first month | judge only on data after the cutoff |
| [Agent Market Arena](https://arxiv.org/abs/2510.11695) | live multi-market arena comparing agent designs | live; agent design mattered more than which model | keep the structure simple and measured |
| [ContestTrade](https://arxiv.org/abs/2508.00554) | agents compete internally and only the best-scoring ones' views are used | backtest in one market | weight a view by its measured record, which the evaluation track makes possible later |
| Hou et al. ([2612.01126](https://arxiv.org/abs/2612.01126)) | benchmark of trading agents on text, tables and charts | recent; mixed results | more inputs did not reliably help |
| CNMV working paper ([2603.19944](https://arxiv.org/abs/2603.19944)) | a fixed rubric scored by an LLM, run live | live 10 months on Spanish large caps, long top 5 and short bottom 5, about +2.24% a month before costs | the closest support for a rubric-based design; one study, not proof |

## 11. Sources

AI stock picking and evaluation
- Fatouros & Metaxas, "Signal or Noise in Multi-Agent LLM-based Stock Recommendations?" https://arxiv.org/abs/2604.17327
- Anic, Barbon, Seiz & Zarattini, ChatGPT news overlay on S&P 500 momentum: https://arxiv.org/abs/2510.26228
- Lopez-Lira & Tang, "Can ChatGPT Forecast Stock Price Movements?" https://arxiv.org/abs/2304.07619
- Lopez-Lira, Tang & Zhu, "The Memorization Problem": https://arxiv.org/abs/2504.14765
- Gao, Jiang & Yan, look-ahead bias: https://arxiv.org/abs/2512.23847
- Engelberg et al., look-ahead bias by firm size: https://arxiv.org/abs/2612.05165
- FINSABER re-evaluation: https://arxiv.org/abs/2505.07078
- "The Alpha Illusion": https://arxiv.org/abs/2605.16895
- FinanceBench: https://arxiv.org/abs/2311.11944
- Li, Shen, Tu & Zhou, LLM vs analyst forecasts: https://arxiv.org/abs/2412.01069
- Lee et al., "Your AI, Not Your View" (LLM investment biases): https://arxiv.org/abs/2507.20957
- LLMs copying analyst ratings: https://arxiv.org/abs/2605.09106
- Glasserman & Lin, distraction from company names: https://arxiv.org/abs/2309.17322
- Tetlock, Saar-Tsechansky & Macskassy (JF 2008) and Tetlock (RFS 2011), news tone and stale news (journal articles)

Debate and judging
- Zhang et al., multi-agent debate evaluation: https://arxiv.org/abs/2502.08788
- "Debate or Vote": https://arxiv.org/abs/2508.17536
- "Should we be going MAD?" (2023 paper on multi-agent debate): https://arxiv.org/abs/2311.17371
- "Talk Isn't Always Cheap": https://arxiv.org/abs/2509.05396
- Wang et al., self-consistency: https://arxiv.org/abs/2203.11171
- Shi et al., position bias in LLM judges: https://arxiv.org/abs/2406.07791
- Zheng et al., LLM-as-a-judge biases: https://arxiv.org/abs/2306.05685
- Sharma et al., sycophancy: https://arxiv.org/abs/2310.13548
- Scale compression on 1-10 rubrics: https://arxiv.org/abs/2601.16444
- Atil et al., nondeterminism: https://arxiv.org/abs/2408.04667

Attacks and robustness
- Wang & Saxena, information injection against trading agents: https://arxiv.org/abs/2610.26438
- Zhang & Stadie, fake news reversing forecasts: https://arxiv.org/abs/2611.15102
- Repackaged news: https://arxiv.org/abs/2607.20645
- Greshake et al., indirect prompt injection: https://arxiv.org/abs/2302.12173
- Hines et al., spotlighting: https://arxiv.org/abs/2403.14720

Filing signals (journal articles)
- Palmrose, Richardson & Scholz (JAE 2004), restatements
- Bartov & Konchitchki (Accounting Horizons 2017), late-filing notices
- Dechow, Lawrence & Ryans (The Accounting Review), SEC comment letters
- Appel, Bulka & Fos, activist short sellers
- Cohen, Malloy & Pomorski (JF 2012), opportunistic insider trades
- Cohen, Malloy & Nguyen (JF 2020), "Lazy Prices"
- Doyle, Lundholm & Soliman (RAS 2003), non-GAAP exclusions
- Jha et al., NBER w32161, LLM reading of corporate text
- Larcker & Zakolyukina (JAR 2012), deceptive discussions
- Kolm & Ritter (Black-Litterman as shrinkage); Grinold, "alpha = IC × volatility × score"
- Not cited: Kim, Muhn & Nikolaev, "Financial Statement Analysis with LLMs" and "Bloated Disclosures", both withdrawn by their authors.

Data and tools
- SEC EDGAR APIs: https://www.sec.gov/search-filings/edgar-application-programming-interfaces
- SEC fair access: https://www.sec.gov/os/accessing-edgar-data
- EDGAR full-text search FAQ: https://www.sec.gov/edgar/search/efts-faq.html
- 2023 XBRL taxonomy release notes (DEI flags): https://xbrl.sec.gov/doc/releasenotes-2023.pdf
- edgartools: https://edgartools.readthedocs.io/en/latest/eightk-filings/
- GDELT DOC 2.0 API: https://blog.gdeltproject.org/gdelt-doc-2-0-api-debuts/
- GDELT terms: https://www.gdeltproject.org/about.html
- SEC press release RSS: https://www.sec.gov/news/pressreleases.rss
- StockNewsAPI pricing and terms: https://stocknewsapi.com/pricing

Third and fourth research rounds (December 2026)
- Huang, debate vs averaging: https://arxiv.org/abs/2609.29701
- Shi & Hollifield: https://arxiv.org/abs/2511.13614
- Caner, Capponi et al., screen-then-optimize with LLMs: https://arxiv.org/abs/2603.23300
- CNMV live rubric test: https://arxiv.org/abs/2603.19944
- Chen & Pu, no alpha in the bottom names: https://arxiv.org/abs/2601.11958
- Lehner & Lopez-Lira: https://arxiv.org/abs/2604.21433
- Voronina: https://arxiv.org/abs/2512.24526
- Choi et al.: https://arxiv.org/abs/2510.03195
- AuditFraudBench (fraud detection F1 at most 0.39): https://arxiv.org/abs/2606.08345
- Efe: https://arxiv.org/abs/2611.01123
- Chen, Tang, Zhou & Zhu, bad news priced at once: https://arxiv.org/abs/2502.10008
- Levy & Merchant, post-cutoff testing: https://arxiv.org/abs/2612.03106
- Wu & Yang, survey of look-ahead bias in LLM finance research: https://arxiv.org/abs/2612.13003
- StockBench: https://arxiv.org/abs/2510.02209
- LiveTradeBench: https://arxiv.org/abs/2511.03628
- AI-Trader: https://arxiv.org/abs/2512.10971
- DeepFund: https://arxiv.org/abs/2505.11065
- Agent Market Arena: https://arxiv.org/abs/2510.11695
- ContestTrade: https://arxiv.org/abs/2508.00554
- Hou et al., multimodal trading benchmark: https://arxiv.org/abs/2612.01126
- Harvey, Liu & Zhu, "...and the Cross-Section of Expected Returns": https://www.nber.org/papers/w20592
- Claude models overview (training cutoffs): https://platform.claude.com/docs/en/models/overview

Claude API
- API credits for subscribers: https://platform.claude.com/docs/en/about-claude/api-credits-for-subscribers
- Max and Team API credits help article: https://support.claude.com/en/articles/17154008

Version 3 research round (Dec 17, 2026)
- Khan et al., debating with more persuasive LLMs, quote verification: https://arxiv.org/abs/2402.06782
- Kenton et al., scalable oversight with debate: https://arxiv.org/abs/2407.04622
- Du et al., multi-agent debate: https://arxiv.org/abs/2305.14325
- "Should we be going MAD?" (2023 paper on multi-agent debate): https://arxiv.org/abs/2311.17371
- "Debate or Vote": https://arxiv.org/abs/2508.17536
- Zhang et al., "Stop Overvaluing MAD": https://arxiv.org/abs/2502.08788
- "Talk Isn't Always Cheap": https://arxiv.org/abs/2509.05396
- Yao et al., sycophancy and debate collapse: https://arxiv.org/abs/2509.23055
- Bertalanič & Fortuna, conformity in same-model debate: https://arxiv.org/abs/2605.00914
- Choi, Zhu & Li, identity bias and anonymization: https://arxiv.org/abs/2510.07517
- ChatEval: https://arxiv.org/abs/2308.07201
- Liang et al., degeneration of thought: https://arxiv.org/abs/2305.19118
- TradingAgents: https://arxiv.org/abs/2412.20138
- AlphaAgents: https://arxiv.org/abs/2508.11152
- FinCon: https://arxiv.org/abs/2407.06567
- Zheng et al., MT-Bench judges: https://arxiv.org/abs/2306.05685
- "Judging the Judges", position bias: https://arxiv.org/abs/2406.07791
- Panickssery et al., self-preference: https://arxiv.org/abs/2404.13076
- Dubois et al., length-controlled judging: https://arxiv.org/abs/2404.04475
- CALM, judge biases: https://arxiv.org/abs/2410.02736
- Autorubric: https://arxiv.org/abs/2603.00077
- REFLECT, judging evidence-based reports: https://arxiv.org/abs/2605.19196
- DebateCV: https://arxiv.org/abs/2507.19090
- Fin-Bias, LLMs following analyst ratings: https://arxiv.org/abs/2605.09106
- Zhang et al., quotes vs supported claims: https://arxiv.org/abs/2609.15964
- ALCE, citation precision and recall: https://arxiv.org/abs/2305.14627
- MiniCheck: https://arxiv.org/abs/2404.10774
- Hagar et al., interpretive overconfidence: https://arxiv.org/abs/2509.25498
- Anthropic Citations: https://platform.claude.com/docs/en/build-with-claude/citations
- SEC EDGAR APIs: https://www.sec.gov/search-filings/edgar-application-programming-interfaces
- LIVR/GPT annual report: https://etfarchitect.com/wp-content/uploads/compliance/etf/TSR/LIVR_TSR-AR.pdf
- AIEQ: https://amplifyetfs.com/aieq/
- 247 Wall St on AI ETFs (Aug 2026): https://247wallst.com/investing/2026/08/26/can-ai-help-you-beat-the-stock-market-the-answer-may-surprise-you/
- Alpha Arena Season 1.5: https://forklog.com/en/ai-model-grok-4-2-triumphs-in-trading-tournament/
- "The Only Edge Was Memorized in Training": https://arxiv.org/abs/2611.22177
- Look-Ahead-Bench: https://arxiv.org/abs/2601.13770
- Gao, Jiang & Yan, memorization after the cutoff: https://arxiv.org/abs/2512.23847
- Chen, Kelly & Xiu, expected returns and LLMs: https://arxiv.org/abs/2612.17923
- Morningstar quantitative ratings: https://www.morningstar.com/stocks/introducing-morningstars-quantitative-equity-ratings
- Seeking Alpha ratings summary: https://help.seekingalpha.com/premium/how-to-assess-any-stock-using-premium-features-on-symbol-summary-pages
- Bloomberg AI earnings call summaries: https://www.bloomberg.com/company/press/bloomberg-launches-ai-powered-earnings-call-summaries
- Simply Wall St snowflake: https://support.simplywall.st/hc/en-us/articles/360001740916-How-does-the-Snowflake-work
- Bansal et al., explanations and overreliance: https://arxiv.org/abs/2006.14779
- Zhang, Liao & Bellamy, confidence and trust calibration: https://arxiv.org/abs/2001.02114
- FINRA Regulatory Notice 24-09: https://www.finra.org/rules-guidance/notices/24-09
- SEC "AI washing" cases (2024): https://www.sec.gov/newsroom/press-releases/2024-36
- Claude Code CLI reference: https://code.claude.com/docs/en/cli-reference
- Claude Code headless use: https://code.claude.com/docs/en/headless
- Claude Code memory (CLAUDE.md loading): https://code.claude.com/docs/en/memory
- Claude Code errors (usage-limit messages): https://code.claude.com/docs/en/errors
- Claude Code prompt caching: https://code.claude.com/docs/en/prompt-caching
- Claude Code legal and compliance: https://code.claude.com/docs/en/legal-and-compliance
- Claude Code authentication (`claude setup-token` for scripts): https://code.claude.com/docs/en/authentication#generate-a-long-lived-token
- Use Claude Code with your Pro, Max, or Ultra plan (limits shared with Claude): https://support.claude.com/en/articles/11145838-use-claude-code-with-your-pro-or-max-plan
- Anthropic Consumer Terms: https://www.anthropic.com/legal/consumer-terms
