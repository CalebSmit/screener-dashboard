> **v5 background copy.** Research input for the v5 spec, copied into `research/` as background only; where it and the spec files differ, the spec files win. Model version identifiers were removed from this copy. Paths such as `/tmp/v4/build/` and `/tmp/v5/` refer to the research workspace; in this folder, v4's files are the spec files beside `research/`, and `/tmp/v5/mockup.html` is `VIEW-MOCKUP.html`.

# AI research update for the second opinion (v5 input)

Date: 2026-12-17. Scope: work from 2025-2026 on LLM equity analysis, multi-agent debate, LLM judges, forecasting and open-source tools that could make the v4 design (`/tmp/v4/build/`) clearly better. Everything already cited in `background-plan-v3.md` (Khan et al., "Debate or Vote", TradingAgents, MarketSenseAI, Lopez-Lira memorization, Fin-Bias, Autorubric, etc.) is **not** repeated. Each item below is new to the spec.

**Evidence grades:** **Strong** = large sample, replicated or well-controlled, post-cutoff where relevant. **Moderate** = one careful study, or several weaker ones pointing the same way. **Weak** = small, synthetic, in-sample, or a single preprint without controls. **Unverified** = I could not open the full source.

**Call-budget baseline used for costs.** From BUILD-SPEC 7.2 and 15.1: a full read is 10 calls (3 Haiku lenses, 2 Sonnet advocates, 2 Haiku support checks, 2 Opus judge runs, 1 Sonnet plain judge). `MAX_CALLS_PER_NIGHT = 150`, `TOP25_CALL_BUDGET = 120`, `EVAL_READS_PER_NIGHT = 8` (about 48 calls at the 20% debate share). A "typical" night below means about 6 new top-25 reads (60 calls) plus the evaluation track; an earnings-season night is budget-bound at about 12 reads. Test 1 has its own count.

---

## A. Does an LLM reading filings add information beyond quant factors, after the cutoff?

### A1. "LLM Trading Agents Earn Beta, Not Alpha" (Wang, arXiv 2611.19530, Nov 14 2026)
- https://arxiv.org/html/2611.19530v1
- 56 large US stocks, three periods (2026 rally, 2022, 2020), six models including three Claude models of the small and mid tiers; blind (aliased tickers, dates, rebased prices) and named runs; periods after each model's cutoff scored as clean; costs included; 91 runs.
- No run had a significant four-factor alpha (largest |t| 1.79; mean alpha -2.3%/yr). Exposures explained most returns (median R^2 0.66). Two seeds of the same model differed by 5.2 points vs an 8.7-point best-to-worst model gap.
- The news score's rank correlation with next-5-day excess return was **0.004**. Removing news changed nothing measurable.
- **Stocks the agents sold went on to beat SPY by 0.32% over five days (t = 2.2)**; buys earned +0.18% (t = 1.3).
- **Memorization:** with no data at all, one frontier model ranked 2022 stock moves with correlation 0.69; after its cutoff, 0.25.
- Joining news by calendar date instead of publication minute turned a -6.7 bp/trade rule into +32 bp.
- **Strength: Moderate** (single-author preprint, large caps only, short horizons, but careful controls and Claude models included).
- **What it means here:** (a) a model's *prior about a named company* is large and survives the cutoff partly, so Q may be partly "what the model already thinks of this firm", not what the filings show; (b) negative LLM calls look especially unreliable; (c) seed noise is the same order as model differences.
- **Proposals:** P2 (name-only prior read), P8 (separate up and down moves), P9 (placebo baseline). Test 1 already replays by EDGAR acceptance time, which this paper vindicates.

### A2. "From SEC Filings to Financial Signals" (Wang, Ji, Wang, Mansi, Lu, Chen; arXiv 2610.24268, Oct 2026)
- https://arxiv.org/html/2610.24268
- 45,964 10-Q MD&A events, 2001-2024, 13 open models, zero-shot scores. RankIC against the day-0 and day+1 abnormal return reached 0.07-0.10 for the best models.
- **Adding cross-sectional fundamental ranks to the MD&A raised RankIC by about 0.009 (t = 2.55)**; matched vs shuffled fundamentals differed by 0.022. **Adding analyst expectations added nothing (-0.0003).** Anchoring EPS forecasts on consensus made them look more analyst-like but *less accurate*.
- No training-cutoff control (identity masking only). **Strength: Weak-Moderate** for our question (big sample, but in-sample for the models and very short horizon).
- **What it means here:** it supports the spec's choice to keep ratings, targets and consensus out of the pack, and suggests giving the readers **code-computed, sector-relative** fundamentals (percentile vs sector peers), not just the company's own numbers. Risk: the judge then echoes the quant composite; the spec's `|spearman(Q, composite)| > 0.8` alert already watches for that. Proposal P5.

### A3. Frey, Qiu & Zhao, "The Return Impact of Form 10-K Releases: Evidence from a Large Language Model" (SSRN 7441259, Sep 2026)
- https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7441259
- A fine-tuned LLM on 10-K text predicts announcement-window and 20-trading-day post-filing returns out of sample, beating text benchmarks. Predictive text sits mainly in financial-reporting and R&D (especially clinical-development) sections; the same topics predict both horizons ("immediate but incomplete" reaction).
- **Unverified** in part: the abstract page does not describe look-ahead controls or sample; I did not read the PDF. **Strength: Moderate** as evidence that a ~20-day post-filing horizon (the spec's primary 21d) is where filing-text information shows up.
- **What it means here:** keeps 21d as primary. For Health Care names, a sector note telling lenses that pipeline/clinical disclosures in Item 1 and MD&A matter is cheap (no calls).

### A4. Text change ("lazy prices") still works in large caps: Nguyen & Shim, Research Affiliates (Advisor Perspectives, Jun 5 2026)
- https://www.advisorperspectives.com/commentaries/2026/06/05/reading-between-lines-nlp-horizon-factor-investing
- Not an LLM: plain Jaccard similarity of each 10-K/10-Q to the same company's filing a year earlier, 1,000 largest US stocks, 1995-2025. Big changers: four-factor alpha -1.49%/yr (t = -2.29); steady filers +1.76% (t = 2.59). **Out of sample 2015-2025: -2.4% vs +1.7%/yr** (benchmark-relative, from an updated version of the paper; not an independent replication). No announcement jump; the spread builds over 12 months. Works best as a value-trap filter in speculative cohorts.
- **Strength: Moderate-Strong** (long sample, an out-of-sample decade, replicates Cohen, Malloy & Nguyen's published finding, large caps).
- **What it means here:** a free, code-only signal of the same kind the readers are meant to find. If Q only re-discovers "the filing changed a lot", the LLM adds nothing over a 20-line function. Proposal P5: compute it in code, show it to the risk lens as a computed fact, and add it to the Test 1 controls.

### A5. "From Text to Alpha: Can LLMs Track Evolving Signals in Corporate Disclosures?" (Choi, Kim, ... Lopez-Lira, Lee; arXiv 2510.03195 v5, Mar 2026)
- https://arxiv.org/abs/2510.03195v5
- "LLM as extractor, embedding as ruler": the LLM pulls the metrics management emphasizes; firms that drift away from the metrics they previously emphasized ("moving targets") earn lower alpha; more than twice the risk-adjusted alpha of an NER baseline.
- Abstract only; sample and cutoff controls not stated there. **Strength: Weak-Moderate (abstract read only).**
- **What it means here:** a thesis-tracking signal that costs no extra call: the business-quality lens can list the 3-6 KPIs management headlines in the release and MD&A; code stores them per vintage and compares the next vintage's list (dropped metrics = a computed fact). Part of proposal P1.

### A6. Accrual fixation, strictly post-cutoff (Nillabol, SSRN 7763038, Nov-Dec 2026)
- https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7763038
- 1,000 FY2024-2025 10-Ks filed after the models' cutoffs; six open models (3B-32B). LLMs overweight transitory accruals vs operating cash flow (fixation ratio 0.84-0.90 vs a realized 0.32). "Mental" chain-of-thought failed and caused new problems; **offloading the arithmetic to a deterministic calculator cut fixation sharply** (e.g. 0.87 -> 0.57; 0.84 -> 0.25).
- **Strength: Moderate** for the direction (post-cutoff, counterfactual twins), Weak for transfer to Claude (small open models only).
- **What it means here:** the spec's computed facts have net income and operating cash flow but not the accrual ratio or cash conversion. Computing them in code and adding one rubric line ("earnings well above operating cash flow are lower quality; use the computed accruals line") is free. Proposal P5.

### A7. Look-ahead mitigation and anonymization costs
- Engelberg et al. (arXiv 2612.05165, Dec 2026; already cited for "bias larger for large firms") also test mitigations: iterative entity-neutering cut firm identification from 11.3% to 0.11% while keeping 96% sentiment agreement, and they bound look-ahead at 12-36% of next-day predictability (more in high-VIX periods). They recommend measuring the bias by comparing signals from raw vs neutered text. https://arxiv.org/html/2612.05165v1
- Wu, Yang, Ying & Zhou, "Anonymization and Information Loss" (arXiv 2511.15364): anonymizing financial text **loses real information** (raw beats anonymized in horse races; anonymized sentiment coefficients fall about two-thirds), and the loss is not explained by look-ahead. https://arxiv.org/html/2511.15364
- **Strength: Moderate.** **What it means here:** keep reading filings un-anonymized (the v4 choice), and rely on post-cutoff testing; but *measure* how much of Q is prior by a cheap contrast read (P2) instead of masking.

### A8. Not read (rate-limited twice; **Unverified**)
- EPSBench, "Benchmarking LLM Agents for Earnings Forecasting" (arXiv 2610.38293). https://arxiv.org/pdf/2610.38293v1 — listed by search; contents not checked.

---

## B. Debate vs single agent vs self-consistency / ensembles

### B1. "The More the Better? Single- vs Multi-Agent LLM Setups on a Financial Review Task" (Liu, arXiv 2610.27488, Oct 2026)
- https://arxiv.org/html/2610.27488v1
- Two current Claude models (small and mid tier) among four models; 300 synthetic credit memos with known defects. A team that split the requirements caught slightly more defects but raised **more false alarms on all four models**; balanced accuracy moved by 0.02 or less, and fell on the mid-tier Claude model. **Three draws of the single agent beat the team on both Claude models** (significant; an exploratory any-of-three rule, not median scoring, so it does not support the median). A "decide once" instruction mattered: without it, false alarms rose. The author's point: repeated sampling of one agent is the fair, cost-matched baseline.
- **Strength: Moderate** (current Claude models, pre-registered-style corrections, but synthetic task).
- **What it means here:** the spec's plain judge is a 5-call single-reader baseline against a 10-call debate. It is not cost-matched. Proposal P7 adds a cheap cost-matched arm to Test 1.

### B2. "When Agents Disagree: The Selection Bottleneck in Multi-Agent LLM Pipelines" (arXiv 2603.20324 v2, 2026)
- https://arxiv.org/html/2603.20324v2
- Diversity helps only when the aggregator is a good selector. A homogeneous Opus x3 team produced outputs judges could not tell apart (all 756 pairwise verdicts ties). LLM **synthesis** of candidates lost to a single model in about 82% of comparisons; judge-based **selection** won every task. Exploratory: mixing a cheaper tier (Haiku) into the team helped at lower cost (confounded).
- **Strength: Moderate** (210 runs, but the judges partly graded their own selections; gains shrank 53-67% under independent judges, rank order held).
- **What it means here:** supports the v4 structure (a judge scores verified points; no model "synthesizes" a merged view). Same-tier bull and bear are near-copies except for their role; their diversity comes from the role and the lenses, which is the most we can get on one provider.

### B3. "Demystifying Multi-Agent Debate: The Role of Confidence and Diversity" (Zhu et al., arXiv 2601.19921 v2, Jun 2026)
- https://arxiv.org/html/2601.19921v2
- Vanilla debate often fails to beat majority vote; gains need diverse initial answers *and* calibrated confidence. Effects are small and task-dependent (diversity-gain correlation r = 0.02-0.07).
- **Strength: Moderate** (large n, QA benchmarks only). **What it means here:** no reason to add rounds; consistent with v4.

### B4. Wang, Dai, Ma & Geng, multi-agent macro ETF portfolio (arXiv 2606.08283, Jun 2026)
- https://arxiv.org/html/2606.08283
- A "debate" agent merging hawkish and dovish agents did no better than the best single agent (Sharpe difference -0.004, p = 0.77); its value was averaging out a mis-set prior.
- **Strength: Weak** (one cycle, one small OpenAI model, commodities). Same direction as v3's cited evidence.

### B5. Cheap judge improvements: Lail & Markham, "On Cost-Effective LLM-as-a-Judge Improvement Techniques" (arXiv 2604.13717 v3, Jun 2026; ICML 2026 workshop)
- https://arxiv.org/pdf/2604.13717
- On RewardBench 2: ensembling k = 8 scores added +9.8 pp; **k = 3 captured about 70% of that gain**; one task-specific criteria sentence added +3 pp and still stacked with ensembling. **A small Claude model with criteria and k = 8 reached 85.8%, beating a full-size model at k = 1 (about 72%) at about 1.3x the cost.** Calibration examples and model-escalation schemes added nothing once ensembling was used.
- **Strength: Moderate** (one benchmark, reasoning effort off, not finance).
- **What it means here:** two Opus runs (k = 2, one per order) is a thin ensemble. A k = 4 Sonnet judge (two per order) may be both steadier and no more expensive in plan usage. Proposal P4.

### B6. "The Coin Flip Judge?" (Yagubyan, arXiv 2606.13685, Apr 2026)
- https://arxiv.org/html/2606.13685
- Pairwise judges flipped on re-run 13.6% of the time (2.9% on easy items, 23.6% on hard ones); one trial matched the 50-trial verdict 86.6% of the time; about 3 trials reached 90% agreement. Changing the prompt template flipped 25% of majority verdicts. Pointwise ICC 0.58-0.77, with about 45% of variance being within-item noise.
- **Strength: Weak-Moderate** (29 items, two OpenAI judges). **What it means here:** with current Claude models, temperature cannot be set (v3), so run-to-run noise must be averaged out; two runs is the minimum, three or four is where most of the gain is. Supports P4.

---

## C. Judge biases and their fixes

### C1. Rubric option-position and criterion-order bias (arXiv 2602.02219 v2, 2026)
- https://arxiv.org/html/2602.02219v2
- When a judge scores against a rubric, it favours score options at certain *positions* (first or last, model-specific; Cramer's V 0.02-0.22, never zero). Separately, **when one prompt scores several criteria, the order of the criteria shifts scores by about 0.2-0.5 points on a 5-point scale (up to 0.8)**, and changing only rubric order flipped the top-ranked candidate on 16-39% of prompts. 3-5 random orderings capture most of the fix for score-option order (permuting criterion order beat a fixed order in only 3 of 12 cells); 3- and 5-point scales showed less bias than 9-point or binary ones.
- **Strength: Moderate** (several open models; Claude not tested).
- **What it means here:** the v4 judge scores all five dimensions in one call, always in rubric order, and swaps only the *case* order. The five-point scale ("-2".."+2") is the right size. Proposal P3: randomize dimension order (and the order of the score options in the rubric text) per judge run with the same seeded hash, at zero cost, and measure the effect in the milestone-4 bias check.

### C2. Verbosity bias has no universal fix (Soumik, arXiv 2604.23178 v2, Jun 2026)
- https://arxiv.org/html/2604.23178
- Length preference varies by judge (an earlier mid-tier Claude model slightly *anti*-length, -0.12; some others +0.40). "We do not see any strategy that systematically reduces verbosity bias across all models." Chain-of-thought helped that Claude model most (+7.3 pp agreement); position swap hurt some models on LLMBar.
- **Strength: Moderate.** **What it means here:** keep the equal caps and the `corr(Q, bull_chars - bear_chars)` monitor; do not expect a prompt line to fix it. Reasoning before scoring helps Claude judges, so the judge's effort level should be set deliberately and recorded (P6).

### C3. Same-family preference in judge panels (Awuni et al., arXiv 2609.17857, Sep 2026)
- https://arxiv.org/pdf/2609.17857
- Judges favour candidates from their own model family by 3.4-8.4 pp (open-weight families; Claude not tested). 55% of AB/BA pairs changed winner across the panel. Recommends always judging both orders and **reporting the reversal rate**.
- **Strength: Moderate.** **What it means here:** an all-Claude pipeline cannot remove family preference, but bull and bear are both Claude, so it cancels between sides. The swap-disagreement monitor is the reversal rate; keep it.

### C4. Pair difficulty (arXiv 2609.37577, Sep 2026)
- https://arxiv.org/html/2609.37577v1
- Overall flip rates and transitivity mislead; only consistency on *far-apart* pairs tracked ranking accuracy (rho = 0.90, the one proxy that survived correction).
- **What it means here:** in the swap monitor, separate "one apart" disagreements (harmless; the combine rule halves them) from sign flips and 2+ gaps (the ones that matter). Zero calls; a monitor change.

### C5. Verbalized confidence on current Claude models (Hsiao, arXiv 2609.10996, 2026)
- https://arxiv.org/pdf/2609.10996
- On post-2025 models, stated 0-100 confidence plus a one-call "argue both sides first" step improved calibration (a mid-tier Claude model's adaptive calibration error 9.1% -> 3.3%) and two mid-tier Claude versions gained slightly in accuracy.
- **Strength: Weak-Moderate** (pointwise fact-checking tasks). **What it means here:** optional. A per-dimension confidence field would be logged only (not shown, not in Q) until the forward track shows it is calibrated. Not in the top 6.

---

## D. Pairwise / tournament ranking vs absolute rubric scores

- **LLM-as-a-jury, BT-sigma** (Qian, Sun, Gales & Knill, arXiv 2602.16610, Feb 2026): pairwise LLM probabilities often form cycles; a Bradley-Terry variant that learns a reliability per judge beat plain averaging without labels. https://arxiv.org/html/2602.16610v1
- **Pairwise BT for argument quality** (Ocampo et al., arXiv 2605.28313): pairwise + Bradley-Terry gave usable rankings (Spearman 0.48 with experts), but the paper ran no pointwise comparison and did not handle position bias. https://arxiv.org/html/2605.28313v1
- **Position flips are large in pairwise mode:** 13.6% re-run flips (B6); 55% AB/BA reversals across a panel (C3).
- **Stock picking by pairs:** `ceta-research/llm-backtest-bench` (MIT, 0 stars) asked four Claude models which of two anonymized stocks (15 metrics each) would return more over 6 months; all scored 52.5-52.7% (CI about +/-1.6) vs 52.0% for a multi-factor heuristic and 50.3% random; "extended thinking and model scale make no difference". In-sample period 2015-2025. https://github.com/ceta-research/llm-backtest-bench
- **Listwise scoring repeatability** (Wu et al., arXiv 2610.01213, Sep 2026): models scoring a whole list were highly repeatable (rank correlation 0.89-0.99 between runs) and closely reproduced by simple frozen linear rules on the inputs; no return difference survived multiplicity correction. https://arxiv.org/pdf/2610.01213
- "Correct Looks Better: Pairwise Comparisons Reveal Accuracy Rankings" (arXiv 2606.09409) — **Unverified** (rate-limited twice). https://arxiv.org/pdf/2606.09409
- **Verdict.** There is no 2025-2026 evidence that pairwise LLM comparisons of *companies* beat absolute, evidence-anchored rubric scores, and the costs are heavy: comparing each of 25 names with 4 neighbours, both orders, is about 100 calls a night, the whole budget. Pairwise judging also concentrates on close pairs, exactly where C4 says judgments carry least signal. **Do not adopt nightly.** At most, a Phase-5 offline experiment on Test 1 filings (same sector, same week) once v1 results exist.

---

## E. Thesis tracking, falsification and forecasting practice

### E1. Thesis trackers in the wild
- **Anthropic financial-services `thesis-tracker` skill:** 3-5 pillars, a dated catalyst calendar, 3-5 "what would break the thesis" risks, a scorecard (pillar, original expectation, current status, trend), and a log asking whether each new development strengthens, weakens or neutralizes a pillar; "track disconfirming evidence as carefully as supporting evidence". It does not pull filings itself. https://mcpservers.org/agent-skills/anthropic/financial-services/thesis-tracker (licence not checked)
- **`psachdev/thesis-drift-monitor`** (MIT, 0 stars, 2026): audits whether each kill criterion is *testable*, with five failure modes: wrong signal (measures share price, not the business), unobservable (no scheduled publisher), wrong level (consolidated figure for a segment claim), doesn't settle it, and timeframe mismatch; plus "bundled claim". A valid criterion needs a specific observation, a scheduled publisher, and a date by which it resolves. https://github.com/psachdev/thesis-drift-monitor
- **FutureSearch, "AI management assessment"** (Nov 2025, updated Mar 2026): LLMs compared S&P 500 managements' promises in ~2020 10-Ks with the latest 10-K. Rough kept-promise rates: cost cuts 85-90%, capital return 75-85%, near-term guidance 70-75%, margin expansion under 50%, long-term revenue growth 30-40%. Descriptive; no return test. https://futuresearch.ai/ai-management-assessment/
- **Strength: Weak** as evidence of returns; **Strong** as design practice (falsifiable claims are standard).

### E2. Forecasting with LLMs
- **Schoenegger, Jones, Tetlock & Mellers, "Prompt Engineering LLMs' Forecasting Capabilities"** (arXiv 2506.01578, 2025): of 38+ prompts, only base-rate-first, frequency-based and step-back prompts showed small, non-robust gains; **Bayesian-reasoning and propose-evaluate-select prompts made Brier scores worse**, a superforecaster-written odds-ratio prompt hurt, and "superforecaster persona" prompts did nothing. https://arxiv.org/pdf/2506.01578 — **Strength: Moderate-Strong** (two studies, multiple-comparison corrections, earlier Claude models).
- **AIA Forecaster technical report** (arXiv 2511.07678): ensembling 10 runs beat 1 (Brier 0.1182 -> 0.1140; median and trimmed mean no better than mean); naive LLM aggregation over-weighted outliers; LLMs hedge toward 0.5 and a fixed Platt "extremizing" step helped (0.1140 -> 0.1076). Matched superforecasters on ForecastBench but trailed liquid markets. https://arxiv.org/pdf/2511.07678 — **Strength: Moderate** (self-reported).
- **"Two Heads Are Better Than One: Aggregating Weaker LLMs"** (Peng et al., arXiv 2609.33257, Sep 2026): learned linear pooling of two weaker forecasters matched or beat the best single one in 11 of 16 groups; more models did not help by itself; *learned* weights mattered. https://arxiv.org/html/2609.33257 — **Strength: Moderate.**
- **What it means here:** (a) do not add persona, Bayesian-update or "superforecaster" language to any prompt; (b) aggregate repeated judge runs by a fixed simple rule (mean/median), never by another model call; (c) LLM scores bunch toward the middle, so "about the same place" will dominate; that is acceptable for a display capped at 5 places and should not be "fixed" by extremizing before the forward track exists; (d) a base rate is better supplied as a computed fact than asked for in words (P5).

### E3. The key opportunity: a faster, better-powered outcome than returns
The spec judges the second opinion only by return ICs, which have SE about 0.06-0.07 on the 300-filing debate sample and are expected to be 0.01-0.04 (EVALUATION-SPEC 4.4). The scores themselves are claims about the *business*, and every claim of "fundamental momentum" or "financial strength" resolves at the next filing, through numbers that `facts.parquet` already holds. Kim-style earnings-direction tests and the A2 finding (MD&A predicts fundamentals and reactions) point the same way. Checking claims against the next quarter's computed facts is free, resolves within about 90 days, and has far less noise than a 21-day return. This is proposal P1.

---

## F. Open-source projects since TradingAgents

| Project | Licence, stars (date seen) | What it is | Copy | Avoid |
|---|---|---|---|---|
| TauricResearch/TradingAgents https://github.com/TauricResearch/TradingAgents | Apache-2.0; about 121.9k stars (README, Nov 10 2026), 125.9k (dev.to snapshot, Dec 10 2026) | v0.2.4 (Apr 2026) added structured-output agents and a **persistent decision log**; v0.5 (Sep 2026) point-in-time integrity across dated data and SEC EDGAR fundamentals; v0.7 (Oct 2026) backtests **scored from the first close after each decision**. Its memory log settles past decisions with realized returns and writes a reflection that the Portfolio Manager reads in later runs. | Point-in-time discipline and first-close-after scoring (the spec already does both; good confirmation). | The reflection memory: feeding realized outcomes back into prompts changes the reader every night, breaks the frozen `v1` prompt and the pre-registration, and invites outcome-chasing. Keep outcomes out of prompts. |
| HKUDS/Vibe-Trading https://github.com/HKUDS/Vibe-Trading | MIT; 39.9k (Dec 10 2026, via dev.to) | One chat agent that calls multi-agent workflows; broad markets. | Nothing specific. | Chat-driven, model-browsing design (the spec forbids model fetching). |
| hsliuping/TradingAgents-CN | Apache-2.0 core + proprietary app layer; 33.2k | A-share web app. | Nothing. | Licence mix. |
| FinStep-AI/ContestTrade https://github.com/FinStep-AI/ContestTrade | Apache-2.0; 680 stars (Oct 2026); arXiv 2508.00554 | "Internal contests" rank data agents' text factors, then belief-driven research agents' proposals. README does not document how contests are scored (unverified). | The idea that each reader/lens should be *scored on realized outcomes* (that is the forward track, P1 extends it to fundamentals). | Picking among agents by recent returns (overfits; contaminates evaluation). |
| flash131307/multi-agent-investment https://github.com/flash131307/multi-agent-investment | MIT; 207 stars | Agents emit signals; a separate math "Decision Hub" decides; the LLM writes explanation only ("cannot change the math"); superlinear (power 1.5) penalty on disagreement between agents. | Confirms the spec's "combine in Python" rule; the agreement weight `a` is the same idea. | Its BUY/SELL output and FinBERT news scoring. |
| psachdev/thesis-drift-monitor (E1) | MIT; 0 stars | Testability audit of kill criteria. | The five failure modes as code checks on falsifiers (P1). | It is module 1 of 7; nothing else built yet. |
| ceta-research/llm-backtest-bench (D) | MIT; 0 stars | Pairwise stock choice from anonymized fundamentals. | The McNemar paired test against heuristic baselines is a good template for P9. | Its in-sample period. |
| anthropics/financial-services `thesis-tracker` skill (E1) | not checked | Pillars, breakers, scorecard. | Field structure for P1. | Its "recommended action (increase, trim, exit)" and conviction fields: advice language, banned on the page. |
| Awesome lists (LLMQuant/awesome-trading-agents, 979 stars, CC0) https://github.com/LLMQuant/awesome-trading-agents | | Also lists SEC MCP servers (sec-edgar-mcp, data-mcp, Equibles) and Claude Code research skills (e.g. xbtlin/ai-berkshire). Not checked individually. | | MCP filing servers: the model never fetches here, so they do not fit. |

---

## G. Claude Code headless for a scheduled pipeline (checked in the official docs, Dec 2026)

Sources: https://code.claude.com/docs/en/headless , https://code.claude.com/docs/en/cli-reference.md , https://code.claude.com/docs/en/errors.md , https://code.claude.com/docs/en/agent-sdk/overview.md , https://agentpatterns.ai/patterns/agent-design/usage-limit-wait-ceiling/

Already right in BUILD-SPEC 6.2-6.3 and confirmed by the docs: check `is_error` (an API error such as a failed sign-in or rate limit leaves `subtype` as `"success"`); check `structured_output` is present ("If a run ends without valid structured output ... the response has no `structured_output` field"); piped stdin is capped at 10 MB; `--json-schema` treats `format` as an annotation only.

New points:
1. **`--bare` cannot be used with the subscription.** The docs: bare mode "doesn't use your claude.ai login, your Console login, or the `CLAUDE_CODE_OAUTH_TOKEN` variable" and needs `ANTHROPIC_API_KEY`. The spec already says "Never `--bare`"; record this as the reason. The docs also say `--bare` "will become the default for `-p` in a future release": **pin the Claude Code version in the preflight log and add a test-plus-runbook note that a future default change would make every call fail as `auth`** (exit 3, already handled).
2. **Unattended retry watchdog.** `CLAUDE_CODE_RETRY_WATCHDOG=1` makes an unattended run wait out a usage limit (backing off up to 5 minutes at a time until the reported reset), with no total cap unless `CLAUDE_CODE_RETRY_WATCHDOG_MAX_WAIT_MS` or `..._MAX_USAGE_LIMIT_WAIT_MS` is set. If the owner ever sets it for another job, this job would hang on a weekly limit instead of writing `logs/.usage-limited` and stopping. **Strip every `CLAUDE_CODE_RETRY_WATCHDOG*` variable (and `CLAUDE_CODE_MAX_RETRIES`) from the child environment** in `llm.py`, and test it with the fake executable's `echo_env` mode. (The secondary source for the watchdog behaviour is agentpatterns.ai, not the official page, whose usage-limit section I could not read past its table.)
3. **`--strict-mcp-config`** skips MCP servers configured in `.mcp.json`, `~/.claude.json` or plugins. The spec denies MCP tools with `--disallowedTools "mcp__*"` but servers may still start and connect. Add `--strict-mcp-config` (with no `--mcp-config`) so no server starts: faster startup and nothing outside the job runs.
4. **`--effort`** (`low` ... `max`) sets reasoning effort per session. Leaving it unset means the user's settings or a default decides it, which can change silently. **Pin effort per stage in `settings.py` (e.g. lenses and support `low`/`medium`, advocates `medium`, judge `high`), pass it on every call, and record it in the registry** with the model aliases. C2 suggests reasoning before scoring helps Claude judges.
5. **`--fallback-model` must never be passed**, and `fallbackModel` in user settings would silently swap the model on overload, breaking the registry's model mapping. The spec already logs `model_observed`; add a rule that a call whose observed model differs from the stage's alias family is a stage failure (or at least excluded from evaluation).
6. JSON output carries `total_cost_usd` and a per-model breakdown (a client-side estimate): log both per call (the spec's `cost_usd`), and use the per-model numbers to compare plan usage of Opus vs Sonnet judges in P4.
7. **Agent SDK vs CLI:** the Python Agent SDK "runs the Claude Code binary" and its docs say third-party products may not offer claude.ai login; keep the CLI subprocess for this personal job. If the screener ever becomes an app offered to others, an API key is needed (consistent with the owner's notes).

Cost of all of G: 0 model calls.

---

## H. Proposals (cost against the ~150-call night)

**P1. Structured falsifiers, checked by code at the next filing, plus a fundamentals-outcome test.** (0 extra calls)
- Change the advocate schema's free-text `what_would_prove_it_wrong` into a structured falsifier: `{metric: enum of computed-fact lines (revenue growth, operating margin, FCF, net debt, diluted shares, dividends, accruals ratio...), direction: "above"|"below", threshold: number that appears in the pack, by: "next_10Q"|"next_10K", text: <=200 chars}`, or `metric: "not_checkable"`. Code gates, from the thesis-drift-monitor failure modes: the metric must be a computed fact (not share price), at the company level unless an entity tag says otherwise, resolvable at the named filing, and the threshold must pass the number check (this also fixes trial finding 11, "falsifier text is unchecked and carried an outside number").
- Have the business-quality lens also return `headline_metrics` (3-6 KPI names management emphasizes in the release/MD&A), stored per vintage. Code compares with the previous vintage and writes a computed fact "metrics no longer highlighted: ..." (A5's "moving targets").
- When the next 10-Q/10-K arrives, code resolves each stored falsifier (held / broken / not resolvable) from `facts.parquet`; log by side. Monitors: broken rate for bull vs bear falsifiers; share "not_checkable".
- Evaluation: pre-register a **secondary "fundamental outcome" test**: does each dimension's score (fundamental_momentum, financial_strength) rank next-quarter change in operating margin, revenue growth and FCF (sector-demeaned) beyond the composite's category scores? Same incremental-IC machinery, outcome from facts. It resolves within ~90 days of each read and needs no prices. Does not enter the hide rule (count it in `variants_count`).
- Page (optional, later): "A point made last quarter about operating margin: it held / it did not hold", code-written, through the word check.
- Evidence: Moderate (design practice is standard; A5, A2 support fundamentals as an outcome).

**P2. Name-only prior read, as a control.** (about 1 Haiku or Sonnet call per new read: about +6 calls on a typical night, +12 at peak; +300 for Test 1's debate sample)
- One call per read with the company name, sector, form and filing date, the rubric, and *no evidence*: "score what you expect the filings to show, or cannot_assess". Logged only, never shown; Q_prior computed by the same combine code (single run, weight 1).
- Log `corr(Q, Q_prior)` as a nightly monitor (alert above, say, 0.6), and add Q_prior to Test 1's controls so the incremental IC measures what the *filings* add beyond the model's prior about the firm. Pre-register before the first Test 1 read.
- Evidence: Moderate (A1's no-data ranking of 0.69 pre-cutoff and 0.25 post-cutoff; A7 says measure rather than mask; v3's Glasserman & Lin on name distraction).

**P3. Randomize dimension order and rubric score-option order per judge run.** (0 calls)
- For each judge run, order the five dimension blocks in `{{RUBRIC}}`, in the instructions and in the schema's `properties` by a seeded permutation (`sha256(ticker|vintage|prompt_version|run)`); in alternate runs also list the score anchors from "+2" down to "-2" instead of "-2" up. Store the permutation in the vintage file. Same for the plain judge.
- Extend the milestone-4 `--bias-check` to report the mean score difference by dimension position. Freeze the scheme before `v1`.
- Evidence: Moderate (C1: criterion-order shifts of 0.2-0.5 points on a 5-point scale and 16-39% top-1 flips).

**P4. A steadier judge: test k = 4 Sonnet runs against 2 Opus runs before freezing v1.** (one-off ~40-60 calls at milestone 4; nightly +2 calls per read if adopted, about +12 on a typical night; or an adaptive variant at about +0.5 calls per read)
- Option A (ensemble): F7 becomes four Sonnet runs, two in each case order, each with its own P3 permutation. Combine per dimension: a dimension is usable when at least 3 of 4 runs score it and their range is at most 1; `combined` = median, `a` = share of runs equal to the median (or 0.5-1 mapped as now). Deciding-point rule unchanged per run.
- Option B (adaptive, cheaper): keep 2 Opus runs; if any dimension is `split` or `one_apart` and that dimension could change `places`, run one more Opus judge in a fresh permutation and take the median of three.
- Decide by measurement on the milestone-4 names: within-order repeat agreement, swap disagreement, position effect, and Opus vs Sonnet plan usage from `total_cost_usd` per model. Pre-register whichever is chosen.
- Evidence: Moderate (B5: k = 3 gives ~70% of ensembling gains and small-model ensembles beat big-model singles; B6: one run matches the long-run verdict ~87% of the time, ~3 runs reach 90%).

**P5. More code-computed facts: text change, accruals, sector percentiles.** (0 calls; a few hundred more pack tokens)
- Text change: Jaccard similarity (and its sector percentile) of this 10-Q/10-K vs the same company's filing a year earlier, whole document and Item 1A separately (A4). Show to the risk lens as a computed fact; add to Test 1 and Test 2 controls.
- Accruals: (net income - operating cash flow), four quarters, over average total assets (`Assets` concept), and cash conversion (OCF/NI), with one rubric line on earnings quality (A6).
- Sector-relative percentiles for revenue growth, operating-margin change, net debt/EBITDA-proxy and share-count change, computed from `facts.parquet` across S&P 500 members as of the filing date (A2). Do not include the composite or category scores.
- Watch the `spearman(Q, composite)` alert after adding percentiles; if it trips, drop the percentiles first.
- Evidence: Moderate-Strong for text change as a signal and control; Moderate for accruals offloading; Weak-Moderate for percentiles.

**P6. CLI hardening from the official docs (section G).** (0 calls)
- Strip `CLAUDE_CODE_RETRY_WATCHDOG*` and `CLAUDE_CODE_MAX_RETRIES` from the child environment; add `--strict-mcp-config`; pin `--effort` per stage and record it in the registry; never pass `--fallback-model`, and fail a call whose observed model is outside the alias family; log `claude --version` with the `--bare`-default warning; log per-model `total_cost_usd`.
- Evidence: Strong (official documentation).

**P7. A cost-matched self-consistency arm in Test 1.** (+2 Sonnet plain-judge calls per debate-sample filing: +600 calls across Test 1, about +2 weeks at 30 filings a night, or run it on the first 150 only for +300)
- On the debate 300, run the plain judge three times (different P3 permutations) and use the median: "plain x3" (7 calls) is closer in cost to the debate (10 calls) than plain x1 (5). Report its incremental IC beside debate and plain; not a hide-rule input.
- Evidence: Moderate (B1 on current Claude models; v3's "debate gains are mostly voting gains").

**P8. Treat upward and downward moves separately in evaluation.** (0 calls)
- Pre-register secondary ICs for names with Q > 0 and Q < 0 separately, and report the 21d return of "moved down" vs "unmoved" names in Test 3. If down-moves carry no information while up-moves do, a later version could cap downward places at a smaller number or require a hard-evidence deciding point (audited figure, computed fact or flag) for a negative score.
- Evidence: Moderate (A1: sold names beat SPY, t = 2.2; v3's Chen & Pu bottom-20 null and Chen, Tang, Zhou & Zhu on bad news priced at once).

**P9. Placebo baseline for the reorder.** (0 calls)
- For Test 1 and Test 3, compute the IC distribution of random reorderings with the same `places` histogram (10,000 seeded permutations) and the "random same-sector, same-week" baseline (A1's recommendation; McNemar-style paired test as in the ceta bench). Report the second opinion's percentile in that distribution beside the IC.
- Evidence: Moderate (A1).

**P10. Not recommended now:** a nightly pairwise/Bradley-Terry tournament among the top 25 (D: ~100 calls a night, no company-level evidence it beats rubric scores, heavy position flips); heterogeneous advocates by tier (breaks equal treatment of bull and bear); rebuttal rounds (B3, B4 and v3 evidence); forecasting personas or Bayesian-update prompts (E2: neutral or harmful); outcome-reflection memory in prompts (F, TradingAgents); verbalized confidence in Q (C5: logged at most).

---

## I. Ranked top 6

| Rank | Proposal | Why it ranks here | Nightly calls (typical / peak) | One-off calls |
|---|---|---|---|---|
| 1 | **P1** Structured falsifiers checked at the next filing + fundamentals-outcome test + "headline metrics" tracking | Turns unchecked text into resolvable claims, fixes trial finding 11, and adds a test that resolves in ~90 days with far less noise than 21d returns; no calls | 0 / 0 | 0 |
| 2 | **P2** Name-only prior read as a control | Without it, Test 1 cannot tell filing-reading from the model's prior about a famous firm, which A1 shows is large | +6 / +12 | +300 (Test 1 debate 300) |
| 3 | **P3** Randomize dimension and score-option order per judge run | Removes a documented 0.2-0.5-point bias the case swap does not touch; free | 0 / 0 | 0 |
| 4 | **P4** Measure, then choose, a k = 4 Sonnet or adaptive-third-run judge | Two runs is the thinnest ensemble; ensembles of 3-4 capture most judge gains, possibly at lower plan usage | +12 / +24 (option A) or +3 / +6 (option B) | ~40-60 at milestone 4 |
| 5 | **P5** Text-change, accruals and sector-percentile computed facts, plus text change as a control | Cheap, well-evidenced signals; the control stops the LLM getting credit for what a 20-line function finds | 0 / 0 | 0 |
| 6 | **P6** CLI hardening (watchdog env, strict MCP, pinned effort, no fallback model) | Official-doc fixes that prevent a hung night, silent model swaps and unrecorded reasoning settings | 0 / 0 | 0 |

Next in line: P8 (up/down split, 0 calls), P9 (placebo, 0 calls), P7 (cost-matched self-consistency arm, +300-600 Test 1 calls).

At peak, adopting P1-P6 with P4 option B adds about 18 calls a night (P2 + P4B), which fits inside the 150-call cap by reading about one fewer name on budget-bound nights; with P4 option A it is about 36, which would cost about three reads on peak nights.

**Changes that need a new registry entry or must land before the pre-registration:** P1 (schema and secondary test), P2 (control), P3 (prompt and schema order), P4 (judge design), P5 (pack contents and controls), P7, P8, P9 (added analyses count toward `variants_count`). P6 touches only `llm.py` and settings, except pinning `--effort`, which belongs in the registry.

## Sources I could not verify
- arXiv 2610.38293 (EPSBench) and arXiv 2606.09409 (pairwise comparisons and accuracy rankings): fetch rate-limited twice; not read.
- SSRN 7441259: abstract page only; look-ahead controls unknown.
- arXiv 2510.03195: abstract only.
- ContestTrade's contest scoring: not documented in the README.
- The retry-watchdog details come from a secondary page (agentpatterns.ai); the official errors page's usage-limit section was beyond what I could read.
- Star counts are as shown on the pages on the dates given and differ between sources for TradingAgents.
