> v6 note: this is the v5 change record, kept for its reasoning. `WHATS-NEW-V6.md` lists what v6 changed; where they differ (for example the call budgets: `TOP25_CALL_BUDGET` is 96 in v6, not 120, and `dashboard_detail.js` is now per-bucket files), the v6 spec files win.

# What's new in v5, and why

For the owner and the builder. v5 keeps every choice the owner made in v4:
- the bull and bear debate sets the second order;
- it shows right away, under an "Early read" label, after one local preview and on the owner's go-ahead (`PUBLISH_VIEW` stays False until then);
- no API key: `claude -p` on the owner's own plan;
- display-only: nothing touches the composite, the published Rank, `signals.json`, `config.yaml`, the engine or the trading bot.

What v5 adds came from four research passes. The research notes are in `research/`, each with its sources and its own list of what it could not verify. **Strength** below is an honest grade:
- **Strong:** large, careful or replicated evidence, or official documentation.
- **Moderate:** one careful study, or several weaker ones pointing the same way.
- **Weak:** small, in-sample or abstract-only evidence.
- **Design:** a judgement about clarity or safety, not a measured effect.

Many changes are "pre-registration" items (marked **PR**). They change what a read contains or how it is judged, so they must be built before the Test 1 registry is committed (BUILD-ORDER.md M10, step 1).

---

## 1. Adopted

### 1.1 Insider line drops planned trades (correction)
- **What.** Form 4 rows marked as Rule 10b5-1 plan trades are dropped from the insider line and counted separately (`dropped_plan`). BUILD-SPEC.md 10.3; built in M2.
- **Why.** v4 said plan trades could only be caught by size and fraction rules. In fact the repo's Form 4 parser already reads the plan checkbox, which has been mandatory since April 2023. Planned sales are scheduled in advance, so they say little about what insiders think now.
- **Strength.** Strong. It is a fact about the repo's code, checked in `research/signals.md` section 6.

### 1.2 What changed since the same filing a year earlier (PR)
- **What.** `text_change.py` computes three things, with no model call:
  - how much the 10-Q or 10-K's wording changed against the same filing a year earlier;
  - which 10-K risk-factor headings were added or removed;
  - whether the 10-Q updated its risk factors.
- **How it is used.** One plain fact line joins the pack and the judge's computed facts. Added risk-factor titles become quotable items. It is also a Test 1 control and a `Q_code` input. It is always described as "what changed", never as predictive. BUILD-SPEC.md 4.6; built in M2.
- **Why.** Firms that change their filings most have done worse, and risk-factor changes carry the most information. Without this, a positive result for the debate could just be rediscovering what a 20-line function finds.
- **Strength.** Mixed in large caps, and said plainly.
  - The original study is strong across all firms.
  - A large-cap study covering 2015-2025 found the effect persisted. Its out-of-sample figures are benchmark-relative and come from an updated version of the same authors' paper, not an independent replication.
  - An unrefereed S&P 500 replication found no whole-document effect and only a marginal risk-factor effect.
  - See `research/signals.md` section 1 and `research/ai-research.md` A4.

### 1.3 Accruals and cash conversion as computed facts
- **What.** Code adds accruals to total assets and operating cash flow over net income to the computed facts, with one rubric line on earnings quality. Operating margin and net debt lines are added too. Sector percentiles are built but off by default. BUILD-SPEC.md 4.5; built in M2.
- **Why.** Models tend to take reported earnings at face value and underweight cash flow. Doing the arithmetic in code rather than in the model's head reduced that sharply in a recent post-cutoff study.
- **Strength.** Moderate on the direction of the bias. Weak on transfer to the models used here, because the study used small open models (`research/ai-research.md` A6).
- **Tension, left open.** `research/signals.md` advises against accruals as a *signal*, because they overlap the quant composite and their return edge has decayed. v5 uses them only so the judge reads the numbers correctly, not as a new signal. The nightly `spearman(Q, composite)` alert watches for the read echoing the composite. The owner or builder may want to revisit this.

### 1.4 Sharper filing flags
- **What.** The flags change in five ways. BUILD-SPEC.md 10.1; built in M2.
  - **Late-filing notices** carry their stated reason, and the read is marked "read this" when the reason is accounting or audit work.
  - **Officer changes** fire only for the CEO, CFO or chief accounting officer.
  - **SEC comment letters** are tagged by topic. Only revenue recognition and non-GAAP letters are marked "read this".
  - **A new `timing_slip` flag** fires when a filing comes noticeably later after quarter end than a year ago.
  - **A keyword scan of 8-K Items 7.01 and 8.01** catches regulator events such as FDA warning letters, recalls, consent decrees and subpoenas.
- **Why.**
  - Late filers keep falling for months, and accounting reasons are the worst.
  - A bare officer-change 8-K is mostly director elections and pay plans.
  - Revenue-recognition comment letters precede insider selling and price drift.
  - Firms that report later than usual tend to have worse news.
  - DexCom's March 2025 FDA warning letter reached EDGAR only as a 7.01/8.01 8-K.
- **Strength.** Moderate for each flag (`research/signals.md` section 4). The flags are shown as risk facts, not predictions.

### 1.5 Official records (new milestone M6)
- **What.** A code-only stage fetches public agency records and shows up to three fixed-template lines per name in an "Official records" block. They are never scored, never in a pack and never a reason to reread. BUILD-SPEC.md 10.5.
- **Sources.**
  - CMS coverage proposals, from the report endpoints only.
  - The Federal Register.
  - openFDA device recalls.
  - The 8-K scan above.
  - CPSC recalls, off until its terms are read.
  - An optional insurer disaster line, off.
- **Why.** On Dec 3, 2026 a Medicare coverage proposal on glucose monitors sent DXCM down more than 15%. It was in no filing and the news check missed it. The CMS Coverage API had it that day. The proposal named no company, so matching is by topic terms as well as names.
- **Strength.** Design, backed by one clear miss (`research/event-feeds.md` section 1). How often such records matter for the top 25 is not measured.

### 1.6 Structured falsifiers, checked at the next filing (PR)
- **What.** Each advocate point's "what would prove this wrong" is now a structured test: a metric from a fixed list, a direction, a threshold and a deadline (next 10-Q or 10-K). Code gates it before it is kept. When the next filing's facts arrive, code marks it held, broken or not resolvable.
- **Headline metrics.** The business-quality lens also lists the 3-6 measures management stresses. Code notes any that disappear from the next release.
- **Where.** BUILD-SPEC.md 10.6, PROMPTS.md 3 and 10.3; built in M3-M5.
- **Why.** Free-text falsifiers could not be checked. In the trials one even carried a number from outside the filing (TRIAL-READS.md finding 11). A structured test turns a claim about the business into something checkable within about 90 days, with no prices. Firms that drift away from the measures they used to stress have done worse.
- **Strength.** Moderate. The design is standard practice. The "moving targets" evidence is from an abstract only (`research/ai-research.md` P1, A5).

### 1.7 Name-only prior read, as a control (PR)
- **What.** One extra call per debate read asks the judge's model what it expects the filings to show, given only the company name, sector, form and date. It sees no evidence. The result, `Q_prior`, is logged, never shown.
- **How it is used.** It feeds a nightly alert when `corr(Q, Q_prior)` goes above 0.6, and it is a Test 1 control. BUILD-SPEC.md 9.8; built in M4.
- **Why.** A recent study had a model rank stock moves with no data at all. It scored 0.69 on periods it had seen and 0.25 after its cutoff. A read about a famous company may partly be what the model already believes. This measures how much.
- **Strength.** Moderate (`research/ai-research.md` A1, P2).

### 1.8 Random rubric order per judge run (PR)
- **What.** Each judge run sees the five parts in its own seeded order. In alternate runs the score scale runs from +2 down to -2. The order is stored, and the milestone-4 bias check reports the position effect. BUILD-SPEC.md 9.7; built in M3-M4.
- **Why.** Judges scoring several criteria in one prompt shift scores by about 0.2-0.5 points on a 5-point scale depending on criterion order. v4 swapped only the case order. The fix costs nothing. In that study, a few random orderings fixed most of the gap for score-option order; permuting criterion order beat a fixed order in only 3 of 12 cells, so the criterion-order part is kept because it is free, not because it is proven.
- **Strength.** Moderate. Several models were tested, but not the ones used here (`research/ai-research.md` C1, P3).

### 1.9 A steadier judge: third run on close calls (PR)
- **What.** By default (Option B), the two opus judge runs stay. A third runs only when a split or one-apart part could change the name's places. If two of the three agree, that value is used (weight 2/3); if all three differ the part stays split. Option A (four sonnet runs) is the alternative.
- **How it is chosen.** Milestone 4 measures both designs on the six trial names: steadiness, split rate and plan usage. Option A is chosen only if it does better at no more cost. The choice is frozen with `v1`. BUILD-SPEC.md 9.1 and 9.6.
- **Why.** Two runs is the thinnest possible ensemble. Most of the gain from repeated judging comes by three or four runs.
- **Strength.** Moderate (`research/ai-research.md` B5, B6, P4). On the trial numbers, two of six reads would need the third run (MU and EG).

### 1.10 Hardened CLI calls
- **What.**
  - Strip the retry-watchdog and max-retries variables from the child environment.
  - Add `--strict-mcp-config`.
  - Pin `--effort` per stage and record it in the registry.
  - Never pass `--fallback-model`, and fail a call whose reported model is from another family.
  - Set `CLAUDE_CODE_DISABLE_MODEL_ACCESS_FALLBACK=1` in the child, and fail a call whose exact model id differs from `PINNED_MODELS` (filled from the CLI's reported model at M3/M4 and recorded in the registry), so an alias that moves to a newer release, or a switch to an older one, cannot mix two judges inside Test 1.
  - Log the CLI version line and the per-model cost estimate.
- **Where.** BUILD-SPEC.md 6.2; built in M3.
- **Why.** These prevent a hung night, a silent model swap and unrecorded reasoning settings.
- **Strength.** Strong for the flags and variables (official documentation). The official environment-variable docs give `CLAUDE_CODE_MAX_RETRIES` a default of 10, capped at 15, and say `CLAUDE_CODE_RETRY_WATCHDOG` raises the default and removes the cap, for sessions meant to wait through long outages; stripping both keeps a 3-hour nightly task ending on a hard stop rather than waiting. Whether the installed CLI has `--strict-mcp-config`, `--effort` and the fallback variable is checked at M3.

### 1.11 Evaluation additions (PR; primary test and hide rule unchanged)
EVALUATION-SPEC.md 4.3, 4.4, 4.7 and 4.8; built in M10.

- **`Q_code`.** A score built by code from text change, risk-factor updates, hard flags and filing delay, with no model and no fitting. The debate must beat it. Strength: Moderate. It costs nothing and closes the gap "does the debate add anything a regex doesn't?" (`research/signals.md` section 10).
- **`Q_prior` and text change as controls.** They are used in a separate secondary variant, so the primary is untouched. Strength: Moderate.
- **Plain x3 arm.** On the first 150 debate filings, the plain judge runs three times and the median is taken. That costs 7 calls, close to the debate's 11-12. In a recent study an exploratory three-draw rule on one model did better than a split team on current models (that rule was not median scoring, so it is not cited for the median), so the debate should be compared with a cost-matched baseline, not only a single plain read. Strength: Moderate (`research/ai-research.md` B1, P7).
- **Up/down split.** Separate ICs for names the read moved up and names it moved down, and in Test 3, moved-down against unmoved. Model "sell" calls have looked especially unreliable in some studies and informative in others. Strength: Moderate (P8).
- **Fundamentals-outcome test.** Do the scores rank next-quarter revenue growth, margin change and free-cash-flow change, sector-demeaned, beyond the quant categories? It resolves at the next filing (partial read-out 2027-01-25, final 2027-03-31), needs no prices and is far less noisy than 21-day returns. Strength: Moderate (P1).
- **Placebo.** The same IC for 10,000 random reorderings with the same score distribution, so a small IC can be judged against chance. Strength: Moderate (P9).
- **`variants_count`.** Now 14. It counts every variant tried, toward the t > 3 hurdle for any later change: debate and plain at 21 and 63 days, both top-quintile ICs, plain x3, `Q_code`, debate with `Q_code`, debate with the prior and text change, the up and down halves, and the two fundamentals tests. The placebo and the raw IC are reported but not counted.

### 1.12 The fuller view
- **What.** The view (BUILD-SPEC.md 13; built in M9) adds:
  - **List and order:**
    - a count line (higher, lower, about the same, not read) and a "since the last read" line;
    - one table in second-opinion order with a Published column;
    - "Why it sits here", which explains each shift with the arithmetic copied from code.
  - **Evidence and agreement:**
    - agreement words beside the related quant category;
    - contested parts shown as two hollow rings;
    - point counts and part tags;
    - quote links that open the filing at the quote where the browser supports it.
  - **Checks and history:**
    - a Dates list and the falsifier watch, with its code-set status;
    - "How firm this read is" (Firm, Mixed or Thin, words only);
    - "What changed since the last read";
    - the "Past reads" ledger, after 10 published nights;
    - the Official records block.
  - **Header:** cut to at most 48 words in every state (with "Early read"), so it meets its own 50-word test; "Tracked since ...; too early to judge" now sits only in "Its own record".
- **Look reference.** `VIEW-MOCKUP.html` shows the look with sample data. It is not code to paste.
- **Why.** v4's two columns made a reader find each ticker twice to see a shift. The new layout puts the published place, the shift and its reason on one line, and keeps evidence first, arithmetic second and doubts third.
- **Strength.** Design (`research/view-design.md`). Five choices are left to the owner, each with a default (OPEN-QUESTIONS.md Q10).

### 1.13 Optional: routine versus opportunistic insiders (M11)
- **What.** It classes each insider from three years of SEC bulk data and logs an opportunistic-sell line for the forward track only. It is built only if the owner asks.
- **Strength.** Strong in the original paper for larger firms, including sells. An unrefereed 2020-2025 study did not reproduce it, and such sells are expected to be rare in large caps (`research/signals.md` section 5).

---

## 2. Not adopted, with reasons

**Ranking and scoring designs**
- **Pairwise / Bradley-Terry tournament among the top 25.** About 100 calls a night, heavy position flips, and no company-level evidence that it beats rubric scores.
- **Piotroski F, Altman Z, Beneish M as new signals.** Already in the composite, or decayed. Adding them would double count inside a reorder of composite leaders.

**Text measures**
- **Loughran-McDonald word lists in anything published.** The licence reads as academic use only.
- **Readability (Fog index).** The evidence links it to volatility, not to returns or fundamentals.
- **Guidance-versus-outcome tracking.** Code cannot compute it reliably, and there is no large-cap evidence.

**Prompt and debate designs**
- **Forecasting personas and Bayesian-update prompts.** Neutral or harmful in recent studies.
- **Reflection memory that feeds past results into prompts.** It would let outcomes leak into later reads and break the evaluation.
- **Rebuttal rounds.** Extra rounds can talk correct agents out of right answers. v4's one blind round stays.
- **Advocates on different model tiers.** This breaks equal treatment of bull and bear.

**Event feeds**
- **CourtListener.** Needs an account token, and the free rate was cut in 2026. It is the owner's account to create.
- **FDA warning-letter page scraping.** It is HTML-only. The 8-K scan and openFDA cover the important cases.
- **regulations.gov, FCC, EIA.** Each needs an API key. A key is the owner's to create, and the coverage gain for the top 25 is small.
- **State utility commission dockets.** HTML only, no feeds, and the terms were not read. 8-Ks and Federal Register FERC notices cover the most important events.
- **PTAB, EDIS, NRC, WARN notices, FINRA short interest.** Low value for the current top 25, keys or terms not verified, or no usable feed.

**Deferred** (possible later adapters, not in v1):
- **SEC litigation releases RSS.**
- **EDGAR full-text search.** It is an undocumented endpoint.
- **DOJ press releases.**

---

## 3. Effect on the nightly call budget

**A full read.**
- A full read is **11 calls**: the prior, 3 lenses, 2 advocates, 2 support checks, 2 judge runs and the plain judge.
- It is **12 calls** when the third judge run is needed. v4 was 10.
- If milestone 4 chooses Option A, it is 13. The start guard uses the design's worst case: a name starts only if 12 calls fit (13 under Option A).
- Official records, text change, flags, falsifier resolution, `Q_code`, the fundamentals index and the placebo make **no** model calls.

**Nightly effect.**
- **Typical night**, about 6 reads: about **+8 to +9 calls** (6 prior calls and 2-3 third runs). This is well inside the 150-call cap.
- **Budget-bound night:** `TOP25_CALL_BUDGET` (120) fits about **10 reads instead of 12**. Names that don't fit wait a night and keep their frozen reads.
- **Peak night:** about **+18 calls**. The 150 cap is unchanged.

**Milestone 4 live step.** About 102-104 calls (v4: 72): about 17 a name for the six trial names, plus a third run where needed.

**Test 1.**
- About **7,250 calls** in all (v4: about 6,500).
  - The debate 300 at about 11.5 each: about 3,450, including 300 prior calls.
  - Plain x3 adds 300.
  - The other ~700 plain reads take about 3,500.
- At 30 filings a night: about 400 calls a night while plain x3 runs (about one week), about 345 for the rest of the debate 300, then about 150.
- Test 1 weeks are heavier: up to about 550 calls on the plain x3 nights (the forward track's up to 150 plus Test 1's about 400). That is plan usage, not the 150 nightly cap, which covers only the forward track.
- Test 1 runs only in the time left after the forward track; filings that don't fit carry to the next night. The read-out date is when the last registered filing is read, not a fixed date. OPEN-QUESTIONS.md Q3 covers the owner's share.

---

## 4. Not verified, to check at build

These are named where they apply, in italics in BUILD-SPEC.md, BUILD-ORDER.md and EVALUATION-SPEC.md.

**CLI (checked at M3)**
- The watchdog and max-retries behaviour is now from the official environment-variable docs; M3 confirms it for the installed version.
- Whether the installed CLI has `--strict-mcp-config`, `--effort` and support for `CLAUDE_CODE_DISABLE_MODEL_ACCESS_FALLBACK`.
- The exact model id each alias resolves to; it is read from the first observed calls into `PINNED_MODELS`, never written from memory.
- The success `terminal_reason` and any helper model the CLI reports.

**Official records (checked at M6)**
- The exact public page each openFDA record should link to, and so its `RECORD_URL_PREFIXES` entry.
- cpsc.gov's and OpenFEMA's terms of use (Q11, Q12).
- The NHC storm file name.
- Whether CMS report rows appear before the public notice.

**The view (checked at M9)**
- How often text-fragment links land on the quote in sec.gov's inline-XBRL pages. A miss opens the filing at the top, which is harmless.
- The `cat_scores` keys the agreement words compare against.
- The mockup's layout in a real browser at 375 px.

**The read (measured at M4)**
- The real third-run rate. Two of six is from hand arithmetic on the trial numbers.

**Evaluation (checked at M10)**
- Whether `facts.parquet` holds three-month values or only year-to-date values for each concept. The fundamentals test derives a fourth quarter by subtraction if needed.

**Research sources**
- Several sources were read only as abstracts or not at all; each research file lists them.
- The two large-cap text-change replications are unrefereed and survivorship-biased.
