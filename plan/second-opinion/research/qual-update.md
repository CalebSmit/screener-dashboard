> Background research note for v6 (written 2026-12-29). The spec files in this folder (BUILD-SPEC.md, INVESTOR-SPEC.md, INVESTOR-PROMPTS.md, BROKER-READ-ONLY.md and the others) win wherever they differ from it.

# v6: update to the qualitative "second opinion" layer

Research and design only, written 2026-12-29. It builds on build spec v5 (`/tmp/v5/build/`, START-HERE.md, WHATS-NEW-V5.md, OPEN-QUESTIONS.md, BUILD-SPEC.md). Nothing here changes the repo. The screener repo (fresh clone, 2026-12-29) has no `second_opinion/` code yet, so every change below is still a spec change, not a code change.

Strength grades follow v5: **Strong** (official docs, or large careful or replicated evidence), **Moderate** (one careful study, or several weaker ones that agree), **Weak** (small, in-sample or abstract-only), **Design** (a judgement, not a measured effect). Every source below was opened in this session unless it is marked **not opened**. Most papers were read as abstracts or through a summarising fetch, not in full. Where the numbers came from the full text, that is said.

Contents:
1. New findings and their effect on v5
2. Resolved verification items
3. How the qualitative layer should feed the paper investor agent (the "investor feed" contract)
4. Ranked v6 changes to the qualitative layer, with nightly call cost
5. What could not be verified

---

## 1. New findings and their effect on v5

v3/v5 already cite several December papers: the look-ahead survey (arXiv 2612.13003), expected returns and LLMs (2612.17923), earnings calls and restatements (2611.01123), the live multi-agent results (2604.17327) and debate versus averaging (2609.29701). I re-opened two of them (2612.13003, 2611.01123) only to check whether they changed anything. They did not. The items below are new to the v5 folder, or have a new consequence.

### 1.1 Look-ahead and contamination controls

**F1. A model's stated or self-reported knowledge cutoff is not a safe start date for Test 1.**
- **Source:** "LLMs Don't Know What They Know: Benchmarking Temporal Self-Knowledge for Financial Backtesting", arXiv 2611.06808, Nov 5, 2026. https://arxiv.org/abs/2611.06808
- **Finding:** The FinDendro benchmark has 2,226 dated US facts from 1999 to 2026: macro series, month-end stock prices and Fed decisions.
  - A frontier model answered 76% correctly but claimed to know only 38%. It answered 61% of the facts it said it did not know.
  - Claims of knowledge persisted up to seven quarters past where measured knowledge ended.
  - Telling the model to answer "as of" a past date removed its claims of knowing, but not its accuracy.
  - The authors recommend finding the knowledge boundary by behaviour, not by self-report.
- **Strength:** Moderate. One benchmark, several models, not the models used here.
- **Effect on v5: changes it.** EVALUATION-SPEC's post-cutoff test starts from the published cutoff. v6 should measure a behavioural boundary once, with no prices shown to any judge, and start Test 1's filing window after the later of the published cutoff and that boundary, plus a margin (recommendation R4).
- **Supporting source:** The survey "Look-Ahead Bias and Point-in-Time Modeling in LLM-Based Financial Forecasting", arXiv 2612.13003 (https://arxiv.org/html/2612.13003v1), says the same: do not treat self-reports as evidence, run cutoff and perturbation tests, and report leakage and performance together. v5's name-only prior read `Q_prior` already covers its "recall probe" item.

**F2. Event-driven LLM agents showed an edge only on memorised outcomes.**
- **Source:** "The Only Edge Was Memorized in Training: LLM Trading Agents Around Earnings and Bad News", arXiv 2611.22177, Nov 18, 2026. https://arxiv.org/abs/2611.22177
- **Finding:** The study used 598 earnings announcements and 409 bad-news drops in large US stocks, with inputs cut at the decision close, each run with and without the company name.
  - No agent beat the simple bets.
  - Before earnings, the agents mostly bought, and earned what buying every announcement earned.
  - After bad news, one agent called almost every drop an overreaction.
  - Given only the ticker and dates, one model predicted the direction of 59.2% of announcements before its cutoff and 53.3% after it.
- **Strength:** Moderate. One author; large-cap, look-ahead-free design.
- **Effect on v5:** None on the reading itself. v5 keeps prices out of every prompt, and `Q_prior` measures name-only recall. It matters for the investor agent: compare it against "buy everything" baselines, and never let a model call a dip an "overreaction". It also supports the shadow-book design in section 3.6.

**F3. Unrecorded pipeline choices change LLM-extracted disclosure variables.**
- **Source:** "From Prompt to Variable: How Acceptance, Section, and Label Rules Shape LLM-Extracted Financial Disclosures", arXiv 2611.37293, Nov 30, 2026. https://arxiv.org/abs/2611.37293
- **Finding:** The study replayed stored responses on 15,600 10-Ks from 2000 to 2025.
  - **Acceptance rule:** all-or-nothing acceptance (one failed companion output drops the record) favoured short, recent filings. Accepting outputs separately raised common-sample coverage from 77.6% to 98.6%.
  - **Sections and labels:** adding Business and MD&A to Risk Factors, and counting a residual label, raised measured incidence from 33.7% to 89.4%.
  - **Downstream effect:** section and label choices reversed the signs of regression coefficients in all four model configurations.
- **Strength:** Moderate. One author, large sample.
- **Effect on v5: small, and a pre-registration item.** v5's gates are "all-or-nothing" in places:
  - when the advocate gate leaves no points on either side, every dimension becomes `cannot_assess`;
  - a failed falsifier sets `falsifier: null`, but the point is still kept.
  
  The Test 1 registry should record the acceptance rules, the sections read and the label sets beside the prompts. It should also report the share of reads dropped by each gate, split by filing length and age, so a gate that quietly favours short filings is visible (recommendation R8).

### 1.2 The bull, bear and judge design

**F4. Several "independent" LLM signals share one bullish bias.**
- **Source:** "Unanimously Bullish: Correlated Bias Among Independent LLM Trading Signals, and Why Per-Call and Portfolio Scoring Disagree", arXiv 2611.38503, Dec 1, 2026. https://arxiv.org/abs/2611.38503
- **Finding:** The study used a live ledger of daily calls on large US stocks from three models by three vendors.
  - When all three called the same stock, 95.6-97.0% of the calls were Buys.
  - Their errors correlated at rho = 0.96, so the three acted as about 1.03 effective voters.
  - Majority accuracy was 59.9%, against 64.9% if the voters had been independent.
  - Per-call scoring and portfolio scoring gave opposite verdicts on the same policy.
- **Strength:** Weak to Moderate. All rules were in-sample, and most of the edge came from two stocks.
- **Effect on v5:**
  - **Supports what v5 already does:** blind bull and bear advocates with equal treatment, the `bear_conceded` monitor, and the up/down IC split.
  - **New, at no call cost:** a **skew monitor**. Each night, log the share of read names with `q > 0`, the share moved up versus moved down, and the bull/bear share of the judges' "better supported" side. Alert when more than 80% lean one way over 20 reads (R6).
  - **For the investor agent:** score its log both per decision and as a book (section 3.6).

**F5. Rubric wording defects, more than the number of judges, drive judge error.**
- **Source:** "Rubric-as-a-Variable: A Large-Scale Controlled Study of Rubric Design Properties and LLM-Judge Reliability", arXiv 2612.22475, Dec 14, 2026. https://arxiv.org/abs/2612.22475
- **Finding:** The study covered 4,875 items, nine LLM judges and five annotators. Rewrites that bundle several criteria into one ("compounding"), make a criterion subjective, or remove its context changed 4.4, 7.3 and 3.0 percentage points more verdicts than a paraphrase did. Compounding and coarsening nearly doubled the error against humans. Judges' errors are correlated, so a majority of nine judges removed only about 50% of their disagreement with humans, against 82-89% if their errors were independent.
- **Strength:** Moderate. It is large and controlled, but the tasks are Chinese-language and not financial.
- **Effect on v5:**
  - **Supports v5:** Option B (two runs, plus a third only on close calls) over adding runs, because more runs do not remove shared error.
  - **Adds a pre-registration item:** audit the five rubric anchors in PROMPTS.md for compound criteria. Write each anchor as one checkable property, keep the five dimensions, and do it before `v1` is frozen (R7).

**F6. Judging each criterion in its own call was slightly better, but not significantly, and cost about 3x the input.**
- **Source:** "Criterion-Level LLM Judging Improves Human Alignment in Enterprise Evaluation", arXiv 2612.24087, Dec 15, 2026. https://arxiv.org/pdf/2612.24087 (numbers read from the full PDF)
- **Finding:** Per-criterion judging scored question-level agreement of 0.911 and 0.939 for the two judges, against 0.888-0.921 for the other three methods. No pairwise difference was significant (McNemar p = 0.25 and 1.00; Friedman p = 0.73 and 0.22). Per-criterion judging used 3.1 times the input tokens.
- **Strength:** Weak. Small, with no significant difference.
- **Effect on v5:** none. Keep one judge prompt for all five dimensions with a permuted order; do not move to five calls per run.

**F7. A calibration fix for judge bias exists, but it needs labelled data.**
- **Source:** "A Calibrated LLM Judge Is a Better Judge: Mitigating Bias in LLM-as-a-Judge" (CaLLM), arXiv 2610.18108. https://arxiv.org/pdf/2610.18108v1
- **Finding:** Calibrating the judge's confidence after the fact (multicalibration) cut the position, verbosity and family biases by a median of 46-64%. It needs labelled calibration data and embeddings from a model whose internals can be read.
- **Strength:** Moderate.
- **Effect on v5:** none now, because there are no labels. If the fundamentals-outcome test (EVALUATION-SPEC 4.x) ever yields enough resolved outcomes, it could serve as labels. That is a far-later idea, not v6.

### 1.3 Reading filings for equity selection

**F8. An LLM's judgement on filings can be distilled into a cheap classifier (S&P 500, in production).**
- **Source:** "SWELL: Distilling LLM Judgment of Corporate Disclosure into Persistent Equity Characteristics", arXiv 2612.11667, Dec 8, 2026. https://arxiv.org/abs/2612.11667
- **Finding:** An LLM labels a small sample of passages against a plain-language intent. A light classifier on frozen embeddings then labels the rest of the filings with no further model calls.
  - It came closest to the full LLM reading on 15 of 16 intents.
  - It beat embedding search on 61 of 67 production intents.
  - About half of each characteristic's variance lies outside the usual style and sector factors.
  - There are no return results, and no look-ahead controls are described.
- **Strength:** Weak for returns (none are reported). Moderate for "a cheap distilled reader can match the full reader on labelling".
- **Effect on v5:** none in v6. It is a possible later way to extend some lens findings to the whole S&P 500 without calls, but only after Test 1 shows the reads carry value.

**F9. The text of 8-Ks carries information about future sales, not only returns.**
- **Source:** "Accounting for News", arXiv 2611.36771, Nov 30, 2026. https://arxiv.org/abs/2611.36771
- **Finding:** The study used ten years of 8-K filings.
  - The text accounts for 5.5% of the event-day return variance.
  - That text-explained part carries 28% of the comovement between event-day returns and next-year sales growth, including sales from quarters that began after the filing.
  - Later drift is small and mostly in smaller firms.
- **Strength:** Weak to Moderate. Abstract only; no large-cap split or look-ahead details.
- **Effect on v5:** none on the read. It supports two things already planned or proposed here: v5's fundamentals-outcome test, and treating 8-K events for held names as worth an alert (section 3).

**F10. A team of agents, each reading one report type, beat a single agent, but simple momentum beat them all.**
- **Source:** "Benchmarking LLM Trading Agents on Multimodal Financial Data", arXiv 2612.01126, Dec 2, 2026. https://arxiv.org/abs/2612.01126
- **Finding:** Seven US stocks, 2021-2025, with transcripts among the ten report types.
  - The team beat the single agent for all ten models.
  - 20-day momentum beat all 11 configurations before costs.
  - Adding a transcript changed 106 of 413 actions in one model's runs, and only 42 of those switches helped.
  - The period overlaps the models' training data.
- **Strength:** Weak. Seven stocks, period inside the training window.
- **Effect on v5:** none. It is mild support for v5's separate lenses feeding a combine step.

**F11. Event tags on 8-Ks can be grounded in quoted passages, and a second grading pass makes their quality score trustworthy.**
- **Source:** "Grounded Event Extraction from SEC 8-K Filings with a Fine-Grained Taxonomy", arXiv 2607.08346, Jul 2026. https://arxiv.org/abs/2607.08346 (missed by v5)
- **Finding:** The study tagged 292,984 8-Ks from 2022 to 2026 with 119 event types. Each tag must cite a passage, matched by fuzzy n-grams. A dedicated second pass grades each passage. Precision rose with that grade, from 12% to 96%, and the score was well calibrated only when it came from a separate pass. SEC item codes lump routine changes together with major ones.
- **Strength:** Moderate, from a large sample, but the precision was judged by an LLM.
- **Effect on v5:** none needed. It supports v5's separate support-check pass and its narrowing of officer-change 8-Ks. The released tags have no stated licence, so do not use them.

**F12. LLM text signals from news and earnings releases survive the cutoff but fade fast in large firms.**
- **Sources:** "Expected Returns and Large Language Models", arXiv 2612.17923 (https://arxiv.org/abs/2612.17923); "Do Large Language Models Chase Trends? ...", arXiv 2612.04972, Dec 4, 2026 (https://arxiv.org/abs/2612.04972).
- **Findings:**
  - **2612.17923** (re-opened): textual surprise in earnings releases predicts drift beyond the numbers, and news continuation lasts longer in smaller firms.
  - **2612.04972** (new): 32,527 look-ahead-free daily index forecasts from five models.
    - The forecasts extrapolated the latest daily return in 41 of 45 cells, although the realised coefficient was negative.
    - Stated 80% intervals covered only 57-67% of outcomes.
    - No setup beat a no-change forecast.
    - Bearish turns came 5-21 trading days after market peaks.
- **Strength:** Moderate.
- **Effect on v5:** none on the reading. v5 already shows no prices to any model, and its fundamentals-outcome test does not depend on short-horizon prices.
- **Effect on the investor agent:**
  - Never ask a model for a price or return forecast, or for an interval.
  - Keep price history out of model prompts; any price rule must be code.

### 1.4 Earnings call transcripts: is there a free, terms-compliant source?

**There is no free, terms-compliant way for this job to fetch full earnings call transcripts automatically.** What was checked:

| Source | Terms or limits found | Usable here? |
|---|---|---|
| The Motley Fool (free transcripts on fool.com) | Its Terms of Use, Section 8, forbids "any automated means, including ... agents, robots, scripts, or spiders, to access, monitor, copy or harvest data". Section 7 allows one copy for personal non-commercial use and forbids scraping or abstracting. https://www.fool.com/legal/terms-and-conditions/fool-rules/ | **No** |
| Alpha Vantage transcript endpoint (free key) | "Personal, non-commercial use" only. Commercial use includes letting "individuals or entities other than User ... access information directly or indirectly" (2(a)(iii)), so anything on the public site counts. A key is the owner's to create. https://alphavantage.co/terms_of_service | **Not for the public page.** For the private log it would need the owner's own key and their reading of the terms, so it stays off |
| API Ninjas, EarningsCalls.dev, Finnhub | A comparison guide says API Ninjas needs a free key with unstated terms; EarningsCalls.dev free tier gives only a ~250-character preview; Finnhub's transcript endpoints are premium. https://qveris.ai/guides/free-earnings-transcripts-api | **No** (paid, a preview only, or terms unread) |
| Seeking Alpha and similar | Paywalled (listed in search; **not opened**) | **No** |
| **SEC EDGAR 8-K exhibits** | Public filings, under the access rules the repo already follows. Some companies furnish prepared remarks, CFO commentary, shareholder letters or slides as EX-99.2/99.3 to the Item 2.02 8-K. How often S&P 500 companies do this was **not measured**. One sample EX-99.2 opened was a business-update deck as images only, with no text (https://www.sec.gov/Archives/edgar/data/2007191/000200719126000004/q4update.htm). | **Yes**, where the text exists |

- **Effect on v5:** add a code-only rule to take the text of EX-99.2 and later exhibits from the Item 2.02 8-K when the exhibit's description or first 2,000 characters match `prepared remarks|CFO commentary|shareholder letter|letter to shareholders|supplemental|transcript`. Image-only exhibits stay out, and the new text is marked as a data gap.
- **Pre-registration:** this changes pack content, so it is a pre-registration item (R5).
- **Quoting:** the text can be quoted under a new speaker value, `prepared_remarks`. Any Q&A part must be kept apart, because analysts' words are not the company's.
- **Evidence for the call itself:** there is still no out-of-sample large-cap evidence that call text adds value. Restatement prediction gained nothing from it (2611.01123), and adding a transcript was mixed in F10.

---

## 2. Resolved verification items

### 2.1 Claude Code CLI flags (official docs, read 2026-12-29)

**Sources:**
- CLI reference: https://code.claude.com/docs/en/cli-reference (also as `.md`)
- Environment variables: https://code.claude.com/docs/en/env-vars (and its `.md` copy)
- Model configuration: https://code.claude.com/docs/en/model-config

| Item | Documented? | What the docs say, and what it means for v5 |
|---|---|---|
| `--strict-mcp-config` | **Yes** | It skips MCP servers from `.mcp.json`, `~/.claude.json` or plugins and loads only those passed with `--mcp-config`. **New detail:** "Claude Code can still load the built-in `claude-artifacts` server ... unless artifacts are turned off." v5's `--disallowedTools "mcp__*"` removes its tools from the model's context, so v5 is still sound. M3 should confirm it (R1's init-event check). |
| `--effort` | **Yes** | Options are `low`, `medium`, `high`, `xhigh`, `max` and a special mode; the levels available depend on the model. It overrides the `modelSettings` and `effortLevel` settings for the session. **But the model-config page gives the precedence order: (1) the `CLAUDE_CODE_EFFORT_LEVEL` environment variable, (2) a level picked in the session, (3) `--effort`, (4) settings.** If that variable is set on the PC, it silently overrides v5's pinned per-stage effort. **v5 gap: add `CLAUDE_CODE_EFFORT_LEVEL` to the child environment's DROP list.** |
| `--json-schema` | **Yes**, print mode only | "Claude Code exits with an error on an invalid schema and accepts the `format` keyword as an annotation without client-side validation." v5 already bans `format`. |
| `--tools` | **Yes** | `""` disables all built-in tools. "The flag doesn't affect MCP tools; to deny those too, use `--disallowedTools "mcp__*"`." The EndConversation tool is removed by `""` "only when no MCP tools remain". v5's combination of flags meets that. |
| `--disallowedTools` | **Yes** | `"mcp__*"` removes every MCP tool from context; `"*"` removes every tool. |
| `--system-prompt-file` | **Yes** | "Load system prompt from a file, replacing the default prompt." No print-mode restriction is stated. |
| `--no-session-persistence` | **Yes**, print mode only | "Some session files are still saved to disk": the transcript is not written, but some files are. v5 deletes its temporary workdir at the end of the run; the CLI's own config folder may still hold files. Harmless. |
| `--fallback-model` | Yes | It overrides the `fallbackModel` setting. v5 never passes it, so **a `fallbackModel` chain in the user's own settings still applies on overload.** v5's exact-model check catches the swap, but only after the call is spent. M3 should read the user settings, record whether `fallbackModel` is set, and if so tell the owner (that is their settings file, not this job's to change). |
| Model-access fallback variable | **Yes**: `CLAUDE_CODE_DISABLE_MODEL_ACCESS_FALLBACK` | "Set to `1` to stop Claude Code from switching to a model that it picks when your provider refuses the session's model." **It requires a minimum CLI version stated on the env-vars page.** M3 must compare `claude --version` with that minimum, not only `--help`. |
| Refusal fallback (new) | **Yes**: `CLAUDE_CODE_DISABLE_REFUSAL_FALLBACK` | "Set to `1` to turn off the automatic model switch when a safety classifier flags a request." v5 relied on the docs' statement that `-p` mode ends with a refusal. The model-config page now states that only for the "Ask each time" setting, and is silent on the default in `-p`. **Add `CLAUDE_CODE_DISABLE_REFUSAL_FALLBACK=1` to the child environment.** |
| Alias redirection (new) | **Yes**: one `ANTHROPIC_DEFAULT_<FAMILY>_MODEL` variable per alias | Each sets "Model ID that the ... alias resolves to". If any is set on the PC, the aliases point elsewhere and every call fails `model_mismatch`. **Add the three to the DROP list.** The docs also say "Aliases update over time. To pin a model version, use its full name." **Optional v6 change:** once `PINNED_MODELS` holds the observed ids (M3/M4), pass the full id to `--model` instead of the alias. The exact-model check stays as a second guard. |
| Retry variables | Yes | `CLAUDE_CODE_MAX_RETRIES` defaults to 10 and is capped at 15; `CLAUDE_CODE_RETRY_WATCHDOG` "keeps retrying 429 and 529 capacity errors". There are also `..._MAX_WAIT_MS` and `..._USAGE_LIMIT_RECHECK_MS` variants, all caught by v5's prefix strip. **v5 confirmed.** |
| `--bare` | Yes | It skips CLAUDE.md, hooks, skills and MCP. It is still unsuitable here: v5 says bare mode needs an API key, and the reference row did not restate the sign-in point. v5's choice stands. |
| Other flags v5 might use | `--max-turns` (print mode, no limit by default), `--max-budget-usd` (a client-side estimate, can pass the cap), `--restricted` (removes command and code tools; loads only managed settings and `--settings`) | None is needed. `--restricted` is not adopted: v5's `--tools ""` already removes every built-in tool, and restricted mode changes which settings load, which is untested with a subscription sign-in. |

Two notes on scope:
- **Subprocess sign-in:** a `claude -p` run inside another Claude Code session's hook or Bash command "doesn't inherit `CLAUDE_CODE_OAUTH_TOKEN`". This matters only if the investor agent, as a Claude Code session, were to launch the second-opinion job as a child. It should not: the scheduled task runs the job, and the agent only reads files.
- **Version numbers** for every flag and variable are on those pages. They are left out here on purpose. M3 copies them into `settings.py` from the docs on the day it runs.

### 2.2 CMS Coverage API report endpoint

**Result: it works.** One fetch of `https://api.coverage.cms.gov/v1/reports/local-coverage-proposed-lcds` returned valid JSON. The copy came from the fetch tool's store, stamped 2026-12-27 09:56 UTC; this session's own shell cannot reach the host.
- `meta.status` was `{"id": 200, "message": "OK"}`, with no licence note.
- 97 rows, each with the 12 fields `document_id`, `document_version`, `document_display_id`, `document_type`, `note`, `title`, `contractor_name_type`, `updated_on`, `updated_on_sort`, `effective_date`, `retirement_date`, `url`.
- `DL33822` "Glucose Monitors" (version 13, `updated_on` 11/24/2026) is still listed. This matches v5's DXCM replay fixture and its note that `updated_on` comes before the public posting.

### 2.3 CPSC terms of use (open question Q11)

**Result: no terms of use, licence, key or rate limit was found for the Recall API. Partly resolved.**

What was read:
- **The API information page** (https://www.cpsc.gov/node/5808, the same page as the URL v5 could not fetch) says only "The information is publicly available to consumers and businesses as well as software and application developers". It shows `https://www.saferproducts.gov/RestWebServices/Recall?...` with XML or JSON output.
- **The programmer's guide** (https://www.cpsc.gov/s3fs-public/RecallRetrievalWebServicesProgrammersGuide20180917.pdf) has no terms. It says the service is "available to the general public" and lists 23 valid parameters: RecallID, RecallNumber, RecallDateStart, RecallDateEnd, LastPublishDateStart, LastPublishDateEnd, RecallURL, RecallTitle, ConsumerContact, RecallDescription, ProductName, InconjunctionURL, ImageURL, Injury, Manufacturer, Retailer, Importer, Distributor, ManufacturerCountry, UPC, Hazard, Remedy, RemedyOption, plus `format`.
- **The guide's own sample code** uses `DateEnd` and `RecallFirm`, which are not on the list. This confirms that v5's parameter guard is needed.
- **CPSC's site Disclaimer** (https://www.cpsc.gov/Regulations-Laws--Standards/Miscellaneous/Disclaimer) covers only accuracy ("no express or implied guarantees") and external links. There is no reuse or automation rule.

What it does not cover:
- **SaferProducts.gov's API key:** that site's FAQ (https://www.saferproducts.gov/FAQs/FrequentlyAskedQuestions11) requires a free application key, but only for the separate incident-report database. The Recall API needs no key.
- **The general site-policies page:** it could not be found or opened here.
- **Archived saferproducts.gov terms:** the only copy found (2012) had no readable text.

**Recommendation:** keep v5's default, adapter built and off. At M6, show the owner these findings. Turning it on stays their decision. It needs no account, so it remains a one-word yes.

### 2.4 OpenFEMA terms (open question Q12)

**Result: resolved.**
- **Source:** https://www.fema.gov/it/about/openfema/terms-conditions, a language copy of the terms page v5 could not fetch.
- **Terms:**
  - Cite the endpoint "including the version", preferably by URL, with the access date (and preferably the time).
  - State: "This product uses the Federal Emergency Management Agency's OpenFEMA API, but is not endorsed by FEMA."
  - No FEMA or DHS logos without written permission.
  - Do not modify or misrepresent the content while naming FEMA as its source.
  - The data comes "as is".
  - No key or registration is required, and no rate limit is stated.
- **Effect on v5:** if Q12 is ever turned on, the credit line under the view must use that exact sentence plus the endpoint URL with its version and an access date. The `catastrophe.py` template therefore needs the credit text in `settings`, and the word check must not mangle it. That would be a fixed credit, excused like the GDELT credit. Default stays off.

### 2.5 The NHC storm file name

**Result: resolved.** The file is `https://www.nhc.noaa.gov/CurrentStorms.json`.
- **Sources:** NWS notice PNS 19-16 (https://www.weather.gov/media/notification/pdf2/pns19-16tropical_cyclone_json.pdf), which introduced it experimentally in 2019, and SCN 20-25 (https://www.weather.gov/media/notification/pdf2/scn20-25tropical_javascrpt.pdf): "Effective on or about May 15, 2020, the Tropical Cyclone ... JSON file ... will transition to operational status."
- **Format:** the field reference (https://www.nhc.noaa.gov/productexamples/NHC_Tropical_Cyclone_Status_JSON_File_Reference.pdf) says the root object has one attribute, `activeStorms`, which is an empty array when no storms are active.
- **Terms:** NOAA content is public domain, as v5 already notes.
- **Not checked:** whether the name has changed since 2020. This shell cannot reach nhc.noaa.gov; M6's live check confirms it.

---

## 3. How the qualitative layer should feed the paper investor agent

### 3.1 Principles

1. **One-way, file-based and private.**
   - The second-opinion job writes `data/investor_feed/feed.json` and `data/investor_feed/alerts.jsonl`, both gitignored and never published.
   - The investor agent only reads them.
   - The only thing flowing back is a follow list of tickers (3.4).
   - The feed is never read by the trading bot repo or by anything that can place an order. Extend v5 invariant I1 to name the feed, and add a test that `screener-bot` paths never appear in feed code. This keeps the owner's hard limit: a paper book only.
2. **Nothing about the paper book reaches a prompt.** Positions, sizes, profit and loss, the agent's decisions and its grades never enter any second-opinion pack or prompt. Otherwise outcomes would leak into the reads, break the frozen `v1` prompts and the Test 1 pre-registration, and invite outcome-chasing; v5 rejected reflection memory for this reason.
3. **Model-written fields stay frozen and carry their age.** Code-only fields (flags, records, insider, falsifier status) are refreshed every night, as in v5.
4. **The read is unvalidated until Test 1 reads out.** The feed says so in a field. The agent uses it only in the limited, pre-registered ways set out in 3.5.
5. **Held names can drop out of the top 25,** so the layer must keep following them (3.4).

### 3.2 Freshness and timing

- **Order of a night:** the evening job runs at 21:15 and reads the list published by that day's 02:00 run. The investor agent runs after the next 02:00 data run. Its quant inputs are therefore one run newer than the qualitative reads.
- **Code-only refresh before the agent:** add a `python -m second_opinion feed --refresh-code` step at the start of the investor's run, with no model calls. It re-pulls SEC submissions for followed names (about 25-45 requests, cached) and the event sources, recomputes flags, records and falsifier status, and rewrites `feed.json` and `alerts.jsonl`.
- **Freshness rules the agent applies** (fields in 3.3):
  - Code fields older than 30 hours count as "not checked".
  - A read with `newer_filing_since_read: true` is **stale**: no new buy or add rests on it until it is reread. A hold is allowed.
  - A name that entered tonight's quant list but has no read has `read.state: "not_read_yet"`. The agent treats it as quant-only.
  - `results_due_within_days <= 3` is shown as is. The read predates those results.

### 3.3 The contract: `feed.json` (schema 1)

```json
{
  "schema": 1,
  "generated_at_utc": "2026-12-30T08:05:11Z",
  "mode": "evening | code_refresh",
  "second_opinion_run_id": "2026-12-29T2115-...",
  "quant_source_run": {"run_id": "...", "run_timestamp": "..."},
  "prompt_version": "v1",
  "eval_status": "unvalidated",                  // "unvalidated" | "test1_passed" | "test1_failed_hidden" (from EVALUATION-SPEC hide rule)
  "stopped_early": null,
  "monitors": {"share_q_positive_last20": 0.62, "moved_up": 7, "moved_down": 5, "skew_alert": false,
               "model_mismatches": 0},
  "names": {
    "XYZ": {
      "followed_as": ["top25"],                  // any of "top25", "rank26_30", "held", "watch"
      "published_rank": 4, "second_opinion_place": 6, "shift": -2,
      "read": {"state": "read", "vintage": "...", "read_at_utc": "...", "early": true,
               "filings_read": [{"form": "10-Q", "filed": "2026-11-05", "accession": "..."}]},
      "q": 0.19, "a": 0.8, "usable_dims": 5,
      "firm": "mixed",                           // firm | mixed | thin (BUILD-SPEC 13.3)
      "dims": {"business_quality": {"status": "agreed", "combined": 1.0, "quant_agreement": "same"},
               "risk_red_flags": {"status": "split", "combined": null, "quant_agreement": "no_read"}},
      "contested_dims": ["risk_red_flags"],
      "thesis_seed": {
        "bull": [{"point_id": "P1", "dim": "financial_strength", "claim": "...", "source_label": "...",
                  "url": "https://www.sec.gov/...", "cited_by_judge": 2, "falsifier_id": "XYZ-v-P1"}],
        "bear": [ ... ],
        "pre_mortem": ["...", "...", "..."]
      },
      "falsifiers": [{"falsifier_id": "XYZ-v-P1", "side": "bull", "dim": "financial_strength",
                      "metric": "operating_margin", "direction": "below", "threshold": "18.0",
                      "by": "next_10Q", "status": "pending", "status_changed_utc": null,
                      "value": null, "resolved_accession": null}],
      "flags": [{"code": "late_filing", "level": "hard", "filed": "...", "read_this": true, "first_seen_utc": "..."}],
      "records": [{"source": "cms_coverage", "kind": "coverage_proposal", "first_seen_utc": "...",
                   "in_filings": "no", "url": "https://..."}],
      "insider": {"window_days": 90, "open_market_buys": 0, "open_market_sales": 3, "sale_value_usd": 1840000},
      "news": {"date": "...", "category": "regulatory_or_legal", "already_in_filings": false},
      "what_changed": {"since_utc": "...", "dims_changed": ["capital_allocation"], "points_added": 1,
                       "points_dropped": 2, "shift_change": -1, "new_flags": [], "new_records": [],
                       "falsifier_changes": []},
      "freshness": {"code_fields_as_of_utc": "...", "model_fields_as_of_utc": "...",
                    "newer_filing_since_read": false, "next_results_date": "2027-01-28",
                    "results_due_within_days": null},
      "data_gaps": ["judge: debt maturities by year not in the excerpts"]
    }
  },
  "not_read": {"ABC": "budget_skipped", "DEF": "no_cik"}
}
```

**Rules on the fields:**
- **Where they come from:** every field is copied or derived by code from `latest.json`, the frozen vintage files, `falsifiers/{T}.jsonl` and `events.jsonl`. **No new model call writes the feed.**
- **Thesis seeds are not a new model output.** Code picks the verified bull and bear points (at most 3 a side) by `cited_by_judge`, then dimension weight, then point id, and copies the pre-mortem. The agent writes its own thesis from them. A separate "thesis writer" call is not added, because it would be one more unverified layer of text.
- **Never in the feed:** the prior read, the plain judge, the order of the judge's runs or any raw model text that failed a gate (I9).
- **Not word-checked:** the feed is private, so the advice-word check does not apply. The agent's decision log is private too. If anything from the feed is ever shown on the site, it goes through the existing page pipeline and its checks.

### 3.4 Follow list (the only input from the agent): `data/investor_feed/followed.json`

```json
{"generated_at_utc": "...", "names": [{"ticker": "XYZ", "reason": "held"}, {"ticker": "QRS", "reason": "watch"}]}
```

**What the job reads from it:**
- Tickers and a reason only: never sizes, prices, decisions or results.
- The job caps the list at `FOLLOW_MAX = 20` names outside ranks 1-30. Held names come first, then watch names in file order. Names over the cap are refreshed by code only.

**What followed names get:**
- **Every night, at 0 calls:** the code-only refresh of step A of BUILD-SPEC 7.2 (submissions, filings and flags; v5 builds it for 30 names), plus stage A2 (official records), stage B (insider line, facts and falsifier resolution) and the freshness fields. Each new name also needs an `event_entities.yaml` entry. Until the owner's Claude Code session adds one, the name shows "not set up" in records.
- **A full read**, with the same frozen prompts so reads stay comparable, only when:
  - a new 10-Q, 10-K or Item 2.02 8-K vintage appears, or
  - a hard flag appears since the last read, and
  - the last read is at least `REREAD_MIN_DAYS` (7) old.

**Where followed reads go and do not go:**
- They are **not** shown on the public page, which keeps the top 25 only.
- They are written to a private `followed/` subfolder of `data/second_opinion/` and to the feed.
- They join the forward track **only** if the evaluation spec adds them under a new registry entry. Until then they are logged as `followed_only` and excluded from Test 1 and the hide rule, because the follow list is chosen by the agent and is not a random sample.

### 3.5 What the agent should consume, and how (proposal for the investor spec)

These are proposals for the investor-agent spec, which another document owns. They are kept fixed until Test 1's hide-rule result.

| Feed output | Freshness needed | Proposed use by the paper agent |
|---|---|---|
| `flags` (hard), `records`, `falsifier_changes` with `broken` | Same night (code refresh) | A **review trigger**: the log must carry an explicit hold, trim or sell decision with its reason that night. Never an automatic sell on this alone. |
| A bull falsifier `broken` on a held name | Same night | A review trigger, plus no adds until the name is reread. |
| A bear falsifier `held` (the bear's test failed to happen) | Same night | Information only. |
| `q`, `shift`, `firm` | Frozen read; not stale | **Size tilt only**, within a fixed band (for example ±20% of the base size), and only when `firm != "thin"` and `eval_status` is `unvalidated` or `test1_passed`. When `test1_failed_hidden`, the tilt is 0. |
| `contested_dims` / `split` | Frozen read | Lowers conviction: no tilt above the base size while two or more dimensions are contested. |
| `thesis_seed`, `pre_mortem` | Frozen read | Inputs to the agent's own per-position thesis and its sell and add triggers. Each trigger should cite a `falsifier_id` where one exists, so code can check it. |
| `what_changed` | Since the agent's last run | The "what changed since yesterday" lines in the nightly log. |
| `news`, `insider` | Same night | Context lines in the log. Never a trigger alone; v5 never weighs news. |
| `newer_filing_since_read`, `results_due_within_days` | Same night | Blocks new buys and adds that rest on the read (stale). |
| `monitors.skew_alert`, `model_mismatches` | Same night | When either is set, the agent ignores the qualitative tilt that night and logs why. |

### 3.6 Two cheap additions that make the agent's grading honest (0 calls)

1. **A shadow book.** The agent's code keeps a second paper book with identical rules except that every qualitative input is switched off: tilt 0, review triggers logged but not acted on. The difference between the two books, net of the same assumed costs, measures what the qualitative layer adds to decisions. This is the investor-side counterpart of Test 1.
   - F4 shows that per-decision and whole-book scoring can disagree, so report both.
   - F2 and F10 show that simple baselines often win, so also report "hold the quant top N equal-weight".
2. **Field references in every decision.** Each log entry lists the feed fields it relied on, for example `XYZ.falsifiers[XYZ-v-P1].status`. Then code, not the agent, can grade decisions that rested on qualitative inputs separately from those that did not. The agent grading itself was found to be optimistic in the "Governed Self-Evolution" paper (arXiv 2610.30557, https://arxiv.org/html/2610.30557), which keeps its grading in code and its risk rules in a frozen core that self-edits cannot reach.

---

## 4. Ranked v6 changes to the qualitative layer, with nightly call cost

**The cap.** About 150 calls a night, shared between the second opinion (top-25 reads, stage-0 news, the evaluation track) and now the investor agent. v5's Test 1 backlog has its own count, about 150-400 calls a night while it runs (OPEN-QUESTIONS Q3). That load comes on top of the 150 and should not run on nights when the investor agent needs its share; this is flagged for the owner.

**Proposed split of the 150:**

| Use | Typical night | Cap |
|---|---|---|
| Investor agent (its own spec decides the calls) | 10-20 | 20 |
| Followed-name full reads (R2) | about 3 on average | 24 (two reads) |
| Top-25 reads plus stage-0 news | about 80 (about 6 reads plus 10-15 news screens) | **106 together with the evaluation track** (v5: 150; `TOP25_CALL_BUDGET` falls from 120 to 96) |
| Evaluation track | the remainder, about 25-45 | within the 106 |

**Priority when the budget binds:** held-name reads first, then top-25 new vintages, then watch-name reads, then ranks 26-30, then the evaluation track. A budget-bound night trims the evaluation track first, as v5 already does by running F before G.

**The followed-read estimate.** About 20 followed names each file about 4 times a year, giving roughly 0.3 reads a night on average. In earnings-season weeks this rises to 2 reads a night (24 calls), so the cap binds and the extra reads wait a night with the "stale" flag set.

| Rank | Change | Why (evidence) | Nightly calls | PR item? |
|---|---|---|---|---|
| **R1** | **CLI hardening fixes.** Drop `CLAUDE_CODE_EFFORT_LEVEL` and the three alias-redirect variables from the child environment. Set `CLAUDE_CODE_DISABLE_REFUSAL_FALLBACK=1`. At M3: check the CLI version against the documented minimum for the model-access fallback variable; record whether the user settings hold a `fallbackModel` chain; make one `stream-json --verbose` call to confirm the init event lists no tools and no MCP server. Optionally pass full model ids once they are observed. | Without the first fix, an environment variable silently overrides the pinned effort (official docs, 2.1). **Strong** | 0 nightly; 1 one-off call at M3 | Yes (effort and model pinning are registered) |
| **R2** | **The follow list and followed-name reads** (3.4): a code-only nightly refresh for held and watch names, and full reads on a new vintage or hard flag, capped at 24 calls. | Held names fall out of the top 25. Without this the agent holds names the layer no longer watches. **Design** | about 3 typical, 24 max (0 for the refresh) | No (followed reads are outside Test 1 unless registered) |
| **R3** | **The investor feed and alerts** (3.3), written by code after the evening job and again by the code-only refresh before the agent. Extend I1 and the tests: the feed never reaches the public payloads or the trading bot; no feed field comes from a prior or plain read. | The agent needs one stable, dated contract. **Design** | 0 | No |
| **R4** | **Behavioural knowledge-boundary probe before Test 1.** At M10, ask each pinned model 40-60 dated questions about S&P 500 facts (month-end closes, dated 8-K events) in months around its published cutoff, in fresh calls with no tools. The latest month it answers well above chance sets the boundary. Test 1's filing window starts after the later of the published cutoff and that boundary, plus 3 months. Record it in the registry. | F1: self-reports and "as of" prompts do not stop leakage, and knowledge can extend past the stated date. The 2612.13003 survey agrees. **Moderate** | 0 nightly; about 50 calls once per pinned model, run on a night with Test 1 off | Yes |
| **R5** | **Prepared-remarks exhibits:** take the text of EX-99.2+ exhibits in the Item 2.02 8-K that match the 1.4 pattern, as speaker `prepared_remarks` and at most 15,000 characters in the pack. Drop image-only exhibits with a data gap. No transcripts from third parties. | 1.4: no free, compliant transcript source; SEC exhibits are allowed and free. Value unproven (F10, 2611.01123). **Weak** for value, **Design** for compliance | 0 (slightly larger packs) | Yes (changes pack content and the vintage) |
| **R6** | **Skew monitor:** the share of positive `q` over the last 20 reads, moved up versus moved down, and the judges' better-supported side by bull or bear. Alert when more than 80% lean one way. Feed `monitors` carries it. | F4: correlated bullish bias across models. **Weak-Moderate** | 0 | Logged only; add to the monitors list before `v1` |
| **R7** | **Rubric anchor audit:** rewrite any compound anchor in PROMPTS.md's five dimensions so each line tests one property. Keep the dimensions, weights and scale. | F5: compound and subjective criteria raise judge error; more runs don't remove shared error. **Moderate** | 0 | Yes (must precede the `v1` freeze) |
| **R8** | **Record the pipeline choices in the registry:** the acceptance rule per gate, the sections read and the label sets. Report the share of reads dropped by each gate, split by filing length and age. | F3. **Moderate** | 0 | Yes |
| **R9** | **Falsifier status-change alerts** in `alerts.jsonl` (`held` or `broken`, with the value and accession). They exist in v5 storage; this makes them an event the agent consumes once. | Design, building on v5 10.6 | 0 | No |
| **R10** | **OpenFEMA credit text and the NHC file name** filled into `settings` for the off-by-default catastrophe line; the CPSC findings shown to the owner at M6. | 2.3-2.5. **Strong** (official pages) | 0 | No |

**Not adopted for v6:**
- **Per-criterion judging** (F6): about 3 times the input, and not significant.
- **Calibrated judge** (F7): needs labels.
- **Distilled classifier** (F8): possible after Test 1, not before.
- **The 8-K tag dataset** (F11): no stated licence.
- **Any transcript API** (1.4): terms or keys.
- **A model-written thesis or summary for the agent:** code assembles the thesis seeds instead.
- **Any use of the agent's outcomes in reads:** it would contaminate the reads.

---

## 5. What could not be verified

- **Unopened full texts.** Most papers were read as abstracts or through a summarising fetch. Only 2612.24087 was read in full. None of the December papers is peer-reviewed.
- **The model-config page's text on refusal fallback in `-p` mode.** It describes `-p` behaviour only for the "Ask each time" setting. That is why R1 sets the refusal-fallback variable instead of relying on the default.
- **CPSC terms.** The general site-policies page was not found. The API page, the programmer's guide and the site Disclaimer were read. The decision stays with the owner (Q11).
- **The NHC file today.** The name was verified from the 2019 and 2020 NWS notices. The live file was not fetched, because this shell cannot reach the host. M6 checks it.
- **The CMS endpoint.** The CMS reading came from the fetch tool's stored copy (Dec 27), not a live request from this shell, which cannot reach the host. M6's live run is the real check.
- **How many S&P 500 companies furnish prepared remarks or CFO commentary as 8-K text exhibits.** Not measured. R5's value depends on it. M2 can count it from cached Item 2.02 8-Ks at no cost.
- **Transcript sources not opened.** API Ninjas' and EarningsCalls.dev's own terms were not opened; their status comes from a third-party guide. Seeking Alpha's paywall was not opened.
- **The follow-list cost estimate.** The about-0.3-reads-a-night average assumes about 20 followed names filing about 4 times a year. Real follow lists and filing clustering will differ; the cap holds either way.
