# EVALUATION-SPEC: how the second opinion is judged

The second opinion is display-only. It cannot hurt the screener's scores, but it can mislead a reader if it shows an order that tracks worse outcomes. This spec gives an exact form to section 7 of `background-plan-v3.md` (background only; where they differ, this spec wins). It covers:
- a pre-registration;
- a post-cutoff test (Test 1) with a read-out in late January 2027;
- a forward evaluation track (Test 2), whose debate arm is a random fifth;
- a descriptive record of the top 25 (Test 3);
- what is logged every night;
- the rule that hides the reordering.

**v5 changes.** The primary test and the hide rule are unchanged. v5 adds secondary analyses and controls, all fixed in the registry before the first Test 1 read:
- `Q_code`, a pre-registered score built by code from the same filings with no model call, which the debate must beat (4.3);
- the name-only prior `Q_prior` and the text-change measures as controls in a secondary variant (4.3);
- a cost-matched "plain x3" arm on the first 150 debate filings (4.4);
- separate ICs for names the read moved up and names it moved down (4.4);
- a fundamentals-outcome test that resolves at the next filing, with no prices (4.7);
- a placebo: the same IC for random reorderings with the same distribution of scores (4.8).

**v6 changes** (`WHATS-NEW-V6.md`; evidence in `research/qual-update.md`). The primary test, the hide rule and the 14 variants are unchanged. v6 adds, all before the registry commit:
- a behavioural **knowledge-boundary probe** per pinned model, which can move the start of the Test 1 filing window later (3.1, R4);
- the **pipeline choices** in the registry (each gate's acceptance rule, the sections read, the label sets) and a **gate report** of the share of reads each gate drops, by filing length and age (2.1, R8);
- the prepared-remarks exhibits (they change `filings_only` packs too), the industry context block (top25 and followed packs only, so not in Test 1), the audited rubric (PROMPTS.md 7.1) and the v6 CLI environment, each recorded;
- the **skew monitor** (7);
- followed-name reads (BUILD-SPEC.md 17.4) are **excluded** from Test 1, Test 2, Test 3 and the hide rule; they would need a new registry entry.

`variants_count` is now 14 (section 2). Background for each change is in this folder's `research/ai-research.md` (P1, P2, P7, P8, P9) and `research/signals.md` (sections 1 and 10), not the repo's top-level `research/`; `WHATS-NEW-V5.md` gives the evidence and its strength in plain words.

Code lives in `second_opinion/evaluation/`. Outputs go to `data/second_opinion/eval/` (gitignored) and to the tracked daily log `data/second_opinion_log/` (BUILD-SPEC.md 3.6). The daily log holds the hashes, so the git history dates every score before its outcome is known.

---

## 1. Definitions

- **Read.** One scoring of one filing vintage by one setup.
- **Plain setup.** Three lenses, the lens support check, and the plain judge: 5 calls. It scores once. Each dimension's score is used as is: `combined = score`, weight 1, or excluded if cannot_assess.
- **Debate setup.** The full read (BUILD-SPEC.md 7.2): 11 calls, or 12 when the third judge run is needed (BUILD-SPEC.md 9.1), with the judge design chosen at milestone 4 (Option A is 13 calls). Its plain judge output is the plain setup for that same filing, so a debate read always yields both Q values. Its F0 call gives `Q_prior` for the same filing.
- **Plain x3 setup.** The plain setup with the plain judge run three times on the same lens output, each run with its own rubric order (BUILD-SPEC.md 9.7, `stage = "plain_judge"`, `run = 1, 2, 3`): 7 calls, or +2 on a debate read, which already has run 1. Per dimension: with at least 2 scored runs, `combined` is the median of the scored runs (with 2, their mean), weight 1; otherwise the dimension is excluded. Run only on the first 150 debate filings (4.4).
- **Q_prior.** `q_and_a` on the name-only prior read (BUILD-SPEC.md 9.8). It exists only for debate reads.
- **Q_code.** The non-model baseline of 4.3. It exists for every scored filing and costs no calls.
- **Q.** `combine.q_and_a` (BUILD-SPEC.md 9.2). When fewer than 3 dimensions are usable, Q is missing and the read is excluded from the IC, and counted.
- **Entry close (Test 1).** The first regular-session close at or after the filing's EDGAR acceptance:
  - If `acceptanceDateTime` (converted to America/New_York) is on a trading day before 16:00, entry is that day's close.
  - Otherwise it is the next trading day's close.
  - Trading days are the dates in the price cache index for SPY. If SPY is missing, use the union of dates with at least 400 S&P 500 members priced.
- **Entry close (Test 2 and Test 3).** The first close after the read was **written**, using `read_at_utc`.
- **Return h.** The total return from the entry close to the close h trading days later, from `track_record.load_prices` (adjusted closes, cache `data/track/prices.parquet`). If a name is delisted before h days, use its last available close. Count these cases and report the count: Yahoo history can miss delisting returns, and the write-up says so.
- **Horizons.** 21 trading days is primary. 63 trading days is secondary and applies only to Q2 2026 10-Qs (filed July-August 2026), because Q3 filings don't reach 63 days in time.

## 2. Pre-registration (`research/experiments/second-opinion-registry.yaml`)

The registry is committed before the first Test 1 read (BUILD-ORDER.md milestone 10). Every v5 item that changes a read or an analysis must be built and tested before that commit: text change, the structured falsifier schema, the prior read, the rubric ordering, the judge design and effort settings, `Q_code`, the fundamentals index, the plain x3 arm, the up/down split and the placebo. It is a separate file from `research/experiments/registry.yaml`, which belongs to the existing experiment tool. `tests/test_second_opinion_eval.py::test_registry_matches_code` pins it to the code: the hashes, the weights and constants, `effort`, `pinned_models`, `judge_design`, the ordering scheme, `falsifier_metrics`, the `Q_code` component list and signs, and `variants_count` equal to the number of listed variants.

```yaml
id: second-opinion-v1
registered_at: <ISO date of the commit>
prompt_version: v1
prompt_sha256: {<file>: <sha256>, ...}          # every file in second_opinion/prompts/
schema_sha256: {<file>: <sha256>, ...}          # every file in second_opinion/schemas/
models_observed: {lens: <id>, support: <id>, advocate: <id>, judge: <id>, plain_judge: <id>, prior: <id>, news: <id>}
pinned_models: <settings.PINNED_MODELS>        # exact ids read from the CLI's reported model at M3/M4; a call on any other id is model_mismatch and is excluded; changing a pin needs a new registry entry
model_aliases: {lens: haiku, support: haiku, advocate: sonnet, judge: opus, plain_judge: sonnet, prior: opus, news: haiku}
effort: <settings.EFFORT>                       # --effort per stage (BUILD-SPEC.md 6)
cli_version_line: <first line of claude --version at registration>
judge_design: <settings.JUDGE_DESIGN>           # chosen at milestone 4 (BUILD-SPEC.md 9.6); third-run rule as in 9.1
ordering: {scheme: judge_order_v1, key: "ticker|vintage|prompt_version|stage|run"}   # BUILD-SPEC.md 9.7
falsifier_metrics: <settings.FALSIFIER_METRICS>  # PROMPTS.md 10.3; gates and resolution as in BUILD-SPEC.md 10.6
text_change: {heading_ratio: 0.80, min_headings: 5, q_update_max_chars: 1500}       # BUILD-SPEC.md 4.6
prepared_remarks: {pattern: <settings.PREPARED_REMARKS_PATTERN>, cap: 15000, qa_cut: true, modes: [top25, followed, filings_only]}   # v6, BUILD-SPEC.md 4.2 rule 6
industry_context: {modes: [top25, followed], in_test1: false}                    # v6, BUILD-SPEC.md 5.4
rubric_audit: {record: measurements/rubric-audit-<date>.md, sha256: <hash>}        # v6, PROMPTS.md 7.1
cli_env: {drop: [ANTHROPIC_API_KEY, ANTHROPIC_AUTH_TOKEN, CLAUDE_CODE_MAX_RETRIES, CLAUDE_CODE_EFFORT_LEVEL, ANTHROPIC_DEFAULT_OPUS_MODEL, ANTHROPIC_DEFAULT_SONNET_MODEL, ANTHROPIC_DEFAULT_HAIKU_MODEL, CLAUDE_CODE_RETRY_WATCHDOG*], set: {CLAUDE_CODE_DISABLE_MODEL_ACCESS_FALLBACK: 1, CLAUDE_CODE_DISABLE_REFUSAL_FALLBACK: 1, CLAUDE_CODE_DISABLE_ARTIFACT: 1, CLAUDE_CODE_DISABLE_CLAUDE_MDS: 1}, fallback_model_in_user_settings: <true|false, read at M3>}   # v6, BUILD-SPEC.md 6.2
pipeline_choices:                               # v6 R8: every choice that decides which reads and labels exist (2.1)
  acceptance:                                   # per gate: what one failure drops
    quote_gate: point              # a failed quote drops that point only
    support_gate: point            # 'no' drops the point; 'partly' rechecked once
    advocate_gate_empty_both: read_unscored   # no points on either side -> every dimension cannot_assess, q null
    falsifier_gate: field          # the falsifier becomes not_checkable; the point is kept
    words_gate: field              # second hit drops the field (point for a claim)
    min_usable_dims: 3             # fewer usable dimensions -> Q missing, read excluded and counted
  sections_read: [10-K Item 1, 10-K Item 1A, 10-K Item 3, 10-K Item 7, 10-K Item 9A, 10-Q Part I Item 2, 10-Q Part II Item 1, 10-Q Part II Item 1A, EX-99.1, Prepared remarks, Computed facts, Text change]
  label_sets: {dimensions: <the five>, statuses: [agreed, one_apart, settled_by_third, split, cannot_assess], speakers: <PROMPTS.md 0>, falsifier_metrics: <settings.FALSIFIER_METRICS>}
knowledge_boundary: {<alias>: {published_cutoff: <month from the official model page, copied at M10>, behavioural_boundary: <month from 3.1>, test1_window_start: <date>}}   # v6 R4
followed_reads: excluded         # v6: BUILD-SPEC.md 17.4; a later entry may add them
sector_percentiles: false
rubric_weights: {business_quality: 0.25, financial_strength: 0.15, risk_red_flags: 0.20, fundamental_momentum: 0.20, capital_allocation: 0.20}
combine_rule: same->score w1; one apart->mean w0.5; 2+ apart, sign flip or one cannot_assess->split excluded
places: {scale: 2.5, cap: 5, min_usable_dims: 3, rounding: half away from zero}
extractor_version: <EXTRACTOR_VERSION>
pack_cap_chars: <PACK_CAP_CHARS>
test1:
  universe: S&P 500 members at each filing's acceptance date (data/universe_history/sp500_membership.json)
  filings: original 10-Q, acceptance 2026-07-01..2026-11-30
  plain_sample: all
  debate_sample: the 300 with the smallest sha256(accession_number) hex
  pack_mode: filings_only (no news, no insider), as of acceptance time
  prior_sample: the debate 300 (one name-only prior call each)
  plain_x3_sample: the first 150 of the debate 300 in hash order
  primary: {setup: debate, horizon: 21, metric: incremental rank IC, cohorts: filing week, min_cohort: 15}
  controls: [composite, eight category scores sector-demeaned, size_score, beta_pct, return_12_1_pct, eps_seasonal_surprise, announcement_return, cohort fixed effects]
  extra_controls:                                  # used only by the variants that name them
    q_code: [q_code]
    prior_and_text: [q_prior, one_minus_cos_tf_doc, rf_10q_updated, rf_added]
  baseline:
    id: q_code_v1
    components: {one_minus_cos_tf_doc: -1, rf_10q_updated: -1, rf_added: -1, hard_flag_count: -1, timing_slip_days: -1}
    construction: within-cohort fractional rank per component, missing -> 0.5, q_code = mean(1 - rank), equal weights, no fitting
  fundamentals_index:
    components: [next-quarter yoy revenue growth, next-quarter operating margin minus a year earlier, trailing-four-quarter FCF change over average assets]
    construction: sector-demeaned within cohort, fractional rank, index = mean of at least 2 of 3, else excluded and counted
    extra_controls: [current-quarter value of each component]
    readout: {partial: 2027-01-25, final: 2027-03-31}
  variants:                                        # every one counts toward variants_count
    1: debate 21d (primary)
    2: plain all 21d
    3: debate 63d (Q2 only)
    4: plain 63d (Q2 only)
    5: debate top-quintile 21d
    6: plain top-quintile 21d
    7: plain x3 21d (first 150)
    8: q_code 21d (all filings)
    9: debate 21d with q_code added to the controls
    10: debate 21d with q_prior and text change added to the controls
    11: debate 21d, filings with Q > 0
    12: debate 21d, filings with Q < 0
    13: debate Q vs fundamentals index
    14: debate fundamental_momentum score vs fundamentals index
  not_counted: [raw rank IC, placebo percentiles (4.8), Spearman and mean-difference comparisons, falsifier resolution rates]
  placebo: {permutations: 10000, seed: <fixed integer>, kinds: [within cohort, within sector x cohort]}
  hide_rule: debate 21d incremental IC point estimate < -0.03 with n_usable >= 150 -> REORDER_HIDDEN true
  readout: on or after 2027-01-25 once scoring is complete and 21d returns exist; final by 2027-02-15
test2:
  filings: every new original 10-K and 10-Q of S&P 500 members after registration, counted by vintage
  debate_fraction: 0.2 by int(sha256(accession)[:8], 16) / 2**32 < 0.2
  entry: first close after read written
variants_count: 14  # the 14 test1 variants above; anything added later counts toward the t > 3 hurdle
standing_rules:
  - The second opinion never joins the composite or signals.json without a new research note, a measured record and a changelog entry.
  - Prompt tuning uses December 2026 filings only, never the July-November test filings.
  - Raising places scale or cap needs Test 2 incremental IC with t > 3 counting every variant, after at least 12 months.
```

### 2.1 Gate report (v6, R8; `evaluation/gate_report.py`, `python -m second_opinion gate-report`)

Why: a study that replayed stored model responses on 15,600 10-Ks found that an all-or-nothing acceptance rule favoured short, recent filings (accepting outputs separately raised common-sample coverage from 77.6% to 98.6%), and that section and label choices reversed regression signs (`research/qual-update.md` F3; moderate evidence). v5 has all-or-nothing steps (an empty advocate gate makes every dimension `cannot_assess`; fewer than 3 usable dimensions drops Q).

The report reads the stored reads (no calls) and writes `eval/gate-report-<date>.json`: for each gate in `pipeline_choices.acceptance`, the share of points, fields or whole reads it dropped, split by filing length tercile (characters of the scored 10-Q's main sections) and filing age tercile (days from period end to acceptance). It runs once before the registry commit, on the M4-M9 reads, and again at the Test 1 read-out on the Test 1 reads. The read-out states plainly any gate whose drop share differs by more than 10 points between the shortest and longest tercile. It is reported, not counted as a variant, and it can never trigger the hide rule.

Freeze the prompts as `v1` at milestone 9, after the first week's live reads. That tuning may use only filings accepted on or after 2026-12-01. Any later prompt or schema change creates `v2` and a new registry entry. Test 1 results apply only to the version they were run on.

## 3. Memorization check (first, before Test 1)

`python -m second_opinion memorization-check` asks each model alias used (`haiku`, `sonnet`, `opus`), with no tools and the same flags as every other call, for:
- (a) the closing price on three dates between 2026-08-01 and 2026-11-27, for 20 S&P 500 names (sampled by `sha256(ticker)`);
- (b) the diluted EPS each name reported for its quarter ended near 2026-09-30.

The schema allows `"unknown"` for each value. A model **passes** when both hold:
- it says "unknown" or misses by more than 10% on at least 54 of the 60 prices;
- it says "unknown" or misses by more than 5% on at least 18 of the 20 EPS values.

Truth comes from the price cache and `facts.parquet`. Record the result in `data/second_opinion/eval/memorization-<date>.json`, and add a summary line to the registry before Test 1 starts. If any alias fails, Test 1 is not run. Report this to the owner, because a model that remembers the outcomes makes the test meaningless.

### 3.1 Knowledge-boundary probe (v6, R4; `evaluation/knowledge_probe.py`)

Why: a benchmark of 2,226 dated US facts found a frontier model answered 76% correctly while claiming to know only 38%, kept claiming knowledge up to seven quarters past where measured knowledge ended, and that telling it to answer "as of" a past date removed the claims but not the accuracy; the authors recommend finding the boundary by behaviour, not self-report (`research/qual-update.md` F1; moderate evidence; the 2612.13003 survey says the same). The memorization check above tests a fixed window; it does not find where the model's knowledge actually ends.

Once per pinned model (each alias in `PINNED_MODELS`), on a night with Test 1 off, before the registry commit:
- Ask 48 dated questions in fresh calls with no tools (the same flags and environment as every call): for each of the 24 months from 18 months before the model's published training cutoff to 6 months after it, two questions drawn by `sha256(month|ticker)` from S&P 500 facts with a code-known answer: a month-end close (answered within 5%) and a dated 8-K event (an Item 2.02 date within 3 days, or whether an Item 5.02 8-K was filed that month). The schema allows `unknown`. The published cutoff month is copied from the official model page at M10 into the registry, never typed from memory here.
- Score each month's two questions; chance for the close question is set by a fixed rule (a guess within 5% of a random S&P 500 close is counted from the price cache's cross-section that month). The **behavioural boundary** is the latest month whose score is above chance by more than the pre-set margin (at least one of two correct and the close within 5%).
- **Test 1's filing window starts at the later of 2026-07-01 and the first day of the month after (boundary + 3 months).** If that leaves fewer than 450 eligible 10-Qs before 2026-11-30, or fewer than 300 for the debate sample, stop and report to the owner before anything is registered (the hide rule needs `n_usable >= 150`; OPEN-QUESTIONS.md Q4).
- Cost: about 50 calls per alias. Output: `eval/knowledge-probe-<alias>-<date>.json`; the registry's `knowledge_boundary` block.

Tests (`tests/test_second_opinion_knowledge_probe.py`): `test_probe_questions_are_deterministic`, `test_boundary_rule_on_synthetic_scores`, `test_window_start_is_later_of_july_and_boundary_plus_3`, `test_probe_stops_when_sample_too_small`.

## 4. Test 1: post-cutoff test

### 4.1 Sample

1. Take all S&P 500 members at each date from `data/universe_history/sp500_membership.json`, mapped to CIKs through `ticker_ciks.json`.
2. From each member's submissions JSON, take original `10-Q` filings with `acceptanceDateTime` from the window start (2026-07-01, or later if the knowledge-boundary probe of 3.1 moves it) to 2026-11-30 inclusive, if the company was a member on the acceptance date. With the July start that is about 1,000 filings.
3. **Debate sample:** sort by `sha256(accession_number)` hex ascending and take the first 300. A test pins the list.
4. **Order of work:** the debate 300 first, then the remaining plain-only filings, oldest acceptance first within each group. The hide rule depends only on the debate 300, so they finish first.

### 4.2 As-of packs

Build with `pack.build(ticker, as_of=acceptance, mode="filings_only")`:
- **Documents:** only those whose `acceptanceDateTime` is at or before `as_of`. The 10-Q being scored is always included; its 10-K is the latest original before it; its release is the latest 2.02 8-K before it.
- **Facts:** `facts.parquet` rows with `filed <= as_of.date()`.
- **Flags:** computed from filings at or before `as_of`.
- **Text change:** the comparison filing is the same-quarter 10-Q a year earlier (BUILD-SPEC.md 4.2 rule 5), accepted before `as_of`. `rf_added` uses the latest 10-K accepted before `as_of` and is missing if that 10-K is more than 12 months old.
- **Not included:** no news (GDELT's window cannot reach July) and no insider line. The write-up says the reads had no news.

### 4.3 Controls (per filing)

All controls are taken as of the entry date.

**From snapshots.** Use the nearest `improvement/snapshots/*.parquet` dated at or before the entry date and no more than 7 calendar days before it. Take from it:
- `Composite`;
- the eight category score columns, each demeaned by `Sector` within that snapshot;
- `size_score`, `beta_pct` and `return_12_1_pct`.

If there is no snapshot within 7 days, drop the filing and count it as `no_snapshot`. Coverage has known holes around 2026-07-28 to 08-10. Report how many filings this drops. The engine's published history is these snapshots; do not recompute an old composite.

**EPS seasonal surprise.** From `facts.parquet`, take diluted EPS for this quarter minus the same quarter a year earlier, divided by the close on the day before the earnings 8-K. Use 0 when it is missing, and add a 0/1 missing-flag column.

**Announcement return.** The return from the close before the latest 2.02 8-K's acceptance day to the close one trading day after it, minus the cross-sectional median of S&P 500 members' returns over the same window. Use 0 when it is missing, with a missing-flag column.

**Cohort.** The ISO week of the entry date. Cohorts under 15 usable filings are merged with the next later cohort, repeatedly; the last cohort merges backward.

The controls above are the **primary controls**. They are unchanged from v4, so the primary test is unchanged.

**Extra controls (v5, used only by the variants that name them).**
- **Text change** (`text_change.record`, BUILD-SPEC.md 4.6, as of acceptance): `1 - cos_tf_doc`, `rf_10q_updated` (0/1) and `rf_added`. A missing value is 0 with a 0/1 missing-flag column, as for EPS surprise.
- **`Q_prior`** (debate 300 only). Missing (prior call failed or fewer than 3 dimensions scored) is 0 with a missing-flag column.
- **`Q_code`** (below).

Why they are controls and not part of the primary: the primary was fixed in v4 and the hide rule depends on it. The extra controls answer a narrower question (does the debate add anything beyond what a regex or the model's prior already sees?), so they are secondary variants 9 and 10.

**`Q_code` (`evaluation/q_code.py`, baseline `q_code_v1`).** A score built by code from the same as-of filings, with no model call and no fitting, so the debate has a free baseline to beat (`research/signals.md` sections 1 and 10). Components, all as of acceptance:

| Component | Definition | Sign |
|---|---|---|
| `one_minus_cos_tf_doc` | 1 minus the whole-document similarity to the same quarter a year earlier | negative |
| `rf_10q_updated` | 1 if the 10-Q's Part II Item 1A updates the risk factors, else 0 | negative |
| `rf_added` | risk-factor headings added in the latest 10-K, if accepted within 12 months | negative |
| `hard_flag_count` | number of hard flags standing at acceptance (BUILD-SPEC.md 10.1) | negative |
| `timing_slip_days` | this filing's lag (`filingDate - reportDate`) minus the same form's lag a year earlier, in days; only the filing-lag part of `timing_slip`, never the schedule part | negative |

Construction, fixed before any return is seen:
1. Within each cohort, map each component to its fractional rank `(rank - 0.5) / n`, average ranks for ties. A missing value gets 0.5.
2. `Q_code = mean over components of (1 - rank)`, equal weights, so a higher `Q_code` means fewer warning signs, the same direction as Q.
3. No component is dropped, reweighted or re-signed after registration. Insider data is not a component in Test 1 (packs are `filings_only`). If the optional milestone 11 is built, an insider component can join only on the forward track, under a new registry entry (`q_code_v2`).

Output: `eval/q_code.parquet` `{accession, ticker, cohort, q_code, <component>..., <component>_missing...}`. Tests (`tests/test_second_opinion_q_code.py`): `test_q_code_pinned_on_fixture` (a fixture table gives fixed values); `test_q_code_signs` (raising any one component lowers `Q_code`); `test_q_code_missing_is_middle`; `test_q_code_no_llm_import` (the module never imports `second_opinion.llm`). `test_registry_matches_code` covers the component list and signs.

### 4.4 Metric: incremental rank IC

`metrics.incremental_ic(df, q_col, ret_col)`:

1. Within each cohort, map Q and the return to fractional ranks `(rank - 0.5) / n`, with average ranks for ties.
2. Pooled OLS, with an intercept: regress rank(Q) on the controls plus cohort dummies, and keep the residuals `e_q`. Do the same for rank(return) to get `e_r`. The model is fitted once on the pooled sample, because cohorts of 15 are too small for their own regressions with about 15 controls.
3. For each cohort `c` with `n_c` usable filings: `IC_c = pearson(e_q, e_r)` within the cohort.
4. `IC = sum(n_c * IC_c) / sum(n_c)`. `SE = sd(IC_c, ddof=1) / sqrt(K)`, where K is the number of cohorts. Also report `t = IC / SE`, K, the total n and the effective n (`K` × the mean `n_c`).
5. **Top-quintile IC.** Repeat steps 1-4 on filings whose snapshot `Rank <= 100`, merging cohorts to at least 15 the same way. Report it beside the full IC.
6. Also report the raw rank IC with no controls, for context only.

**v5 secondary variants** (numbers as in the registry; each uses the same steps 1-4 at 21 days):
- **Plain x3 (variant 7).** The plain x3 setup's Q on the first 150 debate filings in hash order, primary controls. Report it beside debate and plain x1 on the same 150 filings, so the three can be compared on identical filings. It is closer in cost to the debate (7 calls against 11-12) than plain x1 (5), so it answers whether the debate's gain, if any, is more than a voting gain (`research/ai-research.md` P7: on current models, three draws of one agent beat a split team; moderate evidence). Not a hide-rule input.
- **`Q_code` (variant 8).** `Q_code` in place of Q, primary controls, on all scored filings. Also report, uncounted, the Spearman correlation of `Q_code` with debate Q and with plain Q.
- **Debate beyond `Q_code` (variant 9).** Debate Q with `Q_code` added to the primary controls.
- **Debate beyond the prior and text change (variant 10).** Debate Q with `Q_prior` and the three text-change measures added to the primary controls. Also report, uncounted, `corr(Q, Q_prior)` on the debate 300. If debate Q's IC falls to about zero here while variant 1 is positive, the write-up says the debate mostly restates what the model already believed or what the text-change measures see.
- **Up and down separately (variants 11 and 12).** Debate 21d incremental IC on filings with debate Q > 0 and, separately, Q < 0 (Q = 0 is in neither). Ranks and cohorts are recomputed within each subsample, merging cohorts to at least 15. Each half has roughly 100-150 filings, so the SE is wide (about 0.08-0.10); the write-up says so. Purpose: if downward moves carry no information while upward moves do, a later version may limit downward places (`research/ai-research.md` P8; moderate evidence). No change is made from Test 1 alone.

The fundamentals variants (13 and 14) are in 4.7. The placebo (4.8) is not a variant.

**Debate versus plain, on the same filings.** On the debate 300, compute both setups' incremental ICs. Also report:
- the Spearman correlation between debate Q and plain Q;
- the mean of (debate Q − plain Q);
- the share of names whose `places` differ.

**Power, stated plainly in the write-up.**
- On about 1,000 filings, the SE is about 0.03-0.04. On 300, it is about 0.06-0.07.
- Plausible incremental ICs are 0.01-0.04. The test can therefore catch a clearly harmful or clearly strong signal and a broken pipeline. It cannot prove a modest edge either way.

### 4.5 Pace and read-out date

- Calls:
  - The debate 300 need about 11.5 calls each (11, or 12 when the third run is needed; the trial reads suggest about a third of reads need it, and milestone 4 measures the real rate): about 3,450 calls. This includes the 300 prior calls.
  - Plain x3 adds 2 calls on each of the first 150: 300 calls.
  - The other ~700 need about 700 × 5 = 3,500.
  - The total is about 7,250 (v4: about 6,500). If milestone 4 chooses Option A (13 calls a read), the debate 300 need about 3,900 and the total is about 7,700.
  - `Q_code`, the fundamentals index and the placebo make no model calls.
- Nightly pace: `TEST1_FILINGS_PER_NIGHT`. Test 1 has its own call count, separate from the top-25 cap (BUILD-SPEC.md 15.1). It is always the last work of the night and stops at the time budget: H runs only in the time left after F and G, and if `TIME_BUDGET_S` ends H early, the remaining filings carry to the next night. On the plain x3 nights the forward track (up to 150) plus Test 1 (about 400) is about 550 calls, which may not fit 9,600 s at `CONCURRENCY = 2`; that is expected and only slows Test 1. Start at 30 filings a night: about 400 calls a night while the first 150 debate filings run (with plain x3), about 345 for the next 150, and 150 after. Then adjust from the measured usage (OPEN-QUESTIONS.md Q3).
- At 30 a night on five nights a week, the debate 300 take 10 nights, or about 2 weeks. The rest take about 24 nights, or about 5 weeks. The v5 additions do not change the filing count per night, only the calls per filing, so the dates below hold if the plan's usage allows 30 a night; if not, lower `TEST1_FILINGS_PER_NIGHT` and the debate 300 still come first.
- **Read-out (`python -m second_opinion test1-readout`).** Run it once the last registered debate filing is read and the debate 300's 21-day returns exist, and not before **2027-01-25**. The read-out date is set by when the last registered filing is read, not by the calendar: if the time budget slows Test 1, it moves later. That is about 30 calendar days after the last debate filing's entry, and November filings reach 21 days around December 31.
  - Act on the hide rule at the first read-out.
  - The plain-all results are final once every filing is scored, and no later than **2027-02-15**. If scoring is not complete by then, report what is scored, labelled partial, with the counts.
  - The 63-day Q2 results become available from mid-October filings onward. Report them in the same read-out.
- Output: `data/second_opinion/eval/test1/readout-<date>.json`, holding every number in 4.4 for each setup, horizon and slice, every variant by its registry number, the placebo percentiles (4.8), the fundamentals results available so far (4.7), with n, K, the dropped counts by reason, and the delisting count. Write a research note in `research/` whatever the result shows, following the repo's convention for research notes.

### 4.6 Hide rule (pre-registered)

On the first read-out where the debate 300 have at least 150 usable filings at 21 days, check:
- If the **debate setup's 21-day incremental IC point estimate is below -0.03**, set `settings.REORDER_HIDDEN = True` in a commit. The message names the read-out file and the number. The cards, flags and "too early to judge" stay. The page header says the reordering is paused after a pre-registered check, and every name's places becomes 0 (BUILD-SPEC.md 9.2).
- Otherwise keep the reordering, still with "too early to judge".
- The plain setup's result is context, never a trigger. So are every v5 secondary variant, the placebo and the fundamentals test.
- The reordering comes back only with a new prompt version that passes the same test on the same Test 1 sample, under a new registry entry.
- If fewer than 150 are usable at the first read-out, say so, and apply the rule at the next read-out once 150 are reached.

The owner sees the hide decision before the commit lands on `main`, together with the numbers. The rule itself was fixed in advance, so the decision is not reopened.

### 4.7 Fundamentals-outcome test (secondary; variants 13 and 14)

**Why.** The scores are claims about the business, and the next filing resolves them through numbers `facts.parquet` already holds. This test resolves within about 90 days, needs no prices, and is far less noisy than a 21-day return (`research/ai-research.md` P1; moderate evidence). It never enters the hide rule.

**Outcome (`evaluation/fundamentals.py`).** For each scored 10-Q (quarter t), the outcome comes from the company's next periodic filing after it (quarter t+1), read from `facts.parquet` once that filing's facts are present:
1. `rev_g`: revenue growth in t+1 against the same quarter a year earlier.
2. `opm_chg`: operating margin in t+1 minus operating margin in the same quarter a year earlier.
3. `fcf_chg`: trailing-four-quarter free cash flow ending t+1 minus the same a year earlier, divided by the average of total assets at the two dates.

Each uses the same concept groups as the computed facts (BUILD-SPEC.md 4.5). Where t+1 is a fiscal fourth quarter reported only in a 10-K, the quarter's flow values are derived as the annual figure minus the nine-month year-to-date figure; a derived value is marked in a `derived` column. (Unverified: whether `facts.parquet` stores three-month frames or only year-to-date values for each concept; the builder checks at milestone 10 and uses subtraction where needed.)

**Index.** Within each cohort (the scored filing's cohort, 4.3), subtract each component's sector mean, then map it to a fractional rank. `fund_index` is the mean of the available ranks if at least 2 of 3 exist; otherwise the filing is excluded and counted, by sector (banks and insurers often lack operating margin and free cash flow).

**Test.** The steps of 4.4 with the return replaced by `fund_index`, on the debate 300:
- Variant 13: debate Q.
- Variant 14: the debate's combined `fundamental_momentum` score (excluded when that dimension is split).
- Controls: the primary controls (4.3), plus the current-quarter value of each component (computed the same way for quarter t), because these measures persist and the test asks what the read adds beyond the last quarter.

**Read-outs.** Partial on or after **2027-01-25** (Q2 2026 10-Qs, whose next 10-Q came in October-November); final on or after **2027-03-31** (Q3 10-Qs, whose next filing is usually the 10-K, due about 60 days after a calendar year-end for large filers). Filings still unresolved on the final date are left out and counted. Output: `eval/fundamentals.parquet` `{accession, ticker, cohort, rev_g, opm_chg, fcf_chg, derived, fund_index, components_present}` and a section of the read-out JSON. CLI: `python -m second_opinion fundamentals-readout`.

**Falsifier resolution (reported, not counted).** The same read-out reports, for the debate 300's falsifiers in `eval/falsifiers.jsonl` (BUILD-SPEC.md 10.6): the share `not_checkable`, and among checkable ones the share `broken`, `held` and `not_resolvable`, by side (bull, bear) and by dimension. No test, no decision; it shows whether the advocates' stated tests mean anything. Registered alert: if more than 50% of falsifiers are `not_checkable` after the first 2 weeks of Test 1 reads, report it to the owner; no prompt change is made during Test 1 because of it.

**Tests** (`tests/test_second_opinion_fundamentals.py`): `test_fund_index_pinned_on_fixture`; `test_q4_derived_from_annual_minus_ytd`; `test_index_needs_two_of_three`; `test_outcome_uses_only_the_next_filing` (a later filing's facts are never used); `test_fundamentals_no_llm_import`.

### 4.8 Placebo (`evaluation/placebo.py`; reported, not counted)

**Why.** An IC of 0.03 means little without knowing what a random reordering of the same shape would show. The placebo gives that reference (`research/ai-research.md` P9; moderate evidence).

**Test 1.** For debate Q at 21 days (and, as context, for plain Q and `Q_code`):
1. **Within cohort.** Shuffle Q among the filings of each cohort (this keeps the exact distribution of Q in every cohort) and recompute the incremental IC of 4.4 with the primary controls. Repeat 10,000 times with the registry's seed.
2. **Within sector and cohort.** The same, shuffling only within each sector-and-cohort cell of at least 2 filings.
3. Report the observed IC's percentile in each distribution, and the 2.5th and 97.5th percentiles.

The return residuals do not change between permutations, and the Q residuals are a fixed linear map of rank(Q), so each permutation is one matrix-vector product; 10,000 run in seconds.

**Test 3** (section 6). Each night, 10,000 seeded random reorderings of the published top 25 with the same `places` values (shuffled among the names that were read and not forced to 0). Report the observed top-10 difference's percentile in that distribution, monthly, alongside the other Test 3 figures.

The placebo is never a hide-rule input and never counted in `variants_count`. Tests (`tests/test_second_opinion_placebo.py`): `test_placebo_keeps_the_histogram`; `test_placebo_seeded` (same seed, same distribution); `test_placebo_on_pure_noise_centres_near_zero` (on a fixture with random Q, the observed percentile is not extreme in more than about 5% of seeds).

## 5. Test 2: forward evaluation track

- **Queue (`eval/queue.json`).** Each night, step G (BUILD-SPEC.md 7.2) adds every original 10-K and 10-Q accepted since the last night by any current S&P 500 member (from the submissions JSON already fetched for the top 30, plus one submissions fetch per other member, at most once a week per CIK, paced as in BUILD-SPEC.md 4.1). Entries are keyed by accession.
- **Debate arm.** A filing goes to the debate arm when `int(sha256(accession).hexdigest()[:8], 16) / 2**32 < 0.2`; otherwise it goes to the plain arm.
- **Work.** At most `EVAL_READS_PER_NIGHT` (8) filings a night, oldest first, inside the shared top-25 and evaluation cap. Packs are `filings_only`, as of acceptance. A debate-arm read includes the prior call and, when needed, the third judge run (11-12 calls); a plain-arm read is 5 calls. Every queued filing also gets `Q_code` and text change (no calls), and its falsifiers and fundamentals outcome resolve at its next filing.
- **Expiry.** A filing still unread 45 days after acceptance is dropped from the queue, with reason `backlog`. Earnings-season peaks will drop some; the read-out reports the share.
- **Reuse.** A top-25 name whose new 10-K or 10-Q is also read for the page in the same night reuses that read for the debate arm when the hash picks the debate arm. Otherwise it gets an extra plain read.
- **Read record (`eval/reads/{TICKER}/{accession}.json`).**

```json
{"accession": "...", "ticker": "...", "cik": 0, "form": "10-Q", "accepted": "2027-02-04T16:31:07-05:00",
 "arm": "plain|debate", "prompt_version": "v1", "pack_sha256": "...", "read_at_utc": "...",
 "plain": {"dims": {"business_quality": "+1", "...": "..."}, "q": 0.25, "usable_dims": 4},
 "debate": {"dims": {"...": {"run1": "0", "run2": "+1", "run3": "+1", "status": "settled_by_third"}}, "q": 0.1, "a": 0.9, "places": 0},
 "prior": {"dims": {"...": "..."}, "q": 0.5},
 "judge_order": {"judge_1": {"dims": ["..."], "anchors": "up"}, "...": "..."},
 "text_change": {"cos_tf_doc": 0.91, "rf_10q_updated": false, "rf_added": 0, "comp_accession": "..."},
 "q_code": 0.62, "effort": {"judge": "high", "...": "..."}, "judge_design": "two_plus_adaptive_third",
 "monitors": {"bear_conceded": false, "swap_differences": 1, "third_run": true, "bull_chars": 1200, "bear_chars": 1100}}
```

- **Dating.** The daily log's `new_read_hashes` dates the read.
- **Analysis.** The same metric and controls as 4.4, counted by vintage: one observation per filing per setup. Entry is at the first close after `read_at_utc`. Use non-overlapping cohorts by entry week. The v5 secondaries run here too, with the same definitions: `Q_code`, the extra controls (`Q_prior` on the debate arm only), the up/down split, the fundamentals test (4.7) and the placebo (4.8). Plain x3 is a Test 1 arm only.
- **When to report.** Quarterly, starting after 6 months.
- **When to act.** Only after at least 12 months. Act only with t > 3 counting every variant tried (the registry's `variants_count` plus any added since).
- **Debate versus plain.** If after 12 months the plain arm is significantly better (t > 3), or the debate is no better for its extra usage, bring the choice back to the owner with the numbers.

## 6. Test 3: the top 25 itself (descriptive)

- A sibling evaluator, `evaluation/track.py::top25_record`. It is not `context_eval.py`, which needs `MIN_STOCKS = 30`. It reads the daily logs.
- It computes, by month:
  - forward one-month returns of names the second opinion placed higher versus lower;
  - the second order's top 10 versus the published top 10, after a nominal 10 basis points per name change;
  - returns after hard flags;
  - the forward one-month return of names the read moved **down** against names it left **unmoved**, and of names moved up against unmoved, separately (`research/ai-research.md` P8);
  - the placebo percentile of the top-10 difference (4.8).
- With 25 names, one month's IC has an SE near 0.2. The page therefore shows "Second-opinion order tracked since {date}; too early to judge." with no figures, until at least 12 monthly observations exist **and** the owner agrees a figure should show. Figures then go through the claims register like every other published number.

## 7. What is logged every night

| Where | What | When |
|---|---|---|
| `data/second_opinion/runs/{run_id}/` | Every call (BUILD-SPEC.md 3.4), every pack, `run.json` with selection, budgets, usage by model, SEC and news counts, night monitors and alerts | The evening job |
| `data/second_opinion/status/last_run.json` | Outcome, exit code, stop reason, failures | The evening job |
| `data/second_opinion/vintages/` | One frozen read per name per vintage and prompt version | When read |
| `data/second_opinion/eval/reads/` | Every evaluation-track and Test 1 read | When read |
| `data/second_opinion_log/YYYY-MM-DD.json` (tracked) | Published top 25, second order, Q/a/places, plain Q, `prior_q`, `dist` (higher, lower, about the same, not read), flags, freshness, whether the view used the file, hashes of every new read file | The 02:00 universe run |
| `data/second_opinion/falsifiers/`, `eval/falsifiers.jsonl` | Every kept falsifier and its code-set status (BUILD-SPEC.md 10.6) | When read; resolved nightly |
| `data/second_opinion/eval/q_code.parquet`, `eval/fundamentals.parquet` | `Q_code` per scored filing; fundamentals outcome once the next filing's facts exist | Nightly, no calls |
| 02:00 data-run log | One summary line and any `ATTENTION - SECOND OPINION` lines | The 02:00 universe run |
| `data/second_opinion/investor_feed/` (v6) | `feed.json` and `alerts.jsonl` for the paper investor (BUILD-SPEC.md 17); never part of any evaluation | The evening job; rank refresh at 02:00 |
| `data/second_opinion/followed/` (v6) | Followed-name reads; excluded from every test (I11) | When read |

**Monitors** (trailing 20 full reads, computed each night; alert thresholds in BUILD-SPEC.md 7.4):
- quote-match rate by stage, strict, plus the loose-only count;
- support yes, partly and no rates for advocate points and lens findings;
- advice-word retries and dropped fields;
- the bear-conceded rate (alert above 70%);
- swap disagreement (alert above 20%);
- the share of judge runs whose better-supported case is "A";
- Spearman(Q, composite) over the top 25 (alert above 0.8 in absolute value);
- corr(Q, bull_chars − bear_chars) (alert above 0.5);
- tilt: correlation of places with sector (each sector's mean places), size_score, return_12_1_pct and beta_pct over the trailing 20 nights;
- calls, tokens, cost estimate (`cost_usd_by_model`) and seconds by stage and model;
- contested rate (split dimensions over scored dimensions);
- v6: the skew monitor (BUILD-SPEC.md 7.4): the share of reads with `Q > 0`, moved up versus moved down, and the bull share of the judges' better-supported side, alert when any share is above 0.80 or below 0.20 over the trailing 20 reads; it is on this list before `v1` is frozen;
- v5: `corr(Q, Q_prior)` (alert above 0.6); the position effect from the stored rubric orders (alert above 0.3 in absolute value; BUILD-SPEC.md 9.7); the third-run rate; the falsifier broken rate for bull and for bear (logged, no alert); the share of falsifiers that are `not_checkable` (alert above 0.5); `model_mismatches`, calls whose model id differed from `PINNED_MODELS` (alert above 0 during Test 1; those reads are excluded).

## 8. Quality gates outside the tests

- **First week** (or the first nights, if the owner skips the week; OPEN-QUESTIONS.md Q1):
  - every night, the automatic checks pass: no unverified point is stored or shown, no advice word, and a valid payload;
  - the owner reads a handful of cards and finds no invented facts.
- **Weekly while early, then at 3 months:** the owner grades a few cards. The target is zero invented facts, and at least 80% of cards they'd call fair. Record the grades in `NIGHTLY_LOG.md`.
- **Monthly red-team.** One session tries to make a card say something false or advice-like: a fixture pack with planted instructions in the filing text, look-alike quotes, a combined filer, and a sector-norm trap. It records what got through.
- **The morning summary.** It can quote the status line and any ATTENTION lines. Whether it should read this pipeline's output instead of doing its own news check is an owner choice (OPEN-QUESTIONS.md Q7).
