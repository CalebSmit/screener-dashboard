# BUILD-SPEC: the "Second opinion" view for the screener's top 25

Target: the screener repo (`screener-dashboard`) at commit `5fc41a7` (2026-12-29). v5 was checked against `37f1d90`; v6 re-checked every row of section 2 against `5fc41a7` (198 commits later; `research/repo-update.md` 1.2 has the full old-to-new table). Every `file:line` below is at `5fc41a7` unless it says otherwise; if the line has moved, find the same text and use it. Where this spec and `background-plan-v3.md` (the approved plan, shipped alongside as background only) differ, this spec wins (it applies the repo survey and the trial findings). This is **v6**: v5 (`WHATS-NEW-V5.md`) plus the v6 changes (`WHATS-NEW-V6.md`): the repo fixes for the per-bucket detail files, more CLI hardening, prepared-remarks exhibits, the industry-link context block, the skew monitor, the follow list and the investor feed (section 17). The research notes of both rounds are in this folder's `research/` subfolder, background only, and this spec wins over them too. The paper investor itself lives outside the repo and has its own spec (`INVESTOR-SPEC.md`); this file covers only what the second opinion gives it. In this folder, a citation such as `research/signals.md` means that subfolder, which lives at `plan/second-opinion/research/` once copied into the repo; it is not the repo's own top-level `research/` folder, which holds the registry and research notes.

---

## 0. What is being built, and the invariants

A separate evening job reads each top-25 company's latest SEC filings, runs a blind bull case and bear case, has a judge score five dimensions twice (case order swapped), and stores the result in gitignored `data/second_opinion/`. The 02:00 data run reads that result (only when complete and under 36 hours old), turns it into a second order of tonight's published top 25 (moves of at most 5 places, computed in Python), and publishes it in a fourth payload file `dashboard_second_opinion.js`. A "Second opinion" button shows it.

v5 adds, all in the same job and none of it touching a score: code-computed text-change and earnings-quality facts in the pack (4.5, 4.6); more filing flags (10.1); structured falsifiers that code checks at the next filing (10.6); a name-only prior read and randomized rubric order as controls against model bias (7.2, 9.7); an adaptive third judge run (9.1); CLI hardening (6.2); an "Official records" block from public agency feeds, code only and never scored (10.5); and a fuller view (13.3).

v6 adds, again without touching a score: the per-bucket detail-file fixes (section 2); the revenue family imported from `filed_revenue` and the screener's own filing cross-check reused (4.5); prepared-remarks exhibits from the earnings 8-K (4.2 rule 6); the researched industry link as a fixed, unquotable context block (5.4); three more child-environment strips and a refusal-fallback switch (6.2); a skew monitor (7.4); a follow list of up to 20 held or watched names outside the top 30, refreshed by code every night and reread on a new filing (17.4); and a private, one-way investor feed (section 17) that the paper investor (`INVESTOR-SPEC.md`) reads.

Invariants. A test pins each one (section 12.5):

| # | Invariant |
|---|---|
| I1 | Display-only. Nothing from `second_opinion/` or `data/second_opinion/` reaches `raw`, `pct`, `cat_scores`, `Composite`, `table_data[].Rank`, `signals.json`, `config.yaml`, the engine modules or the trading bot. Every file `generate_dashboard.payload_file_names()` names except `dashboard_second_opinion.js` (today `dashboard_data.js`, `dashboard_context.js` and the 17 `dashboard_detail_<NN>.js` bucket files), and `signals.json`, are byte-identical with and without `latest.json` present, and both runs write the same list of names. |
| I2 | No model call happens during the 02:00 data run, during tests, or from the generator. Model calls happen only in `python -m second_opinion nightly` (and the milestone/evaluation CLIs). |
| I3 | A second-opinion failure never fails the data run. The generator always writes a valid payload: the real one, or the placeholder. |
| I4 | Filing text is fetched and sectioned by code only. Quotes are checked against the exact pack text the model was given. |
| I5 | No provider or model name, model id, "anthropic" or `claude-(opus|sonnet|haiku)` in any generated page or payload (`tests/test_ai_chat_removed.py:139-153`). Model ids live only in `data/second_opinion/` logs and the pre-registration. |
| I6 | Advice ban: every model-written string is checked with the extended word list before it is stored, and again by the generator before it is published. Verified quotes are masked by their verified text, never by quotation marks. |
| I7 | Tests never touch the network, the clock or the `claude` CLI. Time is injected; the model client is `FakeClient` or a fake executable. |
| I8 | The scheduled task follows the Option Quotes pattern: no repo lock, no mutating git command, writes only gitignored paths, exit 0 always, no logon trigger. |
| I9 | Context stays context. News, the insider line and official records (10.5) are never in a pack, never scored and never a reread trigger. The plain judge and the name-only prior read are logged and never shown. None of them reaches Q, places or the order (`test_events_display_only`, `test_prior_and_plain_never_reach_the_payload`). The industry context block (5.4) is in the pack as fixed context only: never quotable, never scored by code. |
| I10 | The investor feed is one-way and private (section 17). It is written only under `data/second_opinion/investor_feed/` (gitignored), never into a payload, and never read by `screener-bot` or by any code that can place an order. The only thing that comes back is the follow list (tickers and a reason), read from the path in `settings.local.json`. Nothing about the paper book (positions, sizes, results, decisions, grades) reaches a pack, a prompt or a selection reason (`test_feed_is_private_and_one_way`, `test_follow_list_carries_tickers_and_reasons_only`). |
| I11 | Followed-name reads (17.4) are never shown on the public page and never join Test 1, Test 2, the hide rule or the ledger, unless a new registry entry adds them (`test_followed_reads_are_not_published_or_evaluated`). |

---

## 1. Files to add

```
second_opinion/                      # a package (directory), so scripts/rehearse_publish.engine_modules()
  __init__.py                        #   never counts it: _local_imports only matches ROOT/<name>.py
  settings.py        # every tunable (section 15); no config.yaml key
  paths.py           # every path; REPO_ROOT, SHARED_ROOT (env SO_SHARED_ROOT, default REPO_ROOT)
  atomic.py          # write_json_atomic, write_text_atomic (tmp + os.replace), sha256_file
  words.py           # one advice-word list + phrase exceptions + retry hints (section 8.3)
  edgar.py           # SEC client wrapper, submissions, documents, cache by accession (section 4.1); v6: prepared-remarks exhibits (4.2 rule 6)
  extract.py         # HTML -> clean text, inline-XBRL strip, tables out, gap markers, sections (4.2-4.4)
  facts.py           # computed facts from data/sec/pit/facts.parquet, as-of aware; accruals, cash conversion (4.5)
  text_change.py     # filing change vs a year earlier, Item 1A headings added/removed, 10-Q risk-factor update (4.6)
  flags.py           # hard and info filing flags, incl. timing_slip, NT reason, 8-K 7.01/8.01 scan (10.1)
  falsifiers.py      # structured-falsifier gates and their resolution at the next filing (10.6)
  insider.py         # filtered insider line from data/insider/filings.json (10.3)
  followed.py        # v6: reads the follow list (path in settings.local.json), caps and orders it (17.4)
  feed.py            # v6: investor feed writer (feed.json, alerts.jsonl), code only, 0 calls (section 17)
  industry.py        # v6: the <industry_context> block from industry_links.json, read-only (5.4)
  insider_cmp.py     # OPTIONAL (milestone 11): opportunistic vs routine insider line, forward track only (10.3)
  news.py            # GDELT headlines, allowlist, dedupe, analyst-headline drop (10.2)
  events/            # "Official records": public agency feeds, code only, never scored (10.5)
    __init__.py
    run.py           #   stage A2 driver: budget, pacing, not_checked, logging
    http.py          #   one paced client per host; refuses unknown query parameters
    store.py         #   append-only events.jsonl, first-seen dating, de-duplication
    lines.py         #   fixed templates -> the shown lines (word-checked)
    cms_coverage.py  #   CMS Coverage API report endpoints only
    fedreg.py        #   Federal Register API
    openfda.py       #   openFDA device recall and enforcement
    cpsc.py          #   CPSC recalls, company fields only (off until the terms are read, OPEN-QUESTIONS Q11)
    sec_8k_scan.py   #   wraps flags.regulator_scan for the 8-K 7.01/8.01 line
    catastrophe.py   #   optional insurer line (OpenFEMA, NHC), off by default (Q12)
  event_entities.yaml # hand-written per-ticker names, firms and topic terms for events/ (10.5)
  pack.py            # evidence pack: pure assemble() (M1), build() wrapper (M2), source map, vintage (section 5)
  quotes.py          # normalise, strict/loose verify, gap rule, XBRL-junk rule (8.1)
  numbers.py         # number check for claims and falsifiers (8.2)
  models.py          # pydantic models for every stage output, with all length limits (6.4)
  llm.py             # LLMClient protocol, ClaudeCodeClient, FakeClient, CallResult (section 6)
  prompting.py       # renders the user messages from prompts/*.txt templates
  prompts/           # system prompts, user templates, sector notes (text from PROMPTS.md)
  schemas/           # draft-07 JSON schemas for --json-schema (text from PROMPTS.md)
  gates.py           # the code gate between stages (8.4)
  stages.py          # news_screen, lenses, advocates, support, judge, plain_judge, prior
  ordering.py        # seeded rubric-order and score-option-order permutations per judge run (9.7)
  combine.py         # combine rule (incl. the third run), Q, a, places, order, cap repair (section 9)
  nightly.py         # the evening orchestrator (section 7)
  view.py            # pure: latest.json + tonight's top 25 (+ recent daily logs) -> payload dict (section 12)
  publish.py         # the tracked daily log written at 02:00 (section 3.6); recent_logs() for the ledger
  preview.py         # local preview page for the first week (section 13.8)
  evaluation/
    __init__.py
    knowledge_probe.py # v6 R4: behavioural knowledge-boundary probe before Test 1 (EVALUATION-SPEC.md 3.1)
    gate_report.py   # v6 R8: share of reads dropped by each gate, by filing length and age (EVALUATION-SPEC.md 2.1)
    registry.py      # reads/validates research/experiments/second-opinion-registry.yaml
    track.py         # forward evaluation track bookkeeping (queue, reads)
    test1.py         # post-cutoff test runner
    metrics.py       # incremental IC, cohorts, SE (EVALUATION-SPEC.md)
    readout.py       # Test 1 read-out and the hide rule
    q_code.py        # the pre-registered non-model baseline Q_code (EVALUATION-SPEC.md 4.3)
    fundamentals.py  # fundamentals-outcome secondary test (EVALUATION-SPEC.md 4.7)
    placebo.py       # random-reorder placebo with the same places histogram (EVALUATION-SPEC.md 4.8)
  __main__.py        # CLI (section 7.5)

scripts/refresh-second-opinion.ps1   # the scheduled task's script (section 11)

research/experiments/second-opinion-registry.yaml   # pre-registration (EVALUATION-SPEC.md), milestone 10
plan/second-opinion/                 # a copy of this spec folder (prose, research/ and the view mockup), milestone 1: copied into the
                                     # WORKTREE and committed on the branch, never left in the main checkout
data/second_opinion_log/             # tracked daily log, written by the 02:00 run (section 3.6)
dashboard_second_opinion.js          # the fourth payload, written by the generator (section 12)

tests/fixtures/second_opinion/       # synthetic filings, submissions JSON, headers, latest.json samples,
                                     # fake_claude.py (section 6.6); built by hand in milestone 1, no network
tests/test_second_opinion_*.py       # listed per milestone in BUILD-ORDER.md
```

`second_opinion/event_entities.yaml` is read with the YAML library the repo already uses for `config.yaml` (check its import before writing the loader); if there is none, write the file as JSON (`event_entities.json`) with the same fields instead of adding a library.

Use only libraries already used in the repo: the standard library (`html.parser` for HTML), `requests` (already imported by `insider_activity.py`), `pydantic` 2.x, `pandas`/`pyarrow`, `numpy`. Do not add `beautifulsoup4`, `lxml`, `edgartools` or `jsonschema`.

---

## 2. Changes to existing files

| File:line (at 5fc41a7) | Change | Why / which test |
|---|---|---|
| `.gitignore` (after `data/options/`) | Add `data/second_opinion/` with a two-line comment. **First commit of milestone 1.** | `scripts/data-run.ps1:265` runs `git stash push -u`; an unignored folder would be stashed. New test `tests/test_second_opinion_gitignore.py` asserts the line. |
| `generate_dashboard.py:873-876` | Add `SECOND_OPINION_FILE = "dashboard_second_opinion.js"` and `SECOND_OPINION_KEYS = ("so_meta",)` beside `CONTEXT_FILE` / `DETAIL_FILE`. The name must **not** start with `dashboard_detail`: `write_detail_files` sweeps every `dashboard_detail*.js` it did not write, and both runners list detail files with `Get-ChildItem -Filter 'dashboard_detail*'`. | Names derived from the generator by `test_health_reads_every_shard.py:226-234`. |
| `generate_dashboard.py:16190` `payload_file_names(folder)` (v6) | Append `SECOND_OPINION_FILE` when that file is present in `folder`, after the detail shards. This one change covers `scripts/rebuild_page.py` (`_payloads()`), `tests/examples.payload_files()` and `tests/test_payload_valid_json.py`, which all read this function. CLAUDE.md (Front-end): "Find the files by pattern or from `detail_files`, never by a hand-written name." | `test_payload_file_names_include_the_second_opinion_file` (new, in `tests/test_second_opinion_payload.py`). |
| `generate_dashboard.py:2700` `generate_html(...)` (signature unchanged since v5: `data_version, context_version, detail_version`) | Add keyword args `second_opinion_version: str = ""` and `second_opinion_enabled: bool | None = None` (None means `second_opinion.settings.PUBLISH_VIEW`). Beside the version fallbacks just below the signature add `so_version = second_opinion_version or version`. | Version falls back to `data_version`, never `""` (`tests/test_detail_payload_split.py:209-213`). |
| `generate_dashboard.py:3083-3107` (Weighting select) | When enabled, add the "Second opinion" toggle button after the select (section 13.1). | |
| `generate_dashboard.py:3076` (`#profile-note`) | Reuse the banner for "Reordered by a second opinion" (13.1). | |
| `generate_dashboard.py:3231` (between `modal-case` and `modal-about`) | When enabled, add the folded sheet section `section-second-opinion` (13.4). | `tests/phone.py:25-27` opens it with `goToModal`. |
| `generate_dashboard.py:5793` and the CSS block near the top of `generate_html` | Inject `{_js_second_opinion()}` and `{_css_second_opinion()}` (new raw-string builders, single braces) when enabled. | Keeps the f-string brace rule (repo-map gotcha 18). |
| `generate_dashboard.py:16072-16143` `generate_dashboard()` | Add parameter `second_opinion_latest: Path | None = None` (None means `second_opinion.paths.LATEST`). After the last payload write, `write_detail_files(output_path.parent, detail_texts)` (`:16141`), build the second-opinion payload with `second_opinion.view.build_payload(latest_path, table_data, stock_detail, run_timestamp=kpis["run_timestamp"], history=publish.recent_logs(second_opinion.paths.LOG_DIR, 10))` inside `try/except Exception` (`recent_logs` reads the last 10 tracked daily logs, 3.6, for the "Since the last read" line and the ledger; it is called inside the same try); on any exception use `view.placeholder("error")`. Write it with `write_second_opinion_payload(path, payload)` as `window.SCREENER_SECOND_OPINION = ` + `payload_json(...)` + `;`, take `so_version = md5(json)[:12]`, and pass it to `generate_html`. | The global must be written as `window.SCREENER_SECOND_OPINION = {` so `tests/test_payload_parse_gate.py:153-175` derives it. |
| `generate_dashboard.py` (new public function) | `write_second_opinion_payload(path: Path, payload: dict) -> str` (returns the version). Used by the generator and by `python -m second_opinion placeholder`. | Rule 10: payloads come from the generator's code, never by hand. |
| `run_screener.py:3371-3374` (the context copy) | Copy `ctx.run_dir / gd.SECOND_OPINION_FILE` to the repo root with its own `shutil.copy2`, right after the context copy. Do **not** route it through `install_detail_files(ctx.run_dir, ROOT)` (`:3377-3380`), which copies and sweeps detail shards only. | |
| `run_screener.py:3296-3339` (step 11.5, universe-run branch only) | After `context_eval`, add `try: from second_opinion import publish; print("  " + publish.write_daily_log(ctx.run_dir, run_day)) except Exception as e: print(f"  WARNING: second opinion log not written: {e}")`, and in a second, separate `try` the v6 feed rank refresh: `from second_opinion import feed; print("  " + feed.rank_refresh(ctx.run_dir, run_day))` (17.2; pure code, no network, no model). The imports stay **inside** the trys. It is skipped on `--tickers` runs and on mid-session runs (`context_signals.mid_session_reason`). | Section 3.6. The package is not a root `.py`, so `ENGINE_FILES` is unchanged. |
| `scripts/data-run.ps1:98` `Undo-RunArtifacts` (now `git clean -fd -- improvement validation data/context_log dashboard_detail_*.js`) | Add `data/second_opinion_log` to that `git clean -fd --` list. | `tests/test_interrupted_session_recovery.py:239-247` reads this function; extend its folder list in the same commit. |
| `scripts/data-run.ps1:449-470` `$OutputChecks` (the `$detPath` row is gone; detail files are checked in a loop after the static list) | Add `$soPath = Join-Path $RepoPath 'dashboard_second_opinion.js'` and the row `@($soPath, 200, '^window\.SCREENER_SECOND_OPINION=')` inside the static `@(...)`, after `$ctxPath`. | `tests/test_payload_parse_gate.py:133-175`. |
| `scripts/data-run.ps1:609-633` `$DataArtifacts` | Add `'dashboard_second_opinion.js',` after the `'dashboard_detail_*.js'` glob line, and `'data/second_opinion_log'` after `'data/context_log'`. `'data/context_log'` is the list's last entry and has no trailing comma: add one to it when appending after it. (The list's existing comment already contains an apostrophe, "a swept file's deletion"; `runner_lists` strips comments, so the no-apostrophe rule below is about new comments only.) Put no `)` anywhere inside the list, comments included, **and no apostrophe inside any comment in the list** (an apostrophe in a comment cut three derived checks short on 2026-12-24). The staging loop after it (`:635-641`) also stages a tracked artifact the run removed; no change there. | CLAUDE.md (~:301-303): any reader of this list uses `scripts/runner_lists.py` `data_artifacts()`, never a regex; a v6 test that reads it imports `runner_lists`. Existing readers: `test_published_claims_gate.py`, `test_context_layer.py:787-799`, `test_health_reads_every_shard.py:200-204` (now through `runner_lists`). |
| `scripts/nightly-screener.ps1:897-904` `$g3Files` (static list, then the detail loop and `check_detail_files.py`) | Add `$soPath` and `@($soPath, 200, '^window\.SCREENER_SECOND_OPINION=')` inside the static list, after `$ctxPath`. | Both runners (CLAUDE.md ~:296-304). |
| `scripts/check_published_claims.py:102-116` `PUBLISHED_ARTIFACTS` (now also holds `"dashboard_detail_*.js"`) | Add `"dashboard_second_opinion.js"` with a one-line comment. | `tests/test_published_claims_gate.py:172-213`. |
| `scripts/check_run_health.py:147-154` `SHARD_FOLD` (unchanged; `fold_shards` now calls `_shard_texts`/`_fold_one`, `:213-260`) | Add `("SECOND_OPINION_FILE", "so", "so", "SECOND_OPINION_KEYS")`; it goes through the plain branch, not the `DETAIL_FILE` special case. Do not write the filename as a string literal in this file. | `tests/test_health_reads_every_shard.py:207-234`. |
| `scripts/rehearse_publish.py:38-39` `PUBLISHED` (plus `PUBLISHED_GLOBS` at `:40-42`) and `regenerate()` (`:290-305`) | Add `"dashboard_second_opinion.js"` to `PUBLISHED`, **and** to the `regenerate()` loop that reads `("dashboard_data.js", "dashboard_context.js")` (`:293`). | |
| `tests/test_rehearse_publish.py:88-89` | Update the set-equality assertion to the six literal names (it still lists the one-file detail name; six is right). | |
| `scripts/check_live_site.py:60-61` `BROWSER_FILES` (beside `BROWSER_GLOBS` and `browser_files()`) | Add `"dashboard_second_opinion.js"` to `BROWSER_FILES`. | `tests/test_live_site_check.py:181-191` reads both sets. |
| `scripts/rebuild_page.py` `build()` | `PAYLOADS` is gone: `_payloads()` reads `gd.payload_file_names(ROOT)`, so the `payload_file_names` row above covers the file list; **no list edit here**. In `build()`, if `ROOT / gd.SECOND_OPINION_FILE` exists, compute `second_opinion_version = _version(path, "window.SCREENER_SECOND_OPINION = ")` and pass it; otherwise pass `""`. | `tests/test_rebuild_page.py:12-22`. |
| `tests/test_option_quote_refresh_task.py:99-109` | `len(names) == 7` and `"seven tasks"`; extend the docstring's history line ("seven since <date>: the second-opinion reader"). | Section 11. |
| `scripts/register-tasks.ps1:13-19` header and `$Specs` (:80-163) | Header says "Creates seven tasks" and lists the new one; add the spec block (section 11.1). | |
| `stock_summary.py` (after :108) | Add `without_verified_quotes(text: str, quotes: Iterable[str]) -> str`, which blanks each exact verified quote string, longest first, the same way `without_data_names` blanks names. Do **not** change `BANNED_TERMS`. | Section 13.5. |
| `tests/advice_ban.py` | Add `SO_QUOTES_JS` and `so_quotes(page)`, which return every `quote` string in `window.SCREENER_SECOND_OPINION.so[*].bull/bear` and raise if the payload is loaded but yields none while cards exist. | |
| `tests/test_advice_ban_scope.py` | Leave `MASK` (`without_data_names`) as the required mask. New tests call both masks, so they pass the sweep unchanged. | |
| `tests/conftest.py` | Add an autouse fixture that monkeypatches `second_opinion.paths.LATEST` to a path that does not exist, `second_opinion.paths.LOG_DIR` to an empty folder, and (v6) `second_opinion.paths.FEED_DIR` to an empty folder and the follow-list path to one that does not exist, so no test reads the PC's real `latest.json` or the repo's tracked daily logs. Tests that need one pass `second_opinion_latest=` explicitly. Optional speed-up (thousands of tests run it): take the folder once per session from a session-scoped fixture (`tmp_path_factory.mktemp("so_latest") / "absent.json"`) instead of a per-test `tmp_path`; keep the patch itself in the function-scoped autouse fixture (`monkeypatch` is function-scoped), and after `yield` delete the file if a test created it (`unlink(missing_ok=True)`), so it stays absent for the next test. Per-test `tmp_path` is the simple, always-safe form. | I7, premise rule (CLAUDE.md ~:754). |
| `claims.py` | Register `second_opinion.move_words`, `second_opinion.coverage_line`, `second_opinion.results_due`, `second_opinion.shift_receipt`, `second_opinion.agreement_lean`, `second_opinion.firm_level`, `second_opinion.distribution_line` and `second_opinion.watch_status` (section 13.7). | `tests/test_claims_register.py`. |
| `OWNER_FOCUS.md`, `DECISIONS.md`, `plan/dashboard-inventory.md`, `NIGHTLY_LOG.md` | Records (section 16). | Rules 8 and 9. |

Do **not** touch `config.yaml`, `factor_engine.py`, `calc_trace.py`, `portfolio_constructor.py`, `improvement_engine.py`, `scripts/write_signals.py`, `context_signals.py`, `context_eval.py` or `data/context_log/`.

---

## 3. Data layout and exact shapes

### 3.1 `data/second_opinion/` (gitignored)

```
data/second_opinion/
  latest.json                         # section 3.2; replaced atomically at the end of every nightly run
  settings.local.json                 # optional machine overrides (section 15.2)
  status/last_run.json                # section 3.5
  status/nightly.log                  # Python logging, one writer
  cache/submissions/CIK##########.json      # {"fetched_at_utc": ..., "data": <SEC JSON>}; refetched nightly
  cache/headers/{acc_nodash}.txt            # <acc>-index-headers.html text; kept forever
  cache/docs/{cik}/{acc_nodash}/{filename}  # raw primary docs and EX-99.1, kept forever
  cache/text/{acc_nodash}/{doc_key}.json    # cleaned sections, section 4.4; key includes EXTRACTOR_VERSION
  cache/news/{TICKER}/{YYYY-MM-DD}.json     # fetched headlines (titles stay here; never published)
  cache/news_screened.json                  # url_sha256 -> {screened_at, category, about_this_company, ...}
  vintages/{TICKER}/{vintage}__{prompt_version}.json   # frozen per-name read (section 3.3)
  runs/{run_id}/run.json              # what the run did (section 7.4)
  runs/{run_id}/packs/{TICKER}.xml    # the exact pack text sent
  runs/{run_id}/calls/{TICKER}/{nn}_{stage}.json      # one per CLI call (section 3.4)
  eval/queue.json                     # pending evaluation-track filings
  eval/reads/{TICKER}/{accession}.json # evaluation-track and Test 1 reads (EVALUATION-SPEC.md)
  eval/test1/...                      # Test 1 state and outputs
  measurements/section-sizes-{date}.json   # milestone 2
  measurements/steadiness-{date}.json      # milestone 4: bias check by position, judge steadiness (9.6)
  cache/text_change/{acc_nodash}.json      # text-change record per scored filing (4.6)
  ref/sim10q_{period}.json                 # reference distribution for 10-Q similarity (4.6)
  falsifiers/{TICKER}.jsonl                # stored structured falsifiers and their resolution (10.6)
  events/events.jsonl                      # append-only official records, dated by first seen (10.5)
  events/raw/{source}/{YYYY-MM-DD}.json    # raw agency responses, kept 30 days
  eval/q_code.parquet                      # Q_code per scored filing (EVALUATION-SPEC.md 4.3)
  eval/fundamentals.parquet                # fundamentals-outcome index per scored filing (EVALUATION-SPEC.md 4.7)
  eval/knowledge-probe-{alias}-{date}.json # v6 R4 (EVALUATION-SPEC.md 3.1)
  eval/gate-report-{date}.json             # v6 R8 (EVALUATION-SPEC.md 2.1)
  cache/prepared/{acc_nodash}.json         # v6: prepared-remarks exhibit text and its match record (4.2 rule 6)
  followed/vintages/{TICKER}/{vintage}__{prompt_version}.json   # v6: followed-name reads (17.4); private, never shown
  investor_feed/feed.json                  # v6: the investor feed (17.3); private, never published
  investor_feed/alerts.jsonl               # v6: append-only alerts for the investor (17.5)
  investor_feed/followed_seen.json         # v6: the follow list as last read, with its sha256 (17.4)
  preview/                            # first-week local preview (section 13.8)
```

### 3.2 `latest.json` (schema 1)

Written only by `nightly.py`, with `atomic.write_json_atomic` (write `latest.json.tmp`, flush, `os.fsync`, `os.replace`), with `ensure_ascii=False`, UTF-8 and no BOM. `status` is `"complete"` whenever the run reached its write step. A run cut short by a usage limit, the call cap, the time budget or an SEC refusal still writes a complete file: names read tonight carry tonight's reads, and every other name carries its frozen read for an unchanged vintage, or a state saying why it has none. A crash writes nothing, and the previous file stands until it is 36 hours old.

```json
{
  "schema": 1,
  "status": "complete",
  "run_id": "2026-12-17T2115-3f9a1c",
  "prompt_version": "v1",
  "started_at_utc": "2026-12-18T03:15:02Z",
  "finished_at_utc": "2026-12-18T05:02:47Z",
  "finished_at_local": "2026-12-17T23:02:47",
  "source_run": {"run_id": "b7d5dba47b3e", "run_timestamp": "2026-12-16T02:00:07.039451"},
  "early": true,
  "stopped_early": null,
  "rubric": {
    "weights": {"business_quality": 0.25, "financial_strength": 0.15, "risk_red_flags": 0.20,
                "fundamental_momentum": 0.20, "capital_allocation": 0.20},
    "places_scale": 2.5, "places_cap": 5, "min_usable_dims": 3
  },
  "models_observed": {"lens": "<model id from modelUsage>", "advocate": "...", "judge": "...",
                      "support": "...", "plain_judge": "...", "prior": "...", "news": "..."},
  "cli": {"version_line": "<first line of claude --version>",
          "effort": {"news": "low", "lens": "low", "support": "low", "advocate": "medium",
                     "plain_judge": "medium", "prior": "medium", "judge": "high"}},
  "judge_design": "two_plus_adaptive_third",
  "usage": {"calls": 112, "failed_calls": 3, "input_tokens": 0, "output_tokens": 0,
            "cache_read_tokens": 0, "cost_usd_estimate": 0.0, "cost_usd_by_model": {"<model id>": 0.0}},
  "tracked_since": "2026-12-18",
  "names": {
    "APA": { "...": "per-name entry, below" }
  }
}
```

`stopped_early` is one of `null`, `"usage_limit"`, `"call_cap"`, `"time_budget"`, `"sec_refused"`, `"auth"`, `"cli_missing"`. `judge_design` is `"two_plus_adaptive_third"` (Option B, the default) or `"four_runs"` (Option A), whichever milestone 4 chose (9.1); the pre-registration records the same value.

Per-name entry (the same object is the frozen vintage file's `read` field):

```json
{
  "ticker": "APA", "cik": 1841666, "company": "APA Corporation", "sector": "Energy",
  "state": "read",
  "vintage": "a1b2c3d4e5f6",
  "read_at_utc": "2026-12-18T03:41:10Z",
  "early": true,
  "filings_read": [
    {"form": "10-K", "filed": "2026-02-19", "period": "2025-12-31", "accession": "0001841666-26-000012",
     "url": "https://www.sec.gov/Archives/edgar/data/1841666/000184166626000012/apa-20251231.htm",
     "sections": ["Item 1A", "Item 3", "Item 7", "Item 9A"]}
  ],
  "summary": "string <= 300 chars, judge run 1, word-checked",
  "bull": [ { "point": "see 3.2.1" } ],
  "bear": [ { "point": "see 3.2.1" } ],
  "dimensions": {
    "business_quality": {
      "run1": "0", "run2": "0", "run3": null,
      "status": "agreed",
      "combined": 0.0, "weight": 1.0,
      "deciding": [{"side": "bear", "point_id": "P2"}],
      "reason": "run 1 rationale, word-checked, <= 300 chars",
      "contested_note": null
    }
  },
  "q": 0.1875, "a": 1.0, "usable_dims": 4, "places": 0,
  "plain": {"dimensions": {"business_quality": "0", "...": "..."}, "q": 0.21},
  "prior": {"dimensions": {"business_quality": "+1", "...": "..."}, "q": 0.40},
  "judge_order": {"run1": {"dims": ["risk_red_flags", "business_quality", "..."], "anchors": "up"},
                  "run2": {"dims": ["..."], "anchors": "down"}, "run3": null},
  "text_change": {"form": "10-Q", "accession": "...", "comp_accession": "...", "cos_tf_doc": 0.912,
                  "cos_tf_1a": null, "cos_tf_mdna": 0.884, "rf_added": null, "rf_removed": null,
                  "rf_10q_updated": true, "ref_pctile_doc": 0.31, "added_titles": []},
  "earnings_quality": {"accruals_to_assets": -0.031, "cash_conversion": 1.18},
  "headline_metrics": ["free cash flow", "production volumes"], "metrics_dropped": ["realized price per barrel"],
  "flags": [ { "flag": "see 10.1" } ],
  "flags_checked": {"restatement": "checked", "late_filing": "checked", "going_concern": "checked",
                    "material_weakness": "not_checked"},
  "news": {"date": "2026-12-03", "category": "regulatory_or_legal", "outlets": ["reuters.com", "apnews.com"],
           "count": 2, "already_in_filings": false},
  "insider": {"window_days": 90, "open_market_buys": 0, "buy_value_usd": 0, "open_market_sales": 3,
              "sale_value_usd": 1840000, "dropped_plan": 2, "dropped_small": 1},
  "records": [{"text": "...", "url": "https://www.cms.gov/...", "source": "cms_coverage", "first_seen": "2026-12-03"}],
  "records_checked": {"cms_coverage": "checked", "fedreg": "checked", "openfda": "not_checked", "sec_8k_scan": "checked"},
  "previous": {"vintage": "...", "read_at_utc": "...", "first_read_at_utc": "...",
               "dims": {"business_quality": {"status": "agreed", "combined": 1.0}},
               "point_keys": ["<sha256 of verified quote>"], "places": 0},
  "data_gaps": ["code: no 10-Q Part II Item 1A found", "judge: debt maturities by year not in the excerpts"],
  "pre_mortem": ["...", "...", "..."],
  "monitors": {"bull_points": 5, "bear_points": 4, "bear_conceded": false,
               "bull_chars": 1402, "bear_chars": 1288, "swap_differences": 1, "third_run": false,
               "points_total": 10, "points_kept": 6,
               "better_supported": {"run1": "bull", "run2": "bull"}},
  "newer_filing_since_read": null,
  "call_dir": "runs/2026-12-17T2115-3f9a1c/calls/APA"
}
```

`state` values: `"read"`; `"not_read_yet"` (new to the list, no frozen read); `"failed"` (a stage failed twice; `reason` set); `"no_filing_text"` (no usable 10-K/10-Q text); `"no_cik"`.

`dimensions[d].status` is one of `"agreed"`, `"one_apart"`, `"settled_by_third"`, `"split"` or `"cannot_assess"` (section 9.1). `combined` is `null` unless the status is agreed, one_apart or settled_by_third. `run3` is set only when the third run (9.1) ran.

v6 adds three things to this file. Per name: `industry_context` (5.4; code-written lines, or null), `prepared_remarks` rows in `filings_read` when an exhibit was used (4.2 rule 6), and `xchk_note` (4.5). At the top level: `monitors.skew` (7.4). Followed-name reads (17.4) are written under `followed/` and are never in `names`.

`plain` and `prior` are logged only and are never copied into the payload (I9). `previous` is copied from the prior frozen vintage file when a new vintage is read and carried unchanged otherwise; `first_read_at_utc` is the first night this vintage was read (for "What changed since the last read", 13.3). **Code-only fields are refreshed every night, even when the read is carried from a frozen vintage file:** `flags`, `flags_checked`, `news`, `insider`, `records`, `records_checked`, `newer_filing_since_read`. Everything a model wrote stays as frozen.

#### 3.2.1 A shown point

```json
{"side": "bull", "point_id": "P1", "dimension": "financial_strength",
 "claim": "<= 240 chars, word-checked, number-checked",
 "quote": "<the verified span, exactly as it stands in the pack text, <= 300 chars>",
 "source_label": "10-Q filed Nov 5, 2026, Part I Item 2",
 "url": "https://www.sec.gov/Archives/edgar/data/.../....htm",
 "speaker": "management_mdna", "entity": "company",
 "support": "yes", "issues": [],
 "falsifier": {"metric": "operating_margin", "direction": "below", "threshold": "18.0", "by": "next_10Q",
               "text": "<= 200 chars", "checkable": true},
 "cited_by_judge": 2}
```

Only points that passed the code gate and the support check (`yes` or `partly`) are stored. The view shows up to 3 per side. `falsifier` is the structured falsifier after the gates of 10.6 (`checkable` false when code turned it into `not_checkable`), or `null` when its text failed the word or number check.

### 3.3 Frozen vintage file `vintages/{TICKER}/{vintage}__{prompt_version}.json`

`{"vintage": ..., "prompt_version": ..., "pack_sha256": ..., "written_at_utc": ..., "read": <per-name entry>, "raw_stage_outputs": {stage: parsed JSON}, "judge_order": <the permutations of 9.7>, "point_maps": <the A1../B1.. mappings per run>}`. It is written once and never rewritten. If the vintage and prompt version are unchanged, the next nights copy `read` into `latest.json` without any call, so readers see stable text.

### 3.4 Call log `runs/{run_id}/calls/{TICKER}/{nn}_{stage}.json`

`{"stage", "attempt", "model_alias", "effort", "model_observed", "model_family_ok", "model_pinned", "model_pin_ok", "system_prompt_sha256", "schema_sha256", "input_sha256", "input_chars", "argv_redacted", "started_at_utc", "seconds", "exit_code", "timed_out", "is_error", "subtype", "terminal_reason", "api_error_status", "num_turns", "usage", "model_usage", "total_cost_usd", "cost_usd_by_model", "stdout_head" (first 4000 chars), "stderr_tail" (last 2000), "structured_output" (or null), "validation_error" (or null), "words_hits" (list)}`. Never log environment variables.

### 3.5 `status/last_run.json`

Written in `finally:`: `{"run_id", "started_at_utc", "finished_at_utc", "exit_code", "ok", "stopped_early", "names_read", "names_carried", "names_failed": [{"ticker","reason"}], "calls", "failed_calls", "sec_requests", "sec_refusals", "news_requests", "events_requests", "events_not_checked": [sources], "auth_problem": bool, "usage_limit": bool, "claude_exe", "claude_version_line", "cost_usd_by_model", "third_runs", "prior_calls", "eval_reads", "test1_reads", "model_mismatches"}`.

### 3.6 Tracked daily log `data/second_opinion_log/YYYY-MM-DD.json`

Written by `publish.write_daily_log(run_dir, run_day)` in step 11.5, on universe runs only, never mid-session. It is one file per run day, overwritten by a later full run the same day. Its shape:

```json
{"schema": 1, "run_day": "2026-12-18", "source_run_id": "<this run's id>",
 "freshness_now": "<meta.json start_time>",
 "latest": {"present": true, "status": "complete", "run_id": "...", "finished_at_local": "...",
            "age_hours": 3.0, "used": true, "reason_unused": null},
 "reorder_hidden": false, "publish_view": false,
 "published_top": [["APA", 1, 73.5], ["HST", 2, 72.9]],
 "second_order": [["APA", 1, 0], ["EXPE", 2, 1]],
 "dist": {"higher": 2, "lower": 1, "same": 3, "not_read": 19, "flagged": 0, "of": 25},
 "names": {"APA": {"vintage": "...", "prompt_version": "v1", "q": 0.1875, "a": 1.0, "places": 0,
                   "dims": {"business_quality": 0.0}, "plain_q": 0.21, "prior_q": 0.40,
                   "firm": "mixed", "flags": ["late_filing"]}},
 "new_read_hashes": {"vintages/APA/a1b2...__v1.json": "<sha256>",
                     "eval/reads/MSFT/0000950170-26-000123.json": "<sha256>"}}
```

`new_read_hashes` lists every file under `vintages/` and `eval/reads/` whose mtime is after the previous daily log's `freshness_now` (rule 15 of `background-plan-v3.md` §2: the commit timestamps the scores). `publish.write_daily_log` and the generator compute the order with the **same** function, `view.second_order(...)`. `dist` holds the same counts as the payload's distribution line (13.3), so the "Its own record" ledger can be rebuilt from these logs alone. `publish.recent_logs(log_dir, n)` returns the newest `n` logs (newest first, unreadable files skipped) and is pure apart from reading that folder. `write_daily_log` returns the one-line summary that step 11.5 prints, for example `Second opinion: 23 of 25 read (last read 2026-12-17 23:02, 3h old); 2 not read yet`. Print these lines prefixed `ATTENTION - SECOND OPINION ` (the morning brief lifts `ATTENTION - `, `scripts/write_brief.py:282-290`) when: on a weekday the latest file is missing or older than 36h; `status/last_run.json` has `auth_problem`, `usage_limit` or `stopped_early == "sec_refused"`; or more than 5 names failed.

This log is **not** written to `data/context_log/` and is not read by `context_eval.py`. A filings-based reading changes quarterly, and `plan/context-layer.md:400-410` forbids logging such a signal there until it counts by vintage. Evaluation reads this log and counts by vintage (EVALUATION-SPEC.md).

### 3.7 The payload `dashboard_second_opinion.js`

Framing: `window.SCREENER_SECOND_OPINION = ` + `payload_json(obj)` + `;`, the same framing and strict JSON (`allow_nan=False`) as the other three. Top-level keys are exactly `so_meta` and `so`.

```json
{
 "so_meta": {
   "state": "ok",
   "message": null,
   "last_read_local": "2026-12-17T23:02:47",
   "tracked_since": "2026-12-18",
   "early": true,
   "reorder_hidden": false,
   "cap": 5,
   "order": ["APA", "EXPE", "HST", "MU", "BBY", "EG", "CF"],
   "coverage": {"read": 22, "not_read_yet": 2, "failed": 1, "flagged": 1, "flags_not_checked": 1, "of": 25},
   "credits": {"news": "GDELT Project", "news_url": "https://www.gdeltproject.org/",
               "records": [{"name": "Federal Register", "url": "https://www.federalregister.gov/"}]},
   "dist": {"higher": 2, "lower": 1, "same": 3, "not_read": 19, "flagged": 0, "of": 25},
   "since": {"prev_date": "2026-12-15", "read_again": ["MU", "DXCM"], "changed_place": ["EXPE", "MU", "EG"],
             "newer_filing_waiting": []},
   "last_filing": "2026-11-05",
   "record": {"tracked_since": "2026-12-18", "prereg_date": null, "nights": 1, "show_ledger": false,
              "ledger": [{"d": "2026-12-18", "read": 6, "higher": 2, "lower": 1, "same": 3, "unread": 19}]}
 },
 "so": {
   "EXPE": {
     "pub": 3, "pos": 2, "move": 1, "places": 1, "chip": "1 place higher",
     "state": "read", "early": true, "read_date": "2026-12-17",
     "summary": "...",
     "bull": [{"claim": "...", "quote": "...", "label": "10-Q filed Nov 5, 2026, Part I Item 2", "url": "https://www.sec.gov/..."}],
     "bear": [],
     "dims": [{"key": "business_quality", "name": "Business quality", "score": 1.0, "status": "agreed",
               "reason": "...", "contested": null}],
     "contested_count": 0,
     "filings": [{"label": "10-K filed Feb 6, 2026", "url": "https://www.sec.gov/..."}],
     "stale": null,
     "gaps": ["..."],
     "pre_mortem": ["..."],
     "news": "News, Dec 3, 2026: a regulatory or legal development about the company (2 outlets). Not in the filings read; not weighed.",
     "due": "Results due Dec 18, 2026; this read is from filings before them.",
     "insider": "Open-market trades by officers and directors, last 90 days: 0 purchases; 3 sales ($1.8 million).",
     "flags": [{"level": "hard", "text": "Late-filing notice (NT 10-Q)", "date": "2026-11-15", "url": "https://www.sec.gov/..."}],
     "records": [{"text": "Medicare coverage proposal posted, Dec 3, 2026: ...", "url": "https://www.cms.gov/medicare-coverage-database/..."}],
     "records_line": null
   }
 }
}
```

v5 adds these per-name fields (`so[t]`), all computed in `view.build_payload` by code and copied, never recomputed in the browser (shapes from `research/view-design.md` Part 5, with two renames: its `events` is `dates` here, and the official-records block is `records`):

```json
"shift": {"own": 1, "net": 2, "q": 0.34375, "a": 0.84375, "scale": 2.5, "cap": 5, "forced": null,
          "because": ["EG"], "usable": 4},
"dims": [{"key": "business_quality", "name": "Business quality", "score": 0.5, "status": "one_apart",
          "runs": ["+1", "0"], "weight": 0.25, "w_used": 0.5, "reason": "...", "contested": null}],
"agree": [{"dim": "business_quality", "cat": "Quality", "q": 78.0, "q_lean": "high", "r_lean": "positive", "match": "same"}],
"bull": [{"claim": "...", "quote": "...", "label": "...", "url": "https://www.sec.gov/Archives/...#:~:text=...",
          "dim": "fundamental_momentum", "support": "yes"}],
"bull_n": 3, "bear_n": 2,
"filings": [{"label": "10-K filed Oct 9, 2026", "url": "...", "form": "10-K", "filed": "2026-10-09",
             "period": "2026-09-03", "age_days": 68}],
"dates": [{"d": "2026-09-30", "k": "release", "t": "Earnings release"},
          {"d": "2026-12-17", "k": "due", "t": "Results due", "est": false}],
"watch": [{"dim": "fundamental_momentum", "side": "bull", "text": "...", "status": "due",
           "status_text": "Not yet tested; next results due Dec 17, 2026"}],
"firm": {"level": "mixed", "agreed": 2, "one_apart": 1, "split": 1, "cannot": 0, "kept": 6, "total": 10},
"changed": {"prev_date": "2026-11-12", "first_date": "2026-12-16", "nights": 1, "trigger_form": "10-Q",
            "trigger_date": "2026-11-05", "parts": [{"key": "business_quality", "from": "+1", "to": "0"}],
            "added": 1, "removed": 2, "chip_from": "1 place higher"}
```

`runs` uses the strings `"-2"`..`"+2"` and `"?"` for cannot assess, with a third entry when the third run ran. `bull_n`/`bear_n` count every stored point on that side (the card shows up to 3). `changed` is `null` when there is no earlier read. `records_line` is `"Official records: not set up for this company yet."` when the ticker has no `event_entities` entry, else `null`. v6 adds `ind` (5.4): `{"drivers": [...], "none_found": bool}` or null, code-written from `industry_links.json`, for the card's link to the stock sheet's "What moves this stock" card (13.3). `record.show_ledger` is false until the ledger rule of 13.3 is met. Every field is listed in `view.PAYLOAD_FIELDS`, and a test asserts the payload has no other key. Size: about +1.3 KB per read name and +0.4 KB in `so_meta` (`research/view-design.md` 5.4, an estimate); the file loads only on demand, so first paint is untouched.

The placeholder is `view.placeholder(reason)`, where reason is one of `"missing"`, `"stale"`, `"incomplete"`, `"error"`, `"disabled"`. Its `state` is `"none"`; its `message` is `"No second opinion tonight."` (or, for `disabled`, `"The second opinion is not switched on yet."`); `so` is `{}`; and it still carries `credits` and `cap`. A test asserts that the placeholder serialises to at least 200 bytes, the `$OutputChecks` floor.

Name strings come from the payload of the same run (`table_data` Company), never from `latest.json`. Every URL must (a) start `https://www.sec.gov/Archives/edgar/data/` (a point's quote link may end in a `#:~:text=` fragment built by code, 13.3), or (b) be one of the credit URLs, or (c) start with one of `settings.RECORD_URL_PREFIXES`, used only by official-records lines (10.5). The generator drops any other URL, and the test `test_every_url_is_on_the_allowed_list` pins the rule.

---

## 4. Extraction pipeline (code only)

### 4.1 SEC access (`edgar.py`)

- Identity comes from `insider_activity.user_agent()` (env `SEC_USER_AGENT` or `data/sec/user_agent.txt` under `SHARED_ROOT`). If it returns `None`, make no SEC request; use the cache only and record `sec_identity_missing`.
- The client is `insider_activity.Edgar(ua)`, reused as is: 0.13 s floor, gzip, 30 s timeout, 3 tries on 429/5xx. The wrapper adds three things:
  - **Pacing.** At least 1.0 s between requests to `www.sec.gov` (CLAUDE.md :437, "it refused a burst (HTTP 403)"). `data.sec.gov` uses the client's own floor.
  - **Refusal.** On HTTP 403, or on a 429 that survives the client's retries, set `refused=True`. Sleep 600 s once if the night's time budget has at least 20 minutes left, then retry that one request once. A second refusal stops all SEC traffic for the night (`stopped_early="sec_refused"` if nothing else stopped it), and every later fetch is served from cache or fails as `sec_refused`. Never retry 403 in a loop.
  - **404** is logged and the document skipped. **5xx/timeout** after the client's tries counts as a missing document.
- CIK: `data/universe_history/ticker_ciks.json` `["ciks"][ticker]`. Fall back to `insider_activity.ticker_map(edgar)`. Key normalisation: `ticker.upper().replace(".", "-")`. Two tickers with one CIK (GOOGL/GOOG) share one fetch.
- Submissions: `https://data.sec.gov/submissions/CIK{cik:010d}.json`, fetched once per night per CIK and cached. Use `filings.recent` only; never page `files[]`. Split `items` on `","`.
- Document URL: `https://www.sec.gov/Archives/edgar/data/{int(cik)}/{acc_nodash}/{primaryDocument}`.
- Headers page: `https://www.sec.gov/Archives/edgar/data/{int(cik)}/{acc_nodash}/{acc}-index-headers.html`, cached forever. It gives (a) the registrants, via `sec_fundamentals.filing_registrants(header)`, so two or more CIKs mark a combined filer; and (b) the document list. Parse `<TYPE>` and `<FILENAME>` pairs to find `EX-99.1` (or `EX-99`) in an Item 2.02 8-K.
- Primary documents and exhibits are cached forever by accession. Never download the `.txt` full submission.

### 4.2 Which documents

For a top-25 read (`as_of = now`):
1. The latest original `10-K` (or `10-KT`). Ignore `/A` for text; record the newest `/A` date as info.
2. The latest original `10-Q`, if filed after that 10-K.
3. The latest `8-K` whose items include `2.02`, and its `EX-99.1` (earnings release).
4. For flags (section 10.1): every 8-K in the last 24 months, plus `NT 10-K`, `NT 10-Q` (with `/A`), `CORRESP` and `UPLOAD` in the last 12 months. v5 also fetches the text of: each NT filing's primary document (for the Part IV reason, 10.1); each `UPLOAD` letter in the last 12 months (comment-letter topics); each 5.02 8-K in the last 12 months (officer narrowing); and each 7.01 or 8.01 8-K, with its EX-99.1, in the last 90 days (regulator-event scan). All are cached forever by accession, so after the first night only new filings cost a request.
5. For text change (4.6): the comparison filing. For a 10-K, the prior fiscal year's 10-K (already fetched for the Item 1A marks). For a 10-Q, the original 10-Q whose `reportDate` is 365 days earlier, within ±20 days. If none is found, record the code data gap `"code: no comparison filing a year earlier"` and leave the text-change fields null.

6. **Prepared remarks (v6, R5).** For the Item 2.02 8-K of rule 3, take every exhibit after EX-99.1 (`EX-99.2`, `EX-99.3`, ...) whose `<DESCRIPTION>` on the headers page, or whose first 2,000 characters of cleaned text, matches `prepared remarks|CFO commentary|shareholder letter|letter to shareholders|supplemental|transcript` (case-insensitive). Clean it with `extract.html_to_text` like a release. An exhibit with under 1,000 characters of text after cleaning (for example a slide deck of images) is dropped with the code data gap `"code: an earnings exhibit had no readable text (images only)"`. Any part headed as a question-and-answer session is cut off at its heading (`^\s*(question[- ]and[- ]answer|q\s*&\s*a)\b`, line-anchored), because analysts' words are not the company's; the cut is recorded. The text becomes the pack source `Prepared remarks` (5.2), speaker `prepared_remarks`, capped at 15,000 characters. Cache: `cache/prepared/{acc_nodash}.json` = `{exhibit, description, matched_on, chars, qa_cut_at}`. **How many S&P 500 companies furnish such text is not measured**; milestone 2 counts it from the cached Item 2.02 8-Ks of the top 30 and reports it (`research/qual-update.md` 1.4).

**Earnings-call transcripts are not used.** No free source both allows automated fetching and allows use on a public page: the free transcript site's terms forbid automated access, the free API key is for personal non-commercial use only (and anything on the public site counts as commercial under its terms), and the other sources are paid, preview-only or have unread terms (`research/qual-update.md` 1.4). The prepared-remarks exhibit above is the only call-related text the job reads.

For Test 1 and the evaluation track (`as_of = the scored filing's acceptanceDateTime`): the same selection, restricted to `acceptanceDateTime <= as_of`. The scored 10-Q or 10-K is always included, and so is its comparison filing (rule 5).

### 4.3 HTML to text (`extract.html_to_text(html) -> Document`)

Use `html.parser.HTMLParser` (stdlib). Rules:
- Drop the content of `script`, `style`, `head`, `ix:header`, `ix:hidden`, and any element whose `style` contains `display:none` (case and spacing insensitive). Track skip depth by matching start and end tags. Void elements (`br, hr, img, meta, link, input`) never push.
- Unwrap every other `ix:*` tag (keep its text).
- **Tables are not prose.** Drop every `<table>` and its content. Where one stood, insert the gap marker line `[[GAP]]` (below) and record `tables_dropped += 1`. Numbers come from computed facts (4.5), never from tables.
- Block boundaries become newlines: `p, div, br, li, tr, h1-h6, section, article, ul, ol, dt, dd`.
- `html.unescape` the text (so `&amp;` becomes `&`). Then: `\xa0` to space; collapse runs of spaces and tabs; collapse 3+ newlines to 2; strip each line.
- Drop page furniture lines: `^\s*\d{1,3}\s*$`, `^\s*Table of Contents\s*$`, `^\s*Page \d+( of \d+)?\s*$` (case-insensitive). Dropping furniture does **not** insert a gap, because the sentence continues across the page.
- The result is `Document(text, tables_dropped, chars)`. Bump `EXTRACTOR_VERSION` (in `extract.py`) whenever these rules change; the text cache key includes it.

### 4.4 Sections (`extract.sections(doc, form) -> dict[str, Section]`)

Headings appear twice (table of contents and body). For each wanted item, find every match of its start pattern and slice to the nearest following end pattern; keep the **longest** slice. Patterns are case-insensitive and tolerate `Item 1A.`, `ITEM 1A:`, `Item 1A -`, en/em dashes and extra spaces.

**Every start and end pattern is anchored at the start of a line**: compile it as `(?im)^[ \t]*` + pattern (multiline, case-insensitive; spaces or tabs allowed before the heading). Headings stand on their own line after 4.3; an unanchored end pattern would cut a section at the first in-text cross-reference ("see Item 7"). An end pattern is `item\s*<n>\b` (for example `item\s*1a\b`), and the ends of one key are joined into one alternation searched from the end of the start match. The start patterns below are written without the anchor; `[-:\u2013\u2014]` means the literal characters (as `_SEP = r"\.?\s*[-:\u2013\u2014]?\s*"` in code):

| Form | Key | Start | Ends at the first of |
|---|---|---|---|
| 10-K | `Item 1` | `item\s*1\.?\s*[-:\u2013\u2014]?\s*business` | Item 1A, Item 1B, Item 2 |
| 10-K | `Item 1A` | `item\s*1a\.?\s*[-:\u2013\u2014]?\s*risk\s+factors` | Item 1B, Item 1C, Item 2 |
| 10-K | `Item 3` | `item\s*3\.?\s*[-:\u2013\u2014]?\s*legal\s+proceedings` | Item 4 |
| 10-K | `Item 7` | `item\s*7\.?\s*[-:\u2013\u2014]?\s*management[\u2019']?s\s+discussion` | Item 7A, Item 8 |
| 10-K | `Item 9A` | `item\s*9a\.?\s*[-:\u2013\u2014]?\s*controls\s+and\s+procedures` | Item 9B, Item 9C, Item 10 |
| 10-Q | `Part I Item 2` | `item\s*2\.?\s*[-:\u2013\u2014]?\s*management[\u2019']?s\s+discussion` | Item 3, Item 4 |
| 10-Q | `Part II Item 1` | `item\s*1\.?\s*[-:\u2013\u2014]?\s*legal\s+proceedings` | Item 1A, Item 2 |
| 10-Q | `Part II Item 1A` | `item\s*1a\.?\s*[-:\u2013\u2014]?\s*risk\s+factors` | Item 2, Item 3, Item 4, Item 5, Item 6 |
| 8-K EX-99.1 | `Release` | whole document | none |

Guards, applied to the chosen (longest) slice in this order; the first that applies sets `status`:
1. **`mdna_not_in_primary_doc`** (10-K Item 7 only): the slice is non-empty, under 5,000 characters, and `incorporated\s+(herein\s+)?by\s+reference` (case-insensitive) appears within its first 1,500 characters. Data gap `"code: 10-K Item 7 (MD&A) is incorporated by reference; not in the primary document"`. Banks often put MD&A in an EX-13; v1 does not fetch EX-13. This check runs **before** the floor, because such an Item 7 is always under 2,000 characters and would otherwise read as `missing`.
2. **`missing`**: the slice (empty if there was no match) is under its floor: 2,000 characters, or 300 for 10-K Item 3, 10-K Item 9A and the three 10-Q Part II items (often short). Data gap `"code: {10-K|10-Q} {key} not found in the primary document"`, for example `"code: 10-K Item 7 not found in the primary document"`.
3. **`pointer`** (10-Q Part II Item 1A only): at least 300 characters, under 2,000 characters, and `annual\s+report\s+on\s+form\s+10-k` (case-insensitive) appears in it, i.e. it refers back to the Form 10-K and typically says "no material changes". It is kept as is, as a normal source at order 6, with no data gap. (A pointer under 300 characters is `missing` by guard 2.)
4. **`ok`** otherwise.

`Section` is `(key, text, chars, status, data_gap, candidates)`, where `candidates` counts the heading matches seen (TOC plus body), for the `extract` printout.

**Item 1A change marking (10-K only).** If the prior year's 10-K is in the cache or can be fetched within the night's SEC budget, split both Item 1A texts into paragraphs. A **paragraph** is a blank-line block: `re.split(r"\n\s*\n", text)`, each piece stripped, empty pieces and bare `[[GAP]]` lines dropped (`extract.paragraphs`; the pack's trimming uses the same function). Give each current paragraph its best `difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()` against the prior paragraphs (compare only candidates whose length is within ±40% of the current paragraph's: skip when `abs(len(prior) - len(current)) > 0.40 * len(current)`). **`autojunk=False` is required**: with the default, every character that makes up over 1% of a 200+ character string is treated as junk, and an edited risk-factor paragraph scores about 0.16 against its own prior version (measured on the M1 fixture), so it would read as `new`. A paragraph is `new` below 0.60 (and when no candidate is compared), `changed` from 0.60 to below 0.90, and `same` otherwise. Marks are `{"index", "status", "ratio", "chars"}` per current paragraph. The pack (section 5) puts new and changed paragraphs first, as their own source labelled `Item 1A Risk Factors (new or changed since prior 10-K)`. **With no prior-year 10-K** (not cached and not fetched within the budget), there are no marks: the whole Item 1A goes in as one source at order 9 (`10-K Item 1A unchanged`, section name `Item 1A Risk Factors`), and order 3 is empty.

Cache: `cache/text/{acc_nodash}/{doc_key}.json` = `{"extractor_version", "accession", "doc", "chars_total", "tables_dropped", "sections": {key: {"text", "chars", "status": "ok|missing|pointer|mdna_not_in_primary_doc"}}, "item1a_marks": [...]}`.

### 4.5 Computed facts (`facts.py`)

Read `SHARED_ROOT/data/sec/pit/facts.parquet` (written weekly by `sec_fundamentals.refresh_companyfacts`; this job never refreshes it). Filter `ticker`, `form in PERIODIC_FORMS` and `filed <= as_of.date()`. For each concept group below, take the latest value, using the first concept present in the order listed:

| Fact line | Concepts (first present) |
|---|---|
| Revenue, latest quarter and same quarter a year earlier; four quarters to period end vs the prior four | **v6: never listed here.** `facts.py` imports `filed_revenue.REVENUE` (the family `sec_crosscheck.REVENUE` is pinned equal to) and, for a fiscal-year figure, calls `filed_revenue.revenue_fields`. CLAUDE.md (~:979-982): a concept joins the revenue family only by rule R1-R3, never for named stocks, and the latest fiscal year is one a 10-K reported. A concept that is not in `sec_fundamentals.FACT_CONCEPTS` is not in `facts.parquet` at all and would need a fetch change this spec does not plan. |
| Operating income, the same periods | `OperatingIncomeLoss` |
| Net income, the same periods | `NetIncomeLoss`, `ProfitLoss` |
| Operating cash flow, year to date and four quarters | `NetCashProvidedByUsedInOperatingActivities` |
| Capital expenditure | `PaymentsToAcquirePropertyPlantAndEquipment`, `PaymentsToAcquireProductiveAssets` |
| Free cash flow (computed) | OCF minus capex, same window |
| Cash | `CashAndCashEquivalentsAtCarryingValue`, `CashCashEquivalentsAndShortTermInvestments` |
| Debt | `LongTermDebt` + `DebtCurrent` or `LongTermDebtCurrent` + `ShortTermBorrowings` + `CommercialPaper` (where present) |
| Dividends paid | `PaymentsOfDividendsCommonStock`, `PaymentsOfDividends` |
| Diluted shares, latest quarter vs a year earlier | `WeightedAverageNumberOfDilutedSharesOutstanding` |
| Operating margin, latest quarter and the same quarter a year earlier (computed) | operating income ÷ revenue, same periods |
| Net debt, latest (computed) | debt minus cash, same date |
| Total assets, latest and four quarters earlier (for accruals; no line of its own) | `Assets` |
| Accruals to assets, four quarters (computed) | (net income − operating cash flow) over the four quarters ÷ the average of total assets at period end and four quarters earlier |
| Cash conversion, four quarters (computed) | operating cash flow ÷ net income over the four quarters; left out with the line `not meaningful: net income at or below zero` when net income ≤ 0 |

**Agreement with the screener's own reading (v6).** Before writing any revenue line, read the run's `kpis.revenue_source.left_out` (first paint, `dashboard_data.js`). If the ticker is there (APA, rank 1 on 2026-12-29, is), write no revenue line and no line computed from revenue (operating margin), and add the code data gap `"code: the screener left revenue empty for this company: {its reason}"`, so the pack and the published score never disagree on revenue. Then read `stock_detail[t].xchk` (gaps between the screener's inputs and the filings for `rev`, `ni`, `ocf`, `ta`, `eq`); for each gap whose absolute value is at least 0.01, add one fact line, for example `The screener's own net income input differs from the filed figure by 12.0%.`, and store it as `xchk_note`. These are read-only uses of the published payload; nothing is written back.

Quarterly values are derived from durations of 80-100 days, and year-to-date values by differencing the same fiscal year. A fact that can't be derived is left out (no line), and a code data gap is added. Write each line as plain prose with units: `Revenue, quarter ended 2026-09-30: 1,344.0 million USD. Same quarter a year earlier: 1,210.1 million USD. Change: +11.1%.` Numbers are formatted with commas, one decimal, in millions; percentages have one decimal. This text is a pack source with `speaker="computed_from_xbrl"`, so it can be quoted and number-checked like any other.

The two earnings-quality lines read, for example: `Accruals, four quarters to 2026-09-30: net income minus operating cash flow was -3.1% of average total assets.` and `Cash conversion, four quarters to 2026-09-30: operating cash flow was 1.18 times net income.` They are stored in `latest.json` as `earnings_quality` and in the vintage file. Why they are here although the composite's Quality category already holds an accruals input: models are shown to over-weight accruals when they must work the arithmetic out themselves, and a computed line reduces that (`research/ai-research.md` A6; moderate evidence, one recent working paper). They are offloaded arithmetic for the judge, not a new signal. `research/signals.md` §3 warns that accruals double count the composite; the `|spearman(Q, composite)| > 0.8` alert (7.4) watches for an echo. Sector percentiles of these facts are **off** (`settings.SECTOR_PERCENTILES = False`); turning them on needs a new registry entry.

### 4.6 Text change (`text_change.py`, code only)

What it is: a description of **what changed** in the scored filing against the same company's filing a year earlier. It is never called predictive on the page or in a prompt. Evidence in large caps is mixed: the original "Lazy Prices" paper found large effects across all firms, an unrefereed S&P 500 replication found no whole-document effect and a marginal Item 1A effect, and 10-Q risk-factor updates have been linked to lower future earnings surprises (`research/signals.md` §1, which lists what is unverified). It is used in two ways: as a pack fact the judge may read, and as a Test 1 control and a `Q_code` input (EVALUATION-SPEC.md 4.3), so the debate gets no credit for what this function already sees.

Functions (pure apart from the documents passed in):
- `similarity(a, b) -> {"cos_tf", "jaccard", "words_a", "words_b"}`: tokens are `re.findall(r"[a-z]+", text.lower())`; `cos_tf` is the cosine of `collections.Counter` vectors; `jaccard` is over token sets. Run on cleaned text (4.3), so tables and inline XBRL never count.
- `rf_headings(html, item1a_text) -> list[str]`: parses the raw 10-K HTML again with `html.parser` and collects runs inside `b`, `strong`, `i`, `em` or a `style` with `font-weight:bold|700`; keeps runs of 20-400 characters whose normalised text occurs inside the Item 1A section text. `extract.html_to_text` is **not** changed, so `EXTRACTOR_VERSION` and the milestone-1 tests stand.
- `rf_diff(cur, prior, thresh=0.80) -> {"added", "removed", "total", "added_titles"}`: a heading is matched when its best `difflib` ratio (`autojunk=False`) against the other list is at least 0.80. With fewer than 5 headings on either side, fall back to the paragraph `new` count from 4.4 for `added`, leave `removed` null, and add the code data gap `"code: Item 1A headings not parsed; paragraph marks used"`.
- `q_update(part2_item1a_text) -> bool | None`: `None` for empty text; `False` when the text is under 1,500 characters and matches `no material changes|have not been any material changes|no material change` (case-insensitive); otherwise `True`.
- `record(scored, comparison, tenk_pair=None) -> TextChange` with `{form, accession, comp_accession, cos_tf_doc, cos_tf_1a, cos_tf_mdna, jaccard_doc, rf_added, rf_removed, rf_total, rf_10q_updated, ref_pctile_doc, added_titles, data_gaps}`. Item 1A heading counts come from the latest 10-K and its prior, and only when that 10-K was filed within 12 months of `as_of`.
- `fact_line(tc) -> str`, for example: `What changed, 10-Q for the quarter ended 2026-09-30 against the same quarter a year earlier: word-use similarity 0.912 (a lower number means more change; 31st percentile of S&P 500 10-Qs filed Jul-Nov 2026). Risk factors updated in this 10-Q: yes. 10-K filed 2026-02-19: 2 risk-factor headings added and 1 removed against the prior 10-K.` Parts with no value are left out. The line passes `words.find_banned` and `numbers.check` (a test).

Reference distribution: Test 1 fetches about 1,000 S&P 500 10-Qs and their comparison filings; their `cos_tf_doc` values give `ref/sim10q_{period}.json` (sorted values and the period). Until that file exists, the percentile clause is left out and the line says nothing about a base rate.

Headline metrics (top25 mode only). The business-quality lens returns `headline_metrics`, 3-6 names of measures management stresses in the release or MD&A (PROMPTS.md 2). Code keeps a name only if it appears verbatim (case-insensitive) in the release or MD&A source text. They are stored per vintage. When a new vintage is read, code takes the previous vintage's kept names and lists those that no longer appear in the current release or MD&A text: `Measures stressed in the earlier release or MD&A and not found in this one: realized price per barrel.` That sentence joins the text-change source. In `filings_only` mode (Test 1 and the evaluation track) it is left out, so those reads stay comparable.

Cache: `cache/text_change/{acc_nodash}.json` holds the `TextChange` record. Tests: `tests/test_second_opinion_text_change.py` (BUILD-ORDER.md milestone 2); headline metrics in `tests/test_second_opinion_headline_metrics.py` (milestone 4, where the lens first returns them).

---

## 5. Evidence pack (`pack.assemble(...)` in M1, `pack.build(ticker, as_of, mode) -> Pack` in M2)

The pack is built in two layers, so milestone 1 can test it with no network:

- **`pack.assemble(ticker, company, sector, built, sources, *, flags=(), registrants=(), pack_cap=None, section_caps=None) -> Pack`** (milestone 1, pure). `built` is the ISO date string written into the pack. `sources` is a list of `SourceIn(kind, text, form="", filed="", period="", accession="", url="")`, where `kind` is one of the order keys in 5.2 and `filed` is `YYYY-MM-DD`. `flags` are the code flags' fixed phrases (at most 9 are written). `registrants` are names from the headers page. `pack_cap`/`section_caps` default to `settings.PACK_CAP_CHARS`/`settings.SECTION_CAPS`. It sorts, trims, escapes, numbers and renders the sources, and drops from the bottom to fit the pack cap. It reads no file, no network and no clock. It returns `Pack(ticker, text, source_map, data_gaps, combined_filer, chars, dropped_sources)`.
- **`pack.item1a_sources(current: SourceIn, marks) -> list[SourceIn]`** (milestone 1, pure): splits a 10-K Item 1A into `10-K Item 1A new_changed` and `10-K Item 1A unchanged` from the 4.4 marks; with no marks, one `unchanged` source holding the whole item.
- **`pack.material_accessions(used, filings, as_of)`** and **`pack.vintage(material, extractor_version=EXTRACTOR_VERSION)`** (milestone 1, pure; 5.3).
- **`pack.build(ticker, as_of, mode) -> Pack`** (milestone 2): selects documents through `edgar.py` (4.2), extracts sections (4.3-4.4), adds computed facts (4.5), the text-change source and added Item 1A headings (4.6), flags (10.1) and the insider line (10.3), turns them into `SourceIn`s and calls `assemble`. In milestone 1 it exists and raises `NotImplementedError`.

`mode` is `"top25"` (filings, release, prepared remarks, facts, text change, flags, insider, and the industry context block of 5.4), `"followed"` (v6, 17.4: the same as top25) or `"filings_only"` (Test 1 and the evaluation track: filings, release, prepared remarks, facts, text change without the headline-metrics sentence, and flags; no news, no insider, no official records and no industry context block, because `industry_links.json` is current and not point in time). News and official records are never in any pack (I9).

### 5.1 Format

```
<evidence_pack ticker="ED" company="Consolidated Edison, Inc." sector="Utilities" built="2026-12-17" combined_filer="true">
<registrants>Consolidated Edison, Inc.; Consolidated Edison Company of New York, Inc.</registrants>
<source id="S01" form="10-Q" period="Q3 2026" filed="2026-11-05" section="Part I Item 2 MD&A" speaker="management_mdna">
...cleaned text...
[[GAP]]
...cleaned text...
</source>
...
<source id="S12" form="computed" period="to 2026-09-30" section="Computed facts" speaker="computed_from_xbrl">
...
</source>
<industry_context>
I1: Sells natural gas and electricity distribution services; researched link: none to a traded commodity was found in its own 10-K.
</industry_context>
<code_flags>
F1: Late-filing notice NT 10-Q filed 2026-11-15.
</code_flags>
</evidence_pack>
```

- Source ids are one format everywhere: `S01` to `S99` (pattern `^S[0-9]{2}$`), numbered in pack order. `pack.source_map[id]` holds `{form, filed, period, section, speaker, accession, url, label, kind, text}`, where `text` is the exact (trimmed, escaped) source body the model reads, which the quote check (8.1) uses. The label is what the page shows (`"10-Q filed Nov 5, 2026, Part I Item 2"`).
- Speaker enum (prompts and schemas use the same list): `management_mdna`, `business_description`, `risk_factors`, `legal_proceedings`, `controls_and_procedures`, `auditor_report`, `financial_statements_notes`, `earnings_release`, `prepared_remarks` (v6), `computed_from_xbrl`, `computed_from_filing_text`, `computed_from_insider_filings`, `other`. Section-to-speaker map: 10-K Item 1 is `business_description`; 10-K Item 1A and 10-Q Part II Item 1A are `risk_factors`; Item 3 and Part II Item 1 are `legal_proceedings`; Item 7 and Part I Item 2 are `management_mdna`; Item 9A is `controls_and_procedures`; EX-99.1 is `earnings_release`; the v6 prepared-remarks exhibit is `prepared_remarks`; computed facts are `computed_from_xbrl`; the text-change line is `computed_from_filing_text`; the added Item 1A headings are `risk_factors` (they are the filing's own words); the insider line is `computed_from_insider_filings`.
- Text escaping: replace `<` with `\uff1c` and `>` with `\uff1e` inside source text. NFKC maps them back, so verification (which normalises both sides) is unaffected. Do nothing else to the text: no JSON encoding and no entity encoding. Write the pack file with `encoding="utf-8"` and pass it to the CLI as UTF-8.
- `combined_filer="true"` and `<registrants>` appear only when the headers page lists two or more registrants.
- Code flags appear as `F1..F9` lines. They are context for the model and are never quotable.

### 5.2 Size and order

Section caps (characters of cleaned text) are the starting values. **Milestone 2 measures real sizes over the current top 25 and sets `PACK_CAP_CHARS` and these caps in `settings.py`.** Starting values:

| Order | Source | Cap |
|---|---|---|
| 1 | Computed facts (including the two earnings-quality lines) | none (about 2.4k) |
| 1.5 | Text change: the code line and, in top25 mode, the metrics sentence (4.6) | none (about 600) |
| 2 | 10-Q Part I Item 2 | 40,000 |
| 2.5 | 10-K Item 1A added headings, at most 5 titles, one per paragraph (4.6) | 2,000 |
| 3 | 10-K Item 1A new/changed paragraphs | 30,000 |
| 4 | EX-99.1 release | 25,000 |
| 4.5 | Prepared remarks (EX-99.2 and later, 4.2 rule 6; v6) | 15,000 |
| 5 | 10-K Item 7 | 40,000 |
| 6 | 10-Q Part II Item 1A | 10,000 |
| 7 | 10-K Item 9A | 8,000 |
| 8 | 10-K Item 3, then 10-Q Part II Item 1 (in that order within 8) | 8,000 each |
| 9 | 10-K Item 1A unchanged paragraphs | 20,000 |
| 10 | 10-K Item 1 | 15,000 |
| 11 | Insider line (top25 mode) | none |

Order keys (the `kind` of a `SourceIn`) and the `settings.SECTION_CAPS` keys are the same strings: `"facts"`, `"text_change"`, `"10-Q Part I Item 2"`, `"10-K Item 1A added_headings"`, `"10-K Item 1A new_changed"`, `"Release"`, `"Prepared remarks"`, `"10-K Item 7"`, `"10-Q Part II Item 1A"`, `"10-K Item 9A"`, `"10-K Item 3"`, `"10-Q Part II Item 1"`, `"10-K Item 1A unchanged"`, `"10-K Item 1"`, `"insider"`. A cap of `None` means never trimmed. Sources whose text is empty after stripping are left out. Within order 8, `10-K Item 3` comes before `10-Q Part II Item 1` (sort key 8 and 8.5). The two v5 kinds sort at 1.5 and 2.5, and the v6 kind `Prepared remarks` at 4.5 (label `8-K filed {Mon D, YYYY}, Exhibit {99.n} (prepared remarks)`, `section="Prepared remarks"`, speaker `prepared_remarks`). Milestone 1's pure `assemble` knows all fifteen kinds (they are data in `SECTION_CAPS` and the order table); milestone 2 starts producing the three new ones, so no milestone-1 test changes. Nothing is built in the repo yet (`research/repo-update.md` section 0), so a fresh M1 includes the v6 kind from the start.

The two v5 kinds, exactly (order key, the `section=` attribute, the label's place part, speaker):

| Kind | Order | `section=` | Label | Speaker |
|---|---|---|---|---|
| `text_change` | 1.5 | `What changed` | `What changed vs a year earlier` (a fixed label, like the computed facts; no form or date) | `computed_from_filing_text` |
| `10-K Item 1A added_headings` | 2.5 | `Risk-factor headings added` | `{form} filed {Mon D, YYYY}, Item 1A headings added since prior 10-K` | `risk_factors` |

`label()` must not split a kind that has no space (`text_change`), and the added-headings kind takes the fixed place part above, not a split of its key.

`PACK_CAP_CHARS = 160000` (about 40k tokens). Trimming (`pack.trim(text, cap) -> (text, trimmed)`), per source, in the order above:
- A source at or under its cap (or with cap `None`) is unchanged.
- Otherwise the room is `budget = cap - len("[[GAP]]") - 4` (the gap line and its two blank-line separators count toward the cap). The **head** is whole paragraphs (4.4's definition) taken from the start while they fit in `int(budget * 0.70)` characters, counting the `"\n\n"` between paragraphs. The **tail** is whole paragraphs taken from the end while they fit in the rest, `budget - len(head)`. The result is `head + "\n\n[[GAP]]\n\n" + tail`, which is never longer than the cap.
- If not even the first paragraph fits in the head's room, cut that one paragraph at the last space inside the room (or at the room if it has no space). Likewise for the tail: take the last `room` characters of the last paragraph and start after the first space in them.
- Record every trim as a code data gap: `"code: {label} trimmed to {cap:,} characters (head and tail kept)"`.

**The pack cap counts the full pack text, markup included**: the `<evidence_pack>` line, `<registrants>`, every `<source ...>` tag and `</source>`, the `<industry_context>` block (5.4; never dropped or trimmed), the `<code_flags>` block and the closing tag, joined by newlines. While that total is over `PACK_CAP_CHARS`, drop the last remaining source (the bottom of the order), re-render (ids are renumbered) and measure again. Record each drop as a code data gap: `"code: {label} left out to keep the pack under {pack_cap:,} characters"`, and list it in `Pack.dropped_sources`. `Pack.chars == len(Pack.text)`.

### 5.3 Vintage

`vintage = sha256("\n".join(sorted(material_accessions)) + "\n" + EXTRACTOR_VERSION)[:12]` (hex). Material accessions are the 10-K, 10-Q and 2.02 8-K used in the pack, plus every 8-K filed on or before `as_of` within its item's lookback, plus NT filings (`NT 10-K`, `NT 10-Q` and their `/A`) within 24 months. Lookbacks by 8-K item: 1.05, 3.01, 4.01 and 5.02 use their flag lookback, 12 months; 4.02 uses 24 months; **2.05 and 2.06 are not flags, so they use the 8-K lookback of 4.2, 24 months**. A month is `365.25 / 12` days, counted back from `as_of`. Form 4s and routine 8-Ks (7.01, 8.01, 9.01 alone, 5.07) never change the vintage. In v5 that still holds: the 7.01/8.01 regulator scan, the new info flags (10.1) and official records (10.5) are refreshed nightly as code-only fields and never change the vintage, and neither does a comparison filing (4.2 rule 5), which is fixed by the scored filing.

### 5.4 Industry context block (`industry.py`, v6; top25 and followed modes only)

The repo already reads each company's own 10-K for its commodity and industry ties: `industry_links.json` (keys `researched`, `about`, `industries`, `stocks`, `checked`; about 142-152 companies with a researched link, each with its source page and the filing's own words) feeds the stock sheet's "What moves this stock" card (`#ctx-tie` inside `section-context`) and the context log's `_ctx_tie_*` columns (`research/repo-update.md` 1.4). The second opinion **extends it and does not duplicate it**: the advocates must not re-derive commodity exposure, and the page links to the existing card instead of restating it.

- `industry.context_lines(ticker) -> list[str]` reads `SHARED_ROOT/industry_links.json` (read-only; this job never writes it: sessions edit it by rule 4 of `plan/industry-view.md`). For each entry in `stocks[ticker].links` (at most 3, in file order) it writes one line: `I{n}: {Sells|Cost link:} {driver}. {why} Researched from {source_name}.` When the ticker is listed in `checked` with no link, the one line is `I1: No commodity link was found in its own filing (researched).` When the ticker is in neither, there is no block.
- The lines go into the pack as `<industry_context>` (5.1), after the last `</source>` and before `<code_flags>`. They are **context, not a source**: no `S` id, never quotable (the quote check never sees them), never trimmed or dropped, and counted in the pack cap. Every line passes `words.find_banned` and `numbers.check` against the entry's own `why` and `evidence` text (a test); a line that fails is left out with a code data gap.
- PROMPTS.md 0 tells advocates and judges what the block is: researched context they may rely on and may not quote, and that a commodity-driven result is not by itself company quality. Pre-registration item (it changes top25 packs; Test 1 is `filings_only` and never has the block).
- The payload carries `so[t].ind` (13.3): `{"drivers": ["crude oil", "natural gas"], "none_found": false}` or null, so the card can link to the stock sheet's card.
- Why: revenue-side commodity sellers are 6.4% of the universe but 6 of the top 10 and 8 of the top 25, and inside Energy the composite correlates +0.74 with the oil tie (`research/2026-12-14-commodity-exposure-in-a-sector-relative-score.md` 5, in the repo). A read that ignores this reads a commodity bet as company quality.

Tests (`tests/test_second_opinion_industry.py`, milestone 2): `test_industry_lines_from_links` (fixture entry with two links gives two lines in file order); `test_no_link_found_line`; `test_unknown_ticker_gives_no_block`; `test_industry_block_is_not_quotable` (a quote copied from the block fails the quote check as `bad_source`); `test_industry_block_never_trimmed_and_counted_in_cap`; `test_industry_block_absent_in_filings_only`; `test_industry_lines_pass_word_and_number_checks`; `test_job_never_writes_industry_links` (the file's sha256 is unchanged after a fixture night).

---

## 6. Model calls (`llm.py`)

### 6.1 Interface

```python
class LLMClient(Protocol):
    def call(self, *, stage: str, model_alias: str, effort: str, system_prompt_path: Path,
             schema: dict, user_text: str, timeout_s: int) -> CallResult: ...

@dataclass
class CallResult:
    ok: bool                    # True only if every check in 6.3 passed
    structured: dict | None
    failure: str | None         # "timeout" | "exit_nonzero" | "non_json" | "is_error" | "abnormal_terminal_reason"
                                # | "no_structured_output" | "usage_limit" | "auth" | "cli_missing" | "input_too_large"
                                # | "model_family_mismatch" | "model_mismatch"
                                # | "cli_too_old" | "init_not_empty"   (v6: 6.2; the init check runs on the M3 smoke call and in tests)
    model_observed: str | None  # the single key of model_usage, or "+"-joined keys if several
    usage: dict; cost_usd: float | None; seconds: float; raw: dict   # raw = the call-log record (3.4)
```

`FakeClient(responses: dict[(stage, ticker, attempt) -> dict | Exception])` is used by every test. `ClaudeCodeClient` is used only by the CLI.

### 6.2 `ClaudeCodeClient.call`

```python
argv = [CLAUDE_EXE, "-p",
        "--output-format", "json",
        "--json-schema", json.dumps(schema, separators=(",", ":")),
        "--tools", "",
        "--disallowedTools", "mcp__*",
        "--system-prompt-file", str(system_prompt_path),
        "--no-session-persistence",
        "--strict-mcp-config",                       # no MCP server starts (no --mcp-config is passed)
        "--effort", effort,                          # settings.EFFORT[stage]; recorded in the registry
        "--model", model_alias]                       # alias: haiku | sonnet | opus (settings.MODEL_ALIASES)
# never --fallback-model, never --bare, never --resume
DROP = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "CLAUDE_CODE_MAX_RETRIES",
        "CLAUDE_CODE_EFFORT_LEVEL",          # v6: it outranks --effort (model-config docs), so it would silently override EFFORT
        "ANTHROPIC_DEFAULT_OPUS_MODEL", "ANTHROPIC_DEFAULT_SONNET_MODEL",
        "ANTHROPIC_DEFAULT_HAIKU_MODEL")     # v6: alias redirects; set, they point an alias elsewhere
env = {k: v for k, v in os.environ.items()
       if k not in DROP and not k.startswith("CLAUDE_CODE_RETRY_WATCHDOG")}
env["CLAUDE_CODE_DISABLE_CLAUDE_MDS"] = "1"
env["CLAUDE_CODE_DISABLE_MODEL_ACCESS_FALLBACK"] = "1"   # fail, never switch, when the account cannot use the model
env["CLAUDE_CODE_DISABLE_REFUSAL_FALLBACK"] = "1"        # v6: no automatic model switch when a safety classifier flags a request
env["CLAUDE_CODE_DISABLE_ARTIFACT"] = "1"                # v6: the built-in artifacts server stays off under --strict-mcp-config
env["PYTHONUTF8"] = "1"
data = user_text.encode("utf-8")
if len(data) > 10 * 1024 * 1024: return failure "input_too_large"   # never call
proc = subprocess.Popen(argv, cwd=self.workdir, env=env, stdin=PIPE, stdout=PIPE, stderr=PIPE,
                        creationflags=(CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP) if os.name == "nt" else 0,
                        start_new_session=(os.name != "nt"))
out, err = proc.communicate(input=data, timeout=timeout_s)          # bytes; decode utf-8 errors="replace"
on TimeoutExpired: kill_tree(proc.pid); proc.communicate(); return failure "timeout"
```

- `kill_tree`: on Windows, `subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True)`; on POSIX, `os.killpg(pid, signal.SIGKILL)`.
- `CLAUDE_EXE` resolution, in order: `settings.local.json` `claude_exe`; `%USERPROFILE%\.local\bin\claude.exe`; `shutil.which("claude.exe")`; `shutil.which("claude")`. If the result ends in `.cmd` or `.bat`, refuse with `cli_missing` (the JSON schema argument would pass through `cmd.exe` quoting); milestone 3 finds the native `claude.exe`. Log the path once per run, and log the first line of `claude --version` (a call that uses no quota).
- `self.workdir`: `tempfile.mkdtemp(prefix="so-claude-")`, made once per run in the system temp directory. Before every call, assert that it is empty, that it is not inside `REPO_ROOT`, and that no `.claude`, `.mcp.json` or `CLAUDE.md` exists in it. Delete it at the end of the run.
- Never `--bare`: bare mode does not use the claude.ai sign-in and needs an API key, which this job never has. The CLI docs say bare mode may become the default for `-p` in a future release; if that happens every call fails as `auth` (exit 3, already handled), and the runbook fix is to pin the CLI version. Never `--resume`. Do not pass `--max-turns` unless milestone 3 shows a call running past one structured answer. If it does, add `--max-turns 3` and record why in `settings.py`.
- **Never `--fallback-model`.** A `fallbackModel` in the user's own settings could still swap the model on overload, so every call checks the observed model (6.3).
- **No silent model switch.** The official model-configuration docs say the CLI can retry on another model when the account cannot use the requested one, and that `CLAUDE_CODE_DISABLE_MODEL_ACCESS_FALLBACK=1` makes the request fail instead; the child env sets it. The same docs say the family aliases (the values of `settings.MODEL_ALIASES`) move to newer releases over time, and that a classifier-flagged request can re-run on an older model of the same family (in `-p` mode it is documented to end with a refusal instead). None of these is caught by the family check, so 6.3 also checks the exact model id against `settings.PINNED_MODELS`.
- **Watchdog variables are stripped.** The official environment-variable docs say `CLAUDE_CODE_MAX_RETRIES` defaults to 10 and is capped at 15, and that `CLAUDE_CODE_RETRY_WATCHDOG` raises the default and removes the cap, for unattended sessions meant to wait through long outages (including, as read at review, waiting for a usage-limit reset). If it were inherited, a nightly run could wait instead of writing `logs/.usage-limited` and stopping; a 3-hour task limit should end on a hard stop. `CLAUDE_CODE_MAX_RETRIES` is dropped so the retry count stays the CLI default. Milestone 3 confirms these against the installed version's docs.
- **`--strict-mcp-config` and `--effort`** are in the official CLI reference as of Dec 2026 (`research/ai-research.md` G3-G4). Milestone 3 checks that the installed `claude --help` lists both. If one is missing, stop and record it; do not drop the flag silently (an unpinned effort can change without notice).
- **v6 hardening (R1; official CLI reference, environment-variable and model-config docs, read 2026-12-29, `research/qual-update.md` 2.1).**
  - The model-config page gives the effort precedence as: the `CLAUDE_CODE_EFFORT_LEVEL` environment variable, then a level picked in the session, then `--effort`, then settings. The variable is therefore dropped from the child environment.
  - Each alias can be redirected by an `ANTHROPIC_DEFAULT_<FAMILY>_MODEL` variable; set, every call would fail `model_mismatch`. The three are dropped.
  - The docs now document `CLAUDE_CODE_DISABLE_REFUSAL_FALLBACK=1` (no automatic model switch when a safety classifier flags a request) and state the `-p` behaviour only for one setting, so the child sets it rather than relying on the default.
  - `CLAUDE_CODE_DISABLE_MODEL_ACCESS_FALLBACK` needs a minimum CLI version stated on the env-vars page. Milestone 3 compares `claude --version` with that minimum (not only `--help`) and stops if the installed version is older.
  - Milestone 3 reads the user's own Claude Code settings file once and records whether a `fallbackModel` chain is set. If it is, tell the owner: it is their settings file, not this job's to change; the exact-model check (6.3) still catches a swap, but only after the call is spent.
  - Milestone 3 makes one extra call with `--output-format stream-json --verbose` and checks that the first `system/init` event lists **no MCP server and no tool other than the structured-output tool** (`--json-schema` returns its answer through a `StructuredOutput` tool call, per the structured-outputs docs; `EndConversation` too if the installed version lists it). Record the observed tool set and pin it in `settings.INIT_TOOLS_ALLOWED`; any other tool fails the check (the docs say the built-in artifacts server can still load under `--strict-mcp-config` unless artifacts are off; `--disallowedTools "mcp__*"` and `CLAUDE_CODE_DISABLE_ARTIFACT=1` cover it). Record the event's tool and server lists.
  - Optional, once `PINNED_MODELS` holds the observed ids (M3/M4): pass the full id to `--model` instead of the alias (the docs: "Aliases update over time. To pin a model version, use its full name."). The exact-model check stays as the second guard. Switching is a registry item if done after pre-registration.
  - Version numbers for each flag and variable are on those pages; milestone 3 copies them into `settings.py` comments on the day it runs. They are not copied here.
- Log, once per run, the path, the first line of `claude --version` (into `latest.json` `cli.version_line` and the status file) and `settings.EFFORT`. Log per call `total_cost_usd` and the per-model cost breakdown from `modelUsage` (`cost_usd_by_model`); these are client-side estimates, used to compare plan usage between judge designs at milestone 4, never shown.

### 6.3 Deciding whether a call succeeded

```python
if proc timed out                           -> "timeout"
text = stdout decoded; try j = json.loads(text) except -> "non_json"        (check usage/auth patterns on stdout+stderr first)
blob = (str(j.get("result","")) + "\n" + stderr_tail)
if USAGE_RE.search(blob) or j.get("api_error_status") == 429  -> "usage_limit"
if AUTH_RE.search(blob) or j.get("api_error_status") == 401   -> "auth"
if j.get("is_error") is True                -> "is_error"          # a no-login call returns is_error:true with subtype:"success"
if j.get("terminal_reason") not in settings.NORMAL_TERMINAL_REASONS -> "abnormal_terminal_reason"
if exit code != 0                           -> "exit_nonzero"
if "structured_output" not in j or not isinstance(j["structured_output"], dict) -> "no_structured_output"
if not family_ok(model_alias, model_usage_keys(j)) -> "model_family_mismatch"
pin = settings.PINNED_MODELS.get(stage)
if pin and set(keys_main(model_usage_keys(j))) != {pin} -> "model_mismatch"
ok
```

`family_ok(alias, keys)` is true when every key of `modelUsage` contains the alias's family word (`haiku`, `sonnet` or `opus`, case-insensitive). The CLI may record a small helper model beside the main one; milestone 3 records what a normal call reports, and if a helper key appears, `settings.ALLOWED_HELPER_FAMILIES` lists it (with the reason) and `family_ok` ignores only those. A mismatch is a stage failure (one retry, as for any failure); a call that failed this check is never used in a read or in evaluation.

`keys_main(keys)` drops the helper keys that `ALLOWED_HELPER_FAMILIES` allows and returns the rest. When `settings.PINNED_MODELS` has an entry for the stage, the main key must equal it exactly; any other id, even inside the same family (an older release under the same alias, or the alias moving to a newer one), is `model_mismatch`: one retry, then a stage failure, and the read is excluded from evaluation and logged. The nightly report and `status/last_run.json` carry `model_mismatches` (a count); during Test 1 any count above 0 raises an alert.

- Never read `subtype` to decide success. Never treat `num_turns <= 1` as failure; every call here is one turn.
- `USAGE_RE = r"429|rate.?limit|usage limit|session limit|weekly limit|hit your .{0,20}limit"` (case-insensitive). `AUTH_RE = r"Failed to authenticate|not logged in|Login expired|OAuth token has expired|Invalid API key|401"`.
- `settings.NORMAL_TERMINAL_REASONS` starts as `{None}`, which means the key is absent. Milestone 3 records the value a successful live call reports (and the trial's failure value `"api_error"`), adds the success value, and pins both in a test.
- **Usage limit:** write `logs/.usage-limited` (any content; the runners read its mtime, `nightly-screener.ps1:320-326`) with `atomic.write_text_atomic`, then raise `UsageLimitReached`. The orchestrator stops every stage, writes `latest.json` and status, and exits with code 5.
- **Auth:** raise `AuthProblem`. Stop the night, `auth_problem=True`, exit code 3. The data run prints `ATTENTION - SECOND OPINION: Claude Code is not signed in on this PC`.

### 6.4 Validation, retries and words

For each successful call: (1) validate `structured` with the stage's pydantic model (`models.py`), which carries every length and count limit (the CLI schemas carry none, section 6.5); (2) check every model-written string with `words.find_banned` (8.3); (3) run stage-specific checks (side matches, ids unique, deciding points exist).

- If (1) or (3) fails: retry once. Append to the user text a block `<previous_attempt_problem>` with the validation errors (field paths and messages only, never echoing the model's text). A second failure is a stage failure.
- If (2) hits a field: retry once with `<wording_problem>` naming the field and the hint for each hit word (`words.RETRY_HINTS`). On a second hit, drop that field. For a point's `claim`, drop the point. For `falsifier`, set it to null. For `reason`, `summary` and `contested_note`, set null. For a `pre_mortem` or `data_gaps` item, drop the item.
- One timeout is retried once. A second timeout is a stage failure.
- A stage failure for a top-25 name means `state="failed"` with `reason="<stage>: <failure>"`. The name keeps its previous frozen read in `latest.json` if one exists for an older vintage, marked `newer_filing_since_read` (section 13.3); otherwise `failed`.

### 6.5 Schemas passed on the command line

Draft-07 compatible. Allowed keywords only: `type`, `properties`, `required`, `additionalProperties: false`, `enum`, `items` (a single schema), `pattern`. **No** `$schema`, `$ref`, `$defs`, `oneOf`, `anyOf`, `not`, `minLength`, `maxLength`, `minItems`, `maxItems`, `minimum`, `maximum`, `format`. A test walks every file in `second_opinion/schemas/` and asserts this. The full text is in PROMPTS.md.

### 6.6 Fake executable for subprocess tests

`tests/fixtures/second_opinion/fake_claude.py`: it reads argv and stdin and behaves according to env `FAKE_CLAUDE_MODE`: `ok` (prints a JSON result with `structured_output` built from a canned file), `no_login` (prints `{"type":"result","subtype":"success","is_error":true,"num_turns":1,"terminal_reason":"api_error","result":"Not logged in"}`), `usage_limit`, `sleep` (sleeps 30 s, for the timeout test), `non_json`, `no_structured`, `echo_env` (prints which of `ANTHROPIC_API_KEY`, `CLAUDE_CODE_DISABLE_CLAUDE_MDS`, any `CLAUDE_CODE_RETRY_WATCHDOG*`, `CLAUDE_CODE_MAX_RETRIES`, and in v6 `CLAUDE_CODE_EFFORT_LEVEL`, the three `ANTHROPIC_DEFAULT_*_MODEL` variables, `CLAUDE_CODE_DISABLE_REFUSAL_FALLBACK` and `CLAUDE_CODE_DISABLE_ARTIFACT`, and the cwd contents it sees, and echoes argv), `init_event` (v6: prints a `stream-json` `system/init` line whose tool and server lists come from env `FAKE_INIT_TOOLS`, then a result), `wrong_model` (an `ok` result whose `modelUsage` key names another family). `ClaudeCodeClient` takes `argv_prefix` so tests use `[sys.executable, fake_claude.py]`.

---

## 7. Orchestrator (`nightly.py`)

### 7.1 Preflight (no model calls)

1. If `logs/.usage-limited` exists with mtime under 24 h before `now`: log `Standing down: usage limit marker <h>h old`, write status, exit 0. No calls.
2. Own lock `logs/.second-opinion.lock`: create with `os.open(O_CREAT|O_EXCL)` and write pid and time. If it exists and is under 4 h old, exit 0 ("another run holds the lock"). If older, replace it and log a warning. Remove it in `finally`.
3. Resolve `CLAUDE_EXE`; if missing, exit code 3 (`cli_missing`).
4. Read tonight's list from `SHARED_ROOT/dashboard_data.js`: parse the JSON after `window.SCREENER_DATA = ` and strip the trailing `;`. Use `table_data` rows with `Rank <= TOP_N_READ` (30), sorted by `Rank`. Take rank from the row, never from list position. Keep `kpis.run_id` and `kpis.run_timestamp` as `source_run`, and `stock_detail[t].earn` for "results due". If the file can't be parsed, retry twice 60 s apart, then exit code 1.

### 7.2 Stages per night, in order, with call counts

| Step | What | Calls |
|---|---|---|
| A | SEC refresh for the 30 names **and, in v6, the followed names (17.4)**: submissions JSON; new primary docs, EX-99.1, prepared-remarks exhibits and headers; the flag texts and comparison filings of 4.2; text extraction; vintages; flags | 0 (about 30-90 SEC requests a night, plus about 5-30 for up to 20 followed names; first night of a new name about 5-8 more, cached after) |
| A2 | Official records (10.5) for the top 30 and the followed names with an `event_entities` entry: each enabled source, serial per host, 120 s budget; errors mark the source `not_checked` | 0 (about 40-70 HTTP) |
| B | Insider line (cache read only), computed facts, text change (4.6) and falsifier resolution for names with a new filing (10.6), for the top 30 and the followed names | 0 |
| C | News: GDELT for the 30 names, serial, 6 s apart; dedupe; drop unscreenable headlines (10.2) | 0 (30 HTTP) |
| D | Stage 0 news screen, one call per name that has unscreened allowlisted headlines (at most 20 headlines a call) | 0-30 |
| E | Choose full reads (7.3) in composite-rank order | |
| F | Full read per chosen top-30 name (below) | 11 each; 12 when the third judge run is needed |
| F' | v6: full read per chosen followed name (17.4), same stages and frozen prompts, `mode="followed"`, stored under `followed/` | 11-12 each, within `FOLLOW_CALL_BUDGET` (24) |
| G | Evaluation track: new 10-K/10-Q filers across the published universe (EVALUATION-SPEC.md) | 5 each (plain), or 11-12 in the debate arm |
| H | Test 1 backlog, only once enabled (EVALUATION-SPEC.md) | 5 (plain), 11-12 (debate), +2 for plain x3 on the first 150 debate filings |
| I | Write `latest.json`, the status file and `run.json`; then, v6, write `investor_feed/feed.json` and append `investor_feed/alerts.jsonl` (17.3, 17.5) | 0 |

Full read, F (11 calls; 12 with the third judge run):

| # | Stage | Alias | Calls | Input |
|---|---|---|---|---|
| F0 | Name-only prior read (logged, never shown; 9.8) | the judge's alias | 1 | company name, sector, form and filing date, rubric; **no evidence** |
| F1 | Lenses: business_quality, balance_sheet_cash, risks_red_flags | haiku | 3 (two at a time at most) | pack + lens block + sector notes |
| F2 | Code gate on lens findings (8.4) | none | 0 | |
| F3 | Bull and bear advocates, blind and in parallel (at most 2 concurrent) | sonnet | 2 | pack + gated lens findings as pointers + sector notes |
| F4 | Code gate on advocate points (8.4) | none | 0 | |
| F5 | Support check, advocate points (shuffled, side labels stripped, at most 10) | haiku | 1 | each point with its full source text |
| F6 | Support check, lens findings (at most 24) | haiku | 1 | same |
| F7 | Judge run 1 and run 2, case order swapped, point ids reshuffled, rubric order permuted (9.7) | opus | 2 (sequential) | verified advocate points + code flags + rubric + sector notes |
| F7b | Third judge run, only when 9.1 says a split or one-apart dimension could change places (Option B) | opus | 0 or 1 | as F7, in a fresh permutation |
| F8 | Plain judge (logged, never shown), rubric order permuted (9.7) | sonnet | 1 | verified lens findings + code flags + rubric + sector notes |
| F9 | Combine (section 9), store the structured falsifiers (10.6), freeze the vintage file | none | 0 | |

If milestone 4 chooses Option A instead (9.1), F7 is four sonnet runs (two in each case order, each with its own permutation), F7b does not exist, and a full read is 13 calls. F0 runs first because it needs nothing from the other stages; it may run beside F1.

Judge run assignment: `first_is_bull = int(sha256(f"{ticker}|{vintage}|{prompt_version}").hexdigest(), 16) % 2 == 0`. Run 1 shows bull as Case A if `first_is_bull`, else bear as Case A; run 2 is the opposite. Inside each case, number the points A1..A5 / B1..B5 in a per-run shuffle seeded by the same hash plus the run number. Keep the mapping in the vintage file. The third run, when it runs, takes its case order from bit 0 of `sha256(f"{ticker}|{vintage}|{prompt_version}|3")`, reshuffles the point ids and uses its own rubric permutation (9.7).

If the advocate gate (F4) leaves no points on both sides, skip F5, F7 and F7b: every dimension is `cannot_assess`, and the name is `read` with `q=null`. If only one side has points, run the judge anyway (an empty case renders as `<case id="B"></case>`).

### 7.3 Which names get a full read

A name in ranks 1-30 gets a full read tonight if any of these holds:
- no frozen read exists for its current `(vintage, PROMPT_VERSION)`, and **either** its last read (any vintage) is at least `REREAD_MIN_DAYS` (7) old, **or** it has never been read, **or** a hard flag appeared since its last read;
- `force` was passed on the command line.

News never triggers a reread: the reread would read the same filings (trial finding 8). Order: by composite rank, ranks 1-25 first, then 26-30. Stop starting new reads when any budget is reached: `MAX_CALLS_PER_NIGHT` (shared by F, F' and G, with F and F' first in the v6 priority order below; H has its own count, `TEST1_FILINGS_PER_NIGHT`), `TOP25_CALL_BUDGET` (F), `FOLLOW_CALL_BUDGET` (F', v6), `TIME_BUDGET_S`, a usage limit or auth. A name starts only if `settings.max_calls_per_read()` calls (12 under Option B, 13 under Option A; its worst case without retries) still fit both of its call budgets. A name started is finished unless a hard stop (usage limit or auth) arrives.

**v6 budget: one shared cap of about 150 calls a night** (`research/qual-update.md` 4), **outside the Test 1 weeks**: while Test 1's backlog runs, stage H adds up to about 400 calls a night on its own count (EVALUATION-SPEC.md 4.5), and the investor's 20 are unchanged. The investor (`INVESTOR-SPEC.md` 13) takes at most 20, in its own job and its own count, so this job's `MAX_CALLS_PER_NIGHT` falls from 150 to **130**: `TOP25_CALL_BUDGET` falls from 120 to **96** and the new `FOLLOW_CALL_BUDGET` is **24** (two followed reads). Stage G gets what F and F' leave of the 130; stage H keeps its own count. Priority when a budget binds: **held-name reads first** (followed names whose reason is `held`), then top-25 new vintages, then `watch` names, then ranks 26-30, then the evaluation track. A budget-bound night trims stage G first, as before. Typical night: about 80 calls for top-25 reads and stage 0, about 3 for followed reads (about 20 names filing about 4 times a year is about 0.3 reads a night; up to 2 a night in earnings weeks), and 10-20 in the investor's job. A followed read that does not fit waits a night with `newer_filing_since_read` set, which the investor treats as stale (INVESTOR-SPEC.md 5). `settings.NIGHT_CALL_CAP_TOTAL = 150` and `settings.INVESTOR_CALLS_RESERVED = 20` exist only so a test pins `MAX_CALLS_PER_NIGHT + INVESTOR_CALLS_RESERVED == NIGHT_CALL_CAP_TOTAL` and `TOP25_CALL_BUDGET + FOLLOW_CALL_BUDGET <= MAX_CALLS_PER_NIGHT` (`test_call_budgets_add_up`).

**Budget effect of v5.** A read is 11 calls instead of 10, and 12 when the third run is needed (only when a split or one-apart dimension could change places; on the six trial reads of 9.5, two needed it, MU and EG; milestone 4 measures the real rate). On a typical night of about 6 reads that is about +8 to +9 calls (6 prior reads and 2-3 third runs), which v5's 150-call cap absorbed (v6: this job's cap is 130, above). On a budget-bound night the v5 `TOP25_CALL_BUDGET` of 120 fitted about 10 reads instead of 12 (v6: 96 fits 8 reads at 12 calls). At the peak (12 reads) v5 would add about 18 calls; the cap stayed at 150 (v6: 130), so the two names that no longer fit wait a night (they keep their frozen reads). Events, text change, flags and falsifier resolution make no model calls.

### 7.4 `runs/{run_id}/run.json`

`{"run_id", "argv", "source_run", "selection": [{"ticker","rank","reason":"new_vintage|first_read|hard_flag|carried|budget_skipped"}], "budgets": {...}, "calls_by_stage": {...}, "usage_by_model": {...}, "sec": {"requests", "refusals", "bytes"}, "news": {"requests", "headlines", "screened"}, "monitors_night": {"bear_conceded_rate", "swap_disagreement_rate", "spearman_q_vs_composite", "corr_q_vs_length_gap", "corr_q_vs_prior", "position_effect", "third_run_rate", "falsifier_broken_rate": {"bull", "bear"}, "falsifier_not_checkable_share", "model_mismatches", "skew": {"share_q_positive", "moved_up", "moved_down", "better_supported_bull_share", "skew_alert"}}, "events": {"requests", "refusals", "new", "merged", "shown", "not_checked"}, "alerts": [...]}`.

Night monitors use the trailing 20 full reads, frozen ones included. Alerts go into `alerts` and `status/last_run.json`, and the data run prints them as `ATTENTION - SECOND OPINION ` lines:
- `bear_conceded_rate > 0.70` (bear_conceded = 1 or fewer surviving bear points);
- `swap_disagreement_rate > 0.20` (the share of dimension pairs where run 1 and run 2 differ at all, counting pairs where both scored);
- `|spearman(Q, composite)| > 0.8` (the judge may be echoing the quant order);
- `corr(Q, bull_chars - bear_chars) > 0.5` (longer case wins);
- `corr(Q, Q_prior) > 0.6` (the read may be echoing what the model already believed about the company; 9.8);
- `|position_effect| > 0.3` (the mean score of a dimension shown first minus the same dimension shown last, over the trailing 20 reads' stored permutations; 9.7);
- `falsifier_not_checkable_share > 0.5` (most falsifiers cannot be tested, 10.6);
- `model_mismatches > 0` while Test 1 runs (a call ran on a model id other than `PINNED_MODELS`; 6.3). The nightly report always prints `model mismatches: n`.
- v6 **skew monitor** (R6): over the trailing 20 full reads, `share_q_positive` (share with `q > 0`), the counts moved up and moved down, and `better_supported_bull_share` (the share of judge runs whose `better_supported` side was the bull's). `skew_alert` is true when any of the three shares is above `settings.SKEW_ALERT_SHARE` (0.80) or below `1 - 0.80`. Why: three models from three vendors were 95.6-97.0% Buys when they called the same stock and their errors correlated at 0.96, so "independent" model reads can share one lean (`research/qual-update.md` F4; weak to moderate evidence). It costs no call; it is logged, alerted and passed to the investor (17.3 `monitors`), which then ignores the qualitative input for the night. It is on the monitors list before `v1` (EVALUATION-SPEC.md 7).

The falsifier broken rates by side and the third-run rate are logged with no alert; EVALUATION-SPEC.md 7 reads them.

### 7.5 CLI (`python -m second_opinion <command>`)

| Command | Purpose | Milestone |
|---|---|---|
| `extract --fixture <path> [--form F]` | Offline. `<path>` is a folder holding the filing as `primary.htm` (or `primary.html`, or its only `.htm`), or the HTML file itself. The form is read from the document's cover (`FORM 10-Q`, `FORM 10-K`, or `EX-99.1`/press release, in the first 4,000 characters); `--form` (`10-K`, `10-KT`, `10-Q`, `8-K EX-99.1`) overrides it, and an unreadable cover without `--form` is an error. Prints the document's size, tables dropped, and each section's size, status, heading-match count and data gap | 1 |
| `fetch --tickers T1,T2 [--measure]` | Live SEC fetch, cache, sections; `--measure` writes `measurements/section-sizes-<date>.json` and prints a table | 2 |
| `smoke --stage lens --ticker T` | One live call end to end; prints the call record | 3 |
| `read --tickers T1,.. [--bias-check] [--steadiness]` | Full reads, no budgets; `--bias-check` adds two same-order judge repeats in fresh rubric permutations; `--steadiness` adds four sonnet judge runs (section 9.6) | 4 |
| `nightly [--dry-run] [--max-calls N] [--force T1,..]` | The scheduled job; `--dry-run` does A-C and E and prints the plan with no calls | 5 |
| `followed` | v6: prints the follow list as read (17.4), its cap, order and which names would be refreshed or reread tonight; no calls | 12 |
| `feed [--rank-refresh]` | v6: writes `investor_feed/feed.json` from `latest.json` and the stored files (17.3); `--rank-refresh` recomputes only the rank fields against tonight's published top 25, as step 11.5 does (17.2); no calls, no network | 12 |
| `knowledge-probe --alias A` | v6 R4: the behavioural knowledge-boundary probe (EVALUATION-SPEC.md 3.1); about 50 calls per alias, on a night with Test 1 off | 10 |
| `gate-report` | v6 R8: share of reads dropped by each gate, by filing length and age (EVALUATION-SPEC.md 2.1); no calls | 10 |
| `status` | Prints `status/last_run.json` and the `latest.json` summary | 5 |
| `falsifiers [--ticker T]` | Prints stored falsifiers and their resolution (10.6); no calls | 5 |
| `events [--tickers T1,..] [--save-fixtures DIR]` | Runs stage A2 alone and prints every line it would show; `--save-fixtures` keeps raw responses for tests (10.5) | 6 |
| `placeholder` | Writes the root `dashboard_second_opinion.js` placeholder through the generator's function | 8 |
| `preview` | Writes `data/second_opinion/preview/` (13.8) | 9 |
| `eval-track [--max N]`, `test1 [--max N]`, `test1-readout`, `memorization-check`, `q-code`, `fundamentals-readout`, `placebo` | EVALUATION-SPEC.md | 10 |
| `insider-cmp [--refresh]` | Optional: loads the SEC insider data sets and prints the opportunistic/routine line (10.3) | 11 |

Python exit codes: 0 ok; 2 partial (some names failed); 3 auth or CLI missing; 4 SEC refused; 5 usage limit; 1 crash. The PowerShell script logs the code and always exits 0.

---

## 8. Code gates

### 8.1 Quote check (`quotes.py`)

```python
GAP = "[[GAP]]"
MIN_CHARS, MAX_CHARS = 20, 300
TRANS = {"\u2018": "'", "\u2019": "'", "\u201a": "'", "\u201b": "'", "\u2032": "'",
         "\u201c": '"', "\u201d": '"', "\u201e": '"', "\u2033": '"',
         "\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-", "\u2014": "-", "\u2212": "-",
         "\u00a0": " ", "\u2009": " ", "\u202f": " ", "\u200b": ""}
_TABLE = str.maketrans(TRANS)
_ENTITY = re.compile(r"&(#[0-9]+|#[xX][0-9a-fA-F]+|[A-Za-z][A-Za-z0-9]*);?")

def norm_mapped(s) -> tuple[str, list[tuple[int, int]]]:
    """norm_strict(s), plus for every output character the [start, end) of s it came from."""
    # 1. Walk s left to right. At "&", if _ENTITY matches and html.unescape changes it, the piece
    #    is the unescaped text and its span is the whole entity; otherwise the piece is the one
    #    character and its span is (i, i+1).
    # 2. For each character of the piece: unicodedata.normalize("NFKC", ch).translate(_TABLE);
    #    every resulting character gets the piece's span (TRANS may map to "", giving none).
    #    NFKC also maps the pack's fullwidth \uff1c \uff1e back to < >.
    # 3. Whitespace collapse: each whitespace character becomes " "; a space that follows a
    #    space is not emitted, and the kept space's span is widened to end where this one ends.
    # 4. Strip leading and trailing spaces (and their spans).
    ...

def norm_strict(s):
    return norm_mapped(s)[0]

def norm_quote_strict(q):
    q = norm_strict(q).strip(' "\'')
    if q.endswith((".", ";", ",")): q = q[:-1]    # an added final punctuation mark is tolerated
    if q[:1].isalpha(): q = q[0].lower() + q[1:]  # first-letter case is tolerated
    return q

def norm_loose(s):                               # logged only, never a pass
    s = norm_strict(s).lower()
    s = re.sub(r"\(\d{1,2}\)|[*\u2020\u2021]+", "", s)      # footnote marks
    s = re.sub(r"(\d)\s+(st|nd|rd|th)\b", r"\1\2", s)        # "75 th"
    s = s.replace("--", "-").replace(" percent", "%")
    return re.sub(r"\s+", " ", s).strip()

XBRL_JUNK = re.compile(r"\b(us-gaap|dei|srt|ifrs-full|[a-z]{2,6}):[A-Z][A-Za-z]{3,}"
                       r"|[a-z][A-Z][a-z]+Member\b|[a-z.]Member\b|\bcontext\s*:|\bxbrli?\b", re.X)

def strict_search(q, seg):
    """The original text of seg where q matches strictly, or None."""
    s, spans = norm_mapped(seg)
    if not q:
        return None
    pat = re.compile("(?i:" + re.escape(q[0]) + ")" + re.escape(q[1:]))   # first character case-insensitive only
    m = pat.search(s)
    if not m:
        return None
    return seg[spans[m.start()][0] : spans[m.end() - 1][1]]              # locate_original_span

def verify(quote, source_text) -> Verdict:      # source_text = the exact text of the ONE cited source in the pack
    if "..." in quote or "\u2026" in quote:          return Verdict(False, "ellipsis")
    if GAP in quote or "[[" in quote:                return Verdict(False, "gap_marker")
    q = norm_quote_strict(quote)
    if len(q) < MIN_CHARS:                           return Verdict(False, "too_short")
    if len(q) > MAX_CHARS:                           return Verdict(False, "too_long")
    if XBRL_JUNK.search(quote):                      return Verdict(False, "xbrl_rendering")
    segments = source_text.split(GAP)                # a quote may not cross a gap
    for seg in segments:
        span = strict_search(q, seg)
        if span is not None:
            return Verdict(True, "strict", span=span)
    lq = norm_loose(quote).strip(' "\'.;,')
    loose = bool(lq) and any(lq in norm_loose(seg) for seg in segments)
    return Verdict(False, "loose_only" if loose else "not_found")
```

`Verdict(ok: bool, reason: str, span: str | None = None)`; `reason` is one of `strict`, `ellipsis`, `gap_marker`, `too_short`, `too_long`, `xbrl_rendering`, `loose_only`, `not_found`.

Notes:
- **First-letter case.** The quote's first letter is lowered by `norm_quote_strict`; `strict_search` matches that one character case-insensitively (`(?i:x)`) and every other character exactly. There is no separate "lowered at each sentence start" copy of the segment.
- **The index map** (`norm_mapped`) is what `locate_original_span` means: the match's first and last characters in the normalised segment map back through their spans to `[start, end)` in the original segment, and `seg[start:end]` **is what is stored and shown as the quote**, so the page shows the filing's own characters (an `&amp;` in the source stays `&amp;` in the span; a fullwidth `＜` in the pack text stays fullwidth). NFKC is applied per character, which equals whole-string NFKC for filing text (it carries no combining sequences). Checks are against the cited source only, never the whole pack.
- **`XBRL_JUNK`.** The `[a-z.]Member\b` branch catches the trials' "…Inc.Member" style (`"Companyof New York Inc.Member"`), which none of the other branches match. A bare concept name such as `"us-gaap:Revenues"` (16 characters) is refused as `too_short` first, because the length checks run before the junk check; a longer quote containing one is `xbrl_rendering`. The pattern must not match ordinary prose such as "every member state".

Required tests (in `tests/test_second_opinion_quotes.py`): curly quotes, en/em dashes, NBSP, `&amp;`, an added final period and a lowered first letter all pass strictly. Footnote marks, `75 th`, `--` and `12 percent` vs `12%` fail strictly and are logged `loose_only`. A quote spanning `[[GAP]]` fails. A spliced quote made of two fragments from different segments fails (the perturbation from the trials). A quote made of two non-adjacent fragments of one segment fails. Each XBRL-rendering string from the trials fails: `"Companyof New York Inc.Member"` as `xbrl_rendering`, bare `"us-gaap:Revenues"` as `too_short`, and a 20+ character quote containing either as `xbrl_rendering`. Ellipsis fails. A quote copied from a different source id fails, even when it appears in another source.

### 8.2 Number check (`numbers.py`)

`numbers_in(text)` finds number tokens with this regex (`re.IGNORECASE`):

```python
_NUM = re.compile(
    r"(?<![\w.])(?P<dollar>[$])?(?P<num>\d[\d,]*(?:\.\d+)?)\s*"
    r"(?P<unit>%|percent|per cent|million|billion|thousand|bps|basis points)?"
    r"(?P<cur>\s*(?:USD|dollars)\b)?",
    re.IGNORECASE,
)
```

For each token it computes `Num(value, unit, scaled, text)`. `value` is `num` with commas removed (a trailing comma is dropped first), times the scale word if any (million = 1e6, billion = 1e9, thousand = 1e3; `scaled=True`). `unit` is:
- `pct` for `%`, `percent` or `per cent`;
- `bps` for `bps` or `basis points`;
- `usd` when there is a `$` before the number or `USD`/`dollars` after it (after any scale word: `1,344.0 million USD`);
- `count` otherwise.

Same unit class means the same `unit`, with one exception: a **scaled** `count` (a number with million/billion/thousand and no currency) also matches a `usd`, because filings and the computed facts write money both ways. So `$3.2 billion` (usd, 3.2e9) matches `3,200.0 million` (scaled count, 3.2e9), and `3,200.0 million USD` matches `$3.2 billion`. An unscaled count never matches usd, and `pct` and `bps` match only themselves.

Ignore:
- four-digit years 1990-2100 (exactly four digits, no comma or decimal, no unit or currency);
- integers 1-9 with no unit or currency;
- quarter or period labels (`Q1`-`Q4`, `first`, `second`, `third`, `fourth`).

Quarter labels need no rule of their own: `Q3` is not a token (the look-behind refuses a digit after a letter), and `first` to `fourth` are words. A claim or falsifier passes if every remaining token matches a number in the **cited source text** or in the pack's computed-facts source (`numbers.check(text, cited_text, facts_text) -> NumberResult(ok, unmatched)`). Match means: the same unit class as above, and `|a-b| <= 0.005*max(|a|,|b|)` after scaling. A table-unit statement such as "(in millions)" is not in prose, so no table scaling is attempted. On failure, retry once with the hint `"State only numbers that appear in your quote or in the computed facts."`. If it still fails, drop the point (for a claim) or set `falsifier=null` with `falsifier_removed=true` (for a falsifier's `text`). A structured falsifier's `threshold` is checked the same way as a one-token text with the unit implied by its metric (10.6); a threshold that fails makes the metric `not_checkable` but keeps the text if the text passes. The same check runs on judge `reason`, `summary`, `contested_note` and `pre_mortem` items against the union of the shown points' quotes plus computed facts. On failure, null the field (no retry).

### 8.3 Words (`words.py`)

```python
from stock_summary import BANNED_TERMS as BASE           # never edited by this feature
ADDITIONS = ["buying", "selling", "sells", "sold off", "rating", "ratings", "analyst", "analysts",
             "price target", "price targets", "target price", "upside", "downside", "valuation",
             "earnings multiple", "p/e", "stock price", "share price", "shares rose", "shares fell",
             "opportunities", "recommended", "recommends", "strong buy", "upgrade", "downgrade",
             "overweight", "underweight", "top pick", "portfolio"]
PHRASE_EXCEPTIONS = ["average selling price", "average selling prices", "selling price", "selling prices",
                     "selling, general and administrative", "credit rating", "credit ratings",
                     "rating agency", "rating agencies", "valuation allowance", "valuation allowances",
                     "loan portfolio", "investment portfolio", "product portfolio", "held for sale"]
```

`find_banned(text, data_names=()) -> list[str]` (lower-cased hits, in order found) works in this order:
1. `s = without_data_names(text, data_names)` (the 25 tickers and company names), so "Best Buy Co., Inc." is a name, not advice.
2. **BASE first**: `hits = advice_terms_in(s)` (`stock_summary`), on the text **before** any exception is blanked. A BASE hit is never excused.
3. Replace each phrase exception in `s` (case-insensitive, word-bounded, longest first) with `" "`.
4. Run the ADDITIONS regex on that text: `\b(` + the additions, longest first, each `re.escape`d, joined with `|` + `)\b`, `re.IGNORECASE` (the same form as `stock_summary._BANNED_RE`).
5. Return BASE hits followed by ADDITIONS hits.

The exceptions relax only ADDITIONS: "selling price" excuses "selling", but "They will sell; the selling price rose." still hits `sell` (BASE).

`RETRY_HINTS` has **one entry for every word `find_banned` can return**: every BASE term and every addition, keyed lower-case. `hint_for(word)` returns `RETRY_HINTS[word.lower()]`; a missing key is a bug the M1 test catches. Copy this dict:

```python
_BUY = '"acquire" or "purchase" (for deals) or "repurchase" (for shares)'
_SELL = '"divest" or "dispose of" (for deals); keep "selling price" only for prices'
_STATE = "state the fact instead"
_REMOVE_PRICE = "remove; the review does not cover the share price or valuation"
RETRY_HINTS = {
    # BASE (stock_summary.BANNED_TERMS)
    "buy": _BUY, "sell": _SELL, "hold onto": _STATE, "undervalued": _REMOVE_PRICE,
    "overvalued": _REMOVE_PRICE, "cheap": _STATE, "expensive": _STATE, "attractive": _STATE,
    "unattractive": _STATE, "bargain": _STATE, "recommend": '"proposed" or "advised"',
    "recommendation": '"proposal"', "outperform": _STATE, "underperform": _STATE,
    "should own": _STATE, "worth owning": _STATE, "avoid": '"prevent" or "reduce"',
    "opportunity": '"prospect" or "potential"', "poised": _STATE,
    "we think": "state what the filing says", "we like": "state what the filing says",
    "compelling": _STATE, "must-own": _STATE, "screaming": _STATE, "no-brainer": _STATE,
    # ADDITIONS
    "buying": _BUY, "selling": _SELL, "sells": _SELL, "sold off": '"declined" or "divested"',
    "rating": 'write "credit rating" if it is a debt rating; otherwise remove',
    "ratings": 'write "credit ratings" if they are debt ratings; otherwise remove',
    "analyst": "remove; the filing excerpts contain no analyst views",
    "analysts": "remove; the filing excerpts contain no analyst views",
    "price target": _REMOVE_PRICE, "price targets": _REMOVE_PRICE, "target price": _REMOVE_PRICE,
    "upside": '"improvement"', "downside": '"deterioration"',
    "valuation": "remove; the review does not cover valuation",
    "earnings multiple": _REMOVE_PRICE, "p/e": _REMOVE_PRICE, "stock price": _REMOVE_PRICE,
    "share price": _REMOVE_PRICE, "shares rose": _REMOVE_PRICE, "shares fell": _REMOVE_PRICE,
    "opportunities": '"prospects"', "recommended": '"proposed" or "advised"',
    "recommends": '"proposed" or "advised"', "strong buy": _REMOVE_PRICE,
    "upgrade": "remove; the review does not cover analyst actions",
    "downgrade": "remove; the review does not cover analyst actions",
    "overweight": _REMOVE_PRICE, "underweight": _REMOVE_PRICE, "top pick": _REMOVE_PRICE,
    "portfolio": 'name the business ("product range", "loan book") or remove',
}
```

If `BANNED_TERMS` gains a word later, add its hint here in the same commit (the test below fails until then). The M1 test (`test_every_hit_word_has_a_retry_hint`) runs `find_banned(f"x {term} x")` for every BASE term and every addition and asserts `hint_for(hit)` is non-empty for every hit.

Where words are checked: every model string at stage time (6.4); the generator again for everything it publishes (13.5); the fixed page copy by a test.

### 8.4 Code gate between stages (`gates.py`)

The gate runs on lens findings (F2) and on advocate points (F4). For each item:
1. `source_id` exists in the pack and is not a code flag; otherwise drop it (`bad_source`).
2. Quote `verify` (8.1); not verified means drop. Log the reason and the loose tier.
3. Set `speaker` from the source map if the model's value differs (log the change).
4. `entity`: if the pack is not a combined filer, set `"company"`. If it is, keep the model's value only if it is `"company"`, or if a case-insensitive substring of it appears in the cited source text or in `<registrants>`; otherwise set `"not_stated"`.
5. Number check (8.2) on `claim`/`finding` and on `falsifier.text`; then the falsifier gates of 10.6 on the structured fields.
6. Words check (8.3), already applied in 6.4; a dropped field means a dropped item.
7. Drop exact-duplicate normalised quotes within a side (or within a lens).
8. Advocates: `side` must equal the call's side, and `point_id`s must be unique; otherwise the stage is invalid and retried (6.4).

For the business-quality lens, `headline_metrics` names that do not appear verbatim (case-insensitive) in the release or MD&A source text are dropped (4.6); this never drops the lens output.

Gate outputs are `kept`, `dropped` with reasons, and stage counts. These feed the quote-match rate per stage (milestone 4).

### 8.5 Support mapping (after F5/F6)

`check_id` maps back to the item. `no` drops the item. `partly` keeps it, with `support="partly"` and its `issues`. A `partly` item is rechecked once in a second support call that batches all `partly` items of that name, and it is dropped unless the recheck says `yes` or `partly` (best-of-two). Missing check ids are treated as `no`.

---

## 9. Combine, Q, places and order (`combine.py`)

### 9.1 Per-run validity, then the combine rule

```python
DIMS = ("business_quality", "financial_strength", "risk_red_flags", "fundamental_momentum", "capital_allocation")
WEIGHTS = {"business_quality": .25, "financial_strength": .15, "risk_red_flags": .20,
           "fundamental_momentum": .20, "capital_allocation": .20}          # sum 1.00

def run_score(run, dim, points_by_label) -> int | None:      # None = cannot_assess
    d = run[dim]
    if d["score"] == "cannot_assess": return None
    p = points_by_label.get(d["deciding_point"])              # "none" -> None
    if p is None or p.support != "yes": return None           # a score needs a deciding point checked "yes"
    return int(d["score"])                                    # "-2".."+2"

def combine_dim(s1, s2):
    if s1 is None and s2 is None: return ("cannot_assess", None, None)
    if s1 is None or s2 is None:  return ("split", None, None)            # one run could not assess
    if s1 == s2:                  return ("agreed", float(s1), 1.0)
    if abs(s1 - s2) == 1:         return ("one_apart", (s1 + s2) / 2, 0.5)
    return ("split", None, None)                                          # 2+ apart (covers +1/-1 sign flips)
```

**The third run (Option B, the default judge design).** After runs 1 and 2, code decides whether a third opus run is needed:

```python
def pivotal(dims, d, s1, s2) -> bool:          # dims as passed to q_and_a; d is split or one_apart
    now = places(*q_and_a(dims)[:2])
    alts = []
    for s in (s1, s2):                           # what places would be if the two runs had agreed on s
        alt = dict(dims)
        alt[d] = ("cannot_assess", None, None) if s is None else ("agreed", float(s), 1.0)
        alts.append(places(*q_and_a(alt)[:2]))
    return any(p != now for p in alts)

def needs_third(dims, runs) -> list[str]:      # the dims the third run will settle
    return [d for d in DIMS if dims[d][0] in ("split", "one_apart")
            and not (runs[1][d] is None and runs[2][d] is None)
            and pivotal(dims, d, runs[1][d], runs[2][d])]
```

The flagged, stale and paused rules of 9.2 do not suppress the third run (the read is stored for when they clear); a name in `cannot_assess` on every dimension never gets one. If `needs_third` is not empty, F7b runs once (one call covers all five dimensions). Only the dimensions in that list are re-combined; every other dimension keeps its two-run result, so the third run can never disturb a dimension that could not change places:

```python
def combine_three(s1, s2, s3):
    scored = [s for s in (s1, s2, s3) if s is not None]
    if len(scored) == 3:
        m = sorted(scored)[1]                                  # median of three
        n = scored.count(m)
        if n >= 2: return ("settled_by_third", float(m), n / 3)   # weight 2/3
        return ("split", None, None)                           # all three differ
    if len(scored) == 2 and scored[0] == scored[1]:
        return ("settled_by_third", float(scored[0]), 2 / 3)
    return ("split", None, None)
```

`run3` is stored for every dimension (the call scores all five); the page shows a settled row as a filled dot at `combined` with the text `The first two reads differed ({a} and {b}); a third read gave {c}.` When the third run leaves the part split (all three differ, or fewer than two scored runs agree), it shows as contested with the text `Contested: the three reads gave {a}, {b} and {c}.` (`Could not assess` in place of a run that could not).

**Option A (the alternative, only if milestone 4 chooses it).** F7 becomes four sonnet runs, two in each case order. Per dimension: fewer than 3 scored runs gives `split` (or `cannot_assess` when none scored); otherwise `combined` = the median of the scored runs (a half point when the middle two differ), the status is `agreed` when all scored runs are equal, `one_apart` when their range is 1, else `split`; `weight` = the share of scored runs equal to the most common value, floored at 0.5. The deciding-point rule applies to each run. The page text for a non-agreed row lists the runs (`The four reads gave +1, +1, 0 and +1.`).

The same `combined` number goes into Q and onto the page (the dot strip shows it, including half points).

### 9.2 Q, a, places

```python
def q_and_a(dims):                       # dims: {dim: (status, combined, weight)}
    usable = [d for d in DIMS if dims[d][0] in ("agreed", "one_apart", "settled_by_third")]
    if len(usable) < MIN_USABLE_DIMS:   # 3
        return None, None, len(usable)
    W = sum(WEIGHTS[d] for d in usable)
    Q = sum(WEIGHTS[d] * dims[d][1] for d in usable) / W          # in [-2, +2]
    a = sum(WEIGHTS[d] * dims[d][2] for d in usable) / W          # in [0.5, 1]
    return Q, a, len(usable)

def places(Q, a):
    if Q is None: return 0
    x = round(PLACES_SCALE * Q * a, 9)                              # 2.5; rounding guards float noise
    p = int(math.copysign(math.floor(abs(x) + 0.5), x))            # round half away from zero
    return max(-PLACES_CAP, min(PLACES_CAP, p))                     # cap 5
```

`|Q·a| >= 0.2` moves one place, `>= 0.6` two, `>= 1.0` three, `>= 1.4` four, and `>= 1.8` five.

Places are forced to 0 when: the name has a hard flag (it shows "Flagged in filings"); its state is not `read`; `settings.REORDER_HIDDEN` is true (every name 0, and the view says the reordering is paused); or the read is stale (a newer material filing exists, 13.3).

### 9.3 Order

```python
def second_order(rows):          # rows: [(ticker, composite_rank, places)], the published top 25
    key = lambda r: (r.rank - r.places, -r.places, r.rank)
    order = sorted(rows, key=key)
    return repair_cap(order, cap=PLACES_CAP)
```

The middle key `-places` corrects a defect in the literal rule `(composite rank - places, composite rank)`. Under that rule a lone +1 ties with the unmoved name above it and loses on composite rank, so a move of one place would never happen. With the middle key, a name the read moved wins ties against an unmoved name, and an unmoved name wins ties against a name the read moved down.

`repair_cap(order, cap)` guarantees `|composite_rank - position| <= cap` for every name. Iterate positions `i = 1..N`. Among unplaced names with `rank - cap <= i`: if one has `rank + cap == i` (a deadline), place it; otherwise place the one that comes first in `order`. This always succeeds, because each position has at most one deadline and at least one eligible name. It changes nothing when the sorted order already satisfies the cap.

### 9.4 What the page says about a move

`move = composite_rank - position`. Chip and words:

| Case | Chip |
|---|---|
| state not read | `Not read yet` (or `Not read tonight` when failed) |
| hard flag | `Flagged in filings` |
| `places == 0` | `About the same place` |
| `places != 0` and `move == 0` | `About the same place` |
| `move > 0` | `1 place higher` / `N places higher` |
| `move < 0` | `1 place lower` / `N places lower` |

The fixed note under the list reads: "Moves are counted in the second-opinion order and capped at 5 places. A name can shift when names around it move."

### 9.5 Worked example (trial numbers)

Scores are the six trial reads (run 1 / run 2). They were produced under the old prompts, so this is arithmetic only.

| Name (rank) | BQ .25 | FS .15 | RR .20 | FM .20 | CA .20 | Usable W | Q | a | 2.5·Q·a | places |
|---|---|---|---|---|---|---|---|---|---|---|
| APA (1) | 0/0 → 0 | +1/+1 → 1 | -1/-1 → -1 | 0/CA → split | +1/+1 → 1 | 0.80 | 0.1875 | 1.000 | 0.469 | 0 |
| EXPE (3) | +1/+1 → 1 | 0/0 → 0 | 0/0 → 0 | +1/+1 → 1 | 0/0 → 0 | 1.00 | 0.4500 | 1.000 | 1.125 | +1 |
| EG (4) | -1/-1 → -1 | 0/0 → 0 | -1/-1 → -1 | -1/-1 → -1 | +1/0 → 0.5 (w .5) | 1.00 | -0.5500 | 0.900 | -1.238 | -1 |
| MU (6) | +1/0 → 0.5 (w .5) | +1/+1 → 1 | -1/-1 → -1 | +1/+1 → 1 | 0/CA → split | 0.80 | 0.34375 | 0.84375 | 0.725 | +1 |
| DXCM (11) | +1/0 → 0.5 (w .5) | 0/0 → 0 | -1/-1 → -1 | +1/+1 → 1 | 0/-1 → -0.5 (w .5) | 1.00 | 0.0250 | 0.775 | 0.048 | 0 |
| ED (20) | +1/+1 → 1 | 0/0 → 0 | 0/0 → 0 | CA/CA → cannot | -1/-1 → -1 | 0.80 | 0.0625 | 1.000 | 0.156 | 0 |

(CA = cannot_assess.) Trial finding 6 says EG's financial-strength 0 rested on investment income alone. Under the deciding-point rule it becomes cannot_assess: usable W = 0.85, Q = -0.6471, a = 0.8824, 2.5·Q·a = -1.427, places still -1.

Order of the published top 25 (others places 0): keys are APA (1,0,1), HST (2,0,2), EXPE (2,-1,3), EG (5,1,4), BBY (5,0,5), MU (5,-1,6), CF (7,0,7), and so on. The sorted order is APA, EXPE, HST, MU, BBY, EG, CF, VLO, ... DXCM stays 11th and ED 20th. Moves: EXPE 3 → 2 "1 place higher"; HST 2 → 3 "About the same place"; MU 6 → 4 "2 places higher"; EG 4 → 6 "2 places lower" (EG and MU step past each other, so each moves two); BBY 5 → 5. All moves are within the cap, so `repair_cap` changes nothing.

### 9.6 Tests (`tests/test_second_opinion_combine.py`)

- `test_combine_rule_table`: every pair of {-2..+2, None} gives the status, combined and weight in 9.1.
- `test_score_needs_a_yes_deciding_point`: deciding point `none`, a `partly` point, or an unknown id gives cannot_assess for that run.
- `test_q_and_a_match_the_worked_example`: the six rows above to 1e-9, including EG both ways.
- `test_fewer_than_three_usable_dims_gives_no_move`.
- `test_places_thresholds`: Q·a values 0.19, 0.2, 0.59, 0.6, 1.8, 2.0 and their negatives give 0, 1, 1, 2, 5, 5.
- `test_order_worked_example`: reproduces the order and the moves in 9.5.
- `test_lone_plus_one_moves_one_place` and `test_lone_minus_one_moves_one_place`.
- `test_cap_holds_on_chains`: random places in [-5, 5] for 25 names over 10,000 seeded trials, plus hand-built chains (five consecutive +5s; +5/-5 interleaved); every `|move| <= 5`, and `repair_cap` is a no-op when the sort already satisfies the cap.
- `test_flagged_and_unread_names_get_no_places` and `test_reorder_hidden_gives_published_order`.
- `test_same_function_feeds_log_and_payload`: `publish` and `view` produce the same `second_order` for one fixture.
- `test_third_run_only_when_pivotal`: on the 9.5 numbers, APA, EXPE, DXCM and ED need no third run; MU needs one for business quality only (+1/0 would give 1 or 0 places; its capital-allocation split 0/CA is not pivotal), and EG needs one for capital allocation only (+1/0 would give -1 or -2 places).
- `test_combine_three_table`: every triple of {-2..+2, None} gives the status, combined and weight of `combine_three`; non-pivotal dimensions keep their two-run values.
- `test_option_a_combine`: four-run cases (all equal; range 1; range 2; two scored) give the statuses and medians above.

Position-bias and steadiness measures (milestone 4 CLI, not unit tests), written to `measurements/steadiness-{date}.json`:
- `read --bias-check` repeats judge run 1 twice more with the **same** case order and fresh rubric permutations (9.7). It reports the run-to-run difference rate (same case order) against the swap difference rate (opposite case orders), `better_supported_case == "A"` frequency across all runs, and the **position effect**: the mean score of each dimension by the position it was shown in (1-5) and by anchor direction. A swap rate clearly above the same-order rate means case-position bias; a position effect above 0.3 points means rubric-order bias. The two repeats also give the data for Option B: how often a third run would have been needed and how often it would have changed places.
- `read --steadiness` adds four sonnet judge runs per name (two per case order, own permutations) and reports, for each design, the share of dimensions that end agreed or one apart, the share that end split, and `cost_usd_by_model` per read.
- **Choosing the design.** Option B is the default. Choose Option A only if, on the milestone-4 names, the four sonnet runs end in fewer split dimensions than two opus runs plus the third run **and** cost no more plan usage per read by `cost_usd_by_model`. A tie in split count (whatever the cost) keeps Option B. Record the numbers and the choice in the measurements file, `settings.JUDGE_DESIGN` and the registry (EVALUATION-SPEC.md 2). Either way the choice is frozen with `v1`.

### 9.7 Randomized rubric order (`ordering.py`)

Each judge run (runs 1, 2 and 3, and every plain-judge, prior and bias-check run) sees the five dimensions in its own order, and in alternate runs the score anchors run from `+2` down to `-2` instead of `-2` up:

```python
def judge_order(ticker, vintage, prompt_version, stage, run) -> dict:
    h = int(sha256(f"{ticker}|{vintage}|{prompt_version}|{stage}|{run}".encode()).hexdigest(), 16)
    rng = random.Random(h)
    dims = list(DIMS); rng.shuffle(dims)
    return {"dims": dims, "anchors": "down" if (h >> 8) % 2 else "up"}
```

The order is applied in three places, all by code: the rubric blocks in `{{RUBRIC}}` (PROMPTS.md 7 is written as one block per dimension), the dimension list in the instructions, and the order of `properties` in the schema passed with `--json-schema` (the schema file is re-serialised with its `properties` in that order; `required` is unchanged). Python reads the answer by key, so the order never reaches the combine. The permutation is stored per run in `latest.json` `judge_order` and in the vintage file. The scheme is frozen with `v1`; changing it needs a new registry entry. Test: `test_judge_order_is_seeded_stored_and_applied` (same inputs give the same order; the rendered rubric, instructions and schema all follow it; the stored order equals the one used).

### 9.8 Name-only prior read (F0)

One call per debate read, with the judge's alias, **no evidence**: the company name, sector, the scored form and its filing date, and the rubric (PROMPTS.md 11). It asks what the model expects the filings to show on each dimension, or `cannot_assess`. Code computes `Q_prior` with the same `q_and_a` (one run, so each scored dimension is `agreed` with weight 1; no deciding-point rule, because there are no points). It is logged in `latest.json` `prior`, in the daily log as `prior_q` and in the vintage file. It is **never shown** (I9). Uses: the nightly `corr(Q, Q_prior)` alert (7.4), and a Test 1 control (EVALUATION-SPEC.md 4.3), so the incremental IC measures what the filings add beyond what the model already believed about a well-known company (`research/ai-research.md` P2: in a recent study a no-data ranking scored 0.69 on pre-cutoff periods and 0.25 after; moderate evidence). The prior read runs on top-25 reads, on the evaluation track's debate arm and on Test 1's debate 300 (+300 calls). It does not run on plain-only reads.

---

## 10. Flags, news, insider, results due, official records and falsifiers

### 10.1 Flags (`flags.py`, code only)

| code | Level | Rule | Lookback |
|---|---|---|---|
| `restatement` | hard | 8-K with item 4.02 | 24 months |
| `late_filing` | hard | form `NT 10-K`, `NT 10-Q`, `NT 10-K/A`, `NT 10-Q/A`. v5: `reason_class` from the NT form's Part IV narrative: `accounting_or_audit` if it matches `restat|accounting|audit|internal control|impairment|revenue recognition|valuation of`, else `transaction` if it matches `acquisition|merger|divest|spin-off|transaction`, else `other`; `read_this=True` for `accounting_or_audit`; the text adds `; reason given: accounting or audit work` (or `a transaction`, or nothing for `other`) | 24 months |
| `going_concern` | hard | regex `substantial doubt (about|as to|regarding) (the |its )?(company'?s? |our )?ability to continue as a going concern` in the latest 10-K's full cleaned text, **not** preceded within 60 characters by `no |not |did not |does not |without ` | until a later 10-K lacks it |
| `material_weakness` | hard | regex `material weakness(es)?` in latest 10-K Item 9A, not preceded within 80 characters by `no |not |did not identify |were no |was no |there are no |remediat(ed|ion of) ` | until a later 10-K lacks it; Item 9A missing means `not_checked` |
| `auditor_change` | info | 8-K item 4.01; `read_this=True` if `disagreement` or `reportable event` appears in that 8-K's text not negated by `no |there were no |there have been no ` within 40 chars | 12 months |
| `officer_change` | info | v5: 8-K item 5.02 **only** when its text names a departing principal executive, financial or accounting officer: `chief executive officer|chief financial officer|chief accounting officer|principal (executive|financial|accounting) officer` within 300 characters of `resign|retire|depart|step(ped)? down|terminat|will leave|separat`. A 5.02 about directors, elections or pay alone does not fire. `read_this=True` when the text says `effective immediately` or names no successor or interim (`successor|interim|appointed|named` absent) | 12 months |
| `cyber_incident` | info | 8-K item 1.05 | 12 months |
| `listing_notice` | info | 8-K item 3.01 | 12 months |
| `sec_comment_letters` | info | form `UPLOAD` (the SEC's letter; `CORRESP` alone does not fire). v5: `comment_topics(text)` tags `revenue_recognition` (`revenue recognition|ASC 606`), `non_gaap` (`non-GAAP`), `segments` (`segment`), `impairment` (`goodwill|impairment`), `liquidity` (`going concern|liquidity`), else `other`. `read_this=True` only for `revenue_recognition` or `non_gaap`. Text: `SEC staff comment letter on {topics}, released {filed}` (the release date, i.e. the UPLOAD's filing date), where `{topics}` joins `settings.COMMENT_TOPIC_WORDS` phrases with "and": `revenue_recognition` "revenue recognition", `non_gaap` "non-GAAP measures", `segments` "segment reporting", `impairment` "impairment", `liquidity` "liquidity or going concern", `other` "other matters". A test (`test_comment_topics_have_no_underscore`) asserts that no underscore reaches flag text | 12 months |
| `timing_slip` | info | v5: the latest 10-Q or 10-K's filing lag (`filingDate - reportDate`) is at least 10 days longer than the same form's lag a year earlier. Text: `10-Q filed {n} days later after quarter end than a year ago.` A second, page-only part fires when tonight's next results date (`stock_detail[t].earn`, `est` false) is at least 7 days later in the quarter than a year earlier: `Results scheduled {n} days later in the quarter than a year ago.` | the latest periodic filing |
| `regulator_event` | info | v5: every 7.01 or 8.01 8-K (and its EX-99.1) in the last 90 days, scanned by `flags.regulator_scan(text)` for `warning letter`, `recall`, `Form 483`, `subpoena`, `civil investigative demand`, `Department of Justice`, `Federal Trade Commission`, `consent decree`, `coverage determination`, `CMS` (whole word, upper case only), `rate case`, `rate order`, `Notice of Proposed`, `cybersecurity incident`, `class action`, `strike`, `outage`, `force majeure`, `explosion`, `fire at`; each must not be negated within 40 characters (10.1 negation style). The keyword maps to a fixed class phrase (for example `warning letter`, `Form 483` → `an FDA warning letter or inspection finding`). Shown only as an Official records line (10.5), never twice | 90 days |

Each flag stored is `{"code","level","form","filed","accession","url","text","read_this","detail"}` (`detail` holds `reason_class`, `topics` or the scan's keyword class), where `text` is a fixed phrase per code ("Late-filing notice (NT 10-Q)", "Non-reliance on earlier financial statements (8-K Item 4.02)", and so on). `flags_checked` records `checked` or `not_checked` per hard flag. The coverage line counts a name as "not checked" if any hard flag is `not_checked`. Tests use fixture submissions JSON and fixture text for every rule, including each negation. v5 adds `tests/test_second_opinion_flags_v5.py` (BUILD-ORDER.md milestone 2): NT text "additional time ... to complete its review of revenue recognition" gives `accounting_or_audit`; a 5.02 that only elects a director does not fire; a CFO resignation "effective immediately" gives `read_this`; a letter with "ASC 606" gives `revenue_recognition` and a letter on cybersecurity disclosure only gives `other` with `read_this` false; shifted filing dates fire `timing_slip` and dates within tolerance do not; `est=True` suppresses the schedule part; the DXCM March 2025 8-K fixture ("received a warning letter") fires `regulator_event` and "no warning letter" does not.

**Which flags go into the pack.** The pack's `<code_flags>` hold every flag except `regulator_event` and the schedule part of `timing_slip`: those two are page-only, because one comes from routine 8-Ks outside the vintage and the other from the quant data's earnings date. **None of the v5 flags changes the vintage** (5.3); only the hard flags of v4 can trigger a reread (7.3).

v1 shows flags in the second-opinion view and sheet section only. Moving them into "The case against" (`caseItems`, `background-plan-v3.md` §4.6) is out of scope here. It changes a `dashboard_detail_<NN>.js` bucket file and `tests/test_case_against.py`, and needs its own change.

### 10.2 News (`news.py`, stage 0)

- GDELT DOC 2.0: `https://api.gdeltproject.org/api/v2/doc/doc?query=<q>&mode=ArtList&format=json&maxrecords=50&timespan=14d&sort=DateDesc`. The query is `"<company name without Inc/Corp/Co/plc/Ltd suffixes>" sourcelang:english (domainis:reuters.com OR domainis:apnews.com OR ...)`, with `settings.NEWS_DOMAINS` as the allowlist: reuters.com, apnews.com, bloomberg.com, wsj.com, ft.com, cnbc.com, marketwatch.com, barrons.com, nytimes.com, washingtonpost.com, axios.com, businesswire.com, prnewswire.com, globenewswire.com. Names that are common words (a list in settings; start with `APA`, `ALL`, `CF`, `ED`, `ES`, `HST`, `MAS`, `SWK`) use the full legal name and add the ticker in quotes as an OR term.
- Serial, at least 6 s apart. Accept only an HTTP 200 whose body parses as JSON with `articles`; a plain-text 200 counts as an error. On error, retry once after 30 s, then skip the name ("News not checked tonight").
- Drop a headline when its title (case-insensitive) matches `upgrade|downgrade|price target|target price|rating|analyst|outperform|underperform|overweight|underweight|buy|sell|stock to|stocks to|shares (rise|fall|jump|drop|slide|soar)`. Dedupe by normalised title (`difflib` ratio >= 0.85) and by URL. Cap at 20 per name, newest first.
- Stage 0 input: JSON-encoded headlines (`ensure_ascii=False`) with `news_id` N01..N20, date, outlet domain and title. The output (schema in PROMPTS.md) per headline: `about_this_company` (bool), `already_in_filings` (bool), `category` (enum), `injection_or_promotional` (bool), `repackaged_old_news` (bool). There is no free-text field.
- The line shown (code-written; headlines never shown): take headlines with `about_this_company && !injection_or_promotional && !repackaged_old_news && category not in {"not_material", "market_move_only"}`. Group them by category. Pick the group whose newest date is latest (ties go to the larger group). The line is `"News, {Mon D, YYYY}: {CATEGORY_PHRASE} ({n} outlet(s)). {IN_FILINGS}"`, where `IN_FILINGS` is `"Also in the filings read."` if any in the group has `already_in_filings`, else `"Not in the filings read; not weighed."`. Category phrases: `regulatory_or_legal` "a regulatory or legal development about the company"; `earnings_or_guidance` "a results or company-outlook report"; `deal` "a merger, acquisition or divestiture report"; `leadership` "a leadership change report"; `operations_or_product` "an operations or product event"; `financing` "a financing or capital report"; `labor_or_supply` "a labor or supply disruption report"; `other_material` "another material event". The line runs through the word check.
- News is never in any pack, never scored and never a reread trigger. The page credits "News headlines: GDELT Project" with its link.

### 10.3 Insider line (`insider.py`)

Read `SHARED_ROOT/data/insider/filings.json` (the existing cache) through `insider_activity.rows_from_sec(entry, today)` and keep rows from the last 90 days with codes `P` and `S`. Drop a row when any of these holds:
- `shares` is None, under 1, or not a whole number (fractional, e.g. the 0.97-share plan purchase);
- `value` is None or under `INSIDER_MIN_VALUE_USD` (25,000);
- `insider_activity.holder_only(role)` is true;
- **`plan` is true** (v5 correction). `insider_activity.parse_form4` already reads the Form 4 Rule 10b5-1 checkbox (`aff10b5One`, `insider_activity.py:145`) and every row from `rows_from_sec` carries `plan` (:282). v4 wrongly said plan trades could not be told apart. The checkbox is required on Forms 4 filed from 2023-04-01, so it covers the whole 90-day window.

Record `dropped_plan` and `dropped_small` (size, fraction and holder rules) separately. The pack's insider source line reads, for example: `Open-market purchases by officers and directors, 90 days to 2026-12-17: 0. Open-market sales: 3, total 1.84 million USD (filtered: pre-arranged plan trades, trades under 25,000 USD, fractional-share trades and 10% holders removed).` Test: `test_insider_line_drops_plan_rows` (milestone 2).

The opportunistic-versus-routine split (Cohen, Malloy and Pomorski: a routine insider traded in the same calendar month in each of the three prior years) needs three years of history, which the 400-day cache lacks. It is the **optional** milestone 11 (`insider_cmp.py`): history from the SEC Insider Transactions Data Sets (quarterly ZIPs, the latest 12 quarters, about 150 MB once), plan rows and v4's filters dropped, each owner classed `routine`, `opportunistic` or `unclassified` (counted, never dropped silently). If built, it feeds the **forward track only** (EVALUATION-SPEC.md 5), as a logged line and a candidate `Q_code` component under a new registry entry; it does not change the shown insider line or the top-25 pack until a later registry entry says so. Evidence: strong in the original paper for the top half of firms by size, including sells; an unrefereed 2020-2025 study did not reproduce the split, and opportunistic unplanned sells are expected to be rare in large caps (`research/signals.md` §5).

### 10.4 Results due

The generator computes this at 02:00 from tonight's `stock_detail[t].earn.d`. If `0 <= (earn.d - run_date).days <= 3`, the line is `"Results due {Mon D, YYYY}; this read is from filings before them."` with `(estimated date)` appended when `earn.est` is true. Register it as claim `second_opinion.results_due`.

### 10.5 Official records (`events/`, stage A2, code only)

Why: the Dec 3, 2026 Medicare coverage proposal on glucose monitors, which mattered to DXCM, was in no SEC filing and was missed by the news check; the CMS Coverage API had it the same day (`research/event-feeds.md` §1). This module shows such public agency records beside the read. **It is never scored, never in a pack and never a reread trigger** (I9), the same rule as news.

**Sources in v1** (`settings.EVENT_SOURCES`; each can be switched off):

| Source | Adapter | Requests a night | Default | Matching |
|---|---|---|---|---|
| CMS Coverage API, **report endpoints only** (`api.coverage.cms.gov/v1/reports/local-coverage-proposed-lcds`, `...-final-lcds`, `...-articles`, `national-coverage-ncd/`, `national-coverage-ncacal/`) | `cms_coverage.py` | 2-4 | on | topic terms (`coverage_terms`) on title and note; the line says it names no company |
| Federal Register API (`/api/v1/documents.json`) | `fedreg.py` | about 30 | on | per-ticker agency + term rules; RULE and PRORULE only, plus NOTICE from a per-ticker agency allowlist |
| openFDA device `recall` and `enforcement` | `openfda.py` | 2-4 | on | exact `recalling_firm` names (`fda_firms`); rows grouped by `res_event_number` |
| SEC 8-K 7.01/8.01 scan | `sec_8k_scan.py` | 0 (cached filings) | on | the `regulator_event` flag (10.1) |
| CPSC Recalls (`saferproducts.gov/RestWebServices/Recall`) | `cpsc.py` | about 6 | **off until the terms are read** (OPEN-QUESTIONS Q11) | company fields only (Manufacturer, Importer, Distributor); never the title; retailer-only matches are logged, not shown |
| Insurer disaster line (OpenFEMA declarations, NHC storms) | `catastrophe.py` | 2 | **off** (Q12) | sector, not company: only tickers whose `event_entities` entry has `sector_lines: [catastrophe]` |

**Never call** the CMS `/v1/data/lcd/...` endpoints or `/v1/metadata/license-agreement/`: they need a token that accepts medical-code licences, which is the owner's decision and is not needed (the report endpoints give titles, ids, dates and links). Not in v1, with reasons, in `WHATS-NEW-V5.md`: SEC litigation releases RSS (deferred; a possible later adapter), EDGAR full-text search (undocumented endpoint), DOJ press releases, CourtListener, FDA warning-letter pages, regulations.gov, FCC, EIA, state utility dockets, PTAB, EDIS, NRC, WARN notices and FINRA short interest.

**Pacing and failure.** One client per host (`events/http.py`), serial, 1 request a second per host (SEC hosts share the 4.1 client and its pacing). A 120-second total budget for the stage. On any error (HTTP error, timeout, a 200 that is not JSON, an empty body), retry once after 30 s, then mark that source `not_checked` for the night; nothing raises out of stage A2. The CPSC client refuses any query parameter not in its known list **before** sending, because a misspelled parameter makes that API return every record. Never send the owner's contact details; the SEC identity of 4.1 is used only for SEC hosts.

**Ticker mapping: `second_opinion/event_entities.yaml`**, written by hand (never by a model) and reviewed when the top 25 changes. Fields per ticker: `cik`, `names`, `fda_firms`, `cpsc_entities`, `coverage_terms`, `fr` (list of `{agencies, terms, types}`), `sector_lines`. Matches are exact, word-bounded and case-insensitive; names, never bare tickers (the common-word tickers of 10.2 make bare tickers unsafe). A top-25 name with no entry shows `Official records: not set up for this company yet.` The milestone-6 session writes entries for the current top 25 (`research/event-feeds.md` §4 has worked examples) and the owner's Claude Code session adds one whenever a new name enters.

**Record and dating.** `data/second_opinion/events/events.jsonl`, append-only, one JSON object per event: `{event_key, source, kind, tickers, match: {field, term, type: company|topic}, source_id, title, agency_dates: {...}, first_seen_utc, url, raw_sha256, in_filings: yes|no|not_checked, backfill}`. **`first_seen_utc` is the date of record**: written once and never moved (agency dates can be earlier than public posting: CMS's `updated_on` was Nov 24 for a Dec 3 posting). Agency dates are shown only with their label (`comments close`, `recall initiated`). The first run loads 12 months per source with `first_seen_utc = null` and `backfill: true`; backfilled events are labelled `before tracking began` and are never used point-in-time.

**De-duplication.** Within a source by a stable key (openFDA `res_event_number`, CPSC `RecallNumber`, FR `document_number`, CMS display id + version where the note or status changed, 8-K accession). Across sources only when an id string is shared (recall number, LCD id, FR document number) and the ticker and a 10-day window match; then one line with both links. Without a shared id they stay separate (a false merge hides an event).

**`in_filings`.** Code searches the cached text of the ticker's 10-Q, 10-K and 8-Ks filed **after** `first_seen_utc` for the source id or title: found gives `yes`; no later filing yet gives `no`; text not cached gives `not_checked`. No model decides this.

**What the page shows** (13.3): the block `Official records`, below the news line, at most 3 lines from the last 90 days, newest first. Every line is written by code from a fixed template; source free text (recall reasons, abstracts) is never shown. A short title is shown only after the word check; a hit drops the title and keeps the template. Templates (`events/lines.py`):
- `Medicare coverage proposal posted, {first_seen}: "{title}" ({id}); comments close {comment_end}. Names no company; listed here for its product category. {IN_FILINGS}`
- `FDA device recall posted, {posted} (Class {c}, {n} product records). {IN_FILINGS}`
- `Federal Register {rule|proposed rule}, {date}, {agency}: "{title}". {IN_FILINGS}`
- `Consumer product recall, {date}: {company field} listed as {importer|manufacturer|distributor}. {IN_FILINGS}`
- `Current report (8-K Item {7.01|8.01}), {date}, mentions: {keyword class}.`
- Insurers only, when on: `Federal disaster declarations, last 30 days: {n} ({types}).` When this line is on, OpenFEMA's terms require a fixed credit under the view: the sentence `This product uses the Federal Emergency Management Agency's OpenFEMA API, but is not endorsed by FEMA.`, the endpoint URL with its version, and the access date; no FEMA or DHS logo (`settings.OPENFEMA_CREDIT`; v6, `research/qual-update.md` 2.4). The word check excuses that fixed credit as it excuses the GDELT credit.

`IN_FILINGS` is `Not in the filings read; not weighed.` (`no`), `Also named in a later filing; not weighed.` (`yes`) or `Not weighed.` (`not_checked`). Each line links to its official page; the link must start with one of `settings.RECORD_URL_PREFIXES` (3.7), else the line is shown without a link. Each source used is credited by name under the view, as GDELT is. The coverage line (13.3) gains `{k} not checked for official records` when a source failed. No colour, icon, count, total or ordering effect.

**Logging.** Per night, in `run.json` `events`: requests, refusals and bytes per host; events new, merged and shown; sources `not_checked`.

**Tests** (`tests/test_second_opinion_events.py`, no network, no clock; the fake HTTP client records every URL):

| Test | Checks |
|---|---|
| `test_events_cms_dexcom_replay` | Fixture = the proposed-LCD report as of Dec 3, 2026 (with DL33822 "Glucose Monitors"). With `as_of=2026-12-03`, DXCM's card shows the coverage line with "comments close Jan 16, 2027". A fixture without the row shows nothing. |
| `test_events_cms_uses_reports_only` | No adapter calls `/v1/data/lcd` or `/v1/metadata/license-agreement` (on the fake client's URL log). |
| `test_events_openfda_groups_res_event` | Three product rows with one `res_event_number` give one event; recall and enforcement rows merge. |
| `test_events_cpsc_company_fields_only` | The "Delta" fixture gives MAS only for the Delta Faucet / Masco Canada record; "Delta Max" and Delta Cycle give nothing. A BBY retailer-only record is logged, not shown; the Insignia importer record is shown. |
| `test_events_cpsc_param_guard` | A misspelled parameter raises before any request. |
| `test_events_fr_filters` | Type and agency filters apply; an FTC premerger NOTICE naming Expedia is dropped. |
| `test_events_8k_scan` | The DXCM 2025 8-K fixture ("received a warning letter") gives a line; "no warning letter" does not. |
| `test_events_dating` | `first_seen_utc` is set once and never moves on re-fetch; backfill rows are labelled and excluded from point-in-time use. |
| `test_events_dedupe_cross_source` | 8-K and FDA rows sharing a recall number merge; rows without a shared id do not. |
| `test_events_words` | Every template, filled with fixture titles containing "Sale"/"resold", passes the word check (titles dropped, template kept). |
| `test_events_failure_paths` | 500, timeout, non-JSON 200 and an empty body each give `not_checked` and the coverage clause; nothing raises out of stage A2. |
| `test_event_entities_yaml` | Each top-25 ticker in the fixture list has an entry or gets the "not set up" line; the CIK matches `ticker_map`; no term is under 4 characters. |
| `test_events_display_only` | Main payloads are byte-identical with events on and off; no event field reaches pack text, selection reasons, Q or places. |

Live check (milestone 6, the owner's PC): run `python -m second_opinion events --save-fixtures` once for the 25 names, save raw responses as fixtures, and show the owner every line it would print before `PUBLISH_VIEW` changes. *Unverified (`research/event-feeds.md`): whether CMS report rows appear before the public notice; the exact public page each openFDA record should link to (the API returns data, not a page; check the FDA recall-database URL form at milestone 6 and set its prefix in `RECORD_URL_PREFIXES` only once checked).*

**Resolved in v6** (`research/qual-update.md` 2.2-2.5):
- **CMS report endpoint works:** one stored fetch of `local-coverage-proposed-lcds` returned valid JSON (97 rows, 12 fields each, no licence note), and DL33822 "Glucose Monitors" (version 13, `updated_on` 11/24/2026) is still listed, matching the DXCM fixture. Milestone 6's live run is still the real check.
- **CPSC terms: none found.** The Recall API page says the information is publicly available to developers; the programmer's guide lists 23 valid parameters and has no terms; the site Disclaimer covers accuracy and links only. The guide's own sample code uses two parameters not on its list (`DateEnd`, `RecallFirm`), which confirms that the parameter guard is needed. The default stays **off** until the owner has seen these findings (OPEN-QUESTIONS.md Q11); it needs no account, so turning it on is a one-word yes.
- **OpenFEMA terms: resolved** (the credit text above; no key, no registration, no stated rate limit). The insurer line stays off by default (Q12).
- **NHC storm file:** `https://www.nhc.noaa.gov/CurrentStorms.json` (operational since about May 15, 2020; root object `activeStorms`, an empty array when no storm is active; public domain). `settings.NHC_STORMS_URL`. Milestone 6 confirms the file is still there, since the research shell could not reach the host.

### 10.6 Structured falsifiers (`falsifiers.py`, code only)

Each advocate point carries a structured falsifier instead of v4's free-text `what_would_prove_it_wrong` (PROMPTS.md 3 and 10.3): `{metric, direction, threshold, by, text}`. It turns an unchecked sentence into a claim that code can test at the next filing (trial finding 11 found a falsifier carrying a number from outside the pack; `research/ai-research.md` P1).

| `metric` | What code reads from `facts.parquet` (4.5) | Unit of `threshold` |
|---|---|---|
| `revenue_growth_yoy` | latest quarter's revenue vs the same quarter a year earlier | percent |
| `operating_margin` | latest quarter's operating income ÷ revenue | percent |
| `net_income` | latest quarter | million USD |
| `operating_cash_flow` | four quarters | million USD |
| `free_cash_flow` | four quarters | million USD |
| `net_debt` | latest | million USD |
| `cash` | latest | million USD |
| `diluted_shares` | latest quarter's weighted diluted shares | million shares |
| `dividends_paid` | four quarters | million USD |
| `accruals_to_assets` | four quarters (4.5) | percent |
| `cash_conversion` | four quarters (4.5) | times |
| `not_checkable` | nothing; `direction` and `threshold` are `none` | - |

**Gates** (at F4, after the number check of `text`), following the failure modes of an untestable kill criterion. Each failure sets `metric = "not_checkable"`, keeps `text` if it passed its own checks, sets `checkable = false` and records the reason:
1. `entity` of the point is not `company` (a subsidiary of a combined filer): the facts are the filer's, so the test would not be about the point.
2. The metric's current value cannot be computed from the facts (no line in the pack): it could not be resolved later either.
3. `threshold` is not a number (`^-?[0-9]+(\.[0-9]+)?$`), or it is neither `0` nor a number that passes the number check (8.2) against the cited source or the facts text, in the metric's unit. `0` always passes this gate (a sign change, for example free cash flow below 0, needs no quoted zero).
4. Already met: the current value is already on the falsifying side (`direction` `below` and current value below the threshold, or `above` and above). A test that has already happened tests nothing.
5. `direction` is `none` while `metric` is not `not_checkable`, or the reverse.

**Storage.** At F9 every kept point's falsifier is appended to `falsifiers/{TICKER}.jsonl`: `{ticker, vintage, prompt_version, side, point_id, dim, metric, direction, threshold, by, read_date, read_accession, checkable, reason, status: "pending"}`. Evaluation-track and Test 1 reads append to `eval/falsifiers.jsonl` the same way.

**Resolution** (stage B, nightly; 0 calls). For each `pending` row: `by = next_10Q` waits for the next 10-Q or 10-K filed after `read_accession`; `next_10K` waits for the next 10-K. Once that filing's facts are in `facts.parquet` (refreshed weekly; until then the row stays pending), code computes the metric as of that filing: `broken` if the falsifying condition is met (value below the threshold for `below`, above for `above`), `held` if not, `not_resolvable` if the fact is missing. The row is rewritten with `status`, `resolved_accession`, `value` and `resolved_at_utc` (the file is rewritten atomically; rows are never deleted). No model decides any of this.

**Use.** The page's "What would change this read" (13.3) shows the text with its code-set status. Monitors (7.4): broken rate for bull vs bear falsifiers, and the share that are `not_checkable`. Evaluation: EVALUATION-SPEC.md 4.7 and 7.

**Tests** (`tests/test_second_opinion_falsifiers.py`; the gates at milestone 4, where F4 first runs them, and resolution at milestone 5): each gate on a built case; a threshold of 18.0 with metric `operating_margin` passes against a facts line `Operating margin ... 19.4%` only when `18.0` or `18.0%` appears in the cited source or facts; a threshold of `0` passes gate 3 with no quoted zero; resolution gives `held`, `broken` and `not_resolvable` on fixture facts; `next_10K` ignores a 10-Q; a row is never deleted; the payload's watch status follows the stored status only.

---

## 11. The scheduled task (requirements only)

The screener's own Claude Code session on the owner's PC registers the task by copying the Option Quotes entry in `scripts/register-tasks.ps1`. Requirements:

### 11.1 Spec entry (in `$Specs`, after Option Quotes)

```
@{
    Name        = 'Screener Second Opinion'
    Script      = 'refresh-second-opinion.ps1'
    At          = '9:15PM'
    Days        = @('Sunday', 'Monday', 'Tuesday', 'Wednesday', 'Thursday')
    NoLogon     = $true
    NoCatchUp   = $true
    Limit       = (New-TimeSpan -Hours 3)
    Description = 'Reads the published top 25 filings with Claude Code and writes the display-only second opinion to data/second_opinion/, which the 02:00 run reads. Uses Claude quota (stands down for 24h after a usage limit). Touches no tracked file, runs no git command, takes no repo lock, and can never change a score.'
}
```

Why 21:15, Sunday to Thursday:
- It is after Option Quotes (20:00, 30-minute limit) and after the latest possible end of the 18:00 Data Retry (3-hour limit, so 21:00).
- It finishes before the 02:00 data run (3-hour limit, so 00:15 at worst).
- It feeds the Monday-Friday 02:00 runs.
- It sits outside the 06:00 and 13:00 code sessions.

There is no `LogonDelay`, so the `["PT3M","PT20M"]` pair test (`test_option_quote_refresh_task.py:80-84`) is untouched.

v6: the paper investor is **not** registered here. It has its own task ("Paper Investor", Monday-Friday 03:30) registered by its own script in its own folder outside the repo (INVESTOR-SPEC.md 4), so this file's task count stays at seven and `scripts/register-tasks.ps1` never names it. `scripts/register-tasks.ps1` (no diff since v5) still creates six tasks today.

### 11.2 `scripts/refresh-second-opinion.ps1`

- ASCII only and UTF-8 with BOM. Use only cmdlets in `tests/test_scripts_static.py` `KNOWN`, with no `Move-Item`, `Rename-Item`, `Start-Process`, `Stop-Process` or `Wait-Process`. Braces and parentheses must balance.
- Copy `scripts/refresh-option-quotes.ps1`'s shape: `$ErrorActionPreference = 'Continue'`, the log at `logs/second-opinion-<yyyy-MM-dd_HHmmss>.log`, `function Write-Log` with the same format, `Set-Location $RepoPath`, `& python -m second_opinion nightly 2>&1` with each line logged, a WARN with the code when the exit code is non-zero, then `git status --porcelain` with a WARN if the tree is dirty ("should not be"), and finally a bare `exit 0` line. There is no `exit 1` anywhere.
- No `Enter-RepoLock` or `repo-lock.ps1`. No `git add|commit|push|checkout|merge|reset|stash|tag|pull`.
- Use bare `python` from PATH, like the other runners.
- Param `[int]$MaxCalls = 0`, passed as `--max-calls` when greater than 0, for a smoke run.

### 11.3 Tests

- `tests/test_option_quote_refresh_task.py:99-109`: seven tasks, `"seven tasks"` in the header.
- New `tests/test_second_opinion_task.py` mirrors that module for `TASK_NAME = "Screener Second Opinion"`:
  - `At` matches `^(?:9|10):\d{2}PM$`;
  - `Days` is exactly Sun-Thu;
  - `NoLogon` and `NoCatchUp` are set, with no `LogonDelay` in the block;
  - `Limit` is 3 hours;
  - the Description contains "Claude quota" and "can never change a score";
  - the script takes no repo lock and has no mutating git command;
  - it has `git status --porcelain` and "dirty";
  - it has `^exit 0\s*$` and no `exit 1`;
  - it logs to `second-opinion-` under `logs` with `function Write-Log`;
  - `data-run.ps1` and `nightly-screener.ps1` never name `refresh-second-opinion` or `second_opinion nightly`;
  - BOM plus ASCII.
- `tests/test_scripts_static.py` covers the new script automatically.

---

## 12. Payload and generator

### 12.1 `view.build_payload(latest_path, table_data, stock_detail, run_timestamp, *, history=(), enabled=None)`

A pure function: no clock read, no network. `history` is the list from `publish.recent_logs` (3.6), newest first; it may be empty.

1. If `enabled` is false (default `settings.PUBLISH_VIEW`), return `placeholder("disabled")`.
2. If there is no file, return `placeholder("missing")`. If it doesn't parse, or `schema != 1`, return `placeholder("error")`. If `status != "complete"`, return `placeholder("incomplete")`.
3. `age_h = (parse(run_timestamp) - parse(latest.finished_at_local)).total_seconds() / 3600`. If `age_h > FRESH_HOURS` (36) or `age_h < -1`, return `placeholder("stale")`.
4. Take tonight's top 25 from `table_data` by `Rank` (from the row, ranks 1-25). For each name, take the entry from `latest.names` or treat it as `not_read_yet`.
5. Compute `places` with `combine` (9.2) from the stored dimensions; never trust a stored `places`. Then compute `second_order` (9.3), the moves and the chips (9.4).
6. Build each `so[t]` (3.7): top 3 points per side by `cited_by_judge` (ties go to `support=="yes"` first, then point order), each with its part tag, support mark and a quote link with a text fragment (13.3); the per-side point counts; dimension rows with their runs and weights; the contested count (status `split` where both runs scored); the stale line (13.3); the results-due line (10.4); flags; news; insider; official records (10.5); gaps (at most 4); pre-mortem (at most 3); and the v5 blocks `shift`, `agree`, `dates`, `watch`, `firm` and `changed` (13.3). Then `so_meta.dist`, `so_meta.since` (from `history[0]`, or null), `so_meta.last_filing` and `so_meta.record` (from `history`).
7. Run the publish checks (13.5). Any field that fails is removed. A card whose summary and every point fail is shown with only its dimension rows and filings.
8. Return the dict.

### 12.2 Generator integration

See section 2. The payload is built inside `try/except Exception`; the except branch logs `WARNING: second opinion payload failed: <type>: <msg>` and uses `placeholder("error")`. `run_screener.py` prints this. The page loads the payload only on demand (13.2), so it never blocks first paint.

### 12.3 First placeholder in the repo

The commit that adds the file to `$OutputChecks`, `$g3Files` and the lists in section 2 must also add a committed `dashboard_second_opinion.js`, written by `python -m second_opinion placeholder`. That command calls `generate_dashboard.write_second_opinion_payload(ROOT/..., view.placeholder("disabled"))`. Then run `python scripts/rebuild_page.py` so `index.html` and `dashboard.html` reference its version. Without it, code-loop gate 3 refuses every session until a data run writes the file.

### 12.4 Health fold

With `SHARD_FOLD` extended, `check_run_health.fold_shards` sets `stock_detail[t]["so"]` for top-25 names. Run `tests/test_health_reads_every_shard.py`; its round trip uses the generator's own split functions, which this feature does not change.

### 12.5 Isolation and tripwire tests (`tests/test_second_opinion_payload.py`)

- `test_main_payloads_identical_with_and_without_latest`: run `generate_dashboard` twice on one fixture run directory, once with `second_opinion_latest` pointing to a fixture `latest.json` and once to a missing path. Every name in `gd.payload_file_names(out_dir)` except `dashboard_second_opinion.js`, plus `signals.json` from `write_signals` in `tmp_path`, is byte-identical, the two runs give the same name list, and the HTML is identical apart from the `?v=` of the second-opinion file.
- `test_payload_file_names_include_the_second_opinion_file` (v6): with the file present, `payload_file_names` lists it once, after the detail shards; with it absent, the list is the v5-era list; the name does not match `dashboard_detail*`.
- `test_signals_identical_with_and_without_latest`: `scripts/write_signals.py`'s function on both payloads gives byte-identical output (in `tmp_path`; never the protected root `signals.json`).
- `test_no_scoring_module_imports_second_opinion`: an AST check that `factor_engine.py`, `calc_trace.py`, `portfolio_constructor.py`, `improvement_engine.py`, `run_context.py` and `scripts/write_signals.py` never import `second_opinion`.
- `test_second_opinion_is_not_an_engine_module`: `"second_opinion.py" not in rehearse_publish.ENGINE_FILES` and `"second_opinion" not in rehearse_publish.engine_modules()`.
- `test_payload_has_only_so_meta_and_so`, `test_placeholder_is_over_200_bytes_and_parses_strictly`, `test_stale_incomplete_missing_error_give_placeholder` (with injected `run_timestamp`), `test_places_are_recomputed_not_read`.
- `test_payload_names_no_provider_or_model` (I5) and `test_every_url_is_on_the_allowed_list` (3.7: SEC Archives with an optional code-built `#:~:text=` fragment, the credit URLs, and `RECORD_URL_PREFIXES` for official-records lines only).
- `test_prior_and_plain_never_reach_the_payload` (I9): a fixture whose `prior` and `plain` blocks hold distinctive values gives a payload in which neither value, nor the words "prior" or "plain judge", appears, and Q, places and order are unchanged when those blocks are deleted.
- `test_payload_fields_are_listed`: every key in `so_meta` and `so[t]` is in `view.PAYLOAD_FIELDS`.
- `test_code_only_fields_refresh_on_carried_reads`: a carried frozen read picks up tonight's flags, news, insider, records and stale state, and keeps its model-written text unchanged.
- `test_both_runners_and_every_list_name_the_fourth_file`: an explicit restatement of the six lists for this file, so a failure names this feature.
- `test_the_data_loop_commits_the_second_opinion_log`: `data/second_opinion_log` is in `$DataArtifacts` and in `Undo-RunArtifacts`, and `data/second_opinion/` is in `.gitignore`.
- `test_daily_log_skips_subset_and_mid_session_runs`.
- v6, section 17: `test_feed_is_private_and_one_way`, `test_follow_list_carries_tickers_and_reasons_only`, `test_followed_reads_are_not_published_or_evaluated`, `test_feed_rank_refresh_never_fails_the_run`, `test_feed_write_leaves_payloads_identical`, `test_screener_bot_paths_never_appear_in_feed_code` (17.7).

---

## 13. The dashboard view

### 13.1 Button and banner

- When enabled, a `<button type="button" id="so-toggle" class="so-toggle" aria-pressed="false">Second opinion</button>` sits right after the Weighting `<select>` (`generate_dashboard.py:3083-3107`), with the same height as the select.
- On press, call `loadSecondOpinion()` (13.2). While it loads, the button reads `Second opinion…` and is disabled. Once loaded, show the view (13.3): hide the ranking table's wrapper (`hidden`, not removed), set the Weighting select to `balanced` and disable it, and write the banner into `#profile-note`: `Reordered by a second opinion. <button class="link-btn" onclick="soOff()">Back to published</button>`.
- `soOff()` restores the table and the select, clears the banner and sets `aria-pressed="false"`.
- If the payload's `so_meta.state === "none"`, show the view with only its message and the header; the toggle still works.

### 13.2 Loader

`loadSecondOpinion()` lives in `_js_second_opinion()`. It copies `loadContext`'s pattern (`generate_dashboard.py:12936`, the `loadContext` pattern): it creates a `<script src="./dashboard_second_opinion.js?v={so_version}">`. `onload` reads `window.SCREENER_SECOND_OPINION`; `onerror` sets a closure flag `SO_FAILED` and shows "The second opinion did not load." with a Retry button. It loads once. Browser tests wait on `window.SCREENER_SECOND_OPINION`. The page reads nothing from this payload at first paint.

### 13.3 The view `#so-view` (desktop at 761 px and wider)

The v5 design comes from `research/view-design.md` (Parts 2-7); `VIEW-MOCKUP.html` shows it with sample data from the six trial reads. **The mockup is a look reference, not code to paste**: its numbers, dates, news lines and the "since", ledger and "changed" blocks are illustrative. Where this section and the mockup differ, this section wins. Five choices are the owner's (OPEN-QUESTIONS.md Q10); this section is written with their defaults.

Top to bottom, inside `<section id="so-view" class="so-view" hidden>`:

1. **Header block** (`p.so-head`; never folded, never sideways). It runs through `advice_terms_in` and stays at most 50 words in every state: "Written by an AI model from SEC filings; it can be wrong. Not investment advice. It read each company's latest 10-K, 10-Q and earnings release, argued both sides and saw no prices or quant scores. Last read: {Mon D, YYYY, h:mm AM/PM} CT." (43 words with the longest date.) When `early` is true, add "Early read: prompts not final." (48). When `reorder_hidden` is true, replace the "It read each company's..." sentence with "Reordering paused after a pre-registered check; cards and flags still show." (39 with Early read). "Tracked since {date}; too early to judge." is not in the header: it is the first line of **Its own record** (item 8), which is never folded. A `Back to published` button sits at the right of the header, outside `p.so-head` (the banner's button, 13.1, does the same).
2. **How this read was made** (`details`, closed), five fixed lines: `Code fetched each company's filings from SEC EDGAR and cut them into sections.` / `One AI pass argued the bull case and another the bear case, each only from quoted filing text.` / `Code checked that every quote appears word for word in the filing; points that failed were dropped.` / `A judge pass scored five parts twice, with the cases in swapped order; where the two passes differ, a third may settle it, and the page says so.` / `The shift is worked out by code from those scores and capped at 5 places. Nothing here changes the published rank.`
3. **Since the last read** (omitted on the first night or when there is no earlier log): `Since the read of {Mon D}: {n} names read again ({T1}, {T2}); {m} names changed place.` plus `; {k} newer filings waiting` when any. From `so_meta.since`.
4. **Count line** (a registered claim): `Of {of}: {higher} higher, {lower} lower, {same} about the same place, {not_read} not read yet.` with `, {flagged} flagged` when any, then the v4 coverage line: `Checked {read} of {of}; {flagged} flagged; {not_read_yet} not read yet; {flags_not_checked} not checked for filing flags; {k} not checked for official records.` Zero parts are left out.
5. **The list** (default, Q10 choice 1): **one table in second-opinion order** with a `Published` column, in place of v4's two aligned columns. Columns: `#` (position), Ticker, Company (from `table_data`), `Published` (`#N`), `Shift` (the 9.4 chip), `Quality`, `Direction`, `Investment` (agreement words, below), `Notes` (at most two markers in this order: `Flagged in filings`, `Newer filing waiting`, `Results due {Mon D}`, `{n} contested`, `News {Mon D}`). Rows are 44 px tall and the whole row is a button (`role="button"`, Enter and Space open the card). A `Published` header button re-sorts the table by published rank inside the view. `Opposite` gets the amber left rule (`--amber`, the caveat colour): a disagreement is a reason to look closer, not good or bad news. No other colour. Under the table: the fixed move note (9.4) and `Quality, Direction and Investment compare the read's part with the related quant category; they measure different things (see a card).`
6. **Flagged in filings** (`div.so-flagged`), only when flagged > 0: each row shows ticker, published rank, the flag text, the filing date and its sec.gov link. The empty state reads: "No restatement, late-filing, going-concern or material-weakness flag found in the filings checked."
7. **Cards** (`div.so-cards`), one `article.so-card` per name in second-opinion order. Evidence first, then the arithmetic, then the doubts:
   - **Header lines.** `{pos}  {TICKER}  {Company}`, the chip, `Published #{pub}`; the sub-line `AI read, {Mon D, YYYY} - filings to {Mon D, YYYY}` (latest filing read) + ` - Early read`; then the results-due line (10.4) and the stale line (`A newer filing ({form}, {date}) came after this read; it is read on the next run.`), each with the amber left rule and never folded. Not-read and failed cards follow `research/view-design.md` Part 6 (`Not read yet. It is read on a coming night.`; `Not read tonight: {reason phrase}. The read from {date} is shown.` or `No earlier read.`).
   - `summary` as `p.so-summary`.
   - **Bull case - {n} points** and **Bear case - {n} points**, side by side, same component, same width, same cap (3) and sort key. Each point: `claim`; the quote in `q.so-quote`; when `support == "partly"`, the muted line `The quote supports this in part.`; the link `{label} ->` (target `_blank`, `rel="noopener"`, title `Opens the filing at this quote where the browser supports it.`); and the part tag (`Recent direction`) in `--text-muted`. With no points: `No point on this side passed the checks.` **Quote links carry a text fragment built by code** from the verified quote: `#:~:text=` + the first 5 words as `textStart` and the last 3 as `textEnd` (a quote of 8 words or fewer uses the whole quote as `textStart`), percent-encoded, `-` as `%2D`. *How often the fragment finds the text on sec.gov inline-XBRL pages is unverified; a browser that misses it still opens the filing.*
   - **The five parts** (`ul.so-dims`): `Business quality`, `Financial strength`, `Risks and red flags`, `Recent direction`, `Capital allocation`. Each row: a dot strip from -2 to +2 (SVG, 5 ticks, neutral colours, no red or green) and the one-line `reason`. Agreed: one filled dot. One apart: the filled dot at the half point plus two 1 px ticks at the two run values, and `The two reads differed by one.` when the reason does not already say so. Settled by a third run: the filled dot at `combined` and `The first two reads differed ({a} and {b}); a third read gave {c}.` Contested (split, both scored): **two hollow rings** at the two run values joined by a dotted line, no filled dot, and `Contested: the two reads gave {a} and {b}.`; one run could not assess: one hollow ring and `Contested: one read gave {a}, the other could not assess.`; still split after a third run: hollow rings at the scored values and `Contested: the three reads gave {a}, {b} and {c}.` (9.1) Cannot assess: empty track and `Could not assess from the filings read.` There is never a total.
   - **Agreement with the quant** (beside each part; default Q10 choice 3: the quant number is printed so the comparison can be checked). Three parts have a related quant category: Business quality ↔ `Quality` (`cat_scores.quality`); Recent direction ↔ `Growth and Revisions` (the mean of `cat_scores.growth` and `cat_scores.revisions`); Capital allocation ↔ `Investment` (`cat_scores.investment`, asset growth only: a high score means slow asset growth). Financial strength shows `No quant counterpart.`; Risks and red flags shows `Not the quant's Risk score, which measures price swings.` Rules (code only): quant lean `high` if ≥ 67, `low` if ≤ 33, else `middle`; read lean `positive` if combined ≥ 0.5, `negative` if ≤ -0.5, else `neutral`, none when split or cannot assess; match `Same` (high/positive, middle/neutral, low/negative), `Opposite` (high/negative, low/positive), `Mixed` otherwise, `No read` when the read has none. Card wording: `{Category} {n} of 100 - Same lean` (or `Opposite lean`, `Mixed lean`, `No read on this part`). A legend line says the categories are only loosely related. Before writing `view.agreement`, check that `stock_detail[t].cat_scores` carries `quality`, `growth`, `revisions` and `investment` on the 0-100 scale (`generate_dashboard.py:1707` sets `detail["cat_scores"]`); if a key differs, use the repo's key and keep the wording.
   - **Why it sits here** (`details`; its summary line is the reason itself, so the shift is explained without opening anything). Summary by case: `the read gave no shift.`; `the read gave no shift; shown {n} place(s) {higher/lower} because {T1}{, T2} moved past it.`; `the read gave {n} place(s) {higher/lower}.`; `the read gave {k} place(s) {higher/lower}; shown {n} {higher/lower} because {T1} moved past it.`; `no shift while {a newer filing waits / a filing flag stands / the reordering is paused}.`; `no shift; only {n} of 5 parts could be scored.` Open, it shows the arithmetic in tabular numerals: per part the weight, the runs, the value used and how it counts (full, half, two-thirds, left out), then `Net lean {Q} (of -2 to +2) x agreement {a} x 2.5 = {product} -> {n} place(s) {higher/lower} (cap 5)`. Every figure is `combine` output copied into `shift`, never recomputed in the browser. "Because" names exactly the names that crossed it.
   - **What would change this read ({n})** (`details`). Up to 3 entries chosen by code: the falsifier of the judge's deciding point for each scored part, ranked by `weight x |combined|`, with at least one bull and one bear entry when both exist. Each shows the part and side (`Recent direction - from the bull case`), the falsifier `text` in quotation marks (so it reads as a stated test, not a fact) and a code-set status: `Not yet tested; next results due {date}{ (estimated)}`; `Not yet tested`; `Can be tested now: newer filing waiting`; after resolution (10.6) `Tested at the {form} filed {date}: the point held.` or `Tested at the {form} filed {date}: the point did not hold.`; a `not_checkable` falsifier shows `Cannot be tested from reported figures.` A falsifier that failed the word or number check is not shown.
   - **Dates** (`details`): oldest first, the read date marked; one wrapping line of dated dots on desktop, a vertical list on phone. Kinds: `{form} filed`, `Earnings release`, `News: {category phrase} (not weighed)`, `This read`, `Newer filing: {form}`, `Results due` (+ ` (estimated)`), `Filing flag: {flag text}`, `Official record: {short kind}`.
   - **How firm this read is: {Firm|Mixed|Thin}** (`details`). First rule that applies: `Thin` when usable parts < 3, or no 10-Q/10-K main section was read, or 2+ parts contested; `Mixed` when 1 part contested, or 2+ parts one apart, or 1+ part could not be assessed, or more than a third of points were dropped by the checks; `Firm` otherwise. Meaning lines: `Thin: too little was scored to lean on.` / `Mixed: parts of this read disagree or are missing.` / `Firm: the two reads matched or nearly matched on every part. It can still be wrong.` Under it: `The two reads agreed on {n} of 5 parts; {m} differed by one; {k} contested; {j} could not be assessed.` and `{kept} of {total} points passed the quote and support checks.` A part settled by a third run counts as differed by one. Thresholds live in `settings.FIRM_RULES`. No colour; `Thin` takes the amber rule.
   - **What it could not check ({n})**: gaps.
   - **What changed since the last read** (`details`), code-written from `previous`: `First read of this name.`; `Same filings as the read of {date}; nothing changed. This read has stood since {first_date} ({n} nights).`; `Read again after {form} filed {date}. Previous read {date}.` then one line per changed part `{Part}: {old} to {new}` (as `+1`, `0`, `Contested`, `Could not assess`), `{n} new point(s); {m} point(s) no longer shown.` and `Shift: {old chip} to {new chip}.`; or `Read again after {form} filed {date}; every part held.`
   - Optional lines when present: news (10.2), insider (10.3), then **Official records** (10.5, at most 3 lines, or `Official records: not set up for this company yet.`).
   - v6, when `so[t].ind` is set (5.4): `What moves this stock: {driver}{, driver} (a researched link from its own 10-K).` or `What moves this stock: no commodity link was found in its own filing.`, followed by a link button `Open the stock sheet's card` that calls `goToModal('section-context')` and scrolls to `#ctx-tie`. The card does not restate the tie numbers; the stock sheet's card owns them. Code-written, word-checked, never folded away from its card.
   - **If this goes wrong**: the pre-mortem, folded, closed.
   - The fixed line, never folded: "A quote shows the text is in the filing. It doesn't prove the point."
8. **Its own record**: `Second-opinion order tracked since {date}; too early to judge.` After the pre-registration: `The test that decides whether this reordering stays was fixed on {prereg date}, before any result. If the reordered list lines up with worse outcomes, the reordering is switched off and this page says so.` The **Past reads** ledger (default Q10 choice 4) appears only after 10 published nights (`record.show_ledger`): one row per night, newest first, at most 10: `Date, Read, Higher, Lower, About the same, Not read`, from the daily logs' `dist`, then `Each night's record is kept in the repository: data/second_opinion_log/{date}.json` as plain text, not a link (default Q10 choice 5; 3.7 allows no repository URL). **No outcome figure** (returns or hit rates) appears until EVALUATION-SPEC.md 6 allows it.
9. **Credit lines**: `News headlines: GDELT Project` linking to `https://www.gdeltproject.org/`, and one line per official-records source used (`Official records: Medicare Coverage Database (CMS); Federal Register; openFDA`), each linking to its home page.

On desktop the `details` folds are closed by default and each summary says what is inside. The header block, the results-due and stale lines and the quote line are never inside a closed `details`.

Not added, on purpose (`research/view-design.md` Part 2): a single summed score or grade; red/green colouring; a "better supported case" badge (it would anchor the reader, and it is a leakage monitor); a slopegraph of published vs second order; outcome figures in the record.

Wording allowed in fixed copy: Second opinion, Published order, Second-opinion order, Published, Shift, Notes, Quality, Direction, Investment, Same, Opposite, Mixed, No read, places higher, places lower, About the same place, Bull case, Bear case, Contested, Flagged in filings, Not checked, Not read yet, Filings read, The five parts, Why it sits here, What would change this read, Not yet tested, Dates, This read, How firm this read is, Firm, Thin, What changed since the last read, What it could not check, Official records, Results due, Early read, Its own record, Past reads, How this read was made. `Shift` and `Direction` (short for `Recent direction`, list header only) are new labels (Q10 choice 2). Never: "Move" as a label (the fixed note's "Moves" stays), ▲, ▼, "recommendation", "rating", "score" summed, "portfolio", "picks", "top", "best", "buy", "sell", a model or provider name. Do not reuse "The case against". There are no tier labels (supports/concerns) and no confidence shading.

### 13.4 Stock sheet section

Add the collapsible `<div class="collapsible collapsed" id="section-second-opinion" hidden>` with header text `Second opinion (AI)`. It goes between `modal-case` and `modal-about` (`generate_dashboard.py:3231`). It is unhidden only for names in tonight's top 25. Opening it (`toggleSection` or `goToModal('section-second-opinion')`) calls `loadSecondOpinion()`, then renders that name's card (the same renderer as 13.3) with the published rank and second-opinion position on one line. Print shows it expanded (existing print rules for `.collapsible`). The header line and the "A quote shows..." line are never folded.

### 13.5 Advice and name checks on what is published

- In `view.build_payload`, every model-written field (summary, claims, falsifiers if shown, reasons, contested notes, gaps, pre-mortem) passes `words.find_banned(text, names_of_top_25)`. A hit removes the field. Quotes are not word-checked, but are published only when `verified`. News, insider, results-due, flag, official-records, receipt, agreement, watch-status, firm and changed lines are code-written and are checked too; a hit there is a bug, so raise in tests and drop in production. A falsifier `text` is model-written and is checked like a claim. Official-records titles are checked before they are placed in a template (10.5).
- Browser tests check rendered text as `advice_terms_in(without_data_names(without_verified_quotes(text, so_quotes(page)), data_names(page)))`. Both masks are required. `test_advice_ban_scope.py` sees `without_data_names` in the argument.
- `tests/test_second_opinion_view.py::test_fixed_copy_carries_no_advice_language` applies the `test_context_layer.py:769-784` method to `gd._js_second_opinion()`: every 12+ character string literal passes `advice_terms_in`, and also passes the ADDITIONS minus exceptions.
- `tests/test_ai_chat_removed.py` must still pass unchanged. Do not name identifiers with `chat`, `portfolio`, `sendMessage`, `extractTickers` or the other symbols at :100-121.

### 13.6 Phone (375 px)

- One list: line 1 is `pos`, ticker, name (ellipsis) and chip; line 2 (13 px, muted) is `Published #N` and at most one note marker (same priority as desktop). The row is 56 px and the whole row is the button. The chip takes the composite's place in this view only (CLAUDE.md ~:669). The published ranking row is unchanged. The agreement words are not in the phone row (no room); they appear in the card.
- The since line and the count line sit above the list, wrapped; the move note sits below it.
- Cards open under their row (several may be open). Bull case first, then Bear case, stacked, same component and structure. Each point shows the claim, the part tag, a `Show quote` button that reveals the quote, and the source link full width; both buttons are at least 44 px tall. The five parts use a full-width strip (`width: 100%` with a fixed `viewBox`) with the quant line under each part. Each fold heading is at least 44 px. The receipt becomes stacked rows (part name, then `weight 0.25 - reads +1 / 0 - used +0.5 (half)`), and Dates become a vertical list, so nothing scrolls sideways.
- The header block, the results-due and stale lines and the "A quote shows..." line never fold and never scroll sideways.
- Height, estimated in `research/view-design.md` 4.2 and to be measured by the browser test and recorded in the log: list of 25 rows about 1,400 px plus about 420 px of header; one open card with folds closed about 1,700 px.
- With the view off, page height at 375 px and at desktop width is unchanged (measure before and after, per CLAUDE.md ~:655; a browser test asserts equality with the toggle off).

### 13.7 Claims (`claims.py`)

| id | Asserts | made_true_by | checked_by |
|---|---|---|---|
| `second_opinion.move_words` | "N places higher/lower" equals published rank minus second-opinion position; "About the same place" means the read gave no move or the move netted to zero; moves never exceed 5 | `second_opinion.combine:second_order` | `tests/test_second_opinion_view.py::test_move_words_match_positions` |
| `second_opinion.coverage_line` | the counts equal the payload's states | `second_opinion.view:build_payload` | `tests/test_second_opinion_view.py::test_coverage_line_counts` |
| `second_opinion.results_due` | shown only when the earnings date is 0-3 days after the run date | `second_opinion.view:results_due_line` | `tests/test_second_opinion_view.py::test_results_due_window` |
| `second_opinion.shift_receipt` | the receipt's Q, a, product and places equal `combine` output; "because" names exactly the names that crossed it | `second_opinion.combine:second_order` | `tests/test_second_opinion_view.py::test_receipt_matches_combine` |
| `second_opinion.agreement_lean` | each agreement word follows the stated thresholds from the printed quant number and the part's combined value | `second_opinion.view:agreement` | `tests/test_second_opinion_view.py::test_agreement_words` |
| `second_opinion.firm_level` | the level follows the stated rules from the shown counts | `second_opinion.view:firm_level` | `tests/test_second_opinion_view.py::test_firm_level_rules` |
| `second_opinion.distribution_line` | the count line's numbers equal the chips | `second_opinion.view:build_payload` | `tests/test_second_opinion_view.py::test_distribution_counts` |
| `second_opinion.watch_status` | each watch status follows only `newer_filing_since_read`, `earn` and the stored falsifier status (10.6) | `second_opinion.view:watch` | `tests/test_second_opinion_view.py::test_watch_status` |

These test modules join the data loop's claims gate through `checked_by`, so they must stay offline and clock-free.

Browser tests to add (375 px and 1440 px, `tests/phone.py` patterns; v6: a test that opens a stock sheet waits on that stock's own detail file with `ensureDetail([t])` / `tests/sheet_warm.detail_loaded(page, tickers)`, never on a single detail file name): no horizontal overflow with every card and fold open; every interactive element in the view at least 44 px tall on phone; bull and bear columns of equal width on desktop and equal structure on phone; page height with the view off equal to the baseline; quote masking before the word check (13.5); the header block, the results-due and stale lines and the quote line never inside a closed `details`; a text-fragment link is present on every shown quote.

### 13.8 Local preview (first week, `preview.py`)

`python -m second_opinion preview` builds `data/second_opinion/preview/index.html` with `gd.generate_html(..., second_opinion_enabled=True, ...)`, using the root payloads' versions. It copies the three root payloads into `preview/` and writes a fresh `dashboard_second_opinion.js` built from `latest.json` with `enabled=True`. Open it in a browser from disk. Nothing in `preview/` is tracked or published.

---

## 14. Failure handling

| Step | Failure | What happens | Where it shows |
|---|---|---|---|
| Preflight | usage marker < 24h | exit 0, no calls | status, task log |
| Preflight | lock held < 4h | exit 0 | task log |
| Preflight | `claude.exe` not found | exit 3, no calls | status `cli_missing`; ATTENTION in data-run log |
| Preflight | top list unreadable | 2 retries, 60 s apart; then exit 1, no `latest.json` change | status |
| SEC | no identity | cache only; names with no cached text fail `no_filing_text` | status, ATTENTION |
| SEC | 403, or 429 after retries | one 600 s pause, one retry, then stop SEC traffic; cache only; `stopped_early="sec_refused"` | status, ATTENTION |
| SEC | 404 or 5xx on one document | that document is missing; code data gap | card gaps |
| Extraction | section missing or pointer | code data gap; pack proceeds if at least one of 10-K Item 1A, 10-K Item 7 or 10-Q Part I Item 2 is present; else `no_filing_text` | card gaps / Not read tonight |
| Extraction | pack over cap | trimmed per 5.2; code data gap | card gaps |
| Facts | parquet missing or no rows | no computed facts source; code data gap | card gaps |
| News | GDELT error or plain-text 200 | one retry, then no news line ("News not checked tonight." in the card) | card |
| Events | HTTP error, timeout, non-JSON 200, empty body, or the 120 s budget | one retry after 30 s, then that source is `not_checked` tonight; nothing raises out of A2 | coverage line, run.json `events` |
| Events | ticker has no `event_entities` entry | no lookup for it | card: "Official records: not set up for this company yet." |
| Prepared remarks (v6) | no matching exhibit, image-only exhibit, or a Q&A heading | no source, or the source cut at the heading; code data gap for image-only | card gaps |
| Industry context (v6) | `industry_links.json` missing, unparsable, or the ticker absent | no block; nothing else changes | none |
| Follow list (v6) | file missing, unparsable or over the cap | missing or unparsable: no followed names tonight, logged; over the cap: the first 20 by the 17.4 order, the rest code-only | status `followed` |
| Investor feed (v6) | any exception while writing `feed.json` or in the 02:00 rank refresh | logged as a WARNING; the previous `feed.json` stays; the night and the data run go on (I3) | status, data-run log |
| Text change | no comparison filing a year earlier, or headings not parsed | text-change fields null or the paragraph fallback (4.6); code data gap | card gaps |
| Falsifier | fails a gate (10.6) | `not_checkable` with the reason; text kept if it passed its checks | watch status "Cannot be tested from reported figures." |
| Falsifier | the resolving filing's facts are not in `facts.parquet` yet | stays `pending` | watch status "Can be tested now: newer filing waiting" |
| Model | timeout | kill tree; one retry; then stage failure | call log, status |
| Model | non-JSON, is_error, abnormal terminal_reason, no structured_output, schema invalid | one retry (with the problem block where it applies); then stage failure | call log |
| Model | advice word | one retry with hints; then drop the field (8.3) | call log `words_hits` |
| Model | observed model outside the alias family (6.3) | one retry; then stage failure; the call is never used | call log `model_family_ok` |
| Model | observed model id differs from `PINNED_MODELS[stage]` (6.3) | one retry; then stage failure; the call is never used and the read is excluded from evaluation | call log `model_pin_ok`; status `model_mismatches`; alert during Test 1 |
| Model | the prior read (F0) fails twice | the read goes on without it; `prior` is null; it is a control, not part of the read | call log, `prior_calls` |
| Model | the third judge run (F7b) fails twice | the pivotal dimensions keep their two-run status (split or one_apart) | call log |
| Model | usage limit | write `logs/.usage-limited`, stop all stages, write `latest.json` and status, exit 5 | ATTENTION |
| Model | auth | stop, exit 3 | ATTENTION ("not signed in") |
| Stage | failed twice | name `failed`; keep the older frozen read with the stale line if one exists | card "Not read tonight" |
| Night | call cap or time budget | stop starting reads; finish the current name; write `latest.json` | status `stopped_early` |
| Night | crash | `finally` writes status (`ok:false`, exit 1); `latest.json` untouched | task log, status |
| 02:00 | `latest.json` missing, incomplete, unparsable or > 36h | placeholder payload; the data run continues | daily log, ATTENTION on weekdays |
| 02:00 | `build_payload` raises | placeholder("error") and a WARNING line; the data run continues | data-run log |
| 02:00 | payload under 200 bytes or bad header | the data run refuses to publish (`$OutputChecks`); the placeholder test makes this impossible by construction | |
| Page | payload fails to load | "The second opinion did not load." with Retry | page |

---

## 15. Settings

### 15.1 `second_opinion/settings.py` (tracked; not an engine file; no `config.yaml` key)

```python
PROMPT_VERSION = "v1-draft"          # "v1" when frozen (milestone 9); any prompt/schema edit bumps it
PUBLISH_VIEW = False                 # True only on the owner's word (OPEN-QUESTIONS.md Q1)
REORDER_HIDDEN = False               # set True only by the pre-registered hide rule (EVALUATION-SPEC.md)
TRACKED_SINCE = None                 # ISO date of the first published night
MODEL_ALIASES = {"news": "haiku", "lens": "haiku", "support": "haiku",
                 "advocate": "sonnet", "plain_judge": "sonnet", "judge": "opus", "prior": "opus"}
                                     # "prior" always equals the judge's alias (a test pins it)
EFFORT = {"news": "low", "lens": "low", "support": "low", "advocate": "medium",
          "plain_judge": "medium", "prior": "medium", "judge": "high"}   # --effort per stage; in the registry
JUDGE_DESIGN = "two_plus_adaptive_third"   # or "four_runs" (Option A); milestone 4 decides (9.6)
def max_calls_per_read() -> int:     # worst case of one full read without retries (7.3 start guard)
    return 13 if JUDGE_DESIGN == "four_runs" else 12
ALLOWED_HELPER_FAMILIES = ()         # milestone 3 fills only if a normal call reports a helper model (6.3)
PINNED_MODELS: dict[str, str] = {}   # stage -> exact model id; the owner fills it from the CLI's reported model
                                     # (model_observed) on the first M3 smoke call per stage; never typed from memory.
                                     # "prior" equals "judge" (a test pins it); in the registry; change = new entry
NORMAL_TERMINAL_REASONS = {None}     # milestone 3 adds the observed success value
CLI_MIN_VERSION = None               # v6: milestone 3 copies the documented minimum for the fallback variables from the env-vars page; below it, refuse (cli_too_old)
CALL_TIMEOUT_S = 600
CONCURRENCY = 2
NIGHT_CALL_CAP_TOTAL = 150           # v6: one cap shared with the paper investor's own job (7.3)
INVESTOR_CALLS_RESERVED = 20         # v6: the investor's cap (INVESTOR-SPEC.md 13); mirrored here only for the budget test
MAX_CALLS_PER_NIGHT = 130            # v6 (was 150): top-25, followed and evaluation-track work; set from the first week's measured usage
TOP25_CALL_BUDGET = 96               # v6 (was 120): full top-30 reads take from here first
FOLLOW_CALL_BUDGET = 24              # v6: followed-name reads (17.4), two reads a night at most
FOLLOW_MAX = 20                      # v6: followed names outside ranks 1-30; held first, then watch, in file order
FOLLOW_FILE = None                   # v6: path to the investor's followed.json, from settings.local.json follow_file; None = no follow list
FEED_CODE_STALE_HOURS = 30           # v6: code fields older than this count as not checked (17.3)
SKEW_ALERT_SHARE = 0.80              # v6 R6 (7.4)
PREPARED_REMARKS_CAP = 15_000        # v6 R5 (4.2 rule 6; the SECTION_CAPS entry repeats it)
PREPARED_REMARKS_PATTERN = r"prepared remarks|CFO commentary|shareholder letter|letter to shareholders|supplemental|transcript"
EVAL_READS_PER_NIGHT = 8
TEST1_FILINGS_PER_NIGHT = 0          # 0 = Test 1 off; milestone 10 sets 30 after pre-registration; own count, runs last
TIME_BUDGET_S = 9600                 # stop starting work after 2h40m (task limit 3h)
TOP_N_READ = 30; TOP_N_SHOWN = 25; REREAD_MIN_DAYS = 7; FRESH_HOURS = 36
WEIGHTS = {"business_quality": .25, "financial_strength": .15, "risk_red_flags": .20,
           "fundamental_momentum": .20, "capital_allocation": .20}
PLACES_SCALE = 2.5; PLACES_CAP = 5; MIN_USABLE_DIMS = 3
PACK_CAP_CHARS = 160_000             # milestone 2 sets from measurement
SECTION_CAPS = {                     # table 5.2; keys are the pack's order keys; None = never trimmed
    "facts": None, "text_change": None, "10-Q Part I Item 2": 40_000,
    "10-K Item 1A added_headings": 2_000, "10-K Item 1A new_changed": 30_000,
    "Release": 25_000, "Prepared remarks": 15_000, "10-K Item 7": 40_000, "10-Q Part II Item 1A": 10_000,
    "10-K Item 9A": 8_000, "10-K Item 3": 8_000, "10-Q Part II Item 1": 8_000,
    "10-K Item 1A unchanged": 20_000, "10-K Item 1": 15_000, "insider": None,
}                                    # milestone 2 sets the numbers from measurement, keeps the keys
SEC_ARCHIVE_MIN_INTERVAL_S = 1.0; SEC_REFUSAL_PAUSE_S = 600
NEWS_DOMAINS = (...); NEWS_COMMON_WORD_TICKERS = (...); NEWS_GAP_S = 6; NEWS_MAX_PER_NAME = 20
INSIDER_WINDOW_DAYS = 90; INSIDER_MIN_VALUE_USD = 25_000
USAGE_MARKER_HOURS = 24; LOCK_STALE_HOURS = 4
SECTOR_PERCENTILES = False           # 4.5; turning on needs a new registry entry
TEXT_CHANGE_HEADING_RATIO = 0.80; TEXT_CHANGE_MIN_HEADINGS = 5; Q_UPDATE_MAX_CHARS = 1_500
COMMENT_TOPIC_WORDS = {"revenue_recognition": "revenue recognition", "non_gaap": "non-GAAP measures",
                       "segments": "segment reporting", "impairment": "impairment",
                       "liquidity": "liquidity or going concern", "other": "other matters"}   # 10.1 flag text
TIMING_SLIP_LAG_DAYS = 10; TIMING_SLIP_SCHEDULE_DAYS = 7; REGULATOR_SCAN_DAYS = 90
FALSIFIER_METRICS = ("revenue_growth_yoy", "operating_margin", "net_income", "operating_cash_flow",
                     "free_cash_flow", "net_debt", "cash", "diluted_shares", "dividends_paid",
                     "accruals_to_assets", "cash_conversion", "not_checkable")   # same list as the schema enum
EVENT_SOURCES = {"cms_coverage": True, "fedreg": True, "openfda": True, "sec_8k_scan": True,
                 "cpsc": False,           # on only after the terms are read (OPEN-QUESTIONS Q11)
                 "catastrophe": False}    # optional insurer line (Q12)
EVENTS_TIME_BUDGET_S = 120; EVENTS_HOST_GAP_S = 1.0; EVENTS_WINDOW_DAYS = 90; EVENTS_MAX_LINES = 3
RECORD_URL_PREFIXES = ("https://www.cms.gov/medicare-coverage-database/",
                       "https://www.federalregister.gov/documents/",
                       "https://www.cpsc.gov/Recalls/")   # openFDA's page prefix is added at milestone 6 once checked
NHC_STORMS_URL = "https://www.nhc.noaa.gov/CurrentStorms.json"   # v6: resolved (10.5); milestone 6 confirms it live
OPENFEMA_CREDIT = ("This product uses the Federal Emergency Management Agency's OpenFEMA API, "
                   "but is not endorsed by FEMA.")          # v6: required wording (10.5); plus endpoint URL with version and access date
FIRM_RULES = {"thin_min_usable": 3, "thin_contested": 2, "mixed_one_apart": 2, "mixed_dropped_share": 1/3}
AGREE_HIGH = 67; AGREE_LOW = 33; READ_LEAN = 0.5
LEDGER_MIN_NIGHTS = 10; LEDGER_ROWS = 10
PRIOR_CORR_ALERT = 0.6; POSITION_EFFECT_ALERT = 0.3; FALSIFIER_NOT_CHECKABLE_ALERT = 0.5
```

The M1 settings test pins `sum(WEIGHTS.values()) == 1`, the five keys, `PLACES_CAP == 5`, `PUBLISH_VIEW`/`REORDER_HIDDEN` types and `MODEL_ALIASES` (including `MODEL_ALIASES["prior"] == MODEL_ALIASES["judge"]`). The checks that need M3's schemas live in M3: one `EFFORT` entry per stage in `test_argv_is_exact`, and `FALSIFIER_METRICS` equal to the schema enum in `test_falsifier_object_shape` (BUILD-ORDER.md M3). `PINNED_MODELS["prior"] == PINNED_MODELS["judge"]` once both are filled is pinned at M4. Changing `WEIGHTS`, `PLACES_SCALE`, `PLACES_CAP`, `MIN_USABLE_DIMS`, `EFFORT`, `JUDGE_DESIGN`, `MODEL_ALIASES`, `PINNED_MODELS`, the ordering scheme (9.7), `SECTOR_PERCENTILES` or any prompt after the pre-registration requires a new registry entry (EVALUATION-SPEC.md).

### 15.2 `data/second_opinion/settings.local.json` (gitignored, optional)

Allowed keys only: `claude_exe`, `max_calls_per_night`, `eval_reads_per_night`, `test1_filings_per_night`, `concurrency`, and in v6 `follow_file` (the full path of the paper investor's `followed.json`, outside the repo; INVESTOR-SPEC.md 3). `max_calls_per_night` may lower the cap, never raise it above 130 (a test). Unknown keys are an error logged once and then ignored. Never put a token or a contact address here; the SEC identity stays in `data/sec/user_agent.txt`.

---

## 16. Records to keep (CLAUDE.md rules 2-3, 8, 9)

- **Milestone 1:**
  - `OWNER_FOCUS.md` entry, dated the day the owner pastes the first prompt (the session's own date, not a date from these documents): the owner's request for a button showing a qualitative and a quantitative ranking for the top 25 ("a really good first step"), and the choices of Dec 16-17, 2026 (no API key, run like the nightly sessions; "bull and bear debate, show it right away").
  - `DECISIONS.md`: the file is made of `##` sections, not a table, so add a new `##` section dated the same day (for example `## The second opinion: a display-only second order (settled <date>)`). It says AI text may appear as a separate, display-only, dated view, never in a score, the published Rank or a trade. It records the conflict and the owner's choice: `plan/dashboard-north-star.md` (the LLM gloss layer "should not be built next") and `research/2026-10-27-tradingagents-ideas.md` ("nothing in this note proposes putting an LLM's opinion into a score, a rank or an order") said an LLM opinion should not set an order; the owner explicitly chose this display-only second order on Dec 16-17, 2026. The 2026-10-27 position that no AI opinion enters a score or a trade still holds. Record why the old chat was removed (`tests/test_ai_chat_removed.py:6-13`) and how this answers it: frozen text per filing vintage, logged inputs and outputs.
  - `plan/second-opinion/`: copy of this folder, made inside the worktree and committed on the branch (never placed in the main checkout).
  - `NIGHTLY_LOG.md`: one entry per working session.
- **Milestone 9:** `plan/dashboard-inventory.md` (the button, view, sheet section and the Official records block).
- **v6 (milestone 12):** a dated paragraph in the second opinion's `DECISIONS.md` section: the investor feed is private and one-way, the follow list is tickers and reasons only, followed reads are never shown or evaluated, and the investor lives outside the repo (I10, I11). An `OWNER_FOCUS.md` line dated the day the owner pastes the M12 prompt: the owner's Dec 29, 2026 request (keep improving the qualitative layer; add a nightly paper investor that meshes both layers).
- **METHODOLOGY_CHANGELOG.md:** not needed. Nothing in the methodology changes. Add one line saying so, so a reader does not look for it.

---

## 17. The investor feed and the follow list (v6, milestone 12)

The paper investor (`INVESTOR-SPEC.md`) is a separate program in its own folder outside this repo. It reads the screener's published outputs and, through this section, the second opinion. This section is the whole contract between the two. Source: `research/qual-update.md` section 3, with `DECISIONS` of the v6 round applied (equal weight, no size tilt from the read).

### 17.1 Principles

1. **One-way, file-based and private** (I10). The job writes `data/second_opinion/investor_feed/feed.json` and `alerts.jsonl` (gitignored, never published, never in a payload). The investor copies them into its own dated snapshot and only reads them. The only thing that flows back is the follow list (17.4).
2. **Nothing about the paper book reaches a prompt.** Positions, sizes, results, decisions and grades never enter a pack, a prompt or a selection reason. Otherwise outcomes would leak into the reads, break the frozen `v1` prompts and the Test 1 pre-registration, and invite outcome-chasing (v5 rejected reflection memory for the same reason).
3. **Model-written fields stay frozen and carry their age.** Code-only fields (flags, records, insider, falsifier status, facts) are refreshed every night, as in v5.
4. **The read is unvalidated until Test 1 reads out**, and the feed says so (`eval_status`). The investor uses it only in the bounded, pre-registered ways of `INVESTOR-SPEC.md` 6.
5. **Held names can drop out of the top 25**, so the job keeps following them (17.4).
6. **Never read by anything that can place an order.** `screener-bot` never reads the feed; no feed code names that repo (a test).

### 17.2 When it is written

- **Evening (`mode: "evening"`).** At the end of every nightly run (stage I), after `latest.json`, from `latest.json`, the frozen vintage files (top 30 and `followed/`), `falsifiers/*.jsonl`, `events/events.jsonl` and the follow list. 0 calls, no network beyond what stages A-B already did.
- **Rank refresh at 02:00 (`mode: "rank_refresh"`).** In step 11.5 of the data run (section 2, its own `try`), `feed.rank_refresh(run_dir, run_day)` re-reads `feed.json`, recomputes the rank fields (`published_rank`, `second_opinion_place`, `shift`) against tonight's published top 25 with the **same** `combine.second_order` function the view uses, sets `quant_source_run` to tonight's `kpis.run_id`/`run_timestamp`, recomputes `results_due_within_days` from tonight's `stock_detail[t].earn`, and rewrites the file atomically. Pure code: no network, no SEC request, no model. It runs whether or not `PUBLISH_VIEW` is true. If it fails, it logs a WARNING and leaves the evening file; the data run goes on (I3). It never runs on subset or mid-session runs.
- So at the investor's 03:30 start the model fields are from the latest read, the code fields are from the evening job about 6-7 hours earlier (the evening job runs Sunday to Thursday, before each Monday-Friday data run), and the rank fields match tonight's `signals.json`.

### 17.3 `feed.json` (schema 1)

```json
{
  "schema": 1,
  "generated_at_utc": "2026-12-30T08:05:11Z",
  "mode": "evening | rank_refresh",
  "second_opinion_run_id": "2026-12-29T2115-3f9a1c",
  "quant_source_run": {"run_id": "f2a81806952d", "run_timestamp": "2026-12-30T01:04:07"},
  "prompt_version": "v1",
  "judge_design": "two_plus_adaptive_third",
  "eval_status": "unvalidated",
  "stopped_early": null,
  "monitors": {"share_q_positive_last20": 0.62, "moved_up": 7, "moved_down": 5,
               "better_supported_bull_share": 0.55, "skew_alert": false, "model_mismatches": 0},
  "names": {
    "XYZ": {
      "followed_as": ["top25"],
      "published_rank": 4, "second_opinion_place": 6, "shift": -2,
      "read": {"state": "read", "vintage": "a1b2c3d4e5f6", "read_at_utc": "2026-12-18T03:41:10Z", "early": true,
               "filings_read": [{"form": "10-Q", "filed": "2026-11-05", "accession": "0000000000-26-000000"}]},
      "q": 0.19, "a": 0.8, "usable_dims": 5,
      "firm": "mixed",
      "dims": {"business_quality": {"status": "agreed", "combined": 1.0, "quant_agreement": "same"},
               "risk_red_flags": {"status": "split", "combined": null, "quant_agreement": "no_read"}},
      "contested_dims": ["risk_red_flags"],
      "thesis_seed": {
        "bull": [{"point_id": "P1", "dim": "financial_strength", "claim": "...", "source_label": "...",
                  "url": "https://www.sec.gov/...", "cited_by_judge": 2, "falsifier_id": "XYZ-a1b2c3d4e5f6-bull-P1"}],
        "bear": [],
        "pre_mortem": ["...", "...", "..."]
      },
      "falsifiers": [{"falsifier_id": "XYZ-a1b2c3d4e5f6-bull-P1", "side": "bull", "dim": "financial_strength",
                      "metric": "operating_margin", "direction": "below", "threshold": "18.0",
                      "by": "next_10Q", "checkable": true, "status": "pending", "status_changed_utc": null,
                      "value": null, "resolved_accession": null}],
      "facts_latest": {"operating_margin": {"value": "19.4", "unit": "percent", "period_end": "2026-09-30",
                                            "accession": "0000000000-26-000000", "filed": "2026-11-05"}},
      "filings_latest": {"10-Q": {"accession": "0000000000-26-000000", "filed": "2026-11-05", "period": "2026-09-30"},
                         "10-K": {"accession": "...", "filed": "2026-02-19", "period": "2025-12-31"}},
      "flags": [{"code": "late_filing", "level": "hard", "filed": "2026-11-15", "first_seen_utc": "..."}],
      "records": [{"source": "cms_coverage", "kind": "coverage_proposal", "first_seen_utc": "...",
                   "in_filings": "no", "url": "https://www.cms.gov/..."}],
      "insider": {"window_days": 90, "open_market_buys": 0, "open_market_sales": 3, "sale_value_usd": 1840000},
      "news": {"date": "2026-12-03", "category": "regulatory_or_legal", "already_in_filings": false},
      "industry": {"drivers": ["crude oil"], "none_found": false},
      "what_changed": {"since_utc": "...", "dims_changed": ["capital_allocation"], "points_added": 1,
                       "points_dropped": 2, "shift_change": -1, "new_flags": [], "new_records": [],
                       "falsifier_changes": []},
      "freshness": {"code_fields_as_of_utc": "...", "model_fields_as_of_utc": "...",
                    "newer_filing_since_read": null, "next_results_date": "2027-01-28",
                    "next_results_estimated": true, "results_due_within_days": null},
      "data_gaps": ["judge: debt maturities by year not in the excerpts"]
    }
  },
  "not_read": {"ABC": "budget_skipped", "DEF": "no_cik"}
}
```

Field rules:
- `eval_status` is `"unvalidated"` until the Test 1 read-out, then `"not_hidden"` or `"test1_failed_hidden"` (the hide rule fired, EVALUATION-SPEC.md 4.6). It is read from `settings.REORDER_HIDDEN` and the registry's read-out record, never typed.
- `followed_as` is any of `"top25"`, `"rank26_30"`, `"held"`, `"watch"`.
- `second_opinion_place` is null for a name outside tonight's top 25; the investor then uses its quant rank (INVESTOR-SPEC.md 6).
- `facts_latest` holds every `FALSIFIER_METRICS` value (except `not_checkable`) that code can compute as of the latest periodic filing, with the same definitions as 10.6, from `facts.parquet`. The investor's `filing_metric` triggers resolve against it. A metric code cannot compute is absent, not null.
- `filings_latest` is the newest original 10-Q and 10-K from the submissions JSON already fetched in stage A.
- `thesis_seed` is **not a new model output**: code picks at most 3 verified points a side by `cited_by_judge`, then dimension weight, then point id, and copies the stored pre-mortem. No "thesis writer" call is added (it would be one more unverified layer of text).
- `falsifier_id` is `{ticker}-{vintage}-{side}-{point_id}`, stable for the life of the vintage. `checkable` is false exactly when the falsifier's `metric` is `not_checkable`; the investor offers only `pending` and `checkable` bull falsifiers on its trigger menu (INVESTOR-SPEC.md 8.3).
- Freshness (applied by the investor, stated here so both sides agree): code fields older than `FEED_CODE_STALE_HOURS` (30) count as not checked; a read with `newer_filing_since_read` set is **stale** (no new buy rests on it; a hold may); a name with no read has `read.state: "not_read_yet"`; `results_due_within_days <= 3` is shown as is.

**Never in the feed:** the prior read, the plain judge, the judge's run order or permutations, any raw model text that failed a gate, prices, and anything about the paper book. **Not word-checked**: the feed is private. If anything from it is ever shown on the site, it goes through the page pipeline and its checks (13.5).

### 17.4 The follow list (`followed.py`)

The investor writes `followed.json` in its own folder; this job reads it from `settings.FOLLOW_FILE` (set through `settings.local.json` `follow_file`, 15.2). Shape:

```json
{"generated_at_utc": "2026-12-30T09:40:00Z", "names": [{"ticker": "XYZ", "reason": "held"}, {"ticker": "QRS", "reason": "watch"}]}
```

- **Read:** tickers and a reason (`held` or `watch`) only. Any other key is ignored and logged once; a value that is not a known ticker in tonight's universe is dropped and logged. Sizes, prices, decisions and results never appear here, and the reader would drop them if they did (`test_follow_list_carries_tickers_and_reasons_only`).
- **Cap:** `FOLLOW_MAX` (20) names outside ranks 1-30. Held names first, then watch names, each in file order. Names over the cap get the code-only refresh and no full read. The file as read, with its sha256, is copied to `investor_feed/followed_seen.json`.
- **Every night, 0 calls:** stage A (submissions, new filings, flags), A2 (official records, where the name has an `event_entities` entry; otherwise the `not set up` state, until the owner's Claude Code session adds an entry), B (insider, facts, falsifier resolution) and the freshness fields.
- **A full read** (`mode="followed"`, the same frozen prompts, so reads stay comparable) only when the last read is at least `REREAD_MIN_DAYS` (7) old **and** either a new 10-Q, 10-K or Item 2.02 8-K vintage has appeared or a hard flag has appeared since the last read, within `FOLLOW_CALL_BUDGET`. A name with no read at all gets its first read under the same budget, held names first.
- **Where followed reads go:** `followed/vintages/...`, the feed, and the falsifier files (with `followed_only: true`). **Not** to `latest.json` `names`, the public payload, the daily log, the ledger, Test 1, Test 2 or the hide rule (I11). They join an evaluation only through a new registry entry, because the follow list is chosen by the investor and is not a random sample.

### 17.5 `alerts.jsonl`

Append-only, one line per event, written by the evening job and never rewritten: `{"seq", "ts_utc", "ticker", "kind", "detail", "ref"}`, where `kind` is one of `hard_flag_new`, `falsifier_broken`, `falsifier_held`, `new_filing`, `read_new`, `record_new`, `left_top30`. `ref` is the accession, falsifier id or event key. The investor keeps its own cursor (the last `seq` it consumed) and reads each alert once (R9).

### 17.6 What the investor does with it

`INVESTOR-SPEC.md` 6 is the binding rule. In short: the quant rank leads; the second-opinion place moves a name at most 5 places (v5's order); a hard flag blocks entry and is a hard-exit trigger; a broken bull falsifier on a held name opens a review; a current read is needed for a new buy once the layer exists; `skew_alert` or a model mismatch makes the investor ignore the qualitative input that night; `eval_status: "test1_failed_hidden"` switches it to quant-only. There is **no size tilt** from `q`, `shift` or `firm` (equal weight; `research/qual-update.md` 3.5 proposed one and the v6 decisions did not adopt it).

### 17.7 Tests (`tests/test_second_opinion_feed.py`, milestone 12)

| Test | Asserts |
|---|---|
| `test_feed_shape` | A FakeClient night gives a `feed.json` that matches 17.3 key for key, including `facts_latest`, `filings_latest` and each falsifier's `checkable` (false exactly when its `metric` is `not_checkable`). |
| `test_feed_has_no_prior_plain_or_order` | Distinctive `prior`, `plain` and `judge_order` values in the fixture appear nowhere in the feed. |
| `test_thesis_seed_is_code_picked` | At most 3 points a side, in the stated sort order; no field is model text that was not already stored. |
| `test_rank_refresh_uses_second_order` | After `rank_refresh`, every `second_opinion_place` equals `combine.second_order` on tonight's fixture top 25; `quant_source_run` equals the fixture's `kpis`. |
| `test_feed_rank_refresh_never_fails_the_run` | A corrupt `feed.json` or a raising `second_order` gives a WARNING line and leaves the run's exit unchanged. |
| `test_feed_write_leaves_payloads_identical` | The main payloads and `signals.json` are byte-identical with the feed step on and off. |
| `test_feed_is_private_and_one_way` | `data/second_opinion/investor_feed/` is under the gitignored folder; no payload, list in section 2 or runner names it; the feed module imports nothing from the investor's folder. |
| `test_follow_list_carries_tickers_and_reasons_only` | Extra keys (`shares`, `weight`, `pnl`) are dropped and logged; unknown tickers dropped; cap and order as 17.4. |
| `test_followed_reads_are_not_published_or_evaluated` | A followed read is absent from `latest.json` `names`, the payload, the daily log and every evaluation queue. |
| `test_followed_read_selection` | New vintage plus 7 days gives a read; a hard flag plus 7 days gives a read; news alone never; over budget waits a night with `newer_filing_since_read` set; held before watch. |
| `test_alerts_append_only_with_seq` | Lines are only appended; `seq` strictly increases; each kind fires on its fixture. |
| `test_screener_bot_paths_never_appear_in_feed_code` | No string naming `screener-bot`, `journal/sim` or a broker host appears in `second_opinion/feed.py` or `followed.py`. |
| `test_paper_book_never_reaches_a_prompt` | With a follow list present, for every name read in both runs, its pack and user texts in the night's call log are byte-identical to the same night run with the follow list's reasons swapped (held for watch and back), and contains no size, price or result from the investor; the follow list changes only which names are refreshed and read. |
