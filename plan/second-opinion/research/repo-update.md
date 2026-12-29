> Background research note for v6 (written 2026-12-29). The spec files in this folder (BUILD-SPEC.md, INVESTOR-SPEC.md, INVESTOR-PROMPTS.md, BROKER-READ-ONLY.md and the others) win wherever they differ from it.

# Repo update for v6: what changed since Build spec v5, and what the paper investor can read

Compared: the Dec 17 clone (`37f1d90`, the commit Build spec v5 was checked against) with today's clone
(`5fc41a7`, 2026-12-29, 198 commits later), read only with `git -C /tmp/v6repo log/diff/show` and plain
file reads. Nothing in either clone or in the v5 folder was changed.

Note on paths: the v5 folder is at `/mnt/project-files/screener-qualitative/v5/` (the `/tmp/v5/v5` path in
the brief does not exist; `/tmp/v5/build` holds the same BUILD/PROMPTS/EVALUATION files). Line numbers
below are at `5fc41a7` unless marked "at 37f1d90".

---

## 0. The short version

- **Nothing for the second opinion or a paper investor was built in the repo.** No `second_opinion/`,
  no new task, no mention in `OWNER_FOCUS.md`, `DECISIONS.md` or `plan/`. v5 is still a plan to build
  from scratch.
- **The one change that breaks v5 as written: the detail payload is now many files.** Since 2026-12-24
  `dashboard_detail.js` became one `dashboard_detail_<NN>.js` per "bucket" (17 files today; the
  one-file `dashboard_detail.js` is swept and is **absent** at HEAD). Every v5 row that names
  `dashboard_detail.js`, says "three payloads", or adds a file to a hand-written payload list needs the
  fix in section 1.2. Most of those hand-written lists are now derived from one function,
  `generate_dashboard.payload_file_names()`, which makes v5's job smaller.
- **New CLAUDE.md rules v5 must follow:** a reader of `$DataArtifacts` uses `scripts/runner_lists.py`
  (2026-12-25); the code loop's push now retries and takes a failed merge back (2026-12-28); a revenue
  concept joins the filed-revenue family only by the rule in `research/2026-12-26-which-concepts-are-revenue.md`
  (2026-12-27).
- **Unchanged and still as v5 assumes:** six scheduled tasks and the test that counts them; the test
  command; `BANNED_TERMS`; `.gitignore`; the context-layer modules other than one new logging step;
  `CONTEXT_FILE`/`DETAIL_FILE` constants; the owner-session marker rules.
- **The repo's own research already answers most of the investor's rule questions**, and the answers
  are sobering: the composite has no measured edge at one month (IC about 0), the top 40 are as likely as
  any stock to have one of next month's worst returns, the bot's rule (buy top 25, sell past 40) lagged
  an equal-weighted universe in every backtest period, the live record is 0.08 standard errors from zero,
  and the evidence favours equal weight, monthly-or-slower review, a hold band, no stop-loss, and
  attention on earnings days (section 4).

---

## 1. What changed since Dec 17 that affects Build spec v5

### 1.1 Commit themes, Dec 17 - Dec 29

Code-session work (no data-run commits listed):

| Dates | Theme | Files | Touches v5? |
|---|---|---|---|
| 12-17 | Methodology text "fewer words" (phase 3 steps 4-5); Portfolio construction / Outputs / Factor exposure / Reproducibility sections folded into "If you run the code" | `run_screener.py` (methodology generator), `SCREENER_OVERVIEW.md` | No |
| 12-18 | Factor Lab experiment 21 (book-to-market) | `factor_lab.py`, `lab_data_sorts_book_to_market.js`, `research/2026-12-18-lab-book-to-market.md` | No |
| 12-18 - 12-21 | Commodity links read company by company from own 10-Ks; "No commodity link was found in its own filing" line | `industry_links.json`, `industry_view.py`, `research/2026-12-13-commodity-ties.md` (sections 17-28), `plan/industry-view.md` | **Yes - overlap, section 1.4** |
| 12-21 | "The form of profitability" research (no weight change) | `research/2026-12-21-the-form-of-profitability.md` | No |
| 12-22 - 12-24 | **Universe expansion phase 1, bucketing steps 1-4: per-bucket detail files** | `generate_dashboard.py`, `run_screener.py`, `scripts/data-run.ps1`, `scripts/nightly-screener.ps1`, `scripts/check_detail_files.py` (new), `scripts/check_run_health.py`, `scripts/check_live_site.py`, `scripts/check_published_claims.py`, `scripts/rehearse_publish.py`, `scripts/rebuild_page.py`, many tests | **Yes - section 1.2** |
| 12-22 | XOM predecessor-registrant revenue proposal refused | `research/2026-12-22-...` | No |
| 12-25 | Retrospective: one comment-aware reader of `$DataArtifacts`; claims gate keeps tracebacks | `scripts/runner_lists.py` (new), `tests/test_runner_lists.py`, `scripts/check_published_claims.py` | **Yes - section 1.3** |
| 12-26 | **Context log records every commodity and industry tie per run** | `context_signals.py` (+34 lines, `_tie_record`) | Yes - section 1.4 |
| 12-26 - 12-27 | Revenue concept rule R1-R3; `RegulatedAndUnregulatedOperatingRevenue` admitted; latest fiscal year is one a 10-K reported (AMZN) | `filed_revenue.py`, `sec_crosscheck.py`, `sec_fundamentals.py`, `pit_record.py`, CLAUDE.md | **Yes for `facts.py` - section 1.3** |
| 12-28 - 12-29 | Both loops stood down all of 12-28 on an unpushed merge; code loop's push now retries 5x and takes the merge back | `scripts/nightly-screener.ps1`, CLAUDE.md, `tests/test_code_push_retry.py` | Background only |

Also: the 06:00 and 13:00 code sessions of 12-28 did not run; the morning brief of 12-29 says the
Claude CLI login on the PC **expires 2026-12-30 20:32** (every scheduled Claude session, including a
future second-opinion job and paper investor, fails until the owner runs `claude.cmd auth login`).

### 1.2 The per-bucket detail files: every v5 row that must change

What exists now (CLAUDE.md "Front-end", lines ~466-480):
- `generate_dashboard.split_detail_files()` writes one `dashboard_detail_<NN>.js` per bucket
  (`window.SCREENER_DETAIL = {"detail": {...}}`), each stock's bucket is `stock_detail[t].db` in first
  paint, and first paint carries `detail_files` = `{bucket: "./dashboard_detail_NN.js?v=<md5[:12]>"}`.
- `write_detail_files()` writes them and **sweeps every `dashboard_detail*.js` the run did not write**
  (`is_detail_file`); `install_detail_files(src, dst)` copies and sweeps at the repo root.
- `detail_file_names(folder)` and `payload_file_names(folder)` (`generate_dashboard.py:16190`) are the
  one definition of "the page's payload files": `["dashboard_data.js", CONTEXT_FILE] + detail shards`.
  `tests/examples.payload_files()` wraps it; CLAUDE.md: "Find the files by pattern or from
  `detail_files`, never by a hand-written name."
- `scripts/check_detail_files.py` (new) checks every file the payload names is present (gate 3 in the
  code loop) and staged (`--index`, in the data loop before commit).

| v5 location | v5 says | Now | Fix |
|---|---|---|---|
| BUILD-SPEC 0, I1; 12.5 `test_main_payloads_identical_with_and_without_latest` (line 1412) | `dashboard_data.js`, `dashboard_context.js`, `dashboard_detail.js` and `signals.json` byte-identical | `dashboard_detail.js` is not written when every stock has a bucket | Compare **every name in `gd.payload_file_names(out_dir)`** plus `signals.json` (from `write_signals` in `tmp_path`); assert the two runs give the same name list too. |
| BUILD-SPEC 2, `generate_dashboard.py:15832-15895` (now `:16072-16143`) | "After the three payloads are written, build the second-opinion payload" | data + context + N shards; the last write is `write_detail_files(output_path.parent, detail_texts)` (`:16141`) | Insert after `write_detail_files(...)`. Version `so_version` still passes to `generate_html` (signature at `:2700` unchanged: `data_version, context_version, detail_version`; add the new kwarg). |
| BUILD-SPEC 2, new | (nothing) | `payload_file_names()` is what `rebuild_page`, `tests/examples.payload_files`, `test_payload_valid_json` read | **Add `SECOND_OPINION_FILE` to `payload_file_names()`** (when present in `folder`), so those three need no hand edit. Name the file so it does **not** match `dashboard_detail*` (the sweep and both runners' `Get-ChildItem -Filter 'dashboard_detail*'` would otherwise take it); `dashboard_second_opinion.js` is fine. |
| BUILD-SPEC 2, `run_screener.py:3437-3439` | "Copy ... exactly like `dashboard_detail.js`" | That copy is now `install_detail_files(ctx.run_dir, ROOT)` (`run_screener.py:3377-3380`) | Copy the second-opinion file with its own `shutil.copy2` next to the context copy (`:3371-3374`). Do not route it through `install_detail_files`. |
| BUILD-SPEC 2, `run_screener.py:3356-3398` step 11.5 | Add the daily-log call after `context_eval` | Same block, now `:3296-3339` (methodology text above it got shorter) | Same change, new lines. |
| BUILD-SPEC 2, `scripts/data-run.ps1:96-99` `Undo-RunArtifacts` | Add `'data/second_opinion_log'` | Now `git clean -fd -- improvement validation data/context_log dashboard_detail_*.js` (`:98`) | Same change; `tests/test_interrupted_session_recovery.py:239-247` unchanged. |
| BUILD-SPEC 2, `data-run.ps1:449-457` `$OutputChecks` | Add the `$soPath` row | The `$detPath` row is gone; detail files are checked in a loop after the static list (`:449-470`) | Add the `$soPath` row inside the static `@(...)` after `$ctxPath`. |
| BUILD-SPEC 2, `data-run.ps1:596-616` `$DataArtifacts` | Add after `'dashboard_detail.js',` | Array is at `:609-633`; `'dashboard_detail_*.js'` follows `'dashboard_detail.js'`, with a comment between | Add `'dashboard_second_opinion.js',` after the glob line. Keep v5's "no `)` in the list" **and add "no apostrophe in any comment in the list"** (section 1.3). The staging loop now also stages a tracked artifact the run removed (`:635-641`). |
| BUILD-SPEC 2, `nightly-screener.ps1:884-891` `$g3Files` | Add the `$soPath` row | `$detPath` gone; static list at `:897-904`, then the detail loop and `check_detail_files.py` | Add the row inside the static list after `$ctxPath`. |
| BUILD-SPEC 2, `check_published_claims.py:101-112` | Add the file | `PUBLISHED_ARTIFACTS` at `:102-116`, now holds `"dashboard_detail_*.js"` too | Same change, new lines. |
| BUILD-SPEC 2, `check_run_health.py:147-154` `SHARD_FOLD` | Add the row | Lines unchanged; `fold_shards` now calls `_shard_texts`/`_fold_one` (`:213-260`) and special-cases `DETAIL_FILE` | Same row; it goes through the plain branch. |
| BUILD-SPEC 2, `rehearse_publish.py:38-39` `PUBLISHED` | Add the file | Unchanged, plus `PUBLISHED_GLOBS` (`:40-42`) and `regenerate()` now installs shards by name (`:290-305`) | Add to `PUBLISHED` **and** to the `regenerate()` loop that reads `("dashboard_data.js", "dashboard_context.js")` (`:293`). |
| BUILD-SPEC 2, `tests/test_rehearse_publish.py:84-89` "six files" (BUILD-ORDER line 429 too) | Six-file set | Assertion at `:88-89` still the five literal names (the one-file detail name kept) | Six names is still right. |
| BUILD-SPEC 2, `check_live_site.py:59-60` `BROWSER_FILES` | Add the file | Now `:60-61`, plus `BROWSER_GLOBS` and `browser_files()` | Same change; `tests/test_live_site_check.py:181-191` reads both sets. |
| BUILD-SPEC 2, `rebuild_page.py:29` `PAYLOADS` | Add the fourth file to `PAYLOADS` | `PAYLOADS` is gone; `_payloads()` reads `gd.payload_file_names(ROOT)` | **Drop that row**; the `payload_file_names` change covers it. Keep the `build()` half (pass `second_opinion_version`). |
| BUILD-SPEC 2, `tests/test_payload_valid_json.py:114` | Add to the parametrize list | Now `payload_files()` | **Drop that row**. |
| BUILD-SPEC 2, `test_health_reads_every_shard.py:200-204/226-234` | Derives names by slicing `$DataArtifacts` | Now uses `runner_lists.data_artifacts()` (`:200-204`), glob branch at `:217-225` | No change needed beyond the `SHARD_FOLD` row. |
| BUILD-SPEC 12 browser tests | "wait for `dashboard_detail.js`" style waits | A page test waits on its stock's own files: `ensureDetail([t])`, `tests/sheet_warm.detail_loaded(page, tickers)` | Any second-opinion browser test that opens a sheet uses those. |
| BUILD-SPEC 13 / OPEN-QUESTIONS line 45, BUILD-SPEC line 1207 | Moving flags into "The case against" would change `dashboard_detail.js` | It would change a bucket file | Wording only. |

Line references in v5 that moved but whose text is the same (find the text): `generate_dashboard.py`
1552->1707, 2540->2700, 2916->3076, 2947->3083-3107, 3071->3231, 5627->5793, 12696->12936 (the
`loadContext` pattern), 15832->16072; `check_live_site.py` 59->60; `check_published_claims.py` 101->102;
`nightly-screener.ps1` 721->737 (the `claude --print` line); `tests/test_published_claims_gate.py`
536->574; `tests/test_rehearse_publish.py` 84->88; `tests/test_detail_payload_split.py` 208->209;
CLAUDE.md :290-296 -> ~:296-304, :429 -> :437, :640-645 -> :655, :654-664 -> :669, :735/:739 (settled
rows `ctx`, `premise->red`) -> :750/:754. Unchanged: `generate_dashboard.py:873-876`, `check_run_health.py:147-154`,
`register-tasks.ps1:13-19`, `rehearse_publish.py:38-39`, `write_brief.py:282-290`, `stock_summary.py:89-95`,
`insider_activity.py:145`, `plan/context-layer.md:400-410`, all of `tests/test_ai_chat_removed.py`,
`tests/test_context_layer.py:699-703/769-784/787-799`, `tests/test_option_quote_refresh_task.py:80-84/99-109`,
`tests/test_payload_parse_gate.py:133-175`, `tests/test_published_claims_gate.py:165-213`, `tests/phone.py:25-27`.
v5's own header already says "if the line has moved, find the same text"; the table above saves that search.

### 1.3 New rules in CLAUDE.md since Dec 17 (diff is 30 lines)

1. **`$DataArtifacts` readers** (CLAUDE.md ~:301-303, `scripts/runner_lists.py`): a new reader of that
   list must use `runner_lists.data_artifacts()`, which strips PowerShell comments and refuses
   non-path entries. Cause: an apostrophe in a comment inside the array cut three derived checks short
   on 12-24. **v5 fix:** BUILD-SPEC 2's `$DataArtifacts` row: no `)` and **no `'` inside any comment in
   the array**; any new v5 test that reads the array imports `runner_lists`, never a regex.
2. **Push retry and take-back** (CLAUDE.md ~:276-281): the code loop retries a push to main 5 times a
   minute apart, then resets local main with `--keep` and pushes the branch. Background for v5 (it
   never pushes). For a paper investor: one more reason it must never run git in the screener checkout.
3. **Filed-revenue family** (CLAUDE.md ~:979-982): "A concept joins the reader's revenue family only by
   rule R1-R3 ... never for named stocks"; `filed_revenue.REVENUE` and `sec_crosscheck.REVENUE` are
   pinned equal and must be a subset of `sec_fundamentals.FACT_CONCEPTS`
   (`tests/test_filed_revenue.py::test_every_reader_of_the_revenue_family_reads_the_same_family`).
   And "the latest fiscal year is one a 10-K reported" (a 10-Q's trailing-twelve-month column is not
   a fiscal year). **v5 fix:** BUILD-SPEC 4.5 `facts.py` must **import** `filed_revenue.REVENUE` (and,
   for fiscal-year revenue, call `filed_revenue.revenue_fields`) rather than list revenue concepts
   itself; any concept `facts.py` needs that is not in `sec_fundamentals.FACT_CONCEPTS` is not in
   `data/sec/pit/facts.parquet` and needs a fetch change v5 does not plan.
4. **Detail files by pattern** (CLAUDE.md ~:466-480), covered in 1.2.
5. **Factor Lab:** "18 and 19 have had theirs" removed (no effect).

Unchanged and still binding as v5 quotes them: ship gate 1 and the test command
`python scripts/run_tests.py tests/ test_screener.py -q` (CLAUDE.md :258, :528); the settled rows `ctx`,
`bot`, `gates`, `premise->red`; `BANNED_TERMS` (`stock_summary.py:89-95`: buy, sell, hold onto,
undervalued, overvalued, cheap, expensive, attractive, unattractive, bargain, recommend,
recommendation, outperform, underperform, should own, worth owning, avoid, opportunity, poised, we
think, we like, compelling, must-own, screaming, no-brainer); `.gitignore` (no diff).

### 1.4 The existing context/qualitative layers and how the second opinion should relate to them

There are **four** existing "beside the score" layers. None reads filing prose with a model, and none
reads news. Settled row `ctx` (CLAUDE.md :750): context is shown beside the score, never in it; logged
every run; joins the score only with a research note and a measured `1m` record at the engine's gate.

| Layer | Code | What it does | Output | Relation to the second opinion |
|---|---|---|---|---|
| Context layer ("Before you decide", Market Backdrop, Track Record) | `context_fetch.py` (options + insider pass after the core fetch), `context_signals.py` (trend, ranges, rate sensitivity, option readings, `write_context_log`, `mid_session_reason`), `insider_activity.py` (SEC Form 4), `market_context.py` (FRED backdrop, commodity series), `track_record.py`, `valuation_history.py`, `context_eval.py` (IC of each signal vs 1-month return) | Numeric, code-only, daily-moving signals | `dashboard_context.js` (`ctx`, `market`, `track`, `ctx_weeks`, `industries`); `data/context_log/YYYY-MM-DD.parquet` (42 columns, 503 rows); `data/context_eval.json`; `data/market_context.json`; `data/track_record.json` | **Stay separate**, as v5 already does: different cadence (filing vintages vs daily), and `plan/context-layer.md:400-410` forbids logging a slower-than-monthly signal in `context_log` until `context_eval` counts by vintage. **Reuse** `data/insider/filings.json` (v5 10.3 already) and `mid_session_reason` (v5 already). |
| `run_context.py` | Not a context layer: it is run reproducibility (`RunContext`, `runs/<run_id>/`, `latest_run_dir`) | - | `runs/<id>/meta.json` and artifacts | Use `run_context.latest_run_dir()` wherever v5 or the investor needs "the latest run" (never folder mtime; OneDrive rewrites mtimes). |
| Industry view / "What moves this stock" (new since Dec 13, heavily extended Dec 18-21) | `industry_view.py`, `industry_links.json` (keys `researched`, `about`, `industries`, `stocks`, `checked`; 113 industries, ~147-152 companies with a researched link, each with its source page and the filing's own words), `context_signals._tie_record` (12-26) | Per stock: `ctx.tie` (signed share of weekly moves explained by oil/gas/gold/copper, market removed, only where a researched link names the commodity), `ctx.io`/`ix` (industry ties), "No commodity link was found in its own filing" for companies whose 10-K was read | `dashboard_context.js` `ctx.tie`, `industries`; context-log columns `_ctx_tie_oil`, `_ctx_tie_gas`, `_ctx_tie_gold`, `_ctx_tie_copper` (+ `_n`), `_ctx_tie_own`, `_ctx_tie_other_ind`, `_ctx_tie_other`, `_ctx_tie_linked` | **The real overlap.** It is hand-researched filing reading, the same raw material as the second opinion's "business quality" and the PROMPTS.md energy/commodity sector note. **Extend, do not duplicate:** feed each name's `industry_links.json` entry (commodity, role `sells`/cost, the filing sentence, source) into the pack as a fixed, code-supplied context block, and have the view link to the existing card rather than restate it. Keep the advocates from re-deriving commodity exposure. Do not write into `industry_links.json` (sessions edit it by rule 4 of `plan/industry-view.md`: a source a reader can open, single-out test). |
| "The case against" block | `drilldown.case_against` claim, `tests/test_case_against.py` (2026-10-27) | Collects the page's existing negatives for a stock (weakest categories, flags, insider net selling, below 200-day, earnings in window, targets below price, inputs off the filing) | In the page | v5 already says do not reuse the label; keep the bear case visibly different from this block. |
| Filing cross-check | `sec_crosscheck.py`, `stock_detail[t].xchk` (`ni`, `ocf`, `ta`, `eq` gaps vs filings), `kpis.revenue_source` (`left_out` names stocks whose revenue was left empty, e.g. APA, rank 1 today) | Code-only | first paint; morning brief "Top 25, worth a look" | **Reuse** as code facts in the pack (v5 4.5 computes its own; it should read these first so the two never disagree). |

Measured reason the overlap matters (`research/2026-12-14-commodity-exposure-in-a-sector-relative-score.md`
section 5): revenue-side commodity sellers are 6.4% of the universe but 6 of the top 10 and 8 of the
top 25; inside Energy the composite correlates +0.74 with the oil tie. A second opinion and an investor
that ignore this will both be reading a commodity bet as company quality.

### 1.5 Scheduled tasks and the test that counts them (unchanged)

`scripts/register-tasks.ps1` (no diff) creates **six** tasks: Screener Data Run 02:00 Mon-Fri (3 h
limit, PT3M logon); Screener Data Retry 18:00 Mon-Fri (`-Retry`, no logon, no catch-up); Nightly
Screener Improvement 06:00 Mon-Fri (4 h, PT20M logon); Screener Option Quotes 20:00 Mon-Fri (30 min,
no logon); Screener Midday Session 13:00 daily (4 h); Screener Weekend Session 06:00 Sat-Sun (4 h).
`tests/test_option_quote_refresh_task.py:99-109` asserts `len(names) == 6` and `"six tasks"` in the
header; `:80-84` pins the logon-delay pair `["PT3M", "PT20M"]`. v5 section 11 (seven tasks, 21:15
Sun-Thu) is still correct. If a paper investor were registered here too it would be eight; section 3
recommends it is not.

Other new things v5's checklist does not mention: `scripts/check_detail_files.py`; `tests/examples.payload_files`;
`logs/published-claims/` (failed claims-gate transcripts, gitignored); `improvement/price_cache/` now
holds 208 tracked parquet files. Options context is currently empty (brief 12-29: "options usable 0/498,
498 quotes-closed"), so nothing new should lean on it.

---

## 2. What a paper investor could read each night

### 2.1 Published (tracked in the public repo; everything tracked is public)

| File | Updated | Fields that matter | Notes |
|---|---|---|---|
| `signals.json` | Data run only, after every gate (Mon-Fri ~02:00-02:30; or the 18:00 retry) | `schema`, `run_date`, `run_timestamp`, `run_id`, `git_sha`, `methodology_version`, `raw_sha256`, `universe_size`, `stocks_scored`, `gates{...}`, `all_gates_ran`, `top_n` (40), `top[]` = `{rank, ticker, composite, sector, value_trap, growth_trap, price, price_date}` | **The only ranking the repo calls tradable** (settled row `bot`). Never written by a code session. Read-only. |
| `dashboard_data.js` (`window.SCREENER_DATA`) | Every publish (data run, and a code session that runs the screener) | `kpis` (`run_timestamp`, `run_id`, `methodology_version`, `revenue_source.left_out`, `value_traps`, `growth_traps`); `table_data[]` (all ~498: `Ticker, Company, Sector, Composite, Rank`, the eight `*_score`, `Value_Trap_Flag/Severity`, `Growth_Trap_Flag/Severity`); `stock_detail[t]` (`price`, `price_date`, `pt_mean/high/low`, `num_analysts`, `cat_scores`, `contrib` (points per category), `cov` {n, of}, `metric_count/total`, `flags` (trap severities, `beneish_flag`, `channel_stuffing`, `stale_data`, `stmt_age_days`, ...), `xchk`, `earn` {`d`, `est`}, `lq` (last quarter, for stocks reporting within `lq_days` = 14), `vol` (raw annual volatility), `pio`, `eps_mismatch`, `asof` statement dates, `peers`, `db` (bucket), `hsum` (holdings sentences: `change`, `change_driver`, `input_churn`, `flags`, `confidence`, `earnings`)); `cadence` {`review`: quarterly, `turnover_every_run` 133.8, `turnover_monthly` 30.0, `turnover_ceiling` 50.0}; `history` (`dates`, `series`, `movers`, `turnover`, `delta`, ...); `weights`; `sector_stats` | Prefer `signals.json` when the two disagree; check `kpis.run_id == signals.run_id`. |
| `dashboard_context.js` (`window.SCREENER_CONTEXT`) | Each publish | `ctx[t]`: `px`, `pd`, `s50`, `s200`, `s200p`, `hi`, `lo`, `hid`, `r1m`, `r3m`, `r5`, `rb`, `rn`, `vr`, `ins` (90-day insider buys/sells, planned sales, holder-only), `vh` (valuation vs own 5 years), `tie`, `io`, `rr2`, `vf`, `os` (options status), `wk` (weekly closes); `market` (FRED readings, `commodities`, `sector_rate`); `track`; `industries` | Display-only signals; none has a measured edge yet (`context_eval`: 2 of 8 effective observations). |
| `dashboard_detail_<NN>.js` (17 today) | Each publish | `detail[t]`: `industry` (provider's), `about`, `financials`, `inp`, `eq4`, `roe5`, `pct`, `raw` (every metric's raw value), `summary` | Find by `detail_files` or `payload_file_names`, never by name. |
| `data/context_log/YYYY-MM-DD.parquet` | Each full run (51 files) | `_ctx_last_close`, `_ctx_last_date`, SMAs, 52-week range, returns, insider, valuation-history pct, `_ctx_tie_*` | Closes are adjusted as of each log's own day; do not compute returns across two logs (`research/2026-12-01-context-record-returns.md`). |
| `data/track_record.json` | Each full run | `total` {top 0.0897, q1, q5, RSP 0.0836, SPY 0.0832} since 2026-02-20; `excess.t` 0.08; `beat_rsp` 5 of 9; `turnover.mean` 0.32, `break_even_cost` 0.00108; `periods[]` | Model record; the page says too short to judge. |
| `data/context_eval.json`, `data/market_context.json` | Each full run | Signal ICs (none meets the gate); backdrop readings | Reporting only. |
| `improvement/snapshots/<date>_<run_id>.parquet` (102) | Each comparable run | Every stock's `Rank`, `Composite`, category scores, every `*_pct`, `in_portfolio`, `price_at_scoring`, `run_started_at`, `portfolio_turnover_pct` | Rank history for hold-band and churn checks. |
| `improvement/performance_history.csv`, `live_ic_history.csv`, `dispersion_history.csv` | Each run | Forward 1w/1m/3m returns per stock per run; live IC per category | Live IC at 1m: 6 of 8 effective observations (brief). |
| `improvement/price_cache/prices_<from>_<to>.parquet` (208) | Each run | Wide adjusted closes (`auto_adjust=True`) for short windows | Windows only; not a full history. |
| `factor_output.xlsx`, `SCREENER_OVERVIEW.md`, `MORNING_BRIEF.md`, `NIGHTLY_LOG.md` | Each run / session | Workbook incl. ModelPortfolio sheet; methodology; brief | **The brief and log are public: the investor must write nothing into them.** |

### 2.2 Local only (gitignored or outside the repo; never published)

| Path | What | Notes |
|---|---|---|
| `runs/<run_id>/` (pick with `run_context.latest_run_dir()`) | `meta.json`, `00_raw_fetch.parquet`, `00_filed_revenue.parquet`, `01_raw_metrics` .. `05_final_scored.parquet`, `06_factor_correlation`, `07_weight_sensitivity`, **`08_model_portfolio.parquet`** (top 25 equal weight, sector cap 8, $10M ADV filter, trap exclusions; `config.yaml` `portfolio:`), the run's own payload copies | Pruned after about four weeks; `%LOCALAPPDATA%\ScreenerArchive` keeps each published raw fetch. |
| `data/track/prices.parquet` | **Dividend- and split-adjusted daily closes for every stock ranked since 2026-02-20 plus RSP and SPY, downloaded whole on every full run** (`track_record.load_prices`, `build_from_disk`) | Best source for paper fills and marks: one consistent total-return basis per night. Because adjusted history is restated, keep the ledger in shares/units and recompute value from tonight's panel; never splice stored marks across nights. |
| `data/sec/` (`user_agent.txt`, `pit/facts.parquet`), `data/insider/filings.json`, `data/options/quotes.json`, `data/valhist/`, `data/market/`, `cache/` | SEC facts, Form 4 cache (180 days), option quotes, FRED caches | Read-only for the investor. |
| `logs/` | `.datarun-last-success` (date of the last published data run), `.owner-session`, `.usage-limited`, `datarun-*.log`, `nightly-*.log` | Readiness and stand-down markers (section 3). |
| `data/second_opinion/latest.json` (when v5 is built) | Per-name scores, places, flags, falsifiers, `source_run` | Private; richer than the published `dashboard_second_opinion.js`. |

### 2.3 Modules: what they are, and whether the investor should call them

- `portfolio_constructor.py`: builds the Excel ModelPortfolio (`construct_portfolio`, `compute_portfolio_stats`); `factor_engine` imports at top, so importing it pulls the engine. **Read `runs/<id>/08_model_portfolio.parquet` instead of importing.**
- `portfolio_risk.py`: pure helpers, reporting only: `compute_turnover`, `estimate_turnover_cost(turnover, cost_bps=10)`, `compute_covariance_risk` (Ledoit-Wolf shrunk covariance). Safe to copy the arithmetic; importing it is harmless but couples the investor to the repo's code.
- `factor_exposure.py`: standalone FF5 + UMD regression (`fetch_ff_factors`, `run_factor_regression`); needs `pandas-datareader`, `statsmodels` and the network. Monthly at most.
- `track_record.py`: `entry_day`, `run_basket`, `max_drawdown`, `one_way_turnover`, `break_even_cost`, `coin_toss_chance`, `excess_record`. Its entry rule is the one to copy: **a decision dated d enters at the close of the first trading day on or after d; a decision made after that close enters at the next close.**
- `market_context.py`: `load()` reads `data/market_context.json`; macro is not a score candidate, structurally (`research/2026-10-17-macro-backdrop.md` section 7).
- `v2_experiments.simulate_bot`: a backtest of the bot's rule; research only.

### 2.4 The existing trading bot, and keeping the new agent apart from it

- It is **not in this repo**: `screener-bot`, a separate private repo (CLAUDE.md :500-512, settled row `bot`). CLAUDE.md describes it as trading a simulated/paper account from `signals.json`, checking `run_id`, `run_timestamp` and the top 40 by (rank, ticker) before a rebalance (`signals.check_tradable`); its rule v1.1: target 25, sell when rank > 40, max 6 per sector, 2% cash, 5 bps a side, 25% drawdown halt, weekly; journal files `journal/sim/positions.json`, `journal/closes.csv`, `swaps.csv`. I could not read that repo, so I cannot say what account or API it uses.
- No order-placing code exists in this repo (searched for order, broker and trading-API symbols: none outside research text).
- To stay separate: the investor never imports, calls, reads the configuration or credentials of, or writes into `screener-bot`; it reads only published screener outputs; it adds no field to `signals.json` and never writes `signals.json` (a second writer "reopens the hole", settled row `bot`); `tests/test_bot_payload_contract.py` and `write_signals.py` stay untouched.

---

## 3. How a new nightly job is added here, and where private outputs must live

### 3.1 The pattern the existing tasks follow

- **Definitions in version control**: `scripts/register-tasks.ps1` `$Specs` (Name, Script, Arguments, At, Days, LogonDelay or NoLogon/NoCatchUp, Limit, Description); InteractiveToken; `-MultipleInstances IgnoreNew`; idempotent re-register. The docstring must name every task (test above).
- **Read-only side job (Option Quotes, and v5's second opinion)**: `$ErrorActionPreference = 'Continue'`; log `logs/<name>-<yyyy-MM-dd_HHmmss>.log` with `function Write-Log`; `Set-Location`; bare `python` from PATH; **no repo lock, no mutating git command, writes only gitignored paths, ends `exit 0`**, warns if `git status --porcelain` is dirty; no logon trigger and no catch-up.
- **Static checks** on every `scripts/*.ps1` (`tests/test_scripts_static.py`): cmdlets only from `KNOWN`, ASCII, UTF-8 with BOM, balanced braces; never `Move-Item`, `Rename-Item`, `Start-Process`, `Stop-Process`, `Wait-Process` (v5 START-HERE).
- **Stand-downs**: `logs/.owner-session` under 8 hours old stops every code session and the 18:00 retry (not the 02:00 run); `logs/.usage-limited` (written on a 429/usage-limit error) stops the extra sessions for 24 h so the 06:00 session keeps first call on the quota; a missing `claude` on PATH, an expired CLI login, or an untrusted folder in `%USERPROFILE%\.claude.json` each stop a Claude session (`nightly-screener.ps1` :292-331, :405-520, :765-775).
- **Claude call shape**: `$Prompt | claude --print --permission-mode acceptEdits --output-format json` (`nightly-screener.ps1:737`), resumed with `--resume <id> --max-turns N`. The repo's `.claude/settings.json` allows `Bash(git *)` (push included, only force-push denied), `WebFetch`, `Write`, so **any `claude` run started inside the screener checkout can commit and push**.
- **Git behaviour that bites a private file inside the repo**: the 02:00 run `git stash push -u` a dirty tree (`data-run.ps1:265`), and the code loop does the same at 06:00 (`nightly-screener.ps1:532`); `Undo-RunArtifacts` `git clean -fd` on named folders; code sessions switch the checkout to `nightly/<date>` branches. Ignored files survive all of these; untracked unignored files are swept into a stash.
- **Readiness**: `logs/.datarun-last-success` holds the date of the last published data run; `signals.json.run_date` is today's date only after a gated publish. A data run normally takes 21-27 minutes (brief 12-29: 21 min), but its limit is 3 h (worst case done 05:00), and the 18:00 retry can publish the same day.

### 3.2 Recommended for the paper investor

- **Keep it out of the screener repo, like `screener-bot`.** A separate private folder (and, if wanted, its own private git repo that is never the public one), outside OneDrive or at least outside the repo, e.g. a `PaperInvestor` folder under `%LOCALAPPDATA%` (the repo already uses `%LOCALAPPDATA%\ScreenerArchive` for the same reason). Its decision log, ledger, inputs snapshot and prompts live there. Reasons: every tracked file in the repo is public; `MORNING_BRIEF.md`/`NIGHTLY_LOG.md` are public; the stash/clean/branch switching above; nightly code sessions would otherwise "improve" it; and the repo's Claude permissions allow pushes. If the owner insists on in-repo, the minimum is a `.gitignore` line added in its own first commit (as v5 does for `data/second_opinion/`) and a script under `scripts/` that obeys 3.1.
- **Its own Claude permissions**: run `claude --print` from the investor folder with a `.claude/settings.json` there that allows Read (screener repo via `--add-dir`) and Write/Edit only inside the investor folder, and denies `Bash(git *)`, `WebFetch`, `WebSearch` and any Edit/Write under the screener path. Folder trust must be granted once by the owner in an interactive `claude` session in that folder (a script cannot set it, `nightly-screener.ps1:490-500`).
- **Schedule**: register it with its own small script in its own folder (so the screener's task-count test stays at 6, or 7 with the second opinion). Mon-Fri about 03:30, no logon trigger, no catch-up, a time limit well under 2 h. Run only when `logs/.datarun-last-success` equals today **and** `signals.json.run_date` is today **and** `signals.json.run_id == dashboard_data.js kpis.run_id == latest_run_dir meta`; otherwise write "no fresh gated run, no decisions" and exit 0. Stand down when `logs/.usage-limited` is under 24 h old; write its own usage-limit marker in its own folder. First step each night: copy the inputs it will read (with their sha256) into a dated input folder, so a 06:00 branch switch cannot change what it read.
- **Fills and marks**: decision dated the run's date; the paper fill is the adjusted close of the first trading day on or after it (from `data/track/prices.parquet` read the following night), per `track_record.entry_day`; marks and benchmark (RSP, SPY) from the same panel the same night.
- **Quota**: it shares the owner's plan with the 21:15 second opinion (if built) and the 06:00 session; a 03:30 run sits in the same five-hour window as the 06:00 session, so keep it to a few calls and let the 06:00 session keep priority.
- **Off switch**: `scripts/stop-everything.ps1` only disables the Data Run and the 06:00 session; the investor needs its own.

---

## 4. The repo's own findings on construction, turnover, holding period, sizing and backtests

All numbers are the repo's; CLAUDE.md rule 5 says nothing from the backtest is decision-grade before
2027-02-11.

1. **No measured edge; the answer is "a teaching tool"** (`research/2026-11-19-what-the-ranking-is-for.md`,
   decided 2026-11-21). 176 months 2012-2026 from point-in-time filings: pooled 1-month rank IC -0.001
   (interval about -0.018 to +0.015); positive control seen (t 5.6). A (top 40 avoid next month's
   bottom decile): **fails** in both eras (9.79% and 9.78%, upper bounds 10.6-10.7%). B (6- and 12-month
   IC): **undecidable** (detectable IC 0.057/0.065; 6m -0.007, 12m +0.004). "No measured edge is not
   measured no edge." Caveats: survivors only, no Revisions or forward EPS growth.
2. **The research engine's 29 alternatives** (`research/experiments/RESULTS.md`): baseline held-out IC
   +0.003, top tenth vs universe -0.02% a month; no weighting distinguishable at the multiple-testing bar.
   `research/2026-10-20-backtest-overfitting.md`: picking the best backtest is most likely picking luck;
   more backtests on the same years add candidates, not evidence.
3. **The bot's rule, backtested** (registry `bot-rule-v1.1`, `research/2026-10-22-stop-loss-on-the-bots-rule.md`):
   top 25, sell past rank 40, 6 per sector, 2% cash, 5 bps, monthly. Excess vs the average scored stock
   -0.148%/month (t -1.09) 2012-19, -0.701% (t -2.64) 2020-mid-2023, -0.220% (t -0.55) held out;
   turnover 1.35-1.74 a year; max drawdown -14.6%, -20.6%, -7.5%. "The bot's own rule lagged an
   equal-weighted S&P 500 in every period tested."
4. **Stop-loss** (same note): one pre-registered 10% stop; it **worsened** drawdown in 2 of 3 periods
   (held-out -7.52% -> -14.13%), raised turnover 1.4-1.8x, helped in 82 of 176 months; registered never
   to be swept to another level. Kaminski & Lo (2014) is the standard reference that stops usually lower
   a diversified long-only book's return.
5. **Sell discipline and hold bands** (`research/2026-09-14-sell-discipline-and-hold-bands.md`):
   institutional sells lose about 80 bp/year against random sells while buys add 100+ bp
   (Akepanidtaworn et al. 2023), worst for concentrated fundamental books; **earnings-day sells beat
   other sells by 150+ bp/year**; do not sort a review queue by size of move, show every holding;
   no reference to purchase price (Odean 1998, disposition effect). A strict top-25 exit wastes a third
   to a half of its trades (back inside at the next review); a band is warranted but its width is not
   determinable until 8 disjoint windows at the review cadence (about 2027-04; pre-registered rule:
   narrowest band with wasted-trade rate under half the strict rule's and monthly one-way turnover
   under 50%). ~90% of one-month rank movement is Risk, Revisions, Momentum (price-fed); Quality moved
   materially for 1 stock in 500 in a month, so "a rank-triggered sell rule is substantially a
   price-triggered sell rule"; a move with 2+ metrics lost or gained (`hsum` `input_churn`) is partly a
   measurement change; `change_driver` says which category moved.
6. **Turnover and cadence** (same note 8.2; `config.yaml` `portfolio.review_cadence: 'quarterly'`;
   first-paint `cadence`): strict top 25 acted on every run = 133.8% monthly one-way turnover
   (85 reviews to 2026-12-29), monthly review = 30.0% (4 disjoint pairs); Novy-Marx & Velikov (2016):
   few anomalies survive costs above ~50% monthly. Live track record: mean one-way turnover 32% per
   monthly rebalance, **break-even cost 0.108% per dollar traded** (down from 1.48% in October), lead over
   RSP t 0.08.
7. **Sizing** (`research/2026-09-21-position-sizing-and-how-much.md`; `config.yaml` `weighting: 'equal'`
   since 2026-09-23): equal weight; no score-proportional, inverse-volatility default, Kelly or
   optimisation (DeMiguel, Garlappi & Uppal 2009; Chopra & Ziemba 1993); equal weight's gain is the
   rebalancing (Plyakha, Uppal & Vilkov); 25 names is below the diversification literature (Statman 30-40,
   Domian et al. 63+ for shortfall risk); compare volatility with raw `vol`, never the sector-relative
   percentile (ordered backwards 23.9% of cross-sector pairs). External caps as anchors: 5% (UCITS),
   25/5/50 (RIC), 4.8%/24% (S&P Select Sector). `max_position_pct` 5, `max_sector_concentration` 8,
   `min_avg_dollar_volume` $10M.
8. **Track record** (`research/2026-10-19-track-record.md`, `data/track_record.json`): cannot separate
   skill from luck (t 0.08 after 214 days; 480 years to reach two at this pace); never evidence for a
   methodology change (rule 4).
9. **Commodity concentration** (`research/2026-12-14-...`, section 1.4 above): the top 10 is 60%
   commodity sellers; within Energy the composite tracks the oil tie (+0.74). The repo chose "disclose,
   do not neutralise" for the page; an investor's own sector/commodity caps are the place to act on it.
10. **Context signals** (`data/context_eval.json`): 13+ signals logged since 2026-10-08, at most 2 of 8
    effective observations; none meets the gate. Trend/insider/options readings are not evidence yet.
11. **Decision scoring** (`research/2026-10-27-tradingagents-ideas.md`): score every decision and every
    swap (bought minus sold, 5/21/63 sessions, net of cost) separately from the portfolio, entered at the
    first close after the decision; "REVIEW, not a silent default" for unreadable output; "three states
    for a book: positions, flat, unknown"; LLM debates have no usable evidence as a signal and belong in
    written briefs a human reads, never in a score or an order.

What this means for the investor's rules, in one line each: equal weight; review monthly or on an
earnings date, not nightly; a hold band on exits, width not fitted; no price stop; triggers keyed on
why the score moved (category, input churn, flags, filing cross-check, second-opinion falsifiers),
not on size of move or gain/loss from cost; sector and commodity caps; grade every decision at fixed
horizons against RSP and the equal-weighted universe with the same "too early to judge" gates the repo
uses; and claim no edge.

---

## 5. What I could not verify

- The contents of the `screener-bot` repo (account type, APIs, current holdings): not in the clone.
- `runs/`, `data/track/prices.parquet`, `data/sec/`, `logs/` on the PC: gitignored, not in the clone;
  described from the code that writes them.
- Whether GitHub Pages serves every tracked file: inferred from the repo being public (anything tracked
  is readable on GitHub either way).
