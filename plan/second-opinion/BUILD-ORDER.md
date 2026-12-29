# BUILD-ORDER: two tracks. The second opinion (M1-M12, M11 optional) and the paper investor (I1-I10, I10 optional)

Work in this order within each track. Each milestone ends with its checks passing and a short report to the owner, and **stop there** until the owner says to go on, unless they have said to continue through several. The second-opinion track (M) runs in a worktree of the screener repo; run its commands from the root of that worktree. The investor track (I) runs in its own folder outside the repo (`INVESTOR-SPEC.md` 3) and is at the end of this file.

**The two tracks are independent.** The investor track can start before, during or after the M track. It runs on quant-only inputs while the second opinion is not built, logging "no read" (`INVESTOR-SPEC.md` 6.2), and picks up the qualitative feed once M12 lands. Neither track writes into the other's folder.

**v6 layout.** The v5 milestones keep their numbers. v6 adds to M2 (prepared remarks, the industry context block, the revenue family import, the screener's own cross-check), M3 (more child-environment strips, the refusal-fallback switch, the init-event check), M5 (the skew monitor), M6 (resolved terms and file names), M8 (the per-bucket detail-file fixes), M9 (the rubric-anchor audit) and M10 (the knowledge-boundary probe and the gate report), and one new milestone, **M12: the investor feed and the follow list**, which can be built any time after M8. `WHATS-NEW-V6.md` says why. Nothing in the repo is built yet (`research/repo-update.md` section 0), so every milestone is built fresh from these files.

**v5 layout (still true).** M1's tests are unchanged and stay valid; an M1 built from v4 needs the small code delta named at the start of M2. v5 work is added to M2-M5 (text change, new facts and flags, the CLI hardening, the new schemas, the prior read, rubric order, the third judge run and the judge-design choice, falsifiers). M6 is new: official records. v4's M6-M9 become M7-M10. M11 is optional and is built only if the owner asks (OPEN-QUESTIONS.md Q13). `WHATS-NEW-V5.md` says why each change was made.

| Milestone | Content |
|---|---|
| M1 | Records, folder rules and the offline core (unchanged from v4) |
| M2 | Live SEC fetch, cache, flags, facts, insider, **text change**; v6: **prepared remarks**, **industry context**, revenue family from `filed_revenue`; measure sizes |
| M3 | Model client (**hardened**; v6: more env strips, refusal fallback off, init-event check), prompts and schemas (**v5**, v6 speaker and slot), rubric order; two live calls |
| M4 | Full read (**prior**, **third run**), six trial names live, position bias, **steadiness and the judge design** |
| M5 | News, the nightly orchestrator, **falsifier resolution**; v6: **skew monitor**, call budgets 130/96/24 |
| M6 | **Official records** (`events/`); v6: terms and file names resolved |
| M7 | The scheduled task (v4 M6) |
| M8 | The payload, the generator and every list that names it (v4 M7); v6: **per-bucket detail files** (`payload_file_names`) |
| M9 | The view on desktop and phone (v4 M8); v6: **rubric-anchor audit** and the industry card link; freeze `v1`; ask Q1 and Q10 |
| M10 | Pre-registration, Test 1 and the evaluation track (v4 M9), with `Q_code`, the fundamentals test, plain x3, the up/down split and the placebo; v6: **knowledge-boundary probe**, **gate report**, pipeline choices |
| M11 | **Optional**: opportunistic and routine insiders (`insider_cmp.py`), forward track only |
| M12 | **New in v6: the investor feed and the follow list** (`feed.py`, `followed.py`, the 02:00 rank refresh); after M8 |
| I1-I10 | **New in v6: the paper investor**, in its own folder (end of this file); I10 (read-only broker connection) is optional |

**Everything the pre-registration names lands before it.** The registry (M10, step 1) fixes the reads and the analyses. Each item below is built and tested by the milestone named, and M10's first step checks the list before the registry is committed:

| Item | Built in |
|---|---|
| Text change and the comparison filing (pack contents and controls) | M2 |
| v6: prepared-remarks exhibits (pack contents, all modes) and the industry context block (top25 packs) | M2 |
| v6: the child-environment strips, the refusal-fallback switch, the version check and the `fallbackModel` record | M3 |
| v6: the [INDUSTRY CONTEXT] paragraph, the `{{INDUSTRY_CONTEXT}}` slot and the `prepared_remarks` speaker in the prompt files | M3 (files), frozen at M9 |
| v6: rubric-anchor audit record and the audited rubric (PROMPTS.md 7.1) | M9, before the freeze |
| v6: skew monitor on the monitors list | M5 |
| v6: knowledge-boundary probe per pinned model, the Test 1 window start, the pipeline choices and the first gate report | M10, before the registry commit |
| Structured falsifier schema, `headline_metrics`, rubric split and ordering, `--effort` per stage | M3 |
| Name-only prior read, third judge run, judge design chosen and recorded | M4 |
| `PINNED_MODELS` filled for every stage from the observed model ids, and the `model_mismatch` check | M3 (haiku stages, check), M4 (sonnet and opus stages) |
| Falsifier gates and resolution | M4 (gates), M5 (resolution) |
| Prompt freeze `v1` | M9 |
| `Q_code`, fundamentals index, plain x3 arm, up/down split, placebo, `variants_count` 14 | M10, before the registry commit |

## How to work (every milestone)

**Where.** Build in a git worktree, so the nightly loops' checkout stays clean and on `main`. Create it first, before anything else is written anywhere:

```
git worktree add .claude/worktrees/second-opinion -b second-opinion
```

`.claude/worktrees/` is gitignored. Then copy the spec folder (the `.md` files the owner saved to a local folder outside the repo; its path is in the first prompt) into the **worktree** as `plan/second-opinion/`, and commit it there in milestone 1. Never copy it, or anything else, into the main checkout: an untracked file there trips CLAUDE.md gate 4 for the scheduled sessions, and `scripts/data-run.ps1` (about line 265) sweeps untracked files with `git stash push -u` before the 02:00 run. `git status --porcelain` in the main checkout must stay empty apart from the gitignored `logs/` marker. Set `SO_SHARED_ROOT` to the main checkout for any live command that needs the shared caches (`data/sec/`, `data/insider/`, `data/universe_history/`, the root `dashboard_data.js`). Tests never need it.

**Owner session.** Create `<main checkout>/logs/.owner-session` (any content) at the start of each working session and delete it at the end. It goes in the main checkout's `logs/` (gitignored), not the worktree's, because `scripts/nightly-screener.ps1` and `scripts/data-run.ps1` look for it under their own repo path. The rule is the last paragraph of CLAUDE.md "The two loops": while the marker exists and is under 8 hours old, every scheduled code session stands down before any git command (so does the 18:00 data retry); the 02:00 data run does not. Rewrite it in a session that runs past 8 hours.

**Test baseline.** CLAUDE.md gate 1 is "no new failures vs the baseline you took at session start". At the start of each working session, before any change, run the full suite and record the counts and any failing test names in that session's `NIGHTLY_LOG.md` entry. "Full suite passes" in every acceptance list below means: no failure that is not in that baseline.

**Test commands.**
- Full suite, as the loops run it: `python scripts/run_tests.py tests/ test_screener.py -q`
- Targeted, while working: `python -m pytest tests/test_second_opinion_*.py -q`
- Browser tests (milestone 9): `python -m pytest tests/test_second_opinion_browser.py -q`. Follow the repo's existing browser-test setup; check `tests/phone.py` and how current browser tests are skipped when no browser is installed.

**Commits.** Commit on the `second-opinion` branch, one commit per logical step, each with no new failures against the baseline. Never merge to `main` and never `git push` unless the owner says so in words. Never commit anything under `data/second_opinion/`.

**Live calls.** Live `claude -p` calls use the owner's Claude quota. Make them only in the milestone steps that name them, and report how many were made. The planned live calls are: M3 two calls (the smoke call and, v6, the init-event check); M4 about 102-104; M5 at most 40 (the dry run makes none); M6 none; M7 the first scheduled night; M10 the knowledge-boundary probe (about 50 calls per pinned model, v6), the memorization check (a few calls for each model alias) and then Test 1 at the nightly pace; M12 none (followed reads then run inside the nightly budget).

---

## M1: Records, folder rules and the offline core (no network, no model)

**Goal.** The package exists. Filing text can be cleaned, sectioned, packed and quote-checked from fixture files made by hand. Nothing calls SEC or a model.

**v5 note.** M1 tests are unchanged and stay valid, because they build their own `SourceIn`s. A fresh M1 makes `pack.assemble` know the two new source kinds (`text_change` and `10-K Item 1A added_headings`, BUILD-SPEC.md 5.2) from the start. If M1 was already built from v4, the first M2 step adds the two kinds to `pack.ORDER`, `SPEAKER`, `SECTION_NAME` and `label()` (a kind with no space must not be split), to `settings.SECTION_CAPS`, and `computed_from_filing_text` to `models.SPEAKERS`; M2's `test_pack_labels_new_kinds` covers it. `extract.html_to_text` and `EXTRACTOR_VERSION` are not changed by any later milestone (text change re-parses the HTML itself, BUILD-SPEC.md 4.6).

**v6 note.** A fresh M1 also knows the v6 kind `Prepared remarks` (order 4.5, speaker `prepared_remarks`) in `pack.ORDER`, `SPEAKER`, `SECTION_NAME`, `label()`, `settings.SECTION_CAPS` and `models.SPEAKERS`, and `pack.assemble` takes `industry_lines=()` and renders the `<industry_context>` block of BUILD-SPEC.md 5.4 (never trimmed, never an `S` source, counted in the cap). Two M1 tests cover it: `test_second_opinion_pack.py::test_prepared_remarks_kind_sorts_at_4_5` and `::test_industry_block_rendered_and_counted_in_cap`.

**Before any file.** Create the worktree (`git worktree add .claude/worktrees/second-opinion -b second-opinion`) and work only inside it. Create the owner-session marker in the main checkout's `logs/`. Take the test baseline (How to work). Copy the spec folder from the path in the owner's prompt into the worktree as `plan/second-opinion/`. Nothing else is written to the main checkout.

**Files.**
- `.gitignore`: add `data/second_opinion/`. This is the first commit.
- `second_opinion/__init__.py`, `settings.py`, `paths.py`, `atomic.py`, `words.py`, `extract.py`, `pack.py`, `quotes.py`, `numbers.py`, `models.py`, `__main__.py` (the `extract` command only).
- `pack.py` in M1 is the pure layer only (BUILD-SPEC.md section 5): `assemble(ticker, company, sector, built, sources, *, flags=(), registrants=(), pack_cap=None, section_caps=None) -> Pack`, `SourceIn`, `trim`, `item1a_sources`, `material_accessions` and `vintage`. `build(ticker, as_of, mode)` exists and raises `NotImplementedError` until M2.
- `tests/fixtures/second_opinion/`. Write these by hand:
  - (a) a small inline-XBRL 10-K HTML with a table of contents and Items 1, 1A, 3, 7 and 9A. It also has an `ix:header`/`ix:hidden` block, a `display:none` div, a table whose cells look like XBRL junk ("Companyof New York Inc.Member"), page numbers, curly quotes, `&amp;`, NBSP and an em dash;
  - (b) a 10-Q HTML with Part I Item 2 and Part II Items 1 and 1A;
  - (c) an EX-99.1 release;
  - (d) a prior-year 10-K Item 1A for change marking;
  - (e) an index-headers file with two registrants.
- `tests/conftest.py`: the autouse fixture for `second_opinion.paths.LATEST` (BUILD-SPEC.md section 2).
- Records:
  - `OWNER_FOCUS.md` entry, dated the day the owner pastes the first prompt;
  - `DECISIONS.md` section (a new `##` section; the file has sections, not rows);
  - `plan/second-opinion/` (the copy of the spec folder, committed on the branch);
  - a `NIGHTLY_LOG.md` entry (BUILD-SPEC.md section 16).

**Tests.**

| Test | Asserts |
|---|---|
| `tests/test_second_opinion_gitignore.py::test_second_opinion_folder_is_ignored` | `.gitignore` has the `data/second_opinion/` line. |
| `test_second_opinion_extract.py::test_hidden_xbrl_and_scripts_are_dropped` | No text from `ix:header`, `ix:hidden`, `display:none`, script or style survives. |
| `::test_tables_become_gap_markers` | No table cell text survives; one `[[GAP]]` line per table; `tables_dropped` count. |
| `::test_entities_and_spaces_are_cleaned` | `&amp;` gives `&`; NBSP gives a space; page-number and "Table of Contents" lines are gone with no gap. |
| `::test_sections_take_the_body_not_the_table_of_contents` | Each 10-K item slice is the longest match and over 2,000 chars; TOC lines are not chosen. |
| `::test_short_or_pointer_sections_are_marked` | A 300-char Item 7 that says "incorporated by reference" gives `mdna_not_in_primary_doc` (the check runs before the 2,000-char floor); a short Item 7 that is not a pointer gives `missing` with the exact data gap; the fixture 10-Q's Part II Item 1A (under 2,000 chars, refers to the Annual Report on Form 10-K) gives `pointer`. A cross-reference such as "see Item 7" inside a paragraph does not end a section (patterns are anchored at line start). |
| `::test_item1a_change_marking` | New, changed and same paragraphs (blank-line blocks) are classified at the 0.60 and 0.90 cut-offs, using `SequenceMatcher(None, a, b, autojunk=False)`; an edited fixture paragraph scores as `changed`, not `new`. |
| `test_second_opinion_quotes.py` | Every case in BUILD-SPEC.md 8.1 "Required tests", one test each (bare `"us-gaap:Revenues"` fails as `too_short`, `"Companyof New York Inc.Member"` as `xbrl_rendering`). Also, the stored quote is the original span (through the index map), and fullwidth `＜`/`＞` in pack text still verify. |
| `test_second_opinion_numbers.py` | Years, Q labels and small integers are ignored; units are scaled; `$3.2 billion` matches `3,200.0 million` and `3,200.0 million USD` matches `$3.2 billion` (a scaled number with no currency matches usd); 0.5% tolerance; percent vs `percent`; a percentage never matches a count or a dollar amount; a number found only in another source fails. |
| `test_second_opinion_words.py` | Every BASE term hits; every ADDITION hits; "average selling prices", "selling, general and administrative", "credit rating", "valuation allowance" and "loan portfolio" do not hit; "sell" (BASE) still hits inside "sell the division" and beside an excused "selling price"; `without_data_names` masking applies first; for every BASE term and every ADDITION, each word `find_banned` returns has a non-empty `hint_for(word)` (BUILD-SPEC.md 8.3 gives the full `RETRY_HINTS`). |
| `test_second_opinion_pack.py` | Tests call `pack.assemble` with hand-made `SourceIn`s (no network). Source ids are `S01..` in the order of BUILD-SPEC.md 5.2, with 10-K Item 3 before 10-Q Part II Item 1; `<`/`>` in text become fullwidth and verify after NFKC; trimming keeps whole paragraphs, about 70% of the room before the one gap and the rest after, and the result is never over the cap; the pack cap counts the full text with markup and is met by dropping from the bottom; combined-filer attribute and `<registrants>` appear only with two registrants; with no prior-year marks the whole Item 1A goes to order 9; vintage changes when a material accession changes and not when a Form 4 or 7.01 8-K arrives; `pack.build` raises `NotImplementedError`. |
| `test_second_opinion_atomic.py` | `write_json_atomic` leaves no `.tmp` and is never seen half-written (write, then replace, under a reader loop). |
| `test_second_opinion_settings.py` | Weights sum to 1 over the five dimensions; `PLACES_CAP == 5`; `PUBLISH_VIEW is False`; `REORDER_HIDDEN is False`. |

**Acceptance.**
- Full suite passes.
- `python -m second_opinion extract --fixture tests/fixtures/second_opinion/tenk` prints each section's size and status. The fixture folders each hold one `primary.htm` (`tenk/`, `tenq/`, `release/`, `prior_tenk/`); the form is read from the cover, or pass `--form`.
- `git status --porcelain` in the main checkout prints nothing (the owner-session marker is under the gitignored `logs/`).

**Show the owner.**
- The test baseline and the run after the work (no new failures).
- The extract output for the fixture.
- The quote-test table (strict passes, loose-only cases, refusals).
- The records entries.

---

## M2: Live SEC fetch, cache, flags, facts, insider, text change; measure sizes

**Goal.** Real filings for the top 30 come in through code, are cached by accession, and are measured. The pack cap and section caps are set from those measurements. v5: each scored filing gets its text-change record against the same filing a year earlier, the computed facts gain the earnings-quality lines, and the v5 flags fire.

**Files.**
- `edgar.py`, `facts.py`, `flags.py`, `insider.py`, `text_change.py` (new, BUILD-SPEC.md 4.6).
- `edgar.py` v5: the comparison filing (BUILD-SPEC.md 4.2 rule 5) and the flag texts of rule 4 (NT, UPLOAD, 8-K 5.02, 7.01 and 8.01).
- `facts.py` v5: operating margin, net debt, total assets, accruals to assets and cash conversion (BUILD-SPEC.md 4.5). `SECTOR_PERCENTILES` stays False.
- `flags.py` v5: `late_filing` reason class, `officer_change` narrowed to CEO, CFO and CAO, comment-letter topics, `timing_slip`, `regulator_event` (BUILD-SPEC.md 10.1).
- `insider.py` v5: drop rows with `plan=True` (Rule 10b5-1), counted as `dropped_plan`, separately from `dropped_small` (BUILD-SPEC.md 10.3).
- Extend `pack.py`: implement `pack.build(ticker, as_of, mode)` (BUILD-SPEC.md section 5), which selects documents through `edgar.py`, extracts sections, adds the facts, text-change and insider sources and the code flags, and calls the M1 `assemble` unchanged.
- v6: `edgar.py` prepared-remarks exhibits (BUILD-SPEC.md 4.2 rule 6) with the Q&A cut; `industry.py` (5.4); `facts.py` imports `filed_revenue.REVENUE` and calls `filed_revenue.revenue_fields` for fiscal-year revenue (4.5), never listing revenue concepts itself, and reads `kpis.revenue_source.left_out` and `stock_detail[t].xchk` from the run's `dashboard_data.js`.
- `__main__.py` (`fetch`).
- v6 fixtures: an Item 2.02 8-K headers page with an EX-99.2 described as "CFO Commentary" and an image-only EX-99.3; a prepared-remarks text with a "Question-and-Answer Session" heading; a small `industry_links.json` with one two-link company, one `checked` company with no link and one absent company.
- Fixtures: a submissions JSON (parallel arrays, with 8-Ks carrying items `2.02,9.01`, `4.02`, `5.02`, `7.01`, `8.01`, and NT 10-Q, CORRESP, UPLOAD and 10-K/A rows, and a same-quarter 10-Q a year earlier); a Form 4 rows sample from the insider cache shape, with one `plan=True` row; a small `facts.parquet` written in the test; a 10-K pair with bold risk-factor headings (one added, one removed, one reworded); a 10-Q Part II Item 1A that says "no material changes"; the DXCM March 2025 8-K text ("received a warning letter").

**Tests.**

| Test | Asserts |
|---|---|
| `test_second_opinion_edgar.py::test_picks_latest_original_10k_10q_and_202_release` | Selection rules in BUILD-SPEC.md 4.2, including the as-of cut and ignoring `/A` for text. |
| `::test_ex991_found_from_index_headers` | TYPE/FILENAME parse. |
| `::test_combined_filer_from_registrants` | Two CIKs set the flag. |
| `::test_archive_requests_are_paced` | With a fake clock and fake session, `www.sec.gov` requests are at least 1.0 s apart. |
| `::test_403_pauses_once_then_stops_sec_traffic` | One pause, one retry, then every later fetch is cache-only and `stopped_early == "sec_refused"`; never a loop. |
| `::test_no_identity_means_no_request` | `user_agent()` returning None makes zero HTTP calls. |
| `::test_cache_by_accession_is_reused` | A second fetch of a cached accession makes no request. |
| `::test_comparison_filing_is_same_quarter_a_year_earlier` | 4.2 rule 5: same `fp`, about a year earlier by `reportDate`, original form only; none found gives a data gap. |
| `test_second_opinion_flags.py` | Each rule in BUILD-SPEC.md 10.1 fires on its fixture, does not fire outside its lookback, and each negation suppresses it; a missing Item 9A gives `not_checked`. |
| `test_second_opinion_flags_v5.py` | Every case listed at the end of BUILD-SPEC.md 10.1 (NT reason class, director-only 5.02, CFO "effective immediately", ASC 606 letter, cybersecurity-only letter, `timing_slip` and its tolerance, `est=True`, the DXCM warning-letter fixture and its negation), and which flags enter the pack; `test_comment_topics_have_no_underscore` (every topic tag renders as words from `settings.COMMENT_TOPIC_WORDS`). |
| `test_second_opinion_facts.py` | Quarterly derivation from YTD; as-of filter uses `filed`; a missing concept gives no line plus a data gap; the prose format is exact; the v5 lines (operating margin, net debt, accruals to assets, cash conversion) match hand-computed fixture values and pass the number check. |
| `test_second_opinion_insider.py` | 0.97-share purchase dropped; a $10,000 sale dropped; a 10% holder dropped; counts and dollar totals; `test_insider_line_drops_plan_rows` (a `plan=True` row is dropped and counted in `dropped_plan`; `dropped_small` counts only the size rule). |
| `test_second_opinion_pack.py::test_pack_labels_new_kinds` | `text_change` and `10-K Item 1A added_headings` get the order key, `section=` value, label and speaker in BUILD-SPEC.md 5.2; `label()` raises nothing on a kind with no space; `computed_from_filing_text` is in `models.SPEAKERS`. |
| v6: `test_second_opinion_edgar.py::test_prepared_remarks_exhibit_found_and_qa_cut` | The CFO-commentary exhibit becomes a `Prepared remarks` source cut at the Q&A heading; the image-only exhibit gives the data gap; nothing matches without the pattern. |
| v6: `test_second_opinion_industry.py` | Every test in BUILD-SPEC.md 5.4. |
| v6: `test_second_opinion_facts.py::test_revenue_family_is_imported` | `facts.REVENUE is filed_revenue.REVENUE` (identity, not a copy); a fiscal-year revenue line goes through `filed_revenue.revenue_fields`. |
| v6: `::test_left_out_revenue_writes_no_revenue_line` | A ticker in `kpis.revenue_source.left_out` gets no revenue or operating-margin line and the code data gap with the screener's reason. |
| v6: `::test_xchk_gap_line` | An `xchk` gap of 0.12 on `ni` gives the fact line and `xchk_note`; gaps under 0.01 give nothing. |
| `test_second_opinion_text_change.py` | `test_similarity_identical_and_disjoint` (1.0 and 0); `test_rf_diff_one_added_one_removed`; `test_reworded_heading_is_not_added` (ratio at least 0.80); `test_few_headings_fall_back_to_paragraph_marks` (and the data gap); `test_q_update_cases` ("no material changes" gives False, a 6,000-character section True, empty None); `test_tables_do_not_change_similarity`; `test_fact_line_passes_word_and_number_checks`; `test_extractor_version_unchanged`. |

**Live step** (SEC only, no model). Run `python -m second_opinion fetch --tickers <tonight's top 30> --measure` with `SO_SHARED_ROOT` set. This expects about 30-90 Archive requests at one per second, plus about 30-60 more the first time for the comparison filings (cached after). Then:
- Read `measurements/section-sizes-<date>.json`. It should give the median and p90 characters per section kind, the total pack size before trimming, the count of missing sections, and the names with `mdna_not_in_primary_doc`.
- Set `PACK_CAP_CHARS` and `SECTION_CAPS` in `settings.py`. Pick the largest cap where p90 packs fit under about 45k tokens (about 4 characters per token); comment the measurement date next to the values. Keep the `SECTION_CAPS` keys, including the two v5 kinds.
- Print each name's text-change fact line and the share of 10-Ks where heading parsing fell back to paragraph marks.
- v6: print how many of the top 30's latest Item 2.02 8-Ks carry a matching prepared-remarks exhibit with readable text (this share was **not measured** in research; `research/qual-update.md` 1.4), and each name's industry context lines (or none).

**Acceptance.**
- Full suite passes.
- The live fetch completes with no 403. If one occurs, stop and report.
- Every top-30 name has at least one of 10-K Item 1A, 10-K Item 7 or 10-Q Part I Item 2, or is listed with the reason.

**Show the owner.**
- The size table and the caps chosen.
- Names with missing sections and why (for example a bank whose MD&A is in an exhibit).
- The flags found across the top 30, including the v5 flags.
- The text-change lines for the top 30, and the heading-fallback share.
- The request count and time taken.

---

## M3: The model client, prompts and schemas; one live call

**Goal.** One `claude -p` call works end to end with the exact flags and environment, and every failure path is tested without the real CLI. v5: the hardened client (BUILD-SPEC.md 6), the v5 prompts and schemas (structured falsifier, `headline_metrics`, the rubric split, the prior read), and the seeded rubric order.

**Files.**
- `llm.py`, `prompting.py`, `prompts/*.txt` and `schemas/*.json` (verbatim from PROMPTS.md, including `rubric_head.txt`, the five `rubric_<dim>.txt` blocks, `prior_system.txt`, `prior_user.txt` and `prior.json`).
- `ordering.py` (BUILD-SPEC.md 9.7; pure).
- `models.py` limits (PROMPTS.md 10.7, including the falsifier consistency rule and `headline_metrics`).
- `tests/fixtures/second_opinion/fake_claude.py`, with the `echo_env` and `wrong_model` modes.

**Tests.**

| Test | Asserts |
|---|---|
| `test_second_opinion_schemas.py::test_only_allowed_keywords` | Walks every schema file. |
| `::test_required_equals_properties` | |
| `::test_enums_match_models` | |
| `::test_every_prompt_file_exists_and_is_ascii` | |
| `::test_no_template_uses_format_braces` | Only `{{NAME}}` slots. |
| `::test_falsifier_object_shape` | The advocate schema's `falsifier` has `metric` (enum equal to `settings.FALSIFIER_METRICS`), `direction`, `threshold` (pattern), `by` and `text`. |
| `::test_schema_properties_follow_order` | Re-serialising the judge schema with a given order puts `properties` in that order and leaves `required` unchanged. |
| `test_second_opinion_prompting.py::test_render_rubric_follows_order` | PROMPTS.md 7. |
| `test_second_opinion_ordering.py::test_order_is_seeded` | Same inputs give the same `dims` and `anchors`; different `run` values give different orders over a fixture set. |
| `test_second_opinion_llm.py::test_argv_is_exact` | Flags in BUILD-SPEC.md 6.2, in that order, including `--strict-mcp-config` and `--effort` with `settings.EFFORT[stage]` (and `EFFORT` has exactly one entry per stage); no `--bare`; no `--resume`; never `--fallback-model`. |
| `::test_env_drops_api_key_and_sets_no_claude_md` | Uses `fake_claude.py echo_env`: `ANTHROPIC_API_KEY`, `ANTHROPIC_AUTH_TOKEN`, `CLAUDE_CODE_MAX_RETRIES` and every `CLAUDE_CODE_RETRY_WATCHDOG*` are absent in the child. |
| v6: `::test_env_drops_effort_and_alias_redirects` | With `CLAUDE_CODE_EFFORT_LEVEL` and the three `ANTHROPIC_DEFAULT_*_MODEL` variables set in the parent, none reaches the child. |
| v6: `::test_child_env_disables_refusal_fallback_and_artifacts` | `CLAUDE_CODE_DISABLE_REFUSAL_FALLBACK=1` and `CLAUDE_CODE_DISABLE_ARTIFACT=1` are set in the child. |
| v6: `::test_init_event_must_list_no_tools_or_servers` | `fake_claude.py init_event` with an empty list passes; with any tool or MCP server listed the check fails with `init_not_empty` and the call is not used. |
| v6: `::test_cli_version_below_minimum_stops` | A version line below the minimum copied into `settings.CLI_MIN_VERSION` makes the client refuse to start (`cli_too_old`). |
| `::test_wrong_model_family_fails` | `fake_claude.py wrong_model` gives `model_family_mismatch`; the result is never used. |
| `::test_child_env_disables_model_fallback` | Uses `fake_claude.py echo_env`: `CLAUDE_CODE_DISABLE_MODEL_ACCESS_FALLBACK=1` is set in the child; the other strips above still hold. |
| `::test_model_mismatch_same_family_is_failure` | With `PINNED_MODELS` patched to a fixture id for the stage, a `modelUsage` whose main key is another id of the same family under the same alias gives `model_mismatch` (one retry, then stage failure; never used, excluded from evaluation); an allowed helper key beside the pinned id passes. |
| `::test_version_line_and_cost_by_model_logged` | The run log holds `cli.version_line`, `effort` and per-call `cost_usd_by_model`. |
| `::test_workdir_is_empty_temp_outside_repo` | |
| `::test_input_goes_on_stdin_utf8` | A curly quote and an em dash round-trip. |
| `::test_input_over_10mb_is_refused_before_call` | |
| `::test_no_login_is_a_failure_even_with_subtype_success` | |
| `::test_usage_limit_writes_marker_and_raises` | The marker goes in a tmp `logs/`. |
| `::test_auth_text_raises_auth_problem` | |
| `::test_timeout_kills_the_tree` | `fake_claude.py sleep`, `CALL_TIMEOUT_S` patched to 2; the child pid is gone afterwards. |
| `::test_non_json_and_missing_structured_output_fail` | |
| `::test_one_turn_is_not_a_failure` | |
| `::test_cmd_shim_is_refused` | |
| `::test_call_log_never_contains_environment` | |
| `test_second_opinion_validation.py` | Each limit in PROMPTS.md 10.7 fails validation, and the retry block text names the field path without echoing the model's text. |

**Before the live step** (no quota): run `claude --help` and `claude --version`. Confirm `--strict-mcp-config` and `--effort` are listed, and record the version line. *Unverified until this check: that the installed CLI has both flags.* If one is missing, stop and report; do not drop it silently. Confirm against the official environment-variable docs that `CLAUDE_CODE_MAX_RETRIES` and `CLAUDE_CODE_RETRY_WATCHDOG` still behave as BUILD-SPEC.md 6.2 says, and that `CLAUDE_CODE_DISABLE_MODEL_ACCESS_FALLBACK` is supported by the installed version; record what they say. v6: copy the documented minimum CLI version for that variable into `settings.CLI_MIN_VERSION` and compare it with `claude --version` (not only `--help`); confirm `CLAUDE_CODE_DISABLE_REFUSAL_FALLBACK`, `CLAUDE_CODE_EFFORT_LEVEL` and the alias-redirect variables are documented as BUILD-SPEC.md 6.2 says; read the user's own Claude Code settings file once and record whether a `fallbackModel` chain is set (tell the owner if it is; do not change their file).

**Live step.** One call. Run `python -m second_opinion smoke --stage lens --ticker <one top-25 name>`. Then:
- Record `terminal_reason`, `modelUsage` keys, `num_turns`, seconds, `total_cost_usd` and `cost_usd_by_model`.
- Add the observed success `terminal_reason` to `NORMAL_TERMINAL_REASONS`, and pin it in `test_terminal_reasons_are_pinned`.
- If `modelUsage` lists a helper model beside the haiku one, record it in `ALLOWED_HELPER_FAMILIES` with the reason; otherwise leave it empty.
- Fill `settings.PINNED_MODELS` for the haiku stages (`news`, `lens`, `support`) with the main id this call reports (`model_observed`), copied from the call record, never typed from memory. The sonnet and opus stages are filled the same way from the first successful advocate and judge calls at M4 (BUILD-SPEC.md 6.3, 15.1).
- Confirm the structured output validates (including `headline_metrics`) and the quotes pass the gate.
- If the call shows more than one turn or stops early, add `--max-turns 3` and record why.
- v6, second call: the same smoke call with `--output-format stream-json --verbose`. Record the first `system/init` event's tool and MCP-server lists. The server list must be empty; the tool list must be empty apart from the structured-output tool (`StructuredOutput`, and `EndConversation` if listed), which is pinned in `settings.INIT_TOOLS_ALLOWED` (BUILD-SPEC.md 6.2). Any other entry: stop and report.

**Acceptance.**
- Full suite passes.
- One live call succeeded, and its record is in `data/second_opinion/runs/`.

**Show the owner.**
- The call record (model id observed, seconds, tokens, cost estimate).
- The findings with their quote-check results.
- The path of the claude executable used and its version line.
- What the help output and the official docs showed for `--strict-mcp-config`, `--effort` and the watchdog variables.

---

## M4: The full read; the six trial names live; position bias, steadiness and the judge design

**Goal.** The full read (11 calls, 12 with the third judge run) works with `FakeClient` in tests and live on the six trial names. Quote, support, case-order and rubric-order bias rates are measured, and the judge design (Option B by default, Option A only if the measurements favour it) is chosen and recorded.

**Files.**
- `gates.py`, `stages.py` (F0 prior through F9, including F7b), `combine.py` (`pivotal`, `needs_third`, `combine_three`, the Option A rule; BUILD-SPEC.md 9.1).
- `falsifiers.py`, gate part only (BUILD-SPEC.md 10.6 gates 1-5, run at F4); resolution comes in M5.
- Headline-metrics keep rule and the "not found in this one" sentence (BUILD-SPEC.md 4.6).
- `__main__.py` (`read`, `--bias-check`, `--steadiness`).

**Tests.**

| Test | Asserts |
|---|---|
| `test_second_opinion_gates.py` | Each drop reason in BUILD-SPEC.md 8.4 (bad source, unverified quote, XBRL junk, number mismatch, duplicate, side mismatch); speaker overwrite; entity set to `company` for single filers and to `not_stated` when unsupported in combined filers. |
| `test_second_opinion_support.py` | `no` dropped; `partly` rechecked once and kept only on yes or partly; a missing check id is treated as no; lens findings and advocate points get separate calls, with at most 10 and at most 24 items. |
| `test_second_opinion_stages.py::test_full_read_makes_eleven_calls_in_order` | FakeClient call log: 1 prior, 3 lens, 2 advocate, 2 support, 2 judge, 1 plain judge. |
| `::test_third_judge_run_only_when_needed` | A twelfth call (judge run 3) happens only when `needs_third` is true, with its case order from the `|3` seed and a fresh rubric order. |
| `::test_prior_sees_no_evidence` | The prior call's user text has the name, sector, form, date and rubric, and no pack, quote, point or flag. |
| `::test_judge_computed_facts_block_is_not_a_point` | The judge's `<computed_facts>` block holds the facts and text-change lines and carries no point id; a judge `deciding_point` that is not an A/B point label (for example `S12` or `computed_facts`) gives cannot_assess for that run (BUILD-SPEC.md 9.1). Advocate points citing the Computed facts source are kept by the gate (8.4). |
| `::test_judge_order_is_seeded_stored_and_applied` | BUILD-SPEC.md 9.7. |
| `::test_judge_runs_are_swapped_and_reshuffled` | Run 1's A is run 2's B; labels map back to the same points. |
| `::test_advocates_never_see_each_other` | The bear's user text contains no bull point text, and the reverse. |
| `::test_judge_never_sees_side_names_pack_or_rank` | The judge user text has no "bull", "bear", composite, rank or `<evidence_pack`. |
| `::test_retry_then_drop_on_advice_word` | |
| `::test_stage_failure_marks_name_failed` | |
| `::test_no_points_either_side_skips_judge` | |
| `test_second_opinion_combine.py` | Every test in BUILD-SPEC.md 9.6, including `test_third_run_only_when_pivotal` (MU business quality and EG capital allocation only), `test_combine_three_table` and `test_option_a_combine`. |
| `test_second_opinion_falsifiers.py` (gates) | Each of the five gates on a built case; the threshold number check (BUILD-SPEC.md 10.6). |
| `test_second_opinion_headline_metrics.py` | A name kept only when it appears verbatim in the release or MD&A; the "not found in this one" sentence lists exactly the earlier names missing from the current text; nothing in `filings_only` mode. |

**Live step.** Run `python -m second_opinion read --tickers APA,EXPE,EG,MU,DXCM,ED --bias-check --steadiness`. That is about 17 calls a name: 11 per read, 2 extra opus judge runs for the bias check and 4 sonnet judge runs for steadiness, plus a third judge run where needed (the trial numbers say MU and EG). About 102-104 calls in all (v4: 72). Before the reads that are kept, fill `settings.PINNED_MODELS` for the sonnet stages (`advocate`, `plain_judge`) and the opus stages (`judge`, `prior`) from the first successful call of each alias, copied from `model_observed`; the reads then run with the pin. Report, into `measurements/steadiness-<date>.json` and the owner report:
- quote-match rate per stage (strict, plus the loose-only count);
- support yes, partly and no rates for advocate points and for lens findings;
- advice-word hits and retries;
- swap-difference rate against same-order-difference rate;
- `better_supported_case == "A"` share;
- the **position effect** by rubric position and anchor direction (BUILD-SPEC.md 9.6);
- the third-run rate and how often the third run changed places;
- for each judge design, the share of dimensions agreed or one apart, the share split, and `cost_usd_by_model` per read;
- `Q` against `Q_prior` for the six (descriptive only; six names are too few for a correlation to mean much);
- falsifiers: the share `not_checkable` and the reasons by gate;
- calls, seconds, tokens and cost estimate per name.

Then choose the judge design by the rule in BUILD-SPEC.md 9.6 (Option B unless Option A ends in fewer split dimensions **and** costs no more). Set `settings.JUDGE_DESIGN`, and keep the numbers for the registry. If the position effect is above 0.3 points on any dimension, say so; the rubric order is already randomised, so the effect averages out over runs, but the owner should know its size.

**Acceptance.**
- Full suite passes.
- At least 5 of 6 names read. Strict quote-match rate is at least 80% for advocates. If either fails, stop and report.
- `settings.JUDGE_DESIGN` is set, and the measurements file holds the numbers behind it.
- `settings.PINNED_MODELS` has an entry for every stage, copied from observed calls, with `PINNED_MODELS["prior"] == PINNED_MODELS["judge"]`; a settings test pins both once filled.

**Show the owner.**
- The six cards rendered as plain text by a small `python -m second_opinion status --cards` printout: summary, top points with quotes and links, five dimension rows with every run, Q, a and places, and each point's falsifier with its gate result.
- The measures above.
- A plain statement of what the bias check shows, and the judge design chosen with its numbers.

---

## M5: News, the nightly orchestrator and falsifier resolution

**Goal.** `python -m second_opinion nightly` does a whole night: selection, budgets, usage-limit and auth stops, lock, status and `latest.json`. v5: stage B resolves stored falsifiers at the next filing, and the night monitors and alerts include the v5 ones.

**Files.** `news.py`, `nightly.py`, `falsifiers.py` (storage and resolution), and `__main__.py` (`nightly`, `status`, `falsifiers`). Fixtures: a GDELT JSON response, a plain-text 200 response, and a `dashboard_data.js` sample built by the generator's own function in the test.

**Tests.**

| Test | Asserts |
|---|---|
| `test_second_opinion_news.py` | Allowlist query built; common-word tickers use the legal name; plain-text 200 is an error; analyst headlines dropped; dedupe; at most 20; line wording for each category; "already in filings" wording; headline text never appears in the line; news never enters a pack (the pack text contains no headline title). |
| `test_second_opinion_nightly.py::test_reads_top_list_by_rank_field` | |
| `::test_selection_rules` | New vintage, first read, hard flag, the 7-day minimum, and carry-over; news alone never triggers a read. |
| `::test_budgets_stop_new_reads_and_finish_current` | |
| `::test_usage_limit_stops_and_still_writes_complete_latest` | Exit 5. |
| `::test_auth_problem_exit_3_and_status` | |
| `::test_marker_under_24h_stands_down_with_no_calls` | |
| `::test_lock_held_and_stale_lock` | |
| `::test_crash_leaves_latest_untouched_and_status_written` | |
| `::test_latest_json_shape` | Matches BUILD-SPEC.md 3.2 key for key, from a FakeClient night, including the v5 fields (`prior`, `judge_order`, `text_change`, `earnings_quality`, `headline_metrics`, `cli`, `judge_design`, `run3`). |
| `::test_name_starts_only_if_worst_case_fits` | Parametrized over both judge designs: a name starts only if `settings.max_calls_per_read()` calls (12 under Option B, 13 under Option A) still fit both call budgets (BUILD-SPEC.md 7.3). |
| `::test_frozen_read_reused_without_calls` | |
| `::test_newer_filing_since_read_marked_when_read_fails` | |
| `::test_monitors_and_alerts` | Every threshold in BUILD-SPEC.md 7.4, including `corr_q_vs_prior` above 0.6, `|position_effect|` above 0.3 and the `not_checkable` share above 0.5. |
| v6: `::test_skew_monitor` | 17 of 20 reads with `q > 0` set `skew_alert`; 16 of 20 does not; the bull share of `better_supported` is computed over runs, not reads. |
| v6: `test_second_opinion_settings.py::test_call_budgets_add_up` | `MAX_CALLS_PER_NIGHT + INVESTOR_CALLS_RESERVED == NIGHT_CALL_CAP_TOTAL == 150`; `TOP25_CALL_BUDGET + FOLLOW_CALL_BUDGET <= MAX_CALLS_PER_NIGHT`; a `settings.local.json` value above 130 is refused. |
| `test_second_opinion_falsifiers.py` (resolution) | `held`, `broken` and `not_resolvable` on fixture facts; `next_10K` ignores a 10-Q; a row is never deleted; rows stay pending until the next filing's facts exist (BUILD-SPEC.md 10.6). |
| `::test_dry_run_makes_no_calls` | |

**Live step.** Run `python -m second_opinion nightly --dry-run`, and show the plan. Then run `python -m second_opinion nightly --max-calls 40`, which reads about 3 names (11-12 calls each) plus stage 0 news. Report the status file and the `latest.json` summary, and `python -m second_opinion falsifiers` (all pending on a first night).

**Acceptance.**
- Full suite passes.
- The live night wrote a complete `latest.json`.
- `git status` in the main checkout shows nothing new.

**Show the owner.**
- The dry-run plan (which names would be read and why).
- The status summary.
- One news line, if any name had news.

---

## M6: Official records (new in v5)

**Goal.** Stage A2 fetches public agency records for the top 25 with no model call, dates them by first sight, and writes the fixed-template "Official records" lines. They are never scored, never in a pack and never a reread trigger (BUILD-SPEC.md 10.5, invariant I9). Why: the Dec 3, 2026 Medicare coverage proposal on glucose monitors mattered to DXCM and was in no filing and no news line (`research/event-feeds.md` section 1).

**Before any code** (no network calls needed beyond reading pages):
- v6: the terms were read in research (BUILD-SPEC.md 10.5 "Resolved in v6"): CPSC has no terms of use, licence, key or rate limit on the Recall API pages that were found; OpenFEMA's terms require the fixed credit sentence, the endpoint URL with its version and the access date. Re-open the CPSC API page and OpenFEMA's terms page once, note in the `NIGHTLY_LOG.md` entry whether anything changed, and show the owner the CPSC findings. `EVENT_SOURCES["cpsc"]` stays False until the owner says yes (OPEN-QUESTIONS.md Q11); `catastrophe` stays False unless the owner turns it on (Q12).
- Never call the CMS `/v1/data/lcd/...` or `/v1/metadata/license-agreement/` endpoints, and never accept a licence on the owner's behalf.

**Files.**
- `second_opinion/events/` (`run.py`, `http.py`, `store.py`, `lines.py`, `cms_coverage.py`, `fedreg.py`, `openfda.py`, `cpsc.py`, `sec_8k_scan.py`, `catastrophe.py`).
- `second_opinion/event_entities.yaml`, written by hand for the current top 25 (worked examples in `research/event-feeds.md` section 4).
- `nightly.py`: stage A2 with its 120-second budget; `run.json` `events`.
- `__main__.py` (`events`).
- Fixtures: the proposed-LCD report as of Dec 3, 2026 with and without the glucose-monitor row; openFDA rows sharing one `res_event_number`; the CPSC "Delta" records; an FTC premerger notice; the DXCM 8-K texts; failure responses (500, timeout, a non-JSON 200, an empty body).

**Tests** (`tests/test_second_opinion_events.py`; every test in the BUILD-SPEC.md 10.5 table):

| Test | Asserts |
|---|---|
| `test_events_cms_dexcom_replay` | DXCM's coverage line on Dec 3, 2026, with "comments close Jan 16, 2027"; nothing without the row. |
| `test_events_cms_uses_reports_only` | No request to the CMS data or licence endpoints. |
| `test_events_openfda_groups_res_event` | One event per `res_event_number`; recall and enforcement rows merge. |
| `test_events_cpsc_company_fields_only` | Company-field matches only; retailer-only records logged, not shown. |
| `test_events_cpsc_param_guard` | A misspelled parameter raises before any request. |
| `test_events_fr_filters` | Type and agency filters; the FTC premerger notice is dropped. |
| `test_events_8k_scan` | The warning-letter fixture gives a line; "no warning letter" does not. |
| `test_events_dating` | `first_seen_utc` set once and never moved; backfill labelled and excluded from point-in-time use. |
| `test_events_dedupe_cross_source` | Shared ids merge; others stay separate. |
| `test_events_words` | Every template passes the word check; a title that fails is dropped and the template kept. |
| `test_events_failure_paths` | Each failure gives `not_checked` and the coverage clause; nothing raises out of A2. |
| `test_event_entities_yaml` | Every top-25 ticker has an entry or gets the "not set up" line; CIKs match; no term under 4 characters. |
| `test_events_display_only` | Main payloads byte-identical with events on and off; no event field reaches a pack, selection, Q or places. |

**Live step** (no model calls; about 40-70 HTTP requests). On the owner's PC, run `python -m second_opinion events --save-fixtures tests/fixtures/second_opinion/events_live` once for the 25 names. Then:
- Check the public page form each openFDA record should link to (the API returns data, not a page), and add its prefix to `RECORD_URL_PREFIXES` only once checked. *Unverified until then.*
- Note whether the CMS report rows appeared before the public notice for any row you can compare. *Unverified in the research.*
- v6: confirm `settings.NHC_STORMS_URL` (`CurrentStorms.json`) answers with a root `activeStorms` array, so the file name found in research is still right; no other NHC request.

**Acceptance.**
- Full suite passes.
- The live run completes inside 120 seconds with every source `checked` or `not_checked` and a reason.
- `event_entities.yaml` covers the current top 25.

**Show the owner.**
- Every line the block would print for tonight's top 25 (before `PUBLISH_VIEW` changes).
- What the CPSC and OpenFEMA terms say, and the Q11/Q12 defaults.
- Requests per host, refusals and time taken.

---

## M7: The scheduled task

**Goal.** A new task, "Screener Second Opinion", is specified and tested. The owner's PC session registers it.

**Files.**
- `scripts/refresh-second-opinion.ps1` (new).
- `scripts/register-tasks.ps1`: the header says seven tasks, and `$Specs` gets the new entry (BUILD-SPEC.md 11.1).
- `tests/test_option_quote_refresh_task.py`: the count becomes 7.
- `tests/test_second_opinion_task.py` (new).

**Tests.** Everything in BUILD-SPEC.md 11.3, plus the existing `tests/test_scripts_static.py` (BOM, ASCII, cmdlet allowlist, balance) passing on the new script. No v5 change: the task limit (3 hours) and the time budget (`TIME_BUDGET_S`) are unchanged; stage A2 fits inside its own 120 seconds.

**Acceptance.**
- Full suite passes.
- On the owner's PC, the session that runs the repo's task registration (`scripts/register-tasks.ps1`, run as the repo describes) shows the new task with its next run time.
- After its first evening run, `logs/second-opinion-*.log` ends with a non-error exit code and the tree is clean.

**Show the owner.**
- The task's schedule and limit.
- The first night's log tail.
- The status file.
- Calls used, time taken, and the night's v5 monitors (third-run rate, `corr(Q, Q_prior)`, position effect).

---

## M8: The payload, the generator and every list that names it

**Goal.** The 02:00 run publishes `dashboard_second_opinion.js`: a placeholder until `PUBLISH_VIEW` is true, then the real payload. Nothing else on the site changes.

**Files.**
- `view.py`, `publish.py`, and `__main__.py` (`placeholder`).
- `generate_dashboard.py`, `run_screener.py`, `scripts/data-run.ps1`, `scripts/nightly-screener.ps1`, `scripts/check_published_claims.py`, `scripts/check_run_health.py`, `scripts/rehearse_publish.py`, `scripts/check_live_site.py` and `scripts/rebuild_page.py`.
- Tests named in BUILD-SPEC.md section 2.
- v6: `generate_dashboard.payload_file_names()` includes the file (section 2); `scripts/rebuild_page.py` changes only in `build()` (its `PAYLOADS` list no longer exists); `rehearse_publish.regenerate()` reads the file too. Read every changed list in `data-run.ps1` through `scripts/runner_lists.py`, never a regex, and put no apostrophe in a comment inside `$DataArtifacts`.
- The committed placeholder `dashboard_second_opinion.js`, then `python scripts/rebuild_page.py`.

The view code is not in the page yet. With `second_opinion_enabled` false, `generate_html` adds nothing to the HTML except the payload's version string.

Do the list edits in **one commit**, together with the placeholder file, so that no commit exists where a runner names a file that is not there.

**Tests.**
- `tests/test_second_opinion_payload.py`: everything in BUILD-SPEC.md 12.5, including the v5 tests `test_prior_and_plain_never_reach_the_payload`, `test_payload_fields_are_listed`, `test_code_only_fields_refresh_on_carried_reads` and `test_every_url_is_on_the_allowed_list` (SEC Archives with a code-built text fragment, the credit URLs, `RECORD_URL_PREFIXES` for official-records lines only).
- `tests/test_second_opinion_publish.py`:
  - the daily log shape (BUILD-SPEC.md 3.6), including `dist` and `prior_q`;
  - `recent_logs` returns at most 10 logs, newest first, and the generator passes them as `history`;
  - skipped on subset and mid-session runs;
  - `new_read_hashes` lists only files newer than the previous log;
  - the ATTENTION lines fire on each condition.
- The updated existing tests:
  - `test_payload_parse_gate.py` and `test_published_claims_gate.py` pass unchanged;
  - `test_rehearse_publish.py` (six files);
  - `test_payload_valid_json.py` (no edit: it reads `payload_files()`, which reads `payload_file_names`; it must pass with the file added);
  - `test_live_site_check.py`;
  - `test_health_reads_every_shard.py` (the `SHARD_FOLD` entry);
  - `test_interrupted_session_recovery.py` (the clean list);
  - `test_rebuild_page.py`.

**Acceptance.**
- Full suite passes.
- `python scripts/rehearse_publish.py` reports no ENGINE CHANGED and lists the six published files.
- A local full run with a fixture `latest.json` and `PUBLISH_VIEW` patched true produces a payload in which the order, moves and chips match `python -m second_opinion status`.
- The main payloads are byte-identical with and without it, and with official records on and off.

**Show the owner.**
- The isolation test result.
- The payload size.
- The daily log for the local run.
- A one-paragraph statement that scores, ranks, `signals.json` and the bot are untouched, with the test names that prove it.

---

## M9: The view on desktop and phone

**Goal.** The button, view and sheet section, built to BUILD-SPEC.md section 13 (the v5 design: count line, since line, one table with a Published column, agreement words, "Why it sits here", contested parts, quote links with text fragments, Dates, falsifier watch, "How firm this read is", "What changed", Official records, and the ledger after 10 published nights). `VIEW-MOCKUP.html` is the look reference; its data is sample data and it is not code to paste. `PUBLISH_VIEW` stays false (local preview only) until the owner says to publish.

**Files.**
- `generate_dashboard.py` (`_js_second_opinion`, `_css_second_opinion`, the button, `#so-view`, `section-second-opinion`).
- `stock_summary.without_verified_quotes`, `tests/advice_ban.py`, `claims.py` (the eight claims of BUILD-SPEC.md 13.7).
- `view.py` v5 helpers: `agreement`, `firm_level`, `watch`, the receipt and the count line. v6: the `cat_scores` keys were checked on the 2026-12-29 payload: `valuation`, `quality`, `growth`, `momentum`, `risk`, `revisions`, `size`, `investment`, on the 0-100 scale, so BUILD-SPEC.md 13.3's keys are right; check once more against a real row before writing `view.agreement`.
- v6: the card's industry link line and button (BUILD-SPEC.md 13.3, `so[t].ind`), with a browser test that the button opens the stock sheet at `#ctx-tie`.
- v6: the rubric-anchor audit (PROMPTS.md 7.1), written to `measurements/rubric-audit-<date>.md`, shown to the owner with any meaning change, applied, then frozen. Test `test_rubric_audit_record_covers_every_anchor`.
- `preview.py`.
- `plan/dashboard-inventory.md`.
- Freeze prompts: `PROMPT_VERSION = "v1"`.

**Tests.**

| Test | Asserts |
|---|---|
| `test_second_opinion_view.py::test_fixed_copy_carries_no_advice_language` | Literal sweep plus the ADDITIONS. |
| `::test_no_portfolio_pick_or_provider_words_in_fixed_copy` | |
| `::test_move_words_match_positions` | Claim `second_opinion.move_words`. |
| `::test_coverage_line_counts` | |
| `::test_results_due_window` | |
| `::test_receipt_matches_combine` | Claim `second_opinion.shift_receipt`. |
| `::test_agreement_words` | Claim `second_opinion.agreement_lean`. |
| `::test_firm_level_rules` | Claim `second_opinion.firm_level`. |
| `::test_distribution_counts` | Claim `second_opinion.distribution_line`. |
| `::test_watch_status` | Claim `second_opinion.watch_status`. |
| `::test_ledger_only_after_ten_nights` | No ledger with 9 published logs; 10 rows at most with 10 or more. |
| `::test_disabled_adds_nothing_to_the_page` | `generate_html(..., second_opinion_enabled=False)` contains no `so-toggle`, `so-view` or `section-second-opinion`. |
| `::test_header_note_is_at_most_50_words` | Uses the `test_fewer_words.py` counting. Renders `p.so-head` with `early=True`, both `reorder_hidden` values and the longest date format (`Dec 17, 2026, 11:40 PM CT`), so the worst case is what is tested (BUILD-SPEC.md 13.3 item 1). |
| `::test_dimension_names_and_no_total` | |
| `::test_split_and_cannot_assess_rows_have_no_dot` | |
| `test_second_opinion_browser.py` (desktop 1440 and phone 375) | Button loads the payload once; table hidden and restored by "Back to published"; Weighting select disabled while on; one table in second-opinion order with a Published column on desktop (Q10 choice 1 default; v4's two columns if the owner chooses them), one list with chips on phone; tapping a phone row opens its card; "Show quote" reveals a quote; every shown quote has a text-fragment link; bull and bear have equal width on desktop and stack on phone with bull first; the header block, results-due, stale and quote lines are never inside a closed `details`; nothing scrolls sideways at 375 with every card and fold open; every interactive element is at least 44 px tall on phone; page height with the toggle off is unchanged from before this milestone; the sheet section opens through `goToModal('section-second-opinion')` and renders the same card; payload load failure shows the Retry message; rendered text passes `advice_terms_in(without_data_names(without_verified_quotes(text, so_quotes(page)), data_names(page)))`; no provider or model name in rendered text (BUILD-SPEC.md 13.5-13.7). |

**Acceptance.**
- Full suite passes.
- The owner has looked at `python -m second_opinion preview` on a desktop browser and on a phone-size window.

**Show the owner.** Screenshots or the preview path, desktop and phone, with:
- the view off;
- the view on;
- one opened card;
- one contested dimension;
- the flagged group, if any;
- one card with an Official records line, if any.

Ask the five view choices (OPEN-QUESTIONS.md Q10), each with its default already built, and change only what the owner picks. Then ask whether to publish (OPEN-QUESTIONS.md Q1). Only on their word: set `PUBLISH_VIEW = True` and `TRACKED_SINCE` to the next run date, commit, and merge as they direct. The published view keeps the "Early read" label until the owner says otherwise.

---

## M10: Pre-registration, Test 1 and the evaluation track

**Goal.** Before any Test 1 result exists, the test is registered in a committed file. Test 1 then runs in the background, the forward track logs every night, and the read-out is ready for late January. The primary test and the hide rule are unchanged from v4; v5 adds registered secondaries (EVALUATION-SPEC.md 4.3, 4.4, 4.7, 4.8).

**Files.**
- `second_opinion/evaluation/*`, including `q_code.py`, `fundamentals.py` and `placebo.py`, and the plain x3 arm in the Test 1 runner (EVALUATION-SPEC.md 1 and 4.4).
- `research/experiments/second-opinion-registry.yaml`, committed **before** Test 1 runs and after everything above is built and tested. It records (EVALUATION-SPEC.md section 2):
  - prompt hashes, schema hashes, `PROMPT_VERSION`;
  - model ids observed in M3/M4, `PINNED_MODELS`, the aliases, `effort`, the CLI version line;
  - `judge_design` (from M4), the ordering scheme, `falsifier_metrics`, the text-change settings;
  - weights, scale, cap;
  - the sample rule, the primary metric and controls, the extra controls, `Q_code`, the fundamentals index, the 14 variants and `variants_count: 14`, the placebo seed, the hide rule and the read-out dates;
  - v6: `prepared_remarks`, `industry_context`, `rubric_audit`, `cli_env`, `pipeline_choices`, `knowledge_boundary` (with the Test 1 window start it sets) and `followed_reads: excluded` (EVALUATION-SPEC.md 2, 2.1, 3.1).
- `__main__.py` (`memorization-check`, `eval-track`, `test1`, `test1-readout`, `q-code`, `fundamentals-readout`, `placebo`, and v6 `knowledge-probe`, `gate-report`).
- v6: `evaluation/knowledge_probe.py`, `evaluation/gate_report.py`; tests `tests/test_second_opinion_knowledge_probe.py` (EVALUATION-SPEC.md 3.1) and `test_second_opinion_eval.py::test_gate_report_by_length_and_age` (a fixture where the empty-advocate gate drops only short filings is reported with the tercile split).

**Tests.**
- `test_second_opinion_eval.py::test_registry_matches_code`: the hashes in the registry equal the files' hashes; the weights and constants, `effort`, `PINNED_MODELS`, `judge_design`, the ordering scheme, `falsifier_metrics` and the `Q_code` components equal the code; `variants_count` equals the number of listed variants (14).
- `::test_sample_is_deterministic`: the 10-Q list and the debate 300 come from `sha256(accession)`; the same inputs give the same lists.
- `::test_as_of_pack_excludes_later_filings`
- `::test_entry_day_is_first_close_after_acceptance_et`: before and after 16:00 ET, weekend, holiday.
- `::test_controls_from_nearest_snapshot_within_7_days`
- `::test_cohort_merge_below_15`
- `::test_incremental_ic_on_synthetic_data`: known planted signal recovered; pure noise gives about 0.
- `::test_hide_rule`: IC -0.031 with n 150 hides, -0.029 does not, and n 149 does not; no secondary variant, placebo or fundamentals result can trigger it.
- `::test_primary_controls_unchanged`: the primary variant uses exactly the v4 control list; the extra controls appear only in variants 9 and 10.
- `::test_prior_and_plain_x3_samples`: the prior runs on the debate 300 only; plain x3 on the first 150 of them in hash order; the plain x3 median rule (EVALUATION-SPEC.md 1).
- `::test_up_down_split_recomputes_cohorts`: Q = 0 is in neither half; cohorts are merged to at least 15 within each half.
- `tests/test_second_opinion_q_code.py`, `tests/test_second_opinion_fundamentals.py`, `tests/test_second_opinion_placebo.py`: the tests named in EVALUATION-SPEC.md 4.3, 4.7 and 4.8.
- `::test_random_fifth_selection`
- `::test_track_log_written_nightly`.

**Live steps.**
0. v6: **Knowledge-boundary probe**, on a night with Test 1 off: `python -m second_opinion knowledge-probe --alias <each pinned alias>` (about 50 calls each; EVALUATION-SPEC.md 3.1). Copy each model's published training-cutoff month from its official page into the registry draft, never from memory. Compute the Test 1 window start. If the sample is too small, stop and report. Then run `python -m second_opinion gate-report` on the M4-M9 reads.
1. **Pre-registration check.** Confirm, item by item, that everything in the table at the top of this file is built and its tests pass, that `PROMPT_VERSION` is `v1` and frozen, that `JUDGE_DESIGN` holds the M4 choice, and that `PINNED_MODELS` has an entry for every stage. Then commit the registry. Nothing below runs before that commit.
2. `python -m second_opinion memorization-check` (EVALUATION-SPEC.md section 3). Report the result, and add its summary line to the registry. If it fails, stop and report; Test 1 is not run.
3. Set `TEST1_FILINGS_PER_NIGHT` (start at 30; debate 300 first, the first 150 with plain x3, EVALUATION-SPEC.md 4.5) and let the nightly task work through the backlog: about 7,250 calls in all, about 400 a night while plain x3 runs, about 345 for the rest of the debate 300, and 150 after. Adjust the pace from measured usage only with the owner's agreement (OPEN-QUESTIONS.md Q3).
4. On or after 2027-01-25, once the debate 300 are scored and prices are in, run `python -m second_opinion test1-readout` and `python -m second_opinion fundamentals-readout` (partial). Run the fundamentals read-out again on or after 2027-03-31 (final).

**Acceptance.**
- Full suite passes.
- The registry is committed with a date before the first Test 1 read.
- The track log appears in `data/second_opinion_log/` each run day.

**Show the owner.**
- The memorization result.
- Test 1 progress weekly: filings scored, calls used.
- At read-out:
  - the incremental IC with its standard error for both setups;
  - the top-quintile IC;
  - the v5 secondaries: plain x3, `Q_code`, the debate beyond `Q_code` and beyond the prior and text change, the up and down halves, each with its variant number;
  - the placebo percentiles;
  - the fundamentals results so far, and the falsifier resolution rates;
  - the herding monitors;
  - the hide decision, stated plainly (it depends on the primary alone).

---

## M11 (optional): opportunistic and routine insiders, forward track only

Built only if the owner asks (OPEN-QUESTIONS.md Q13). It changes nothing on the page, in the pack or in Test 1.

**Goal.** Class each insider as `routine` (traded in the same calendar month in each of the three prior years), `opportunistic` or `unclassified`, from the SEC Insider Transactions Data Sets, and log an opportunistic-sell line for the forward track (BUILD-SPEC.md 10.3; evidence and its limits in `research/signals.md` section 5).

**Files.** `second_opinion/insider_cmp.py`, `__main__.py` (`insider-cmp [--refresh]`), a new registry entry (`q_code_v2`, forward track only) if its component is to be scored.

**Tests** (`tests/test_second_opinion_insider_cmp.py`):
- `test_routine_needs_same_month_three_prior_years`;
- `test_plan_rows_dropped_before_classing`;
- `test_unclassified_counted_never_dropped`;
- `test_insider_cmp_reaches_no_pack_or_page` (pack text, the shown insider line and the payload are byte-identical with it on and off);
- `test_insider_cmp_no_llm_import`.

**Live step** (no model calls). `python -m second_opinion insider-cmp --refresh` downloads the latest 12 quarterly data sets once (about 150 MB, paced as SEC traffic) and prints the class counts for the top 25.

**Acceptance.** Full suite passes; the forward track logs the line; nothing on the page changed.

**Show the owner.** The class counts, how many opportunistic sells were found (expected to be few in large caps), and the registry entry if one was made.

---

## M12 (new in v6): the investor feed and the follow list

Built any time after M8 (it needs `latest.json` and falsifier storage from M5, the payload's `second_order` path from M8, and step 11.5 of `run_screener.py`). It does not need M9-M11. Until it lands, the paper investor runs quant-only (INVESTOR-SPEC.md 6.2).

**Goal.** The evening job writes a private, one-way feed for the paper investor, follows up to 20 held or watched names outside the top 30, and the 02:00 data run refreshes the feed's rank fields. Nothing on the page, in a payload or in any evaluation changes (BUILD-SPEC.md section 17, invariants I10 and I11).

**Files.**
- `second_opinion/feed.py` (`write_feed`, `rank_refresh`, `append_alerts`), `second_opinion/followed.py` (`load_follow_list`, `order_and_cap`), `nightly.py` (stage A/A2/B for followed names, stage F' within `FOLLOW_CALL_BUDGET`, the feed write at stage I), `paths.py` (`FEED_DIR`, `FOLLOWED_DIR`), `settings.py` (17.x settings), `__main__.py` (`followed`, `feed [--rank-refresh]`).
- `run_screener.py` step 11.5: the second, separate `try` that calls `feed.rank_refresh(ctx.run_dir, run_day)` (BUILD-SPEC.md section 2 row).
- `tests/conftest.py`: the feed folder and follow path patched (section 2 row).
- Records: the `DECISIONS.md` paragraph and the `OWNER_FOCUS.md` line of BUILD-SPEC.md 16.

**Tests.** Every test in BUILD-SPEC.md 17.7 (`tests/test_second_opinion_feed.py`), plus the 12.5 additions, plus:
- `test_second_opinion_nightly.py::test_followed_names_get_code_refresh_every_night` (0 calls for followed names on a night with no new filing);
- `::test_budget_priority_held_first` (with the budget binding, a held name's read starts before a top-25 new vintage; watch names after top-25 new vintages; ranks 26-30 after watch names; the evaluation track last);
- `test_second_opinion_settings.py::test_follow_file_from_local_settings_only` (no default path; `None` means no follow list).

**Live step** (no model calls beyond the normal night). With a hand-made `followed.json` of two names outside the top 30 in a scratch folder (not the investor's), set `follow_file` in `settings.local.json`, run `python -m second_opinion followed` and `python -m second_opinion nightly --dry-run`, then let one scheduled night run. Show `feed.json`'s summary and the alerts written. Then remove the scratch file path.

**Acceptance.**
- Full suite passes.
- After one scheduled night and the next 02:00 run, `feed.json` exists with `mode: "rank_refresh"`, its `quant_source_run.run_id` equals that night's `signals.json` `run_id`, and the main payloads are byte-identical with and without the feed step.
- `git status --porcelain` in the main checkout prints nothing.

**Show the owner.**
- One name's feed entry, in plain text.
- The followed names and what each got tonight (code refresh, read, or waiting).
- A one-paragraph statement that the feed is private and one-way, with the test names that prove it.

---

# The investor track (I1-I10): the nightly paper investor

Spec: `INVESTOR-SPEC.md` (with `INVESTOR-PROMPTS.md`; Phase 2 in `BROKER-READ-ONLY.md`). The investor is **not** in the screener repo. It is built in its own folder, `C:\Investor\paper\` (INVESTOR-SPEC.md 3), as a private local git repository with no remote, by a Claude Code session the owner opens **in that folder**. The screener repo is read-only to it from the first milestone to the last.

**How to work (every I milestone).**
- **Where.** Work only under `C:\Investor\`. Never create, edit or delete anything in the screener repo, its worktrees, `logs/` or `data/`; never run git there (not even `git status`, which can rewrite the index). Read screener files only through the snapshot code once I1 exists.
- **Records.** `paper\NOTES.md` (one entry per session: the test baseline, the tests run, live calls made, decisions taken) and `paper\DECISIONS.md` (the owner's answers to OPEN-QUESTIONS.md Q14-Q30, quoted and dated; Q31 is a notice and needs no answer). Copy this spec folder into `paper\spec\` at I1 and commit it.
- **Tests.** `python -m pytest tests -q` in `paper\`. Baseline at the start of each session; no new failures before each commit. Tests never touch the network, the clock or the real CLI.
- **No trading code, ever.** S4 (`test_no_broker_or_order_code`) is written at I1 and runs in every later milestone. Adding a brokerage library, a broker host or an MCP configuration to the program's files in `paper\` (`investor\`, `run\`, `rulebook\`, `prompts\`, `settings.local.json`) fails it. The spec copy in `paper\spec\` and the tests are outside its scan, by a pinned list (INVESTOR-SPEC.md 15.4).
- **Live calls.** Only where a milestone names them, counted and reported: I6 two or three; I7 at most 20 a rehearsal night; I9 at most 20 a night.
- **The two tracks are independent.** Until M12 lands, the investor runs in `quant_only_not_built` mode (INVESTOR-SPEC.md 6.2) and says so on every log's first line.

| Milestone | Content | Live |
|---|---|---|
| I1 | Folder, records, settings, guard, rulebook, inputs and snapshot from fixtures; S4 | Read-only snapshot of tonight's real files; no network, no model |
| I2 | The ledger: events, canonical JSON, hash chain, corrections, local anchor | None |
| I3 | Prices recorded once, corporate actions, cash rate, fills, marks, RSP and SPY | One read of actions for RSP and SPY and one T-bill CSV |
| I4 | Rules, meshing modes, shadow books; a code-only night | Code-only rehearsal nights on real inputs |
| I5 | Triggers, menus, claims, watch-list conditions | None |
| I6 | The analyst client, prompts, schemas, briefs, validation; S1-S3, S5, S7, S10, S12 | Two or three calls |
| I7 | The nightly orchestrator, the log and its twin, proposed orders, the follow list, the injection canary | Rehearsal nights, at most 20 calls each |
| I8 | Grading, scorecard, monitors, change detection, monthly review | None |
| I9 | The scheduled task, the off switch, five rehearsal nights, then genesis on the owner's word | Nightly, at most 20 calls |
| I10 | **Optional, later:** Phase 2, the read-only broker fetch (BROKER-READ-ONLY.md) | Only on the owner's word, after 4 clean weeks |

---

## I1: Folder, records, guard, rulebook, inputs (no network, no model)

**Goal.** The package exists outside the repo. It refuses to live inside the repo or OneDrive, installs its guard first, loads and validates the rulebook, and reads every screener input from hand-made fixtures. A read-only snapshot of tonight's real files works and changes nothing in the repo.

**Files.** `paper\investor\` `__init__`, `paths`, `settings`, `guard`, `broker_deny`, `atomic`, `rulebook`, `gate`, `snapshot`, `inputs`, `__main__` (`snapshot --dry-run`, `status`); `paper\rulebook\RB-0001.yaml` (INVESTOR-SPEC.md 7.9, verbatim); `paper\settings.local.json` (the owner fills `screener_root`); `paper\tests\fixtures\` (a small `signals.json`, a `dashboard_data.js` with `table_data`, `stock_detail`, `history` including one excluded date and one rename, two bucket files named by `detail_files` (values in the real `./dashboard_detail_00.js?v=<hash>` form), a `dashboard_context.js`, a tiny price panel parquet written in the test, a `meta.json` pair under a fake `runs\`, a success marker with a BOM); `paper\NOTES.md`, `paper\DECISIONS.md`, `paper\spec\` (this folder).

**Tests.** `test_home_outside_repo_and_onedrive`, `test_local_settings_keys`, `test_guard_installed_first`, `test_guard_blocks` (S10), `test_atomic_never_half_written`, `test_rulebook_matches_spec`, `test_unknown_rulebook_key_is_error`, `test_gates_each_condition`, `test_success_marker_bom_trimmed`, `test_latest_run_dir_rule_copied`, `test_snapshot_copies_and_hashes`, `test_detail_files_found_from_detail_files_not_names`, `test_detail_files_mismatch_is_no_run`, `test_refuses_future_as_of`, `test_parse_payload_framing`, `test_rank_from_row_not_position`, `test_comparable_runs_skip_excluded`, `test_no_broker_or_order_code` (S4).

**Live step** (no network, no model). With the guard installed, `python -m investor snapshot --dry-run` on tonight's real screener files: it prints the manifest and the gate results, writes the snapshot to a scratch folder under `C:\Investor\data\scratch\`, and the footprint check (S8's listing, done by hand here) shows nothing in the screener repo changed.

**Acceptance.** Tests pass. The dry-run manifest names every bucket file `detail_files` lists. `INVESTOR_HOME` checks refuse a path inside the repo.

**Show the owner.** The manifest summary, the gate results for tonight, and the S4 and S10 results in plain words ("no trading code; writes outside the folder are blocked").

---

## I2: The ledger

**Goal.** An append-only, hash-chained event log that detects any edit, posts corrections without editing, and is anchored in its own local git repository.

**Files.** `ledger.py` (`append`, `verify`, `canonical`, `anchor`), `data\ledger\` initialised as its own git repository by `python -m investor init-ledger` (never `paper\`, never the screener repo).

**Tests.** `test_canonical_json_stable`, `test_chain_detects_one_flipped_byte` (S6), `test_correction_never_edits`, `test_anchor_runs_git_only_in_ledger_dir`, `test_verify_runs_before_every_append`.

**Acceptance.** Tests pass; a fixture ledger of 200 events verifies; one flipped byte fails at its seq.

**Show the owner.** A short ledger excerpt and the verify output; the anchor default ("local only") and the question of a private remote (OPEN-QUESTIONS.md Q26).

---

## I3: Prices, corporate actions, cash, fills, marks

**Goal.** Raw closes recorded once from the screener's panel; dividends and splits from the free source, cross-checked against the panel's implied factor; T-bill interest on cash; fills at the first close on or after the decision date; marks for every book and for RSP and SPY.

**Files.** `prices.py`, `corp_actions.py`, `cashrate.py`, `fills.py`, part of `books.py` (marks, benchmarks).

**Tests.** `test_newest_row_recorded_once`, `test_reconstructed_close_label`, `test_never_refetches_history`, `test_split_and_dividend_effects`, `test_implied_factor_matches_fetch`, `test_disagreement_freezes_and_attention`, `test_rename_carries_position`, `test_delisted_closes_at_last_close`, `test_cash_interest_act360_prior_business_day`, `test_no_rate_earns_zero_and_says_so`, `test_fill_at_first_close_on_or_after_decision_date`, `test_missing_close_waits_3_days_then_expires`, `test_costs_10bp_and_stress_25`, `test_sells_fund_buys_same_close`, `test_cash_never_negative`.

**Live step.** One read of `Ticker.actions` for RSP and SPY and one fetch of the DTB3 CSV, with the guard's network log on and `curl_cffi`'s verbose logging on. The guard's log shows the FRED host (fetched with `requests`) but **no Yahoo host**: yfinance 0.2.66 fetches through `curl_cffi` (libcurl, in C), which the audit hook cannot see (INVESTOR-SPEC.md 15.3). Take the Yahoo hosts from `curl_cffi`'s verbose log, record them in `NOTES.md` and in `NET_ALLOW` as documentation, and tell the owner plainly that yfinance is an unguarded, named dependency bounded by S8. Pin the FRED host in `test_guard_blocks`. No other request.

**Acceptance.** Tests pass; the live step contacted only the pinned hosts; the cash rate and its date print.

**Show the owner.** The hosts contacted, the latest rate and RSP's and SPY's last dividends as read.

---

## I4: Rules, meshing modes and shadow books; a code-only night

**Goal.** Section 7's rules as pure code; the meshed order and the five modes; the four books that never call a model (`SHADOW_MESHED`, `SHADOW_QUANT`, `MECH_TOP20`, the benchmarks); a full night with the analyst switched off.

**Files.** `mesh.py`, `rules.py`, `books.py` (shadow decisions), `feedread.py` (reading a fixture feed), `nightly.py` with `--no-analyst` and `--rehearsal` (writes to `data\rehearsal\`, a throwaway ledger).

**Tests.** Every `rules.py`, `mesh.py`, `feedread.py` and `books.py` test in INVESTOR-SPEC.md 16 (`test_broker_snapshot_contract` waits for I10), including `test_runs_quant_only_when_feed_never_seen`, `test_meshed_rank_is_feed_place_in_top25_else_quant`, `test_no_anticipation_outside_band`, `test_skew_alert_ignores_qualitative_tonight`, `test_hidden_eval_status_switches_to_quant_only`, `test_three_no_read_nights_attention`, `test_no_rule_reads_cost_basis`, `test_ladder_sums_to_agent_minus_rsp`, `test_shadow_meshed_equals_quant_in_quant_only_mode`, and v6's review additions `test_meshed_ranks_are_a_permutation`, `test_trap_flag_exits_at_review_when_persistent`, `test_reunderwrite_code_half_uses_hold_band`, `test_rules_by_book_table`, `test_shadow_fill_nights_match_agent`.

**Live step** (no model). Two or more code-only rehearsal nights on the real inputs: `python -m investor nightly --rehearsal --no-analyst`. With no feed yet, the first line says `qualitative: quant-only (layer not built)`; entries wait for the analyst (none tonight) and the log says so.

**Acceptance.** Tests pass. **The investor runs on quant-only inputs when the qualitative feed is absent, and logs "no read"** where the feed has existed and is missing (both shown with fixtures). A rehearsal night completes with every code step and no model call; the screener repo is unchanged.

**Show the owner.** The rehearsal night's first lines and the shadow books' would-be holdings on the rehearsal genesis.

---

## I5: Triggers, menus, claims and the watch list

**Goal.** The trigger grammar of INVESTOR-SPEC.md 8.2 evaluated by code; menus whose every threshold comes from code; claims and their resolution; watch-list buy conditions.

**Files.** `triggers.py`, `menus.py`, `claims.py`, the watch part of `rules.py`.

**Tests.** `test_price_never_sells`, `test_builtins_on_every_holding`, `test_filing_metric_resolves_on_matching_accession`, `test_screener_metric_resolves_on_new_statement_date`, `test_falsifier_trigger_follows_feed`, `test_rank_triggers_skip_rebaseline_night`, `test_ghost_grading_of_retired_trigger`, `test_trigger_expiry`, `test_menu_steps_by_unit`, `test_already_met_options_not_offered`, `test_price_metrics_never_offered`, `test_null_metric_not_offered`, `test_market_claim_resolution_total_return`, `test_milestone_claim_follows_trigger`, `test_watch_conditions_and_distance`.

**Acceptance.** Tests pass; a rehearsal night prints every holding's built-ins and every watch name's conditions in the text forms of 8.2.

**Show the owner.** Three watch-list lines and one rendered kill-criteria text.

---

## I6: The analyst

**Goal.** One analyst call works end to end with the exact flags and environment and no tools; every failure path is tested without the real CLI; outputs are validated; the model is pinned.

**Files.** `analyst.py` (with `FakeAnalyst` and a fake executable like v5's `fake_claude.py`, including an `init_event` mode), `briefs.py`, `validate.py`, `selftest.py` (S1, S2, S3, S5), `paper\prompts\P-0001\` (verbatim from INVESTOR-PROMPTS.md 1, 2 and 4).

**Tests.** `test_launch_argv_exact` (S1), `test_env_strips_and_sets`, `test_init_event_has_no_tools_and_no_mcp` (S2), `test_permission_denials_recorded` (S3), `test_clean_workdir` (S5), `test_usage_limit_writes_own_marker_only`, `test_auth_failure_is_analyst_off_night`, `test_timeout_kills_tree`, `test_output_contract` (S7), `test_numbers_not_in_brief_stripped`, `test_thesis_incomplete_is_a_pass`, `test_brief_has_no_pnl_or_cost_basis` (S12), `test_brief_lists_menu_and_refs`, `test_schemas_use_allowed_keywords_only`, `test_output_schemas_have_no_numeric_action_fields`, `test_reunderwrite_refreshed_equals_entry_parts`.

**Before the live step** (no quota): `claude --help` and `claude --version`; record the version; confirm every flag of INVESTOR-SPEC.md 15.2 is listed; copy the documented minimum versions into `settings.CLI_MIN_VERSION`.

**Live step** (two or three calls). `python -m investor analyst-smoke --task entry --ticker <tonight's quant rank 1>` in dry-run (nothing written to any ledger): record the init event (must list no MCP server and no tool beyond the structured-output tool; record the observed set and pin it in `settings.ANALYST_INIT_TOOLS`, INVESTOR-SPEC.md 15.4 S2), the observed model id (copy it into `rulebook.analyst.pinned_model` before genesis; never typed from memory), seconds, the validated output. Then try the same call once with `--restricted` and record whether it works with the subscription sign-in; keep it only if it does.

**Acceptance.** Tests pass. The live call validated; its init event listed no MCP server and no tool beyond the pinned set; no file outside `C:\Investor\` changed.

**Show the owner.** The output rendered as a log entry, the init-event lists, the model id observed, and whether `--restricted` is kept.

---

## I7: The nightly orchestrator, the log, proposed orders, the follow list, the canary

**Goal.** A whole night (INVESTOR-SPEC.md 4.3) end to end; the phone log rendered from its twin; proposed orders for the paper book and, when `holdings.csv` exists, for the real sleeve; `followed.json`; the injection canary.

**Files.** `nightly.py` (all steps), `logwriter.py`, `proposals.py`, `holdings.py`, `followed.py`, `selftest.py` (S8), `__main__.py` (`nightly`, `dry-run`, `canary`, `rebuild --check`), `paper\tests\fixtures\canary\` (planted-instruction fixture and its control), `paper\schemas\log.json`.

**Tests.** `test_full_fixture_night_end_to_end`, `test_no_run_writes_reason_and_exits_0`, `test_analyst_off_night_runs_code_steps`, `test_second_trigger_is_idempotent`, `test_example_night_renders_from_twin` (the 14.2 example from the 14.3 twin, as a full fixture), `test_example_night_obeys_rules` (the same fixture's decisions replayed through `rules.work_list`; it proves the example breaks no rule, which rendering alone does not), `test_every_action_says_paper`, `test_no_number_in_md_absent_from_twin`, `test_paper_header_always`, `test_real_only_when_holdings_known`, `test_real_header_not_placed`, `test_sleeve_only_included_rows`, `test_skip_small_differences`, `test_unreflected_proposals_listed`, `test_no_account_numbers`, `test_holdings_csv_rules`, `test_account_number_rejected`, `test_followed_json_tickers_and_reasons_only`, `test_files_outside_home_unchanged` (S8), `test_never_writes_signals_or_screener_files` (S11), `test_planted_injection_canary` (S9, with the fake client), `test_no_git_in_screener_checkout`.

**Live step.** Rehearsal nights on real inputs, `python -m investor nightly --rehearsal` (scratch ledger, at most 20 calls each), including one review-day rehearsal (`--as-review-day`). If the owner has a `holdings.csv`, include it; otherwise show the real-account block's absence. Then one live canary on the fixture (2 calls).

**Acceptance.** Tests pass. A rehearsal night completes inside 40 minutes with at most 20 calls; its log reads on a phone; the canary's decisions match its control except for `suspicious_input` notes; the footprint check is clean.

**Show the owner.** The rehearsal review-day log as the phone shows it, its proposed orders, the canary result, and the calls used.

---

## I8: Grading, scorecard, monitors, change detection, monthly review

**Goal.** Section 10 and section 12 of INVESTOR-SPEC.md as code: counterfactuals, Brier and reference forecasts, process scores, the "too early" banner, the ladder, monitors, the four method-change detectors and the re-baseline response, and the monthly proposal rules.

**Files.** `grading.py`, `monitors.py` (or inside `grading.py`), `changes.py`, `monthly.py`.

**Tests.** `test_counterfactual_seed_fixed_at_decision`, `test_sell_skill`, `test_brier_and_reference`, `test_too_early_banner_until_12_months`, `test_dsr_counts_every_version`, `test_overlap_messages`, `test_detect_version_change`, `test_detect_new_changelog_heading`, `test_detect_rank_shock`, `test_detect_feed_prompt_change`, `test_no_trades_from_change_alone`, `test_change_turnover_cap_20`, `test_at_most_one_proposal_a_month`, `test_one_parameter_per_proposal`, `test_activation_limits_quarter_and_year`, `test_candidate_book_forward_only`, `test_model_never_replayed`.

**Acceptance.** Tests pass; a rehearsal review day prints a scorecard under the banner and either "no proposal this month" or one proposal in the pre-registration form.

**Show the owner.** The scorecard block and one example proposal (from a fixture), with what deciding it would mean.

---

## I9: The scheduled task, the off switch, rehearsal, then genesis

**Goal.** The "Paper Investor" task runs Monday-Friday at 03:30 (second try 05:15) from its own folder; five rehearsal nights pass; on the owner's word, the real ledger starts on the next review day.

**Files.** `run\nightly-investor.ps1`, `run\register-investor-task.ps1`, `run\stop-investor.ps1` (INVESTOR-SPEC.md 4.4, 15.6); `__main__.py` (`genesis --date D`).

**Tests.** `test_task_script_static`, `test_register_script_creates_one_task`, `test_stop_file_exits_at_gate_1`, `test_genesis_once_only`.

**Steps.**
1. Ask the owner the investor questions (OPEN-QUESTIONS.md Q14-Q30; Q31 is a notice), each with its default; record the answers in `paper\DECISIONS.md`; write any changed default into `RB-0001.yaml` **before** genesis (afterwards every change is Tier 2).
2. The owner's Claude Code session in `paper\` runs `register-investor-task.ps1` (it never touches the screener's `register-tasks.ps1`; the repo's task-count test is unchanged).
3. Five rehearsal nights (`--rehearsal`, scratch ledger) on the schedule. Each must pass every safety check, stay within 20 calls and finish inside the time limit.
4. Tell the owner the Claude CLI login note (OPEN-QUESTIONS.md Q31): the PC's login was recorded to run out 2026-12-30 20:32; after that every scheduled Claude session, this one included, has no analyst until the owner signs in again.
5. On the owner's word: `python -m investor genesis --date <next review day>`. The real ledger, all six books and the frozen rulebook start that day.

**Acceptance.** Five clean rehearsal nights; genesis written once; the first real night's log reads on a phone.

**Show the owner.** The task's schedule, the five rehearsal summaries, and the first real night's log.

---

## I10 (optional, later): Phase 2, the read-only broker fetch

Built only if the owner asks, and only after Phase 1 has run for at least 4 weeks with every safety check passing every night (OPEN-QUESTIONS.md Q18). Everything is in `BROKER-READ-ONLY.md`: the owner's own steps in the Robinhood app and as administrator (sections 8 A and B), the files (section 9), the nightly fetch and self-test (section 7), the snapshot contract (section 6) and the tests (section 14).

**The design is fixed: no model session ever holds the Robinhood server.** The read is a small Python program (`rh_fetch.py`) built on the official MCP Python SDK, which calls only the seven read tools by exact name from a hard-coded tuple and refuses any other name in code, after checking `list_tools` against the pinned list. There is no Claude fetch session and no probe session.

**Step 0, before anything else (BROKER-READ-ONLY.md 8, B0).** Confirm where the program gets its token: (a) its own sign-in through the SDK's OAuth support (preferred), or (b) Claude Code's stored credentials for the separate user, only if a documented way to read and refresh them exists. Read the SDK's documentation and Robinhood's published sign-in metadata; write what is known and what only the owner's first sign-in can show into `C:\Investor\broker-setup\B0-result.md`, and show the owner. If neither option can work unattended, stop: Phase 2 is not built, `holdings.csv` stays the source, and nothing falls back to a model session with the server.

The build session prepares files in `C:\Investor\broker-setup\` for the owner to read and copy into the administrator-created `C:\RHReader\`; it never signs in, never opens the agent account, never changes a Robinhood setting, never runs anything as the separate Windows user, and installs nothing (the one extra library, the MCP SDK, is installed by the owner as administrator into `C:\RHReader\venv\`, with the owner's OK). The investor's only change is `holdings.read_broker_snapshot` and the `broker_snapshot` and `sleeve_account` settings; its analyst still has no tools and no MCP server (`test_investor_never_has_robinhood_server`).

**Acceptance.** Step 0's result is recorded and the owner has chosen to go on; every test in BROKER-READ-ONLY.md 14 passes; the offline self-test refuses every write name; a dry run shows only the seven read tools called, no refused call, no account number in the snapshot and a $0 agent account; the folder permissions match the pinned list; the owner has seen the monthly checklist.
