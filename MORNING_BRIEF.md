# Morning Brief - Monday 28 December 2026, 02:00

Written automatically after each run. Newest state only - the full
history is in `NIGHTLY_LOG.md`.

## Coming up, only you can do it: the Claude CLI login runs out 2026-12-30 20:32 (in 2 days)

The code sessions run through the Claude Code CLI on this PC, and its login
lasts about 30 days. When it runs out, every scheduled session fails within
seconds until you sign in again. Doing it early loses nothing - open a
terminal on the PC and run:

    claude.cmd auth login

## At a glance

| | |
|---|---|
| Data run (2 AM) | **failed** - last ran today |
| Code session (latest) | **failed** - last ran today |
| Dashboard data from | 2026-12-25 02:00 |
| Stocks scored | 498 |
| With a price | 498/498 |
| With an analyst target | 496/498 |
| Top 5 | APA, HST, EG, BBY, MPC |
| Ranking's lean on growth | -0.045 (within the review's +-0.05 band; 2026-10-13 read -0.009) |
| Shipped to readers | 8 commit(s) changed what a reader sees, 2 methodology change(s), in the last 7 days |
| Evidence for weight changes | 6 of 8 needed at the 1m horizon (75 rows, but overlapping windows are not independent; 203 rows across all horizons), newest 1m run date 2026-11-24 (34 days ago, bound 40) |
| Context signals | up to 2 effective observations of 8 needed. Not enough for a t-statistic yet. |
| Code-session login | **runs out 2026-12-30 20:32 (in 2 days)** |
| Context coverage | options usable 397/498 - insider from SEC 498/498 - earnings variability 437 |

## Coming up

Dates the project has committed to. A past-due line stays until the session that
does it deletes it from `COMING_UP` in `scripts/write_brief.py`.

- 2026-12-28 (**today**) - The ATM implied volatility's and the put skew's first one-month reading under our own construction (published 2026-11-26): the record counts own_mid readings only, from the 2026-11-27 log; the source's readings are excluded, not spliced. Also re-run `research/measurements/2026-11-26-own-iv-coverage-universe.py` and say whether ours still covers about 418 ATM IVs and 327 skews. `METHODOLOGY_CHANGELOG.md`

## Things that needed attention

- ATTENTION - CLI LOGIN EXPIRES 2026-12-30 20:32 (in 2 days) - after that every scheduled code session fails until the owner runs `claude.cmd auth login` in a terminal and signs in; doing it before then loses nothing.
- 7
- Local main has commits origin/main does not (7). Not publishing on top of unpublished work - resolve by hand.
- Could not read .claude.json to verify trust: Cannot convert the JSON string because a dictionary that was converted from the string contains the duplicated keys 'c:/dev/snowboardpro' and 'C:/dev/snowboardpro'.
- GATE 5 note: ENGINE CHANGED since run 74f54b93ca8d was scored (context_signals.py, filed_revenue.py, industry_view.py, sec_fundamentals.py): this rehearsal shows the new page code on that run's old scores, so the next 02:00 run is the first to put the new scores before the claims gate. A page branch keyed on a new payload field needs a test that sets the field in the browser (prompts/nightly.md, section 4).
- Push to main failed. Local main is ahead; resolve by hand.
- Could not fetch origin/main to publish the brief: fatal: unable to access 'https://github.com/CalebSmit/screener-dashboard.git/': Could not resolve host: github.com
- Brief not published; set aside in logs/MORNING_BRIEF.unpublished.md and MORNING_BRIEF.md restored, so the tree stays clean for the next session.

## What changed in the repo

- `0601d10 log: 2026-12-27 13:00 - AMZN's fiscal year dated from 10-Q TTM columns; fixed in both readers`
- `2305c5a research engine: ledger rerun on the fiscal-year code (34 rows, no figure moved)`
- `63851f1 changelog + note: the latest fiscal year is one a 10-K reported (AMZN); 12-08 note's AMZN sentence corrected`
- `dfb20ca filed revenue: the latest fiscal year is one a 10-K reported (AMZN's 10-Q TTM columns dated it to a quarter-end)`
- `6fce8d3 research: the latest fiscal year - first run (C1-C3 pass; one stock, AMZN)`
- `8dfaa0c research: the latest fiscal year - rule and criteria committed before the first run`
- `0114db3 brief: code session 2026-12-27-weekend`
- `9a7074a log: 2026-12-27 06:00 - revenue-concepts proposal ACCEPTED and built`
- `b0a1137 research engine: ledger rerun on the revenue-concepts code (34 rows, no figure moved); CLAUDE.md: the concept rule`
- `113de96 changelog + note: the revenue-concepts proposal ACCEPTED (second reader's checks, section 7)`
- `bdd90a9 revenue: admit RegulatedAndUnregulatedOperatingRevenue to the filed-revenue family (proposal ACCEPTED, second reader)`

## The session's own account

> 2026-12-27 (13:00) - QUEUE: "Piotroski's missing signals under the switch" read - it found the filed-revenue reader dating Amazon's fiscal year to a quarter-end; fixed in both readers
> 
> **Health (rule 8, all five):** last code session ran? yes - `logs/nightly-2026-12-27_060001-weekend.log` (completed). Data loop published? yes - `logs/datarun-2026-12-25_020001.log` (completed; HEALTH: PASS). Evidence base at `1m`: 6 of 8 needed at the 1m horizon (75 rows, but overlapping windows are not independent; 203 rows across all horizons), newest 1m run date 2026-11-24 (33 days ago, bound 40). Priority 0: `allow_auto_apply` **false**. Top open roadmap item: **0.13, The Factor Lab** (age **76 days**; a standing programme, last advanced **9 days** ago per `plan/factor-lab.md` (bound 21)); also open: 0.14 74d. Shipped to readers: 8 commit(s) changed what a reader sees, 2 methodology change(s), in the last 7 days. No branch held back.
> **Tests:** before 4,975 passed / 8 skipped (the 06:00 session's pushed tree, runner baseline GREEN); after **4,976 passed / 8 skipped / 0 failed** (5:02; +1, the new test). Gate 2 dry run passed. Gate 5 `rehearse_publish.py --changed-since origin/main` **PASSED** (page tests, claims gate, files restored byte for byte); it printed `ENGINE CHANGED` (`filed_revenue.py` among them) - expected: no payload field is new, and the tests naming AMZN are fixtures unrelated to its revenue (grepped). Gate 3: no payload or page file in the branch's diff. Gate 4 clean.
> **Owner queue / rotation:** `git stash list` empty; no owner marker; no open proposal. The 06:00 entry's Next 1 and 2 need Monday's 02:00 run. Owner items unchanged (waiting on the owner or on a month of data, per the 12-26 entries). So I took the oldest carried item a session can finish: **Piotroski's missing signals under the switch**, in every Set aside since 12-16 as "a Monday's". Lab not late (9 days, bound 21). Reverses nothing the 06:00 session decided; builds on its change (same `VERSION_TAG`, bumped once more).
> 
> ### Did
> - **Measured the Piotroski question first.** Last Yahoo run (`d6b47dd892a7`) vs 12-25 (`74f54b93ca8d`): signal 8 untestable 54 -> 65, signal 9 1 -> 17; 30 F-scores differ. Fifteen stocks lost signal 9; all lack filed fiscal-year revenue. Thirteen for reasons on record or fixed this morning (banks, APA, XOM, LHX, CPT, VMRK; DTE, XEL).
> - **One was a reader defect: AMZN.** Its 10-Q cash-flow statement carries trailing-twelve-month columns, so `NetIncomeLoss` has 340-380-day facts from 10-Qs; "the latest fiscal year" (latest end of any such fact, any form) became 2026-09-30, and its fiscal-year revenue, year before and three-years-back were all read at a date no year ended - empty. Same line in `pit_record.statement_fields`. The 12-09 read-back had filed AMZN under "spin-offs and recent listings" - corrected in that note.
> - **Rule and criteria committed before the first run** (`8dfaa0c`): the fiscal year is the latest end a **10-K** reported (the reader's own `_annual_report` test, applied to choosing the year); C1 within 5% of Yahoo's pre-outage figure, C2 no other stock moves, C3 the P3 bounds. Run (`6fce8d3`): controls K1-K3 exact; **one stock dated differently, AMZN; FY $716.924B = Yahoo's figure exactly; C1-C3 pass.** AMZN gains 3-year growth 11.7%, Beneish, operating leverage, Piotroski 4 -> 5; #470 -> #464; Spearman 1.0.
> - **Built** in `filed_revenue.py` and `pit_record.py` together (`latest_end(..., annual_report=True)` for `fy0`); `VERSION_TAG` -> `revenue:sec-filings:3`. New test (failed on the old code in both readers); AMZN added to the field-by-field sample. Ledger rerun `--jobs 4` + `report` (`pit_record.py` is a `RESULT_PATHS` file).
> 
> ### Evidence / research
> - Demonstrated defect plus an independent check (Yahoo's 2026-12-07 figure, equal to the dollar). Practice: a fiscal year is what the annual report (Form 10-K) reports; an XBRL fact's fiscal-period focus is `FY` only there. `research/2026-12-27-the-latest-fiscal-year.md`; `research/measurements/2026-12-27-fiscal-year-from-annual-reports.py` / `.json`.
> 
> ### Methodology changed
> - `METHODOLOGY_CHANGELOG.md` 2026-12-27 (13:00), "The filed-revenue reader's 'latest fiscal year' is one a 10-K reported". Input definition only. Exposure: Growth -0.0449 -> -0.0460, others within 0.0003 (from the measurement; `exposure_shift.py` needs a full run under the change - Monday's, together with the 06:00 change).
> 
> ### Tried and rejected
> - Changing Piotroski's raw-count rule (an untestable signal scores as a fail) for the stocks the switch leaves without fiscal-year revenue: it is the existing, deliberate missing-signal rule applied to more stocks, not a defect; no source read today argues for changing it. Not changed.
> 
> ### Set aside
> - 06:00 Next 1 (Monday's run: DTE/XEL revenue, NEE/SRE growth, tie columns, `exposure_shift.py`): needs that run. Add AMZN to it (below).
> - 06:00 Next 2 (Monday rotation; revenue-concepts note section 6): Monday's.
> - Why XOM's, LHX's and CPT's fiscal-year revenue is not read (XOM has no 340-380-day fact in the cache at all - looks like a cache gap): named in the new note's section 5, not examined.
> - Carried, unchanged: book value among mega-caps (a lab Friday's), `plan/industry-view.md` items 3, 6, 7 (owner's call), 9 (rule 5); fewer-words phase 4, the SEO three and universe phase 2 wait on the owner. **The CLI login ends 2026-12-30 20:32** - the owner's (`claude.cmd auth login`).
> 
> ### Next
> 1. **Monday 2026-12-28 02:00 run:** the 06:00 entry's Next 1, plus AMZN: fiscal-year revenue $716.9B, `revenue_cagr_3yr` ~11.7%, Beneish present, Piotroski 5. Then `scripts/exposure_shift.py` on the published revision before and after, numbers into both 2026-12-27 changelog entries.
> 2. XOM's missing 10-K facts in `data/sec/pit/facts.parquet` - a cache question before a concept question.

---

If a run says **refused by its publish gates** or **held back by its gates**, that is the safety
gates working: the live dashboard was left untouched rather than published with bad data.
`logs/` has the detail, and `ROLLBACK.md` covers undoing anything.

<!-- run-status {"date":"2026-12-25","published":true,"v":1} -->
