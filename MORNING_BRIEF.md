# Morning Brief - Wednesday 30 December 2026, 14:10

Written automatically after each run. Newest state only - the full
history is in `NIGHTLY_LOG.md`.

## Coming up, only you can do it: the Claude CLI login runs out 2026-12-30 20:32 (in 0 days)

The code sessions run through the Claude Code CLI on this PC, and its login
lasts about 30 days. When it runs out, every scheduled session fails within
seconds until you sign in again. Doing it early loses nothing - open a
terminal on the PC and run:

    claude.cmd auth login

## At a glance

| | |
|---|---|
| Data run (2 AM) | **completed** - last ran today |
| Code session (latest) | **completed** - last ran today |
| Dashboard data from | 2026-12-30 02:00 |
| Stocks scored | 498 |
| With a price | 498/498 |
| With an analyst target | 496/498 |
| Top 5 | APA, HST, EG, BBY, DXCM |
| Ranking's lean on growth | -0.052 (OUTSIDE the review's +-0.05 band; 2026-10-13 read -0.009) |
| Shipped to readers | 4 commit(s) changed what a reader sees, 5 methodology change(s), in the last 7 days |
| Evidence for weight changes | 6 of 8 needed at the 1m horizon (78 rows, but overlapping windows are not independent; 212 rows across all horizons), newest 1m run date 2026-11-27 (33 days ago, bound 40) |
| Context signals | up to 2 effective observations of 8 needed. Not enough for a t-statistic yet. |
| Inputs vs SEC filings | total assets 463/463 within 0.5%; operating cash flow 448/451 within 0.5%; net income 436/462 within 0.5%; market value 448/486 within 5%; 41 scored a quarter behind a filing over 30 days old; 1 with no filing in the cache for 165 days; filings cached 1 days ago - **see the ATTENTION note below** |
| Top 25, worth a look | HST (#2: net income 1.29x after-tax operating income); BBY (#4: a period behind its filings); DXCM (#5: operating cash flow 36% off the filing); CF (#6: net income 15% off the filing); EXPE (#9: equity 6.2% of assets); MU (#10: revenue 27% off the filing, a period behind its filings); ES (#11: a period behind its filings); PSX (#12: net income 1.28x after-tax operating income); HPQ (#25: a period behind its filings) |
| Data run timing | **19 min** total; slowest `fetch.tickers` 666 s, `fetch.retry` 119 s, `snapshot` 95 s; **34 tickers rate-limited** |
| Code-session login | **runs out 2026-12-30 20:32 (in 0 days)** |
| Context coverage | options usable 398/498 (100 quotes-closed) - insider from SEC 498/498 - earnings variability 439 |

## Coming up

Dates the project has committed to. A past-due line stays until the session that
does it deletes it from `COMING_UP` in `scripts/write_brief.py`.

- 2026-12-28 (**due 2 days ago - still listed**) - The ATM implied volatility's and the put skew's first one-month reading under our own construction (published 2026-11-26): the record counts own_mid readings only, from the 2026-11-27 log; the source's readings are excluded, not spliced. Also re-run `research/measurements/2026-11-26-own-iv-coverage-universe.py` and say whether ours still covers about 418 ATM IVs and 327 skews. `METHODOLOGY_CHANGELOG.md`
- 2026-12-31 (in 1 day) - The fiscal-year alignment's pre-written criterion on its first run (changelog 2026-12-30): `other_year` + `no_year` in the run's filed-revenue state equal `research/measurements/2026-12-30-yahoo-annual-column-dates.py --all` that day, and no other stock's Beneish, F-score or 3-year growth moved; record the exposure shift. `METHODOLOGY_CHANGELOG.md`

## Things that needed attention

- ATTENTION - CLI LOGIN EXPIRES 2026-12-30 20:32 (in 0 days) - after that every scheduled code session fails until the owner runs `claude.cmd auth login` in a terminal and signs in; doing it before then loses nothing.
- Could not read .claude.json to verify trust: Cannot convert the JSON string because a dictionary that was converted from the string contains the duplicated keys 'c:/dev/snowboardpro' and 'C:/dev/snowboardpro'.
- GATE 5 note: ENGINE CHANGED since run 9d7c659fdf20 was scored (factor_engine.py, filed_revenue.py, run_screener.py): this rehearsal shows the new page code on that run's old scores, so the next 02:00 run is the first to put the new scores before the claims gate. A page branch keyed on a new payload field needs a test that sets the field in the browser (prompts/nightly.md, section 4).

## What changed in the repo

- `ad80564 log: 2026-12-30 13:00 - final gate counts`
- `c051b60 research engine: ledger rerun after the factor_engine fetch edit (34 rows; every number unchanged, only the code hash)`
- `521f9b5 brief: the alignment's first-run check is due 2026-12-31`
- `96c1bdd log: 2026-12-30 13:00 - the fiscal-year proposal ACCEPTED, amended (18 stocks)`
- `78baff2 filed revenue: the published-page test accepts the dated year sentences (is_page_sentence); inventory`
- `4d611c2 methodology: a filed fiscal-year revenue is read for the year the run's other annual lines are on (proposal ACCEPTED, amended: 18 stocks, not 1)`
- `b29de64 wip: read the filed fiscal year the run's other annual lines are on (_stmt_date_annual)`
- `d4bdcb1 brief: code session 2026-12-30`
- `4d78313 log: 2026-12-30 synthesis - the filings reader read together; CLX's 10-K missing from the SEC record; a year-alignment proposal OPEN`
- `91970d6 research: the fiscal-year alignment proposal moves to its own note (the synthesis note is cited by the changelog, so it may not read OPEN)`
- `ba6aba1 inventory: the fiscal-year-but-no-twelve-months sentence in kpis.revenue_source.left_out`
- `a19d27b changelog: SYY and XOM confirmed on the 12-30 page; the 12-10 switch read back by the 12-30 synthesis`
- `7b8273e research: synthesis 2026-12-30 - the filings reader as it has grown (four rules read together; CLX's 10-K missing from the SEC record; a year-alignment proposal OPEN)`
- `b4c5bf1 wip: measurement - CLX's EV/sales card with the regenerated revenue_source`
- `25515ab filed revenue: a stock with a fiscal year but no twelve months says why EV/sales is empty (CLX, FERG, SKYD)`

## The session's own account

> 2026-12-30 (13:00) - QUEUE: the 06:00 session's fiscal-year proposal decided - ACCEPTED, amended. It was 18 stocks, not 1: 17 have a newer 10-K that Yahoo's annual statement has not caught up with. The filed year read is now the year of the run's other annual lines
> 
> **Health (rule 8, all five):** last code session ran? yes - `logs/nightly-2026-12-30_060000.log` (completed). Data loop published? yes - `logs/datarun-2026-12-30_020001.log` (completed; HEALTH: PASS). Evidence base at `1m`: **78 rows, newest 2026-11-27 (33 days ago, bound 40), 6 effective of 8.** Priority 0: `allow_auto_apply` **false**. Top open roadmap item: **0.13, The Factor Lab** (opened 2026-10-12, **79 days**; standing programme, last advanced **12 days** ago, bound 21 - not late); also open: 0.14, 77 days. Shipped to readers: 3 commits, 4 methodology changes, in the last 7 days. No branch held back.
> **Tests:** baseline from the 06:00 entry and the runner (4,990 passed / 9 skipped / 0 failed); after my change, before the ledger rerun: 4,996 passed / 9 skipped / **1 failed** - `test_ledger_is_level_with_the_code[code_hash]`, which my `factor_engine.py` edit staled, as CLAUDE.md priority 3 says any edit does. Rerun with `scripts/rerun_experiments.py --jobs 4` this session (34 rows, about 18 minutes): **every number is unchanged**; only the run count and code hash moved in `RESULTS.md`, and `summary.json` is untouched. **Final: 4,997 passed / 9 skipped / 0 failed** (4:44). Gate 5 passed again on the final tree. Gate 4 clean; no page or payload file in the diff (gate 3). `node --check` is refused by this session's tool guard, so the runner's gate 3 is the parse. Gate 2 dry run passed. Gate 5 `rehearse_publish.py --changed-since main` PASSED (only `dashboard_data.js` differs; it prints ENGINE CHANGED, handled below).
> **Owner queue / rotation:** `git stash list` empty; no owner marker. One open proposal on arrival, written by the 06:00 session: `research/2026-12-30-filed-and-yahoo-fiscal-years.md`. Deciding it was this session's first job and its Next 1, so I took it. Owner items unchanged (they wait on the owner or on data). **The CLI login ends today at 20:32**: renewing it is the owner's (interactive), and the brief says so.
> 
> ### Did
> - **Decided the proposal: ACCEPTED, amended** (note section "Decided"). The proposal found one mixed stock (CLX) through Yahoo's `nextFiscalYearEnd`, which is Yahoo's calendar, not the column it serves. I asked Yahoo for every stock's annual column itself (`research/measurements/2026-12-30-yahoo-annual-column-dates.py --all`):
>   - **18 of 501 differ by more than 10 days.** One is CLX: Yahoo is a year ahead, because the SEC's record omits its fiscal-2026 10-K. **The other 17 go the other way**: A, ADI, AMAT, AVGO, BDX, CIEN, COO, COR, DE, HPE, HPQ, HRL, J, KEYS, NDSN, RJF and SNPS, all September or October year-ends. Each one's 10-K is filed, but Yahoo's annual statement still ends a year earlier.
>   - Yahoo's `_ni_a0` for all 18 is unchanged since the 12-07 run.
>   - The proposal's one-way rule would have caught 1 of the 18. CCL, LEN and ADBE are confirmed on the same year in both sources.
>   - So Beneish, the F-score's gross-margin and turnover signals, and operating leverage were mixing the 10-K year with the year before. AVGO's latest filed revenue was 66.8% above the Yahoo figure for the year its other lines are on.
> - **Amended the rule: read the matching filed year, rather than empty the fields.** For 14 of the 17, the filed revenue for Yahoo's year equals what Yahoo itself served for that year on 12-07, to the dollar. DE, BDX and RJF differ by about the same share in both years (`2026-12-30-aligned-year-against-yahoo.py`). The rule therefore reproduces the definition the switch replaced. Only where no 10-K reports Yahoo's year (CLX) are the fiscal-year fields emptied, as proposed.
> - **Built:**
>   - The fetch records `_stmt_date_annual`: the period end of the column every `col=0` annual line reads, by the same `_populated_columns` rule. It is provenance only; a test checks that `compute_metrics` never reads it and that it has no point-in-time class.
>   - `filed_revenue.annual_year` / `year_mismatches`. The run's state carries `other_year` and `no_year`, and `run_screener` prints both.
>   - Two dated sentences, `OTHER_YEAR_NOTE` and `NO_YEAR_NOTE`, on the stock's revenue rows and in Data provenance. CLX's sentence becomes the twelve-month lead plus `NO_YEAR_NOTE`, in place of 06:00's "read the latest full one those filings report", which is no longer true for it.
>   - Claim `drilldown.filed_revenue_year`. `VERSION_TAG` moves to `:4`, and the changelog entry is dated today for the continuity override.
>   - A record without the date (an older fetch) is read exactly as before.
> - **Effect on the 12-30 run's own inputs** (`2026-12-30-year-alignment-effect.py`):
>   - The fiscal-year fields move for exactly those 18 stocks; no twelve-month or quarter field moves.
>   - Beneish moves for 16, and CLX's goes empty. The F-score moves by one for 10 (CLX 4 -> 3, its value before the switch). 3-year growth moves for all 18 (AVGO 43.8% -> 24.4% a year).
>   - No other stock's metrics move. That is the pre-written criterion, written into the changelog before the first run.
> - **ENGINE CHANGED, handled.** The rehearsal regenerates from a run scored before the change, so I grepped for tests asserting the old behaviour. `test_filed_revenue_wiring.py::test_the_published_page_states_a_source_its_run_used` accepted only the four fixed sentences. It would have failed the 02:00 claims gate on the first dated sentence. It now uses `filed_revenue.is_page_sentence`, which my new test holds to exactly what `page_state` can write.
> 
> ### Evidence / research
> - Measured, three scripts in `research/measurements/` (Yahoo read live on 2026-12-30, so the outputs are dated observations), plus the archived 12-07 and 12-30 raw fetches. Method: Beneish (1999) and Piotroski (2000) define every index as one fiscal year against the year before, from the same statements; the repo's existing notes cite both. No new literature: this is a defect fix decided by a second reader.
> 
> ### Methodology changed
> - `METHODOLOGY_CHANGELOG.md` 2026-12-30: "a filed fiscal-year revenue is read for the year the run's other annual lines are on". Composite and exposure shift not measured before the first run under the rule (see Next).
> 
> ### Tried and rejected
> - **The proposal as written** (empty when the filed year is more than 10 days *before* Yahoo's): it catches 1 of 18, and for the 17 it misses, emptying would cost Beneish and 3-year growth the pre-outage screener had.
> - **Emptying in both directions:** it is strictly worse than reading the matching year where a 10-K reports it, because that year reproduces Yahoo's own figure for 14 of 17.
> 
> ### Set aside
> - 06:00 Next 2 (check on the 12-31 page that CLX, FERG, SKYD and BNY carry the twelve-month sentence): superseded for CLX, which now carries the twelve-month lead plus `NO_YEAR_NOTE`. FERG, SKYD and BNY are unchanged. The check folds into Next 1.
> - Carried, unchanged: book value among mega-caps (a lab Friday's); `plan/industry-view.md` items 3, 6 and 7 (owner's call) and 9 (rule 5); fewer-words phase 4, the SEO three and universe phase 2 wait on the owner. The CLI login renewal is the owner's (ends 20:32 today).
> 
> ### Next
> 1. **On the 2026-12-31 02:00 run, check the pre-written criterion.** `factor_engine_stats.filed_revenue` `other_year` + `no_year` must equal `2026-12-30-yahoo-annual-column-dates.py --all` run that day. No other stock's Beneish, F-score or 3-year growth may differ from the old rule on the same inputs (`2026-12-30-year-alignment-effect.py`). Then record `scripts/exposure_shift.py` under the changelog entry, and open AVGO's and CLX's sheets at 1440 and 375px.
> 2. **Is Yahoo's annual statement frozen?** None of the 17 has updated, including BDX, COR and RJF, whose 10-Ks were filed in November. If it stays frozen into February, every December year-end joins `other_year` as its 10-K arrives. The rule handles that, but the brief should say how many stocks are a year behind. Consider a daily count beside the revenue-switch line.

---

If a run says **refused by its publish gates** or **held back by its gates**, that is the safety
gates working: the live dashboard was left untouched rather than published with bad data.
`logs/` has the detail, and `ROLLBACK.md` covers undoing anything.

<!-- run-status {"date":"2026-12-30","published":true,"v":1} -->
