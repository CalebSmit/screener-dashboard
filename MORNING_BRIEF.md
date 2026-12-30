# Morning Brief - Wednesday 30 December 2026, 07:00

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
| Shipped to readers | 3 commit(s) changed what a reader sees, 4 methodology change(s), in the last 7 days |
| Evidence for weight changes | 6 of 8 needed at the 1m horizon (78 rows, but overlapping windows are not independent; 212 rows across all horizons), newest 1m run date 2026-11-27 (33 days ago, bound 40) |
| Context signals | up to 2 effective observations of 8 needed. Not enough for a t-statistic yet. |
| Inputs vs SEC filings | total assets 463/463 within 0.5%; operating cash flow 448/451 within 0.5%; net income 436/462 within 0.5%; market value 448/486 within 5%; 41 scored a quarter behind a filing over 30 days old; 1 with no filing in the cache for 165 days; filings cached 1 days ago - **see the ATTENTION note below** |
| Top 25, worth a look | HST (#2: net income 1.29x after-tax operating income); BBY (#4: a period behind its filings); DXCM (#5: operating cash flow 36% off the filing); CF (#6: net income 15% off the filing); EXPE (#9: equity 6.2% of assets); MU (#10: revenue 27% off the filing, a period behind its filings); ES (#11: a period behind its filings); PSX (#12: net income 1.28x after-tax operating income); HPQ (#25: a period behind its filings) |
| Data run timing | **19 min** total; slowest `fetch.tickers` 666 s, `fetch.retry` 119 s, `snapshot` 95 s; **34 tickers rate-limited** |
| Code-session login | **runs out 2026-12-30 20:32 (in 0 days)** |
| Context coverage | options usable 398/498 (100 quotes-closed) - insider from SEC 498/498 - earnings variability 439 |

## Waiting for a decision

A session researched these, proposed a change and left it for review. The next
session decides and records why; you can also answer in `OWNER_FOCUS.md`.

- **record the date of Yahoo's annual statement column in the fetch (`_stmt_date_annual`, display and provenance only) and, while the revenue switch is on, leave a stock's filed fiscal-year revenue...** - open today - `research/2026-12-30-filed-and-yahoo-fiscal-years.md`

## Coming up

Dates the project has committed to. A past-due line stays until the session that
does it deletes it from `COMING_UP` in `scripts/write_brief.py`.

- 2026-12-28 (**due 2 days ago - still listed**) - The ATM implied volatility's and the put skew's first one-month reading under our own construction (published 2026-11-26): the record counts own_mid readings only, from the 2026-11-27 log; the source's readings are excluded, not spliced. Also re-run `research/measurements/2026-11-26-own-iv-coverage-universe.py` and say whether ours still covers about 418 ATM IVs and 327 skews. `METHODOLOGY_CHANGELOG.md`

## Things that needed attention

- ATTENTION - CLI LOGIN EXPIRES 2026-12-30 20:32 (in 0 days) - after that every scheduled code session fails until the owner runs `claude.cmd auth login` in a terminal and signs in; doing it before then loses nothing.
- Could not read .claude.json to verify trust: Cannot convert the JSON string because a dictionary that was converted from the string contains the duplicated keys 'c:/dev/snowboardpro' and 'C:/dev/snowboardpro'.
- GATE 5 note: ENGINE CHANGED since run 9d7c659fdf20 was scored (filed_revenue.py): this rehearsal shows the new page code on that run's old scores, so the next 02:00 run is the first to put the new scores before the claims gate. A page branch keyed on a new payload field needs a test that sets the field in the browser (prompts/nightly.md, section 4).

## What changed in the repo

- `4d78313 log: 2026-12-30 synthesis - the filings reader read together; CLX's 10-K missing from the SEC record; a year-alignment proposal OPEN`
- `91970d6 research: the fiscal-year alignment proposal moves to its own note (the synthesis note is cited by the changelog, so it may not read OPEN)`
- `ba6aba1 inventory: the fiscal-year-but-no-twelve-months sentence in kpis.revenue_source.left_out`
- `a19d27b changelog: SYY and XOM confirmed on the 12-30 page; the 12-10 switch read back by the 12-30 synthesis`
- `7b8273e research: synthesis 2026-12-30 - the filings reader as it has grown (four rules read together; CLX's 10-K missing from the SEC record; a year-alignment proposal OPEN)`
- `b4c5bf1 wip: measurement - CLX's EV/sales card with the regenerated revenue_source`
- `25515ab filed revenue: a stock with a fiscal year but no twelve months says why EV/sales is empty (CLX, FERG, SKYD)`
- `0f72126 brief: data run 2026-12-30`
- `a1a7422 data: screener run 2026-12-30 - 498 scored, top: APA HST EG BBY DXCM`
- `79e55f2 brief: code session 2026-12-29-midday`
- `318b097 log: 2026-12-29 13:00 - held branch merged, XOM read with its predecessor registrant`
- `e390262 XOM read with its predecessor registrant (Exxon Mobil Corp, CIK 34088): the 12-22 refusal's reopening condition met by SYY; cache repaired and checked to the dollar`
- `1545f49 test: the slow-payload page test releases a late request and reports the page's state if it times out`
- `3e95a8f brief: code session 2026-12-29`
- `af507be SYY's filings followed to its predecessor registrant: note, changelog, cache repaired; the 12-27 changes confirmed on the page`

## The session's own account

> 2026-12-30 - SYNTHESIS: the four filed-revenue changes since 12-16 read together on the first page carrying all of them. SYY and XOM confirmed; CLX's fiscal-2026 10-K found missing from the SEC's own record; three stocks' empty EV/sales now say why; a fiscal-year alignment proposal OPEN
> 
> **Health (rule 8, all five):** last code session ran? yes - `logs/nightly-2026-12-29_130000-midday.log` (completed). Data loop published? yes - `logs/datarun-2026-12-30_020001.log` (completed; HEALTH: PASS). Evidence base at `1m`: **78 rows, newest 2026-11-27 (33 days ago, bound 40), 6 effective of 8.** Priority 0: `allow_auto_apply` **false**. Top open roadmap item: **0.13, The Factor Lab** (opened 2026-10-12, **79 days**; standing programme, last advanced **12 days** ago, bound 21 - not late); also open: 0.14, 77 days. Shipped to readers: 3 commits, 4 methodology changes, in the last 7 days. No branch held back.
> **Tests:** baseline 4,988 passed / 9 skipped / 0 failed; after **4,990 passed / 9 skipped / 0 failed** (4:35). Gate 2 dry run passed. Gate 5 `rehearse_publish.py --changed-since main` PASSED twice (page tests, claims gate, files restored byte for byte; only `dashboard_data.js` differs in the rehearsal, in `kpis.revenue_source.left_out`). Gate 3: no page or payload file in the diff. Gate 4 clean.
> **Owner queue / rotation:** `git stash list` empty; no owner marker; no open proposal on arrival. Owner items unchanged (they wait on the owner or on data). Took the rotation's synthesis. Its subject is every changelog entry since the 12-16 synthesis (12-23's was given away): the utility concept (12-27), the 10-K dating rule (12-27 13:00), and Sysco's and XOM's predecessor registrants (12-29 x2). Yesterday's Next 1 (confirm SYY/XOM on this run) was part of it. **The CLI login ends today, 2026-12-30 20:32.** Renewing it is the owner's (`claude.cmd auth login`, interactive). The brief says so at the top. Every scheduled code session after 20:32 fails until it is done.
> 
> ### Did
> - **Confirmed both 12-29 entries on the page** (`a1a7422` against `4fdba2e` and `97954b0`). SYY's six revenue-fed figures equal the 12-25 page's; only EV/sales moved, with the price. Rank #279 -> #218 (12-29) -> **#265**. XOM's EV/sales is 1.747, 3-year growth -7.05% a year and Beneish -2.711 (predicted 1.68 / -7.1% / -2.71 on the 12-22 prices); rank 221 -> **215**. Both have left `left_out`. The brief's filings line names one stock with no filing for 165 days (Citigroup). Written under each changelog entry.
> - **The defensibility feature worked.** On 12-29 Sysco's "+50 places" carried the input-churn caveat ("7 of the metrics behind this score ... cannot be now ... part of the move measures the change in inputs"). Today it does not, because its inputs are whole again (`2026-12-30-registry-moves-on-the-page.py`).
> - **Found: three stocks with an empty EV/sales and no reason on the page** - CLX, FERG and SKYD. Each has a filed fiscal-year revenue but no twelve-month one, and the 12-11 sentence names only a stock with neither. Why, read from the cache:
>   - FERG: a fiscal-year change (no full year after 2025-07-31; calendar quarters since).
>   - SKYD: a successor's 145-day first period after a combination.
>   - **CLX: its fiscal-2026 10-K is missing from the SEC's companyfacts record.** Asked the SEC directly: the submissions record lists it (filed 2026-08-07, accession 0000021076-26-000034), and companyfacts carries every other Clorox filing since 2025-06 and not that one.
>   - **Fixed (display):** `filed_revenue.NO_TWELVE_MONTHS_NOTE` / `without_twelve_months`, built from the run's own figures. It says EV/sales and operating margin are empty because they divide by the twelve months, and that fiscal-year figures read the latest full year the filings report. A test checks against the engine that exactly those two revenue metrics need the twelve months. Registered in claim `drilldown.filed_revenue_guarded`.
>   - On this run the sentence names CLX, FERG, SKYD and BNY. BNY's EV/sales was already empty under the bank rule, as with the 12-11 sentence for FITB, RF and TFC.
>   - **Seen in a browser** (`2026-12-30-look-at-clx-ev-sales.py`, the published payload with the regenerated `revenue_source`, CLX at 1440 and 375px). Data provenance's revenue paragraph ends with the new sentence at both widths. The EV/sales row reads "no data", and its card (rendered with the page's own `metricDetailHtml`; my click did not open it in the harness) ends with the sentence where it had ended at the generic source note. Words: the sentence is 39 words, on four stocks' revenue rows and provenance only; nothing on any other page changed.
> - **Found: the filed and Yahoo fiscal years are assumed equal and never checked.** Beneish, Piotroski's two revenue signals and the fragment guard all put a filed fiscal-year revenue beside Yahoo's annual lines. I compared the reader's year with Yahoo's `nextFiscalYearEnd` minus one year: 6 of 497 stocks differ (`2026-12-30-filed-vs-yahoo-fiscal-year.py`).
>   - CCL, LEN and ADBE: November years whose 10-Ks are not due yet. Not a mismatch; ADBE's Beneish is unchanged across the switch.
>   - FERG and SKYD: Beneish unchanged across the switch, so both sources are on the same year.
>   - **CLX is a real mix.** Yahoo's annual lines are fiscal 2026; the filed revenue is fiscal 2025 against 2024. Beneish is -2.456 as scored, -2.424 with one year's revenue (`2026-12-30-clx-beneish-inputs.py`, from the archived 11-30 raw fetch). Its 3-year growth is a year old, and its F-score went 3 -> 4. At most 1.35 composite points, at #437: of its +7.3 since 11-30, Momentum is +5.6.
>   - **Not built** - one stock, and it needs an engine change the rehearsal cannot see. Written as a proposal for a second reader: `research/2026-12-30-filed-and-yahoo-fiscal-years.md`, **Proposal status: OPEN**, with a pre-written criterion.
> - **Checked and found nothing to change:**
>   - ROIC also reads the twelve months (its 2% operating-cash allowance), but the 50% cap binds: CLX 0.1429 -> 0.1443 and FERG 0.1572 -> 0.1599, with a new quarter inside those moves.
>   - The 12-16 note's two reopening conditions for the share rule are not met: non-financial stocks without Beneish 10 -> **6**, and none within 0.77 points of the top-25 cut.
>   - Production's and backtest v2's two predecessor tables are the 12-22 design, with one admission rule.
> - **One transferable rule** (note section 4d). The Clorox gap was recorded on 11-18 as "not followed further", correctly then, because no weighted metric read that cache. The 12-10 switch made it a scored reader, and nobody re-read the gap list. When a module becomes a scored reader of a data source, re-read that source's known gaps.
> - Note: `research/2026-12-30-synthesis-the-filings-reader-as-it-has-grown.md` (the four rules read together; per-category implications; coherent, and more so than on 12-16). `plan/dashboard-inventory.md` updated.
> 
> ### Evidence / research
> - The SEC's own records for Clorox (submissions and companyfacts, CIK 21076, read 2026-12-30 through `insider_activity.Edgar`, a second apart). Published pages `7c8431b` (the last on Yahoo's revenue), `4fdba2e`, `97954b0` and `a1a7422`; the archived 11-30 raw fetch; and this run's `00_filed_revenue`. No literature: this was a synthesis of measured state, and no methodology changed.
> 
> ### Methodology changed
> - None. The changelog gains confirmations under both 12-29 entries and a "Read back 2026-12-30" under the 12-10 switch entry. The new sentence is display: no weight, formula, input or threshold moved, and the rehearsal shows only `kpis.revenue_source.left_out` changing.
> 
> ### Tried and rejected
> - **Reading CLX's missing 10-K from the filing's own XBRL instance.** It would close the gap at the source, but it is a new parser of a new format in production for two companies (CLX, and Citigroup's 10-Qs). It reopens if the SEC's record omits a third.
> - **Making the left-out sentences bank-aware** (silent for BNY and FITB): true as written; cosmetic.
> - **Building the year-alignment rule today:** the author of a proposal does not decide it (section 3 of the prompt). It is also one stock.
> 
> ### Set aside
> - 12-29 13:00 Next 1: done (above). Next 2 (the slow-payload test): it did not fail in today's three full suites; nothing to read.
> - 12-29 06:00 owner-run Next 3 (an "at rest" wait for browser tests acting right after a load): not started; nothing failed today in that shape.
> - Carried, unchanged: book value among mega-caps (a lab Friday's); `plan/industry-view.md` items 3, 6, 7 (owner's call) and 9 (rule 5); fewer-words phase 4, the SEO three and universe phase 2 wait on the owner. **CLI login: ends today 20:32, the owner's to renew.**
> 
> ### Next
> ...

---

If a run says **refused by its publish gates** or **held back by its gates**, that is the safety
gates working: the live dashboard was left untouched rather than published with bad data.
`logs/` has the detail, and `ROLLBACK.md` covers undoing anything.

<!-- run-status {"date":"2026-12-30","published":true,"v":1} -->
