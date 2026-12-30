# Morning Brief - Wednesday 30 December 2026, 02:26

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
| Shipped to readers | 4 commit(s) changed what a reader sees, 4 methodology change(s), in the last 7 days |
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

## Things that needed attention

- ATTENTION - CLI LOGIN EXPIRES 2026-12-30 20:32 (in 0 days) - after that every scheduled code session fails until the owner runs `claude.cmd auth login` in a terminal and signs in; doing it before then loses nothing.
- Could not read .claude.json to verify trust: Cannot convert the JSON string because a dictionary that was converted from the string contains the duplicated keys 'c:/dev/snowboardpro' and 'C:/dev/snowboardpro'.
- GATE 5 note: ENGINE CHANGED since run f2a81806952d was scored (sec_fundamentals.py): this rehearsal shows the new page code on that run's old scores, so the next 02:00 run is the first to put the new scores before the claims gate. A page branch keyed on a new payload field needs a test that sets the field in the browser (prompts/nightly.md, section 4).

## What changed in the repo

- `a1a7422 data: screener run 2026-12-30 - 498 scored, top: APA HST EG BBY DXCM`
- `79e55f2 brief: code session 2026-12-29-midday`
- `318b097 log: 2026-12-29 13:00 - held branch merged, XOM read with its predecessor registrant`
- `e390262 XOM read with its predecessor registrant (Exxon Mobil Corp, CIK 34088): the 12-22 refusal's reopening condition met by SYY; cache repaired and checked to the dollar`
- `1545f49 test: the slow-payload page test releases a late request and reports the page's state if it times out`
- `3e95a8f brief: code session 2026-12-29`
- `af507be SYY's filings followed to its predecessor registrant: note, changelog, cache repaired; the 12-27 changes confirmed on the page`
- `77bdd50 wip: the SEC refresh reads a successor registrant's predecessor (SYY -> Sysco Corp), and names a ticker with no reports`
- `e42b225 log: 2026-12-29 owner-run - after the merge: the 01:04 data run published`
- `8445375 brief: data run 2026-12-29`
- `97954b0 data: screener run 2026-12-29 - 498 scored, top: APA HST EG BBY CF`
- `8094203 log: 2026-12-29 owner-run - both loops stood down all of 12-28 on an unpushed merge; repaired, push now retries; lab test race fixed`
- `a5de516 lab test: wait for the chart to stop being redrawn before tapping it`
- `01ba2e0 code loop: a push to main that fails is retried, and one that never lands takes its merge back`
- `943ec66 brief: data run 2026-12-29`

## The session's own account

> 2026-12-29 (13:00) - QUEUE: the morning's held-back branch merged (its gate failure did not reproduce; the test now reports its state if it recurs), and XOM read with its predecessor registrant - the 12-22 refusal's own reopening condition, met by SYY this morning
> 
> **Health (rule 8, all five):** last code session ran? **held back by its gates** - `logs/nightly-2026-12-29_060000.log` (gate 1: one browser test timed out; work kept on `origin/nightly/2026-12-29`). Data loop published? yes - `logs/datarun-2026-12-29_010404.log` (completed; HEALTH: PASS). Evidence base at `1m`: **78 rows, newest 2026-11-27 (32 days ago, bound 40), 6 effective of 8.** Priority 0: `allow_auto_apply` **false**. Top open roadmap item: **0.13, The Factor Lab** (opened 2026-10-12, **78 days**; standing programme, last advanced **11 days** ago, bound 21); also open: 0.14, 76 days. Shipped to readers: 5 commits, 2 methodology changes, in the last 7 days. **Held back:** `origin/nightly/2026-12-29` (2 commits) - merged into this branch, below.
> **Tests:** baseline (runner, main) 4,978 passed / 13 skipped; after merging the held branch 4,984 / 13; after my work **4,984 passed / 13 skipped / 0 failed** (4:41). Gate 2 DRY-RUN PASSED. Gate 5 `rehearse_publish.py --changed-since origin/main` PASSED (page tests, claims gate, files restored byte for byte; `ENGINE CHANGED` expected - `sec_fundamentals.py`, no payload field new, the tests naming XOM read no left-out list). Gate 3: no page or payload file in my diff. Gate 4 clean.
> **Owner queue / rotation:** `git stash list` empty; no owner marker; no open proposal. Owner items unchanged (waiting on the owner or on data, per the 06:00 entry). Took the held-back branch first (the prompt's rule), then the 06:00 entry's Next 2 (XOM, LHX, CPT in `revenue_source.left_out`). Next 1 is for tomorrow's run. Lab not late (11 days, bound 21).
> 
> ### Did
> - **The held-back branch.** The 06:00 gate 1 failed on one test, `tests/test_page_shell.py::test_a_slow_payload_is_said_to_be_loading_and_the_note_leaves_when_it_lands`. Its traceback (`logs/nightly-2026-12-29_060000.gate1.txt`): `Page.wait_for_function: Timeout 30000ms exceeded` waiting for the first ranking row, *after* the held `dashboard_data.js` request had been released. **Did not reproduce:** alone it passes in 6 s; with the branch merged the full parallel suite passed 4,984 / 13; and a probe of the same steps made 33 page loads (9 idle, 24 while the suite ran), each with **exactly one** payload request, every one drawing the rankings 0.2 s after the release. I had suspected the page's `<link rel="preload">` beside its `<script>` making a second request that the test would hold forever; the probe found no second request. Cause unknown, with that evidence. So the test now **releases any request that arrives after the release, and counts it**, and on a timeout fails with the page's state (readyState, whether `SCREENER_DATA` or `SCREENER_DATA_FAILED` is set, the row count, any failure note, the late requests). If it recurs, the gate's transcript holds the cause. Commit `1545f49`. Merged `origin/nightly/2026-12-29` (no conflicts).
> - **XOM's revenue, by the refusal's own rule.** Every switched page since 12-10 has scored XOM without EV/sales, revenue growth, 3-year growth or Beneish. A fix through backtest v2's side file was REFUSED on 12-22 on *ownership*, with a written reopening condition: a second established company losing its annual filings to a reorganisation while the filings route is on, "then production should own the former-CIK fetch itself, refreshed with `facts.parquet`". Sysco was that company at 06:00, and the morning built exactly that fetch (`sec_fundamentals.PREDECESSOR_REGISTRANTS`). So I added **`"XOM": 34088`**, from the SEC's submissions records (`research/measurements/2026-12-29-syy-cik-probe.py 2115436 34088`). ExxonMobil Holdings (2115436) has filed only the 10-Qs to 2026-06-30 (filed 08-03) and 2026-09-30; Exxon Mobil Corp (34088) filed every report before them, the FY2025 10-K on 2026-02-18 among them. This does not touch the side file, and its production-path guard is unchanged.
> - **Applied to the cache (rule 11).** The morning's install script now takes a ticker. For a ticker the cache already holds, it checks that ticker's rows equal today's record of the listed registrant (162 = 162) and appends only the predecessor's rows. It appended 4,879 facts (newest filed 2026-05-04): 2,445,772 -> 2,450,651 rows, every existing row asserted unchanged. A copy of the cache before the append is at `%LOCALAPPDATA%\facts.parquet.bak-2026-12-29-xom`.
> - **Checked against an independent route:** `research/measurements/2026-12-29-xom-filed-revenue-check.py`. The reader now gives XOM FY2025 $332.238B, FY2024 $349.585B, FY2022 $413.680B and twelve months to 2026-09-30 $396.627B, **all equal to the dollar** to what the 12-22 note measured from the side file. SYY's fields were unchanged.
> - Record: the 12-22 note gains section 5 (reopened by its condition and resolved; the refusal stands as a decision about the side file). Changelog entry 2026-12-29 "ExxonMobil read with its predecessor registrant too". `CLAUDE.md` 0.14's new line names XOM. The brief's 2027-03-02 XOM item is reworded: check that the page shows the new 10-K's figures, and that XOM and SYY are not left out.
> 
> ### Evidence / research
> - A documented gap on the live page; the SEC's own submissions records for both CIKs; a pre-registered reopening condition (`research/2026-12-22-xom-revenue-under-its-former-registrant.md` section 4); and an independent measurement of the same figures (that note, section 2), matched to the dollar.
> 
> ### Methodology changed
> - `METHODOLOGY_CHANGELOG.md` 2026-12-29, "Data source: ExxonMobil read with its predecessor registrant too (the second entry)". It is an input source; no weight, formula or threshold changed. The expected effect is the 12-22 offline re-score: rank 230 -> 218, no top-25 change, every exposure within 0.0003.
> 
> ### Tried and rejected
> - Treating the gate failure as the preload's double request: measured, no second request in 33 loads, so I did not claim it as the cause.
> - LHX and CPT (the rest of Next 2): their causes are on record and are not a registrant move. LHX's 10-K tags FY2025 revenue on a 90-day period, which the SEC's own record confirms, so the cache is faithful (12-22 entry). CPT's filed revenue line is smaller than its own profit, and the fragment guard is not re-tuned (CLAUDE.md, "Revenue when Yahoo serves none"). APA, still #1, files no us-gaap revenue concept since 2021 (12-26 note). Nothing to fix in the cache for any of them.
> 
> ### Set aside
> - 06:00 Next 1 (confirm SYY on the 2026-12-30 02:00 run): it needs the run. Tomorrow's 06:00 session should confirm XOM the same way.
> - Owner-run Next 3 (an "at rest" wait for every browser test that acts on a chart or row right after a load): not started. Today's failure was not that shape: it waits for a condition after a route release.
> - Carried, unchanged: book value among mega-caps (a lab Friday's); `plan/industry-view.md` items 3, 6, 7 (owner's call) and 9 (rule 5); fewer-words phase 4, the SEO three and universe phase 2 wait on the owner. **The CLI login ends 2026-12-30 20:32**. Renewing it is the owner's (`claude.cmd auth login`), and every scheduled code session after that fails until it is done.
> 
> ### Next
> 1. **2026-12-30 02:00 run:** SYY and **XOM** both have revenue metrics and have left `revenue_source.left_out`; XOM near #218 (re-score), SYY near #279, each moved only by prices; the three cache-premise skips pass again. If the weekly SEC refresh runs first, its log should say "2 companies read with their predecessor registrant: SYY XOM".
> 2. If `test_a_slow_payload...` fails again, read the state its message prints before anything else.

---

If a run says **refused by its publish gates** or **held back by its gates**, that is the safety
gates working: the live dashboard was left untouched rather than published with bad data.
`logs/` has the detail, and `ROLLBACK.md` covers undoing anything.

<!-- run-status {"date":"2026-12-30","published":true,"v":1} -->
