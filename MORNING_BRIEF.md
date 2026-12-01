# Morning Brief - Tuesday 01 December 2026, 06:40

Written automatically after each run. Newest state only - the full
history is in `NIGHTLY_LOG.md`.

## Coming up, only you can do it: the Claude CLI login runs out 2026-12-03 09:01 (in 2 days)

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
| Dashboard data from | 2026-12-01 02:00 |
| Stocks scored | 499 |
| With a price | 499/499 |
| With an analyst target | 497/499 |
| Top 5 | EXPE, APA, VLO, SNDK, EG |
| Ranking's lean on growth | -0.005 (within the review's +-0.05 band; 2026-10-13 read -0.009) |
| Shipped to readers | 19 commit(s) changed what a reader sees, 1 methodology change(s), in the last 7 days |
| Evidence for weight changes | 6 of 8 needed at the 1m horizon (62 rows, but overlapping windows are not independent; 156 rows across all horizons), newest 1m run date 2026-10-30 (32 days ago, bound 40) |
| Context signals | up to 1 effective observations of 8 needed. Not enough for a t-statistic yet. |
| Inputs vs SEC filings | total assets 459/459 within 0.5%; operating cash flow 445/446 within 0.5%; net income 433/457 within 0.5%; market value 452/487 within 5%; 22 scored a quarter behind a filing over 30 days old; 1 with no filing in the cache for 165 days; filings cached 5 days ago - **see the ATTENTION note below** |
| Top 25, worth a look | EXPE (#1: equity 6.2% of assets); HST (#6: net income 1.29x after-tax operating income); PSX (#9: net income 1.28x after-tax operating income); DXCM (#11: operating cash flow 36% off the filing); CF (#17: net income 15% off the filing); TPR (#23: equity 5.2% of assets); ES (#24: a period behind its filings) |
| Data run timing | **22 min** total; slowest `fetch.tickers` 661 s, `snapshot` 169 s, `fetch.retry` 126 s; **36 tickers rate-limited** |
| Code-session login | **runs out 2026-12-03 09:01 (in 2 days)** |
| Context coverage | options usable 451/499 (48 quotes-closed) - insider from SEC 499/499 - earnings variability 440 |

## Coming up

Dates the project has committed to. A past-due line stays until the session that
does it deletes it from `COMING_UP` in `scripts/write_brief.py`.

- 2026-12-04 (in 3 days) - The expected move's first one-month reading: readings before 2026-11-04 recorded no price and are excluded, not spliced. (The ATM volatility and the skew restart under our own construction from the 2026-11-27 log - see 2026-12-28.) `METHODOLOGY_CHANGELOG.md`
- 2026-12-15 (in 14 days) - Decide the year-to-date-column proposal (score a stock on the filed twelve months when its operating cash flow provably counts part of a year twice): re-run `research/measurements/2026-11-17-ytd-signature-history.py`; section 7's four conditions were written before any further page was read. Its status line reads WAITING, not OPEN, until then. `research/2026-11-17-ytd-in-a-quarterly-column.md`
- 2026-12-15 (in 14 days) - Re-run the filing cross-check's range table over the runs from 2026-11-18 (`research/measurements/2026-11-17-filing-crosscheck-range.py`); promote total assets, equity and operating cash flow to a gate at 25 only if each stayed <= 5 on every one. The 2026-11-16 re-run was NOT met (operating cash flow 10; section 6). Read section 7 first: the check cannot see 20 companies whose filings the SEC's record stopped carrying, and the rule is unchanged by that. `research/2026-10-14-yahoo-vs-sec.md`

## Things that needed attention

- ATTENTION - CLI LOGIN EXPIRES 2026-12-03 09:01 (in 2 days) - after that every scheduled code session fails until the owner runs `claude.cmd auth login` in a terminal and signs in; doing it before then loses nothing.
- BASELINE main was RED on arrival: 3 pre-existing failure(s). The session did not cause these:
- tests/test_peer_row_one_path.py::test_the_subject_row_is_what_build_peer_row_returns
- tests/test_track_open_period.py::test_the_last_period_is_marked_when_it_ends_on_the_records_last_day[1280]
- tests/test_track_open_period.py::test_the_last_period_is_marked_when_it_ends_on_the_records_last_day[375]
- BASELINE fixing a red main outranks the day's focus - gate 1 below will refuse the merge until it is green.
- full output: C:\Users\smitc\OneDrive\Documents\Screener\logs\nightly-2026-12-01_060002.baseline.txt
- GATE 5 note: ENGINE CHANGED since run e15d73852a80 was scored (run_screener.py, track_record.py): this rehearsal shows the new page code on that run's old scores, so the next 02:00 run is the first to put the new scores before the claims gate. A page branch keyed on a new payload field needs a test that sets the field in the browser (prompts/nightly.md, section 4).

## What changed in the repo

- `87c5616 NIGHTLY_LOG 2026-12-01: gates`
- `53429ea correction sentence placed after the panel's closing line`
- `3656beb Track record corrected: a split booked as a loss, a day per rebalance in no period, a list with no return counted as one`
- `39aed29 wip: track record - whole-window prices, no dropped day, pending list; peer-row test waits for its shard`
- `3307273 brief: data run 2026-12-01`
- `5e85880 data: screener run 2026-12-01 - 499 scored, top: EXPE APA VLO SNDK EG`
- `f0ed888 brief: code session 2026-11-30-midday`
- `bd8f724 NIGHTLY_LOG 2026-11-30 13:00: gates`
- `a69e1ef overview regenerated; NIGHTLY_LOG 2026-11-30 13:00`
- `e2d2a9d refuse the trailing-statement proposal; the sheet prints the filed twelve months beside a fiscal year scored`
- `305ebcc brief: code session 2026-11-30`
- `8bdf460 NIGHTLY_LOG 2026-11-30: gates`
- `a9c9e1c research 2026-11-30: a hole in the quarterly series - practice, literature, and what each treatment does (proposal OPEN)`
- `7945c91 health line: survives an unprintable character, and a session cut short whose work shipped is not 'did not run'`
- `87ec5f7 brief: data run 2026-11-30`

## The session's own account

> 2026-12-01 - PRODUCT, THROUGH THE NUMBERS. The Track record was wrong three ways (a split booked as an 86% loss, a day per rebalance in no period, a list with no return counted as one): top 25 +8.9% -> +10.7%, RSP +8.7% -> +7.9%. Yesterday's held-back branch and a red baseline first
> 
> **Health (rule 8, all five):** last code session ran? **held back by its gates** - `logs/nightly-2026-11-30_130002-midday.log`;
> its branch is merged into this one. Data loop published? yes - `logs/datarun-2026-12-01_020002.log` (completed;
> HEALTH: PASS). Evidence base at `1m`: **62 rows, newest `run_date` 2026-10-30 (32 days ago, bound 40), 6 effective**
> of 8 (156 rows across all horizons). Priority 0: `allow_auto_apply` **false**. Top open roadmap item: **0.13, the
> Factor Lab** (age **50 days**; a standing programme, last advanced **6** days ago, bound 21); also open 0.14 (48 d).
> Shipped to readers: 16 commits, 1 methodology change in the last 7 days.
> **Tests:** before **4589 passed / 3 failed / 1 skipped** (the runner's baseline); after: under "Gates".
> **Owner queue / rotation:** held-back work and the red baseline first, as required; the second turned out to be the
> day's product question. Universe expansion (open owner item) **deferred** to a false public figure. No stash, no OPEN
> proposal (yesterday's refusal is on the merged branch). **The CLI login lapses 2026-12-03 09:01** - only the owner can renew it.
> 
> ### Did
> - **Merged `origin/nightly/2026-11-30`** (the trailing-statement refusal and the filed-twelve-months line). What held it
>   back was inherited: `test_peer_row_one_path` read the peer table before the detail file landed and compared the
>   "..." placeholders. The same race was today's first red test. It waits for the file and for figures now; the assertions are unchanged.
> - **The other two red tests were true.** December's first list, made at 02:00 with no December close, was a period "held -
>   to -" and had taken the "still running" mark from November's. It is `pending` now. On 11-04 the same gap counted as a period lost on a return of 0.
> - **Reading how periods join found a larger one.** No list was held from one period's exit to the next one's entry, so each
>   compounded total lost a day per rebalance, seven in all. RSP printed +8.675% against its own price ratio of +7.944%.
>   SPY agreed to five decimals, which nearly argued the finding away: its seven days compound to +0.00006% by
>   coincidence, and were +2.1% off after the second rebalance.
> - **Checking the cache found the largest.** Adjusted closes were spliced a week at a time: 119 stocks had lost a dividend or
>   worse, and Sandisk's 8-for-1 split (11-20) was an 86% loss in the top 25 and top fifth. Each run now downloads the whole window (same
>   number of requests, 39-41 s). A fourth, the 2026-08-10 timing inference decaying with each dividend, is pinned before it flipped.
> - **Corrected figures are on the live page's context file with this merge**, not at 02:00: only the `track` block of
>   `dashboard_context.js` changed (asserted), and the panel states the correction with both figures. Read at 1440 and 375px:
>   no page error; home 6,106px at 375 (unchanged), 23,245 at 1440. ES, SNDK, EXPE and JPM open and their contributions add to the published composite within rounding.
> 
> ### Evidence / research
> - `research/2026-10-19-track-record.md` section 11 and three scripts in `research/measurements/2026-12-01-track-*.py`. The third recomputes the
>   record without its own code: top 25 +10.703%, equal to every digit. Six mutations of the fixes, all caught. No literature: arithmetic.
> 
> ### Methodology changed
> - none. No score, rank or weight moves; no changelog heading, because one would become a tick on this chart. The
>   correction favours the ranking and **changes no conclusion**: 0.32 standard errors, where two is the usual bar.
> 
> ### Tried and rejected
> - **Rescaling the cache where the overlap disagrees** (no download): one wrong print at the overlap would rescale a whole history.
> - **Scoring SNDK differently.** Its published figures are on one basis ($102.25B / 1.138B shares = $89.83). What is impaired is under Next.
> - **Reading +2.8pp over RSP as better news than +0.2pp.** It is noise either way; rule 4 and 0.15 stand.
> 
> ### Set aside
> - 11-30 13:00 Next 1 (bucketing steps 1 and 2): not started; a false public figure outranked it.
> ...

---

If a run says **refused by its publish gates** or **held back by its gates**, that is the safety
gates working: the live dashboard was left untouched rather than published with bad data.
`logs/` has the detail, and `ROLLBACK.md` covers undoing anything.

