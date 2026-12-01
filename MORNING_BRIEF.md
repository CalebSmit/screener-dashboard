# Morning Brief - Tuesday 01 December 2026, 02:26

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
| Code session (latest) | **held back by its gates (work kept on its branch, not on main)** - last ran today |
| Dashboard data from | 2026-12-01 02:00 |
| Stocks scored | 499 |
| With a price | 499/499 |
| With an analyst target | 497/499 |
| Top 5 | EXPE, APA, VLO, SNDK, EG |
| Ranking's lean on growth | -0.005 (within the review's +-0.05 band; 2026-10-13 read -0.009) |
| Shipped to readers | 16 commit(s) changed what a reader sees, 1 methodology change(s), in the last 7 days |
| Evidence for weight changes | 6 of 8 needed at the 1m horizon (62 rows, but overlapping windows are not independent; 156 rows across all horizons), newest 1m run date 2026-10-30 (32 days ago, bound 40) |
| Context signals | up to 1 effective observations of 8 needed. Not enough for a t-statistic yet. |
| Inputs vs SEC filings | total assets 459/459 within 0.5%; operating cash flow 445/446 within 0.5%; net income 433/457 within 0.5%; market value 452/487 within 5%; 22 scored a quarter behind a filing over 30 days old; 1 with no filing in the cache for 165 days; filings cached 5 days ago - **see the ATTENTION note below** |
| Top 25, worth a look | EXPE (#1: equity 6.2% of assets); HST (#6: net income 1.29x after-tax operating income); PSX (#9: net income 1.28x after-tax operating income); DXCM (#11: operating cash flow 36% off the filing); CF (#17: net income 15% off the filing); TPR (#23: equity 5.2% of assets); ES (#24: a period behind its filings) |
| Data run timing | **22 min** total; slowest `fetch.tickers` 661 s, `snapshot` 169 s, `fetch.retry` 126 s; **36 tickers rate-limited** |
| Code-session login | **runs out 2026-12-03 09:01 (in 2 days)** |
| Context coverage | options usable 451/499 (48 quotes-closed) - insider from SEC 499/499 - earnings variability 440 |

## Waiting for a decision

A session researched these, proposed a change and left it for review. The next
session decides and records why; you can also answer in `OWNER_FOCUS.md`.

- **where a stock's quarterly statement has a hole, read its income and cash-flow figures from the data source's own trailing-twelve-month statement instead of the last fiscal year, when that statement...** - open 1 day - `research/2026-11-30-a-hole-in-the-quarterly-series.md`

## Coming up

Dates the project has committed to. A past-due line stays until the session that
does it deletes it from `COMING_UP` in `scripts/write_brief.py`.

- 2026-12-04 (in 3 days) - The expected move's first one-month reading: readings before 2026-11-04 recorded no price and are excluded, not spliced. (The ATM volatility and the skew restart under our own construction from the 2026-11-27 log - see 2026-12-28.) `METHODOLOGY_CHANGELOG.md`
- 2026-12-15 (in 14 days) - Decide the year-to-date-column proposal (score a stock on the filed twelve months when its operating cash flow provably counts part of a year twice): re-run `research/measurements/2026-11-17-ytd-signature-history.py`; section 7's four conditions were written before any further page was read. Its status line reads WAITING, not OPEN, until then. `research/2026-11-17-ytd-in-a-quarterly-column.md`
- 2026-12-15 (in 14 days) - Re-run the filing cross-check's range table over the runs from 2026-11-18 (`research/measurements/2026-11-17-filing-crosscheck-range.py`); promote total assets, equity and operating cash flow to a gate at 25 only if each stayed <= 5 on every one. The 2026-11-16 re-run was NOT met (operating cash flow 10; section 6). Read section 7 first: the check cannot see 20 companies whose filings the SEC's record stopped carrying, and the rule is unchanged by that. `research/2026-10-14-yahoo-vs-sec.md`

## Things that needed attention

- ATTENTION - CLI LOGIN EXPIRES 2026-12-03 09:01 (in 2 days) - after that every scheduled code session fails until the owner runs `claude.cmd auth login` in a terminal and signs in; doing it before then loses nothing.
- BASELINE main was RED on arrival: 1 pre-existing failure(s). The session did not cause these:
- tests/test_peer_row_one_path.py::test_a_company_prints_the_same_row_on_its_own_sheet_and_as_a_peer
- BASELINE fixing a red main outranks the day's focus - gate 1 below will refuse the merge until it is green.
- full output: C:\Users\smitc\OneDrive\Documents\Screener\logs\nightly-2026-11-30_130002-midday.baseline.txt
- GATE 1 tests: FAIL (=========================== short test summary info =========================== FAILED tests/test_peer_row_one_path.py::test_a_company_prints_the_same_row_on_its_own_sheet_and_as_a_peer 1 failed, 4597 passed, 1 skipped, 393 warnings in 255.69s (0:04:15))
- full output: C:\Users\smitc\OneDrive\Documents\Screener\logs\nightly-2026-11-30_130002-midday.gate1.txt
- GATE 1 attribution: 0 new, 1 inherited from a main that was already red.
- inherited: tests/test_peer_row_one_path.py::test_a_company_prints_the_same_row_on_its_own_sheet_and_as_a_peer
- GATE 5 note: ENGINE CHANGED since run bc44a3e11604 was scored (run_screener.py): this rehearsal shows the new page code on that run's old scores, so the next 02:00 run is the first to put the new scores before the claims gate. A page branch keyed on a new payload field needs a test that sets the field in the browser (prompts/nightly.md, section 4).
- SHIP GATES FAILED: tests. Not merging.
- Work pushed to nightly/2026-11-30 for inspection. origin/main verified clean (reverted if the earlier push had reached it).
- Run finished with failing gates - see above.

## What changed in the repo

- `5e85880 data: screener run 2026-12-01 - 499 scored, top: EXPE APA VLO SNDK EG`
- `f0ed888 brief: code session 2026-11-30-midday`
- `305ebcc brief: code session 2026-11-30`
- `8bdf460 NIGHTLY_LOG 2026-11-30: gates`
- `a9c9e1c research 2026-11-30: a hole in the quarterly series - practice, literature, and what each treatment does (proposal OPEN)`
- `7945c91 health line: survives an unprintable character, and a session cut short whose work shipped is not 'did not run'`
- `87ec5f7 brief: data run 2026-11-30`
- `7c8431b data: screener run 2026-11-30 - 499 scored, top: EXPE VLO APA MPC HST`

## The session's own account

> 2026-11-30 - RESEARCH. A hole in a company's quarterly series: 23 stocks are scored on last fiscal year's figures while the source's own trailing statement, equal to the filings for 19 of 20, sits unread (proposal OPEN). A red baseline first
> 
> **Health (rule 8, all five):** last code session ran? yes, **cut short** - `logs/nightly-2026-11-28_130001-midday.log`
> (429 after 47 minutes; its two commits passed the gates and shipped). 11-29's two slots stood down for it, as
> designed. Data loop published? yes - `logs/datarun-2026-11-30_020003.log` (completed; HEALTH: PASS). Evidence
> base at `1m`: **60 rows, newest `run_date` 2026-10-27 (34 days ago, bound 40), 5 effective** of 8 (151 rows
> across all horizons). Priority 0: `allow_auto_apply` **false**. Top open roadmap item: **0.13, the Factor Lab**
> (opened 2026-10-12, **age 49 days**; a standing programme, last advanced **5** days ago, bound 21); also open
> 0.14 (47 d). Shipped to readers: 17 commits, 3 methodology changes in the last 7 days.
> **Tests:** before **4588 passed / 2 failed / 1 skipped** (the runner's baseline); after: under "Gates".
> **Owner queue / rotation:** RESEARCH, the Monday queued for "no later than 2026-12-07", a week early. A red
> baseline outranked it and came first. No stash, no held-back branch, no open proposal on arrival.
> Owner items: the Search Console / byline / analytics one is the owner's; universe expansion (an open item
> that outranks the rotation) was **deferred** for a dated Monday question whose decision is 2026-12-15, and the
> 13:00 slot can carry it. **The CLI login lapses 2026-12-03 09:01** - only the owner can renew it.
> 
> ### Did
> - **The red baseline, two defects in one line.** (1) `health_numbers.py` quotes the last log's error text; that
>   one held a mis-decoded "·" that a piped Windows stdout (cp1252) cannot print, so the whole line died and this
>   session was started without it. Unprintable characters are now replaced. (2) The runner writes `SESSION DID
>   NOT RUN` for any session ending in an error, and 11-28 13:00 ended in a 429 **after** committing work that
>   shipped; the line called it dead. It now reads "yes, cut short", with the error and the shipping both named;
>   the same error with nothing shipped is still a "no". Two tests added, none loosened. Commit `7945c91`.
> - **`research/2026-11-30-a-hole-in-the-quarterly-series.md`**, with two re-runnable measurements. Of 27 stocks read
>   from the annual statement, **23 have one identical hole (June 2026)**, and the source's own trailing statement ends on
>   the newest published quarter for all 23. Against the filings: net income within 0.5% for **19 of 20** comparable,
>   operating cash flow **19 of 20**; what is scored instead is a median 15% off. Rescoring the published run (0 of
>   499 ranks differ before any change): median move 24 places, 11 stocks 25+, and **Eversource, 22nd, would be 49th**.
> - **A correction to the record:** the 10-30 review said mixed statement periods are correct practice and not to be
>   fixed, from MSCI pp. 14-15. MSCI p. 20 allows one direction only (book value no newer than earnings); the
>   annual fallback produces the other for 27 stocks. Marked in place in that note.
> 
> ### Evidence / research
> - S&P Revenue-Weighted (Feb 2026, p. 6): "If quarterly revenue data is not available, semi-annual or annual data is
>   used". MSCI Fundamental Data (June 2024, pp. 12, 14, 20). FTSE, Nasdaq and S&P Quality on missing values.
> - Hou, Xue & Zhang (2020, RFS 33(5)): latest-quarter monthly sorts against annual - E/P 0.93 v 0.44% a month, gross
>   profits/lagged assets 0.51 v 0.17, but cash-based profits 0.52 v 0.55. All stocks, and confounded with price freshness.
> - Bryzgalova et al. (RFS 2025; NBER draft read): a stock's previous value has error 0.16 against the median's 0.29.
>   Chen & McCoy (JFE 2024; arXiv draft read): last value only within 12 months. Published versions of both - not read.
> 
> ### Methodology changed
> - none. The proposal is **OPEN** for a session that did not write it; criteria (a)-(f) are in the note's section 7.
> 
> ### Tried and rejected
> - **Withholding the flows** (the six-month rule of the literature): moves stocks 3.6 times as far as using the figure
> ...

---

If a run says **refused by its publish gates** or **held back by its gates**, that is the safety
gates working: the live dashboard was left untouched rather than published with bad data.
`logs/` has the detail, and `ROLLBACK.md` covers undoing anything.

