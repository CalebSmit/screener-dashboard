# Morning Brief - Tuesday 01 December 2026, 13:41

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
- GATE 5 note: ENGINE CHANGED since run e15d73852a80 was scored (context_eval.py, run_screener.py, track_record.py): this rehearsal shows the new page code on that run's old scores, so the next 02:00 run is the first to put the new scores before the claims gate. A page branch keyed on a new payload field needs a test that sets the field in the browser (prompts/nightly.md, section 4).

## What changed in the repo

- `cd9f245 NIGHTLY_LOG 2026-12-01 13:00: gates`
- `48425b8 a price history that stops early says so on the rows, the trend card, the case against and provenance`
- `d8583a3 context record: both ends of a return come from one adjusted download`
- `dd0fcca brief: code session 2026-12-01`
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

## The session's own account

> 2026-12-01 (13:00) - QUEUE. The context record divided closes from two downloads (Sandisk's split read -92% to -94% on seven start dates): both ends now come from one, before the 12-04 reading; and a price history that stops early says so on the stock's page
> 
> **Health (rule 8, all five):** last code session ran? yes - `logs/nightly-2026-12-01_060002.log` (completed). Data loop published? yes - `logs/datarun-2026-12-01_020002.log` (completed; HEALTH: PASS). Evidence base at `1m`: 6 of 8 needed at the 1m horizon (62 rows, but overlapping windows are not independent; 156 rows across all horizons), newest 1m run date 2026-10-30 (32 days ago, bound 40). Priority 0: `allow_auto_apply` **false**. Top open roadmap item: **0.13, The Factor Lab** (age **50 days**; a standing programme, last advanced **6 days** ago per `plan/factor-lab.md` (bound 21)); also open: 0.14 48d. Shipped to readers: 18 commit(s) changed what a reader sees, 1 methodology change(s), in the last 7 days.
> **Tests:** before **4608 passed / 1 skipped** (the runner's baseline, green); after: under "Gates".
> **Owner queue / rotation:** QUEUE - this morning's Next 1 (dated, so first) and Next 2, both finished. The open owner
> item (universe expansion) **deferred** to them. No stash, no held-back branch, no OPEN proposal, no owner marker.
> **The CLI login lapses 2026-12-03 09:01** - only the owner can renew it (`claude.cmd auth login`).
> 
> ### Did
> - **`context_eval` takes both ends of a return from one adjusted download** - the panel the track record rebuilds whole
>   just before it in the same run, so no request. Each log's close is adjusted to its own day, so the old quotient was
>   wrong three ways: a split is a loss (SNDK, seven start dates), a special dividend is a small one (COST 3.2pp), and a
>   late close is a return to another day (69 of 502 closes in the 11-10 log were the day before's: 16-17 stocks over 2pp out on
>   two start dates). A reading dated before its log's session is not counted. A missing or late panel raises and the
>   previous record stands. **Effect, stated plainly: small.** 237 ICs before and after; no mean moves more than 0.005 or changes
>   sign. It is a total return now, not a price return. Logs unchanged. 8 new tests; 7 mutations, all caught (one survived first, hence
>   the exact-IC test).
> - **A price history that ends before most stocks' is named where it is read.** Counted over the kept runs: **one stock, SNDK, on
>   eight runs since 11-23**, history ending Nov 19 beside a Nov 30 price, ranked 4th. Its eight history metrics' rows, the
>   Trend card, the case against's trend line and Data provenance give both days. The test that says which metrics are marked asks the
>   engine (cut seven sessions, see what moves) instead of repeating the list. 8 tests, 9 mutations, all caught.
> - **Looked at** SNDK's sheet with the mark set, 1440 and 375px: no clipping, no page error. Home 23,245px at 1440 unchanged; at 375
>   it read 6,106 and 6,085 before opening anything, the same page both times (load timing, not this change). SNDK's sheet
>   6,284 -> 6,347px and 3,577 -> 3,644px. The mark reaches readers with the next data run; the page rebuilt today carries the
>   code and the payload is byte-identical.
> 
> ### Evidence / research
> - `research/2026-12-01-context-record-returns.md` and two scripts in `research/measurements/2026-12-01-context-*.py`. No
>   literature: arithmetic and a demonstrated reader-facing gap.
> 
> ### Methodology changed
> - none. No score, rank or weight moves; the context record is reporting only.
> 
> ### Tried and rejected
> - **Keeping the logs' closes and dropping stocks that split**: needs a split feed or a threshold that a special dividend or a
>   real crash would cross, and leaves the two-days error.
> - **Withholding SNDK's momentum, volatility and drawdown.** They are right for the history they are measured over, and withheld
>   categories count at 50; a scoring rule for one stock needs research, not a Tuesday.
> - **Writing the mark into today's payload by hand**: twelve hours early for one stock is not worth a second hand edit of a gated file.
> 
> ### Set aside
> - Morning's Next 3, bucketing steps 1 and 2: not started. Splitting it from the two above would have been shallow work on three things.
> - ES's filed figures on the live page: cannot be seen until the next 02:00 run.
> - Friday's lab (EarningsSurprise); the share-count rebuild (a 06:00 session to itself); the offline re-score for gate 5; the
>   12-04 retro-rule check (not due); the slower fetch (661 s, 36 rate-limited; still unmeasured): none taken.
> ...

---

If a run says **refused by its publish gates** or **held back by its gates**, that is the safety
gates working: the live dashboard was left untouched rather than published with bad data.
`logs/` has the detail, and `ROLLBACK.md` covers undoing anything.

