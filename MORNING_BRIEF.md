# Morning Brief - Monday 07 December 2026, 02:25

Written automatically after each run. Newest state only - the full
history is in `NIGHTLY_LOG.md`.

## At a glance

| | |
|---|---|
| Data run (2 AM) | **completed** - last ran today |
| Code session (latest) | **failed** - last ran today |
| Dashboard data from | 2026-12-07 02:00 |
| Stocks scored | 499 |
| With a price | 499/499 |
| With an analyst target | 497/499 |
| Top 5 | EXPE, HST, VLO, APA, EG |
| Ranking's lean on growth | -0.013 (within the review's +-0.05 band; 2026-10-13 read -0.009) |
| Shipped to readers | 10 commit(s) changed what a reader sees, 0 methodology change(s), in the last 7 days |
| Evidence for weight changes | 6 of 8 needed at the 1m horizon (64 rows, but overlapping windows are not independent; 165 rows across all horizons), newest 1m run date 2026-11-04 (33 days ago, bound 40) |
| Context signals | up to 1 effective observations of 8 needed. Not enough for a t-statistic yet. |
| Inputs vs SEC filings | total assets 457/457 within 0.5%; operating cash flow 443/444 within 0.5%; net income 431/455 within 0.5%; market value 450/485 within 5%; 28 scored a quarter behind a filing over 30 days old; 3 with no filing in the cache for 165 days; filings cached 3 days ago |
| Top 25, worth a look | EXPE (#1: equity 6.2% of assets); HST (#2: net income 1.29x after-tax operating income); DXCM (#7: operating cash flow 36% off the filing); PSX (#9: net income 1.28x after-tax operating income); NTAP (#11: a period behind its filings); BBY (#13: a period behind its filings); TPR (#25: equity 5.2% of assets) |
| Data run timing | **20 min** total; slowest `fetch.tickers` 637 s, `fetch.retry` 138 s, `context.sec_insider` 114 s; **40 tickers rate-limited** |
| Code-session login | 2026-12-30 20:32 (23 days) |
| Context coverage | options usable 422/499 (77 quotes-closed) - insider from SEC 499/499 - earnings variability 438 |

## Coming up

Dates the project has committed to. A past-due line stays until the session that
does it deletes it from `COMING_UP` in `scripts/write_brief.py`.

- 2026-12-15 (in 8 days) - Decide the year-to-date-column proposal (score a stock on the filed twelve months when its operating cash flow provably counts part of a year twice): re-run `research/measurements/2026-11-17-ytd-signature-history.py`; section 7's four conditions were written before any further page was read. Its status line reads WAITING, not OPEN, until then. `research/2026-11-17-ytd-in-a-quarterly-column.md`
- 2026-12-15 (in 8 days) - Re-run the filing cross-check's range table over the runs from 2026-11-18 (`research/measurements/2026-11-17-filing-crosscheck-range.py`); promote total assets, equity and operating cash flow to a gate at 25 only if each stayed <= 5 on every one. The 2026-11-16 re-run was NOT met (operating cash flow 10; section 6). Read section 7 first: the check cannot see 20 companies whose filings the SEC's record stopped carrying, and the rule is unchanged by that. `research/2026-10-14-yahoo-vs-sec.md`

## Things that needed attention

- Remote not reachable yet (attempt 1/10). Waiting 30s...
- Remote not reachable yet (attempt 2/10). Waiting 30s...
- Remote not reachable yet (attempt 3/10). Waiting 30s...
- Remote not reachable yet (attempt 4/10). Waiting 30s...
- Remote not reachable yet (attempt 5/10). Waiting 30s...
- Remote not reachable yet (attempt 6/10). Waiting 30s...
- Remote not reachable yet (attempt 7/10). Waiting 30s...
- Remote not reachable yet (attempt 8/10). Waiting 30s...
- Remote not reachable yet (attempt 9/10). Waiting 30s...
- fatal: unable to access 'https://github.com/CalebSmit/screener-dashboard.git/': Could not resolve host: github.com
- Cannot reach the git remote after 10 attempts over about 5 minutes (offline, or credentials unavailable). Skipping today's run.
- Could not fetch origin/main to publish the brief: fatal: unable to access 'https://github.com/CalebSmit/screener-dashboard.git/': Could not resolve host: github.com
- Brief not published; set aside in logs/MORNING_BRIEF.unpublished.md and MORNING_BRIEF.md restored, so the tree stays clean for the next session.

## What changed in the repo

- `33d3280 data: screener run 2026-12-07 - 499 scored, top: EXPE HST VLO APA EG`

## The session's own account

> 2026-12-04 (owner-run, evening) - "keep making improvements tonight before the next session". The survivorship build's second read (rule applied exactly; 96 of 5,653 added rows flawed, stated on the page, not rerun), the lab's monthly refresh (every replication figure identical; five after-the-paper sentences rewritten), the expected move's first reading recorded
> 
> **Health (rule 8, all five):** last code session ran? yes - `logs/nightly-2026-12-04_130001-midday.log` (completed). Data loop published? yes - `logs/datarun-2026-12-04_020001.log` (completed; HEALTH: PASS). Evidence base at `1m`: 6 of 8 needed at the 1m horizon (63 rows, but overlapping windows are not independent; 163 rows across all horizons), newest 1m run date 2026-11-03 (31 days ago, bound 40). Priority 0: `allow_auto_apply` **false**. Top open roadmap item: **0.13, The Factor Lab** (age **53 days**; a standing programme, last advanced **0 days** ago per `plan/factor-lab.md` (bound 21)); also open: 0.14 51d. Shipped to readers: 11 commit(s) changed what a reader sees, 0 methodology change(s), in the last 7 days.
> 
> Owner-run, started 18:52 CST Friday with `logs/.owner-session` in place; the next scheduled
> session is Saturday 06:00 and there is no data run until Monday. Three pieces, chosen from what
> the day's sessions left: the 13:00 session's Next 1, a commitment that came due today, and the
> lab's first-Friday refresh (today's lab Friday went to the instrument item and 2026-12-11 is
> probably a retrospective).
> 
> ### Did
> 
> **1. The second read of the survivorship build's admission clauses (13:00 Next 1).** Done by a
> fresh agent that had not seen the build - given the registration, the inputs and the caches, told
> what to check and not what to find - and then its three defects were checked again by me from the
> extended months (`research/measurements/2026-12-04-extended-second-read.py`, committed with its
> JSON). Full account: `research/2026-10-20-free-survivorship-sources.md` section 11.
> 
> - **Holds:** the admitted list is the five clauses applied mechanically (5,675 member-months, 91
>   symbols, identical in both directions; no month on a clause-4 boundary); the engine added only
>   admitted rows (5,653; the 22 missing are PRGO with no filings, as registered) and changed no
>   current row; every forward return is sound (all 91 series run to 2020-02-28); the rule was
>   committed before the code.
> - **Does not hold - 96 rows, 1.7%, four symbols:** ACE and TYC (56 rows, 2012-01..2014-04)
>   duplicate "CB" and "JCI" rows the *current* months already carry, built from the same
>   registrants; FTI (36 rows from 2017-01) is scored on FMC Technologies' filings after it merged
>   into TechnipFMC; UA-C (4 rows) is priced on class A. Clause 5 refused SAIC and CMCSK for the last
>   two defects by name and did not state them as principles, so FTI and UA-C passed.
> - **Not rerun without them**, deliberately (CLAUDE.md priority 3: no second admission rule after a
>   result). The reading stands as registered. The research page now says so beside the result:
>   "A second reading of the rows put back found 96 of them flawed (56 ..., 36 ..., 4 ...). The test
>   was not run again without them, because the rule that admits a company was fixed before the
>   result." (`research_page.second_read_sentence`; printed only against a ledger row of the same
>   count; claim `research.size_sentence` gains two checks).
> - **A defect in the current months, found by this:** the symbol-reuse check has no CIK before
>   2014-05, so for 2012-01..2014-04 the baseline's own CB and JCI rows are ACE's and Tyco's and the
>   old Chubb and Johnson Controls Inc. are absent - 56 of 32,644 rows, every experiment. Needs a
>   rebuild and a full rerun; queued to ride with the next rebuild (`plan/research-engine.md`).
> 
> **2. The Factor Lab's monthly library refresh** (`plan/factor-lab.md` "Cadence"). `factor_lab.fetch()`
> (the French library only; the pinned OSAP release was not re-downloaded) then `--build`.
> 
> - 20 of 21 library files changed; each gained September 2026 (Mkt-RF -1.07, SMB -4.60, HML -1.55,
>   RMW -3.22, CMA +1.08). In the sections the lab reads, history is unchanged except the last two
>   months by at most 0.22. One file's equal-weighted section changed throughout because the old
> ...

---

If a run says **refused by its publish gates** or **held back by its gates**, that is the safety
gates working: the live dashboard was left untouched rather than published with bad data.
`logs/` has the detail, and `ROLLBACK.md` covers undoing anything.

