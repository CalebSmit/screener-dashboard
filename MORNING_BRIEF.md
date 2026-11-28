# Morning Brief - Saturday 28 November 2026, 14:07

Written automatically after each run. Newest state only - the full
history is in `NIGHTLY_LOG.md`.

## Coming up, only you can do it: the Claude CLI login runs out 2026-12-03 09:01 (in 5 days)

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
| Dashboard data from | 2026-11-27 18:00 |
| Stocks scored | 499 |
| With a price | 499/499 |
| With an analyst target | 497/499 |
| Top 5 | EXPE, VLO, APA, MPC, HST |
| Ranking's lean on growth | +0.013 (within the review's +-0.05 band; 2026-10-13 read -0.009) |
| Shipped to readers | 21 commit(s) changed what a reader sees, 3 methodology change(s), in the last 7 days |
| Evidence for weight changes | 5 of 8 needed at the 1m horizon (59 rows, but overlapping windows are not independent; 147 rows across all horizons), newest 1m run date 2026-10-26 (33 days ago, bound 40) |
| Context signals | up to 1 effective observations of 8 needed. Not enough for a t-statistic yet. |
| Inputs vs SEC filings | total assets 459/459 within 0.5%; operating cash flow 445/446 within 0.5%; net income 433/457 within 0.5%; market value 452/487 within 5%; 5 scored a quarter behind a filing over 30 days old; 1 with no filing in the cache for 165 days; filings cached 2 days ago - **see the ATTENTION note below** |
| Top 25, worth a look | EXPE (#1: equity 6.2% of assets); HST (#4: net income 1.29x after-tax operating income); PSX (#10: net income 1.28x after-tax operating income); CF (#14: net income 15% off the filing); DXCM (#16: operating cash flow 36% off the filing); TPR (#18: equity 5.2% of assets); ES (#22: a period behind its filings) |
| Data run timing | **21 min** total; slowest `fetch.tickers` 608 s, `context.options_pass` 190 s, `snapshot` 172 s; 0 tickers rate-limited |
| Code-session login | **runs out 2026-12-03 09:01 (in 5 days)** |
| Context coverage | options usable 447/499 - insider from SEC 499/499 - earnings variability 440 |

## Coming up

Dates the project has committed to. A past-due line stays until the session that
does it deletes it from `COMING_UP` in `scripts/write_brief.py`.

- 2026-12-04 (in 6 days) - The expected move's first one-month reading: readings before 2026-11-04 recorded no price and are excluded, not spliced. (The ATM volatility and the skew restart under our own construction from the 2026-11-27 log - see 2026-12-28.) `METHODOLOGY_CHANGELOG.md`
- 2026-12-07 (in 9 days) - The last Monday before the year-to-date-column decision of 2026-12-15: research what vendors and index providers do with a hole in a company's quarterly series. 26 stocks were scored on last fiscal year's flows for that reason on 2026-11-18, and it is the same question as DexCom's (may a filing do more than sit beside a scored input) at 26 times the size. Section 4; no design is proposed there. `research/2026-11-18-synthesis-what-the-screener-knows-about-its-inputs.md`

## Things that needed attention

- ATTENTION - CLI LOGIN EXPIRES 2026-12-03 09:01 (in 5 days) - after that every scheduled code session fails until the owner runs `claude.cmd auth login` in a terminal and signs in; doing it before then loses nothing.
- SESSION DID NOT RUN: API error 429 - You've hit your 5-hour limit ┬╖ resets 4:30pm (America/Chicago)
- Recorded a usage limit in logs/.usage-limited - the extra sessions will stand down for 24h.
- Treating this as a failure, not as 'nothing to do': no success marker will be written, so the catch-up trigger will retry rather than skipping the day.

## What changed in the repo

- `9110930 NIGHTLY_LOG 2026-11-28 13:00: bucketing measured`
- `15b10af universe expansion phase 1: bucketing measured before it is built - key by sector market-cap runs, not ticker hash`
- `ad6af34 brief: code session 2026-11-28-weekend`
- `38dca07 NIGHTLY_LOG 2026-11-28: gate results`
- `a40b635 docs: summary shard - plan progress, inventory, CLAUDE.md, owner item, log`
- `57dc0e3 wip: summary shard tests - read-site tripwire, held-file browser tests, folds`
- `2147355 wip: summary leaves first paint (hsum keeps the holdings' six kinds)`
- `1cd9a88 fix: case-against trend gap keeps decimals to its first significant figure`
- `a757fd5 brief: data run 2026-11-27`
- `ad76458 data: screener run 2026-11-27 - 499 scored, top: EXPE VLO APA MPC HST`
- `a6665cf brief: code session 2026-11-27-midday`
- `150020b NIGHTLY_LOG 2026-11-27 (13:00): gate results`
- `a530971 NIGHTLY_LOG 2026-11-27 (13:00): raw shard`
- `91134ab docs: raw shard - plan progress, inventory, owner item, CLAUDE.md DETAIL_KEYS`
- `05e000d wip: raw shard tests - audit tripwire, vol kept equal, holdings risk gap with the file held (mutation-checked), peer table waits then fills`

## The session's own account

> 2026-11-28 (13:00) - QUEUE. Universe expansion phase 1: the detail shard's bucketing measured before it is built - a ticker-hash key (the plan's) would make one sheet fetch five buckets; sector market-cap runs make it one, a median 69 KB against today's 1,075 KB
> 
> **Health (rule 8, all five):** last code session ran? yes - `logs/nightly-2026-11-28_060001-weekend.log`
> (completed). Data loop published? yes - `logs/datarun-2026-11-27_180001.log` (completed; HEALTH: PASS).
> Evidence base at `1m`: **59 rows, newest `run_date` 2026-10-26 (33 days ago, bound 40), 5 effective** of 8
> (147 rows across all horizons). Priority 0: `allow_auto_apply` **false**. Top open roadmap item: **0.13,
> the Factor Lab** (opened 2026-10-12, **age 47 days**; a standing programme, last advanced **3 days** ago,
> bound 21); also open 0.14 (45 d). Shipped to readers: 21 commits, 3 methodology changes in the last 7 days.
> **Tests:** before **4590 passed / 1 skipped** (green); after: under "Gates".
> **Owner queue / rotation:** QUEUE - carried on from this morning's Next 1 (bucketing the detail shard,
> owner item "Beyond the S&P 500", `plan/universe-expansion.md` phase 1), which itself said to start by
> measuring. No stash, no owner-session marker, no held-back branch (`origin/nightly/2026-11-28` is this
> morning's, already on `main`), no open proposal.
> 
> ### Did
> - **Measured what bucketing would buy, before building it**
>   (`research/measurements/2026-11-28-detail-shard-buckets.py`, read-only, on the 11-27 18:00 payload).
>   Today a sheet open fetches the whole `dashboard_detail.js`, **1,075,090 bytes gzipped**; one stock is a
>   median 3,793. **The plan's premise was wrong:** it asked for ~32-stock buckets "keyed by a function of
>   the ticker", but a sheet reads its five default peers' `raw` + `financials` too (`buildPeerRow`), and
>   the peers are the five nearest by market cap in the sector (`_get_peers`; 2,495/2,495 same-sector).
>   Under a ticker hash mod 16 a sheet touches a **median 5 files, 390 KB (36% of the whole)**; under
>   the sector cut into ~32-stock market-cap runs it touches **1 file, 69 KB (6%)**, worst 2 files 168 KB,
>   flat as the universe grows (the sector alone would be ~3.2 MB at 5,000 stocks). Gzip loses 0.5% by the
>   cut. The key is not a function of the ticker, so the generator must publish each stock's bucket
>   (~2.3 KB gzipped as a map at 499 stocks). Two cross-bucket readers remain: reader-chosen custom peers
>   and the Reporting calendar's `eq4` (20 rows over 5 sectors at 14 days).
> - **The design written into the plan as four build steps**, one a session: (1) the assignment in the
>   generator plus a test that every default peer set sits in at most two buckets; (2) the loader per
>   bucket, with one file still on the wire so it is testable alone; (3) many files, with a fixed naming
>   scheme, a stale-file sweep and every gate list in the same commit (a data-loop change: a 06:00
>   session); (4) the calendar's `eq4`. The standing "keyed by a function of the ticker" sentence in the
>   plan is corrected in place; `OWNER_FOCUS.md`'s item line says what was found (item left open).
> 
> ### Evidence / research
> - None external; the evidence is the measurement above, committed and re-runnable.
> 
> ### Methodology changed
> - none. No payload, page or score touched.
> 
> ### Tried and rejected
> - **Ticker-hash buckets** (the plan's design): rejected on the measurement - every sheet pays for
>   five buckets because its peers are scattered.
> - **Building step 1 alone today**: it would publish a `db` field nothing reads until step 2. Steps 1
>   and 2 belong in one session so the field arrives with its reader.
> ...

---

If a run says **refused by its publish gates** or **held back by its gates**, that is the safety
gates working: the live dashboard was left untouched rather than published with bad data.
`logs/` has the detail, and `ROLLBACK.md` covers undoing anything.

