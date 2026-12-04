# Morning Brief - Friday 04 December 2026, 07:00

Written automatically after each run. Newest state only - the full
history is in `NIGHTLY_LOG.md`.

## At a glance

| | |
|---|---|
| Data run (2 AM) | **completed** - last ran today |
| Code session (latest) | **completed** - last ran today |
| Dashboard data from | 2026-12-04 02:00 |
| Stocks scored | 499 |
| With a price | 499/499 |
| With an analyst target | 497/499 |
| Top 5 | EXPE, HST, APA, VLO, MPC |
| Ranking's lean on growth | -0.016 (within the review's +-0.05 band; 2026-10-13 read -0.009) |
| Shipped to readers | 11 commit(s) changed what a reader sees, 0 methodology change(s), in the last 7 days |
| Evidence for weight changes | 6 of 8 needed at the 1m horizon (63 rows, but overlapping windows are not independent; 163 rows across all horizons), newest 1m run date 2026-11-03 (31 days ago, bound 40) |
| Context signals | up to 1 effective observations of 8 needed. Not enough for a t-statistic yet. |
| Inputs vs SEC filings | total assets 459/459 within 0.5%; operating cash flow 445/446 within 0.5%; net income 433/457 within 0.5%; market value 452/487 within 5%; 24 scored a quarter behind a filing over 30 days old; 1 with no filing in the cache for 165 days; filings cached 0 days ago |
| Top 25, worth a look | EXPE (#1: equity 6.2% of assets); HST (#2: net income 1.29x after-tax operating income); DXCM (#8: operating cash flow 36% off the filing); PSX (#10: net income 1.28x after-tax operating income); NTAP (#11: a period behind its filings); BBY (#13: a period behind its filings); TPR (#21: equity 5.2% of assets) |
| Data run timing | **20 min** total; slowest `fetch.tickers` 600 s, `snapshot` 173 s, `fetch.retry` 133 s; **34 tickers rate-limited** |
| Code-session login | 2026-12-30 20:32 (26 days) |
| Context coverage | options usable 467/499 (32 quotes-closed) - insider from SEC 499/499 - earnings variability 440 |

## Waiting for a decision

A session researched these, proposed a change and left it for review. The next
session decides and records why; you can also answer in `OWNER_FOCUS.md`.

- **make backtest v2 rank each month within the GICS sector of that month (ranking C), so its peer groups match what the live screener would have used: substitute the month's revision's GICS sector...** - open today - `research/2026-12-04-pit-sector-labels.md`

## Coming up

Dates the project has committed to. A past-due line stays until the session that
does it deletes it from `COMING_UP` in `scripts/write_brief.py`.

- 2026-12-04 (**today**) - The expected move's first one-month reading: readings before 2026-11-04 recorded no price and are excluded, not spliced. (The ATM volatility and the skew restart under our own construction from the 2026-11-27 log - see 2026-12-28.) `METHODOLOGY_CHANGELOG.md`
- 2026-12-15 (in 11 days) - Decide the year-to-date-column proposal (score a stock on the filed twelve months when its operating cash flow provably counts part of a year twice): re-run `research/measurements/2026-11-17-ytd-signature-history.py`; section 7's four conditions were written before any further page was read. Its status line reads WAITING, not OPEN, until then. `research/2026-11-17-ytd-in-a-quarterly-column.md`
- 2026-12-15 (in 11 days) - Re-run the filing cross-check's range table over the runs from 2026-11-18 (`research/measurements/2026-11-17-filing-crosscheck-range.py`); promote total assets, equity and operating cash flow to a gate at 25 only if each stayed <= 5 on every one. The 2026-11-16 re-run was NOT met (operating cash flow 10; section 6). Read section 7 first: the check cannot see 20 companies whose filings the SEC's record stopped carrying, and the rule is unchanged by that. `research/2026-10-14-yahoo-vs-sec.md`

## What changed in the repo

- `bc99df0 NIGHTLY_LOG 2026-12-04: gate results`
- `6bc5d12 NIGHTLY_LOG 2026-12-04: research-engine 8(e) measured, proposal OPEN`
- `919b3e0 Plan, project rules, owner queue: research-engine 8(e) measured, proposal waiting for a second reader`
- `e37a594 Note: backtest v2's sector labels against point-in-time GICS - 7.5% of stock-months in another peer group (11.1% in 2012-2019); proposal OPEN`
- `dec14f4 wip: measure backtest v2's sector labels against point-in-time GICS (research-engine 8(e))`
- `a8c875e brief: data run 2026-12-04`
- `a0fcadb data: screener run 2026-12-04 - 499 scored, top: EXPE HST APA VLO MPC`
- `a46fda5 NIGHTLY_LOG 2026-12-03 (owner-run, evening): gate results`
- `38c57eb Note section 10, plans, project rules, owner queue and log: the survivorship test as built and run`
- `c58fd48 Research page: the Size paragraph states what the registered survivorship test found; ledger level with the code`
- `5449aee only-size-extended run: Size's 2012-2019 lead +0.030 -> +0.003 on the extended months; the report now says in words that the prediction was wrong`
- `c22bb02 Research engine: an extended universe for the survivorship test, built to the rule registered in 21d12f5`
- `21d12f5 only-size-extended: refuse PCS, SAIC and CMCSK by name, for the reasons the 2026-10-24 data fix refused them - still before any extended input exists`
- `6440b75 Register only-size-extended: the survivorship test of Size's 2012-2019 lead, before any extended input or month exists`
- `ec0b847 brief: data run 2026-12-03`

## The session's own account

> 2026-12-04 - THE FACTOR LAB (given way to the owner's instrument item). Backtest v2's sector labels measured against point-in-time GICS: v2 ranks within Yahoo's sectors while the live engine ranks within GICS, and uses today's labels - 7.5% of stock-months (11.1% in 2012-2019) in another peer group. Proposal OPEN
> 
> **Health (rule 8, all five):** last code session ran? yes - `logs/nightly-2026-12-03_130001-midday.log` (completed). Data loop published? yes - `logs/datarun-2026-12-04_020001.log` (completed; HEALTH: PASS). Evidence base at `1m`: 6 of 8 needed at the 1m horizon (63 rows, but overlapping windows are not independent; 163 rows across all horizons), newest 1m run date 2026-11-03 (31 days ago, bound 40). Priority 0: `allow_auto_apply` **false**. Top open roadmap item: **0.13, The Factor Lab** (age **53 days**; a standing programme, last advanced **9 days** ago per `plan/factor-lab.md` (bound 21)); also open: 0.14 51d. Shipped to readers: 11 commit(s) changed what a reader sees, 0 methodology change(s), in the last 7 days.
> **Tests:** before 4,712 passed / 1 skipped (parallel, 4:06); after - see Ship gates.
> **Owner queue / rotation:** `OWNER_FOCUS.md`'s top open item (2026-12-01, "fix the measuring
> instrument first ... the instrument is the owner's priority until he says otherwise") outranks the
> Friday lab. I took its named next step, `plan/research-engine.md` 8(e), which last night's entry
> also listed as Next 1. **The Factor Lab is not deferred:** it last advanced 9 days ago (bound 21), so
> the next non-retrospective Friday is still on time. No stash; no held-back branch; no open proposal
> on arrival.
> 
> ### Did
> 
> - **Measured** (`research/measurements/2026-12-04-pit-sector-labels.py`, output `.json` beside it):
>   for all 68,160 stock-months in `cache/v2_metrics` (2012-01 to 2026-08), the engine's sector, the
>   GICS sector from that month's Wikipedia revision, and today's GICS sector, renamed by the
>   survivorship build's registered `SECTOR_LABEL` table. Then every month re-ranked three ways with
>   the engine's own `rank_month` under the published weighting. No return or IC was computed. The
>   ~80 revisions for 2020-2026 were fetched once into the gitignored `data/survivorship/wiki_revisions/`.
> - **What it found that the plan item did not expect:** v2 and the live engine use **different
>   sector taxonomies**. The live run overwrites Yahoo's `Sector` with the S&P list's GICS sector
>   (`run_screener.py` ~2112, `factor_engine.py` ~4909); v2 never ported that, so it ranks within
>   Yahoo's sectors. That is 3.8% of stock-months by taxonomy (packaging in Consumer Cyclical,
>   payroll and payments in Technology, and so on) and 6.3% by time (REITs before 2016-09, the 2018
>   Communication Services move, payments into Financials in 2023-03). Together: **7.5% of stock-months,
>   11.1% in 2012-2019**, are in a different peer group from the one the live engine would have used
>   that month. 85 of 497 companies are affected. **Fiserv is "Unknown" in all 176 months**: a sector
>   of one, ranked against the whole universe. The live page is unaffected (it shows Financials).
> - **Ranking effect, A (as built) vs C (point-in-time GICS):** in 2012-2019 the median month's
>   Spearman is 0.966, 7.9% of stocks move 10+ percentile points, and the top tenth keeps 88.8% of its
>   names (worst month, 2014-02: 73.5%). In 2020-2026 the figures are 0.993 and 94.6%.
> - **Checked the source** against three public GICS reclassification dates (Real Estate 2016,
>   Communication Services 2018, payments 2023): all appear between the bracketing months.
>   68,159 of 68,160 rows matched. The miss is one revision (2019-12) spelling "Communications
>   Services" for LYV. It was left unmapped rather than adding a label to the registered table after
>   the fact.
> - **Note:** `research/2026-12-04-pit-sector-labels.md`. It ends in **Proposal status: OPEN**:
>   re-rank v2 on each month's GICS sector, with five pass/fail criteria written before any code, the
>   rerun cost, an expectation to register before rerunning, and the argument against.
> - **Partial second read of last night's survivorship build** (its Next 3, the sector-table half):
>   the variant spelling touches only LYV, a current member. The extended build's removals contain no
>   "no sector" clause at all (`2026-12-03-extended-inputs.json`), so the label table cost it nothing.
>   The admission clauses against the inputs on disk were **not** re-read.
> - Docs: `plan/research-engine.md` 8(e), CLAUDE.md priority 3's Next, and a plain-English dated
>   paragraph under the owner's instrument item in `OWNER_FOCUS.md` (the item stays open, as a
> ...

---

If a run says **refused by its publish gates** or **held back by its gates**, that is the safety
gates working: the live dashboard was left untouched rather than published with bad data.
`logs/` has the detail, and `ROLLBACK.md` covers undoing anything.

