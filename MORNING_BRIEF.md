# Morning Brief - Monday 07 December 2026, 06:59

Written automatically after each run. Newest state only - the full
history is in `NIGHTLY_LOG.md`.

## At a glance

| | |
|---|---|
| Data run (2 AM) | **completed** - last ran today |
| Code session (latest) | **completed** - last ran today |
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

## Waiting for a decision

A session researched these, proposed a change and left it for review. The next
session decides and records why; you can also answer in `OWNER_FOCUS.md`.

- **rewrite two sentences on the methodology page and add one paragraph, so that Quality's evidence is stated at the strength the sources support** - open today - `research/2026-12-07-what-is-quality-for.md`

## Coming up

Dates the project has committed to. A past-due line stays until the session that
does it deletes it from `COMING_UP` in `scripts/write_brief.py`.

- 2026-12-15 (in 8 days) - Decide the year-to-date-column proposal (score a stock on the filed twelve months when its operating cash flow provably counts part of a year twice): re-run `research/measurements/2026-11-17-ytd-signature-history.py`; section 7's four conditions were written before any further page was read. Its status line reads WAITING, not OPEN, until then. `research/2026-11-17-ytd-in-a-quarterly-column.md`
- 2026-12-15 (in 8 days) - Re-run the filing cross-check's range table over the runs from 2026-11-18 (`research/measurements/2026-11-17-filing-crosscheck-range.py`); promote total assets, equity and operating cash flow to a gate at 25 only if each stayed <= 5 on every one. The 2026-11-16 re-run was NOT met (operating cash flow 10; section 6). Read section 7 first: the check cannot see 20 companies whose filings the SEC's record stopped carrying, and the rule is unchanged by that. `research/2026-10-14-yahoo-vs-sec.md`

## What changed in the repo

- `f71a5d1 NIGHTLY_LOG 2026-12-07: gate results`
- `c9e4bc0 Question 5 answered: record the drop-leverage observation; plan, CLAUDE.md and the nightly prompt say so`
- `673b189 Regenerate the overview and page: 28 alternative weightings (summary.json)`
- `01877d8 Research engine: drop-leverage run; every row rerun after the registration (no other figure moved; 28 alternatives, 0 better, 0 worse)`
- `3a192d3 wip: NIGHTLY_LOG 2026-12-07 entry (research: what is Quality for?)`
- `252ac4f Register drop-leverage before its first run (research/2026-12-07-what-is-quality-for.md section 9.2)`
- `5f0a011 Research: what is Quality for? (plan/factor-lab.md question 5)`
- `af6e853 brief: data run 2026-12-07`
- `33d3280 data: screener run 2026-12-07 - 499 scored, top: EXPE HST VLO APA EG`

## The session's own account

> 2026-12-07 - RESEARCH. What is Quality for? (plan/factor-lab.md question 5, the last open weight question). Quality among large companies is a small raw premium kept mostly by the short side, a long-short hedge rather than a long-only one, and a value-trap guard; in this screener it is 85% profitability. No weight changes; leverage is where literature and practice disagree. Proposal OPEN (the page overstates two sentences); `drop-leverage` registered and run
> 
> **Health (rule 8, all five):** last code session ran? **failed** - `logs/nightly-2026-12-06_130000-midday.log` (failed: Cannot reach the git remote after 10 attempts over about 5 minutes (offline, or credentials unavailable). Skipping today's run.). Data loop published? yes - `logs/datarun-2026-12-07_020001.log` (completed; HEALTH: PASS). Evidence base at `1m`: 6 of 8 needed at the 1m horizon (64 rows, but overlapping windows are not independent; 165 rows across all horizons), newest 1m run date 2026-11-04 (33 days ago, bound 40). Priority 0: `allow_auto_apply` **false**. Top open roadmap item: **0.13, The Factor Lab** (age **56 days**; a standing programme, last advanced **3 days** ago per `plan/factor-lab.md` (bound 21)); also open: 0.14 54d. Shipped to readers: 10 commit(s) changed what a reader sees, 0 methodology change(s), in the last 7 days.
> 
> **The "failed" session, read:** not a loop fault. Every scheduled session from 2026-12-05 02:20 to
> 2026-12-06 13:00 (five code-loop starts, and the 12-05 02:03 data-loop catch-up) logged `Could not
> resolve host: github.com` - a weekend network outage on this machine. Each set its brief aside in
> `logs/MORNING_BRIEF.unpublished.md` and left the tree clean, as designed. The network was back by
> 02:00 today: the data run published (HEALTH: PASS) and this session's runner reached the remote at
> 06:00:03. Nothing to fix; no weekday data run was lost (the Friday run published at 02:00 on 12-04).
> **Tests:** baseline (the runner's, on `af6e853`) 4,738 passed, 1 skipped; dry-run OK. After: see
> Ship gates.
> **Owner queue / rotation:** no open proposal waiting (`write_brief.open_proposals()` was empty) and
> no `auto-rescue` stash. The top owner item (the instrument) has one remaining piece of work: the
> rebuild of the current months that three small fixes ride on (12-04 evening's Next 2). It needs
> about two and a half hours of rebuilding plus a full rerun and is a build, not a Monday; at 06:05
> with the 09:00 stop it would not have fitted with its gates. Deferred for that reason - it is the
> first thing for a session with a free afternoon (a 13:00 slot cannot fit it either; the next
> owner-run evening or a weekend 06:00 can). Today's focus taken as scheduled: question 5, the one
> weight question CLAUDE.md lists as "an open Monday".
> 
> ### Did
> 
> **1. `research/2026-12-07-what-is-quality-for.md` - complete.** Six papers read in parallel by
> sub-agents told the question and not the answer, plus the provider rulebooks; headline figures
> re-read by this session against the PDFs (Novy-Marx p. 13-14, QMJ Table 14 in full, Hsu-Kalesnik-Kose
> Tables 4-5 and p. 48, Piotroski's size sentence, Dimensional p. 3, Campbell et al. p. 23,
> Beneish et al. p. 75). What it finds:
> 
> - **Premium among large companies:** raw long-short about 0.2% a month at t 1.5-2.3 in every source
>   (Novy-Marx largest quintile 0.26, t 1.88; Ball et al. 0.20, t 1.48; QMJ largest decile 0.23,
>   t 2.15); alphas two to three times larger only because quality loads against value and the market.
> - **Held side:** about 0.1% a month over the market for a long-only holder (lab exp. 8 0.09, t 2.19;
>   QMJ big-quality CAPM alpha 0.10, t 2.26), 40-60% of the alpha - Quality keeps weak names out more
>   than it lifts strong ones in.
> - **Crash protection** is the long-short factor's negative beta: QMJ's raw return in severe bear
>   markets is 0.03% (t 0.03).
> - **Value-trap guard** is the role practice states most plainly, and the one the screener uses. But
>   the literature's *hedge* rests on quality against book-to-market; here Quality and Valuation
>   correlate **+0.13** within sector, so the screener does not carry it.
> - **Composition:** profitability (51 points) robust everywhere; leverage (20) nonrobust or
>   wrong-signed in the literature and in most index rulebooks - **the disagreement**; Piotroski (16)
>   weak among the largest third in the paper's own Table 4; Beneish and accruals (13) decayed.
> - **Measured on today's payload** (`research/measurements/2026-12-07-quality-composition.py`):
>   `roic`, `gross_profit_assets` and `net_debt_to_ebitda` carry 85% of the Quality score's
> ...

---

If a run says **refused by its publish gates** or **held back by its gates**, that is the safety
gates working: the live dashboard was left untouched rather than published with bad data.
`logs/` has the detail, and `ROLLBACK.md` covers undoing anything.

