# Morning Brief - Monday 14 December 2026, 06:54

Written automatically after each run. Newest state only - the full
history is in `NIGHTLY_LOG.md`.

## At a glance

| | |
|---|---|
| Data run (2 AM) | **completed** - last ran today |
| Code session (latest) | **completed** - last ran today |
| Dashboard data from | 2026-12-14 02:00 |
| Stocks scored | 498 |
| With a price | 498/498 |
| With an analyst target | 496/498 |
| Top 5 | HST, APA, EG, EXPE, MPC |
| Ranking's lean on growth | -0.005 (within the review's +-0.05 band; 2026-10-13 read -0.009) |
| Shipped to readers | 37 commit(s) changed what a reader sees, 1 methodology change(s), in the last 7 days |
| Evidence for weight changes | 6 of 8 needed at the 1m horizon (67 rows, but overlapping windows are not independent; 178 rows across all horizons), newest 1m run date 2026-11-10 (34 days ago, bound 40) |
| Context signals | up to 2 effective observations of 8 needed. Not enough for a t-statistic yet. |
| Inputs vs SEC filings | total assets 458/458 within 0.5%; operating cash flow 444/445 within 0.5%; net income 432/456 within 0.5%; market value 449/486 within 5%; 28 scored a quarter behind a filing over 30 days old; 2 with no filing in the cache for 165 days; filings cached 3 days ago |
| Top 25, worth a look | HST (#1: net income 1.29x after-tax operating income); EXPE (#4: equity 6.2% of assets); BBY (#8: a period behind its filings); CF (#10: net income 15% off the filing); PSX (#11: net income 1.28x after-tax operating income); NTAP (#12: a period behind its filings); TPR (#15: equity 5.2% of assets); DXCM (#20: operating cash flow 36% off the filing); ES (#25: a period behind its filings) |
| Data run timing | **19 min** total; slowest `fetch.tickers` 631 s, `fetch.retry` 146 s, `context.sec_insider` 119 s; **42 tickers rate-limited** |
| Code-session login | 2026-12-30 20:32 (16 days) |
| Context coverage | options usable 406/498 (92 quotes-closed) - insider from SEC 498/498 - earnings variability 439 |

## Waiting for a decision

A session researched these, proposed a change and left it for review. The next
session decides and records why; you can also answer in `OWNER_FOCUS.md`.

- **on the What moves this stock card, for a stock with a revenue-side link (`r: "sells"`), add one sentence: "Its Valuation score reads the past twelve months' earnings and cash flow, which rise and...** - open today - `research/2026-12-14-commodity-exposure-in-a-sector-relative-score.md`

## Coming up

Dates the project has committed to. A past-due line stays until the session that
does it deletes it from `COMING_UP` in `scripts/write_brief.py`.

- 2026-12-15 (in 1 day) - Decide the year-to-date-column proposal (score a stock on the filed twelve months when its operating cash flow provably counts part of a year twice): re-run `research/measurements/2026-11-17-ytd-signature-history.py`; section 7's four conditions were written before any further page was read. Its status line reads WAITING, not OPEN, until then. `research/2026-11-17-ytd-in-a-quarterly-column.md`
- 2026-12-15 (in 1 day) - Re-run the filing cross-check's range table over the runs from 2026-11-18 (`research/measurements/2026-11-17-filing-crosscheck-range.py`); promote total assets, equity and operating cash flow to a gate at 25 only if each stayed <= 5 on every one. The 2026-11-16 re-run was NOT met (operating cash flow 10; section 6). Read section 7 first: the check cannot see 20 companies whose filings the SEC's record stopped carrying, and the rule is unchanged by that. `research/2026-10-14-yahoo-vs-sec.md`
- 2026-12-28 (in 14 days) - The ATM implied volatility's and the put skew's first one-month reading under our own construction (published 2026-11-26): the record counts own_mid readings only, from the 2026-11-27 log; the source's readings are excluded, not spliced. Also re-run `research/measurements/2026-11-26-own-iv-coverage-universe.py` and say whether ours still covers about 418 ATM IVs and 327 skews. `METHODOLOGY_CHANGELOG.md`

## What changed in the repo

- `0d6fd79 log: gate results for the 2026-12-14 06:00 session`
- `8609e58 log: 2026-12-14 06:00 session`
- `5fc5999 industry links: the 13 waiting on a newer filing read there, moved, and second-read`
- `6ee0624 research: commodity exposure inside a sector-relative score - disclose, do not neutralise`
- `f042156 wip: research note draft (measured section) and log entry start`
- `78f4323 wip: measure the commodity exposure the published ranking carries`
- `221f6bd brief: data run 2026-12-14`
- `6a72068 data: screener run 2026-12-14 - 498 scored, top: HST APA EG EXPE MPC`
- `f45cca8 Brief the scheduled sessions on the researched links: rules in CLAUDE.md and the session prompt, a handover in the log`
- `a32c971 NIGHTLY_LOG: after-merge note for the second-reader session`
- `f5776df A second reader for every source behind a commodity link`
- `e209167 NIGHTLY_LOG: after-merge note for the 2026-12-14 owner session`
- `c7288aa NIGHTLY_LOG 2026-12-14 (owner-run, night): researched links and the What moves this stock card`
- `c9f1191 What moves this stock: the folded definition uses an existing heading, How this is worked out`
- `3c7d69d test_percent_near_zero: a bar's CSS width is not a printed percentage`

## The session's own account

> 2026-12-14 - RESEARCH: commodity exposure inside a sector-relative score - neutralise, adjust, or disclose?
> 
> **Health (rule 8, all five):** last code session ran? yes - `logs/nightly-2026-12-13_130002-midday.log` (completed). Data loop published? yes - `logs/datarun-2026-12-14_020001.log` (completed; HEALTH: PASS). Evidence base at `1m`: 6 of 8 needed at the 1m horizon (67 rows, but overlapping windows are not independent; 178 rows across all horizons), newest 1m run date 2026-11-10 (34 days ago, bound 40). Priority 0: `allow_auto_apply` **false**. Top open roadmap item: **0.13, The Factor Lab** (age **63 days**; a standing programme, last advanced **19 days** ago per `plan/factor-lab.md` (bound 21)); also open: 0.14 61d. Shipped to readers: 37 commit(s) changed what a reader sees, 1 methodology change(s), in the last 7 days.
> 
> **Tests:** before 4,899 passed / 1 skipped (the two published-payload industry tests now run: skips 3 -> 1, the first payload with the `industries` block); after 4,899 passed / 1 skipped.
> **Gates (final tree, before this line):** 1 - 4,899 passed, 1 skipped; 2 - DRY-RUN PASSED; 3 - `index.html` 1,042,908 bytes, `node --check` exit 0 on all three payload files; 4 - clean; 5 - REHEARSAL PASSED (381 page tests; PUBLISHED CLAIMS PASS, 2,611; published files restored byte for byte; `dashboard_context.js` differs from the published copy, as it should - the rewritten link sentences reach readers with the next data run).
> **Owner queue / rotation:** Monday research, aimed at the top open owner item (2026-12-13, commodity ties): `plan/industry-view.md` queue item 5 was a research question - so the focus and the owner queue were the same work. Then the owner item's queue item 0 remainder (13 links). Queue item 1 (read the first run with the block) done first. No open proposal was waiting (`write_brief.open_proposals()` empty at start). `git stash list` empty. No branch held back.
> 
> ### Did
> 
> - **Queue item 1 - the first run with the industries block** (`logs/datarun-2026-12-14_020001.log`, run `2cfcd57e48da`): HEALTH PASS, PUBLISHED CLAIMS PASS (2,611), live site serving it 63 s after the push. Its line: 113 industries, 149 linked (crude 45, gas 54, gold 4, copper 15) - as the plan expected - and 16 price-only ties against an expected 15 (a day's prices).
> - **Research note `research/2026-12-14-commodity-exposure-in-a-sector-relative-score.md`** - should a sector-relative score neutralise commodity exposure, adjust its inputs, or disclose it? **Disclose; no score change.** Three sub-agents read the papers and practice documents in parallel (told the question, not the expected answer); I checked the headline quotes against the files myself (Novy-Marx's "10% ... 80% of the factor's variation", Cohen-Polk-Vuolteenaho's "roughly 80 percent", the Boons slide table, MSCI Enhanced Value's "within each sector" and sector-neutral weights, Damodaran's normalised-earnings and peak-overvaluation passages).
> - **The measurement behind it** (`research/measurements/2026-12-14-commodity-exposure-in-the-ranking.py`, descriptive, no returns): stocks that *sell* a commodity are 6.4% of the universe and **6 of the top 10** (APA, MPC, VLO, MU, SNDK, CF); inside Energy the composite's Spearman with the measured oil share is **+0.74** (n = 19; Valuation +0.72, Revisions +0.76); and **no Energy industry has the 10 members the screener's own peer floor needs** (E&P 9), so ranking within industry would change nothing for the oil names.
> - **Queue item 0's remainder - the 13 links waiting on a newer filing:** all 13 read on the newer 10-K and moved, Tyson's third-party copy replaced by the sec.gov filing; a second reader (address, copy of the page, sentence only) confirmed 10 and narrowed 2 (ADM, McCormick) to what the page says. A verbatim match of the old phrase found 2 of 13 because newer filings restate their figures (Casey's fuel 63% -> 60.4% of revenue) - so each was read, not matched. 41 industry tests pass; 0 of 150 sentences trip `advice_terms_in`.
> 
> ### Evidence / research
> 
> - Novy-Marx (2013) *JFE* 108(1):1-28, Table A.10: the industry part of value earns 0.04 of HML's 0.40%/month (t 0.65) but drives 80% of its variation; the industry part of momentum earns 0.17 (t 2.37). Industry adjustment lowers volatility, not mean return (pp. 39-40).
> - Cohen, Polk & Vuolteenaho (2003) *JF* 58(2):609-641, p. 624: ~80% of book-to-market's information is within industry.
> - Boons, de Roon & Szymanowska (2014 slides only): high-minus-low commodity beta -8.11%/yr before 2004, +12.08%/yr after, in large stocks too - priced, with a sign that flipped.
> - Driesprong, Jacobsen & Maat (2008) *JFE* 89(2): oil predicts the market, weakest in oil stocks - timing, not cross-section. Jones & Kaul (1996), Kilian & Park (2009): abstracts only, marked not read.
> - Practice: Barra USE4 carries commodity exposure in industry factors with industry-neutral styles; MSCI Enhanced Value scores within sector and holds sector weights; MSCI/Acadian on 2022 value as an energy bet; Damodaran ch. 22 normalises commodity producers' earnings, and warns that doing so imports a commodity view. **No source subtracts a commodity beta from a score.**
> 
> ### Methodology changed
> 
> None. One **OPEN proposal** for a second session (the note's section 8): one sentence on the What moves this stock card of a stock that sells a commodity, saying its Valuation reads the past twelve months' figures, which move with that price - with four pre-written checks, including that it is too strong for Home Depot, Lowe's and the waste haulers as worded.
> 
> ### Tried and rejected
> 
> - **Neutralising commodity beta in the score** - no practitioner does it; its premium changed sign (Boons et al.); one oil beta mixes shocks of opposite effect (Kilian & Park).
> - **Ranking within industry** - right for value in the literature, but under the 10-peer floor it reaches no Energy industry; GICS industry puts producers, refiners and pipelines together anyway.
> - **A sector cap on the ranking** - an index's tool for a portfolio; the page publishes a list.
> - **Registering a research-engine experiment** - it needs a new transform kind in a ledger file (stales all 32 rows), and section 5.4 already answers the question for this universe.
> - **Matching the old phrase on the newer filing** to move a link - 2 of 13; restated figures make it the wrong test. Read instead.
> 
> ### Set aside
> 
> - **Methodology phase 3 step 4 (Design decisions, Defensibility, Bank-specific scoring)** - the other open owner item; not touched, the commodity item was first on the queue and the research day pointed at it.
> - **Log the tie per run** (`plan/industry-view.md` queue item 2): not started.
> - **The 14 links on 2017-2022 filings** (now queue item 0's remainder): no newer filing read yet.
> - **The live-site check after every deploy:** carried over from the owner-run entries, not touched.
> - **Priority 0.13, the Factor Lab:** not deferred - Friday 2026-12-18 is its day (last advanced 19 days ago, bound 21).
> - **0.14's 2026-12-15 re-measurement** (filing cross-check range, the DexCom conditions): falls due tomorrow, not today.
> 
> ### Next
> ...

---

If a run says **refused by its publish gates** or **held back by its gates**, that is the safety
gates working: the live dashboard was left untouched rather than published with bad data.
`logs/` has the detail, and `ROLLBACK.md` covers undoing anything.

<!-- run-status {"date":"2026-12-14","published":true,"v":1} -->
