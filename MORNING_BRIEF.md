# Morning Brief - Monday 21 December 2026, 06:43

Written automatically after each run. Newest state only - the full
history is in `NIGHTLY_LOG.md`.

## At a glance

| | |
|---|---|
| Data run (2 AM) | **completed** - last ran today |
| Code session (latest) | **completed** - last ran today |
| Dashboard data from | 2026-12-21 02:00 |
| Stocks scored | 498 |
| With a price | 498/498 |
| With an analyst target | 496/498 |
| Top 5 | APA, HST, EG, EXPE, BBY |
| Ranking's lean on growth | -0.029 (within the review's +-0.05 band; 2026-10-13 read -0.009) |
| Shipped to readers | 11 commit(s) changed what a reader sees, 0 methodology change(s), in the last 7 days |
| Evidence for weight changes | 6 of 8 needed at the 1m horizon (71 rows, but overlapping windows are not independent; 190 rows across all horizons), newest 1m run date 2026-11-18 (33 days ago, bound 40) |
| Context signals | up to 2 effective observations of 8 needed. Not enough for a t-statistic yet. |
| Inputs vs SEC filings | total assets 459/459 within 0.5%; operating cash flow 445/446 within 0.5%; net income 433/457 within 0.5%; market value 448/486 within 5%; 28 scored a quarter behind a filing over 30 days old; 1 with no filing in the cache for 165 days; filings cached 3 days ago |
| Top 25, worth a look | HST (#2: net income 1.29x after-tax operating income); EXPE (#4: equity 6.2% of assets); BBY (#5: a period behind its filings); CF (#7: net income 15% off the filing); DXCM (#9: operating cash flow 36% off the filing); PSX (#12: net income 1.28x after-tax operating income); ES (#15: a period behind its filings); TPR (#20: equity 5.2% of assets); NTAP (#24: a period behind its filings) |
| Data run timing | **20 min** total; slowest `fetch.tickers` 640 s, `fetch.retry` 141 s, `context.market_backdrop` 113 s; **45 tickers rate-limited** |
| Code-session login | 2026-12-30 20:32 (9 days) |
| Context coverage | options usable 446/498 (52 quotes-closed) - insider from SEC 498/498 - earnings variability 439 |

## Waiting for a decision

A session researched these, proposed a change and left it for review. The next
session decides and records why; you can also answer in `OWNER_FOCUS.md`.

- **reword the Quality Rationale sentence in `run_screener.py` (section 8.2) so it no longer lends ROIC gross profit's published evidence** - open today - `research/2026-12-21-the-form-of-profitability.md`

## Coming up

Dates the project has committed to. A past-due line stays until the session that
does it deletes it from `COMING_UP` in `scripts/write_brief.py`.

- 2026-12-28 (in 7 days) - The ATM implied volatility's and the put skew's first one-month reading under our own construction (published 2026-11-26): the record counts own_mid readings only, from the 2026-11-27 log; the source's readings are excluded, not spliced. Also re-run `research/measurements/2026-11-26-own-iv-coverage-universe.py` and say whether ours still covers about 418 ATM IVs and 327 skews. `METHODOLOGY_CHANGELOG.md`

## Things that needed attention

- Could not read .claude.json to verify trust: Cannot convert the JSON string because a dictionary that was converted from the string contains the duplicated keys 'c:/dev/snowboardpro' and 'C:/dev/snowboardpro'.

## What changed in the repo

- `2d7a3cb log: 2026-12-21 research session - the form of profitability`
- `c7a02d2 docs: the 12-07 note points at the 12-21 answer`
- `b5b2209 docs: point the 12-07 note and the prompt at the form-of-profitability answer`
- `c725edf research: the form of profitability - ROIC, gross profit, operating, cash (no weight change; one wording proposal OPEN)`
- `a0bd39e log: 2026-12-21 entry started`
- `505e1a4 wip: form-of-profitability note, sections 1-2`
- `7b32f91 wip: measurements for the form-of-profitability note (JKP size groups, roic against other forms)`
- `a97e71c brief: data run 2026-12-21`
- `d2ba529 data: screener run 2026-12-21 - 498 scored, top: APA HST EG EXPE BBY`
- `cbf02fa brief: code session 2026-12-20-midday`
- `433920c log: drop an unmeasured clause`
- `e3d63e2 log: word count measured`
- `ed4498e log: 2026-12-20 (13:00) - item 11 batch 7, item 11 finished`
- `796962e plan and owner item: item 11 batch 7, item 11 finished`
- `7776933 note section 27: counts corrected to what was read`

## The session's own account

> 2026-12-21 - RESEARCH: the form of profitability - ROIC, gross profit, operating profit, or cash? (the 12-07 note's "best next Monday")
> 
> **Health (rule 8, all five):** last code session ran? yes - `logs/nightly-2026-12-20_130001-midday.log` (completed). Data loop published? yes - `logs/datarun-2026-12-21_020001.log` (completed; HEALTH: PASS). Evidence base at `1m`: 6 of 8 needed at the 1m horizon (71 rows, but overlapping windows are not independent; 190 rows across all horizons), newest 1m run date 2026-11-18 (33 days ago, bound 40). Priority 0: `allow_auto_apply` **false**. Top open roadmap item: **0.13, The Factor Lab** (age **70 days**; a standing programme, last advanced **3 days** ago per `plan/factor-lab.md` (bound 21)); also open: 0.14 68d. Shipped to readers: 11 commit(s) changed what a reader sees, 0 methodology change(s), in the last 7 days.
> **Tests:** before 4,912 passed / 1 skipped / 0 failed (4:43, session start). After: **4,912 passed, 1 skipped, 0 failed** (4:56, on the final tree but this log). Gate 2 dry run completed normally. Gate 3: no published artifact touched. Gate 5 `rehearse_publish.py --changed-since origin/main` **PASSED** (page tests, claims gate, files restored byte for byte). Gate 4 clean.
> **Owner queue / rotation:** Monday's rotation (research). `git stash list` empty; no branch held back; no open proposals on arrival; no owner-session marker; data loop published 02:00 today, `1m` newest 33 days, inside 40. The top open owner item (2026-12-13, commodity ties) is being worked by the queue sessions; its next step (the empty-card line, 12-20 13:00 Next 1) is left for today's 13:00 session - Monday's 06:00 slot is the rotation's only research day and a deferral of the research would have been the third Monday running on other work (12-14 took the commodity question).
> 
> ### Did
> - **`research/2026-12-21-the-form-of-profitability.md`**, complete: the question the 12-07 note named as the
>   best next Monday - is Quality's 51 points of profitability (`roic` 29, `gross_profit_assets` 22, both
>   accrual-basis) in the right form for 500 large companies?
> - **Measured** (read-only, `research/measurements/2026-12-21-*.py` + `.json`): (1) eleven profitability forms
>   on the JKP mega- and large-cap factor portfolios, 1972-2020 and 2001-2020, with spanning regressions;
>   (2) `roic` against EBIT/assets, OCF/assets and gross profit within sector on today's run (+0.88 with
>   EBIT/assets, +0.63 with gross profit; IC floor bound for 6 of 424).
> - **Finding:** among large companies the ROIC analogue (EBIT / book enterprise value) and gross profit are
>   one premium - neither has an alpha on the other in any window. Cash forms (Ball et al.'s cash-based OP,
>   OCF/assets) span both over 1972-2020 (alpha 0.24-0.43%/mo, t 4-6) but **not 2001-2020** (every form
>   equal, no alpha anywhere), matching Ball et al.'s own Figure 1. ROIC's direct return evidence is the
>   thinnest of any form: Novy-Marx (2014) Russell 1000 raw 0.66%/yr (t 0.52), and gross profit subsumes it
>   (Table 3); HXZ's annual RNOA does not replicate (0.34, t 1.09). No factor provider read defines
>   profitability on invested capital; ROIC's home is valuation practice.
> - **Decision: no weight or composition change** (the reading rules: lab and literature must point the
>   same way; they do not, on either the ROIC-to-gross-profit shift or a cash form). **One proposal OPEN,
>   wording only**: the Quality Rationale sentence (`run_screener.py` line 909) lends ROIC gross profit's
>   published evidence (note section 8.2, suggested wording there).
> - Not registered in the research engine, with the reason (note 8.3: the engine cannot hold a cash metric,
>   and a registry edit stales all 34 rows for a result the note predicts).
> - Pointers: `prompts/nightly.md`'s example of an open Monday question and the 12-07 note's section 10 now
>   name today's answer (rule 9).
> 
> ### Evidence / research
> - Read and spot-checked in the PDFs (tables named in note section 9): Ball, Gerakos, Linnainmaa &
>   Nikolaev (2015, 2016, working-paper versions); Novy-Marx (2013, 2014); Hou, Xue & Zhang (2020, NBER WP);
>   Asness, Frazzini & Pedersen (2019). Fama & French (2015) via a sub-agent, not re-checked.
> - **Not read**, marked in the note: Fama & French (2018) *Choosing factors* (every route refused), Soliman
>   (2008), Gray & Carlisle, McKinsey *Valuation*, S&P Quality (403). Barra FaCS and FTSE ground rules read only
>   through a sub-agent's text extractor.
> - Three sub-agents read papers in parallel, told the question and not the expected answer; every headline
>   figure used was re-read in the PDF by this session, and one claim was corrected on checking (Ball 2015's
>   "cash flow" is earnings plus depreciation and deferred taxes, not GAAP OCF).
> 
> ### Methodology changed
> - None. No changelog entry (nothing that scores a stock moved).
> 
> ### Tried and rejected
> ...

---

If a run says **refused by its publish gates** or **held back by its gates**, that is the safety
gates working: the live dashboard was left untouched rather than published with bad data.
`logs/` has the detail, and `ROLLBACK.md` covers undoing anything.

<!-- run-status {"date":"2026-12-21","published":true,"v":1} -->
