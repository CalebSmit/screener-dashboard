# Morning Brief - Monday 21 December 2026, 13:44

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
| Shipped to readers | 13 commit(s) changed what a reader sees, 0 methodology change(s), in the last 7 days |
| Evidence for weight changes | 6 of 8 needed at the 1m horizon (71 rows, but overlapping windows are not independent; 190 rows across all horizons), newest 1m run date 2026-11-18 (33 days ago, bound 40) |
| Context signals | up to 2 effective observations of 8 needed. Not enough for a t-statistic yet. |
| Inputs vs SEC filings | total assets 459/459 within 0.5%; operating cash flow 445/446 within 0.5%; net income 433/457 within 0.5%; market value 448/486 within 5%; 28 scored a quarter behind a filing over 30 days old; 1 with no filing in the cache for 165 days; filings cached 3 days ago |
| Top 25, worth a look | HST (#2: net income 1.29x after-tax operating income); EXPE (#4: equity 6.2% of assets); BBY (#5: a period behind its filings); CF (#7: net income 15% off the filing); DXCM (#9: operating cash flow 36% off the filing); PSX (#12: net income 1.28x after-tax operating income); ES (#15: a period behind its filings); TPR (#20: equity 5.2% of assets); NTAP (#24: a period behind its filings) |
| Data run timing | **20 min** total; slowest `fetch.tickers` 640 s, `fetch.retry` 141 s, `context.market_backdrop` 113 s; **45 tickers rate-limited** |
| Code-session login | 2026-12-30 20:32 (9 days) |
| Context coverage | options usable 446/498 (52 quotes-closed) - insider from SEC 498/498 - earnings variability 439 |

## Coming up

Dates the project has committed to. A past-due line stays until the session that
does it deletes it from `COMING_UP` in `scripts/write_brief.py`.

- 2026-12-28 (in 7 days) - The ATM implied volatility's and the put skew's first one-month reading under our own construction (published 2026-11-26): the record counts own_mid readings only, from the 2026-11-27 log; the source's readings are excluded, not spliced. Also re-run `research/measurements/2026-11-26-own-iv-coverage-universe.py` and say whether ours still covers about 418 ATM IVs and 327 skews. `METHODOLOGY_CHANGELOG.md`

## Things that needed attention

- Could not read .claude.json to verify trust: Cannot convert the JSON string because a dictionary that was converted from the string contains the duplicated keys 'c:/dev/snowboardpro' and 'C:/dev/snowboardpro'.
- GATE 5 note: ENGINE CHANGED since run 2aebaca6a413 was scored (industry_view.py, run_screener.py): this rehearsal shows the new page code on that run's old scores, so the next 02:00 run is the first to put the new scores before the claims gate. A page branch keyed on a new payload field needs a test that sets the field in the browser (prompts/nightly.md, section 4).

## What changed in the repo

- `0a941b0 log: 2026-12-21 (13:00) - profitability wording decided; the empty-card line`
- `5d383ae docs: the empty-card line - note section 28, plan, inventory, owner item`
- `d9d1296 industry view: CHRW pinned to diesel; EL and WAB read; a company read and found to name none says so`
- `4655618 wip: a company set apart with no link says none was found in its own filing`
- `8c8b874 methodology page: Quality's rationale no longer lends ROIC gross profit's evidence`
- `e0fcd05 brief: code session 2026-12-21`
- `2d7a3cb log: 2026-12-21 research session - the form of profitability`
- `c7a02d2 docs: the 12-07 note points at the 12-21 answer`
- `b5b2209 docs: point the 12-07 note and the prompt at the form-of-profitability answer`
- `c725edf research: the form of profitability - ROIC, gross profit, operating, cash (no weight change; one wording proposal OPEN)`
- `a0bd39e log: 2026-12-21 entry started`
- `505e1a4 wip: form-of-profitability note, sections 1-2`
- `7b32f91 wip: measurements for the form-of-profitability note (JKP size groups, roic against other forms)`
- `a97e71c brief: data run 2026-12-21`
- `d2ba529 data: screener run 2026-12-21 - 498 scored, top: APA HST EG EXPE BBY`

## The session's own account

> 2026-12-21 (13:00) - QUEUE: carrying on from the 06:00 entry's Next 1 - decide the form-of-profitability proposal, then the empty-card line
> 
> **Health (rule 8, all five):** last code session ran? yes - `logs/nightly-2026-12-21_060000.log` (completed). Data loop published? yes - `logs/datarun-2026-12-21_020001.log` (completed; HEALTH: PASS). Evidence base at `1m`: 6 of 8 needed at the 1m horizon (71 rows, but overlapping windows are not independent; 190 rows across all horizons), newest 1m run date 2026-11-18 (33 days ago, bound 40). Priority 0: `allow_auto_apply` **false**. Top open roadmap item: **0.13, The Factor Lab** (age **70 days**; a standing programme, last advanced **3 days** ago per `plan/factor-lab.md` (bound 21)); also open: 0.14 68d. Shipped to readers: 13 commit(s) changed what a reader sees, 0 methodology change(s), in the last 7 days.
> **Tests:** before 4,912 passed / 1 skipped / 0 failed (4:40, session start). After: **4,915 passed, 1 skipped, 0 failed** (4:53; three new tests), on the code tree - only docs and this log followed. Gate 2 dry run completed normally. Gate 5 `rehearse_publish.py --changed-since origin/main` **PASSED** (page tests, claims gate, files restored byte for byte); it printed ENGINE CHANGED (`industry_view.py`, `run_screener.py`) - handled per section 4: the old "nothing is stated" assertion is rewritten, and a browser test sets the new payload field `industries.read` both ways. Gate 3: pages rebuilt with `scripts/rebuild_page.py`, payload byte-identical. Gate 4 clean.
> **Owner queue / rotation:** the 06:00 entry's Next 1 (decide the OPEN proposal - the brief's "Waiting for a decision" item), then the top open owner item's next step (2026-12-13 commodity ties: the empty-card line). `git stash list` empty; no branch held back; no owner-session marker; data loop published 02:00 today; `1m` newest 33 days, inside 40.
> 
> ### Did
> - **Decided `research/2026-12-21-the-form-of-profitability.md` section 8.2: ACCEPTED, reworded** (section 8.2.1).
>   The defect is real - Novy-Marx (2013) is the gross profitability premium, so "ROIC measures profitability,
>   the part of quality with the strongest published evidence (Novy-Marx 2013; ...)" put a gross-profit result
>   behind ROIC. **But the suggested replacement was wrong in its turn**: re-reading Hsu, Kalesnik & Kose
>   (2019) in the PDF, ROIC is one of their seven profitability definitions (Table 3, p. 50) and one of the six
>   provider quality indexes they survey uses ROIC (Table 1, p. 45; "the two ... most robust", p. 54). So
>   "gross profit, the form that evidence is for" would have misstated one of the two citations, and the note's
>   practice section ("no provider defines profitability on invested capital") is corrected in place. Built:
>   "Profitability, measured here by gross profit over assets and ROIC, has the strongest published evidence
>   in quality (Novy-Marx 2013, on gross profit; Hsu, Kalesnik & Kose 2019)". Overview and page regenerated;
>   guard test added. Quality section 1,051 -> 1,059 words (budget 1,065; the first draft at 1,076 failed the
>   budget test and was cut, not the budget raised).
> - **The empty-card line** (12-20 13:00 Next 1; note `research/2026-12-13-commodity-ties.md` section 28).
>   Read CHRW, EL and WAB on their current 10-Ks. **C.H. Robinson meets the bar** - "NAST total revenues and
>   direct costs decreased primarily due to lower fuel surcharges driven by a year-over-year decrease in
>   diesel fuel prices" - and is pinned `tied` to diesel like Expeditors; Estée Lauder (essential oils,
>   alcohols, specialty chemicals; no price effect) and Wabtec (a list) go to `checked`. Second reader: CHRW
>   confirmed after rewording (taken), EL and WAB confirmed; I read EL's market-risk section myself where the
>   reader could not reach it (currencies only).
> - With every empty list now read, the 12-13 silence (pinned because three were unread) is reversed: the
>   card of a company set apart and read says **"No commodity link was found in its own filing."** - the same
>   finding the page already printed for a researched industry. Keyed on a new payload field,
>   `industries.read` (built from the links file's `checked` block), not on the empty list alone: **caught
>   before shipping** that the live payload still lists CHRW as empty until 02:00, so the first version would
>   have told CHRW's readers "none found" for ten hours. An invariant test fails if an empty list lacks a
>   reading. Claim `context.researched_links` reworded and given both new tests.
> - **Looked at the rehearsed page** (its `dashboard.html`; the folder's `index.html` is a stale copy - noted
>   for anyone else screenshotting there): at 1440 Darden 224 -> 273px and Wabtec 336 -> 385 with the line;
>   CHRW 335px with its diesel row, sentence, filing link and "Its price has not followed crude oil this year"
>   (tie 1%). At 375 the card is in a folded section, so read as text: the line and CHRW's row read correctly.
> - Word counts: the methodology +8 (above); the card line is 9 words on 14 cards, nothing removed; CHRW's
>   sentence 18 words (bound 20).
> 
> ### Evidence / research
> - Hsu, Kalesnik & Kose (2019), *What Is Quality?*, FAJ 75(2) 44-61, doi:10.1080/0015198X.2019.1567194 -
>   read this session in `data/papers/ra-what-is-quality-faj-2019.pdf`, Tables 1, 3, 4, 5 (pp. 45, 50, 52, 54).
>   Per-variable results (online Table S1) **not obtained**.
> - Novy-Marx (2013) - the title and sorts are gross profit; not re-read beyond that.
> ...

---

If a run says **refused by its publish gates** or **held back by its gates**, that is the safety
gates working: the live dashboard was left untouched rather than published with bad data.
`logs/` has the detail, and `ROLLBACK.md` covers undoing anything.

<!-- run-status {"date":"2026-12-21","published":true,"v":1} -->
