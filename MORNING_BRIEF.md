# Morning Brief - Saturday 02 January 2027, 06:45

Written automatically after each run. Newest state only - the full
history is in `NIGHTLY_LOG.md`.

## At a glance

| | |
|---|---|
| Data run (2 AM) | **failed** - last ran today |
| Code session (latest) | **completed** - last ran today |
| Dashboard data from | 2027-01-01 02:57 |
| Stocks scored | 498 |
| With a price | 498/498 |
| With an analyst target | 496/498 |
| Top 5 | HST, APA, EG, BBY, CF |
| Ranking's lean on growth | -0.026 (within the review's +-0.05 band; 2026-10-13 read -0.009) |
| Shipped to readers | 19 commit(s) changed what a reader sees, 5 methodology change(s), in the last 7 days |
| Evidence for weight changes | 7 of 8 needed at the 1m horizon (80 rows, but overlapping windows are not independent; 218 rows across all horizons), newest 1m run date 2026-12-01 (32 days ago, bound 40) |
| Context signals | up to 2 effective observations of 8 needed. Not enough for a t-statistic yet. |
| Revenue source | **SEC filings** - Yahoo served none for 503 of 503; **17** read a fiscal year behind their newest 10-K, because Yahoo's annual statement has not added it (A, ADI, AMAT, AVGO, BDX, CIEN and 11 more); 1 with no 10-K for Yahoo's year, fiscal-year revenue empty (CLX) |
| Context coverage | options usable 408/498 - insider from SEC 498/498 - earnings variability 439 |

## Things that needed attention

- Could not read .claude.json to verify trust: Cannot convert the JSON string because a dictionary that was converted from the string contains the duplicated keys 'c:/dev/snowboardpro' and 'C:/dev/snowboardpro'.
- GATE 5 note: ENGINE CHANGED since run cb5b123f9b2c was scored (run_screener.py): this rehearsal shows the new page code on that run's old scores, so the next 02:00 run is the first to put the new scores before the claims gate. A page branch keyed on a new payload field needs a test that sets the field in the browser (prompts/nightly.md, section 4).

## What changed in the repo

- `fe885c1 log: 2027-01-02 weekend - industry-view item 3 decided, keep weekly`
- `e3db737 research: daily or weekly moves for the commodity tie - keep weekly (industry-view item 3)`
- `a3109dc wip: industry-view item 3 decided (keep weekly), pointers from the plan and the 12-13 note`
- `f653646 wip: note - daily or weekly commodity ties, measured sections`
- `e654693 wip: measurement - daily vs weekly commodity ties on the same year (industry-view item 3)`
- `bff7c85 home sections: an open section's text and figures run the width of its card`
- `09bab0f stock sheet: About leads, then the analysts' range; Why it ranks here off the sheet until a case-against row asks for it`
- `70b9dd6 stock sheet: How it adds up starts folded, text runs the width; Holdings' shortcut, filter and guide mention off`
- `aca3212 records: the afternoon's dashboard changes; My Holdings off the page noted in the settled table`
- `39655bc dashboard: section cards and bands, traits on the score tiles, a new mark; My Holdings off the page`
- `53fc95d stock sheet and guide: the sentences open on request at every width`
- `e3ffac8 brief: code session 2027-01-01-midday`
- `b91bea0 log: 2027-01-01 13:00 - the lab's library refresh`
- `1ccd85f plan: factor lab progress - the 2027-01-01 library refresh (not an experiment)`
- `2c66d53 lab: the monthly library refresh - French files to October 2026 on the 202610 CRSP release, which revised history`

## The session's own account

> 2027-01-02 - WEEKEND. Work the single highest-value open item: OWNER_FOCUS.md first, then the top of CLAUDE.md "Current priorities", then the queues in plan/. Finish it end to end.
> 
> **Health (rule 8, all five):** last code session ran? yes - `logs/nightly-2027-01-01_130000-midday.log` (completed). Data loop published? yes - `logs/datarun-2027-01-01_025707.log` (completed; HEALTH: PASS). Evidence base at `1m`: **80 rows, newest 2026-12-01 (32 days ago, bound 40), 7 effective of 8.** Priority 0: `allow_auto_apply` **false**. Top open roadmap item: **0.13, The Factor Lab** (opened 2026-10-12, **82 days**; standing programme, last advanced **1 day** ago, bound 21); also open: 0.14, 80 days. Shipped to readers: 19 commits, 5 methodology changes, in the last 7 days. No branch held back.
> **Tests:** before 5,582 passed / 16 skipped / 0 failed; after 5,582 / 16 / 0 (the skips are 7 more than yesterday's 13:00 baseline of 9, already so on arrival, before any change). Gate 2 dry run OK; gate 3 `index.html` 1,101,374 bytes; gate 5 `rehearse_publish.py --changed-since main` PASSED.
> **Owner queue / rotation:** `git stash list` empty; no owner marker; no open proposal. Owner items: the second opinion is owner-run; fewer-words phase 4, SEO, universe phase 2 wait on his word. Took the commodity item's next non-owner step, `plan/industry-view.md` queue item 3 (daily vs weekly tie). Recent entries had listed it as "owner's call", but the plan asks for a comparison then a choice, which is a session's work.
> 
> ### Did
> - **Decided item 3: keep weekly.** `research/2027-01-02-daily-or-weekly-commodity-ties.md`, measured by `research/measurements/2027-01-02-daily-vs-weekly-commodity-ties.py` on the published run (`cb5b123f9b2c`), with one Yahoo download of the same 498 stocks' daily closes over the same year (weekly shares rebuilt from it match the run's at Pearson 0.987-0.998).
> - What it found:
>   - For oil the two intervals rank the 45 linked stocks alike (Spearman 0.97), but daily shares are about half the size. The refiners MPC, PSX and VLO read 0.36, 0.35 and 0.30 weekly and 0.15 daily.
>   - At the page's 0.20 bar, **9 oil-linked stocks would flip to "has not followed crude oil this year"** (ADM, DAL, LUV, MPC, PPG, PSX, SHW, TRGP, VLO).
>   - The gap is not the settlement-time gap: over 90% of the summed same-day and next-day slope is on the same day for oil and copper.
>   - Daily is steadier from one half-year to the next (oil 0.88 against weekly 0.52).
>   - The weekly chance ties (gold: MRNA, BA, ALB) are already unprinted, since no tie is named without a researched link.
> - Plan item 3 is marked DECIDED with a Progress bullet; the 2026-12-13 note's question 2 points to the new note. There is a dated line under the commodity item in `OWNER_FOCUS.md` (the item stays open; its other rows are his).
> 
> ### Evidence / research
> - Read:
>   - Levi & Welch (2017) *JFQA* 52(2):427-463 - daily for beta precision.
>   - Welch (2022) *CFR* 11:37-64.
>   - Dominguez & Tesar (2006) *JIE* 68:188-218 - measured exposure rises with horizon.
>   - Joseph, Lambertides & Savva (2015) *JIFMIM* 37:54-76 - 6.99% of firms at 1 day, 13.73% at 5 days.
>   - Toth & Kertesz, arXiv:0704.1099.
>   - CME settlement times, and Bloomberg's weekly 2-year default (BYU guide). I re-checked both on the pages myself.
> - Not read, and marked so in the note: Epps (1979), Bodnar & Wong (2003), Chow, Lee & Solt (1997) and Asadi et al. (2023).
> - Not obtained: Scholes & Williams, Dimson, Tufano, Jin & Jorion, Boyer & Filion.
> - No IC or backtest figure was used.
> 
> ### Methodology changed
> - None. The score is untouched, and so is the page.
> 
> ### Tried and rejected
> - A daily version at a bar re-derived for chance (0.048 for 249 days). It would flag 50 stocks for oil, 33 for gold and 99 for copper, and choosing a lower magnitude bar after seeing these numbers is what the 2026-12-13 rule forbids.
> - A Dimson next-day term to rescue daily: it adds 0.006 for oil (0.198 -> 0.204).
> 
> ### Set aside
> - 13:00 Next 1 (Cooper, Gulen & Schill Panel C) and 06:00 Next 2: that is lab Friday work (2027-01-08).
> - 13:00 Next 2 (the February library refresh): that is dated work.
> - The owner-run look on `lab.html` and `research.html`: design work, which nightly sessions do not take on.
> - Carried unchanged:
>   - Book value among mega-caps.
>   - `plan/industry-view.md` items 6 and 7 (the owner's call) and 9 (rule 5).
>   - Item 2's log, which is read from 2027-01-28.
>   - Fewer-words phase 4, SEO and universe phase 2, which wait on the owner.
>   - The second opinion's open questions, which are his.
> ...

---

If a run says **refused by its publish gates** or **held back by its gates**, that is the safety
gates working: the live dashboard was left untouched rather than published with bad data.
`logs/` has the detail, and `ROLLBACK.md` covers undoing anything.

<!-- run-status {"date":"2027-01-01","published":true,"v":1} -->
