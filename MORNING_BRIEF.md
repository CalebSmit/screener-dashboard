# Morning Brief - Thursday 10 December 2026, 18:33

Written automatically after each run. Newest state only - the full
history is in `NIGHTLY_LOG.md`.

## At a glance

| | |
|---|---|
| Data run (2 AM) | **completed** - last ran today |
| Code session (latest) | **completed** - last ran today |
| Dashboard data from | 2026-12-10 18:00 |
| Stocks scored | 498 |
| With a price | 498/498 |
| With an analyst target | 496/498 |
| Top 5 | HST, APA, EG, MPC, EXPE |
| Ranking's lean on growth | +0.001 (within the review's +-0.05 band; 2026-10-13 read -0.009) |
| Shipped to readers | 24 commit(s) changed what a reader sees, 1 methodology change(s), in the last 7 days |
| Evidence for weight changes | 6 of 8 needed at the 1m horizon (66 rows, but overlapping windows are not independent; 174 rows across all horizons), newest 1m run date 2026-11-06 (34 days ago, bound 40) |
| Context signals | up to 2 effective observations of 8 needed. Not enough for a t-statistic yet. |
| Inputs vs SEC filings | total assets 457/457 within 0.5%; operating cash flow 443/444 within 0.5%; net income 431/455 within 0.5%; market value 448/484 within 5%; 28 scored a quarter behind a filing over 30 days old; 3 with no filing in the cache for 165 days; filings cached 7 days ago - **see the ATTENTION note below** |
| Top 25, worth a look | HST (#1: net income 1.29x after-tax operating income); EXPE (#5: equity 6.2% of assets); BBY (#8: a period behind its filings); PSX (#9: net income 1.28x after-tax operating income); CF (#11: net income 15% off the filing); NTAP (#12: a period behind its filings); TPR (#13: equity 5.2% of assets); DXCM (#16: operating cash flow 36% off the filing) |
| Data run timing | **26 min** total; slowest `fetch.tickers` 686 s, `snapshot` 303 s, `context.options_pass` 220 s; **33 tickers rate-limited** |
| Code-session login | 2026-12-30 20:32 (20 days) |
| Context coverage | options usable 432/498 - insider from SEC 498/498 - earnings variability 438 |

## Coming up

Dates the project has committed to. A past-due line stays until the session that
does it deletes it from `COMING_UP` in `scripts/write_brief.py`.

- 2026-12-14 (in 4 days) - If the 02:00 run is still refused because Yahoo serves no "Total Revenue", the owner's choice falls due: publish without the four revenue inputs, or keep waiting (OWNER_FOCUS.md 2026-12-08 item). If the series came back, close that item instead. `research/2026-12-08-yahoo-stopped-returning-total-revenue.md`
- 2026-12-15 (in 5 days) - Decide the year-to-date-column proposal (score a stock on the filed twelve months when its operating cash flow provably counts part of a year twice): re-run `research/measurements/2026-11-17-ytd-signature-history.py`; section 7's four conditions were written before any further page was read. Its status line reads WAITING, not OPEN, until then. `research/2026-11-17-ytd-in-a-quarterly-column.md`
- 2026-12-15 (in 5 days) - Re-run the filing cross-check's range table over the runs from 2026-11-18 (`research/measurements/2026-11-17-filing-crosscheck-range.py`); promote total assets, equity and operating cash flow to a gate at 25 only if each stayed <= 5 on every one. The 2026-11-16 re-run was NOT met (operating cash flow 10; section 6). Read section 7 first: the check cannot see 20 companies whose filings the SEC's record stopped carrying, and the rule is unchanged by that. `research/2026-10-14-yahoo-vs-sec.md`

## Things that needed attention

- ok   ATTENTION - 1 stock(s) now carry a market value implying a share count over 10% from the one their filings report, which the published page does not: DELL +11.6%. Usually a completed acquisition or a split: the market value is right and every valuation ratio built on it has moved, while the earnings behind those ratios have not. Not a refusal - see research/2026-11-09-share-counts-and-corporate-actions.md.
- GATE 5 note: ENGINE CHANGED since run d6b47dd892a7 was scored (filed_revenue.py, market_context.py, run_screener.py, track_record.py): this rehearsal shows the new page code on that run's old scores, so the next 02:00 run is the first to put the new scores before the claims gate. A page branch keyed on a new payload field needs a test that sets the field in the browser (prompts/nightly.md, section 4).

## What changed in the repo

- `a035fb9 data: screener run 2026-12-10 - 498 scored, top: HST APA EG MPC EXPE`
- `a7265bf brief: code session 2026-12-10-midday`
- `2a0fa26 NIGHTLY_LOG 2026-12-10 (13:00): Before you decide shortened; owner item 3 done`
- `4564b0f Before you decide: 'dispose of shares', not 'sell' (the advice ban)`
- `59bb88a test: Before you decide research paragraphs hold their budgets and keep their sources`
- `0665168 wip: Before you decide - the research paragraphs shortened (median section 833 -> 747 words)`
- `ceffe14 brief: code session 2026-12-10`
- `8dac4b7 NIGHTLY_LOG 2026-12-10: ship gates`
- `9542b20 NIGHTLY_LOG: the rehearsal scratch defect`
- `21caf8e rehearse_publish: drop files an earlier rehearsal left in the scratch run`
- `10aea66 NIGHTLY_LOG: word count corrected`
- `c18aa75 NIGHTLY_LOG 2026-12-10: filed revenue wired and on the page`
- `38d7f75 rebuild page: revenue-source footer span and notes (payload byte-identical)`
- `c58f528 docs: filed revenue built - note progress, CLAUDE.md constraint, owner item`
- `a9aef30 METHODOLOGY_CHANGELOG: revenue from the filings when Yahoo serves none`

## The session's own account

> 2026-12-10 (13:00) - QUEUE: "Fewer words" item 3, a stock's "Before you decide"
> 
> **Health (rule 8, all five):** last code session ran? yes - `logs/nightly-2026-12-10_060001.log` (completed). Data loop published? **no** - `logs/datarun-2026-12-10_020000.log` (refused by its publish gates (health check); no HEALTH: PASS line). Evidence base at `1m`: 6 of 8 needed at the 1m horizon (64 rows, but overlapping windows are not independent; 165 rows across all horizons), newest 1m run date 2026-11-04 (36 days ago, bound 40). Priority 0: `allow_auto_apply` **false**. Top open roadmap item: **0.13, The Factor Lab** (age **59 days**; a standing programme, last advanced **6 days** ago per `plan/factor-lab.md` (bound 21)); also open: 0.14 57d. Shipped to readers: 24 commit(s) changed what a reader sees, 1 methodology change(s), in the last 7 days.
> 
> **Tests:** before 4,814 passed, 2 skipped (the 06:00 session's gate 1 on the tree now on `main`); after **4,818 passed, 2 skipped** (+4, the new budget tests).
> **Owner queue / rotation:** no stash, no open proposal (`write_brief.open_proposals()` is empty). The
> data loop is still refused, but its fix (filed revenue) merged at 07:19 as `good/2026-12-10`; the first run
> that can publish under it is today's 18:00 retry, so there was nothing more to do on the loop until then.
> The morning's Next 1 waits on that run; took its Next 2, `OWNER_FOCUS.md` "Fewer words" item 3.
> 
> ### Did
> - **Before you decide, the research under each reading, shortened** (`generate_dashboard._js_context`):
>   the five-year card's first paragraph 82 -> 70 words and its method note tightened; Trend 76 -> 60;
>   Recent move 112 -> 96; Insider trades' research and the 10%-holders line; one clause of the options
>   decay sentence. **Every source stays** (Cohen-Polk-Vuolteenaho, Faber, Avramov et al., Jegadeesh,
>   Lehmann, Nagel, Da-Liu-Schaumburg, Lakonishok-Lee, Cohen-Malloy-Pomorski), and so does every caveat
>   ("can sit high because earnings are about to fall", the unit-error bound, "not scored").
> - **Measured** (`research/measurements/2026-12-10-before-you-decide-words.py`, every stock's section
>   rendered in Chromium): median words **833 -> 747** (max 1,110 -> 998); research text median **428 ->
>   343** (-20%). Expedia's section at 375px: **2,849px before and after** - the paragraphs were already
>   clamped to three lines, so the cut shows when a reader opens "Read the research", not in the height.
> - **What was not cut, and why:** the options card's research - nearly every clause there has its own
>   test (10.9%/6.5%, "10 to 60 days", 58% over 97 predictors and "upper bound", the divisor, quote times);
>   per the 12-09 rule, research with tests is moved or left, not shortened. The Rates card and the
>   "No expected move" lines are pinned too.
> - `tests/test_fewer_words.py` +4: the three static paragraphs hold their new lengths, and the cut kept
>   every citation. `OWNER_FOCUS.md` item 3 marked DONE with the numbers.
> - First full suite caught one real defect of mine: "executives **sell** to diversify" tripped the advice
>   ban (`test_new_copy_carries_no_advice_language`); back to "dispose of shares".
> 
> ### Evidence / research
> - None needed: a wording change under the owner's 2026-12-09 direction, measured before and after.
> 
> ### Methodology changed
> - None. Page text only; payload byte-identical (`scripts/rebuild_page.py`).
> 
> ### Tried and rejected
> - Dropping "The number is left out rather than built from a quote that would not stand up" (it appears
>   twice on the options card): `tests/test_context_cards_printed.py` pins it.
> 
> ### Set aside
> - 06:00 Next 1 (read the first switched run's health line, FITB's 3-year revenue row, close the revenue
>   owner item): needs the 18:00 retry's published run, which has not happened yet. Next session.
> 
> ### Next
> ...

---

If a run says **refused by its publish gates** or **held back by its gates**, that is the safety
gates working: the live dashboard was left untouched rather than published with bad data.
`logs/` has the detail, and `ROLLBACK.md` covers undoing anything.

<!-- run-status {"date":"2026-12-10","published":true,"v":1} -->
