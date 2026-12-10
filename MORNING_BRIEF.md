# Morning Brief - Wednesday 09 December 2026, 18:23

Written automatically after each run. Newest state only - the full
history is in `NIGHTLY_LOG.md`.

## At a glance

| | |
|---|---|
| Data run (2 AM) | **refused by its publish gates (health check)** - last ran today |
| Code session (latest) | **completed** - last ran today |
| Dashboard data from | 2026-12-07 02:00 |
| Stocks scored | 499 |
| With a price | 499/499 |
| With an analyst target | 497/499 |
| Top 5 | EXPE, HST, VLO, APA, EG |
| Ranking's lean on growth | -0.013 (within the review's +-0.05 band; 2026-10-13 read -0.009) |
| Shipped to readers | 20 commit(s) changed what a reader sees, 0 methodology change(s), in the last 7 days |
| Evidence for weight changes | 6 of 8 needed at the 1m horizon (64 rows, but overlapping windows are not independent; 165 rows across all horizons), newest 1m run date 2026-11-04 (35 days ago, bound 40) |
| Context signals | up to 1 effective observations of 8 needed. Not enough for a t-statistic yet. |
| Inputs vs SEC filings | total assets 456/456 within 0.5%; operating cash flow 442/443 within 0.5%; net income 430/454 within 0.5%; market value 447/483 within 5%; 26 scored a quarter behind a filing over 30 days old; 3 with no filing in the cache for 165 days; filings cached 6 days ago |
| Top 25, worth a look | HST (#1: net income 1.29x after-tax operating income); EXPE (#4: equity 6.2% of assets); PSX (#8: net income 1.28x after-tax operating income); NTAP (#10: a period behind its filings); BBY (#11: a period behind its filings); DXCM (#12: operating cash flow 36% off the filing); TPR (#14: equity 5.2% of assets); CF (#23: net income 15% off the filing) |
| Data run timing | **23 min** total; slowest `fetch.tickers` 637 s, `snapshot` 204 s, `context.options_pass` 183 s; **51 tickers rate-limited** |
| Code-session login | 2026-12-30 20:32 (21 days) |
| Context coverage | options usable 422/499 (77 quotes-closed) - insider from SEC 499/499 - earnings variability 438 |

## Coming up

Dates the project has committed to. A past-due line stays until the session that
does it deletes it from `COMING_UP` in `scripts/write_brief.py`.

- 2026-12-14 (in 5 days) - If the 02:00 run is still refused because Yahoo serves no "Total Revenue", the owner's choice falls due: publish without the four revenue inputs, or keep waiting (OWNER_FOCUS.md 2026-12-08 item). If the series came back, close that item instead. `research/2026-12-08-yahoo-stopped-returning-total-revenue.md`
- 2026-12-15 (in 6 days) - Decide the year-to-date-column proposal (score a stock on the filed twelve months when its operating cash flow provably counts part of a year twice): re-run `research/measurements/2026-11-17-ytd-signature-history.py`; section 7's four conditions were written before any further page was read. Its status line reads WAITING, not OPEN, until then. `research/2026-11-17-ytd-in-a-quarterly-column.md`
- 2026-12-15 (in 6 days) - Re-run the filing cross-check's range table over the runs from 2026-11-18 (`research/measurements/2026-11-17-filing-crosscheck-range.py`); promote total assets, equity and operating cash flow to a gate at 25 only if each stayed <= 5 on every one. The 2026-11-16 re-run was NOT met (operating cash flow 10; section 6). Read section 7 first: the check cannot see 20 companies whose filings the SEC's record stopped carrying, and the rule is unchanged by that. `research/2026-10-14-yahoo-vs-sec.md`

## Things that needed attention

- Run is DEGRADED. Refusing to publish.
- Run discarded by health check - the live dashboard is unchanged.
- GATE 5 note: ENGINE CHANGED since run d6b47dd892a7 was scored (run_screener.py, track_record.py): this rehearsal shows the new page code on that run's old scores, so the next 02:00 run is the first to put the new scores before the claims gate. A page branch keyed on a new payload field needs a test that sets the field in the browser (prompts/nightly.md, section 4).

## What changed in the repo

- `acf99f2 NIGHTLY_LOG 2026-12-09 (owner-run, afternoon): after the merge`
- `a9a7c01 NIGHTLY_LOG 2026-12-09 (owner-run, afternoon): ship gates`
- `80f1e8e Market backdrop: each reading prints its figure; the research opens from a heading`
- `71bdfdc brief: code session 2026-12-09-midday`
- `daf6fdf NIGHTLY_LOG 2026-12-09 (13:00): ship gates`
- `5cffa85 NIGHTLY_LOG 2026-12-09 (13:00): filed revenue ACCEPTED; step 1 built; the switch rehearsed on the outage run`
- `19018fd research: filed revenue progress - step 1 done, the switch rehearsed on the outage run, what wiring remains`
- `d76656b filed_revenue: the switch rehearsed on the refused 12-09 run - S1-S4 pass; switch tests`
- `4ecf554 filed_revenue: switch_state and apply_filed (step 2's switch, not wired); the outage-run rehearsal and its criterion, committed before it runs`
- `bc944f9 filed_revenue.py: the production reader for revenue from the filings (step 1 of 3, not wired)`
- `2308c2f research: filed revenue ACCEPTED - section 9.3's guard passed G1-G3; the build in three steps`
- `8dbba42 research: the revised guard's result - G1, G2, G3 all pass`
- `6fc3ab7 research: section 9.3's one revised fragment guard (fiscal-year lines only), committed before it runs`
- `12abaf0 NIGHTLY_LOG 2026-12-09 (owner-run, midday): after the merge - the sentences verified on the live site`
- `d3696c1 NIGHTLY_LOG 2026-12-09 (owner-run, midday): ship gates`

## The session's own account

> 2026-12-09 (owner-run, afternoon) - "Yes, Market backdrop": each reading shows its figure, the research opens from a heading
> 
> **Health (rule 8, all five):** last code session ran? yes - `logs/nightly-2026-12-09_130002-midday.log` (completed). Data loop published? **no** - `logs/datarun-2026-12-09_092127.log` (failed; no HEALTH: PASS line). Evidence base at `1m`: 6 of 8 needed at the 1m horizon (64 rows, but overlapping windows are not independent; 165 rows across all horizons), newest 1m run date 2026-11-04 (35 days ago, bound 40). Priority 0: `allow_auto_apply` **false**. Top open roadmap item: **0.13, The Factor Lab** (age **58 days**; a standing programme, last advanced **5 days** ago per `plan/factor-lab.md` (bound 21)); also open: 0.14 56d. Shipped to readers: 19 commit(s) changed what a reader sees, 0 methodology change(s), in the last 7 days.
> 
> Owner-run, 14:20 to 14:50 CST, `logs/.owner-session` held and removed at the end. The fourth
> owner session of the day, after the 13:00 scheduled session (filed revenue ACCEPTED, step 1 built -
> its entry is above and nothing here touches it). Item 2 of `OWNER_FOCUS.md`'s 2026-12-09 "Fewer
> words" queue.
> 
> ### Did
> 
> **Market backdrop: the figure first, the research behind a heading that opens.**
> - Before, each of the five readings was one paragraph of 26-85 words: today's figure, then the
>   research behind the word on its label. Now the card prints the figure ("The 10-year yield is 0.67pp
>   above the 3-month.") and the research sits under **"What the research says"**. "How this connects
>   to the factors" (146 words) opens from its heading too.
> - **The research was not shortened.** I read its tests first: every clause corrects something once
>   printed wrong ("6 to 17 months", the 1966-67 false alarm, "around the start", "not as a forecast",
>   the two Sahm false alarms). `market_context.readings` now returns `now` and `why`, and `text` is
>   still the two joined **word for word** - checked against the published payload, all five - so every
>   existing claim test reads what it read before.
> - **Open when it matters:** the research renders open when the reading is in the state it is about
>   (`OPEN_WHEN`: an inverted curve, wide spreads, elevated volatility, a triggered Sahm rule). None is
>   today.
> - The phone's three-line clamp and "Read more" button are gone - the paragraph they clamped is one or
>   two sentences now. The Sahm gloss moved in with the research it explains. Print opens everything.
> - Three chart-group descriptions trimmed (68 -> 40 words).
> - **Measured, section opened:** 1440px 1,187 -> 763 words, 2,558px -> 2,223px; 375px 831 -> 431
>   words, 3,403px -> 2,757px. No sideways overflow, no page errors; looked at both widths, closed and
>   with a reading opened.
> - `generate_dashboard._market_block` now rebuilds the readings' words from the stored numbers with
>   the function that wrote them (only when key and state match the stored ones), so wording follows
>   the code rather than the file `data/market_context.json` froze at fetch time, and the payload
>   carries `now` + `why` once instead of `text`.
> 
> **Published the same way as midday:** regenerated from run `d6b47dd892a7` and compared leaf by leaf -
> the only differences are the five readings' `text` -> `now` + `why`; `dashboard_data.js` and
> `dashboard_detail.js` are byte-identical; `signals.json` untouched.
> 
> ### Tests
> - `tests/test_fewer_words.py` +4 (the split is word for word; open at the alert state and only
>   there; the page folds and print unfolds; the payload carries each reading once).
> - `tests/test_phone_pass.py`: the Market test re-written for the new shape (every reading whole, a
>   40px "What the research says" row per reading with research, tapping it shows that reading's own
>   research). `tests/test_club_readiness.py`: the Sahm gloss must be **on screen** after the tap - the
> ...

---

If a run says **refused by its publish gates** or **held back by its gates**, that is the safety
gates working: the live dashboard was left untouched rather than published with bad data.
`logs/` has the detail, and `ROLLBACK.md` covers undoing anything.

<!-- run-status {"date":"2026-12-09","inputs":["beneish_m_score","ev_sales","revenue_cagr_3yr","revenue_growth"],"kind":"inputs_missing","published":false,"v":1} -->
