# Morning Brief - Wednesday 16 December 2026, 13:47

Written automatically after each run. Newest state only - the full
history is in `NIGHTLY_LOG.md`.

## At a glance

| | |
|---|---|
| Data run (2 AM) | **completed** - last ran today |
| Code session (latest) | **completed** - last ran today |
| Dashboard data from | 2026-12-16 02:00 |
| Stocks scored | 498 |
| With a price | 498/498 |
| With an analyst target | 496/498 |
| Top 5 | APA, HST, EXPE, EG, BBY |
| Ranking's lean on growth | -0.010 (within the review's +-0.05 band; 2026-10-13 read -0.009) |
| Shipped to readers | 26 commit(s) changed what a reader sees, 1 methodology change(s), in the last 7 days |
| Evidence for weight changes | 6 of 8 needed at the 1m horizon (68 rows, but overlapping windows are not independent; 182 rows across all horizons), newest 1m run date 2026-11-13 (33 days ago, bound 40) |
| Context signals | up to 2 effective observations of 8 needed. Not enough for a t-statistic yet. |
| Inputs vs SEC filings | total assets 458/458 within 0.5%; operating cash flow 444/445 within 0.5%; net income 432/456 within 0.5%; market value 449/486 within 5%; 28 scored a quarter behind a filing over 30 days old; 2 with no filing in the cache for 165 days; filings cached 5 days ago |
| Top 25, worth a look | HST (#2: net income 1.29x after-tax operating income); EXPE (#3: equity 6.2% of assets); BBY (#5: a period behind its filings); CF (#7: net income 15% off the filing); DXCM (#11: operating cash flow 36% off the filing); PSX (#13: net income 1.28x after-tax operating income); NTAP (#14: a period behind its filings); TPR (#19: equity 5.2% of assets); ES (#25: a period behind its filings) |
| Data run timing | **21 min** total; slowest `fetch.tickers` 652 s, `fetch.retry` 122 s, `context.sec_insider` 120 s; **33 tickers rate-limited** |
| Code-session login | 2026-12-30 20:32 (14 days) |
| Context coverage | options usable 454/498 (44 quotes-closed) - insider from SEC 498/498 - earnings variability 439 |

## Coming up

Dates the project has committed to. A past-due line stays until the session that
does it deletes it from `COMING_UP` in `scripts/write_brief.py`.

- 2026-12-28 (in 12 days) - The ATM implied volatility's and the put skew's first one-month reading under our own construction (published 2026-11-26): the record counts own_mid readings only, from the 2026-11-27 log; the source's readings are excluded, not spliced. Also re-run `research/measurements/2026-11-26-own-iv-coverage-universe.py` and say whether ours still covers about 418 ATM IVs and 327 skews. `METHODOLOGY_CHANGELOG.md`

## Things that needed attention

- Could not read .claude.json to verify trust: Cannot convert the JSON string because a dictionary that was converted from the string contains the duplicated keys 'c:/dev/snowboardpro' and 'C:/dev/snowboardpro'.
- GATE 5 note: ENGINE CHANGED since run b7d5dba47b3e was scored (industry_view.py): this rehearsal shows the new page code on that run's old scores, so the next 02:00 run is the first to put the new scores before the claims gate. A page branch keyed on a new payload field needs a test that sets the field in the browser (prompts/nightly.md, section 4).

## What changed in the repo

- `f718e7f log: 2026-12-16 13:00 - commodity links on each company's current 10-K, second-read`
- `5ab5c15 note: the 10-K re-check's date, which the brief's entry names`
- `5790479 industry view: queue item 0 done - plan, owner item, note's page measurements; brief reminds of the 2027 10-K re-check`
- `976fa50 note: commodity ties section 16 - every filing link on the current 10-K, second reader's record`
- `2d7caeb industry links: 36 links on each company's current 10-K, second-read; 17 sentences narrowed to the page`
- `6e1f78c wip: commodity links on a 2025 filing moved to each company's current 10-K (33 links, 21 filings); second reader pending`
- `a21c91e brief: code session 2026-12-16`
- `652c0c3 log: 2026-12-16 06:00 synthesis`
- `c5b12b2 page: rebuilt from the generator (the commodity card's Valuation sentence reads ctx.vf); payload byte-identical`
- `d02a2a4 synthesis 2026-12-16: filed revenue read against the other categories; share rule kept and sourced`
- `d53d1b9 wip: the industry fixture states ctx.vf instead of inheriting it from row 1 (rehearsal passes)`
- `1787d2f wip: the sells-a-commodity card names only the Valuation flows the stock's own score read`
- `9395baf brief: data run 2026-12-16`
- `14f9d6a data: screener run 2026-12-16 - 498 scored, top: APA HST EXPE EG BBY`
- `fd811cc log: after-the-merge note for the 2026-12-15 16:30 owner session`

## The session's own account

> 2026-12-16 (13:00, midday) - QUEUE: the commodity item's last open step - every link on the company's current 10-K, read again (`plan/industry-view.md` queue item 0)
> 
> **Health (rule 8, all five):** last code session ran? yes - `logs/nightly-2026-12-16_060001.log` (completed). Data loop published? yes - `logs/datarun-2026-12-16_020001.log` (completed; HEALTH: PASS). Evidence base at `1m`: 6 of 8 needed at the 1m horizon (68 rows, but overlapping windows are not independent; 182 rows across all horizons), newest 1m run date 2026-11-13 (33 days ago, bound 40). Priority 0: `allow_auto_apply` **false**. Top open roadmap item: **0.13, The Factor Lab** (age **65 days**; a standing programme, last advanced **21 days** ago per `plan/factor-lab.md` (bound 21)); also open: 0.14 63d. Shipped to readers: 26 commit(s) changed what a reader sees, 1 methodology change(s), in the last 7 days.
> **Tests:** before 4907 passed / 1 skipped (runner baseline, GREEN); after 4907 passed / 1 skipped. Dry run exit 0; rehearsal (gate 5) PASSED. `node --check` is refused by this session's tool guard; no payload file is in the branch's diff.
> **Owner queue / rotation:** the 06:00 session's Next items are Friday's (lab), tomorrow's (after the 02:00 run) and a Monday's, so I took the top open owner item: the commodity view, whose one named open step was `plan/industry-view.md` queue item 0. Stash list empty; no open proposals; no owner session; nothing held back. The lab's clock is at its 21-day bound, not past it - Friday 2026-12-18 is its day.
> 
> ### Did
> - **Every commodity link that cites a filing now cites the company's newest 10-K.** Re-counted first: 33 links
>   on 21 filings made in 2025 (the plan's "40" had shrunk) and 6 on pages not on sec.gov. Fetched each
>   company's newest 10-K (one request every 1.5 s, no refusal). 22 links had every `evidence`/`seen` fragment
>   on the new page word for word; 11 were read and their phrases replaced with the page's (TE's purchases are
>   fiscal 2026's; Tesla's list lost cobalt; Albemarle and Deere from an earnings release, A. O. Smith and Copart
>   from a 10-Q). Kinder Morgan's two moved from its PDF copy to the same filing on sec.gov.
> - **Aptiv's copper link** (already on its current filing) quoted "are copper and resins" where the page says
>   "include" - a paraphrase in the `evidence` field; corrected.
> - **Second reader** (four agents, filing as text and sentence only): 35 sentences for 36 links - 25 confirmed,
>   10 partly, 0 refuted. All 10 rewritten down to the reader's quote, and 7 confirmed ones narrowed on the
>   reader's note. Examples: TE's copper is for "cable, contacts, and other parts" (the filing never says
>   "connectors"); Hormel's filing never says "processed meat"; Royal Caribbean's never says "significant cost";
>   Kinder Morgan's "low prices slow drilling" is not in the filing (it says low prices "could result in a
>   slowing of supply to our pipelines") - **confirmed on 12-14 against the same words, refuted in part today**.
>   Every fragment of all 36 is on its page afterwards (`verify`: 0 missing).
> - **Checked across the whole file, not just the links moved:** 283 of 286 sec.gov links cite the newest 10-K or
>   later. The other 3 are the Copper row's, on Freeport's January 2026 results release - its 2026 cash-flow
>   sensitivities, kept. The three EIA pages and NAHB's answer and still carry their words.
> - **Seen on the rehearsed page:** TE, Allegion (inherits its industry row) and Kinder Morgan (inherits
>   Midstream) at 1440 and 375px - each sentence reads as written, the page stays 375 wide, no JS error. Card
>   heights published -> rehearsed: TE 498 -> 517 / 694 -> 713px (the copper sentence is a line longer);
>   Allegion 478 / 613 and Kinder Morgan 407 / 600 unchanged. **Words:** every link sentence 4,006 -> 4,007.
>   No tie changed (crude 44, gas 52, gold 4, copper 16). Reaches readers with the 02:00 run.
> - Plan queue item 0 marked done with a Progress bullet; the owner item's "Open:" line now names queue item 10;
>   the brief carries a 2027-03-02 reminder to re-run the newest-10-K check when the calendar-year 10-Ks are in.
>   Note: `research/2026-12-13-commodity-ties.md` section 16.
> 
> ### Evidence / research
> - The companies' own current 10-Ks (21 + Kinder Morgan's), addresses in `industry_links.json` and
>   `data/sec/filings_10c/index.json`; scripts `research/measurements/2026-12-16-*.py` (fetch, check, apply,
>   verify, second-reader list, whole-file newest-10-K check, agency pages, card shots, word count).
> 
> ### Methodology changed
> - None. Display only (context, never score).
> 
> ### Tried and rejected
> - **Moving Freeport's three Copper links to its 10-K:** the release is three weeks older than the 10-K and
>   carries the forward sensitivities a reader wants; a 10-K is not better for that number.
> ...

---

If a run says **refused by its publish gates** or **held back by its gates**, that is the safety
gates working: the live dashboard was left untouched rather than published with bad data.
`logs/` has the detail, and `ROLLBACK.md` covers undoing anything.

<!-- run-status {"date":"2026-12-16","published":true,"v":1} -->
