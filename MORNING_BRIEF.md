# Morning Brief - Wednesday 02 December 2026, 02:21

Written automatically after each run. Newest state only - the full
history is in `NIGHTLY_LOG.md`.

## At a glance

| | |
|---|---|
| Data run (2 AM) | **completed** - last ran today |
| Code session (latest) | **completed** - last ran today |
| Dashboard data from | 2026-12-02 02:00 |
| Stocks scored | 499 |
| With a price | 499/499 |
| With an analyst target | 497/499 |
| Top 5 | EXPE, APA, VLO, SNDK, EG |
| Ranking's lean on growth | -0.021 (within the review's +-0.05 band; 2026-10-13 read -0.009) |
| Shipped to readers | 18 commit(s) changed what a reader sees, 1 methodology change(s), in the last 7 days |
| Evidence for weight changes | 6 of 8 needed at the 1m horizon (62 rows, but overlapping windows are not independent; 158 rows across all horizons), newest 1m run date 2026-10-30 (33 days ago, bound 40) |
| Context signals | up to 1 effective observations of 8 needed. Not enough for a t-statistic yet. |
| Inputs vs SEC filings | total assets 459/459 within 0.5%; operating cash flow 445/446 within 0.5%; net income 433/457 within 0.5%; market value 452/487 within 5%; 22 scored a quarter behind a filing over 30 days old; 1 with no filing in the cache for 165 days; filings cached 6 days ago |
| Top 25, worth a look | EXPE (#1: equity 6.2% of assets); HST (#7: net income 1.29x after-tax operating income); PSX (#9: net income 1.28x after-tax operating income); DXCM (#14: operating cash flow 36% off the filing); CF (#18: net income 15% off the filing) |
| Data run timing | **17 min** total; slowest `fetch.tickers` 557 s, `snapshot` 158 s, `context.sec_insider` 131 s; 0 tickers rate-limited |
| Code-session login | 2026-12-30 20:32 (28 days) |
| Context coverage | options usable 469/499 (30 quotes-closed) - insider from SEC 499/499 - earnings variability 440 |

## Coming up

Dates the project has committed to. A past-due line stays until the session that
does it deletes it from `COMING_UP` in `scripts/write_brief.py`.

- 2026-12-04 (in 2 days) - The expected move's first one-month reading: readings before 2026-11-04 recorded no price and are excluded, not spliced. (The ATM volatility and the skew restart under our own construction from the 2026-11-27 log - see 2026-12-28.) `METHODOLOGY_CHANGELOG.md`
- 2026-12-15 (in 13 days) - Decide the year-to-date-column proposal (score a stock on the filed twelve months when its operating cash flow provably counts part of a year twice): re-run `research/measurements/2026-11-17-ytd-signature-history.py`; section 7's four conditions were written before any further page was read. Its status line reads WAITING, not OPEN, until then. `research/2026-11-17-ytd-in-a-quarterly-column.md`
- 2026-12-15 (in 13 days) - Re-run the filing cross-check's range table over the runs from 2026-11-18 (`research/measurements/2026-11-17-filing-crosscheck-range.py`); promote total assets, equity and operating cash flow to a gate at 25 only if each stayed <= 5 on every one. The 2026-11-16 re-run was NOT met (operating cash flow 10; section 6). Read section 7 first: the check cannot see 20 companies whose filings the SEC's record stopped carrying, and the rule is unchanged by that. `research/2026-10-14-yahoo-vs-sec.md`

## Things that needed attention

- GATE 5 note: ENGINE CHANGED since run e15d73852a80 was scored (context_eval.py, run_screener.py, track_record.py): this rehearsal shows the new page code on that run's old scores, so the next 02:00 run is the first to put the new scores before the claims gate. A page branch keyed on a new payload field needs a test that sets the field in the browser (prompts/nightly.md, section 4).

## What changed in the repo

- `b1f24b9 data: screener run 2026-12-02 - 499 scored, top: EXPE APA VLO SNDK EG`
- `623382b Owner queue 2026-12-01: the back-test's share counts first; the wider universe waits for the owner's word`
- `ea7b060 brief: code session 2026-12-01-midday`
- `cd9f245 NIGHTLY_LOG 2026-12-01 13:00: gates`
- `48425b8 a price history that stops early says so on the rows, the trend card, the case against and provenance`
- `d8583a3 context record: both ends of a return come from one adjusted download`
- `dd0fcca brief: code session 2026-12-01`
- `87c5616 NIGHTLY_LOG 2026-12-01: gates`
- `53429ea correction sentence placed after the panel's closing line`
- `3656beb Track record corrected: a split booked as a loss, a day per rebalance in no period, a list with no return counted as one`
- `39aed29 wip: track record - whole-window prices, no dropped day, pending list; peer-row test waits for its shard`
- `3307273 brief: data run 2026-12-01`
- `5e85880 data: screener run 2026-12-01 - 499 scored, top: EXPE APA VLO SNDK EG`

## The session's own account

> 2026-12-01 (owner-run, late evening) - A conversation, three decisions recorded: the back-test's share counts go to the top of the owner queue; the wider universe waits for the owner's word
> 
> **Health (rule 8, all five):** last code session ran? yes - `logs/nightly-2026-12-01_130002-midday.log` (completed). Data loop published? yes - `logs/datarun-2026-12-01_020002.log` (completed; HEALTH: PASS). Evidence base at `1m`: 6 of 8 needed at the 1m horizon (62 rows, but overlapping windows are not independent; 156 rows across all horizons), newest 1m run date 2026-10-30 (32 days ago, bound 40). Priority 0: `allow_auto_apply` **false**. Top open roadmap item: **0.13, The Factor Lab** (age **50 days**; a standing programme, last advanced **6 days** ago per `plan/factor-lab.md` (bound 21)); also open: 0.14 48d. Shipped to readers: 18 commit(s) changed what a reader sees, 1 methodology change(s), in the last 7 days.
> 
> **Owner, in chat** (after asking how the week's runs went, whether the tool is improving, and what
> would make it better at picking stocks): *"the fixing of the measuring instrument is what i like for
> now. i plan to widen the universe in a few months i think. once i am fully happy with how this is
> going. and for the fewer inputs, you say too many can mask a good one. but with the weightings always
> getting updated, that should not be the case. and i agree about the waiting 6-12 months to really
> tell."* `logs/.owner-session` held from 23:15; removed at the end.
> 
> ### Did
> 
> - **`OWNER_FOCUS.md`, new top Open item (2026-12-01):** the share-count rebuild
>   (`research/2026-11-19-engine-share-counts.md` section 7) is the owner's priority and **the next
>   06:00 session gives itself to it, whatever the rotation says.** It has been in every Set aside since
>   2026-11-20 for the same reason - it needs a session to itself - so it needed an owner to say so.
> - **The universe waits:** the 2026-10-28 item and `plan/universe-expansion.md` phase 2 now say phase 2
>   onward does not start until the owner says so. This reverses "the pause is lifted" (2026-11-21).
>   Phase-1 plumbing may continue, behind the item above - my reading, flagged as mine in the file.
> - **Not queued:** fewer inputs. The owner's objection rests on the weights being updated; they are not
>   (`allow_auto_apply` false since 2026-08-20; 6 of 8 effective observations). Said so in chat. No
>   session should prune metrics on the strength of that exchange.
> - No code, no page, no methodology change.
> 
> ### Evidence / research
> 
> - None gathered. The figures quoted to the owner were read from `research/experiments/summary.json`
>   (pooled IC -0.002 over 176 months, 95% interval -0.018 to +0.014, detectable 0.031; 27 alternatives,
>   0 better) and from the logs.
> 
> ### Methodology changed
> 
> - None.
> 
> ### Ship gates
> 
> - Gate 1: **4,623 passed, 2 skipped** (parallel, 5 min 1 s), on the tree with both prose edits. Gate 2: dry run OK.
>   Gate 3: `node --check` on all three payload files OK. Gate 4: clean after the commit. Gate 5: not run -
>   the change is prose only (`OWNER_FOCUS.md`, `plan/universe-expansion.md`, this log).
> 
> ### Set aside
> 
> - Today's 13:00 Next: untouched - this session only recorded decisions.
> 
> ...

---

If a run says **refused by its publish gates** or **held back by its gates**, that is the safety
gates working: the live dashboard was left untouched rather than published with bad data.
`logs/` has the detail, and `ROLLBACK.md` covers undoing anything.

