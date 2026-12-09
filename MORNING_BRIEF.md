# Morning Brief - Wednesday 09 December 2026, 11:19

Written automatically after each run. Newest state only - the full
history is in `NIGHTLY_LOG.md`.

## At a glance

| | |
|---|---|
| Data run (2 AM) | **failed** - last ran today |
| Code session (latest) | **completed** - last ran today |
| Dashboard data from | 2026-12-07 02:00 |
| Stocks scored | 499 |
| With a price | 499/499 |
| With an analyst target | 497/499 |
| Top 5 | EXPE, HST, VLO, APA, EG |
| Ranking's lean on growth | -0.013 (within the review's +-0.05 band; 2026-10-13 read -0.009) |
| Shipped to readers | 18 commit(s) changed what a reader sees, 0 methodology change(s), in the last 7 days |
| Evidence for weight changes | 6 of 8 needed at the 1m horizon (64 rows, but overlapping windows are not independent; 165 rows across all horizons), newest 1m run date 2026-11-04 (35 days ago, bound 40) |
| Context signals | up to 1 effective observations of 8 needed. Not enough for a t-statistic yet. |
| Code-session login | 2026-12-30 20:32 (21 days) |
| Context coverage | options usable 422/499 (77 quotes-closed) - insider from SEC 499/499 - earnings variability 438 |

## Waiting for a decision

A session researched these, proposed a change and left it for review. The next
session decides and records why; you can also answer in `OWNER_FOCUS.md`.

- **read every stock's revenue from its SEC filings while Yahoo serves no "Total Revenue" for the universe** - open 1 day - `research/2026-12-08-revenue-from-the-filings.md`

## Coming up

Dates the project has committed to. A past-due line stays until the session that
does it deletes it from `COMING_UP` in `scripts/write_brief.py`.

- 2026-12-14 (in 5 days) - If the 02:00 run is still refused because Yahoo serves no "Total Revenue", the owner's choice falls due: publish without the four revenue inputs, or keep waiting (OWNER_FOCUS.md 2026-12-08 item). If the series came back, close that item instead. `research/2026-12-08-yahoo-stopped-returning-total-revenue.md`
- 2026-12-15 (in 6 days) - Decide the year-to-date-column proposal (score a stock on the filed twelve months when its operating cash flow provably counts part of a year twice): re-run `research/measurements/2026-11-17-ytd-signature-history.py`; section 7's four conditions were written before any further page was read. Its status line reads WAITING, not OPEN, until then. `research/2026-11-17-ytd-in-a-quarterly-column.md`
- 2026-12-15 (in 6 days) - Re-run the filing cross-check's range table over the runs from 2026-11-18 (`research/measurements/2026-11-17-filing-crosscheck-range.py`); promote total assets, equity and operating cash flow to a gate at 25 only if each stayed <= 5 on every one. The 2026-11-16 re-run was NOT met (operating cash flow 10; section 6). Read section 7 first: the check cannot see 20 companies whose filings the SEC's record stopped carrying, and the rule is unchanged by that. `research/2026-10-14-yahoo-vs-sec.md`

## Things that needed attention

- Screener exited 1. Discarding partial output.
- Data run failed - the code loop will see this in logs/ and should treat it as top priority.
- BASELINE could not be taken (python/pytest exited 1 with no FAILED lines) - gate 1 is unlabelled today.
- full output: C:\Users\smitc\OneDrive\Documents\Screener\logs\nightly-2026-12-09_093826.baseline.txt
- GATE 5 note: ENGINE CHANGED since run d6b47dd892a7 was scored (run_screener.py, track_record.py): this rehearsal shows the new page code on that run's old scores, so the next 02:00 run is the first to put the new scores before the claims gate. A page branch keyed on a new payload field needs a test that sets the field in the browser (prompts/nightly.md, section 4).

## What changed in the repo

- `781d006 NIGHTLY_LOG 2026-12-09 (owner-run, late morning): ship gates`
- `7a98f1f Fewer words, second batch and the tripwire; docs and log`
- `536d1aa Fewer words: the guide, the hero's sub-line, the sheet's notes, the footer and the Market backdrop's how-to lines (owner, 2026-12-09)`
- `216dffb The page says why a run was held back; the stale notice loses 11 words`
- `ce6072d brief: code session 2026-12-09`
- `03870a9 NIGHTLY_LOG 2026-12-09: ship gates`
- `f098691 NIGHTLY_LOG 2026-12-09: filed revenue second-read, guard refused by its criterion, synthesis; baseline fix`
- `73df197 Fix: a missing parquet column is checked for, not assumed to raise (pyarrow 23 drops it; test_per_band_gates red on the 12-09 baseline)`
- `5e84656 Filed revenue, second reader: route and conditions 1 and 3 accepted; condition 2's first guard failed its pre-written criterion (10 false alarms, a period mismatch); one revision specified in advance; synthesis across the categories`
- `6224e8f Filed revenue, condition 2: the second reader's fragment guard and its criterion, committed before it is run`
- `8d4d7fb brief: data run 2026-12-09`
- `d7209fa brief: data run 2026-12-09`
- `2e3421d NIGHTLY_LOG 2026-12-08 (late evening): the follow-up's gate 1`
- `4dd33be CLAUDE.md priority 1: the revenue routes as they stand tonight; NIGHTLY_LOG: after the merge`
- `4b3d08b NIGHTLY_LOG 2026-12-08 (late evening): ship gates`

## The session's own account

> 2026-12-09 (owner-run, late morning) - "keep finding improvements to everything - be creative", then "way too many words everywhere": the page now says why a run was held back, and a first words pass with a tripwire
> 
> **Health (rule 8, all five):** last code session ran? yes - `logs/nightly-2026-12-09_093826.log` (completed). Data loop published? **no** - `logs/datarun-2026-12-09_092127.log` (failed; no HEALTH: PASS line). Evidence base at `1m`: 6 of 8 needed at the 1m horizon (64 rows, but overlapping windows are not independent; 165 rows across all horizons), newest 1m run date 2026-11-04 (35 days ago, bound 40). Priority 0: `allow_auto_apply` **false**. Top open roadmap item: **0.13, The Factor Lab** (age **58 days**; a standing programme, last advanced **5 days** ago per `plan/factor-lab.md` (bound 21)); also open: 0.14 56d. Shipped to readers: 17 commit(s) changed what a reader sees, 0 methodology change(s), in the last 7 days.
> 
> Owner-run, 10:36 to about 11:30 CST, `logs/.owner-session` held and removed at the end. The second
> session of the day, after the 09:38 catch-up of the 06:00 slot (the machine had restarted). It reverses
> nothing that session decided and **did not run section 9.3's revised guard**: the second reader wrote
> that the note's author, the reader and the guard's runner should be three sessions, and this session is
> the author. It is still the 13:00 session's Next 1.
> 
> ### Did
> 
> **1. The page says why a run was held back** (my choice, from last night's Set aside). The site has
> shown the Dec 7 run for three days and said only that runs "have not" appeared.
> - `scripts/write_brief.py` `run_status`: the brief's last line is one machine-readable HTML comment -
>   the newest data run's date, whether it published, a kind from a fixed list (`inputs_missing`,
>   `data_checks`, `page_checks`, `source`, `unfinished`) and the keys of inputs that came back empty.
>   Written inside a `try`: the brief is written from `finally`, and a status it cannot work out is no
>   status. A refusal is not hidden by a later run that died the same day (today's 02:00 and 09:21); a
>   published run wins the day; a log that never started the screener is not a run.
> - `generate_dashboard.py` `showHeldBack`: when at least one weekday run is overdue, over http(s) only,
>   the page fetches `MORNING_BRIEF.md` (Pages already serves it, 200 `text/markdown`, checked) and writes
>   the sentence itself from the kind and this payload's metric names. **No text of the brief is shown**;
>   an unknown kind, an unknown input, a date not after the page's run or after the reader's clock, a
>   published run, a 404 - each leaves the page as it was.
> - **No publish path changed.** The brief was already a single-file commit after every run.
> - Today's real line renders as: "The run of Wednesday, Dec 9 was held back: 4 inputs (Beneish M-Score,
>   EV/Sales, Revenue CAGR (3Y), Revenue Growth) came back empty for every company."
> - It first reaches readers with the next brief the loops publish (13:00 today or 18:00), since the
>   committed brief has no status line until then.
> 
> **2. Fewer words** (owner, mid-session: *"there is just way too many words everywhere. everything needs
> to be consise and to the point."*). Measured first, 1440px, words a reader meets: home as loaded 1,656;
> one stock's sheet 2,225; Market backdrop 1,241; the tested page 3,202; the lab's front page 4,638; the
> Methodology 15,993.
> - Cut, all prose the page writes itself: the hero's sub-line (29 -> 20), the first-visit guide (132 ->
>   95, its test's budget moved from under 140 to under 100), the stale notice (-11 words), the sheet's
>   score note, traits foot, summary source, case intro and "How it adds up" note, the context note, the
>   footer, the leaders key, My holdings' intro, two Analytics notes, Diagnostics' stability note, four
>   Market backdrop how-to lines.
> - The Reporting table's 107-word legend: one line stays, the definitions open from "What the columns
>   mean" (`details.rp-key`), opened for print.
> - **After: home 1,590 words (-66), sheet 2,154 (-71); 375px home 4,777px -> 4,755px.** Small against
>   the totals, and said so in `OWNER_FOCUS.md`: most of the words are in "Why it ranks here"
>   (`stock_summary.py`, baked into the payload, so a rewrite shows only with a published run), the
> ...

---

If a run says **refused by its publish gates** or **held back by its gates**, that is the safety
gates working: the live dashboard was left untouched rather than published with bad data.
`logs/` has the detail, and `ROLLBACK.md` covers undoing anything.

<!-- run-status {"date":"2026-12-09","inputs":["beneish_m_score","ev_sales","revenue_cagr_3yr","revenue_growth"],"kind":"inputs_missing","published":false,"v":1} -->
