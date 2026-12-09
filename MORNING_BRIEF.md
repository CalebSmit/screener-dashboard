# Morning Brief - Wednesday 09 December 2026, 10:33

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
| Shipped to readers | 15 commit(s) changed what a reader sees, 0 methodology change(s), in the last 7 days |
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
- `13ee426 Revenue from the filings, measured on the ranking: all three pre-written criteria hold; proposed with three conditions, not built`
- `198799a Filed revenue, rescored: the rule, the controls and the criterion, committed before the comparison is run`
- `c22103b NIGHTLY_LOG 2026-12-08 (evening): ship gates`
- `0f2e667 Phone ranking opens on 25 rows, then fifty at a time (owner, 2026-12-08: "Yes, 25 rows")`
- `b27ea2f brief: data run 2026-12-08`

## The session's own account

> 2026-12-09 - SYNTHESIS (given way to the stalled data loop, then taken through it). The filed-revenue proposal second-read: route and conditions 1 and 3 accepted, condition 2's first guard failed its own pre-written criterion; one revision specified in advance; what filed revenue would do to each category. A red baseline fixed (pyarrow drops a missing column)
> 
> **Health (rule 8, all five):** last code session ran? yes - `logs/nightly-2026-12-08_130000-midday.log` (completed). Data loop published? **no** - `logs/datarun-2026-12-09_092127.log` (failed; no HEALTH: PASS line). Evidence base at `1m`: 6 of 8 needed at the 1m horizon (64 rows, but overlapping windows are not independent; 165 rows across all horizons), newest 1m run date 2026-11-04 (35 days ago, bound 40). Priority 0: `allow_auto_apply` **false**. Top open roadmap item: **0.13, The Factor Lab** (age **58 days**; a standing programme, last advanced **5 days** ago per `plan/factor-lab.md` (bound 21)); also open: 0.14 56d. Shipped to readers: 15 commit(s) changed what a reader sees, 0 methodology change(s), in the last 7 days.
> 
> **Tests:** before **4,752 passed, 1 failed, 1 skipped** (my baseline, 6:40; the runner's own baseline
> was cut off at 90% with no verdict - see below); after: see Ship gates.
> **Owner queue / rotation:** no stash. The data loop is stalled (third refused run on the same four
> revenue metrics), which outranks the focus; the one OPEN proposal is that loop's fix, so deciding it
> was the first job, and it is also the only methodology change on the table, so it was the synthesis
> subject too. The `OWNER_FOCUS.md` revenue item stays open (the owner's 12-14 decision); a paragraph
> was added to it.
> 
> **The data loop, read.** 02:00: refused by the health check, `beneish_m_score`, `ev_sales`,
> `revenue_cagr_3yr`, `revenue_growth` 0/497 (as 12-08 02:00 and 18:00). 09:21: a logon catch-up run,
> **exit 1 at fetch batch 5 of 17 with no traceback** - it would have been refused anyway. Yahoo still
> served no "Total Revenue" at ~09:50 (AAPL, MAR, JPM, MRNA, annual and quarterly; Operating Revenue
> present). **The `1m` evidence date is 35 days old and will pass 40 on 2026-12-14 if no run publishes
> before then** - the cause is this outage, already known; the session that sees it past 40 should say
> so rather than investigate afresh.
> 
> ### Did
> 
> - **Second read of `research/2026-12-08-revenue-from-the-filings.md` (new section 9).** Re-ran the
>   measurement unchanged: both controls exact and the rewritten `.json` **byte-identical** to the
>   committed one; confirmed from the diff that the criterion judged is the one at `198799a`.
>   - **Condition 1 (one switch for every stock) and condition 3 (the page names its source; no
>     `pit_record` import) ACCEPTED**, with one addition: the switch's state goes in `kpis` too, and the
>     switch back is measured before it flips.
>   - **Condition 2 NOT MET.** I wrote a fragment guard and its criterion and committed both before
>     running it (`6224e8f`): revenue cannot be smaller than the company's own gross profit, operating,
>     pretax or net income (Yahoo still serves all of those lines in the outage, counts checked on the
>     refused 12-09 run before writing). Criterion: G1 catches CPT, MTB, HBAN; G2 at most 5 false alarms;
>     G3 the note's C1-C3 unchanged. **Result: G1 passed, G2 failed (10 false alarms), C1 failed
>     (`revenue_cagr_3yr` 94.2% < 95%).** All ten false alarms - APP, INCY, LLY, NVDA, PLTR, RDDT, REGN,
>     SNDK, TPL, VICI - fire only on fiscal-year revenue against a *trailing-twelve-month* profit line
>     (NVIDIA's trailing gross profit $229.7bn > its last fiscal year's revenue $215.9bn); no
>     fiscal-year line fired. A period mismatch in the guard, not evidence against refereeing by
>     profit lines.
>   - **No second guard was run** (the criterion said so). Instead section 9.3 **specifies the one
>     permitted revision in full** - fiscal-year revenue against fiscal-year lines only, no trailing
>     comparison - to be run by another session against G1-G3 unchanged; if it fails, the proposal is
>     REFUSED with no third guard. Status line rewritten; it stays OPEN, so the brief keeps listing it.
> - **Synthesis (section 9.4)**: the subject since the last synthesis (2026-11-25) - the changelog's only
>   entry since is 11-26's options panel, context only, so the revenue switch is it. Revenue carries
>   **9.16** composite points directly (Growth 5.2 of its 13, Valuation's EV/sales 2.2, Beneish 1.76)
> ...

---

If a run says **refused by its publish gates** or **held back by its gates**, that is the safety
gates working: the live dashboard was left untouched rather than published with bad data.
`logs/` has the detail, and `ROLLBACK.md` covers undoing anything.

