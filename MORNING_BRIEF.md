# Morning Brief - Thursday 03 December 2026, 13:36

Written automatically after each run. Newest state only - the full
history is in `NIGHTLY_LOG.md`.

## At a glance

| | |
|---|---|
| Data run (2 AM) | **refused by its publish gates (published-claims check failed)** - last ran today |
| Code session (latest) | **completed** - last ran today |
| Dashboard data from | 2026-12-02 02:00 |
| Stocks scored | 499 |
| With a price | 499/499 |
| With an analyst target | 497/499 |
| Top 5 | EXPE, APA, VLO, SNDK, EG |
| Ranking's lean on growth | -0.021 (within the review's +-0.05 band; 2026-10-13 read -0.009) |
| Shipped to readers | 11 commit(s) changed what a reader sees, 0 methodology change(s), in the last 7 days |
| Evidence for weight changes | 6 of 8 needed at the 1m horizon (62 rows, but overlapping windows are not independent; 158 rows across all horizons), newest 1m run date 2026-10-30 (34 days ago, bound 40) |
| Context signals | up to 1 effective observations of 8 needed. Not enough for a t-statistic yet. |
| Inputs vs SEC filings | total assets 459/459 within 0.5%; operating cash flow 445/446 within 0.5%; net income 433/457 within 0.5%; market value 452/487 within 5%; 23 scored a quarter behind a filing over 30 days old; 1 with no filing in the cache for 165 days; filings cached 7 days ago |
| Top 25, worth a look | EXPE (#1: equity 6.2% of assets); HST (#2: net income 1.29x after-tax operating income); PSX (#9: net income 1.28x after-tax operating income); DXCM (#13: operating cash flow 36% off the filing); CF (#25: net income 15% off the filing) |
| Data run timing | **17 min** total; slowest `fetch.tickers` 546 s, `context.sec_insider` 158 s, `snapshot` 140 s; 0 tickers rate-limited |
| Code-session login | 2026-12-30 20:32 (27 days) |
| Context coverage | options usable 469/499 (30 quotes-closed) - insider from SEC 499/499 - earnings variability 440 |

## Coming up

Dates the project has committed to. A past-due line stays until the session that
does it deletes it from `COMING_UP` in `scripts/write_brief.py`.

- 2026-12-04 (in 1 day) - The expected move's first one-month reading: readings before 2026-11-04 recorded no price and are excluded, not spliced. (The ATM volatility and the skew restart under our own construction from the 2026-11-27 log - see 2026-12-28.) `METHODOLOGY_CHANGELOG.md`
- 2026-12-15 (in 12 days) - Decide the year-to-date-column proposal (score a stock on the filed twelve months when its operating cash flow provably counts part of a year twice): re-run `research/measurements/2026-11-17-ytd-signature-history.py`; section 7's four conditions were written before any further page was read. Its status line reads WAITING, not OPEN, until then. `research/2026-11-17-ytd-in-a-quarterly-column.md`
- 2026-12-15 (in 12 days) - Re-run the filing cross-check's range table over the runs from 2026-11-18 (`research/measurements/2026-11-17-filing-crosscheck-range.py`); promote total assets, equity and operating cash flow to a gate at 25 only if each stayed <= 5 on every one. The 2026-11-16 re-run was NOT met (operating cash flow 10; section 6). Read section 7 first: the check cannot see 20 companies whose filings the SEC's record stopped carrying, and the rule is unchanged by that. `research/2026-10-14-yahoo-vs-sec.md`

## Things that needed attention

- The regenerated artifacts contradict claims this project asserts about them.
- Refusing to publish. The live site keeps the last good version.
- Run discarded: published-claims check failed - fix the generator, not the file.

## What changed in the repo

- `7e36531 NIGHTLY_LOG 2026-12-03 (13:00): the tag-gap proposal refused by its second reader; the class-level share count second-read`
- `2c9e80b Second reader on the Visa/Berkshire class-level share count (note 9h): holds; one immaterial filer date error recorded`
- `05e4812 v2 tag-gap proposal REFUSED: 1 of 7 candidates passes criterion a (~0.07 of 5.36 points), interest lever fails a/a2; dividends tag rides with the next rebuild`
- `c4507fc Second reader on the v2 tag-gap proposal: step 3 refused (cannot meet criterion c), extra tags after the family, criterion a2 - fixed before measuring`
- `6e40785 brief: code session 2026-12-03`
- `d90ba63 NIGHTLY_LOG 2026-12-03 (06:00): gate results`
- `360a682 NIGHTLY_LOG 2026-12-03 (06:00): the instrument's step 2 was already done; the filed-input coverage gap measured and a build proposed`
- `cd9d5ba Note: v2's remaining free gap is filed-input coverage - which tags the gap companies file, and a build with criteria fixed first (Proposal OPEN)`
- `a44c375 wip: the instrument's 'free points' step was done in October; the remaining free gap is XBRL tag coverage (measured)`
- `91fc2fa Measure: backtest v2 already recomputes 33.1 of the 34.5 'free points' each month; price-target upside was never free`
- `2e94e5f rebuild_months: say so before a rebuild if Visa's and Berkshire's side file is missing or behind`
- `472a343 NIGHTLY_LOG 2026-12-03 (owner-run, overnight): the refused run's cause fixed; Visa and Berkshire's class-level count built`
- `8eade87 Share-count note 9f-9g, plan, project rules and owner queue: the class-level count as built - criteria e-k all met; three of the original four`
- `80e28f6 A flag changes neither the score nor the rank: check that, not where today's flagged stocks happen to rank`
- `3eb9d1c brief: data run 2026-12-03`

## The session's own account

> 2026-12-03 (13:00) - QUEUE. The morning's tag-gap proposal REFUSED by its second reader: one of seven candidate tags agrees with the live figures (~0.07 of 5.36 points), the interest lever fails, and the long-term-debt fallback could never meet criterion c. The overnight Visa/Berkshire build second-read: it holds
> 
> **Health (rule 8, all five):** last code session ran? yes - `logs/nightly-2026-12-03_060001.log` (completed). Data loop published? **no** - `logs/datarun-2026-12-03_020001.log` (refused by its publish gates (published-claims check failed); HEALTH: PASS). Evidence base at `1m`: 6 of 8 needed at the 1m horizon (62 rows, but overlapping windows are not independent; 158 rows across all horizons), newest 1m run date 2026-10-30 (34 days ago, bound 40). Priority 0: `allow_auto_apply` **false**. Top open roadmap item: **0.13, The Factor Lab** (age **52 days**; a standing programme, last advanced **8 days** ago per `plan/factor-lab.md` (bound 21)); also open: 0.14 50d. Shipped to readers: 12 commit(s) changed what a reader sees, 0 methodology change(s), in the last 7 days.
> 
> **The data loop:** the 02:00 refusal is the one the overnight owner-run session fixed and rehearsed on
> that run (a test's premise); the fix is on `main` and the 18:00 retry should publish. Not re-done.
> No stash. Factor Lab: not late (8 days, bound 21), so not deferred.
> **Tests:** before 4,679 passed, 1 skipped (parallel, 4 min 15 s); after **4,679 passed, 1 skipped**
> (no test added or changed). Gates: 2 dry run OK; 3 `index.html` 1,003,169 bytes, all three payload
> files parse; 4 clean; 5 `rehearse_publish.py --changed-since origin/main` **REHEARSAL PASSED**.
> **Owner queue / rotation:** QUEUE slot. One open proposal on arrival (the 06:00 session's own,
> `research/2026-12-03-v2-free-points-and-tag-gaps.md` section 4), so deciding it came first, as both
> the prompt and the morning's Next required; then that entry's Next 3.
> 
> ### Did
> 
> - **Reviewed the proposal against `pit_record.py` before measuring anything** and wrote three
>   findings into the note (section 6), committed before the measurement ran (`c4507fc`):
>   1. **Step 3 (long-term debt from the last 10-K) cannot meet criterion c by construction:**
>      `totalDebt_bs = _nan_sum(longTermDebt, current debt, leases)` is already finite for those
>      companies, so filling long-term debt changes a finite field, and EV and EV/EBITDA with it.
>      Refused; it would need its own proposal whose criteria own that consequence.
>   2. **Appending to the tag tuples, as step 2 said, can move a finite value too** - `Filed._pick`
>      tries each tag alone and only then the `"@key"` family, so a new tag would displace a value the
>      family formed today. Any build tries new tags *after* the family.
>   3. **Added criterion a2:** an interest candidate exists to form EBIT, so the EBITDA it forms must
>      meet the same 10%/80%/n>=3 bar against the live EBITDA.
> - **Measured criterion a** (`research/measurements/2026-12-03-v2-tag-candidates.py`, JSON beside it):
>   276 companies' `companyfacts`, candidate rows cached gitignored, each candidate tried alone in that
>   order, at v2's newest month against run `6336c3509735`. Passing: **`PaymentsOfOrdinaryDividends`
>   only** (16 of 16 within 10%). `InterestExpenseOperating` passes a (11 of 11) but forms EBITDA for
>   only 2 comparable companies (a2 fails, n < 3); `InterestAndDebtExpense` 60%; the three capex
>   candidates 0-38% (they are *parts* of capex: Welltower's capital improvements $1.17bn against
>   $34m, Weyerhaeuser's $52m against $543m); cost of goods before D&A 68% (within 4% for most
>   non-utilities, 40-115% off for PSEG, NiSource, Pinnacle West and Kinder Morgan).
> - **Decision: REFUSED as a build** (note section 7, status line rewritten; `open_proposals()` now
>   empty). What passes reaches one metric (sustainable growth, 1.95) for at most 17 companies, about
>   **0.07 of the 5.36** points - not worth a 176-month rebuild and a 32-row rerun on its own. The
>   dividends tag is recorded to ride with the next rebuild made for another reason, after the family,
>   with criterion c checked then; **the EBITDA gap is not a tag-list problem.** Updated CLAUDE.md
>   priority 3, `plan/backtest-v2.md`, `plan/research-engine.md` 4(d) and the owner item, which all
>   named this build as the instrument's next step - the next step is now survivorship.
> - **Second reader on the overnight Visa/Berkshire build** (the morning's Next 3; note section 9h):
>   it holds. Point in time (each side-file row carries its filing date; split by filing date);
>   admission is the two tickers and the one concept, checked on the files; Berkshire equals the live
> ...

---

If a run says **refused by its publish gates** or **held back by its gates**, that is the safety
gates working: the live dashboard was left untouched rather than published with bad data.
`logs/` has the detail, and `ROLLBACK.md` covers undoing anything.

