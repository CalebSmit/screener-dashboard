# Morning Brief - Monday 07 December 2026, 13:34

Written automatically after each run. Newest state only - the full
history is in `NIGHTLY_LOG.md`.

## At a glance

| | |
|---|---|
| Data run (2 AM) | **completed** - last ran today |
| Code session (latest) | **completed** - last ran today |
| Dashboard data from | 2026-12-07 02:00 |
| Stocks scored | 499 |
| With a price | 499/499 |
| With an analyst target | 497/499 |
| Top 5 | EXPE, HST, VLO, APA, EG |
| Ranking's lean on growth | -0.013 (within the review's +-0.05 band; 2026-10-13 read -0.009) |
| Shipped to readers | 10 commit(s) changed what a reader sees, 0 methodology change(s), in the last 7 days |
| Evidence for weight changes | 6 of 8 needed at the 1m horizon (64 rows, but overlapping windows are not independent; 165 rows across all horizons), newest 1m run date 2026-11-04 (33 days ago, bound 40) |
| Context signals | up to 1 effective observations of 8 needed. Not enough for a t-statistic yet. |
| Inputs vs SEC filings | total assets 457/457 within 0.5%; operating cash flow 443/444 within 0.5%; net income 431/455 within 0.5%; market value 450/485 within 5%; 28 scored a quarter behind a filing over 30 days old; 3 with no filing in the cache for 165 days; filings cached 3 days ago |
| Top 25, worth a look | EXPE (#1: equity 6.2% of assets); HST (#2: net income 1.29x after-tax operating income); DXCM (#7: operating cash flow 36% off the filing); PSX (#9: net income 1.28x after-tax operating income); NTAP (#11: a period behind its filings); BBY (#13: a period behind its filings); TPR (#25: equity 5.2% of assets) |
| Data run timing | **20 min** total; slowest `fetch.tickers` 637 s, `fetch.retry` 138 s, `context.sec_insider` 114 s; **40 tickers rate-limited** |
| Code-session login | 2026-12-30 20:32 (23 days) |
| Context coverage | options usable 422/499 (77 quotes-closed) - insider from SEC 499/499 - earnings variability 438 |

## Coming up

Dates the project has committed to. A past-due line stays until the session that
does it deletes it from `COMING_UP` in `scripts/write_brief.py`.

- 2026-12-15 (in 8 days) - Decide the year-to-date-column proposal (score a stock on the filed twelve months when its operating cash flow provably counts part of a year twice): re-run `research/measurements/2026-11-17-ytd-signature-history.py`; section 7's four conditions were written before any further page was read. Its status line reads WAITING, not OPEN, until then. `research/2026-11-17-ytd-in-a-quarterly-column.md`
- 2026-12-15 (in 8 days) - Re-run the filing cross-check's range table over the runs from 2026-11-18 (`research/measurements/2026-11-17-filing-crosscheck-range.py`); promote total assets, equity and operating cash flow to a gate at 25 only if each stayed <= 5 on every one. The 2026-11-16 re-run was NOT met (operating cash flow 10; section 6). Read section 7 first: the check cannot see 20 companies whose filings the SEC's record stopped carrying, and the rule is unchanged by that. `research/2026-10-14-yahoo-vs-sec.md`

## Things that needed attention

- GATE 5 note: ENGINE CHANGED since run d6b47dd892a7 was scored (run_screener.py): this rehearsal shows the new page code on that run's old scores, so the next 02:00 run is the first to put the new scores before the claims gate. A page branch keyed on a new payload field needs a test that sets the field in the browser (prompts/nightly.md, section 4).

## What changed in the repo

- `ead3afa NIGHTLY_LOG 2026-12-07 (13:00): Quality proposal accepted and built`
- `b1272be Quality's evidence stated at the strength its sources support (second reader ACCEPTS note 9.1)`
- `15232d4 brief: code session 2026-12-07`
- `f71a5d1 NIGHTLY_LOG 2026-12-07: gate results`
- `c9e4bc0 Question 5 answered: record the drop-leverage observation; plan, CLAUDE.md and the nightly prompt say so`
- `673b189 Regenerate the overview and page: 28 alternative weightings (summary.json)`
- `01877d8 Research engine: drop-leverage run; every row rerun after the registration (no other figure moved; 28 alternatives, 0 better, 0 worse)`
- `3a192d3 wip: NIGHTLY_LOG 2026-12-07 entry (research: what is Quality for?)`
- `252ac4f Register drop-leverage before its first run (research/2026-12-07-what-is-quality-for.md section 9.2)`
- `5f0a011 Research: what is Quality for? (plan/factor-lab.md question 5)`
- `af6e853 brief: data run 2026-12-07`
- `33d3280 data: screener run 2026-12-07 - 499 scored, top: EXPE HST VLO APA EG`

## The session's own account

> 2026-12-07 (13:00) - QUEUE. The morning's Quality proposal ACCEPTED by its second reader, with three amendments checked against the PDFs and the lab's data, and built: the methodology page no longer calls ROIC "the single best measure" or the F-Score "highly predictive", and says what Quality is for among large companies
> 
> **Health (rule 8, all five):** last code session ran? yes - `logs/nightly-2026-12-07_060001.log` (completed). Data loop published? yes - `logs/datarun-2026-12-07_020001.log` (completed; HEALTH: PASS). Evidence base at `1m`: 6 of 8 needed at the 1m horizon (64 rows, but overlapping windows are not independent; 165 rows across all horizons), newest 1m run date 2026-11-04 (33 days ago, bound 40). Priority 0: `allow_auto_apply` **false**. Top open roadmap item: **0.13, The Factor Lab** (age **56 days**; a standing programme, last advanced **3 days** ago per `plan/factor-lab.md` (bound 21)); also open: 0.14 54d. Shipped to readers: 10 commit(s) changed what a reader sees, 0 methodology change(s), in the last 7 days.
> **Tests:** before - the runner's baseline, 4,738 passed, 1 skipped (GREEN). My own baseline call
> reported 7 failures, all in modules that read `run_screener.py`, because I had started editing that
> file while the suite ran; the same 7 (`test_methodology_claims_audit` x5, `test_per_band_gates`,
> `test_history_retry`) pass on the edited tree, 102 of 102. After: **4,740 passed, 1 skipped** (two
> new tests).
> **Owner queue / rotation:** no `auto-rescue` stash; no owner marker. The morning's Next 1 was this
> proposal - the one open proposal in `write_brief.open_proposals()`, and deciding it is a second
> reader's first job. The list is empty now.
> 
> ### Did
> 
> **Decided `research/2026-12-07-what-is-quality-for.md` section 9.1: ACCEPTED, built with three
> amendments** (recorded in the note's new section 9.4). Checked against sources, not the note:
> 
> - **Piotroski (2000)**, the reprint in `data/lab/papers/`: p. 20's "differentiation is weak among the
>   largest firms ... isolated to firms in the bottom two-thirds of market capitalization" - confirmed.
>   But p. 6 *argues* (does not test) that growth stocks are less suited to statement analysis because
>   their prices rest on long-term forecasts. The note's wording dropped that; the page now says he
>   argued it but did not test it. The old sentence's "the market has already priced in quality" is in
>   neither page.
> - **Asness, Frazzini & Pedersen**, AQR working-paper copy read with `pypdf` (scratch folder outside
>   the repo): the value-trap sentence is on p. 23 - quoted with only the words that the copy and the
>   note's published version share. pp. 20 and 25 say QMJ does well in crises because unprofitable
>   stocks fall more "even adjusting for their betas", so the page does **not** repeat the note's 5.1
>   reading ("the long-short factor's negative beta"); it says the gain belongs to the side that sells
>   junk, which a long-only holder does not have. 5.1's conclusion for this screener is unchanged.
> - **The lab's figures** recomputed from `factor_lab.load_published()["split"]` (759 months to
>   2026-09): profitability among big companies 0.22% a month (t 2.30), held side 0.09 (t 2.21),
>   shorted 0.13 (t 2.02). The page uses these and Novy-Marx's checked 0.26 (t 1.88), and leaves out the
>   two QMJ figures the note marks "as reported" (Table 15's 0.23, Table 6's 0.03).
> 
> What changed on the page (`build_screener_overview()` in `run_screener.py`; `SCREENER_OVERVIEW.md`
> regenerated, page rebuilt with `scripts/rebuild_page.py`, payload byte-identical):
> 1. Quality's Rationale: "ROIC is the single best measure of business quality" -> "ROIC measures
>    profitability, the part of quality with the strongest published evidence (Novy-Marx 2013; Hsu,
>    Kalesnik & Kose 2019)". Shortened from the note's suggestion so it makes no claim about weights.
> 2. The Piotroski conditional paragraph's opening: what the paper tested, where it was weak, what it
>    only argued.
> 3. New **"What Quality is for, among large companies."** paragraph: the three jobs and how strongly
>    each is supported, with the papers' and the lab's figures, ending "not results of this screener"
>    (CLAUDE.md 0.15).
> 
> ...

---

If a run says **refused by its publish gates** or **held back by its gates**, that is the safety
gates working: the live dashboard was left untouched rather than published with bad data.
`logs/` has the detail, and `ROLLBACK.md` covers undoing anything.

