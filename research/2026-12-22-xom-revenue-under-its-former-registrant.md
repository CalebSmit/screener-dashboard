# XOM's revenue sits under its former registrant (2026-12-22)

**Tuesday, product through the numbers.** Reading the top of today's page as a user would, the #1
stock (APA) rests on 23 of 27 metrics: its revenue metrics are empty. So are twelve stocks' in all,
every switched page since 2026-12-10 (`kpis.revenue_source.left_out`, `NO_CURRENT_NOTE`). This note
finds each one's cause, and for one of them - ExxonMobil - a fix, which it proposes rather than
builds, because building it crosses a guard a test was written to hold.

## 1. Why the twelve have no revenue

Read in `data/sec/pit/facts.parquet`, the concept census (`data/sec/pit/concept_census/`) and, for
LHX, SEC's own `companyconcept` record:

| Cause | Stocks | What the page can do about it |
|---|---|---|
| Revenue filed under a concept outside the reader's six tags | DTE, XEL (`RegulatedAndUnregulatedOperatingRevenue`); APA (no us-gaap revenue concept in the census since 2021-06) | A tag question - the 2026-12-11 refusal and the 12-16 synthesis (section 5) leave it to research written before looking at who it rescues. Not touched here. |
| The filer tagged the full year on a 90-day period | LHX: fiscal-2025 revenue $21.865B, start 2025-10-04, end 2026-01-02 (accession 0000202058-26-000015, frame CY2025Q4) | Nothing: the cache is faithful to the filing. Its quarters are read, so revenue growth is scored. |
| A holding-company reorganisation | **XOM** - section 2 | The proposal below. |
| Banks and new listings | FITB, RF, SYF, TFC (the bank profile scores no revenue metric); HONA, VMRK, VYLR (filings start in 2026) | Nothing to fix. |

## 2. ExxonMobil

ExxonMobil files as **ExxonMobil Holdings Corp (CIK 2115436) from August 2026**
(`data/sec/company_tickers.json`). `facts.parquet` is fetched by today's CIK, so it holds XOM's two
2026 10-Qs - 162 rows, the fewest of any established company - and none of Exxon Mobil Corp's 10-Ks.
With quarters and no fiscal year the reader forms no twelve-month or annual revenue. Every switched
page has scored XOM, the index's largest energy company, without EV/sales, Beneish or 3-year growth.

Those 10-Ks are already on this machine: `data/sec/pit/facts_predecessor.parquet`, which
`backtest_v2._load_facts` has joined since 2026-10-24 (written by
`research/measurements/2026-10-24-predecessor-facts.py`: for every ticker in today's universe, every
CIK the membership history recorded for it; no list of companies).

**Measured** (both read-only, committed with this note):

- `research/measurements/2026-12-22-filed-revenue-predecessor.py` - the reader on all 503 tickers,
  with and without the side file: **one ticker changes, XOM, every field empty -> filled**; no other
  ticker's revenue moves by any amount. XOM's figures match Exxon's reported "Total revenues and other
  income": FY2024 $349.585B, FY2022 $413.680B; FY2025 $332.238B; twelve months to 2026-09-30
  $396.627B. The fragment guard passes it.
- `research/measurements/2026-12-22-xom-rescored.py` / `.json` - today's published run re-scored
  offline with that one change. Controls first: the run's own metrics on all eight revenue-reading
  columns and its 498 composites and ranks are reproduced exactly. Then: XOM EV/sales 1.68, 3-year
  revenue growth -7.1% a year, Beneish -2.71; Valuation 40.5 -> 44.2, Quality 57.9 -> 56.7, Growth
  48.4 -> 46.8; composite 51.31 -> 51.64, **rank 230 -> 218**. Spearman 0.99999, no top-25 change,
  every factor exposure within 0.0003.

**Built, then reverted the same session.** `filed_revenue.load_facts` joining the side file passed
its own tests and failed `tests/test_v2_data_fixes.py::test_the_side_file_is_in_no_production_path`:
*"v2 and its research engine only. The same rule as `lookahead.py`: a point-in-time rebuild must
never become an input to the live run."* Widening that test's allowed list is not a call for the
session that wants the change.

## 3. The case each way

**For reading it in production:**

- The rows are ExxonMobil's own 10-K facts as filed, in the same eight columns as `facts.parquet`, and
  the reader's rule already picks among filings by filed date. Nothing in them is restated or
  reconstructed; the look-ahead concern `lookahead.py` guards (restating history at a past price)
  does not arise.
- Production already reads the `pit/` cache for revenue (`facts.parquet`, 2026-12-10 entry), so the
  boundary in force is "no backtest *code*" (`test_reader_imports_no_backtest_code`), and that would hold.
- The measured effect is one stock, empty -> filled, 12 places, and no exposure step.

**Against:**

- The side file is written by a research script from the backtest's membership history
  (`ciks_by_month.json`), with admission bounds argued there. A backtest session that rebuilds it
  under a different rule would change the live run's inputs with no production test noticing - the
  coupling the guard exists to prevent.
- It fixes one stock, only while Yahoo serves no revenue, and only until ExxonMobil Holdings files its
  first 10-K (fiscal 2026, due about late February 2027), which carries FY2025 and FY2024 as
  comparatives under the new CIK. The gap closes by itself then - checked on 2027-03-02 (the brief's
  Coming up).
- Production has its own mechanism for filings under another registrant
  (`sec_fundamentals._facts_filed_under_a_co_registrant`, 2026-11-18). A reorganisation could be
  followed there - but production has no source for a *former* CIK except the backtest's history,
  which is the same coupling by another route.

**My reading:** against, narrowly. The coupling is real and the benefit is one stock for about two
months. But the person who wrote the guard was protecting against restated history, and these rows
are not that; a second reader may weigh it the other way.

Proposal as written (decided in section 4): let `filed_revenue.load_facts` join `data/sec/pit/facts_predecessor.parquet` (XOM's 10-Ks; the measured effect above), which needs `tests/test_v2_data_fixes.py::test_the_side_file_is_in_no_production_path` to allow `filed_revenue.py` - or refuse, and the gap closes with ExxonMobil Holdings' first 10-K.

If accepted: the code is three lines in `load_facts` plus an unreadable-file guard (both in this
session's history, commit `bc36a7f`), the two tests from that commit, a changelog entry quoting
section 2, and the guard test's allowed list widened by that one file with this note cited.
`kpis.methodology_version` does not move (`filed_revenue.VERSION_TAG` is unchanged).

## 4. Decision - REFUSED (2026-12-22, 13:00 session, a reader who did not write the proposal)

Re-checked before deciding, not taken from sections 2-3:

- **Who maintains each file.** `facts.parquet` is a production cache: `sec_fundamentals.refresh_companyfacts`
  rewrites it at most weekly (on disk 2026-12-18 02:18). `facts_predecessor.parquet` was written once,
  2026-10-24 13:16, by `research/measurements/2026-10-24-predecessor-facts.py`, is gitignored, and no
  production step refreshes, checks or records it. The admission bounds that make it safe ("a row filed
  after today's first filing is dropped", the tenure bound) are applied **at build time** in that script
  (`admit`, `tests/test_v2_data_fixes.py`), against the `facts.parquet` of that day. Reading it live would
  make a research script's build-time rule part of the live run's inputs, with no production test of it.
  That is the coupling the guard names, and it is a stronger point than "a backtest session might rebuild
  it": nothing would notice if it were rebuilt, deleted or went stale.
- **What the reader gains.** One stock, mid-table (XOM 230 -> 218 on the re-score), no top-25 change, no
  exposure step, for the weeks until ExxonMobil Holdings' first 10-K (due about late February 2027) - and
  only while the filings route is switched on at all. The page already says how many metrics each stock
  rests on, so the gap is disclosed, not hidden.
- **The project's standing direction on holes.** Twice a hole in the revenue series has been refused a
  patch from a second source (2026-10-15 section 3c; 2026-11-30 section 10). This would be a fallback
  inside the fallback, for one company.

The proposal's own reading of the rows is right - they are Exxon Mobil Corp's 10-K facts as filed, not a
restatement, and look-ahead does not arise. That is why this is a refusal on ownership and benefit, not on
correctness. **Reopen if** a second established company in the universe loses its annual filings to a
reorganisation while the filings route is on (then the fix serves a class, and production should own the
former-CIK fetch itself, refreshed with `facts.parquet`, rather than read the research file), or if the
2027-03-02 check finds ExxonMobil Holdings' 10-K still does not carry fiscal 2025.

**Proposal status: REFUSED** - 2026-12-22 (13:00): production would read a research-built side file nothing in production maintains, for one mid-table stock for about ten weeks; the gap closes with ExxonMobil Holdings' first 10-K (checked 2027-03-02).

## 5. Reopened by its own condition and resolved - 2026-12-29 (13:00 session)

Section 4's first reopening condition was met at 06:00 the same day: **Sysco** lost its annual filings
to a holding-company reorganisation (the SEC's ticker file gave SYY to Sysco Holdings Corp, CIK
2134688, with no 10-K or 10-Q), while the filings route was on. That session built what section 4 said
production would then need - **production owning the former-CIK fetch itself, refreshed with
`facts.parquet`**: `sec_fundamentals.PREDECESSOR_REGISTRANTS` and `predecessor_rows`
(`research/2026-12-29-a-ticker-moved-to-a-successor-registrant.md`). It reads the old registrant's
`companyfacts` in the weekly refresh, beside the listed one, and admits only filings made before the
listed registrant's first periodic report. It does not read `facts_predecessor.parquet`, so the
refusal's reason - a research-built side file nothing in production maintains - does not apply, and
`tests/test_v2_data_fixes.py::test_the_side_file_is_in_no_production_path` is untouched.

XOM is the same shape and was added as the table's second entry, `"XOM": 34088`, from the SEC's own
submissions records (`research/measurements/2026-12-29-syy-cik-probe.py 2115436 34088`):
ExxonMobil Holdings Corp (CIK 2115436) holds the ticker and has filed two 10-Qs (to 2026-06-30, filed
2026-08-03; to 2026-09-30, filed 2026-11-02); Exxon Mobil Corp (CIK 34088) filed every report before
them, the FY2025 10-K on 2026-02-18 and the 10-Q to 2026-03-31 on 2026-05-04 among them.

**Applied to the cache (rule 11)**, so the 2026-12-30 run does not wait for the next weekly refresh:
`research/measurements/2026-12-29-install-syy-predecessor-facts.py XOM` (now takes a ticker) read both
records with the module's own functions, checked the cache's 162 XOM rows equal today's record of the
listed registrant, and appended Exxon Mobil Corp's 4,879 admitted facts (newest filed 2026-05-04);
2,445,772 -> 2,450,651 rows, every existing row unchanged (asserted). **Checked against this note's
section 2, which measured the same figures by another route** (`research/measurements/2026-12-29-xom-filed-revenue-check.py`):
the reader now gives XOM FY2025 $332.238B, FY2024 $349.585B, FY2022 $413.680B and twelve months to
2026-09-30 $396.627B - **all four equal to the dollar**. Section 2's re-score (rank 230 -> 218 on the
12-22 run, no top-25 change, every exposure within 0.0003) is the expected effect; the 2026-12-30 run is
the first to show it.

The refusal of section 4 stands as a decision about the side file. What changed is that the condition it
named arrived, and the route it named was built for a second company first.

