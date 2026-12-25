# Beyond the S&P 500: a phased plan to add NASDAQ and NYSE stocks

**Opened 2026-10-28, owner direction** (in chat, owner-run session): *"right now we only have the
S&P 500 stocks, and that's good. There's been some really good testing done on these stocks. But
over time, I would really like to get the NASDAQ and the New York Stock Exchange tickers in here as
well ... we would have to phase it in bit by bit."*

This is a long-horizon item. The point of this file is that each phase is small enough for one or
a few sessions, has a measured exit test, and **never changes what the S&P 500 ranking publishes
until a phase says so out loud.** `OWNER_FOCUS.md` carries the item; this file carries the queue.

## What stays fixed throughout

- **The S&P 500 ranking stays exactly what it is** - same universe, same ranks, same
  `signals.json` - until the owner decides otherwise. A broader universe is published *beside* it,
  never instead of it. The S&P 500 page is the one the testing, the research notes and the
  evidence series are about.
- **The bot keeps trading the S&P 500 ranking.** `signals.json`'s top 40 and the payload contract
  (`tests/test_bot_payload_contract.py`) are not touched by any phase here. Pointing the bot at a
  wider universe is a separate owner decision with its own bot ROADMAP item.
- **Evidence series are per universe.** The live IC history, snapshots, context log and the
  research engine's ledger are S&P 500 series. A second universe gets its own; mixing them would
  break the one-observation-per-run-date rule and every effective-observation count.
- **No paid data** (owner, 2026-10-15). Every source below is free.
- **Methodology is research-led** (CLAUDE.md rule 4). The weights were researched for large
  companies (`research/2026-10-12-value-and-momentum-among-large-companies.md`,
  `research/2026-10-20-size-weight.md`). Whether they carry to smaller companies is a research
  question for phase 0, not an assumption.

## Why this cannot be done in one step - measured 2026-10-28

| What | Today (S&P 500) | At ~1,500 stocks | At ~4,000-5,000 |
|---|---|---|---|
| `dashboard_data.js` | 6.2 MB (~90% is `stock_detail`) | ~18 MB | ~55-65 MB |
| Yahoo fetch (`fetch.tickers` + `fetch.retry`) | 795 s on 2026-10-28 | ~40 min | ~2 h+ |
| SEC Form 4 refresh | 98-400 s | ~3x | ~10x |
| Repo growth per run (measured 0.36 MB/version) | ~7.6 MB/month | ~3x | ~10x |

Plus constants that encode "about 500": `scripts/check_run_health.py` `MIN_SCORED = 490`,
`scripts/data-run.ps1` `$universe = 500`, `scripts/rehearse_publish.py` `MIN_UNIVERSE = 495`,
`universe_history.py` `MIN/MAX_PLAUSIBLE_MEMBERS = 495/515`, the input gates' top-25/top-40
continuity rules, `const N = D.table_data.length || 500` in the page, the methodology text
("about 500 stocks") and at least five test modules with a `>= 490`-style floor. Each is right for
the S&P 500 and must become a property of *the universe being run*, not a literal.

## The phases

### Phase 0 - Research (a Monday): what changes below the large caps

**WRITTEN 2026-11-02 (owner-run evening): `research/2026-11-02-universe-expansion-phase0.md`.
DECIDED 2026-11-03 (13:00 scheduled session, which did not write it) - all three pre-registrations
ADOPTED, two with a correction the review measured; note section 9.** Phase 0 is CLOSED.

### The three decisions, pre-registered. Do not re-fit these to a result.

They are written here, dated and committed, for the same reason the momentum panic rule's three
numbers are (`tests/test_momentum_panic_rule.py`): a floor chosen after seeing what it admits is
not a floor. `tests/test_universe_expansion_preregistration.py` fails if any of them changes
without this file and the note changing with it.

1. **Universe order: the S&P 1500 first** (phases 2-3), then the all-listed universe above the
   floor (phase 4). Measured: the free lists give 503 + 400 + 603 = **1,505-1,506 names**.
2. **Phase-4 floor: the NYSE 20th-percentile market cap** from Ken French's `ME_Breakpoints` file,
   the most recent June row, applied from July and held twelve months. **July 2026 - June 2027:
   $1,224.13M** (June 2026 row, n = 1,079 NYSE stocks) - verified independently from the file,
   exact. Plus Russell's exclusions (price >= $1, US exchange, no SPACs, LPs, trusts, closed-end
   funds or ETFs).
   **Adopted for one reason only: it is the line Fama & French (2008), Hou/Xue/Zhang (2020) and
   Jensen/Kelly/Pedersen (2023) all draw, so their findings apply above it.** The note's two other
   arguments for it are struck, measured over 2015-2026: the agreement with S&P's $1.2B addition
   floor is **this June's coincidence** (June 2025: $870M; June 2020: $484M), and the line is far
   from stable - **+112.1% in June 2021, -34.4% in 2022, +40.7% in June 2026**.
   **Consequence to carry into phase 4:** the universe churns at its bottom edge every July, by a
   different amount each year, so the input gates below must be re-derived **from a July replay**,
   never from an average month.
3. **Percentiles within `(Sector, size_band)`**, with the sub-ten-peer fallback changed from
   universe-wide to **band**-wide. The S&P 500 comes out byte-identical - measured, not argued:
   **0 of 23,092 percentile values differ**, against **20,151 differing (up to 68.93 points)** for
   a genuine two-band split, so the check has teeth.
   **The fallback's cost, measured:** 1 of 301 weight-bearing cells falls back today
   (`beneish_m_score` in Financials); **27 of 903 guaranteed after the split, 35 with availability
   applied** - and every guaranteed one is in **S&P 400 Communication Services (6 members)**, the
   only sector-band group under ten members anywhere in the S&P 1500. **The thin group is in the
   middle band**, so phasing the 600 in last does not defer it.

**Resolved for phase 1:** the note's section 7 says both "keep 2e9 for the S&P 500" *and* "set 0
for S&P index bands", which contradict each other for the one band whose byte-identity is the exit
test. Measured: **0 of 503 members sit below $2B; the smallest is MOS at $6.050B**, p1 $8.796B. So
**one rule - `min_market_cap: 0` for every S&P index band, the 500 included** - is byte-identical
today and does not need a special case. Reopen only if a member comes within 2x of the floor; the
guard against an absurd market cap belongs in `check_run_health.py`, not in a filter that silently
drops index members.

**Left open on purpose, not deferred:** section 4's choice between coverage rules (a) MSCI-style
renormalising, (b) Russell's shrinkage schedule and (c) a minimum share of category weight. It is
a **present-day** methodology change - today it would move one S&P 500 stock (Loews, whose whole
Revisions category rests on days-to-cover) and six more partly - so it gets its own changelog
entry decided on its own merits, not as a side effect of phase 3.

One complete note in `research/`, literature and practice, ending in a `**Proposal status: OPEN**`
line. Questions it must answer:

1. **Which universe first.** The S&P 1500 (adds the MidCap 400 and SmallCap 600) keeps the same
   index committee rules, including the positive-earnings entry screen, so the screener's
   assumptions carry furthest; an "all NYSE + NASDAQ common stocks above a floor" universe is what
   the owner ultimately asked for. Expectation to test, not assume: S&P 1500 first.
2. **Microcaps.** The anomaly literature finds many published effects concentrate in the smallest
   stocks and weaken or vanish once those are controlled for (to verify and quote with effect
   sizes: Fama & French 2008, "Dissecting Anomalies"; Hou, Xue & Zhang 2020, "Replicating
   Anomalies"). How practitioners set the floor - market-cap and dollar-volume minimums, NYSE
   breakpoints - and what number to pre-register.
3. **Percentiles.** Today a metric is ranked within its sector across ~500 large companies. With
   small companies in the pool, is a stock ranked against its sector, its sector *and* size band,
   or something else? What MSCI, FTSE Russell and S&P do.
4. **Data coverage.** Analyst targets and estimate revisions thin out in small caps; how
   practitioners score a stock with no analyst coverage, and what that does to the Revisions
   category (currently weighted) and the coverage filter.
5. **Which existing research notes stop applying** below large caps, by name.

### Phase 1 - Make the universe a parameter (no published change)

Engineering only; the S&P 500 page must come out byte-identical (`git diff` on both payloads
empty after a rebuild from the same run).

**This is the next stage. It is engineering only; no decision above is re-opened here.**

**Progress, 2026-11-28 (13:00 session): bucketing measured before it is built - and the key this
plan named is the wrong one.** `research/measurements/2026-11-28-detail-shard-buckets.py`
(read-only, on the 11-27 18:00 payload, 499 stocks). Today a sheet open costs **the whole
`dashboard_detail.js`: 1,075,090 bytes gzipped**; one stock alone is a median 3,793. **A sheet does
not read only its own stock:** the peer table builds a row for each of its five default peers from
the peer's `raw` + `financials` (`buildPeerRow`), and the peers are the five nearest **by market
cap inside the sector** (`_get_peers`; 2,495 of 2,495 peer links same-sector). So the cost of an
open is the buckets of the stock *and* its peers:

| Key | Files | A sheet with its peers, median | Worst | Calendar, 14 days |
|---|---|---|---|---|
| one file (today) | 1 | 1,075 KB | 1,075 KB | 1,075 KB |
| ticker hash, mod 16 (~32 stocks) | 16 | **5 files, 390 KB (36%)** | 6 files, 501 KB | 13 files, 969 KB |
| ticker hash, mod 32 | 32 | 6 files, 222 KB (21%) | 6 files, 312 KB | 15 files, 604 KB |
| sector | 11 | 1 file, 135 KB (13%) | 183 KB | 5 files, 650 KB |
| **sector, cut into ~32-stock market-cap runs** | 16 | **1 file, 69 KB (6%)** | 2 files, 168 KB | 6 files, 463 KB |
| sector, ~16-stock market-cap runs | 32 | 1 file, 36 KB (3%) | 2 files, 78 KB | 11 files, 390 KB |

A ticker hash scatters every peer set: a 32-stock bucket costs about what five of them do, because
five are fetched. The sector alone keeps peers together but does not scale (its largest file is ~946
KB at 1,500 stocks, ~3.2 MB at 5,000). **Contiguous market-cap runs within a sector** are the peer
rule's own order, so a sheet reads one file (two at a run boundary) and the cost is flat in the
universe. Gzip loses little by the cut (-0.5% summed against one file at ~32 stocks, +2.9% at ~16).
**The key is therefore not a function of the ticker,** which is what the plan assumed: the generator
must publish each stock's bucket in first paint (a ticker -> bucket map is ~2.3 KB gzipped at 499
stocks; as a field on each row, less), and the page never re-derives a run boundary (row 0.8's rule,
one computation, published). **Two readers outside one bucket remain:** a reader-chosen custom peer
(any stock, any bucket - the loader must fetch several and redraw when each lands) and the Reporting
calendar's "Last quarter" column (`eq4` for every row reporting in the window: 20 rows over 5
sectors at 14 days). The calendar is the one first-paint-adjacent reader; the `vol`/`hsum` precedent
fits it - a small `eq4` copy for rows inside the 14-day window, bounded by the calendar, not by N -
but measure that before choosing it over "fetch the rows' buckets".
**The design, as build steps (one a session; none started):**
1. **Generator only, one file still published:** `split_detail` assigns each stock a bucket
   (sector, then market-cap order, `round(n / 32)` runs, ties by ticker) and writes it to first paint
   (`db` per stock); a test that the assignment is the peer rule's order and that a stock's default
   peers sit in at most two buckets for every stock. No page change; payload gains only `db`.
2. **The loader per bucket:** `DETAIL_LOADED` becomes per-bucket state; `detailPending(s, key)` asks
   whether *that stock's* bucket has landed; `ensureDetail(tickers)` resolves when every named bucket
   has; the sheet requests its stock's and its peers' buckets; custom peers request theirs. Every
   reader of `DETAIL_LOADED` / `DETAIL_FAILED` (~15 sites) audited; `tests/sheet_warm.detail_loaded`
   learns which bucket it waits on. Still one file on the wire (every bucket maps to it) so the
   step is testable alone.
3. **Many files:** `dashboard_detail_<bucket>.js`, a **fixed naming scheme and a stale-file sweep**
   (a run with fewer buckets must delete the extras, or Pages serves last month's figures for a
   bucket no stock names). Both runners' gate specs, `$DataArtifacts` (a glob, since the count
   follows the universe), `rehearse_publish.PUBLISHED`, `rebuild_page.PAYLOADS`,
   `check_published_claims.PUBLISHED_ARTIFACTS` and `check_run_health.fold_shards` in the same commit
   - the 2026-10-16 lesson. This is the step that changes the data loop; give it a 06:00 session.
4. The calendar's `eq4`: measured, then a bounded copy or a multi-bucket fetch.

**Progress, 2026-12-22 (13:00 session): step 1 BUILT.** `generate_dashboard.detail_buckets` assigns each
stock its bucket where the peer groups are built, and `stock_detail[t].db` carries it in first paint
(not in `DETAIL_KEYS`); the shard is still one file and nothing reads `db`. The rule as built: sectors
in name order, the peer rule's own column (`_mcap`, else `_mc`) largest first, missing last, ties by
ticker, `max(1, round(n / 32))` near-equal runs, numbered from 0 across sectors; **no market-cap column,
no buckets** (a ticker-order fallback scattered peer sets - the first measurement below ran on the
scored frame, which has no `_mcap`, and read 3 files for 64 sheets). Measured on the 2026-12-22 02:00
run (`research/measurements/2026-12-22-detail-buckets-step1.py`, read-only, against the published peer
lists): **17 buckets of 19-39 stocks; a sheet with its default peers reads 1 file for 461 stocks and 2
for 37, never 3; `db` costs +968 bytes gzipped in first paint (+0.2%).** `tests/test_detail_buckets.py`
(11): the rule, and through the generator that every stock's peers sit in at most two buckets, one its
own. **Next: step 2, the loader per bucket** (still one file on the wire).

**Progress, 2026-12-23 (06:00 session): step 2 BUILT.** The loader keeps a state per file
(`DETAIL_FILES`: pending / loaded / failed) and `detailFileOf(bucket)` names the file a bucket is in -
today `DETAIL_SRC` for every bucket, so nothing on the wire changed; **step 3 changes only that
function** (plus the publishing side). Every reader of the shard's state asks about its own stock:
`detailReady(s)`, `detailFailedFor(s)`, `detailInFlightFor(s)`, `detailPending(s, k)`; the wait texts
take the stock. The 15 sites audited: the about block, Why it ranks here, the Company snapshot, the
peer table (waits while any row's file is in flight), the provenance EV sentence, the category
workings, the quarters/ROE rows, the input rows, the workings CSV, the reporting calendar's column and
its phone line, the case against. Who asks for what: a sheet its stock's and its default peers' buckets
(`requestDetail`, in `renderAbout`); the peer table every row it shows, so a custom peer fetches its
own; the calendar only its rows' (none whose file failed); `ensureDetail(tickers)` resolves per ticker.
The loader redraws the sheet only when the file that landed holds the open stock or a row of its peer
table. `DETAIL_LOADED` / `DETAIL_PENDING` / `DETAIL_FAILED` remain as the page-wide summary (every file
landed / any in flight / any failed) for the tests that read them; **a source test fails if any reader
outside the loader reads them again.** `tests/sheet_warm.detail_loaded(page, tickers)` waits on named
stocks' files. `tests/test_detail_bucket_loader.py` (4) points one bucket at a refused file on the real
page: only that bucket's stock fails, the other is ready, and naming one stock never asks for the
other's file. On the rehearsed 12-23 run (17 buckets, real `db`) a sheet opens with one request and
reads as before at 1440 and 375px. **Next: step 3, many files** - give it a 06:00 session (it changes
`$DataArtifacts` and both runners' specs; see the list in step 3 above). Before it: decide the stale
file sweep's rule and where the bucket count is published so `check_run_health.fold_shards` can fold
the files back.

**Progress, 2026-12-24 (06:00 session): step 3 BUILT - one file per bucket.** The generator writes
`dashboard_detail_<NN>.js` per bucket (`split_detail_files`; the name is a fixed function of the
bucket number) and publishes each address with its own version in first paint, `detail_files`
(`{"15": "./dashboard_detail_15.js?v=..."}`) - **that is where the bucket count is published**, so
`check_run_health.fold_shards` reads every file the payload names and raises on a named file that
is missing. A stock with no bucket still goes to `dashboard_detail.js`, which is written only when
one needs it (a run with no market-cap column is the one-file form unchanged); `split_detail`
alone still makes one shard and drops any `detail_files`, so a test rebuilding a page by hand is
unaffected. **The sweep rule:** writing a run's files, and installing them at the root
(`install_detail_files`, called by `run_screener.py`), removes every detail file of the pattern
the run did not write - the one-file form included - and nothing else. On the page only
`detailFileOf` changed (it reads `D.detail_files`). Publishing side, one commit:
`data-run.ps1` stages `'dashboard_detail_*.js'` as a pathspec and now stages a tracked artifact
the run removed (so the sweep's deletion is committed, not left dirty), parses and header-checks
every shard with the 100,000-byte floor on their sum, cleans untracked bucket files on a refusal,
and **after staging runs `scripts/check_detail_files.py --index`**: every file the staged payload
names must be staged and no stale bucket file may be, or the run is refused (a pathspec that
missed a file would otherwise publish a page asking Pages for files it does not have). The code
loop's gate 3 checks the same, on the working tree. `rehearse_publish` installs the regenerated
shards and removes the published ones the generator no longer writes (restoring both ways);
`rebuild_page`, `check_live_site` (asks for every bucket file the payload names),
`check_published_claims.PUBLISHED_ARTIFACTS`, `audit_stock` and 23 test fixtures read the files by
pattern (`tests/examples.payload_files`). **Measured on the 2026-12-24 02:00 run: 17 files, a
median 58 KB gzipped (39-80), 1,009 KB together; the idle pre-warm on an untouched page fetched
one, `dashboard_detail_15.js`, 52 KB, where it fetched 1,016 KB before; opening the #1 stock's
sheet fetched nothing more** (its peers share the bucket). Verified on that layout installed at
the root: the whole suite in parallel (after fixing three page tests that waited on the page-wide
"every file loaded" state - they now wait on the open stock's files), the claims gate (2,625
passed), the detail-file check and the health fold (498 of 498 stocks). Not verifiable here:
the PowerShell itself (no PowerShell in a scheduled session) - its first real run is the 02:00
data run after the merge; the staged check is what stands between a wiring mistake there and the
site. `tests/test_detail_bucket_files.py` (20). **Next: step 4, the calendar's `eq4`** - today the
Reporting soon panel asks for the buckets of its rows (5 sectors at 14 days), measured first.

**Progress, 2026-12-24 (13:00 session): step 4 BUILT - a bounded copy.** Measured first
(`research/measurements/2026-12-24-reporting-eq4-buckets.py`: every published payload with report
dates, 2026-10-01..12-24, its rows mapped to today's 17 bucket files): **in earnings season opening the
panel fetched all 17 files, ~1,009 KB gzipped** - at 14 days on every sampled date 2026-10-09..11-03,
and at 7 days alone from 10-19 - which is the whole of what step 3 saved; in an ordinary week 4-9
files, 300-570 KB. The column prints one quarter (`[date, surprise]`, the latest with a surprise),
which costs ~14 bytes gzipped a row in first paint: **4.6 KB at the busiest window sampled (347 rows,
2026-10-22)**, ~0.3 KB in an ordinary week. Bounded by the calendar, not by the universe - at 1,500
stocks the fetch would triple in files and the copy only in rows. So `split_detail` keeps `lq` for
every stock reporting within `REPORTING_COPY_DAYS` (14, the panel's longest window - a test holds the
page to it) of the run, copied from `eq4` (the `vol`/`hsum` precedent, `FIRST_PAINT_COPIES`), and
publishes the window as `lq_days`, so the page knows a row inside it with no `lq` has no quarter
rather than one in flight. The page (`rpCopied`, `rpLastQuarter`) reads the copy inside the window and
asks for no file; past it (only reachable by widening the panel's own state) and on a payload with no
`lq_days` it takes the shard path as before. Seen on today's run split by the new code with every
detail file held: STZ, the one stock inside 14 days, prints +5.5% at 1440 and 375px and the panel asks
for nothing. `tests/test_reporting_last_quarter_copy.py` (5): the copy and its window, the page's
window, and on a real page with the files held - figures printed, nothing asked, "–" for a row with no
quarter, "…" and its own file only past the window, and the same figures by the shard path once the
files land. **Phase 1's bucketing is finished.** What is left of phase 1 is in its list above; the
universe itself waits for the owner (2026-12-01).

**Progress, 2026-11-28 (06:00 weekend session): `summary` leaves first paint, the holdings' six
kinds stay as `hsum` - 494,961 -> 426,815 bytes gzipped, -68 KB, -13.8%.** Re-measured first
(`logs/summary_weights.py` on the 11-27 payload): `summary` 69.6 KB gzipped, of which the six
`HOLDINGS_FACTS` kinds 16.2 KB and the target sentence 9.0 KB. Regenerated from the published run
(`logs/regen_summary.py`): folded **0 differences** apart from 499 new `hsum` copies, each equal to its
summary filtered by the tuple. The read-site audit, page: `renderSummary` (every kind - says "Loading
why it ranks here…" until the file lands), `caseItems` (five holdings kinds plus `target` - reads first
paint's copy, and only its target line waits: "Loading the analyst-target line…") and My Holdings'
`holdingCard` (the six kinds, first paint, reads `hsum`); all through `factsOf`, which prefers the whole
list so hand-built payloads render as before. The page's `HOLDINGS_FACTS` is now written from
`generate_dashboard.HOLDINGS_FACTS`, the tuple `split_detail` filters by - one list, not two. The loader
redraws both sheet readers. Outside the page no Python reader of `summary` existed beyond tests:
`test_case_against` (its `data` fixture now folds) and `test_drilldown_presentation` waited for the
file; the membership and fold tests learnt `FIRST_PAINT_COPIES` (`vol`, `hsum`).
`tests/test_summary_in_detail_shard.py` (8), with a read-site tripwire and two held-file browser tests
(holdings notes at first paint - mutation-checked: `factsOf` ignoring `hsum` fails it - and the sheet
waiting then filling without a reopen). Page at 375px: home 6,106px before and after; the top stock's
sheet reads the same 12 sentences once the pre-warm has landed the file. Re-measured after:
`stock_detail` is 41.3% of the 445 KB first paint; `cat_scores` 9.2%, `flags` 7.8%, `hsum` 6.4%,
`contrib` 4.1% - every remaining field has a first-paint reader.
**Next in phase 1:** bucketing the shard (one file per ~32-stock bucket keyed by a function of the
ticker), which is what makes a 1,500-stock universe's detail cost scale with the sheets opened.

**Progress, 2026-11-27 (13:00 session): `raw` leaves first paint - 693,214 -> 493,871 bytes
gzipped, -199 KB, -28.8%.** Regenerated from the published run (`runs/c31edb9b89dc`): folded **0
differences**. The read-site audit: in the page `raw` is read by the open sheet (the peer table's
`buildPeerRow`, `categoryWorkings`, `peerContext`, `metricDetailHtml`, `equationHtml`, the CSV
through the workings rows) and by **two readers outside it, both of one figure, volatility** - My
Holdings' concentration line and the context panel's "Realised, past year" row (drawn when the
context file lands, possibly first). The plan offered "wait, or keep volatility as its own small
field"; the second was taken, because a first-paint surface for a reader with saved names should not
wait on a 951 KB file for one number: `vol` (6.3 KB gzipped, 497 stocks) is copied by `split_detail`
(`FIRST_PAINT_RAW`), equal to `raw.volatility` for every stock, read through `volOf`. The peer table
now draws while the file is in flight with every figure and the median "…" (it had six figures from
`raw` at first paint). Outside the page: `write_brief.context_coverage`'s earnings-variability count
folds the shard; `test_bank_pb_roe_identity`, `test_peer_row_one_path`, `test_holdings_concentration`
and the 2026-10-12 growth-structure measurement script gained the fold - **and
`test_peer_row_one_path`'s empty-state premise had read `financials` as absent since 2026-11-08**,
passing on `raw` alone; it failed loudly when `raw` moved, which is how it was found.
`tests/test_raw_in_detail_shard.py` (8), with a read-site tripwire and a mutation-checked browser test
of the holdings risk gap with the file held. Re-measured after: `stock_detail` is 49.3% of the 512 KB
first paint; `summary` 18.8%, `cat_scores` 8.3%, `flags` 6.8%, `contrib` 3.9%.
**Next in phase 1:** `summary` split into the holdings' six kinds (`HOLDINGS_FACTS`, first paint) and
the rest (the sheet's `renderSummary` / `caseItems`); then bucketing.

**Progress, 2026-11-26 (13:00 session): `pct` leaves first paint - 814,575 -> 693,214 bytes
gzipped, -121 KB, -14.9%.** Re-measured first (`research/measurements/2026-11-08-stock-detail-
field-weights.py` on the 11-26 payload; first paint had grown 801 -> 815 KB since 11-22): `raw`
25.5%, `pct` 15.1%, `summary` 12.8%. **The read-site audit corrected the plan's premise a second
time:** the movers strip and the compare drawer read neither `raw` nor `pct` (the drawer reads
`cat_scores`). Every page reader of `pct` is the open sheet - `unscoredWhy` (score tile and
workings note), `weightProfile`/`categoryWorkings`/`renderCategoryDetails`, `metricDetailHtml`,
`workingsCsv`. Waiting states: each category's workings say "Loading the sector percentiles…"
(weight-table note and not-used list already shown), an unscored tile says "Not scored: no data"
without naming metrics, the CSV waits; the loader redraws tiles and workings keeping open
categories. Outside the page: four test modules gained the fold; `write_brief` reads only `raw`.
Published files regenerated from the published run (`logs/regen_pct.py`): folded **0 differences**
outside the context file, which was deliberately not rewritten (the morning's own-IV switch would
have changed it a day early). **Found on the way:** a refused `dashboard_detail.js` was re-requested
in a tight loop for as long as a sheet stayed open (the failure's redraw called `renderAbout`, which
asked again) - pre-existing since 11-08, fixed (`DETAIL_NO_RETRY`).
`tests/test_percentiles_in_detail_shard.py` (8), with a read-site tripwire.
**Next in phase 1:** `raw` - its one reader outside the sheet is My Holdings' concentration line
(`holdingsConcentration`, `raw.volatility`, live at first paint for a reader with saved names) plus
the peer table and the context panel's volatility (both the sheet). Either the concentration line
learns to wait like the reporting calendar, or `volatility` alone stays in first paint as its own
small field. Then `summary` split into the holdings' six kinds and the rest; then bucketing.

**Progress, 2026-11-22 (13:00 session): `eq4` and `roe5` leave first paint - 908 -> 801 KB
gzipped, -107 KB, -11.8%.** Re-measured first: after `inp`, the heaviest fields left were `raw`
(23.5%), `pct` (14.0%), `summary` (12.1%), then `roe5` (6.9%) and `eq4` (5.2%) - the last two
not on the plan's list, and cleaner to move than the first three. Read-site audit: `roe5` is read
by `metricDetailHtml` alone; `eq4` by `metricDetailHtml` **and the Reporting calendar's *Last
quarter* column** (`renderReporting`), the first reader outside the sheet the shard has taken. It
qualifies under the rule's second half: it prints "…" while the file is in flight (desktop column
and phone line), requests the file itself, and the loader redraws it. Outside the page, only test
modules read either; `test_sec_fundamentals` gained its fold (it would have skipped). Published
files regenerated from the published run: folded whole, 0 differences.
`tests/test_quarters_in_detail_shard.py` (6), with a per-field read-site tripwire.
**Next in phase 1:** unchanged - `raw`/`pct` (the compare drawer could wait; the movers strip
cannot), or `summary` split into the holdings' six kinds and the rest; then bucketing. What is
left in first paint outside those three is ~25% of it, mostly `flags`, `cat_scores`, `contrib`.

**Progress, 2026-11-22 (06:00 weekend session): `inp` leaves first paint - 1,125 -> 908 KB
gzipped, -217 KB, -19.3%.** The first of the four fields the 11-19 entry named, and the heaviest.
**The read-site audit corrected the plan's premise:** `inp` was listed with `raw`/`pct`/`summary`
as "read by the movers strip, the compare drawer and the calculation traces"; it is read by none
of them. In the page, four functions read it, all in the open sheet (`metricDetailHtml`,
`equationHtml`, `renderProvenance`'s recomputed-EV pair, `workingsCsv`); the build's
`calc_trace`, input-mismatch and capped-figure checks and `ranking_audit` run on the whole payload
before `split_detail`. Outside the page (the 11-09 rule): `sec_crosscheck` reads it through
`check_run_health.fold_shards`, which already folded every shard generically; `scripts/audit_stock.py`
and three test modules (`test_metric_lineage`, `test_methodology_claims_audit`,
`test_ytd_column_note`) now fold it back - without that, the equation tests' fixture would have
**skipped** as "payload predates the published inputs" on the first run after this, which is the
2026-11-09 failure shape exactly (a check reading a moved field sees nothing, quietly).
Each reader says it is waiting, the loader redraws provenance and any open metric row, and the CSV
download waits (`ensureDetail()`, a promise) rather than writing a file without its INPUTS block.
Published files regenerated from the published run with the new generator: folded whole, **0
differences** from the committed payload; `audit_stock.py --all` 499/499.
`tests/test_inputs_in_detail_shard.py` (6), including a tripwire: a `.inp` read in any page
function outside the audited four fails the suite.
**Re-measured before moving the next one:** `summary` **cannot** move as a whole - My Holdings'
card (live at first paint for a reader with saved names) prints six kinds of its sentence
(`HOLDINGS_FACTS`); its other two readers, `renderSummary` and `caseItems`, are the sheet's. `raw` and `pct` are read by the movers strip and the compare drawer.
**Next in phase 1:** the audit for `raw`/`pct` (the compare drawer could wait like the sheet; the
movers strip cannot), or `summary` split into the holdings' six kinds and the rest; then bucketing.

**Progress, 2026-11-19 (06:00 session): the `config.yaml` block - shipped, and the floor it
replaces turned out never to have worked.** `universe.index` is read now: `universe.from_config`
resolves it against `universe.UNIVERSES` (one entry, the S&P 500), `universe.CURRENT` is the
configured universe, `run_factor_engine` resolves its own config's before the first request and
passes it to `assign_size_bands`, and `schemas.RunConfig` refuses a name with no definition (the
old comment offered `'R1000'` and `'R2000'`; both silently ran the S&P 500). The measured bounds
stay in `universe.py` beside the measurements that set them - the config names *which* universe,
it does not hold tunable member counts - so phase 2 adds a `Universe` and a key, not a schema.
The floor is set to 0, the resolution above. **What the session found on the way**
(`research/measurements/2026-11-19-market-cap-floor-never-fires.py`): the `2e9` it replaced
had never excluded a stock. `apply_universe_filters` looked for a `marketCap` column and both
callers hand it the metrics frame, which has only `size_log_mcap` - 502 rows in, 502 out, at a
floor of $1 quadrillion. So the change is a no-op by construction and not only on today's data;
and a positive floor is now applied from the engine's own size figure, or the run stops.
**Phase 4 depends on this**: its universe is *defined* by a floor, and as wired it would have
admitted every listed microcap in silence. `tests/test_universe_config_block.py` (19 tests, the
floor exercised on `compute_metrics`'s own output; 4 fail against the old filter).
`METHODOLOGY_CHANGELOG.md` 2026-11-19. Three `RESULT_PATHS` files changed, so the engine's 32
rows were rerun. **Still literal:** `data-run.ps1`'s `$universe = 500`.
**Next in phase 1:** `inp`/`raw`/`pct`/`summary` out of first paint (each needs its own read-site
audit), then bucketing the shard; the membership bounds and the auto-disable trigger wait for
phase 2's `Universe` objects, as written below.

**Progress, 2026-11-08 (06:00 weekend session): the `stock_detail` shard bullet - the mechanism
and its first slice, measured at -19.8% of first paint.**
`stock_detail`'s sheet-only fields now ship in a **third payload file**, `dashboard_detail.js`
(`generate_dashboard.split_detail`, `DETAIL_KEYS = ("about", "industry")`), fetched when the
first sheet is laid out instead of at first paint.

**Why those two fields and not the obvious ones.** Measured before anything was built
(`research/measurements/2026-11-08-stock-detail-field-weights.py`, committed, which prices every
field by removing it from the whole payload and re-gzipping): `stock_detail` is **84.3% of the
1.547 MB gzipped first-paint payload**, and the heaviest single field in the whole payload is
**`about` at 19.3%** - ahead of `inp` (13.8%), `raw` (12.5%), `pct` (8.4%) and `summary` (7.9%).
The *shape* of the shard, though, is constrained by how the page reads the data: **~85 call sites
read `D.stock_detail[t]` synchronously for an arbitrary ticker** (search, peers, holdings,
movers, compare, the hash router), so a per-stock on-demand fetch would have to make every one of
them asynchronous. Enumerating the read sites by enclosing function instead gives the rule this
bullet now follows: **one read site, inside the sheet, and no number.** `about` and `industry`
are read only by `renderAbout`; `financials` is also read by `buildPeerRow`, `eq4` by
`renderReporting` (a first-paint strip), and `raw`/`pct`/`inp`/`summary` by the compare drawer,
the movers strip and the calculation traces. Those are the next slices and each needs its own
measurement - the mechanism is now there for them.

**Result: first paint 1.547 -> 1.240 MB gzipped, -307 KB, -19.8%**, with 0.222 MB served on
demand and `dashboard_context.js` byte-identical. No number, score, rank or sentence moved: the
prose is display-only by the 2026-08-26 decision and nothing scores it.

**Guarded in the commit that created it**, which is the 2026-10-16 lesson (the context payload
was published unguarded for eight days because adding a file meant remembering two PowerShell
scripts): both runners' size/header/`node --check` specs, `$DataArtifacts`,
`check_published_claims.py`'s `PUBLISHED_ARTIFACTS`, `rehearse_publish.PUBLISHED`,
`rebuild_page.PAYLOADS` (which now checks the page asks for the committed file's own hash) and
`run_screener`'s publish copy. One new tripwire generalises the next time:
`tests/test_rehearse_publish.py` derives the rehearsal's install list from `$DataArtifacts`, so a
payload file the rehearsal does not install - and would therefore rehearse *as committed* - fails
the suite. `tests/test_detail_payload_split.py`, 21 tests.

**Measured rather than assumed, and it corrects the obvious claim:** "a reader who never opens a
stock never pays for it" is **false**. The idle pre-warm lays the top stock's sheet out on an
untouched page, so it pulls the file - after both payloads. The measured request order is
`dashboard_data.js`, `dashboard_context.js`, `dashboard_detail.js`, which is what the tests
assert (an order, true on any connection, rather than a timing). First paint is what the split
protects; the pre-warm is there so the first open is instant, and that now includes the text.
**Six mutations a reader could plausibly ship, 7 of 7 caught**
(`research/measurements/2026-11-08-detail-split-mutations.py`): the split copying instead of
moving, every stock carried including empty ones, the file loaded from the start-up block, the
once-only guard lost, the waiting state back to an empty block, the loader not merging into
`stock_detail`, and the code runner not naming the file.

**`financials` SHIPPED 2026-11-08 (13:00 session): 1.223 -> 1.161 MB gzipped, -62 KB / -5.1%.**
With the morning's split and the peer-row unification below, first paint fell **1.547 -> 1.161 MB,
-25.0%, in one day.** What that slice actually built is a **mechanism**, which is why it is the
one worth reading before taking the next: the shard could not carry a number until the loader
could redraw the panels that print one. It called `renderAbout` and nothing else, so a figure the
Company snapshot or the peer table reads would have sat in its waiting state until the reader
closed and reopened the sheet. It now redraws both, the reader's custom peer list surviving; the
snapshot says "Loading the financial figures…" and keeps "No financial figures were published…"
for the other state; and the peer table's three `financials`-fed cells show an **ellipsis** rather
than the em-dash that in a column of figures means "this run published none". So the membership
rule is restated, not broken:

> A field may move when **every surface that reads it is the open sheet**, and **every panel that
> prints it can say honestly that it is waiting.**

Two smaller things the first dict-valued field forced, both of which the next one inherits:
emptiness is `generate_dashboard._has_content`, not `str(v or "").strip()` (truthy for *every*
dict, including one whose every value is None - ~500 entries of nothing); and it is judged **per
key**, so a stock with a description and no figures carries the description alone.

**And the cost that is not in the generator:** three test helpers had to start reading the union
of the two payload files. `tests/examples.py` is the one that mattered - its full-sheet premise
reads `financials` and it picks the stock four browser modules in the 02:00 publish gate open, so
left alone the premise would have gone false for every stock at once and discarded a night's data
(settled row "data->red"). Budget that audit into the next slice: **grep for the field in
`tests/` before moving it**, not after.

**What phase 4 still needs from this bullet, in order:** `inp`, `raw`, `pct` and `summary`
(42.6% of what is left) behind the calculation traces - each needs its own read-site audit,
because the movers strip, the compare drawer and the traces are not the sheet and are live at
first paint - and only then **bucketing**: one file for the whole universe is right at 500 stocks
and wrong at 5,000, so the parts become ~32-stock buckets keyed by a function of the ticker (**corrected
2026-11-28, 13:00: measured, a ticker hash scatters every peer set across five buckets; the key is
the sector cut into market-cap runs, published per stock - see that day's Progress entry**), which
is a localized change once every read site goes through the loader. Until then the shard is
"off first paint", not yet "flat in the universe".

**`self_metrics` is gone rather than sharded (2026-11-08, 13:00 session), and that corrects the
step this bullet named.** It was listed above as the other half of the next slice. It did not
need to move, because it held nothing of its own: the peer table's nine columns were built
**two ways** - the open stock's row from `self_metrics`, every peer's row from `buildPeerRow` in
JS over `raw` + `financials` - and every stock is on both sides of that split, being the subject
of its own sheet and a peer in its sector-mates'. Measured first
(`research/measurements/2026-11-08-peer-row-two-paths.py`): **0 of 4,491 cells disagreed** on the
2026-11-06 payload, so nothing a reader sees moved, and the two expressions for P/E were
genuinely different code (`round(1/ey, 1)` on an unrounded yield in Python against
`Math.round(10/ey)/10` on the published 4dp one in JS). So the subject's row goes through
`buildPeerRow` too and the block is not published: **first paint 1.240 -> 1.223 MB gzipped,
-17 KB**, with no fetch, no waiting state and nothing new on demand - the cheapest slice in this
bullet, and the only one that makes the page simpler rather than more conditional.
`tests/test_peer_row_one_path.py`; the check that would have caught the duplication reads one
company's row from its own sheet and from another stock's and requires the cells to be identical.

**Progress, 2026-11-07 (13:00 session): the per-band gates bullet - the health gate shipped, the
auto-disable's trigger deliberately not moved.**
`check_run_health.MIN_TARGET_COVERAGE` (0.50) is now applied **inside each size band** as well as
to the universe (`check_target_coverage_by_band`), with the band read from the run's own
`01_raw_metrics.parquet` so the payload stays byte-identical and a run that carries no band column
produces a **note**, never a failure. It is strictly stronger than the universe-wide check it sits
beside and never weaker - the universe rate is a weighted mean of the band rates, so a
universe-wide failure implies some band below the same floor - and measured on the published run
(`research/measurements/2026-11-07-target-coverage-by-band.py`): the **thinnest market-cap decile
of today's S&P 500 is 98.0% covered, 1.96x the floor**, so the gate cannot fire on this universe
however it is banded; and with the 40 smallest stocks stripped of their targets and made their own
band the universe-wide check passes at **91.6%** while the per-band check fails, so the band path
is not decoration. `tests/test_per_band_gates.py` (64 tests).

**`MIN_PRICE_COVERAGE` and `MIN_CATEGORY_COVERAGE` stay universe-wide, and the reason is not
caution.** Analyst coverage is the one input here whose *availability* is a function of company
size (Bhushan 1989; Hong, Lim & Stein 2000). A price and a price history are served for every
listed stock, so both of those guard a **feed failure**, which appears across the whole universe
or not at all; banding them would only add ways to fail.

**`CATEGORY_AUTO_DISABLE_PCT` (30) is measured per band and still triggered universe-wide, on
purpose.** For the health gate "per band" is engineering - the action is to discard the run. For
the auto-disable the action is **to change the weights**, and there are three incompatible
per-band rules: **(a)** keep the universe mean deciding, one weighting for everyone; **(b)** any
band below the floor disables the category for the whole run - throwing a category away for 500
well-covered large companies because 600 small ones lack it; **(c)** disable per band - which
gives the bands different weight vectors, so a composite means something different in each, on top
of percentiles that are already within band. Which is right depends on how far Revisions and
Investment coverage actually falls, which is **phase 2's** measurement and does not exist yet. So
`run_screener.weighted_coverage_pct_by_band` records the per-band figures now (`stats`,
printed from the band a second one exists) and **choosing between (a), (b) and (c) is a
methodology change with its own `METHODOLOGY_CHANGELOG.md` entry**, never a side effect of
phase 2 or 3. `tests/test_per_band_gates.py` fails if the trigger becomes per-band without it.

**Measured against the mutation standard, because a test module written the same day as its
feature is the easiest place for a check to read as coverage and not be one
(`plan/claims-mutation-audit.md`, nine passes):** six mutations a reader could plausibly ship -
the per-band check as a no-op, the floor becoming exclusive, every run taking the one-band door,
blank bands kept as bands, `df` for `g` in the per-band figure (one character), and the
auto-disable gaining a `by_band=` argument - **6 of 6 caught**
(`research/measurements/2026-11-07-per-band-gate-mutations.py`). And the number that says what
the module is worth: with it deselected, the whole suite reports **4,130 passed, 1 skipped**
against the feature being a complete no-op. Nothing else in the project can see it.
**Verified past the suite:** the published run copied to a temp directory with two real bands
written into its own `01_raw_metrics.parquet` (bottom 40 by market cap against the other 462),
through `check_run_health.py --run-dir`: both bands judged, and **457/459 + 40/40 = 497/499**
reconciles with the universe-wide line, so no stock is lost between the two checks.

**A phase-3 obligation this creates**, beside the three claims the 06:00 session recorded:
`SCREENER_OVERVIEW.md`'s fetch-reliability paragraph says the gate "refuses a run with ... 
analyst-target coverage below 50%". True today, and exactly true, because the band is the
universe. The session that publishes a second band says *per band* there, in the same commit.

**Not done, and why:** `universe_history.MIN/MAX_PLAUSIBLE_MEMBERS` per index. The bound is
already a property of a `Universe` (`CURRENT.min_members`/`max_members`, 2026-11-03); what is
missing is an S&P 400 and an S&P 600 `Universe` to carry one, and those arrive with phase 2's
constituent-list source. Making `validate_membership` take a `universe=` argument before there is
a second universe to pass would also edit `universe_history.py`, which is in
`v2_experiments.RESULT_PATHS` - a 32-row, ~25-minute research-engine rerun for a parameter with
one legal value. Do it in the commit that defines those two universes, and pay the rerun once.

**Progress, 2026-11-07 (06:00 weekend session): the `size_band` bullet, shipped.**
`universe.Universe` carries a `size_band` and `universe.assign_size_bands()` sets the column;
`run_screener` calls it once the universe is settled, so every artifact from `01_raw_metrics`
onward carries it. `factor_engine.compute_sector_percentiles` groups by `(Sector, size_band)`
with the **band**-wide fallback below `SECTOR_MIN_PEERS` (unchanged at 10), and `Composite_Pct`
is ranked within band. One universe, so one band, so nothing published moved - **measured, not
argued**: `tests/test_size_bands.py` (13 tests) compares the production function with a
transcription of the sector-only code it replaced, on the published run - **0 of 23,092
percentile values differ** - and a half-and-half cap split moves **20,140** of them, so the
identity cannot pass vacuously. (Phase 0's script reported 20,151 for the same split on the
2026-11-03 run; the figure is a property of that morning's data, not a constant.) The composite
percentile gets the same pair: unchanged with one band, **492 of 499** moved by the split.
Verified beyond the suite:
a five-ticker live run through `run_screener.py` (the band reaches all three artifacts, calc
trace reproduces, overview byte-identical) and `scripts/rehearse_publish.py` (all four published
files unchanged byte for byte).
`universe.py` joined `v2_experiments.RESULT_PATHS` the same session - it now decides what each
stock is ranked against, so an edit there moves every engine number - and the 32 ledger rows were
rerun: **no statistic moved**, only the run count and the code hash.
**Still not started:** the `config.yaml` block, the per-band gates, and the `stock_detail` shard.
**A phase-3 obligation this created:** three registered claims still say a thin sector falls back
"across the universe" (`drilldown.peer_rank`, `overview.percentile_rule`, `overview.glossary`).
They are true today because the band *is* the universe; the session that publishes a second band
must reword all three in the same commit.

**Progress, 2026-11-03 night (owner-run): the first slice of the first bullet.** `universe.py` defines
the S&P 500 (`members 495-515`, `ranked >= 490`) and `check_run_health.MIN_SCORED`,
`rehearse_publish.MIN_UNIVERSE`, `universe_history.MIN/MAX_PLAUSIBLE_MEMBERS` and two tests' floors
read it; `check_run_health`'s output on the latest run is byte-identical before and after, and the
research engine's 32 rows were rerun because `universe_history.py` is hashed. **Left literal on
purpose** and named in `tests/test_universe_definition.py`: `data-run.ps1`'s `$universe = 500` (the
data loop's own script, not edited hours before a run) and the page's `|| 500` fallback. Not started:
the `config.yaml` block (the definition lives in Python until a second universe needs a switch),
`size_band`, the per-band gates and the `stock_detail` shard.

- A `universe:` block in `config.yaml` naming the source and the plausible size band; every
  constant listed above derived from it. Tests that hard-code 490 read the same value.
- **`min_market_cap: 0` for every S&P index band** (decision 3's resolution above), so index rules
  govern membership. One rule, no special case for the 500.
- **A `size_band` column** set at fetch time: the S&P parent index (500 / 400 / 600) in phases
  2-3; NYSE breakpoints in phase 4 (above the 80th percentile, 50th-80th, 20th-50th - JKP's mega /
  large / small). `compute_sector_percentiles` groups by `(Sector, size_band)`; the sub-ten-peer
  fallback becomes band-wide; `Composite_Pct` is computed within band. `SECTOR_MIN_PEERS` stays
  at 10 - only its scope changes.
- **Per-band, not universe-wide:** `check_run_health.MIN_TARGET_COVERAGE` (0.50) and
  `run_screener.CATEGORY_AUTO_DISABLE_PCT` (30), because a universe-wide average hides a thin
  bottom band. `universe_history.MIN/MAX_PLAUSIBLE_MEMBERS` become per index (~400 and ~600 with
  the same tolerance). `MIN_CATEGORY_COVERAGE` (0.90) stays universe-wide: it guards a feed
  failure, not a band. **(The health gate shipped 2026-11-07; the auto-disable's *trigger* is a
  methodology decision for phase 2, with its three options written down in the progress note
  above - the per-band figures are measured and recorded now. The membership bounds wait for
  phase 2's S&P 400/600 `Universe` objects, so one research-engine rerun pays for both.)**
- **The input gates are re-derived per universe from that universe's own replay, never copied** -
  `RANK_MIN_SPEARMAN` (0.90), `RANK_MAX_NEW_IN_TOP` (8) and the top-25/40 rules were set by
  replaying S&P 500 pages (`research/measurements/2026-10-22-input-gates-replay.py`). For phase 4
  the replay must include a **July**, where the annual floor reset churns the bottom edge.
- `stock_detail` sharded out of `dashboard_data.js` and loaded per stock (the Factor Lab's
  `LAZY_KEYS` pattern), so first paint does not grow with the universe. Keep the bot's fields
  (`stock_detail[t].price`) where the contract says they are, or move them with the bot's tests.
- Fetch cost per ticker measured from `PHASE TIMING`, with the projection written down.

**Exit test:** the four gates, `rehearse_publish.py`, and an unchanged S&P 500 payload.

### Phase 2 - A shadow run of the S&P 400 + 600 (scored, not published)

**WAITS FOR THE OWNER (2026-12-01):** *"i plan to widen the universe in a few months i think. once i am
fully happy with how this is going."* Do not start this phase, or any after it, until he says so
(`OWNER_FOCUS.md`, the 2026-12-01 and 2026-10-28 items). Phase 1 may continue behind the back-test fix.


- Universe source: the free S&P 400/600 constituent lists (same pattern as
  `factor_engine.get_sp500_tickers`, with a committed fallback file).
- Run at a time that cannot collide with the 02:00 loop or the repo lock (or a weekend), into its
  own run directory; nothing staged, nothing pushed.
- Measure and write down: fetch time and failures, per-metric coverage (expect analyst inputs to
  fall), `sec_crosscheck` agreement, how `check_run_health.py` judges it, and how far the
  mid/small-cap ranks move day to day (the Spearman continuity the bot gates use).
- **Added by the phase-0 decision**, per band: the analyst-count distribution; the share of stocks
  whose Revisions score would rest on `short_interest_ratio` alone; how often
  `forward_eps_growth` takes the `fy2_over_trailing` fallback; how many S&P 600 members sit below
  the NYSE 20th percentile (members are not removed when they shrink); the share below $700M float
  (the reporting-lag note's premise); per-band `sec_crosscheck` counts.
- **The three marginal percentile cells**, which are sector-ranked today only because availability
  is high: `accruals` in S&P 400 Utilities (15 members, needs 67% availability), S&P 400 Consumer
  Staples (14, needs 71%) and S&P 600 Utilities (14, needs 71%). Report whether they held.

**Exit test:** two weeks of shadow runs with the numbers in a research note, and the health gate
either passing them or a written reason it should judge them differently.

### Phase 3 - Publish the S&P 1500 beside the S&P 500

- A universe selector on the page ("S&P 500" default, "S&P 1500"), each with its own ranks and
  its own claims; the methodology page says plainly which evidence was gathered on which universe.
- Its own evidence series from its first published day.
- Methodology changes, if phase 0 called for any (a floor, size-band percentiles), each with a
  changelog entry, one at a time.

**Exit test:** the four gates, the data loop's claims gate covering both universes, and the S&P
500 payload and `signals.json` unchanged.

### Phase 4 - All NYSE and NASDAQ common stocks above the floor

- Universe source: the NASDAQ Trader symbol directory (`nasdaqlisted.txt`, `otherlisted.txt`,
  free, with ETF and test-issue flags) or SEC's `company_tickers_exchange.json`; exclude ETFs,
  funds, preferreds, warrants, units, SPACs and ADRs unless phase 0 argued otherwise; apply the
  pre-registered floor (decision 2 above: **$1,224.13M** for July 2026 - June 2027, re-read from
  the June file each year and held twelve months).
- **Before the first July rebalance**, re-derive the input gates from a replay that spans a July.
  The floor moved +112.1%, -34.4% and +40.7% in three of the last six years, so the annual reset
  churns the bottom of the universe and an average-month continuity threshold will read it as a
  broken run.
- The fetch will need its own time budget and probably its own scheduled task; the throttling
  record (`research/2026-10-26-data-run-timing.md`) says a second full fetch within hours is what
  got throttled, so schedule it far from 02:00.

**Exit test:** set when phase 3 has run for some weeks; not before.

## Not in scope here

- Changing the bot's universe.
- Any weight change justified by a backtest (CLAUDE.md rule 5 binds until 2027-02-11), and no
  point-in-time history is available yet for the S&P 400/600, so the research engine stays on the
  S&P 500.
