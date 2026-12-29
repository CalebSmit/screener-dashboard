"""Five fiscal years of return on equity from the SEC's own 10-K figures, for earnings variability.

WHY THIS EXISTS - 2026-10-09, ``research/2026-10-09-operating-leverage.md`` section 6. Both
published practitioner definitions of quality measure *durability* as how variable earnings have
been: MSCI's Quality Indexes use the five-year standard deviation of EPS growth, and AQR's
Quality Minus Junk uses the standard deviation of ROE (60 quarters, or **five fiscal years of
annual ROE** when quarterly data is unavailable - Asness, Frazzini & Pedersen 2019, *Review of
Accounting Studies* 24, p. 74). Yahoo's statements carry four annual years, so no faithful
version could be computed. The SEC carries a decade.

**Source.** Each company's ``companyfacts`` (one request per company, cached weekly in
``data/sec/pit/facts.parquet`` - the same cache the backtest's point-in-time layer reads). For
each of its last five fiscal years: net income for the year from its 10-K, and shareholders'
equity at that same fiscal-year end. (The XBRL *frames* API was used first, for one morning; it
mis-scaled a Con Edison figure by 1,000x and paired fiscal-year income with calendar-year-end
equity - see ``refresh_companyfacts``.)

**Metric.** ``earnings_variability`` = sample standard deviation of the five ROEs, **all five
required and consecutive** (AQR's rule); missing when equity is zero or negative in any of them.
Lower = steadier.

**A candidate (weight 0).** Computed, published and shown with its five years; it moves no score
(``research/2026-10-09-earnings-variability-candidate.md`` explains why it stays unweighted).

Needs the SEC contact identity (``insider_activity.user_agent``); without one it returns nothing
and the metric is missing for every stock, which the scorer skips.
"""
from __future__ import annotations

import json
import statistics
import time
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent

EQ_CONCEPTS = ("StockholdersEquity",
               "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest")
YEARS = 5


def last_complete_year(today: date) -> int:  # used by the measurement scripts
    """The latest calendar year whose annual reports are all in (10-Ks land by ~March)."""
    return today.year - 1 if today.month >= 4 else today.year - 2


def years_for(today: date, n: int = YEARS) -> list[int]:
    y = last_complete_year(today)
    return list(range(y - n + 1, y + 1))


FACTS_PATH = ROOT / "data" / "sec" / "pit" / "facts.parquet"
FACTS_MAX_AGE_DAYS = 7
# Concepts kept from each company's companyfacts: everything the point-in-time layer
# (pit_fundamentals.INPUTS) reads, so one weekly download serves both.
FACT_CONCEPTS = (
    "Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax",
    "RevenueFromContractWithCustomerIncludingAssessedTax", "SalesRevenueNet", "SalesRevenueGoodsNet",
    "RevenuesNetOfInterestExpense", "GrossProfit", "CostOfRevenue", "CostOfGoodsAndServicesSold",
    "CostOfGoodsSold", "OperatingIncomeLoss", "NetIncomeLoss", "ProfitLoss", "Assets",
    "StockholdersEquity", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
    "LongTermDebt", "LongTermDebtNoncurrent", "CashAndCashEquivalentsAtCarryingValue",
    "NetCashProvidedByUsedInOperatingActivities", "PaymentsToAcquirePropertyPlantAndEquipment",
    "DepreciationDepletionAndAmortization", "DepreciationAndAmortization", "AssetsCurrent",
    "LiabilitiesCurrent",
    # the utilities' total revenue, read by filed_revenue / pit_record since 2026-12-27
    "RegulatedAndUnregulatedOperatingRevenue",
    # capital expenditure as NVDA, AMZN and V tag it (valuation_history.py)
    "PaymentsToAcquireProductiveAssets",
    # a captive finance arm's purchases of assets to lease out (2026-10-14,
    # research/2026-10-14-capex-definition.md): GM's leased vehicles, and the equipment on
    # operating leases DE, CAT and PCAR buy. Cached so the open capex proposal can be decided
    # on filed figures; nothing reads them yet.
    "PaymentsToAcquireLeasesHeldForInvestment", "PaymentsToAcquireEquipmentOnLease",
    # the other end of the same cycle, added 2026-10-15 while reviewing that proposal: a lease
    # fleet is sold when the lease ends, and those proceeds are what makes the purchases a gross
    # figure rather than an investment. Only GM files them distinctly
    # (research/2026-10-14-capex-definition.md section 5).
    "ProceedsFromLeasesHeldForInvestment", "ProceedsFromSaleOfEquipmentOnLease",
    # The rest of what the engine's raw record carries (2026-10-15, pit_record.py): enough to
    # rebuild every statement field compute_metrics reads as it was filed by a past date -
    # tax, pretax income and interest (ROIC, coverage), dividends (sustainable growth), short-term
    # investments and current debt (net debt, enterprise value), and Beneish's receivables,
    # PP&E and SG&A. Backtest v2 only; nothing in a published run reads them.
    "IncomeTaxExpenseBenefit",
    "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
    "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments",
    "InterestExpense", "InterestExpenseNonoperating", "InterestExpenseDebt",
    "PaymentsOfDividends", "PaymentsOfDividendsCommonStock",
    "ShortTermInvestments", "MarketableSecuritiesCurrent", "AvailableForSaleSecuritiesDebtSecuritiesCurrent",
    "CashCashEquivalentsAndShortTermInvestments",
    "DebtCurrent", "LongTermDebtCurrent", "ShortTermBorrowings", "CommercialPaper",
    "LongTermDebtAndCapitalLeaseObligations", "LongTermDebtAndCapitalLeaseObligationsCurrent",
    "AccountsReceivableNetCurrent", "ReceivablesNetCurrent",
    "PropertyPlantAndEquipmentNet", "SellingGeneralAndAdministrativeExpense",
    # Yahoo's "Total Debt" counts lease liabilities (MGM's is 4.9x its borrowings alone), and
    # its cash falls back to the restricted-cash total some filers tag instead.
    "OperatingLeaseLiabilityNoncurrent", "OperatingLeaseLiabilityCurrent", "OperatingLeaseLiability",
    "FinanceLeaseLiabilityNoncurrent", "FinanceLeaseLiabilityCurrent",
    "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents",
    # The charges the source leaves out of its "Operating Income" (2026-10-15,
    # research/2026-10-15-earnings-definition.md): backtest v2 adds them back to the filed operating
    # income so its EBIT means what the live screener's does. And D&A where the combined tag is
    # missing. Nothing in a published run reads them.
    "RestructuringCharges", "GoodwillImpairmentLoss", "AssetImpairmentCharges",
    "ImpairmentOfIntangibleAssetsExcludingGoodwill", "ImpairmentOfIntangibleAssetsIndefinitelivedExcludingGoodwill",
    "ImpairmentOfLongLivedAssetsHeldForUse", "OtherAssetImpairmentCharges",
    "GoodwillAndIntangibleAssetImpairment", "RestructuringCostsAndAssetImpairmentCharges",
    "RestructuringSettlementAndImpairmentProvisions",
    "Depreciation", "AmortizationOfIntangibleAssets",
)
# Concepts reported in shares rather than dollars (valuation_history.py's market value).
SHARE_CONCEPTS = ("WeightedAverageNumberOfDilutedSharesOutstanding",
                  "WeightedAverageNumberOfShareOutstandingBasicAndDiluted",
                  "WeightedAverageNumberOfSharesOutstandingBasic")
# Shares outstanding at a date, for a point-in-time market value (pit_record.py, 2026-10-15): the
# balance-sheet count, and the cover page's count (a ``dei`` fact, as of a date near filing).
OUTSTANDING_CONCEPTS = ("CommonStockSharesOutstanding",)
DEI_SHARE_CONCEPTS = ("EntityCommonStockSharesOutstanding",)
# Per-share figures (unit USD/shares): diluted EPS, as Yahoo's trailing EPS is.
EPS_CONCEPTS = ("EarningsPerShareDiluted", "EarningsPerShareBasicAndDiluted")


PERIODIC_FORMS = ("10-K", "10-Q", "10-K/A", "10-Q/A")
# Two consecutive periodic filings of a large accelerated filer are at most ~142 days apart (a
# third-quarter 10-Q in mid-October, the 10-K 60 days after the year end). Past 150, one is missing.
FILING_GAP_DAYS = 150
FILING_GAP_LOOKBACK_DAYS = 550


def _fact_rows(j: dict, ticker: str, accessions=None) -> list[tuple]:
    """The cache's rows from one ``companyfacts`` record - every one, or only those filed under
    the given accession numbers."""
    gaap = (j.get("facts") or {}).get("us-gaap") or {}
    dei = (j.get("facts") or {}).get("dei") or {}
    wanted = ([(gaap, c, "USD") for c in FACT_CONCEPTS]
              + [(gaap, c, "shares") for c in SHARE_CONCEPTS + OUTSTANDING_CONCEPTS]
              + [(dei, c, "shares") for c in DEI_SHARE_CONCEPTS]
              + [(gaap, c, "USD/shares") for c in EPS_CONCEPTS])
    rows = []
    for ns, c, unit in wanted:
        for f in ((ns.get(c) or {}).get("units") or {}).get(unit, []):
            if f.get("form") in PERIODIC_FORMS and (accessions is None or f.get("accn") in accessions):
                rows.append((ticker, c, f.get("start"), f.get("end"), f.get("filed"), f.get("form"),
                             f.get("fp"), f.get("val")))
    return rows


def _accessions(j: dict) -> set:
    """Every accession number a ``companyfacts`` record carries a fact from."""
    return {f.get("accn") for concepts in (j.get("facts") or {}).values() for body in concepts.values()
            for facts in (body.get("units") or {}).values() for f in facts}


def filing_gap(filed: list, today: date) -> str | None:
    """The filing date after which a periodic filing looks missing from a company's record, or
    ``None``: the first of its recent filing dates followed by more than ``FILING_GAP_DAYS`` with
    nothing filed (to the next one, or to today). A company with no recent filing at all is not
    a gap this can follow - it may simply be newly listed."""
    days = sorted({date.fromisoformat(str(d)[:10]) for d in filed if d})
    days = [d for d in days if (today - d).days <= FILING_GAP_LOOKBACK_DAYS and d <= today]
    for a, b in zip(days, days[1:] + [today]):
        if (b - a).days > FILING_GAP_DAYS:
            return a.isoformat()
    return None


def filing_registrants(header: str) -> list[int]:
    """The CIK of every registrant on a filing, in the order filed, from its EDGAR header page
    (``<accession>-index-headers.html``: one FILER block each)."""
    import re
    out = []
    for block in re.split(r"&lt;FILER&gt;|<FILER>", header)[1:]:
        m = re.search(r"(?:&lt;CIK&gt;|<CIK>|CENTRAL INDEX KEY:)\s*(\d+)", block)
        if m:
            out.append(int(m.group(1)))
    return out


# A listed company whose ticker the SEC's ticker file now gives to a **new registrant** - a
# holding-company reorganisation, where the holding company becomes the successor issuer and every
# 10-K and 10-Q to date stays under the old registrant (2026-12-29,
# research/2026-12-29-a-ticker-moved-to-a-successor-registrant.md). Read with the listed registrant,
# never instead of it, and only for filings made before the listed registrant's own first periodic
# filing (``predecessor_rows``), so an entry retires itself once the successor files - and the old
# registrant, which stays on as a subsidiary, never contributes its own later reports.
# Each entry names its source; add one only from the SEC's own submissions records.
PREDECESSOR_REGISTRANTS = {
    # Sysco Holdings Corp (CIK 2134688; "New Slider Holdco, Inc." until 2026-07-20) holds the SYY
    # ticker in the SEC's ticker file from 2026-12; its submissions record has no 10-K or 10-Q. Sysco
    # Corp (CIK 96021) filed every one to date: 10-K FY to 2026-06-27 (filed 2026-08-21), 10-Q to
    # 2026-09-26 (filed 2026-11-04). research/measurements/2026-12-29-syy-cik-probe.py.
    "SYY": 96021,
    # ExxonMobil Holdings Corp (CIK 2115436) holds the XOM ticker; its own periodic filings begin with
    # the 10-Q to 2026-06-30 (filed 2026-08-03). Exxon Mobil Corp (CIK 34088) filed every report before
    # it: 10-K FY2025 (filed 2026-02-18), 10-Q to 2026-03-31 (filed 2026-05-04). The second case, which
    # met the reopening condition of research/2026-12-22-xom-revenue-under-its-former-registrant.md
    # section 4. `research/measurements/2026-12-29-syy-cik-probe.py 2115436 34088`.
    "XOM": 34088,
}


def predecessor_rows(pred_rows: list, own_rows: list) -> list:
    """The predecessor's rows filed before the listed registrant's first periodic filing - every
    one while it has none. Dates are ISO strings, as ``companyfacts`` gives them."""
    first_own = min((str(r[4])[:10] for r in own_rows if r[4]), default=None)
    return [r for r in pred_rows if r[4] and (first_own is None or str(r[4])[:10] < first_own)]


def _facts_filed_under_a_co_registrant(edgar, ticker: str, cik: int, since: str, own_accessions: set,
                                       co_records: dict) -> tuple[list, int]:
    """Rows for the periodic filings a company made after ``since`` whose facts the SEC's
    ``companyfacts`` holds under **another registrant on the same filing** - and how many filings.

    2026-11-18 (research/2026-11-18-combined-filings-under-a-co-registrant.md). From mid-May 2026
    the 10-Qs that 19 scored companies filed jointly with a subsidiary or an operating
    partnership - fourteen utilities and five REITs, 37 filings - are absent from the listed
    company's own record and present, whole, in exactly one co-registrant's (Sempra's June
    quarter under Southern California Gas, its September quarter under San Diego Gas &
    Electric). The cache had nothing newer than a first-quarter 10-Q for any of them. Four more
    companies had one quarter moved the same way (Dow, Con Edison, Edison International, United
    Rentals), which an age bar cannot see: 41 filings, 23 companies on the first refresh.

    The facts are the listed company's own. Measured rather than assumed: of the 7,326
    comparatives those 37 filings repeat from periods the parent's own record already covers,
    95.6% are equal to it, against 95.3% for the same companies' last *un-moved* filing (American
    Electric Power began rounding to millions in 2026 and is most of the difference in both); and
    the filing check's total-assets comparison went from 440 of 440 within 0.5% of the source to
    459 of 459. An accession is followed only where the listed company is the **first**
    registrant on it, which it was on all 41 - that convention, not this code, is what makes the
    record's facts the consolidated parent's.

    A filing with no co-registrant holding it stays missing and is named in the refresh's log
    line: Citigroup's three 10-Qs of 2026 are in no record and no frame, and one filing each of
    FirstEnergy, Cardinal Health and Clorox. ``sec_crosscheck.no_recent_filing`` counts the ones
    old enough to matter."""
    sub = edgar.get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json").json()
    recent = (sub.get("filings") or {}).get("recent") or {}
    missing = [a for a, form, filed in zip(recent.get("accessionNumber", []), recent.get("form", []),
                                           recent.get("filingDate", []))
               if form in PERIODIC_FORMS and filed > since and a not in own_accessions]
    rows, found = [], 0
    for accn in missing:
        head = edgar.get(f"https://www.sec.gov/Archives/edgar/data/{cik}/{accn.replace('-', '')}/"
                         f"{accn}-index-headers.html").text
        regs = filing_registrants(head)
        if not regs or regs[0] != cik:
            continue
        for co in regs[1:]:
            if co not in co_records:
                try:
                    co_records[co] = edgar.get(
                        f"https://data.sec.gov/api/xbrl/companyfacts/CIK{co:010d}.json").json()
                except Exception:  # noqa: BLE001 - a registrant with no record is an answer
                    co_records[co] = {}
            got = _fact_rows(co_records[co], ticker, {accn})
            if got:
                rows.extend(got)
                found += 1
                break
    return rows, found


def refresh_companyfacts(tickers: list[str], edgar=None, log=print, force: bool = False,
                         allow_write: bool = True, today: date | None = None):
    """Every 10-K / 10-Q fact for ``FACT_CONCEPTS``, one ``companyfacts`` request per company,
    cached in ``FACTS_PATH`` and refreshed at most weekly (~500 requests, ~3 minutes).

    Why not the frames API used first: on 2026-10-09 its NetIncomeLoss CY2024 frame gave Con
    Edison 1,820,000 where the 10-K says 1,820,000,000 - a mis-scaled fact the frame chose -
    and frames align a fiscal year to a calendar year, pairing a June-year-end company's income
    with its December equity. A company's own 10-K figures avoid both."""
    import pandas as pd
    # A subset run (``--tickers``) never rewrites the universe-wide cache: it would leave a
    # 32-company file stamped fresh for a week (review, 2026-10-09).
    if not allow_write or (not force and FACTS_PATH.exists()
                           and time.time() - FACTS_PATH.stat().st_mtime < FACTS_MAX_AGE_DAYS * 86400):
        return pd.read_parquet(FACTS_PATH) if FACTS_PATH.exists() else None
    from insider_activity import Edgar, ticker_map, user_agent
    if edgar is None:
        ua = user_agent()
        if not ua:
            log("  SEC companyfacts: no SEC identity configured - skipped")
            return pd.read_parquet(FACTS_PATH) if FACTS_PATH.exists() else None
        edgar = Edgar(ua)
    cmap = ticker_map(edgar)
    rows, failed = [], 0
    today = today or date.today()
    co_records: dict = {}                      # one request per co-registrant per refresh
    moved, still_gapped = {}, []
    followed, unexplained = {}, []
    for t in tickers:
        cik = cmap.get(str(t).upper())
        if cik is None:
            continue
        try:
            j = edgar.get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{int(cik):010d}.json").json()
        except Exception:  # noqa: BLE001 - one company failing must not lose the rest
            failed += 1
            continue
        own = _fact_rows(j, t)
        rows.extend(own)
        pred = PREDECESSOR_REGISTRANTS.get(str(t).upper())
        if pred is not None and int(pred) != int(cik):
            try:
                pj = edgar.get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{int(pred):010d}.json").json()
                got_pred = predecessor_rows(_fact_rows(pj, t), own)
            except Exception:  # noqa: BLE001 - the predecessor failing leaves the company as it was
                got_pred = []
            rows.extend(got_pred)
            if got_pred:
                followed[t] = len(got_pred)
        elif not own:
            unexplained.append(t)
        since = filing_gap([r[4] for r in own], today)
        if since is None:
            continue
        try:
            extra, n_filings = _facts_filed_under_a_co_registrant(edgar, t, int(cik), since,
                                                                 _accessions(j), co_records)
        except Exception:  # noqa: BLE001 - the follow-up failing leaves the company as it was
            extra, n_filings = [], 0
        rows.extend(extra)
        if extra:
            moved[t] = (n_filings, len(extra))
        if filing_gap([r[4] for r in own + extra], today) is not None:
            still_gapped.append(t)
    if moved:
        log(f"  SEC companyfacts: {len(moved)} companies' filings were under a co-registrant's record "
            f"({sum(v[0] for v in moved.values())} filings, {sum(v[1] for v in moved.values()):,} facts): "
            f"{' '.join(sorted(moved))}")
    if followed:
        log(f"  SEC companyfacts: {len(followed)} companies read with their predecessor registrant "
            f"({sum(followed.values()):,} facts filed before the listed registrant's first report): "
            f"{' '.join(sorted(followed))}")
    if unexplained:
        log(f"  SEC companyfacts: {len(unexplained)} companies have no 10-K or 10-Q under the registrant "
            f"the SEC's ticker file names (a new listing, or a successor registrant - see "
            f"PREDECESSOR_REGISTRANTS): {' '.join(sorted(unexplained))}")
    if still_gapped:
        log(f"  SEC companyfacts: {len(still_gapped)} companies still have a gap of over "
            f"{FILING_GAP_DAYS} days between periodic filings: {' '.join(sorted(still_gapped))}")
    got = len({r[0] for r in rows})
    asked = sum(1 for t in tickers if cmap.get(str(t).upper()) is not None)
    # A refresh that reached under 90% of the companies it asked for (a network outage, a rate
    # limit) must not replace a complete cache with a partial one for a week.
    if not rows or (FACTS_PATH.exists() and asked and got < 0.9 * asked):
        log(f"  SEC companyfacts: refresh reached {got} of {asked} companies - keeping the existing cache")
        return pd.read_parquet(FACTS_PATH) if FACTS_PATH.exists() else None
    df = pd.DataFrame(rows, columns=["ticker", "concept", "start", "end", "filed", "form", "fp", "val"])
    for col in ("start", "end", "filed"):
        df[col] = pd.to_datetime(df[col], errors="coerce")
    FACTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(FACTS_PATH)
    log(f"  SEC companyfacts: {len(df):,} facts for {df['ticker'].nunique()} companies ({failed} failed)")
    return df


NI_CONCEPTS = ("NetIncomeLoss", "ProfitLoss")


MAX_STALENESS_DAYS = 550    # latest fiscal year must end within ~18 months of today


def roe_history(tickers: list[str], today: date | None = None, facts=None, log=print,
                refresh: bool = True) -> dict:
    """``{ticker: [[fiscal_year_end, net_income, equity, roe_or_None], ...]}``, oldest first.

    The last ``YEARS`` fiscal years from the company's own 10-K figures: net income for each
    fiscal year (a 340-380 day duration; the latest version filed) and shareholders' equity at
    that same fiscal-year end - so income and equity always describe the same date."""
    import pandas as pd
    today = today or date.today()
    if facts is None:
        facts = refresh_companyfacts(tickers, log=log, allow_write=refresh)
    if facts is None or len(facts) == 0:
        return {}
    f = facts[facts["form"].str.startswith("10-K")].copy()
    f = f[f["end"] <= pd.Timestamp(today)]
    f["days"] = (f["end"] - f["start"]).dt.days
    out: dict = {}
    for t, g in f.groupby("ticker"):
        if t not in set(tickers):
            continue
        # Per fiscal year, the first concept that reports it: filers move between
        # NetIncomeLoss and ProfitLoss over the years, so one tag per company loses years.
        yearly = g[g["concept"].isin(NI_CONCEPTS) & g["days"].between(340, 380)].copy()
        if yearly.empty:
            continue
        yearly["rank"] = yearly["concept"].map({c: i for i, c in enumerate(NI_CONCEPTS)})
        ni = (yearly.sort_values(["end", "rank", "filed"], ascending=[True, True, False])
                    .drop_duplicates("end", keep="first").sort_values("end"))
        eq_all = g[g["concept"].isin(EQ_CONCEPTS) & g["start"].isna()]
        rows = []
        for _, r in ni.tail(YEARS).iterrows():
            e = eq_all[eq_all["end"] == r["end"]]
            e_val = None
            for c in EQ_CONCEPTS:
                ec = e[e["concept"] == c]
                if len(ec):
                    e_val = float(ec.sort_values("filed").iloc[-1]["val"])
                    break
            nv = float(r["val"])
            rows.append([r["end"].date().isoformat(), nv, e_val,
                         (nv / e_val) if (e_val is not None and e_val > 0) else None])
        # The five years must be the RECENT five: BKNG stopped tagging net income after FY2015,
        # and its 2011-2015 table was being published as current (review, 2026-10-09).
        if rows and (pd.Timestamp(today) - pd.Timestamp(rows[-1][0])).days > MAX_STALENESS_DAYS:
            rows = rows[-1:]
        # five consecutive fiscal years, no gaps (a missing year would stretch the window)
        if len(rows) == YEARS:
            ends = [pd.Timestamp(x[0]) for x in rows]
            if any((b - a).days > 400 for a, b in zip(ends, ends[1:])):
                rows = rows[-1:]  # not five consecutive years: earnings_variability() will refuse
        out[t] = rows
    return out


def earnings_variability(rows: list) -> float | None:
    """Sample standard deviation of the annual ROEs; all ``YEARS`` must be present."""
    vals = [r[3] for r in rows if r[3] is not None]
    if len(rows) < YEARS or len(vals) < YEARS:
        return None
    return float(statistics.stdev(vals))
