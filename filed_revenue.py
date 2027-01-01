"""Revenue as the companies filed it with the SEC - the reader for the revenue outage (step 1 of 3).

Since the 02:00 run of 2026-12-08 Yahoo's statements carry no "Total Revenue" line, so four weighted
metrics are empty for every stock and the health check refuses the run.
``research/2026-12-08-revenue-from-the-filings.md`` measured reading revenue from each company's own
10-K and 10-Q filings instead, and it was ACCEPTED on 2026-12-09 (section 9.5) with three conditions.
This module is the reader that condition 3 asks for: it lives in production beside
``sec_fundamentals`` and **imports neither ``pit_record`` nor ``backtest_v2``** (nothing in the
backtests may be imported by production, ``CLAUDE.md`` priority 3). It reads the same cache,
``data/sec/pit/facts.parquet``, by the same rule the measurement used - which
``tests/test_filed_revenue.py`` holds it to, field by field, against ``pit_record.statement_fields``.

**Not wired into scoring yet.** Step 2 (the switch: every stock's revenue from here when more than
half the universe has none from Yahoo) and step 3 (the page names the source) ship together, with a
``METHODOLOGY_CHANGELOG.md`` entry. Until then nothing imports this module.

The rule, as measured:

* A filing is visible on ``as_of`` if it was filed on or before it. Of several versions of one
  (concept, start, end), the latest 10-K wins over any 10-Q for a fiscal-year period, else the
  latest filed (an amendment after its original on the same day).
* Revenue is the **largest** of the ``REVENUE`` us-gaap tags (seven since 2026-12-27) for a period (several tags can describe one
  period at different scopes); where no single tag covers a period, the tags are read as one series.
* The trailing twelve months are a fiscal year where one ends at the latest quarter, else the
  year-to-date plus the prior fiscal year less the prior year-to-date. A quarter is a three-month
  fact, else a year-to-date less the year-to-date one quarter earlier.
* The latest quarter is the latest period end of 80-380 days among net income, revenue and
  operating cash flow; the latest fiscal year the latest of 340-380 days among net income and revenue
  **that a 10-K reported** (since 2026-12-27: a 10-Q's trailing-twelve-month column is not a fiscal year).

And the guard (condition 2, ``research/measurements/2026-12-09-filed-revenue-fragment-guard-fiscal-
year.py``, passed its pre-written criterion; **not to be re-tuned**): revenue is the top line, so a
filed fiscal-year revenue smaller than the same fiscal year's gross profit, operating income or net
income is a fragment of the company's revenue, not its revenue. A stock that fails it has all its
revenue fields left empty, never partly filled.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
FACTS_PATH = ROOT / "data" / "sec" / "pit" / "facts.parquet"

FORMS = ("10-K", "10-Q", "10-K/A", "10-Q/A")
TOL = pd.Timedelta(days=10)          # period ends drift by days (52/53-week years)
YEAR = pd.Timedelta(days=365)

# The utilities' total (taxonomy: "the total amount of operating revenues"), admitted 2026-12-27 by
# rule R1-R3 of research/2026-12-26-which-concepts-are-revenue.md section 3 - not for named stocks.
REVENUE = ("Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax",
           "RevenueFromContractWithCustomerIncludingAssessedTax", "SalesRevenueNet",
           "SalesRevenueGoodsNet", "RevenuesNetOfInterestExpense",
           "RegulatedAndUnregulatedOperatingRevenue")
NET_INCOME = ("NetIncomeLoss", "ProfitLoss")
OCF = ("NetCashProvidedByUsedInOperatingActivities",)
CONCEPTS = {"revenue": REVENUE, "net_income": NET_INCOME, "ocf": OCF}

# The nine fields the fetch fills from Yahoo's revenue rows, and Beneish's two, which are the
# fiscal-year figures under their own names.
FIELDS = ("totalRevenue", "totalRevenue_prior", "_rev_q0", "_rev_q4", "_rev_q0_date", "_rev_q4_date",
          "totalRevenue_3yr_ago", "totalRevenue_annual", "totalRevenue_annual_prior")
BENEISH = {"_beneish_revenue": "totalRevenue_annual", "_beneish_revenue_p": "totalRevenue_annual_prior"}

# The guard's referee lines - the run's own fiscal-year lines from Yahoo, which the outage left
# served. Fixed by the measurement that passed; do not add trailing-twelve-month lines (they
# compare two different years, which is how the first guard failed: note section 9.2).
GUARD_NOW = ("_gp_a0", "ebit_annual", "_ni_a0")
GUARD_PRIOR = ("_gp_a1", "ebit_prior", "_ni_a1")


class _Company:
    """One company's facts as they stood on ``as_of`` (revenue, net income, cash flow only)."""

    def __init__(self, facts: pd.DataFrame, as_of):
        self.as_of = pd.Timestamp(as_of)
        wanted = set(REVENUE) | set(NET_INCOME) | set(OCF)
        f = facts[facts["concept"].isin(wanted)]
        f = f[f["form"].isin(FORMS) & (pd.to_datetime(f["filed"]) <= self.as_of)].copy()
        for c in ("start", "end", "filed"):
            f[c] = pd.to_datetime(f[c], errors="coerce")
        f = f.dropna(subset=["end", "val"])
        f["days"] = (f["end"] - f["start"]).dt.days
        f["_annual_report"] = (f["days"].between(340, 380) & f["form"].str.startswith("10-K")).astype(int)
        f["_amendment"] = f["form"].str.endswith("/A").astype(int)
        f = f.sort_values(["_annual_report", "filed", "_amendment"], kind="mergesort")
        f = f.drop_duplicates(["concept", "start", "end"], keep="last").sort_values("filed", kind="mergesort")
        self._by = {c: g for c, g in f.groupby("concept")}
        self._fam: dict = {}

    def _rows(self, concept: str):
        if not concept.startswith("@"):
            return self._by.get(concept)
        if concept not in self._fam:
            key = concept[1:]
            parts = [self._by[c].assign(_p=i) for i, c in enumerate(CONCEPTS[key]) if c in self._by]
            g = None
            if parts:
                g = pd.concat(parts)
                if key == "revenue":
                    g = g.assign(_a=g["val"].abs()).sort_values("_a")
                else:
                    g = g.sort_values("_p", ascending=False)
                g = g.drop_duplicates(["start", "end"], keep="last")
            self._fam[concept] = g
        return self._fam[concept]

    @staticmethod
    def _one(rows, end=None):
        if rows is None or rows.empty:
            return None
        near = -(rows["end"] - end).abs() if end is not None else pd.Series(pd.Timedelta(0), index=rows.index)
        r = rows.assign(_near=near).sort_values(["filed", "_near", "end", "val"], kind="mergesort")
        return float(r.iloc[-1]["val"])

    def _duration(self, concept, end, lo, hi, start=None):
        g = self._rows(concept)
        if g is None:
            return None
        r = g[g["days"].between(lo, hi) & ((g["end"] - end).abs() <= TOL)]
        if start is not None:
            r = r[(r["start"] - start).abs() <= TOL]
        return r

    def _ttm1(self, concept, end):
        fy = self._duration(concept, end, 340, 380)
        if fy is None:
            return None
        if not fy.empty:
            return self._one(fy, end)
        ytd = self._duration(concept, end, 80, 339)
        if ytd.empty:
            return None
        ytd = ytd[ytd["days"] == ytd["days"].max()]
        start = ytd["start"].iloc[0]
        prior_fy = self._duration(concept, start - pd.Timedelta(days=1), 340, 380)
        prior_ytd = self._duration(concept, end - YEAR, 80, 339, start=start - YEAR)
        if prior_fy.empty or prior_ytd.empty:
            return None
        return self._one(ytd) + self._one(prior_fy) - self._one(prior_ytd)

    def _quarter1(self, concept, end):
        q = self._duration(concept, end, 80, 100)
        if q is None:
            return None
        if not q.empty:
            return self._one(q, end)
        ytd = self._duration(concept, end, 160, 380)
        if ytd.empty:
            return None
        for _, r in ytd.sort_values("days", ascending=False).iterrows():
            prev = self._duration(concept, end - pd.Timedelta(days=91), 70, 300, start=r["start"])
            if not prev.empty:
                return float(r["val"]) - self._one(prev)
        return None

    def _fy1(self, concept, end):
        return self._one(self._duration(concept, end, 340, 380), end)

    def _revenue(self, fn, end) -> float:
        """The largest of the revenue tags that has the period; else the tags as one series."""
        got = [v for c in REVENUE if (v := fn(c, end)) is not None and np.isfinite(v)]
        if got:
            return max(got, key=abs)
        v = fn("@revenue", end)
        return v if v is not None and np.isfinite(v) else np.nan

    def latest_end(self, keys, lo, hi, annual_report: bool = False):
        """``annual_report``: only ends a 10-K or 10-K/A reported count - a fiscal year, not a
        10-Q's trailing-twelve-month column (research/2026-12-27-the-latest-fiscal-year.md)."""
        ends = [g.loc[g["days"].between(lo, hi) & (g["form"].str.startswith("10-K") | (not annual_report)),
                      "end"].max()
                for k in keys for c in CONCEPTS[k] if (g := self._rows(c)) is not None]
        ends = [e for e in ends if pd.notna(e)]
        return max(ends) if ends else None

    def annual_end_near(self, keys, end):
        """The end of a fiscal year a 10-K reported within ``TOL`` of ``end``, or None."""
        for k in keys:
            for c in CONCEPTS[k]:
                g = self._rows(c)
                if g is None:
                    continue
                hit = g.loc[g["days"].between(340, 380) & g["form"].str.startswith("10-K")
                            & ((g["end"] - end).abs() <= TOL), "end"]
                if not hit.empty:
                    return hit.max()
        return None


def annual_year(F: "_Company", annual_end=None):
    """``(fy0, latest)``: the filed fiscal year the run reads, and the latest one a 10-K reported.

    Without ``annual_end`` the two are the same. With it - the period end of the annual statement the
    run's other fiscal-year lines come from (the fetch's ``_stmt_date_annual``) - ``fy0`` is the
    filed year ending within ``TOL`` of it, or None when no 10-K reported that year: a filed revenue
    is never put beside another year's receivables, costs or profits
    (research/2026-12-30-filed-and-yahoo-fiscal-years.md; the decision is its section "Decided")."""
    latest = F.latest_end(("net_income", "revenue"), 340, 380, annual_report=True)
    if annual_end is None or latest is None:
        return latest, latest
    want = pd.Timestamp(annual_end)
    if abs(latest - want) <= TOL:
        return latest, latest
    return F.annual_end_near(("net_income", "revenue"), want), latest


def revenue_fields(facts: pd.DataFrame, as_of, annual_end=None) -> dict:
    """One company's nine revenue fields (and Beneish's two) as its filings stood on ``as_of``.

    ``facts`` is that company's rows of the facts cache. Empty dict when it had filed nothing
    usable; a field the filings cannot fill is absent or NaN, never a guess. ``annual_end``: the
    fiscal year the run's other annual lines are on (``annual_year``); the fiscal-year fields are
    that year's, and absent when no 10-K reported it. ``_fy_filed_latest`` / ``_fy_read`` record
    both years for the run's state (not revenue fields, so never written to a record)."""
    F = _Company(facts, as_of)
    q0 = F.latest_end(("net_income", "revenue", "ocf"), 80, 380)
    if q0 is None:
        return {}
    fy0, latest = annual_year(F, annual_end)
    q4 = q0 - YEAR
    r: dict = {"totalRevenue": F._revenue(F._ttm1, q0)}
    r["totalRevenue_prior"] = F._revenue(F._fy1, fy0 - YEAR) if fy0 is not None else np.nan
    rq0, rq4 = F._revenue(F._quarter1, q0), F._revenue(F._quarter1, q4)
    if np.isfinite(rq0) and np.isfinite(rq4) and rq4 > 0:
        r["_rev_q0"], r["_rev_q4"] = rq0, rq4
        r["_rev_q0_date"], r["_rev_q4_date"] = str(q0.date()), str(q4.date())
    if fy0 is not None:
        r["totalRevenue_annual"] = F._revenue(F._fy1, fy0)
        r["totalRevenue_annual_prior"] = F._revenue(F._fy1, fy0 - YEAR)
        r["totalRevenue_3yr_ago"] = F._revenue(F._fy1, fy0 - 3 * YEAR)
    for k, frm in BENEISH.items():
        if frm in r:
            r[k] = r[frm]
    r["_fy_filed_latest"] = str(latest.date()) if latest is not None else None
    r["_fy_read"] = str(fy0.date()) if fy0 is not None else None
    return r


def _num(v):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def _referee(rec: dict, lines) -> float | None:
    vals = [x for x in (_num(rec.get(k)) for k in lines) if x is not None and x > 0]
    return max(vals) if vals else None


def fragment_guard(rec: dict, filed: dict) -> list[str]:
    """Why a stock's filed revenue is not its revenue (empty list = it passes).

    ``rec`` is the run's own record (its fiscal-year profit lines); ``filed`` is ``revenue_fields``."""
    why = []
    for field, lines, label in (("totalRevenue_annual", GUARD_NOW, "latest fiscal year"),
                                ("totalRevenue_annual_prior", GUARD_PRIOR, "the year before")):
        f, ref = _num((filed or {}).get(field)), _referee(rec, lines)
        if f is not None and ref is not None and f < ref:
            why.append(f"{label}: filed revenue {f:,.0f} is below a profit line of {ref:,.0f}")
    return why


def switch_state(records) -> dict:
    """Condition 1: filed revenue is read for **every** stock when Yahoo serves no Total Revenue for
    more than half the universe (the health check's own "most of the universe" line,
    ``history.universe_wide_changes``), and for none otherwise - so every percentile compares figures
    defined one way. Reads only the fetch's own records."""
    n = len(records)
    missing = sum(1 for r in records if _num(r.get("totalRevenue")) is None
                  and _num(r.get("totalRevenue_annual")) is None)
    return {"active": n > 0 and missing > n / 2, "yahoo_missing": missing, "universe": n}


def apply_filed(records, filed: dict) -> tuple[list[dict], dict]:
    """Every record with its revenue fields replaced by the filings' (``filed``: ``revenue_for``).

    A stock the guard fails, or with no filings in the cache, has every revenue field emptied - never
    left with Yahoo's (there is none in the case this exists for) and never partly filled. Returns
    the new records and ``{"guarded": {ticker: reasons}, "no_filing": [tickers]}``."""
    out, guarded, none = [], {}, []
    for rec in records:
        t = rec.get("Ticker")
        src = filed.get(t) or {}
        if not src:
            none.append(t)
        why = fragment_guard(rec, src) if src else []
        if why:
            guarded[t] = why
            src = {}
        r = dict(rec)
        for k in FIELDS + tuple(BENEISH):
            v = src.get(k)
            r[k] = v if v is not None else (None if k.endswith("_date") else np.nan)
        out.append(r)
    return out, {"guarded": dict(sorted(guarded.items())), "no_filing": sorted(none)}


def load_facts(path: Path = FACTS_PATH) -> pd.DataFrame | None:
    return pd.read_parquet(path) if Path(path).exists() else None


# The suffix folded into the run's methodology version (``kpis.methodology_version``) while the
# switch is on, so the bot's continuity gate and the health check can tell a ranking scored on
# filed revenue from one scored on Yahoo's (condition 1; ``CLAUDE.md`` row 0.5/0.7). Moving it
# moves the version, which is the point: change it only with a changelog entry.
# ":2" since 2026-12-27: the reader's family gained RegulatedAndUnregulatedOperatingRevenue.
# ":3" the same day (13:00): the latest fiscal year is one a 10-K reported (Amazon).
# ":4" 2026-12-30 (13:00): the filed fiscal year read is the year of the run's other annual lines.
VERSION_TAG = "revenue:sec-filings:4"

# The metrics whose inputs this module replaces (note section 9.4's table; the weight-0
# ``operating_leverage`` / ``operating_margin`` read revenue too and are shown, never scored).
REVENUE_METRICS = ("revenue_growth", "revenue_cagr_3yr", "ev_sales", "beneish_m_score",
                   "operating_leverage", "operating_margin")


# The run artifact holding the figures the switch put in place of Yahoo's. ``00_raw_fetch`` stays as
# Yahoo served it (``kpis.raw_sha256`` hashes it), so the page reads its revenue inputs from here.
ARTIFACT = "00_filed_revenue"


def artifact_frame(records) -> pd.DataFrame:
    """The revenue fields of the switched records, one row per ticker, for ``ARTIFACT``."""
    cols = ("Ticker",) + FIELDS + tuple(BENEISH)
    return pd.DataFrame([{c: r.get(c) for c in cols} for r in records], columns=list(cols))


def overlay(raw: pd.DataFrame, run_dir) -> pd.DataFrame:
    """``raw`` with the run's filed revenue fields in place of Yahoo's, when the run switched.

    Unchanged when ``run_dir`` has no ``ARTIFACT`` (the switch was off). Every field the artifact
    carries replaces Yahoo's whole column, so a guarded stock's empty fields read empty, as scored."""
    path = Path(run_dir) / f"{ARTIFACT}.parquet"
    if raw is None or not path.exists() or "Ticker" not in raw.columns:
        return raw
    filed = pd.read_parquet(path)
    cols = [c for c in filed.columns if c != "Ticker"]
    out = raw.drop(columns=[c for c in cols if c in raw.columns])
    return out.merge(filed, on="Ticker", how="left")


#: What the page says on every revenue row while the switch is on (claim ``drilldown.filed_revenue``).
SOURCE_NOTE = ("On this run revenue is the company's own, from its 10-K and 10-Q filings with the SEC: "
               "the usual source served none, so every stock's is read this way. Quarters are dated "
               "above; annual figures are its fiscal years.")
#: A stock the fragment guard failed (claim ``drilldown.filed_revenue_guarded``).
GUARDED_NOTE = ("Its filed revenue line is smaller than its own profit for the same fiscal year, so it "
                "is part of its revenue, not all of it. Revenue is left empty rather than scored on a part.")
#: A stock with no filing in the cache the run reads.
NO_FILING_NOTE = "No 10-K or 10-Q for it is in the SEC filings the run reads, so revenue is left empty."
#: A stock with filings but no current revenue figure in them as the reader reads them (2026-12-11:
#: on the first published switched run 12 stocks, among them XOM, DTE, XEL and FITB, whose rows were
#: empty with no reason given). Its EV/sales, Beneish score and 3-year growth all need one.
NO_CURRENT_NOTE = ("The run's reading of its filings finds no revenue for its latest twelve months or "
                   "fiscal year, so every figure that needs one is left empty.")
#: A stock with a fiscal-year revenue but no twelve-month one (2026-12-30 synthesis: CLX, FERG and
#: SKYD had an empty EV/sales row and no reason on the page - the 2026-12-11 defect, for the stocks
#: that sentence above does not describe). EV/sales and the weight-0 operating margin divide by the
#: twelve months; revenue growth, 3-year growth and Beneish read quarters or fiscal years.
#: research/2026-12-30-synthesis-the-filings-reader-as-it-has-grown.md section 3.
_NO_TWELVE_LEAD = ("The run's reading of its filings finds no revenue for its latest twelve "
                   "months, so EV/sales and operating margin, which divide by it, are left empty.")
NO_TWELVE_MONTHS_NOTE = (_NO_TWELVE_LEAD + " "
                         "Figures that need a fiscal year read the latest full one those filings report.")
#: A stock whose other annual figures are on a fiscal year no 10-K in the filings reports (2026-12-30
#: 13:00: CLX - the SEC's record omits its fiscal-2026 10-K). Formatted with that year's end.
NO_YEAR_NOTE = ("Its other annual figures are for the fiscal year ending {end}, and no 10-K for that "
                "year is in the SEC filings the run reads, so its fiscal-year revenue is left empty "
                "rather than another year's set beside them.")
#: A stock whose newer 10-K is filed but whose other annual figures are still on the year before
#: (2026-12-30 13:00: 17 stocks, A to SNPS). Formatted with the year read and the newer one.
OTHER_YEAR_NOTE = ("Its fiscal-year revenue is for the year ending {read}, the year of its other annual "
                   "figures here; its 10-K for the year ending {latest} is filed, but the usual source "
                   "has not added that year yet.")


def is_page_sentence(s: str) -> bool:
    """True for any sentence ``page_state`` can put in ``left_out``: the four fixed notes, or a dated
    one (2026-12-30 13:00), alone or after the twelve-month lead. Lets a test of the published page
    check its sentences without naming which stocks or dates a morning's data produced."""
    import re
    if s in (GUARDED_NOTE, NO_FILING_NOTE, NO_CURRENT_NOTE, NO_TWELVE_MONTHS_NOTE):
        return True
    date = r"\d{4}-\d{2}-\d{2}"
    dated = []
    for t in (NO_YEAR_NOTE, OTHER_YEAR_NOTE):
        e = re.escape(t)
        for k in ("end", "read", "latest"):
            e = e.replace(re.escape("{" + k + "}"), date)
        dated.append(e)
    lead = re.escape(_NO_TWELVE_LEAD)
    return re.fullmatch(f"(?:{lead} )?(?:{'|'.join(dated)})", s) is not None


def without_current(filed) -> list[str]:
    """Tickers in the run's ``ARTIFACT`` frame with neither a twelve-month nor a fiscal-year revenue.

    Read from the figures the run actually scored with, so the page's sentence is true by
    construction; empty for ``None`` (switch off, or no artifact)."""
    if filed is None or len(filed) == 0 or "Ticker" not in filed:
        return []
    cur = [c for c in ("totalRevenue", "totalRevenue_annual") if c in filed]
    if not cur:
        return []
    none = pd.to_numeric(filed[cur[0]], errors="coerce").isna()
    for c in cur[1:]:
        none &= pd.to_numeric(filed[c], errors="coerce").isna()
    return sorted(str(t) for t in filed.loc[none, "Ticker"] if t)


def without_twelve_months(filed) -> list[str]:
    """Tickers in the run's ``ARTIFACT`` frame with a fiscal-year revenue but no twelve-month one.

    Disjoint from ``without_current`` by construction (that needs both empty); read from the figures
    the run scored with, so the page's sentence is true by construction."""
    if filed is None or len(filed) == 0 or "Ticker" not in filed:
        return []
    if "totalRevenue" not in filed or "totalRevenue_annual" not in filed:
        return []
    ttm = pd.to_numeric(filed["totalRevenue"], errors="coerce")
    fy = pd.to_numeric(filed["totalRevenue_annual"], errors="coerce")
    return sorted(str(t) for t in filed.loc[ttm.isna() & fy.notna(), "Ticker"] if t)


def page_state(state: dict | None, filed=None) -> dict:
    """``kpis.revenue_source``, from the state ``wire`` recorded in ``meta.json``.

    ``{"source": "yahoo"}`` with the switch off or for a run made before it existed. On: the source,
    the date, the row note, and ``left_out`` - each stock without revenue and the sentence why, and
    (2026-12-30 13:00) each stock whose fiscal-year revenue is not its latest filed year, and why.
    ``filed`` is the run's ``ARTIFACT`` frame, when the caller has it: a stock with filings but no
    current figure in them (``without_current``) is named too, after the guard and no-filing cases,
    and then one with a fiscal year but no twelve months (``without_twelve_months``, 2026-12-30)."""
    st = state or {}
    if st.get("source") != "sec":
        return {"source": "yahoo"}
    left = {t: GUARDED_NOTE for t in (st.get("guarded") or {})}
    left.update({t: NO_FILING_NOTE for t in (st.get("no_filing") or []) if t not in left})
    # A fiscal year the filings do not report (2026-12-30 13:00): its own sentence, after the
    # twelve-month one where that is missing too - before the generic "no current figure".
    for t, (end, _latest, has_ttm) in sorted((st.get("no_year") or {}).items()):
        if t not in left:
            year = NO_YEAR_NOTE.format(end=end)
            left[t] = year if has_ttm else _NO_TWELVE_LEAD + " " + year
    left.update({t: NO_CURRENT_NOTE for t in without_current(filed) if t not in left})
    other = st.get("other_year") or {}
    for t in without_twelve_months(filed):
        if t not in left:
            left[t] = (_NO_TWELVE_LEAD + " " + OTHER_YEAR_NOTE.format(read=other[t][0], latest=other[t][1])
                       if t in other else NO_TWELVE_MONTHS_NOTE)
    left.update({t: OTHER_YEAR_NOTE.format(read=r, latest=l) for t, (r, l) in sorted(other.items())
                 if t not in left})
    return {"source": "sec", "as_of": st.get("as_of"), "note": SOURCE_NOTE,
            "metrics": list(REVENUE_METRICS), "left_out": dict(sorted(left.items()))}


def versioned(methodology_version: str | None, state: dict | None) -> str | None:
    """The run's methodology version with the switch folded in - unchanged when it is off."""
    if not methodology_version or not (state or {}).get("active"):
        return methodology_version
    import hashlib
    return hashlib.sha256(f"{methodology_version}|{VERSION_TAG}".encode()).hexdigest()[:len(methodology_version)]


def wire(raw: list[dict], as_of, facts: pd.DataFrame | None = None) -> tuple[list[dict], dict]:
    """Step 2: the switch, applied to the fetch's records before ``compute_metrics``.

    Off (Yahoo serves revenue for at least half the universe): ``raw`` is returned untouched and the
    state says so. On: every record's revenue fields come from the filings, a guarded or unfiled
    stock's are emptied (``apply_filed``). The state is what the run records in ``meta.json`` and the
    page publishes as ``kpis.revenue_source``: ``source`` ("yahoo" / "sec"), the counts, and the
    guarded and unfiled tickers. With the switch on and no facts cache at all, the records are left
    as fetched (no revenue) and the state says ``no_cache`` - the health check then refuses the run,
    as it did before this module existed."""
    state = switch_state(raw)
    state.update(source="yahoo", as_of=str(pd.Timestamp(as_of).date()))
    if not state["active"]:
        return raw, state
    facts = load_facts() if facts is None else facts
    if facts is None:
        state["no_cache"] = True
        return raw, state
    tickers = [r.get("Ticker") for r in raw if r.get("Ticker")]
    annual_ends = {r.get("Ticker"): r.get("_stmt_date_annual") for r in raw
                   if r.get("Ticker") and isinstance(r.get("_stmt_date_annual"), str)}
    filed = revenue_for(tickers, as_of, facts, annual_ends)
    out, info = apply_filed(raw, filed)
    other_year, no_year = year_mismatches(filed, set(info["guarded"]))
    state.update(source="sec", guarded=info["guarded"], no_filing=info["no_filing"],
                 other_year=other_year, no_year=no_year,
                 filled=sum(1 for r in out if _num(r.get("totalRevenue")) is not None))
    return out, state


def year_mismatches(filed: dict, guarded=()) -> tuple[dict, dict]:
    """The stocks whose latest filed fiscal year is not the year of the run's other annual lines.

    ``other_year``: ``{ticker: [read, latest]}`` - the filed year read instead, and the newer one a
    10-K reported (the usual source had not yet added that year's statement). ``no_year``:
    ``{ticker: [annual_end, latest, has_twelve_months]}`` - no 10-K in the filings reports the year the other lines are
    on, so the fiscal-year revenue fields are empty. A guarded stock is left to its own sentence."""
    other, none = {}, {}
    for t, f in sorted((filed or {}).items()):
        latest, read = f.get("_fy_filed_latest"), f.get("_fy_read")
        if t in guarded or latest is None or read == latest:
            continue
        if read is None:
            none[t] = [f.get("_fy_annual_end"), latest, _num(f.get("totalRevenue")) is not None]
        else:
            other[t] = [read, latest]
    return other, none


def revenue_for(tickers, as_of, facts: pd.DataFrame | None = None, annual_ends: dict | None = None) -> dict:
    """``{ticker: revenue_fields}`` for every ticker the cache has (absent ones are left out).

    ``annual_ends``: ``{ticker: the fetch's _stmt_date_annual}``; a ticker without one is read on its
    latest filed fiscal year, as before 2026-12-30."""
    facts = load_facts() if facts is None else facts
    if facts is None:
        return {}
    ends = annual_ends or {}
    by = {t: g for t, g in facts[facts["ticker"].isin(set(tickers))].groupby("ticker")}
    out = {}
    for t in tickers:
        if t in by:
            out[t] = revenue_fields(by[t], as_of, ends.get(t))
            if out[t] and ends.get(t):
                out[t]["_fy_annual_end"] = ends[t]
    return out
