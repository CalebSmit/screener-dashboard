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
* Revenue is the **largest** of six us-gaap tags for a period (several tags can describe one
  period at different scopes); where no single tag covers a period, the tags are read as one series.
* The trailing twelve months are a fiscal year where one ends at the latest quarter, else the
  year-to-date plus the prior fiscal year less the prior year-to-date. A quarter is a three-month
  fact, else a year-to-date less the year-to-date one quarter earlier.
* The latest quarter is the latest period end of 80-380 days among net income, revenue and
  operating cash flow; the latest fiscal year the latest of 340-380 days among net income and revenue.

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

REVENUE = ("Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax",
           "RevenueFromContractWithCustomerIncludingAssessedTax", "SalesRevenueNet",
           "SalesRevenueGoodsNet", "RevenuesNetOfInterestExpense")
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

    def latest_end(self, keys, lo, hi):
        ends = [g.loc[g["days"].between(lo, hi), "end"].max()
                for k in keys for c in CONCEPTS[k] if (g := self._rows(c)) is not None]
        ends = [e for e in ends if pd.notna(e)]
        return max(ends) if ends else None


def revenue_fields(facts: pd.DataFrame, as_of) -> dict:
    """One company's nine revenue fields (and Beneish's two) as its filings stood on ``as_of``.

    ``facts`` is that company's rows of the facts cache. Empty dict when it had filed nothing
    usable; a field the filings cannot fill is absent or NaN, never a guess."""
    F = _Company(facts, as_of)
    q0 = F.latest_end(("net_income", "revenue", "ocf"), 80, 380)
    if q0 is None:
        return {}
    fy0 = F.latest_end(("net_income", "revenue"), 340, 380)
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


def revenue_for(tickers, as_of, facts: pd.DataFrame | None = None) -> dict:
    """``{ticker: revenue_fields}`` for every ticker the cache has (absent ones are left out)."""
    facts = load_facts() if facts is None else facts
    if facts is None:
        return {}
    by = {t: g for t, g in facts[facts["ticker"].isin(set(tickers))].groupby("ticker")}
    return {t: revenue_fields(by[t], as_of) for t in tickers if t in by}
