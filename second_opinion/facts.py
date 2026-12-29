"""Computed facts for the evidence pack (plan/second-opinion/BUILD-SPEC.md 4.5).

Arithmetic done in code so no model has to do it: the latest quarter and four quarters of the
filed figures, as the filings stood on ``as_of``. Read-only: this job never refreshes
``facts.parquet`` and never writes to the published payload.

Revenue concepts are never listed here. ``REVENUE`` is the screener's own family
(``filed_revenue.REVENUE``), and the quarter and fiscal-year figures come through
``filed_revenue.revenue_fields`` so the pack and the published score read revenue one way.
"""

import json
from dataclasses import dataclass, field
from datetime import date, datetime

import numpy as np
import pandas as pd

import filed_revenue
from filed_revenue import REVENUE          # identity, not a copy (a test checks ``is``)

from . import paths

PERIODIC_FORMS = ("10-K", "10-Q", "10-K/A", "10-Q/A")     # == sec_fundamentals.PERIODIC_FORMS (a test)
TOL = pd.Timedelta(days=10)
YEAR = pd.Timedelta(days=365)
OPERATING_INCOME = ("OperatingIncomeLoss",)
NET_INCOME = ("NetIncomeLoss", "ProfitLoss")
OCF = ("NetCashProvidedByUsedInOperatingActivities",)
CAPEX = ("PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets")
CASH = ("CashAndCashEquivalentsAtCarryingValue", "CashCashEquivalentsAndShortTermInvestments")
DIVIDENDS = ("PaymentsOfDividendsCommonStock", "PaymentsOfDividends")
DILUTED = ("WeightedAverageNumberOfDilutedSharesOutstanding",)
ASSETS = ("Assets",)
XCHK_NAMES = {"rev": "revenue", "ni": "net income", "ocf": "operating cash flow", "ta": "total assets",
              "eq": "equity"}
XCHK_MIN = 0.01
NOT_MEANINGFUL = "not meaningful: net income at or below zero"


@dataclass
class Facts:
    text: str = ""                       # the pack source: one line per fact
    lines: list = field(default_factory=list)
    data_gaps: list = field(default_factory=list)
    period_end: str | None = None        # the latest period the lines describe
    earnings_quality: dict = field(default_factory=dict)
    xchk_note: str | None = None
    values: dict = field(default_factory=dict)      # the numbers behind the lines, for later stages


def _m(v: float) -> str:
    """Millions, commas, one decimal."""
    return f"{v / 1e6:,.1f}"


def _pct(v: float, signed: bool = False) -> str:
    return f"{v * 100:+.1f}%" if signed else f"{v * 100:.1f}%"


def _change(now, then) -> str:
    if now is None or then is None or then <= 0:
        return ""
    return f" Change: {_pct(now / then - 1, signed=True)}."


class _Company:
    """One company's facts as they stood on ``as_of``; the latest filing wins for a period."""

    def __init__(self, facts: pd.DataFrame, as_of):
        f = facts[facts["form"].isin(PERIODIC_FORMS)].copy()
        for c in ("start", "end", "filed"):
            f[c] = pd.to_datetime(f[c], errors="coerce")
        f = f[f["filed"] <= pd.Timestamp(_as_date(as_of))].dropna(subset=["end", "val"])
        f["days"] = (f["end"] - f["start"]).dt.days
        f = f.sort_values("filed", kind="mergesort")
        self.all = f
        self._by = {c: g.drop_duplicates(["start", "end"], keep="last") for c, g in f.groupby("concept")}

    def _rows(self, concept):
        return self._by.get(concept)

    def _dur(self, concept, end, lo, hi, start=None):
        g = self._rows(concept)
        if g is None:
            return None
        r = g[g["days"].between(lo, hi) & ((g["end"] - end).abs() <= TOL)]
        if start is not None:
            r = r[(r["start"] - start).abs() <= TOL]
        return r

    @staticmethod
    def _last(rows):
        return None if rows is None or rows.empty else float(rows.iloc[-1]["val"])

    def quarter1(self, concept, end, derive=True):
        q = self._dur(concept, end, 80, 100)
        if q is None:
            return None
        if not q.empty:
            return self._last(q)
        if not derive:
            return None
        ytd = self._dur(concept, end, 160, 380)
        for _, r in ytd.sort_values("days", ascending=False).iterrows():
            prev = self._dur(concept, end - pd.Timedelta(days=91), 70, 300, start=r["start"])
            if not prev.empty:
                return float(r["val"]) - self._last(prev)
        return None

    def ytd1(self, concept, end):
        """(value, start) of the longest year-to-date period ending at ``end``."""
        r = self._dur(concept, end, 80, 380)
        if r is None or r.empty:
            return None
        r = r[r["days"] == r["days"].max()]
        return float(r.iloc[-1]["val"]), r.iloc[-1]["start"]

    def ttm1(self, concept, end):
        fy = self._dur(concept, end, 340, 380)
        if fy is None:
            return None
        if not fy.empty:
            return self._last(fy)
        got = self.ytd1(concept, end)
        if got is None:
            return None
        val, start = got
        prior_fy = self._dur(concept, start - pd.Timedelta(days=1), 340, 380)
        prior_ytd = self._dur(concept, end - YEAR, 80, 339, start=start - YEAR)
        if prior_fy.empty or prior_ytd.empty:
            return None
        return val + self._last(prior_fy) - self._last(prior_ytd)

    def instant1(self, concept, end):
        g = self._rows(concept)
        if g is None:
            return None
        r = g[g["start"].isna() & ((g["end"] - end).abs() <= TOL)]
        return self._last(r)

    def first(self, fn, concepts, *args, **kw):
        """The first concept, in the order listed, that has the period."""
        for c in concepts:
            v = fn(c, *args, **kw)
            if v is not None and np.isfinite(v if not isinstance(v, tuple) else v[0]):
                return v
        return None

    def largest(self, fn, concepts, *args):
        """Revenue: the largest of the family's tags that has the period (as filed_revenue reads it)."""
        got = [v for c in concepts if (v := fn(c, *args)) is not None and np.isfinite(v)]
        return max(got, key=abs) if got else None

    def latest_end(self):
        ends = []
        for c in NET_INCOME + OCF + tuple(REVENUE):
            g = self._rows(c)
            if g is not None:
                e = g.loc[g["days"].between(80, 380), "end"].max()
                if pd.notna(e):
                    ends.append(e)
        return max(ends) if ends else None


def _as_date(v) -> date:
    if isinstance(v, datetime):
        return v.date()
    if isinstance(v, date):
        return v
    return date.fromisoformat(str(v)[:10])


def load_facts(ticker: str, path=None) -> pd.DataFrame | None:
    path = path or (paths.SHARED_ROOT / "data" / "sec" / "pit" / "facts.parquet")
    try:
        return pd.read_parquet(path, filters=[("ticker", "==", ticker)])
    except Exception:  # noqa: BLE001 - absent or unreadable: no facts, said as a data gap
        return None


def read_published(root=None) -> dict:
    """First paint of the published payload (``dashboard_data.js``), read-only; {} when unreadable."""
    path = (root or paths.SHARED_ROOT) / "dashboard_data.js"
    try:
        text = path.read_text(encoding="utf-8")
        return json.loads(text[text.index("{"):text.rindex("}") + 1])
    except (OSError, ValueError):
        return {}


def _pair(label, what, d_now, now, then_label, then, unit="million USD", fmt=_m):
    line = f"{label}, {what} {d_now}: {fmt(now)} {unit}.".replace(" .", ".")
    if then is not None:
        line += f" {then_label}: {fmt(then)} {unit}.".replace(" .", ".") + _change(now, then)
    return line


def compute(ticker: str, as_of, facts: pd.DataFrame | None = None, *, published: dict | None = None) -> Facts:
    """The fact lines for one company as its filings stood on ``as_of``."""
    out = Facts()
    if facts is None:
        facts = load_facts(ticker)
    if facts is None or facts.empty:
        out.data_gaps.append("code: no filed facts for this company in the facts cache")
        return out
    facts = facts[facts["ticker"] == ticker] if "ticker" in facts.columns else facts
    F = _Company(facts, as_of)
    q0 = F.latest_end()
    if q0 is None:
        out.data_gaps.append("code: no filed facts for this company in the facts cache")
        return out
    q4 = q0 - YEAR
    d0 = str(q0.date())
    out.period_end = d0
    V = out.values
    published = published or {}
    left_out = (((published.get("kpis") or {}).get("revenue_source") or {}).get("left_out") or {})
    no_revenue = ticker in left_out

    def missing(name):
        out.data_gaps.append(f"code: no {name} in the filed facts for the period to {d0}")

    def flow(name, key, concepts, *, pick=None):
        """Quarter against the year-earlier quarter, then four quarters against the prior four."""
        pick = pick or F.first
        qn, qt = pick(F.quarter1, concepts, q0), pick(F.quarter1, concepts, q4)
        tn, tt = pick(F.ttm1, concepts, q0), pick(F.ttm1, concepts, q4)
        V[key + "_q"], V[key + "_q_prior"], V[key + "_ttm"], V[key + "_ttm_prior"] = qn, qt, tn, tt
        if qn is not None:
            out.lines.append(_pair(name, "quarter ended", d0, qn, "Same quarter a year earlier", qt))
        if tn is not None:
            out.lines.append(_pair(name, "four quarters to", d0, tn, "Prior four quarters", tt))
        if qn is None and tn is None:
            missing(name.lower())

    # --- revenue: through the screener's own reader, or not at all
    if no_revenue:
        out.data_gaps.append(f"code: the screener left revenue empty for this company: {left_out[ticker]}")
    else:
        rf = filed_revenue.revenue_fields(facts, _as_date(as_of))
        flow("Revenue", "rev", REVENUE, pick=F.largest)
        ttm_theirs = rf.get("totalRevenue")
        if (V.get("rev_ttm") is not None and ttm_theirs is not None and np.isfinite(ttm_theirs)
                and abs(V["rev_ttm"] - ttm_theirs) > 0.005 * abs(ttm_theirs)):
            # Two readings of the same filings disagree: say nothing about four quarters.
            out.lines = [ln for ln in out.lines if not ln.startswith("Revenue, four quarters")]
            V["rev_ttm"] = V["rev_ttm_prior"] = None
            out.data_gaps.append("code: revenue for four quarters left out (two readings of the filings differ)")
        fy = rf.get("totalRevenue_annual")
        if fy is not None and np.isfinite(fy):
            V["rev_fy"] = float(fy)
    flow("Operating income", "oi", OPERATING_INCOME)
    flow("Net income", "ni", NET_INCOME)

    # --- cash flow
    ytd = F.first(F.ytd1, OCF, q0)
    ocf_ttm = F.first(F.ttm1, OCF, q0)
    V["ocf_ttm"] = ocf_ttm
    if ytd is not None or ocf_ttm is not None:
        parts = []
        if ytd is not None:
            parts.append(f"Operating cash flow, year to date to {d0}: {_m(ytd[0])} million USD.")
        if ocf_ttm is not None:
            parts.append((f"Four quarters to {d0}: " if parts else f"Operating cash flow, four quarters to {d0}: ")
                         + f"{_m(ocf_ttm)} million USD.")
        out.lines.append(" ".join(parts))
    else:
        missing("operating cash flow")
    capex = F.first(F.ttm1, CAPEX, q0)
    V["capex_ttm"] = capex
    if capex is not None:
        out.lines.append(f"Capital expenditure, four quarters to {d0}: {_m(capex)} million USD.")
        if ocf_ttm is not None:
            V["fcf_ttm"] = ocf_ttm - capex
            out.lines.append("Free cash flow (operating cash flow minus capital expenditure), four quarters to "
                             f"{d0}: {_m(ocf_ttm - capex)} million USD.")
    else:
        missing("capital expenditure")

    # --- balance sheet
    cash = F.first(F.instant1, CASH, q0)
    V["cash"] = cash
    if cash is not None:
        out.lines.append(f"Cash, at {d0}: {_m(cash)} million USD.")
    else:
        missing("cash")
    debt = _debt(F, q0)
    V["debt"] = debt
    if debt is not None:
        out.lines.append(f"Debt, at {d0}: {_m(debt)} million USD.")
        if cash is not None:
            V["net_debt"] = debt - cash
            out.lines.append(f"Net debt (debt minus cash), at {d0}: {_m(debt - cash)} million USD.")
    else:
        missing("debt")
    div = F.first(F.ttm1, DIVIDENDS, q0)
    V["dividends_ttm"] = div
    if div is not None:
        out.lines.append(f"Dividends paid, four quarters to {d0}: {_m(div)} million USD.")
    else:
        missing("dividends paid")
    sh_now = F.first(F.quarter1, DILUTED, q0, derive=False)
    sh_then = F.first(F.quarter1, DILUTED, q4, derive=False)
    V["shares_q"] = sh_now
    if sh_now is not None:
        out.lines.append(_pair("Diluted shares", "quarter ended", d0, sh_now, "Same quarter a year earlier",
                               sh_then, unit="million"))
    else:
        missing("diluted shares")

    # --- computed
    if not no_revenue and V.get("oi_q") is not None and (V.get("rev_q") or 0) > 0:
        V["op_margin_q"] = V["oi_q"] / V["rev_q"]
        line = f"Operating margin, quarter ended {d0}: {_pct(V['op_margin_q'])}."
        if V.get("oi_q_prior") is not None and (V.get("rev_q_prior") or 0) > 0:
            V["op_margin_q_prior"] = V["oi_q_prior"] / V["rev_q_prior"]
            line += f" Same quarter a year earlier: {_pct(V['op_margin_q_prior'])}."
        out.lines.append(line)
    ni_ttm = V.get("ni_ttm")
    ta_now, ta_then = F.first(F.instant1, ASSETS, q0), F.first(F.instant1, ASSETS, q4)
    eq: dict = {"period_end": d0, "accruals_to_assets": None, "cash_conversion": None, "note": None}
    if ni_ttm is not None and ocf_ttm is not None and ta_now and ta_then:
        acc = (ni_ttm - ocf_ttm) / ((ta_now + ta_then) / 2)
        eq["accruals_to_assets"] = round(acc, 4)
        out.lines.append(f"Accruals, four quarters to {d0}: net income minus operating cash flow was "
                         f"{acc * 100:.1f}% of average total assets.")
    else:
        out.data_gaps.append("code: accruals to assets not computed (a figure it needs is not in the filed facts)")
    if ni_ttm is not None and ocf_ttm is not None:
        if ni_ttm > 0:
            eq["cash_conversion"] = round(ocf_ttm / ni_ttm, 2)
            out.lines.append(f"Cash conversion, four quarters to {d0}: operating cash flow was "
                             f"{ocf_ttm / ni_ttm:.2f} times net income.")
        else:
            eq["note"] = NOT_MEANINGFUL
            out.lines.append(f"Cash conversion, four quarters to {d0}: {NOT_MEANINGFUL}.")
    out.earnings_quality = eq

    # --- the screener's own inputs against the filings
    xchk = ((published.get("stock_detail") or {}).get(ticker) or {}).get("xchk") or {}
    notes = []
    for key, name in XCHK_NAMES.items():
        gap = xchk.get(key)
        if isinstance(gap, (int, float)) and abs(gap) >= XCHK_MIN:
            notes.append(f"The screener's own {name} input differs from the filed figure by {abs(gap) * 100:.1f}%.")
    if notes:
        out.lines.extend(notes)
        out.xchk_note = " ".join(notes)
    out.text = "\n".join(out.lines)
    return out


def _debt(F: _Company, end) -> float | None:
    """Total debt at a date.

    ``LongTermDebt`` as filed includes its current portion, so adding ``LongTermDebtCurrent`` to it
    counts that portion twice. Where the non-current tag is filed the pieces are added; otherwise
    ``LongTermDebt`` stands for the long-term whole and only short-term borrowings are added.
    """
    def at(c):
        return F.instant1(c, end)
    short = [v for c in ("ShortTermBorrowings", "CommercialPaper") if (v := at(c)) is not None]
    current_all = at("DebtCurrent")
    noncurrent, total_lt, lt_current = at("LongTermDebtNoncurrent"), at("LongTermDebt"), at("LongTermDebtCurrent")
    if noncurrent is not None:
        if current_all is not None:
            return noncurrent + current_all
        return noncurrent + (lt_current or 0.0) + sum(short)
    if total_lt is not None:
        if current_all is not None and lt_current is not None:
            return total_lt + max(current_all - lt_current, 0.0)
        return total_lt + sum(short)
    return None
