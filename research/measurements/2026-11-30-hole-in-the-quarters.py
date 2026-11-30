"""What sits where, for the stocks the engine reads from their annual statement?  (2026-11-30)

For every stock with `flags.annual_instead` / `q_rejected` on the published page, and a control of
40 stocks without (every k-th by rank, so the choice is not mine), fetch the source's quarterly
income and cash-flow statements and its trailing-twelve-month ones, and ask:

1. where the hole is: which of the trailing column's four quarter ends carry no figure;
2. whether the trailing column sits on the newest quarter that does;
3. how the trailing figure compares with the company's own filed twelve months to that date.

Read-only: yfinance (4 requests a stock), the published payload, data/sec/pit/facts.parquet.
Nothing here reaches a score; scoring may not read a filing (CLAUDE.md 0.14).

    python research/measurements/2026-11-30-hole-in-the-quarters.py [--report]
"""
from __future__ import annotations

import json
import statistics as st
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
warnings.filterwarnings("ignore")

import pandas as pd  # noqa: E402

import check_run_health as H  # noqa: E402
import factor_engine as FE  # noqa: E402
import sec_crosscheck as X  # noqa: E402
from sec_fundamentals import FACTS_PATH  # noqa: E402

OUT = Path(__file__).with_suffix(".json")
# name, statement, quarterly row, trailing row, filed concepts in preference order
FLOWS = (
    ("net income", "is", "Net Income", "NetIncome", ("NetIncomeLoss", "ProfitLoss")),
    ("revenue", "is", "Total Revenue", "TotalRevenue",
     ("RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues")),
    ("operating cash flow", "cf", "Operating Cash Flow", "OperatingCashFlow",
     ("NetCashProvidedByUsedInOperatingActivities",)),
)


def row_of(df, label):
    if df is None or df.empty:
        return dict()
    idx = FE._find_stmt_label(df, label)
    if idx is None:
        return dict()
    r = FE._period_row(df, idx)
    return dict((pd.Timestamp(c), float(v)) for c, v in r.items() if pd.notna(v))


def filed_ttm(f_t, concepts, when):
    if f_t is None:
        return None
    for c in concepts:
        f = f_t[f_t["concept"] == c]
        if not f.empty:
            v, _ = X.flow_ttm(f, when)
            if v is not None:
                return float(v)
    return None


def one(t, f_t):
    import yfinance as yf
    tk = yf.Ticker(t)
    stmts = dict(
        [("is", (tk.quarterly_income_stmt, tk.get_income_stmt(freq="trailing"))),
         ("cf", (tk.quarterly_cashflow, tk.get_cash_flow(freq="trailing")))])
    rec = dict(ticker=t)
    for name, which, ql, tl, concepts in FLOWS:
        q, ttm = stmts[which]
        qr, tr = row_of(q, ql), row_of(ttm, tl)
        r = dict(quarters=sorted((str(k.date()) for k in qr), reverse=True),
                 trailing_end=str(max(tr).date()) if tr else None, trailing_periods=len(tr))
        if qr and tr:
            new_q, end = max(qr), max(tr)
            r["gap_days"] = (end - new_q).days
            want = [end - pd.DateOffset(months=3 * i) for i in range(4)]
            got = [next((v for k, v in qr.items() if abs((k - w).days) <= 16), None) for w in want]
            r["hole_at"] = [i for i, g in enumerate(got) if g is None]   # 0 = newest
            r["ttm"] = tr[end]
            r["filed_ttm"] = filed_ttm(f_t, concepts, end)
            if None not in got:
                r["sum4"] = sum(got)
        rec[name] = r
    return rec


def main():
    d = H.published_payload_whole("HEAD")
    sd = d["stock_detail"]
    ranked = [r["Ticker"] for r in sorted(d["table_data"], key=lambda r: r["Rank"])]

    def flagged(t):
        f = sd[t].get("flags") or dict()
        return bool(f.get("annual_instead") or f.get("q_rejected"))

    pool = [t for t in ranked if flagged(t)]
    rest = [t for t in ranked if not flagged(t)]
    control = rest[::max(1, len(rest) // 40)][:40]
    facts = pd.read_parquet(FACTS_PATH)
    by = dict(tuple(facts[facts["form"].isin(X.FORMS)].groupby("ticker")))
    out = dict(run=d["kpis"]["run_timestamp"], flagged=[], control=[])
    for key, names in (("flagged", pool), ("control", control)):
        for t in names:
            try:
                out[key].append(one(t, by.get(t)))
            except Exception as e:  # noqa: BLE001 - a measurement reports what it could not fetch
                out[key].append(dict(ticker=t, error=f"{type(e).__name__}: {e}"))
            time.sleep(0.5)
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    report(out)


def report(out):
    for key in ("flagged", "control"):
        recs = out[key]
        print(f"\n== {key}: {len(recs)} stocks, {sum('error' in r for r in recs)} fetch errors, "
              f"run {out['run'][:10]}")
        for name, *_ in FLOWS:
            rs = [(r["ticker"], r[name]) for r in recs if name in r]
            have = [x for x in rs if "hole_at" in x[1]]
            periods = sorted(set(x[1]["trailing_periods"] for x in rs))
            print(f"-- {name}: trailing figure for {len(have)} of {len(rs)}; trailing periods {periods}")
            gaps = sorted(x[1]["gap_days"] for x in have)
            print("   trailing end minus newest published quarter (days):",
                  [(g, gaps.count(g)) for g in sorted(set(gaps))])
            pat = dict()
            for t, x in have:
                pat.setdefault(tuple(x["hole_at"]), []).append(t)
            for k, v in sorted(pat.items(), key=lambda kv: -len(kv[1])):
                print(f"   window positions missing (0 = newest) {k}: {len(v)}  {' '.join(v[:30])}")
            cmp_ = [(t, (x["ttm"] - x["filed_ttm"]) / abs(x["filed_ttm"])) for t, x in have
                    if x.get("filed_ttm")]
            g = [abs(v) for _, v in cmp_]
            if g:
                print(f"   trailing vs filed twelve months: {len(g)} comparable, within 0.5% "
                      f"{sum(v <= .005 for v in g)}, within 2% {sum(v <= .02 for v in g)}, over 10% "
                      f"{sum(v > .10 for v in g)}, median {st.median(g):.3%}")
                print("   over 2%:", [f"{t} {v:+.1%}" for t, v in cmp_ if abs(v) > .02])
            s4 = [abs(x["ttm"] - x["sum4"]) / abs(x["sum4"]) for _, x in have if x.get("sum4")]
            if s4:
                print(f"   trailing vs own four quarters: {len(s4)}, within 0.5% "
                      f"{sum(v <= .005 for v in s4)}")


if __name__ == "__main__":
    if "--report" in sys.argv:
        report(json.loads(OUT.read_text(encoding="utf-8")))
    else:
        main()
