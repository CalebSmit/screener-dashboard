"""The review of the 2026-11-30 proposal: does the trailing statement agree on EVERY line that is scored?

The proposal checked net income, revenue and operating cash flow. A swap replaces every income and
cash-flow line at once, so this asks, for the 23 admitted stocks and the note's own 40 controls:

1. controls: each scored line's trailing figure against the engine's own four-quarter figure
   (`_stmt_val_ltm`, the function scoring uses, with the fetch's own label order);
2. admitted: is each line present in the trailing statement where the annual one has it, and which
   label answers;
3. admitted: trailing and fiscal-year figure each against the filed twelve months - criterion (b)'s
   second half, which the note states and its script does not compute;
4. the three stocks the cache could not judge: what it does hold for them.

Read-only. Live requests: six statements a stock.

    python research/measurements/2026-11-30-hole-review-every-line.py
"""
from __future__ import annotations

import importlib.util
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
warnings.filterwarnings("ignore")

import factor_engine as fe  # noqa: E402
import sec_crosscheck as X  # noqa: E402
from sec_fundamentals import FACTS_PATH  # noqa: E402

HERE = Path(__file__).parent
spec = importlib.util.spec_from_file_location("hole", HERE / "2026-11-30-hole-in-the-quarters.py")
hole = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hole)
OUT = Path(__file__).with_suffix(".json")

# field -> (statement, the fetch's labels in order)
LINES = dict(
    totalRevenue=("is", ["Total Revenue"]), grossProfit=("is", ["Gross Profit"]),
    ebit=("is", ["Operating Income", "EBIT"]), ebitda=("is", ["EBITDA"]),
    netIncome=("is", ["Net Income"]), incomeTaxExpense=("is", ["Tax Provision", "Income Tax"]),
    pretaxIncome=("is", ["Pretax Income"]), costOfRevenue=("is", ["Cost Of Revenue"]),
    interestExpense=("is", ["Interest Expense", "Interest Expense Non Operating"]),
    operatingCashFlow=("cf", ["Operating Cash Flow"]), capex=("cf", ["Capital Expenditure"]),
    dividendsPaid=("cf", ["Common Stock Dividend", "Dividends Paid"]),
    da_cf=("cf", ["Depreciation And Amortization", "Reconciled Depreciation",
                  "Depreciation Amortization Depletion"]))


def first(fn, labels):
    for label in labels:
        v = fn(label)
        if pd.notna(v):
            return float(v), label
    return None, None


def one(t):
    import yfinance as yf
    tk = yf.Ticker(t)
    q = dict([("is", tk.quarterly_income_stmt), ("cf", tk.quarterly_cashflow)])
    a = dict([("is", tk.income_stmt), ("cf", tk.cashflow)])
    tr = dict([("is", tk.get_income_stmt(freq="trailing", pretty=True)),
               ("cf", tk.get_cash_flow(freq="trailing", pretty=True))])
    rec = dict(ticker=t, lines=dict())
    for f, (s, labels) in LINES.items():
        sv, sl = first(lambda x: fe._stmt_val_ltm(q[s], x), labels)
        tv, tl = first(lambda x: fe._stmt_val(tr[s], x), labels)
        av, al = first(lambda x: fe._stmt_val(a[s], x), labels)
        rec["lines"][f] = dict(sum4=sv, sum4_label=sl, trailing=tv, trailing_label=tl, annual=av, annual_label=al)
    return rec


def rel(x, y):
    return 0.0 if x == y else (abs(x - y) / abs(y) if y else float("inf"))


def main():
    src = json.loads((HERE / "2026-11-30-hole-in-the-quarters.json").read_text(encoding="utf-8"))
    admitted = [r["ticker"] for r in src["flagged"] if r["net income"].get("hole_at") == [1]
                and r["net income"].get("gap_days") == 0]
    controls = [r["ticker"] for r in src["control"]]
    ends = dict((r["ticker"], r["net income"].get("trailing_end")) for r in src["flagged"])
    facts = pd.read_parquet(FACTS_PATH)
    by = dict(tuple(facts[facts["form"].isin(X.FORMS)].groupby("ticker")))
    out = dict(run=src["run"], admitted=[], control=[])
    for key, names in (("admitted", admitted), ("control", controls)):
        for t in names:
            out[key].append(one(t))
            time.sleep(0.4)
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")

    print(f"CONTROLS ({len(controls)}): trailing against the engine's four-quarter figure, each line")
    for f in LINES:
        rows = [(r["ticker"], r["lines"][f]) for r in out["control"]]
        both = [(t, x) for t, x in rows if x["sum4"] is not None and x["trailing"] is not None]
        bad = [(t, f"{(x['trailing'] - x['sum4']) / abs(x['sum4']):+.1%}" if x["sum4"] else "inf",
                x["sum4_label"], x["trailing_label"]) for t, x in both if rel(x["trailing"], x["sum4"]) > .005]
        only = [t for t, x in rows if x["sum4"] is not None and x["trailing"] is None]
        print(f"  {f:18s} {len(both) - len(bad)}/{len(both)} within 0.5%; trailing absent for {only}; {bad}")

    print(f"\nADMITTED ({len(admitted)}): lines the annual statement has and the trailing one lacks, and labels")
    for f in LINES:
        rows = [(r["ticker"], r["lines"][f]) for r in out["admitted"]]
        lost = [t for t, x in rows if x["annual"] is not None and x["trailing"] is None]
        lab = [(t, x["annual_label"], x["trailing_label"]) for t, x in rows
               if x["annual_label"] and x["trailing_label"] and x["annual_label"] != x["trailing_label"]]
        moved = [abs(x["trailing"] - x["annual"]) / abs(x["annual"]) for _, x in rows
                 if x["trailing"] is not None and x["annual"]]
        print(f"  {f:18s} lost {lost}; label changed {lab}; median |trailing/annual-1| "
              f"{np.median(moved) if moved else float('nan'):.1%}")

    print("\nADMITTED: distance from the filed twelve months, trailing then fiscal year")
    for name, f in (("net income", "netIncome"), ("operating cash flow", "operatingCashFlow")):
        concepts = [x for x in hole.FLOWS if x[0] == name][0][4]
        ok = worse = n = 0
        for r in out["admitted"]:
            t, x = r["ticker"], r["lines"][f]
            v = hole.filed_ttm(by.get(t), concepts, pd.Timestamp(ends[t]))
            if not v or x["trailing"] is None or x["annual"] is None:
                print(f"  {name}: {t} not judged (filed {v}, trailing {x['trailing']}, annual {x['annual']})")
                continue
            n += 1
            dt, da = rel(x["trailing"], v), rel(x["annual"], v)
            ok += dt <= .005
            worse += dt > da
            if dt > .005 or dt > da:
                print(f"  {name}: {t} trailing {dt:.2%} annual {da:.2%}{'  WORSE' if dt > da else ''}")
        print(f"  {name}: {n} comparable, {ok} within 0.5%, {worse} further from the filing than the fiscal year")

    print("\nTHE UNJUDGED: what the cache holds")
    for t in ("ES", "FLEX", "AEE"):
        f = by.get(t)
        if f is None:
            print(f"  {t}: nothing")
            continue
        g = f[f["concept"].isin(("NetIncomeLoss", "ProfitLoss"))].sort_values("end").tail(9)
        print(f"  {t}:\n{g[['concept', 'start', 'end', 'filed', 'form', 'val']].to_string(index=False)}")

    print("\nFLAGGED BY RUN (is the hole a one-off?)")
    for p in sorted((ROOT / "runs").glob("*/00_raw_fetch.parquet")):
        try:
            m = json.loads((p.parent / "meta.json").read_text(encoding="utf-8"))
            c = pd.read_parquet(p, columns=["Ticker", "_annual_instead"])
            print("  ", m.get("start_time", "")[:16], len(c), int(c["_annual_instead"].notna().sum()))
        except Exception as e:  # noqa: BLE001 - an older run has no such column
            print("  ", p.parent.name, type(e).__name__)


if __name__ == "__main__":
    main()
