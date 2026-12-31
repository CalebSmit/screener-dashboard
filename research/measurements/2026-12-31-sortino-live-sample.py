"""Sortino's published terms on live data, for a small sample (2026-12-31).

Companion to 2026-12-31-sharpe-sortino-terms.py: a run folder keeps no `_daily_returns` (the
artifact drops them, run_screener.py), so Sortino cannot be re-scored offline. This fetches a dozen
tickers through the engine's own per-ticker fetch (a dozen Yahoo calls, not a full run), scores them
with compute_metrics at the 2026-12-31 run's risk-free rate, publishes the inputs the generator's
way (`_stock_inputs`) and checks the row's equation against the scored Sortino and Sharpe.

    python -X utf8 research/measurements/2026-12-31-sortino-live-sample.py
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

import factor_engine as fe        # noqa: E402
import generate_dashboard as gd   # noqa: E402
import metric_lineage as ml       # noqa: E402

TICKERS = ("AAPL", "JPM", "NVDA", "XOM", "KO", "TSLA", "UNH", "NEE", "CAT", "AMZN", "PG", "INTC")
RF = 0.04303      # the 2026-12-31 run's, read back from its Sharpe values
OUT = Path(__file__).with_suffix(".json")


def main() -> int:
    recs = []
    for t in TICKERS:
        r = fe.fetch_single_ticker(t)
        if r and "_daily_returns" in r:
            recs.append(r)
        time.sleep(1.0)
    df = fe.compute_metrics(recs, fe.fetch_market_returns(), risk_free_rate=RF)
    by_t = {r["Ticker"]: r for r in recs}
    rows, ok = [], True
    for _, row in df.iterrows():
        d = row.to_dict()
        d.update({"_in_" + k: v for k, v in by_t[d["Ticker"]].items() if k in ml.INPUT_KEYS})
        inp = gd._stock_inputs(d)
        out = {"ticker": d["Ticker"]}
        for m in ("sharpe_ratio", "sortino_ratio"):
            v = row[m]
            if pd.isna(v):
                out[m] = None
                continue
            eqv = ml.equation_value(m, inp)
            good = eqv is not None and abs(eqv - v) <= 1e-4 * max(1.0, abs(eqv)) + 1e-4
            ok &= good
            out[m] = {"scored": round(float(v), 6), "row": None if eqv is None else round(eqv, 6),
                      "line": ml.choose_template(m, inp)}
        out["terms"] = {k: inp.get(k) for k in ("sr_ret", "sr_rf", "sr_vol", "so_dd")}
        rows.append(out)
    n_sortino = sum(1 for r in rows if r["sortino_ratio"])
    ok &= n_sortino >= 10
    res = {"fetched": len(recs), "with_sortino": n_sortino, "rows": rows}
    OUT.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=1)[:4000])
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
