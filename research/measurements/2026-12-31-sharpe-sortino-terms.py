"""Sharpe and Sortino terms, checked on a real run before the 02:00 loop publishes them (2026-12-31).

The engine change (factor_engine steps 16b/16c record `_sr_ret`, `_sr_rf`, `_sr_vol`, `_so_dd`) is
reached first by the data loop's claims gate, because gate 5 rehearses from a run scored *before*
the change (`ENGINE CHANGED`). This re-scores the newest published run offline from its own raw
fetch - no Yahoo call - with the new engine, and checks what the 02:00 build will check:

    K1  compute_metrics on the run's records reproduces its own 01_raw_metrics Sharpe and Sortino
        (so the offline re-score is the run's arithmetic, not another one)
    E   the row's equation, filled from the inputs the generator publishes (`_stock_inputs`),
        gives the scored value for >= 99% of stocks (tests/test_metric_lineage.py's bar), and a
        line is chosen for every stock that has a value

The run's risk-free rate is not stored in its folder; it is read back from its own Sharpe values
(rf = return_12m - sharpe x volatility, identical for every stock if the arithmetic is the one
documented) and the spread across stocks is reported.

    python -X utf8 research/measurements/2026-12-31-sharpe-sortino-terms.py [run_id]
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

import factor_engine as fe        # noqa: E402
import generate_dashboard as gd   # noqa: E402
import metric_lineage as ml       # noqa: E402

RUN = ROOT / "runs" / (sys.argv[1] if len(sys.argv) > 1 else "ed9891f4c920")
OUT = Path(__file__).with_suffix(".json")


def records(raw: pd.DataFrame) -> list[dict]:
    out = []
    for rec in raw.to_dict("records"):
        r = {}
        for k, v in rec.items():
            if isinstance(v, np.ndarray):
                v = v.tolist()
            r[k] = v
        dr = r.get("_daily_returns")
        if isinstance(dr, str):
            r["_daily_returns"] = json.loads(dr)
        elif isinstance(dr, list) and dr and isinstance(dr[0], (list, tuple, dict)):
            r["_daily_returns"] = dict(tuple(x) if not isinstance(x, dict) else (x["key"], x["value"]) for x in dr)
        out.append(r)
    return out


def main() -> int:
    cfg = fe.load_config(RUN / "config.yaml")
    raw = pd.read_parquet(RUN / "00_raw_fetch.parquet")
    pub = pd.read_parquet(RUN / "01_raw_metrics.parquet").set_index("Ticker")
    m = pub.dropna(subset=["sharpe_ratio", "volatility", "return_12m"])
    rf_each = m["return_12m"] - m["sharpe_ratio"] * m["volatility"]
    rf = float(rf_each.median())
    recs = records(raw)
    df = fe.compute_metrics(recs, pd.Series(dtype=float), cfg, risk_free_rate=rf).set_index("Ticker", drop=False)

    k1 = {}
    for metric in ("sharpe_ratio", "sortino_ratio"):
        a, b = pd.to_numeric(df[metric], errors="coerce"), pd.to_numeric(pub[metric], errors="coerce").reindex(df.index)
        both = a.notna() & b.notna()
        k1[metric] = {"run_has": int(b.notna().sum()), "rescore_has": int(a.notna().sum()),
                      "presence_differs": int((a.notna() != b.notna()).sum()),
                      "max_abs_diff": float((a[both] - b[both]).abs().max()) if both.any() else None}

    by_t = {r["Ticker"]: r for r in recs}
    eq = {}
    for metric in ("sharpe_ratio", "sortino_ratio"):
        ok = total = no_line = 0
        worst = []
        for t, row in df.iterrows():
            v = row[metric]
            if pd.isna(v):
                continue
            total += 1
            d = row.to_dict()
            d.update({"_in_" + k: x for k, x in by_t[t].items() if k in ml.INPUT_KEYS})
            inp = gd._stock_inputs(d)
            if ml.choose_template(metric, inp) is None:
                no_line += 1
            got = ml.equation_value(metric, inp)
            if got is not None and abs(got - v) <= 1e-4 * max(1.0, abs(got)) + 1e-4:
                ok += 1
            else:
                worst.append([t, float(v), got])
        eq[metric] = {"stocks": total, "reproduce": ok, "no_line": no_line, "first_failures": worst[:5]}

    sample = {}
    for t in ("AAPL", "JPM", "NVDA"):
        if t in df.index:
            r = df.loc[t]
            sample[t] = {k: (None if pd.isna(r.get(k)) else round(float(r[k]), 6))
                         for k in ("sharpe_ratio", "sortino_ratio", "_sr_ret", "_sr_rf", "_sr_vol", "_so_dd")}
    res = {"run": RUN.name, "rf_from_run": round(rf, 6),
           "rf_spread_across_stocks": [round(float(rf_each.min()), 8), round(float(rf_each.max()), 8)],
           "K1": k1, "E": eq, "sample": sample}
    OUT.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=1))
    ok = (all(v["presence_differs"] == 0 and (v["max_abs_diff"] or 0) < 1e-9 for v in k1.values())
          and all(v["stocks"] and v["reproduce"] / v["stocks"] >= 0.99 and v["no_line"] == 0 for v in eq.values()))
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
