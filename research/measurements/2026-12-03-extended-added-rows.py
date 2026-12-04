"""Description only, written after the registered result of ``only-size-extended`` was read.

Are the market values of the member-months the extended build adds plausible, and where do they sit
in their month? Reads ``cache/v2_metrics`` and ``cache/v2_metrics_extended`` (gitignored); writes the
JSON beside this file. It decides nothing and no threshold was looked at through it.

    python research/measurements/2026-12-03-extended-added-rows.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import backtest_v2 as v2
cur_dir, ext_dir = v2.METRICS_DIR, v2.EXTENDED_METRICS_DIR
rows = []
for f in sorted(ext_dir.glob("20*.parquet")):
    e = pd.read_parquet(f); c = pd.read_parquet(cur_dir / f.name, columns=["Ticker"])
    e["added"] = ~e["Ticker"].isin(c["Ticker"]); e["month"] = f.stem
    e["mc"] = np.exp(-e["size_log_mcap"])          # the metric is minus the log of market value
    e["size_pct"] = e["mc"].rank(pct=True)
    rows.append(e[["Ticker", "month", "added", "mc", "size_pct", "Sector"]])
d = pd.concat(rows)
a, k = d[d.added], d[~d.added]
out = {"added_rows": int(len(a)), "kept_rows": int(len(k)),
       "added_with_market_value": int(a.mc.notna().sum()),
       "added_under_100m": int((a.mc < 1e8).sum()), "added_over_1tn": int((a.mc > 1e12).sum()),
       "median_market_value_bn": {"added": round(float(a.mc.median() / 1e9), 2), "current": round(float(k.mc.median() / 1e9), 2)},
       "added_mean_size_percentile_in_month": round(float(a.size_pct.mean()), 3),
       "added_share_in_smallest_fifth": round(float((a.size_pct <= 0.2).mean()), 3),
       "added_share_in_largest_fifth": round(float((a.size_pct > 0.8).mean()), 3),
       "smallest_added": a.nsmallest(5, "mc")[["Ticker", "month", "mc"]].assign(mc=lambda x: (x.mc / 1e9).round(3)).values.tolist(),
       "largest_added": a.nlargest(5, "mc")[["Ticker", "month", "mc"]].assign(mc=lambda x: (x.mc / 1e9).round(1)).values.tolist()}
OUT = Path(__file__).with_suffix(".json")
OUT.write_text(json.dumps(out, indent=1) + chr(10), encoding="utf-8")
print(json.dumps(out, indent=1))
