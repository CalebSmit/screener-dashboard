"""The corrected track record, recomputed without calling ``track_record.build`` or ``run_basket``.

Reads the snapshots' own ranks and the price cache, compounds each list's equal-weight buy-and-hold
from its entry close to the next list's entry close, and prints the result beside the record's.
Then lists every one-day move over 25% in a stock a basket held: a mixed-basis series shows up here.
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
rec = json.loads((ROOT / "data" / "track_record.json").read_text(encoding="utf-8"))
px = pd.read_parquet(ROOT / "data" / "track" / "prices.parquet")
px = px[px.index >= "2026-02-20"].ffill()
end = rec["end"]
tot = {"top": 1.0, "q1": 1.0, "q5": 1.0}
held = {}
for p in rec["periods"]:
    f = sorted((ROOT / "improvement" / "snapshots").glob(p["date"] + "_*.parquet"))[-1]
    s = pd.read_parquet(f, columns=["Ticker", "Rank"]).dropna().sort_values("Rank")["Ticker"].tolist()
    n = int(round(len(s) * 0.2))
    for k, names in (("top", s[:25]), ("q1", s[:n]), ("q5", s[-n:])):
        a, b = px.loc[p["entry"]], px.loc[min(p["exit"], end)]
        r = [(b[t] / a[t]) for t in names if t in px.columns and a[t] == a[t] and b[t] == b[t]]
        tot[k] *= sum(r) / len(r)
        held.setdefault(p["entry"], set()).update(names if k != "q5" else names)
for k in tot:
    print(k, "independent", round(tot[k] - 1, 5), " record", rec["total"][k])
print("(names the source no longer serves are dropped here and filled there, so q1/q5 may differ slightly)")
big = px.pct_change(fill_method=None)
big = big[[t for t in big.columns if any(t in v for v in held.values())]].stack()
print(big[big.abs() > 0.25].round(3).to_string())
