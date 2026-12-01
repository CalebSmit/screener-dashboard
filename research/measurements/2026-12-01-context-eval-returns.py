"""How far the context record's forward returns (two logs' closes divided) are from one adjusted download.

Read-only. Written before context_eval.forward_returns existed, so it recomputes both by hand.
Prices: data/track/prices.parquet, rebuilt whole on every run since 2026-12-01.
Run: python research/measurements/2026-12-01-context-eval-returns.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
px = pd.read_parquet(ROOT / "data/track/prices.parquet")
logs = {f.stem: pd.read_parquet(f).set_index("Ticker") for f in sorted((ROOT / "data/context_log").glob("*.parquet"))}
dates = sorted(logs)
print("log -> session its closes are dated on; stocks dated otherwise; stocks with no close")
for d in dates:
    s = logs[d]["_ctx_last_date"].dropna().astype(str)
    m = s.mode().iloc[0]
    off = s[s != m]
    print(" ", d, m, len(off), dict(off.value_counts()), int(logs[d]["_ctx_last_close"].isna().sum()))
print("\nstart -> end: stocks with both; returns apart by > 2pp, > 10pp; in logs but unpriced; rank corr of the two")
worst = {}
for d in dates:
    f = next((x for x in dates if 30 <= (pd.Timestamp(x) - pd.Timestamp(d)).days <= 40), None)
    if f is None:
        continue
    s0 = pd.Timestamp(logs[d]["_ctx_last_date"].dropna().mode().iloc[0])
    s1 = pd.Timestamp(logs[f]["_ctx_last_date"].dropna().mode().iloc[0])
    old = (logs[f]["_ctx_last_close"] / logs[d]["_ctx_last_close"] - 1).dropna()
    if s0 not in px.index or s1 not in px.index:
        print(" ", d, f, "SESSION NOT IN PANEL", s0, s1)
        continue
    new = (px.loc[s1] / px.loc[s0] - 1).reindex(old.index)
    gap = (old - new).dropna()
    print(" ", d, "->", f, f"({s0.date()} -> {s1.date()})", len(gap), int((gap.abs() > .02).sum()), int((gap.abs() > .10).sum()),
          list(new.index[new.isna()]), round(old.rank().corr(new.rank()), 5))
    for t, g in gap[gap.abs() > .02].items():
        worst.setdefault(t, []).append((d, f, round(g, 4)))
for t, v in sorted(worst.items(), key=lambda kv: -max(abs(x[2]) for x in kv[1])):
    print("  ", t, len(v), v[:2])
