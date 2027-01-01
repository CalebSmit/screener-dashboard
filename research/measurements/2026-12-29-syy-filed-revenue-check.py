"""SYY's filed revenue from today's cache, beside the 2026-12-25 run's (the last before it left).

Prints ``filed_revenue.revenue_for`` for SYY as of 2026-12-29 and the same fields from run
``74f54b93ca8d``'s ``00_filed_revenue.parquet`` (2026-12-25), which read Sysco Corp's facts before
the ticker moved. Equal figures mean the predecessor rows restore what the page had. Read-only.
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import filed_revenue as fr  # noqa: E402

now = fr.revenue_for(["SYY"], pd.Timestamp("2026-12-29")).get("SYY") or {}
old_path = ROOT / "runs" / "74f54b93ca8d" / "00_filed_revenue.parquet"
old = {}
if old_path.exists():
    df = pd.read_parquet(old_path)
    old = df[df["Ticker"] == "SYY"].iloc[0].to_dict() if (df["Ticker"] == "SYY").any() else {}
keys = sorted(set(now) | (set(old) - {"Ticker"}))
same = 0
for k in keys:
    a, b = old.get(k), now.get(k)
    eq = a == b or (isinstance(a, float) and isinstance(b, float) and abs(a - b) <= 1e-9 * max(1, abs(a)))
    same += bool(eq)
    print(f"  {k:32s} 12-25 {a!s:>24s}   today {b!s:>24s}  {'' if eq else '<- differs'}")
print(f"{same} of {len(keys)} fields equal")
