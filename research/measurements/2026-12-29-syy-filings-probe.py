"""Why the 2026-12-29 run found no SEC filings for SYY (and now does for LNG, ROIV).

Prints what the SEC facts cache holds for each ticker: its CIK mapping, row counts by form, and the
newest end date per form. Read-only.
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

TICKERS = sys.argv[1:] or ["SYY", "LNG", "ROIV", "KO"]

pit = ROOT / "data" / "sec" / "pit"
for p in sorted(pit.glob("*.parquet")):
    print(p.name, f"{p.stat().st_size/1e6:.1f} MB", pd.Timestamp(p.stat().st_mtime, unit="s"))

facts = pd.read_parquet(pit / "facts.parquet")
print("facts columns:", list(facts.columns))
key = "ticker" if "ticker" in facts.columns else None
print("key:", key)
for t in TICKERS:
    sub = facts[facts[key] == t] if key else facts.iloc[0:0]
    print(f"\n{t}: {len(sub)} rows")
    if len(sub):
        for c in ("cik", "form"):
            if c in sub.columns:
                print(" ", c, sub[c].value_counts().head(6).to_dict())
        if "end" in sub.columns and "form" in sub.columns:
            print("  newest end per form:", sub.groupby("form")["end"].max().to_dict())
