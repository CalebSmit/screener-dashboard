"""Does the filed fiscal year the new rule reads match what Yahoo itself served for that year?
(2026-12-30 13:00, the decision in research/2026-12-30-filed-and-yahoo-fiscal-years.md.)

The last archived run before Yahoo stopped serving revenue (2026-12-07) holds Yahoo's own
`totalRevenue_annual` / `_prior`. For each of the 18 stocks whose years differ, compare that with the
filed revenue for (a) the year the rule now reads and (b) the latest filed year it read before, both
as the filings stood on 2026-12-30. Also: is Yahoo's `_ni_a0` the same on 12-07 and on 12-30 (its
annual statement has not moved on since)?

    python research/measurements/2026-12-30-aligned-year-against-yahoo.py
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import filed_revenue as fr  # noqa: E402

ARCH = Path.home() / "AppData" / "Local" / "ScreenerArchive"
y07 = pd.read_parquet(ARCH / "2026-12-07_d6b47dd892a7" / "00_raw_fetch.parquet").set_index("Ticker")
y30 = pd.read_parquet(ARCH / "2026-12-30_9d7c659fdf20" / "00_raw_fetch.parquet").set_index("Ticker")
facts = fr.load_facts()
AS_OF = pd.Timestamp("2026-12-30")
# Yahoo's annual column on 2026-12-30 (2026-12-30-yahoo-annual-column-dates.py --all)
ENDS = {"A": "2025-10-31", "ADI": "2025-10-31", "AMAT": "2025-10-31", "AVGO": "2025-10-31",
        "BDX": "2025-09-30", "CIEN": "2025-10-31", "COO": "2025-10-31", "COR": "2025-09-30",
        "DE": "2025-10-31", "HPE": "2025-10-31", "HPQ": "2025-10-31", "HRL": "2025-10-31",
        "J": "2025-09-30", "KEYS": "2025-10-31", "NDSN": "2025-10-31", "RJF": "2025-09-30",
        "SNPS": "2025-10-31", "CLX": "2026-06-30"}


def pct(a, b):
    return f"{100 * (a / b - 1):+.2f}%" if pd.notna(a) and pd.notna(b) and b else "n/a"


worst_aligned, worst_latest = 0.0, 0.0
for t, end in ENDS.items():
    g = facts[facts["ticker"] == t]
    new = fr.revenue_fields(g, AS_OF, end)
    old = fr.revenue_fields(g, AS_OF)
    ya, yp = y07.at[t, "totalRevenue_annual"], y07.at[t, "totalRevenue_annual_prior"]
    ni_same = y07.at[t, "_ni_a0"] == y30.at[t, "_ni_a0"]
    a = new.get("totalRevenue_annual")
    print(f"{t:5s} read {new.get('_fy_read')} (latest {new.get('_fy_filed_latest')}): "
          f"aligned vs Yahoo 12-07 {pct(a, ya)}, prior {pct(new.get('totalRevenue_annual_prior'), yp)}; "
          f"latest-year vs Yahoo 12-07 {pct(old.get('totalRevenue_annual'), ya)}; "
          f"Yahoo _ni_a0 unchanged 12-07 -> 12-30: {ni_same}")
    if pd.notna(a) and pd.notna(ya) and ya:
        worst_aligned = max(worst_aligned, abs(a / ya - 1))
        worst_latest = max(worst_latest, abs(old["totalRevenue_annual"] / ya - 1))
print(f"largest gap to Yahoo's own figure: aligned {100 * worst_aligned:.2f}%, latest {100 * worst_latest:.2f}%")
