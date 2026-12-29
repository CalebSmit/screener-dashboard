"""XOM's filed revenue from today's cache, after its predecessor registrant's facts were installed.

Prints ``filed_revenue.revenue_for`` for XOM as of 2026-12-29, and checks it against the figures
research/2026-12-22-xom-revenue-under-its-former-registrant.md section 2 measured by another route
(backtest v2's predecessor side file): FY2025 $332.238B, twelve months to 2026-09-30 $396.627B.
Also prints SYY's, so the 06:00 repair is seen unchanged. Read-only.
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import filed_revenue as fr  # noqa: E402

got = fr.revenue_for(["XOM", "SYY"], pd.Timestamp("2026-12-29"))
for t in ("XOM", "SYY"):
    print(f"\n{t}:")
    for k, v in sorted((got.get(t) or {}).items()):
        print(f"  {k:32s} {v}")
x = got.get("XOM") or {}
nums = [v for v in x.values() if isinstance(v, (int, float))]
for want in (332.238e9, 396.627e9):
    hit = [v for v in nums if abs(v - want) < 0.0005e9]
    print(f"\nXOM {want/1e9:.3f}B (12-22 note): {'found' if hit else 'NOT FOUND'}")
