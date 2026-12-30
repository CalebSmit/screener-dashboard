"""Why the filed-revenue reader finds no twelve-month revenue for a stock it finds quarters and a year for.

Synthesis 2026-12-30. CLX, FERG and SKYD have a fiscal-year revenue and (CLX, FERG) both quarters in
the run's `00_filed_revenue`, but `totalRevenue` (the twelve months, which EV/sales divides by) is
empty. The reader's rule (`filed_revenue._Company._ttm1`): a fiscal year ending at the latest quarter,
else year-to-date + prior fiscal year - prior year-to-date. This prints, per stock, each revenue
concept's facts around the latest quarter so the step that fails can be read.

    python research/measurements/2026-12-30-why-no-twelve-months.py [TICKER ...]

Read-only; reads data/sec/pit/facts.parquet as of today.
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import filed_revenue as FR  # noqa: E402


def main(tickers):
    facts = pd.read_parquet(FR.FACTS_PATH)
    key = "ticker" if "ticker" in facts.columns else "Ticker"
    as_of = pd.Timestamp("2026-12-30")
    for t in tickers:
        f = facts[facts[key] == t]
        F = FR._Company(f, as_of)
        q0 = F.latest_end(("net_income", "revenue", "ocf"), 80, 380)
        fy0 = F.latest_end(("net_income", "revenue"), 340, 380, annual_report=True)
        print(f"\n=== {t}: rows {len(f)}, latest quarter end {q0}, latest fiscal year end {fy0}")
        print("   ttm per concept:", {c: F._ttm1(c, q0) for c in FR.REVENUE if c in F._by})
        print("   ttm family     :", F._ttm1("@revenue", q0))
        for c in FR.REVENUE:
            g = F._by.get(c)
            if g is None:
                continue
            g = g[g["end"] >= q0 - pd.Timedelta(days=800)]
            print(f"   -- {c}")
            for _, r in g.sort_values(["end", "days"]).iterrows():
                print(f"      {r['start'].date() if pd.notna(r['start']) else None} -> {r['end'].date()}"
                      f"  {int(r['days']) if pd.notna(r['days']) else '-':>4} d  {r['form']:6s}"
                      f"  filed {r['filed'].date()}  {r['val']:,.0f}")


if __name__ == "__main__":
    main(sys.argv[1:] or ["CLX", "FERG", "SKYD"])
