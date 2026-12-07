"""Does backtest v2 score net_debt_to_ebitda, and how much does it overlap profitability there?

Research note: research/2026-12-07-what-is-quality-for.md section 8 (the registered experiment).
Checked BEFORE registering `drop-leverage`, so the experiment cannot be void the way
`sector-relative-composite` was (a switch that changed nothing). Reads only the cached monthly
metric frames (no returns, no IC): per month, the share of stocks with a value for each Quality
metric, and the within-sector Spearman correlation of net_debt_to_ebitda with roic and
gross_profit_assets (signs as stored: low net debt/EBITDA is good, so a profitability twin shows as
a NEGATIVE correlation with the raw ratio).

Run: python research/measurements/2026-12-07-v2-leverage-coverage.py
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "cache" / "v2_metrics"
OUT = Path(__file__).with_suffix(".json")
QUALITY = ["roic", "gross_profit_assets", "net_debt_to_ebitda", "piotroski_f_score",
           "accruals", "beneish_m_score"]


def main() -> int:
    files = sorted(CACHE.glob("*.parquet"))
    cover = {m: [] for m in QUALITY}
    rho = {"roic": [], "gross_profit_assets": []}
    n_rows = []
    for f in files:
        df = pd.read_parquet(f)
        n_rows.append(len(df))
        for m in QUALITY:
            cover[m].append(float(df[m].notna().mean()) if m in df.columns else None)
        if "net_debt_to_ebitda" in df.columns and "Sector" in df.columns:
            for other in rho:
                if other not in df.columns:
                    continue
                num = den = 0.0
                for _, g in df.groupby("Sector"):
                    x = g[["net_debt_to_ebitda", other]].dropna()
                    if len(x) < 8:
                        continue
                    c = x["net_debt_to_ebitda"].rank().corr(x[other].rank())
                    if pd.notna(c):
                        num += c * len(x)
                        den += len(x)
                if den:
                    rho[other].append(num / den)

    def summary(v):
        v = [x for x in v if x is not None]
        if not v:
            return None
        s = pd.Series(v)
        return {"months": len(v), "mean": round(s.mean(), 3), "min": round(s.min(), 3),
                "max": round(s.max(), 3)}

    out = {
        "months": len(files), "first": files[0].stem, "last": files[-1].stem,
        "median_rows": int(pd.Series(n_rows).median()),
        "coverage_share": {m: summary(v) for m, v in cover.items()},
        "within_sector_spearman_raw_ndebt_vs": {k: summary(v) for k, v in rho.items()},
    }
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
