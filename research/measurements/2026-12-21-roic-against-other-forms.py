"""How the screener's `roic` relates to the other forms of profitability, on one run's own inputs.

Read-only measurement for research/2026-12-21-the-form-of-profitability.md (section 6).

Reads the newest complete run in runs/ (01_raw_metrics + 00_raw_fetch). Non-financial stocks only
(the bank profile weights neither roic nor gross profit). Forms computed from the run's own fetch:

  roic       the scored metric (NOPAT / invested capital, IC floored at 10% of total assets)
  gp_at      the scored gross_profit_assets
  ebit_at    LTM EBIT / total assets           (operating profitability's nearest neighbour here;
                                                Ball et al. 2015 subtract SG&A ex-R&D from GP, the
                                                fetch carries no R&D line, so EBIT stands in)
  ocf_at     LTM operating cash flow / total assets (a cash-based neighbour; GAAP OCF is after
                                                interest and tax, unlike Ball et al.'s 2016 measure)
  accruals   the scored metric (sign as scored)

Prints Spearman correlations within GICS sector (each sector's ranks, pooled), and how many stocks
had their invested capital floored - for those, roic is a scaled NOPAT / assets.
Run: python research/measurements/2026-12-21-roic-against-other-forms.py
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).with_suffix(".json")


def newest_complete_run() -> Path:
    runs = [p for p in (ROOT / "runs").iterdir()
            if (p / "01_raw_metrics.parquet").exists() and (p / "00_raw_fetch.parquet").exists()]
    return max(runs, key=lambda p: (p / "01_raw_metrics.parquet").stat().st_mtime)


def main() -> None:
    run = newest_complete_run()
    m = pd.read_parquet(run / "01_raw_metrics.parquet").set_index("Ticker")
    f = pd.read_parquet(run / "00_raw_fetch.parquet")
    f = f.set_index("ticker" if "ticker" in f.columns else "Ticker")
    df = m[["Sector", "roic", "gross_profit_assets", "accruals", "_roic_ic_floored"]].join(
        f[["ebit", "operatingCashFlow", "totalAssets"]], how="left")
    df = df[df["Sector"] != "Financials"].copy()
    ta = df["totalAssets"].where(df["totalAssets"] > 0)
    df["ebit_at"] = df["ebit"] / ta
    df["ocf_at"] = df["operatingCashFlow"] / ta
    cols = ["roic", "gross_profit_assets", "ebit_at", "ocf_at", "accruals"]
    ranked = df.groupby("Sector")[cols].rank(pct=True)
    c = ranked.corr(method="spearman").round(2)
    n_all = int(df["roic"].notna().sum())
    floored = int(df["_roic_ic_floored"].fillna(False).astype(bool).sum())
    print(f"run {run.name}: {len(df)} non-financial stocks, roic present for {n_all}")
    print(f"invested capital floored at 10% of assets: {floored}")
    print("\nWithin-sector Spearman correlations")
    print(c.to_string())
    out = {"run": run.name, "n_nonfin": len(df), "roic_present": n_all, "ic_floored": floored,
           "corr_within_sector": c.to_dict()}
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"\nwrote {OUT.name}")


if __name__ == "__main__":
    main()
