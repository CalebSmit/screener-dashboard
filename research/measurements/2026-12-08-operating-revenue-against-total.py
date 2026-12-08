"""Is Yahoo's "Operating Revenue" row the same figure as the "Total Revenue" row it stopped returning?

2026-12-08, owner-run. The 02:00 run was refused by `check_run_health`: revenue_growth, revenue_cagr_3yr,
ev_sales and beneish_m_score were available for 0 of 497 stocks. Cause: Yahoo's income statements (annual
and quarterly, through yfinance 0.2.66) carry no "Total Revenue" row tonight - only "Operating Revenue".
Every other input arrived. `factor_engine` reads revenue by the label "Total Revenue" in ten places.

The question a fallback rests on: where the source omits "Total Revenue", is "Operating Revenue" the same
number? Yesterday's raw fetch (run d6b47dd892a7, 2026-12-07) kept what the engine read from "Total Revenue"
for every stock, so today's "Operating Revenue" can be marked against it, period for period.

THE CRITERION, WRITTEN BEFORE THE FIRST COMPARISON WAS RUN (do not edit after):

  A fallback to "Operating Revenue" is sound only if, among stocks with both figures,
    (1) the latest fiscal year,  (2) the year before,  (3) three years before,  and
    (4) the sum of the latest four quarters against yesterday's trailing-twelve-month revenue
  each agree within 0.5% for at least 98% of stocks.
  A GICS sector in which any of the four is under 90% is excluded from the fallback by name and stays
  missing. If (1)-(3) pass and (4) fails, the fallback is for the annual statement only.
  If the criterion fails, no fallback is built: the run stays refused and the gap is stated.

(4) is expected to be the loosest: yesterday's trailing figure was built by `_stmt_val_ltm`, which rolls a
partial year forward where a quarter is missing, and a company that reported between the two runs has a
different latest quarter. A stock outside 0.5% on (4) alone is listed with both figures, not explained away.

It computes no return and no information coefficient. Free data only (Yahoo, the screener's own source).
Run: python research/measurements/2026-12-08-operating-revenue-against-total.py
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).with_suffix(".json")
YESTERDAY = ROOT / "runs" / "d6b47dd892a7" / "00_raw_fetch.parquet"
TONIGHT = ROOT / "runs" / "920a82ef32fd" / "00_raw_fetch.parquet"
TOL, NEED, SECTOR_FLOOR = 0.005, 0.98, 0.90


def row(stmt, label):
    """The first row with exactly this label, as floats by column position; None if the row is absent."""
    if stmt is None or getattr(stmt, "empty", True) or label not in stmt.index:
        return None
    r = stmt.loc[label]
    if isinstance(r, pd.DataFrame):
        r = r.iloc[0]
    return [float(v) if pd.notna(v) else None for v in r.tolist()]


def pull(ticker):
    import yfinance as yf
    out = {"ticker": ticker}
    for attempt in range(3):
        try:
            t = yf.Ticker(ticker.replace(".", "-"))
            a, q = t.financials, t.quarterly_financials
            out.update(annual_op=row(a, "Operating Revenue"), annual_total=row(a, "Total Revenue"),
                       q_op=row(q, "Operating Revenue"), q_total=row(q, "Total Revenue"),
                       annual_rows=0 if a is None else int(a.shape[0]), q_rows=0 if q is None else int(q.shape[0]))
            if out["annual_rows"] or out["q_rows"]:
                return out
        except Exception as exc:  # noqa: BLE001 - a failed pull is recorded, never guessed at
            out["error"] = f"{type(exc).__name__}: {exc}"[:160]
        time.sleep(1.5 * (attempt + 1))
    return out


def agree(a, b):
    if a is None or b is None or not np.isfinite(a) or not np.isfinite(b) or b == 0:
        return None
    return abs(a - b) / abs(b) <= TOL


def main():
    warnings.filterwarnings("ignore")
    old = pd.read_parquet(YESTERDAY)
    tick = "Ticker" if "Ticker" in old.columns else "ticker"
    sector = next((c for c in ("_gics_sector", "Sector", "sector") if c in old.columns), None)
    old = old.set_index(tick)
    tickers = list(old.index)
    with ThreadPoolExecutor(max_workers=5) as ex:
        pulled = list(ex.map(pull, tickers))

    def col(v, i):
        return None if not v or len(v) <= i else v[i]

    checks = {"1_latest_year": ("annual_op", 0, "totalRevenue_annual"),
              "2_year_before": ("annual_op", 1, "totalRevenue_annual_prior"),
              "3_three_years_before": ("annual_op", 3, "totalRevenue_3yr_ago")}
    rows = []
    for p in pulled:
        t = p["ticker"]
        o = old.loc[t]
        r = {"ticker": t, "sector": None if sector is None else o.get(sector), "has_total_today": bool(p.get("annual_total") or p.get("q_total")),
             "has_operating_today": bool(p.get("annual_op") or p.get("q_op")), "error": p.get("error")}
        for name, (key, i, oldcol) in checks.items():
            new, was = col(p.get(key), i), o.get(oldcol)
            was = None if was is None or pd.isna(was) else float(was)
            r[name] = {"operating_today": new, "total_yesterday": was, "agrees": agree(new, was)}
        q = p.get("q_op") or []
        four = q[:4]
        ltm = sum(four) if len(four) == 4 and all(v is not None for v in four) else None
        was = o.get("totalRevenue")
        was = None if was is None or pd.isna(was) else float(was)
        r["4_trailing_twelve_months"] = {"operating_today": ltm, "total_yesterday": was, "agrees": agree(ltm, was)}
        rows.append(r)

    names = list(checks) + ["4_trailing_twelve_months"]
    summary, by_sector, outside = {}, {}, {}
    for n in names:
        judged = [r for r in rows if r[n]["agrees"] is not None]
        ok = [r for r in judged if r[n]["agrees"]]
        summary[n] = {"compared": len(judged), "within_0.5pct": len(ok), "share": round(len(ok) / len(judged), 5) if judged else None,
                      "passes": bool(judged) and len(ok) / len(judged) >= NEED}
        outside[n] = [{"ticker": r["ticker"], "sector": r["sector"], "operating_today": r[n]["operating_today"],
                       "total_yesterday": r[n]["total_yesterday"],
                       "ratio": round(r[n]["operating_today"] / r[n]["total_yesterday"], 4)} for r in judged if not r[n]["agrees"]]
        for s in sorted({r["sector"] for r in judged if r["sector"]}):
            j = [r for r in judged if r["sector"] == s]
            by_sector.setdefault(s, {})[n] = {"compared": len(j), "share": round(sum(1 for r in j if r[n]["agrees"]) / len(j), 4)}
    excluded = sorted(s for s, d in by_sector.items() if any(v["share"] < SECTOR_FLOOR for v in d.values()))
    annual_ok = all(summary[n]["passes"] for n in list(checks))
    result = {
        "as_of": "2026-12-08", "yesterday_run": "d6b47dd892a7", "tolerance": TOL, "needed_share": NEED, "sector_floor": SECTOR_FLOOR,
        "stocks": len(rows), "pull_errors": sum(1 for r in rows if r["error"] and not r["has_operating_today"]),
        "stocks_with_total_revenue_row_today": sum(1 for r in rows if r["has_total_today"]),
        "stocks_with_operating_revenue_row_today": sum(1 for r in rows if r["has_operating_today"]),
        "summary": summary, "by_sector": by_sector, "sectors_under_the_floor": excluded,
        "verdict": ("all four pass" if annual_ok and summary[names[3]]["passes"] else
                    "annual passes, trailing does not: annual-statement fallback only" if annual_ok else "criterion fails: no fallback"),
        "outside_tolerance": outside,
    }
    OUT.write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("stocks", "pull_errors", "stocks_with_total_revenue_row_today",
                                             "stocks_with_operating_revenue_row_today", "summary", "sectors_under_the_floor", "verdict")}, indent=1))
    for n in names:
        print(n, "outside:", [(o["ticker"], o["ratio"]) for o in outside[n]][:40])
    return 0


if __name__ == "__main__":
    sys.exit(main())
