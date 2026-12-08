"""Is the "totalRevenue" Yahoo still serves through its quoteSummary endpoint the same figure as the
"Total Revenue" statement row it stopped serving on 2026-12-08?

2026-12-08, 06:00 code session. The 02:00 run was refused because Yahoo's fundamentals-timeseries
endpoint (what yfinance 0.2.66's `financials` / `quarterly_financials` read) returned no Total Revenue
series; at 06:10 it still returned none (AAPL, MAR, MRNA, JPM). The owner-run session measured
"Operating Revenue" as a stand-in and refused it (86%,
research/2026-12-08-yahoo-stopped-returning-total-revenue.md). Its section 5 lists other routes; this
measures one it did not: the same provider's older quoteSummary modules `incomeStatementHistory`
(four fiscal years) and `incomeStatementHistoryQuarterly` (four quarters), which at 06:15 still carried
`totalRevenue` for Apple equal to the missing figures (FY2026 478.834bn).

THE CRITERION, WRITTEN BEFORE THE FIRST COMPARISON OVER THE UNIVERSE WAS RUN (do not edit after).
It is the refused note's criterion, unchanged, so the two routes are judged by the same bar:

  A fallback to quoteSummary's totalRevenue is sound only if, among stocks with both figures,
    (1) the latest fiscal year,  (2) the year before,  (3) three years before,  and
    (4) the sum of the latest four quarters against yesterday's trailing-twelve-month revenue
  each agree within 0.5% for at least 98% of stocks.
  A GICS sector in which any of the four is under 90% is excluded from the fallback by name.
  If (1)-(3) pass and (4) fails, the fallback is for the annual statement only.
  If the criterion fails, no fallback is built.

Stated in advance, not part of the pass mark: quoteSummary carries four quarters, the timeseries
carried five or more, so the same-quarter-a-year-earlier revenue growth (`_rev_q4`) cannot be formed
from it, and `revenue_growth` falls back to its existing annual basis (`_revg_basis = "annual"`). The
script counts how many stocks had the quarter basis yesterday - that is how many would change basis.

It computes no return and no information coefficient. Free data only (Yahoo, the screener's own source).
Run: python research/measurements/2026-12-08-quotesummary-total-revenue.py
"""
from __future__ import annotations

import json
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).with_suffix(".json")
YESTERDAY = ROOT / "runs" / "d6b47dd892a7" / "00_raw_fetch.parquet"
TOL, NEED, SECTOR_FLOOR = 0.005, 0.98, 0.90
URL = "https://query2.finance.yahoo.com/v10/finance/quoteSummary/{t}"
MODULES = "incomeStatementHistory,incomeStatementHistoryQuarterly"


def _series(block, key):
    out = []
    for s in (block or {}).get(key, []) or []:
        end = (s.get("endDate") or {}).get("raw")
        rev = (s.get("totalRevenue") or {}).get("raw")
        if end is not None:
            out.append((pd.Timestamp(end, unit="s").date().isoformat(), None if rev is None else float(rev)))
    out.sort(reverse=True)
    return out


def pull(ticker):
    import yfinance as yf
    sym = ticker.replace(".", "-")
    out = {"ticker": ticker}
    for attempt in range(3):
        try:
            t = yf.Ticker(sym)
            j = t._data.get_raw_json(URL.format(t=sym), params={"modules": MODULES, "formatted": "false"})
            r = j["quoteSummary"]["result"][0]
            out["annual"] = _series(r.get("incomeStatementHistory"), "incomeStatementHistory")
            out["quarterly"] = _series(r.get("incomeStatementHistoryQuarterly"), "incomeStatementHistory")
            out.pop("error", None)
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

    def val(series, i):
        vals = [v for _, v in series if v is not None]
        return vals[i] if len(vals) > i else None

    checks = {"1_latest_year": ("annual", 0, "totalRevenue_annual"),
              "2_year_before": ("annual", 1, "totalRevenue_annual_prior"),
              "3_three_years_before": ("annual", 3, "totalRevenue_3yr_ago")}
    rows = []
    for p in pulled:
        t = p["ticker"]
        o = old.loc[t]
        r = {"ticker": t, "sector": None if sector is None else o.get(sector), "error": p.get("error"),
             "quarter_basis_yesterday": bool(pd.notna(o.get("_rev_q4", np.nan)))}
        for name, (key, i, oldcol) in checks.items():
            new, was = val(p.get(key) or [], i), o.get(oldcol)
            was = None if was is None or pd.isna(was) else float(was)
            r[name] = {"quotesummary": new, "yesterday": was, "agrees": agree(new, was)}
        q = [v for _, v in (p.get("quarterly") or [])][:4]
        ltm = sum(q) if len(q) == 4 and all(v is not None for v in q) else None
        was = o.get("totalRevenue")
        was = None if was is None or pd.isna(was) else float(was)
        r["4_trailing_twelve_months"] = {"quotesummary": ltm, "yesterday": was, "agrees": agree(ltm, was)}
        rows.append(r)

    names = list(checks) + ["4_trailing_twelve_months"]
    summary, by_sector, outside = {}, {}, {}
    for n in names:
        judged = [r for r in rows if r[n]["agrees"] is not None]
        ok = [r for r in judged if r[n]["agrees"]]
        share = len(ok) / len(judged) if judged else 0.0
        summary[n] = {"compared": len(judged), "within": len(ok), "share": round(share, 4), "passes": share >= NEED}
        outside[n] = [{"ticker": r["ticker"], **r[n]} for r in judged if not r[n]["agrees"]]
        secs = {}
        for r in judged:
            secs.setdefault(r["sector"], []).append(bool(r[n]["agrees"]))
        by_sector[n] = {str(s): round(sum(v) / len(v), 4) for s, v in secs.items()}
    under = sorted({s for n in names for s, v in by_sector[n].items() if v < SECTOR_FLOOR})
    result = {
        "criterion": "each of 1-4 within 0.5% for >= 98% of stocks; a sector under 90% on any is excluded",
        "summary": summary,
        "passes_annual": all(summary[n]["passes"] for n in list(checks)),
        "passes_all": all(summary[n]["passes"] for n in names),
        "sectors_under_floor": under,
        "by_sector": by_sector,
        "pull_errors": [r["ticker"] for r in rows if r["error"]],
        "no_quarters": [p["ticker"] for p in pulled if not p.get("quarterly")],
        "quarter_basis_yesterday": sum(r["quarter_basis_yesterday"] for r in rows),
        "stocks": len(rows),
        "outside": outside,
    }
    OUT.write_text(json.dumps(result, indent=1, default=str))
    print(json.dumps({k: v for k, v in result.items() if k not in ("by_sector", "outside")}, indent=1))
    for n in names:
        print(n, [(x["ticker"], x["quotesummary"], x["yesterday"]) for x in outside[n]][:12])


if __name__ == "__main__":
    main()
