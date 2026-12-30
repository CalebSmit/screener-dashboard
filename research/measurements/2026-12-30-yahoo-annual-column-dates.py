"""Which fiscal year are Yahoo's annual income-statement lines on, against the filed fiscal year the
revenue reader uses? (2026-12-30 13:00, deciding research/2026-12-30-filed-and-yahoo-fiscal-years.md.)

For each ticker: Yahoo's annual column dates (and which are populated), and the filed latest fiscal
year (`filed_revenue.revenue_fields` reads it as `fy0`) from the run's own facts cache. Reads Yahoo
live, so its output is a dated observation, not a reproducible number.

    python research/measurements/2026-12-30-yahoo-annual-column-dates.py [TICKER ...]
"""
import sys
from pathlib import Path

import pandas as pd
import yfinance as yf

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import filed_revenue as fr  # noqa: E402

AS_OF = pd.Timestamp("2026-12-30")
ALL = sys.argv[1:] == ["--all"]
if ALL:
    import json
    tickers = json.loads((Path(__file__).resolve().parents[2] / "sp500_tickers.json").read_text())
    tickers = [t if isinstance(t, str) else t.get("ticker") or t.get("Ticker") for t in tickers]
else:
    tickers = sys.argv[1:] or ["CLX", "ADBE", "CCL", "LEN", "FERG", "SKYD", "AAPL", "JPM"]
facts = fr.load_facts()


def one(t):
    try:
        f = yf.Ticker(t).financials
    except Exception as e:  # a failed fetch is reported, not guessed
        return t, None, None, None, f"fetch failed: {type(e).__name__}"
    pop = [c for c in f.columns if f[c].notna().sum() > 5] if f is not None and not f.empty else []
    yahoo = str(pop[0].date()) if pop else None
    g = facts[facts["ticker"] == t]
    fy0 = None
    if not g.empty:
        F = fr._Company(g, AS_OF)
        e = F.latest_end(("net_income", "revenue"), 340, 380, annual_report=True)
        fy0 = str(e.date()) if e is not None else None
    gap = (pd.Timestamp(yahoo) - pd.Timestamp(fy0)).days if yahoo and fy0 else None
    cols = [str(c.date()) for c in f.columns] if f is not None else []
    return t, yahoo, fy0, gap, cols


if ALL:
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(4) as ex:
        rows = list(ex.map(one, tickers))
    off = [r for r in rows if r[3] is not None and abs(r[3]) > fr.TOL.days]
    unknown = [r[0] for r in rows if r[3] is None]
    print(f"{len(rows)} tickers; {len(rows) - len(unknown)} with both dates; "
          f"{len(off)} differ by more than {fr.TOL.days} days")
    for r in sorted(off):
        print(f"  {r[0]:6s} yahoo_annual={r[1]} filed_fy={r[2]} yahoo_minus_filed_days={r[3]}")
    print("no comparison (no Yahoo annual or no filed fiscal year):", sorted(unknown))
else:
    for t in tickers:
        t, yahoo, fy0, gap, cols = one(t)
        print(f"{t:6s} yahoo_annual={yahoo} filed_fy={fy0} yahoo_minus_filed_days={gap} cols={cols}")
