"""Is the track record's incremental price cache the series the source serves today?

``track_record.load_prices`` re-downloads only the last week of *dividend-adjusted* closes. An
adjusted close is restated all the way back on every dividend and split, so rows cached before one
and rows fetched after it are on two bases. Compares the cache's daily returns with a fresh
download's. One batch price request; writes nothing but the fresh copy named on the command line.
Usage: python research/measurements/2026-12-01-track-cache-vs-fresh.py [fresh.parquet to write or reuse]
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import track_record as tr  # noqa: E402

cached = pd.read_parquet(tr.PRICE_CACHE)
keep = Path(sys.argv[1]) if len(sys.argv) > 1 else None
if keep and keep.exists():
    fresh = pd.read_parquet(keep)
else:
    import yfinance as yf
    fresh = yf.download(list(cached.columns), start="2026-02-19", end="2026-12-01", auto_adjust=True,
                        progress=False, threads=True)["Close"]
    fresh.index = pd.to_datetime(fresh.index).tz_localize(None)
    if keep:
        fresh.to_parquet(keep)
idx = cached.index.intersection(fresh.index)
idx = idx[idx >= "2026-02-20"]
cols = [c for c in cached.columns if c in fresh.columns and fresh[c].notna().sum() > 20]
c, f = cached.loc[idx, cols], fresh.loc[idx, cols]
print("tickers", len(cached.columns), "comparable", len(cols), "days", len(idx), idx[0].date(), idx[-1].date())
d = (c.ffill().pct_change(fill_method=None) - f.ffill().pct_change(fill_method=None)).iloc[1:]
bad = d.abs() > 0.0005
print("stock-days off by more than 0.05pp:", int(bad.sum().sum()), "in", int(bad.any().sum()), "stocks")
print("by day (worst 12):")
print(bad.sum(axis=1).sort_values(ascending=False).head(12).to_string())
tot = (c.ffill().iloc[-1] / c.bfill().iloc[0] - f.ffill().iloc[-1] / f.bfill().iloc[0]).dropna()
print("whole-window return, cached minus fresh:  median", round(tot.median(), 5), " mean", round(tot.mean(), 5))
print(tot.reindex(tot.abs().sort_values(ascending=False).index).head(15).round(4).to_string())
for b in tr.BENCHMARKS:
    print(b, "cached", round(c[b].iloc[-1] / c[b].iloc[0] - 1, 5), "fresh", round(f[b].iloc[-1] / f[b].iloc[0] - 1, 5))
