"""The track record's compounded totals against the benchmarks' own price ratios.

A benchmark is never traded, so its total must equal last close / first close. Run with the
pre-fix track_record.py the two differ by the days between one period's exit and the next
period's entry, which no period held. Re-runnable; reads the record's own price cache and writes
nothing. Usage: python research/measurements/2026-12-01-track-missing-days.py
"""
import sys
from datetime import date
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import history  # noqa: E402
import track_record as tr  # noqa: E402

kept, _ = history.select_comparable_runs()
prices = pd.read_parquet(tr.PRICE_CACHE)
# the same inputs build_from_disk uses, without a download or a write
picks = sorted({t for s in kept for t in s.ranks})
current = set(max(kept, key=lambda s: s.date).ranks)
start = date.fromisoformat(min(s.date for s in kept))
ren = tr.renamed_symbols(picks, current)
thin = [t for t in picks if t not in prices.columns
        or prices[t].reindex(prices.index[prices.index >= pd.Timestamp(start)]).notna().mean() < tr.COVERED]
prices, _f = tr.fill_unpriced(prices, picks, start, ren, tr.recorded_closes(thin) if thin else pd.DataFrame())
dates = [s.date for s in kept]
out = tr.build(kept, prices, after_close=tr.runs_after_the_close(tr.rebalance_dates(dates), prices),
               untimed=tr.untimed_runs(dates))
for p in out["periods"]:
    print(p["date"], p.get("entry"), p.get("exit"), p.get("top"), p.get("RSP"), p.get("turnover"))
print("pending", out.get("pending"), "start", out["start"], "end", out["end"])
for b in ("RSP", "SPY"):
    px = prices[b].dropna()
    r = px.loc[out["end"]] / px.loc[out["start"]] - 1
    print(b, "record", out["total"][b], "price ratio", round(float(r), 5))
for k in ("total", "spread", "max_dd", "beat_rsp", "periods_compared", "beat_rsp_chance",
          "excess", "turnover", "picks"):
    print(k, out[k])
idx = prices.index
for a, b in zip(out["periods"], out["periods"][1:]):
    if a.get("exit") and b.get("entry") and a["exit"] != b["entry"]:
        i, j = idx.get_loc(a["exit"]), idx.get_loc(b["entry"])
        moves = {k: round(float(prices[k].iloc[j] / prices[k].iloc[i] - 1), 4) for k in ("RSP", "SPY")}
        print("held by no period:", a["exit"], "->", b["entry"], "trading days", j - i, moves)
