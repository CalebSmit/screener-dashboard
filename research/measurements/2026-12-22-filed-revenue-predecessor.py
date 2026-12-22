"""What joining the predecessor registrants' filings does to the production revenue reader.

Read-only. ``filed_revenue.load_facts`` reads ``data/sec/pit/facts.parquet`` alone, which is fetched by
each company's *current* CIK; ``backtest_v2._load_facts`` has joined ``facts_predecessor.parquet`` (the
same companies' filings under the registrant they had before a holding-company reorganisation or a
redomicile) since 2026-10-24. This prints, for every ticker, the revenue fields the run would score
with on ``AS_OF`` under each, the fragment guard's verdict against the newest run's own records, and
every field that differs - so a change other than "empty -> filled" cannot pass unseen.

    python -I -X utf8 research/measurements/2026-12-22-filed-revenue-predecessor.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import filed_revenue as fr  # noqa: E402
from run_context import latest_run_dir  # noqa: E402

AS_OF = "2026-12-22"

facts = pd.read_parquet(ROOT / "data/sec/pit/facts.parquet")
pred = pd.read_parquet(ROOT / "data/sec/pit/facts_predecessor.parquet")[list(facts.columns)]
both = pd.concat([facts, pred], ignore_index=True)

run = latest_run_dir()
raw = pd.read_parquet(Path(run) / "00_raw_fetch.parquet")
recs = {r["Ticker"]: r for r in raw.to_dict("records")}
tickers = sorted(recs)
print("run", Path(run).name, "tickers", len(tickers), "predecessor tickers", sorted(pred["ticker"].unique()))

a = fr.revenue_for(tickers, AS_OF, facts)
b = fr.revenue_for(tickers, AS_OF, both)


def same(x, y):
    if isinstance(x, str) or isinstance(y, str):
        return x == y
    xn = x is None or (isinstance(x, float) and np.isnan(x))
    yn = y is None or (isinstance(y, float) and np.isnan(y))
    return (xn and yn) or (not xn and not yn and abs(float(x) - float(y)) <= 1e-6 * max(1.0, abs(float(x))))


changed = {}
for t in tickers:
    fa, fb = a.get(t, {}), b.get(t, {})
    diff = {k: (fa.get(k), fb.get(k)) for k in set(fa) | set(fb) if not same(fa.get(k), fb.get(k))}
    if diff:
        changed[t] = diff

print(f"\ntickers whose revenue fields differ: {len(changed)}")
for t, diff in changed.items():
    ga, gb = fr.fragment_guard(recs[t], a.get(t, {})), fr.fragment_guard(recs[t], b.get(t, {}))
    kinds = {"filled" if (v[0] is None or (isinstance(v[0], float) and np.isnan(v[0]))) else "CHANGED"
             for v in diff.values()}
    print(f"\n{t}: {sorted(kinds)}  guard before={ga or 'pass'}  after={gb or 'pass'}")
    for k, (x, y) in sorted(diff.items()):
        print(f"   {k:28s} {x!s:>22} -> {y!s:>22}")
    # the run's own Yahoo-era annual profit lines, for scale
    print("   referee lines:", {k: recs[t].get(k) for k in fr.GUARD_NOW + fr.GUARD_PRIOR})

cur = lambda d, t: any(np.isfinite(d.get(t, {}).get(k, np.nan)) for k in ("totalRevenue", "totalRevenue_annual"))
na = [t for t in tickers if not cur(a, t)]
nb = [t for t in tickers if not cur(b, t)]
print(f"\nno current revenue: facts only {len(na)} {na}\n                    with predecessor {len(nb)} {nb}")
