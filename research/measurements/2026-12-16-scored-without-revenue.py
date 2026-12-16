"""Which stocks the published page scores without revenue, and where they rank.

Synthesis 2026-12-16. Reads the published payload (every shard folded back, as the page sees it)
and, for each stock, which of the four weighted revenue metrics it has a scored value for. Prints
the stocks missing any, with rank, sector and category scores, and how the top of the ranking
splits. Read-only; run from the repo root: python research/measurements/2026-12-16-scored-without-revenue.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import check_run_health as H  # noqa: E402

REV = ("revenue_growth", "revenue_cagr_3yr", "ev_sales", "beneish_m_score")

p = H.load_payload(ROOT)
rows = {r["Ticker"]: r for r in p["table_data"]}
det = p["stock_detail"]
print("run_timestamp", p["kpis"].get("run_timestamp"), "revenue_source",
      (p["kpis"].get("revenue_source") or {}).get("source"))
miss = []
for t, r in rows.items():
    raw = (det.get(t) or {}).get("raw") or {}
    gone = [m for m in REV if raw.get(m) is None]
    if gone and r.get("Rank") is not None:
        miss.append((r["Rank"], t, r.get("Sector"), gone, r))
miss.sort()
print(f"\n{len(miss)} ranked stocks missing at least one weighted revenue metric")
cats = [k for k in next(iter(rows.values())) if k.endswith("_score") or k.endswith("Score")]
for rank, t, sec, gone, r in miss:
    print(f"#{rank:>3} {t:6} {sec:24} missing {','.join(gone)}")
for n in (10, 25, 50):
    k = sum(1 for m in miss if m[0] <= n)
    print(f"top {n}: {k} missing any revenue metric")
print("\ncategory columns:", cats)
for t in ("APA", "XOM"):
    if t in rows:
        print(t, {k: rows[t][k] for k in rows[t] if k not in ("Company",)})
