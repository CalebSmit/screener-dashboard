"""Which stocks' "sells a commodity" card changes wording under industry_view.valuation_flows.

Synthesis 2026-12-16. On the published payload (every shard folded): every stock with a 'sells'
link (its own or its industry's) that is not a bank, and what valuation_flows gives it - None means
the card keeps "revenue, earnings and cash flow". Read-only.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import check_run_health as H  # noqa: E402
import industry_view as iv  # noqa: E402

p = H.load_payload(ROOT)
links = iv.load_links()
ind = {t: r.get("n") for r in (p.get("industries") or {}).get("list", []) for t in r.get("t", [])}
rank = {r["Ticker"]: r.get("Rank") for r in p["table_data"]}
n_sells, changed = 0, []
for t, d in p["stock_detail"].items():
    lk = links["stocks"].get(t, links["industries"].get(ind.get(t)) or [])
    if not any(x["r"] == "sells" for x in lk) or (d.get("flags") or {}).get("is_bank"):
        continue
    n_sells += 1
    vf = iv.valuation_flows(d)
    if vf is not None:
        changed.append((rank.get(t) or 999, t, vf))
print(f"non-bank stocks with a 'sells' link: {n_sells}; card wording changes for {len(changed)}")
for r, t, vf in sorted(changed):
    print(f"#{r} {t}: {vf}")
