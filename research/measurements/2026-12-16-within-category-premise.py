"""Does the within-category share rule's premise hold for the four revenue metrics?

Synthesis 2026-12-16. The rule (research/2026-11-19-missing-category-at-neutral.md section 3): a
missing metric's weight is shared across the stock's other metrics in its category, defensible
because "the metrics inside a category are built to measure the same thing", so the others are
informative about the missing one. For each weighted revenue metric, on today's published page
(sector percentiles, `pct`, every shard folded), prints the Spearman correlation of that metric's
percentile with (a) each other weighted metric of its category and (b) the weighted average of the
others - the very score the share rule substitutes for it. Read-only.
"""
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import check_run_health as H  # noqa: E402

cfg = yaml.safe_load(open(ROOT / "config.yaml", encoding="utf-8"))
p = H.load_payload(ROOT)
fin = {r["Ticker"] for r in p["table_data"] if r.get("Sector") == "Financials"}
pct = pd.DataFrame({t: (d.get("pct") or {}) for t, d in p["stock_detail"].items() if t not in fin}).T
pct = pct.apply(pd.to_numeric, errors="coerce")
print(f"non-financial stocks: {len(pct)}")
for cat, metric in (("growth", "revenue_growth"), ("growth", "revenue_cagr_3yr"),
                    ("valuation", "ev_sales"), ("quality", "beneish_m_score")):
    w = {m: v for m, v in cfg["metric_weights"][cat].items() if v and m != metric and m in pct}
    rest = (pct[list(w)] * pd.Series(w)).sum(axis=1, min_count=1) / pct[list(w)].notna().mul(pd.Series(w)).sum(axis=1)
    pair = pct[metric].corr(rest, method="spearman")
    each = {m: round(pct[metric].corr(pct[m], method="spearman"), 2) for m in w}
    print(f"{cat:9} {metric:18} vs rest-of-category {pair:+.2f}  n={pct[metric].notna().sum()}  each {each}")
# The reference the 11-19 note gave: the valuation ratios among themselves.
v = [m for m, x in cfg["metric_weights"]["valuation"].items() if x and m in pct]
print("valuation ratios pairwise:\n", pct[v].corr(method="spearman").round(2))
