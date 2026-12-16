"""Bound: what counting a missing Beneish M-score at 50 (instead of sharing its weight) would move.

Synthesis 2026-12-16. Beneish's percentile correlates -0.05 with the rest of Quality
(2026-12-16-within-category-premise.py), so the share rule's premise does not hold for it. This
prints, for every ranked stock whose own Quality weight profile (``wp``) gives Beneish a positive
weight but which has no Beneish percentile, its Quality score now, the Quality score with Beneish
filled at 50 (its profile's other available weights unchanged), and the composite move that
implies at Quality's weight (coverage discount ignored - a bound, not a rescoring). Read-only.
"""
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import check_run_health as H  # noqa: E402

cfg = yaml.safe_load(open(ROOT / "config.yaml", encoding="utf-8"))
PROFILE = {"bank": cfg["bank_metric_weights"]["quality"]}
p = H.load_payload(ROOT)
qw = p["weights"]["factor_weights_adjusted"]["quality"] if isinstance(
    p["weights"].get("factor_weights_adjusted"), dict) else cfg["factor_weights"]["quality"]
print("quality category weight:", qw)
rows = {r["Ticker"]: r for r in p["table_data"] if r.get("Rank")}
hits = []
for t, r in rows.items():
    d = p["stock_detail"].get(t) or {}
    prof = (d.get("wp") or {}).get("quality", "default")
    w = PROFILE.get(prof, cfg["metric_weights"]["quality"])
    if not w.get("beneish_m_score"):
        continue
    pct = d.get("pct") or {}
    if pct.get("beneish_m_score") is not None:
        continue
    avail = {m: x for m, x in w.items() if x and pct.get(m) is not None}
    if not avail:
        continue
    q_now = sum(pct[m] * x for m, x in avail.items()) / sum(avail.values())
    q_alt = (q_now * sum(avail.values()) + 50 * w["beneish_m_score"]) / (sum(avail.values()) + w["beneish_m_score"])
    hits.append((r["Rank"], t, prof, q_now, q_alt, (q_alt - q_now) * qw / 100))
hits.sort()
print(f"{len(hits)} ranked stocks with Beneish weighted in their profile but no Beneish percentile")
for rank, t, prof, a, b, dc in hits:
    print(f"#{rank:>3} {t:6} {prof:8} quality {a:5.1f} -> {b:5.1f}   composite {dc:+.2f}")
if hits:
    print("max |composite move|:", round(max(abs(h[5]) for h in hits), 2))
