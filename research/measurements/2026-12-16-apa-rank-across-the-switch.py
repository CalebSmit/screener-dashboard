"""APA's rank and Valuation score on every published page from 2026-12-01, across the revenue switch.

Synthesis 2026-12-16. For each data commit that changed dashboard_data.js since 2026-12-01, prints
the page's revenue source and, for a few named stocks, Rank / valuation / growth / quality, plus
whether the stock had a scored ev_sales on that page (detail shard folded). Read-only.
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import check_run_health as H  # noqa: E402

NAMES = sys.argv[1:] or ["APA", "XOM", "DTE", "XEL", "LHX"]
log = subprocess.run(["git", "log", "--since=2026-12-01", "--format=%h %s", "--", "dashboard_data.js"],
                     cwd=ROOT, capture_output=True, text=True, encoding="utf-8").stdout.splitlines()
for line in reversed(log):
    sha, subj = line.split(" ", 1)
    if not subj.startswith("data:"):
        continue

    def read(name, sha=sha):
        r = subprocess.run(["git", "show", f"{sha}:{name}"], cwd=ROOT, capture_output=True)
        return r.stdout.decode("utf-8") if r.returncode == 0 else None

    p = H.fold_shards(H._payload_from_text("dashboard_data.js", read("dashboard_data.js")), read)
    src = ((p.get("kpis") or {}).get("revenue_source") or {}).get("source", "yahoo")
    rows = {r["Ticker"]: r for r in p["table_data"]}
    out = []
    for t in NAMES:
        r = rows.get(t)
        if not r:
            continue
        raw = ((p["stock_detail"].get(t) or {}).get("raw") or {})
        evs = raw.get("ev_sales")
        out.append(f"{t} #{r['Rank']} V{r['valuation_score']:.0f} G{r['growth_score']:.0f} "
                   f"Q{r['quality_score']:.0f} evs={'-' if evs is None else round(evs, 2)}")
    print(subj[:40].ljust(40), src.ljust(5), " | ".join(out))
