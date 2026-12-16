"""Category-score moves across the revenue switch: stocks left without revenue vs everyone else.

Synthesis 2026-12-16. Compares the last page on Yahoo's revenue (data commit of 2026-12-07) with
today's page (2026-12-16, filed revenue). Group A: non-financial stocks whose four revenue metrics
are all empty today (the reader found no current filed revenue; guarded CPT included). Group B:
every other stock ranked on both pages. Prints, per category, the median absolute move of each
group, and each A stock's moves. Read-only.
"""
import statistics as st
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import check_run_health as H  # noqa: E402

REV = ("revenue_growth", "revenue_cagr_3yr", "ev_sales", "beneish_m_score")
CATS = ("valuation_score", "quality_score", "growth_score", "momentum_score", "risk_score",
        "revisions_score", "size_score", "investment_score")


def page(subject_prefix):
    sha = subprocess.run(["git", "log", "-1", "--format=%h", f"--grep=^{subject_prefix}", "--",
                          "dashboard_data.js"], cwd=ROOT, capture_output=True, text=True).stdout.strip()

    def read(name):
        r = subprocess.run(["git", "show", f"{sha}:{name}"], cwd=ROOT, capture_output=True)
        return r.stdout.decode("utf-8") if r.returncode == 0 else None
    return sha, H.fold_shards(H._payload_from_text("dashboard_data.js", read("dashboard_data.js")), read)


sa, before = page("data: screener run 2026-12-07")
sb, after = page("data: screener run 2026-12-16")
print("before", sa, "after", sb)
rb = {r["Ticker"]: r for r in before["table_data"] if r.get("Rank")}
ra = {r["Ticker"]: r for r in after["table_data"] if r.get("Rank")}
A = sorted(t for t, r in ra.items() if r["Sector"] != "Financials"
           and all(((after["stock_detail"].get(t) or {}).get("raw") or {}).get(m) is None for m in REV))
common = [t for t in ra if t in rb]
B = [t for t in common if t not in A]
print("group A:", A)
for c in CATS:
    da = [abs(ra[t][c] - rb[t][c]) for t in A if t in rb and ra[t][c] is not None and rb[t][c] is not None]
    db = [abs(ra[t][c] - rb[t][c]) for t in B if ra[t][c] is not None and rb[t][c] is not None]
    print(f"{c:16} median |move| A {st.median(da):5.1f} (n={len(da)})   B {st.median(db):5.1f}   "
          f"B p90 {sorted(db)[int(0.9 * len(db))]:5.1f}")
print()
for t in A:
    if t in rb:
        mv = " ".join(f"{c[:4]}{ra[t][c] - rb[t][c]:+.0f}" for c in ("valuation_score", "growth_score", "quality_score"))
        print(f"{t:5} rank {rb[t]['Rank']:>3} -> {ra[t]['Rank']:>3}  {mv}")
