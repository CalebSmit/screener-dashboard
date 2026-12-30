"""Stocks the filed-revenue switch scores without EV/sales that the page's "left out" list does not name.

Synthesis 2026-12-30. `kpis.revenue_source.left_out` names a stock whose filings give no revenue for
its latest twelve months *or* fiscal year. Against the last Yahoo page (2026-11-30, 7c8431b), CLX,
FERG and SKYD lost EV/sales and are not on that list. This prints, for those and a few controls, the
run's own filed revenue fields (`00_filed_revenue.parquet` of the run the published page came from)
and the published raw values, so the reason can be read rather than guessed.

    python research/measurements/2026-12-30-partial-revenue-gaps.py [run_id]

Default run: the one named by the published page's kpis.run_id. Read-only; writes nothing.
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import check_run_health as H  # noqa: E402

STOCKS = ["CLX", "FERG", "SKYD", "HRL", "LHX", "SYY", "MSFT"]
RAW = ["revenue_growth", "revenue_cagr_3yr", "ev_sales", "beneish_m_score", "operating_leverage"]


def main(run_id=None):
    read = H._git_reader("HEAD")
    p = H.fold_shards(H._payload_from_text("dashboard_data.js", read("dashboard_data.js")), read)
    run_id = run_id or p["kpis"].get("run_id")
    path = ROOT / "runs" / run_id / "00_filed_revenue.parquet"
    print("run", run_id, "exists:", path.exists())
    f = pd.read_parquet(path)
    for key in ("Ticker", "ticker"):
        if key in f.columns:
            f = f.set_index(key)
            break
    print("columns:", list(f.columns))
    left = (p["kpis"].get("revenue_source") or {}).get("left_out") or {}
    for t in STOCKS:
        print(f"\n{t}  in left_out: {t in left}")
        if t in f.index:
            for c, v in f.loc[t].items():
                print(f"   {c:32s} {v}")
        else:
            print("   (no row in 00_filed_revenue)")
        raw = (p["stock_detail"].get(t) or {}).get("raw") or {}
        print("   published raw:", {m: raw.get(m) for m in RAW})


if __name__ == "__main__":
    main(*sys.argv[1:2])
