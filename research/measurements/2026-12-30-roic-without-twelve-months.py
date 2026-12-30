"""What an empty twelve-month revenue does to ROIC, across the filed-revenue switch.

Synthesis 2026-12-30. ROIC's invested capital deducts excess cash = min(cash - 2% of twelve-month
revenue, 50% of cash) (`factor_engine`, ROIC_OPERATING_CASH_SHARE / ROIC_EXCESS_CASH_CAP). With
no twelve-month revenue the 2% allowance is 0, so the cap alone decides. This prints, for every
scored non-financial stock whose twelve-month revenue is empty on one page and not on the other,
ROIC and EV/sales on the last Yahoo-revenue page (7c8431b, 2026-11-30) and today's.

    python research/measurements/2026-12-30-roic-without-twelve-months.py [before] [after]

Read-only.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import check_run_health as H  # noqa: E402


def published(ref):
    read = H._git_reader(ref)
    return H.fold_shards(H._payload_from_text("dashboard_data.js", read("dashboard_data.js")), read)


def main(before="7c8431b", after="HEAD"):
    a, b = published(before), published(after)
    left = set(((b["kpis"].get("revenue_source") or {}).get("left_out") or {}))
    print(f"{'ticker':6s} {'in left_out':>11s} {'roic before':>12s} {'roic after':>12s} {'ev_sales before':>16s} {'after':>8s}")
    n = 0
    for t, d in sorted(b["stock_detail"].items()):
        ra = (a["stock_detail"].get(t) or {}).get("raw") or {}
        rb = d.get("raw") or {}
        if ra.get("ev_sales") is not None and rb.get("ev_sales") is None:
            n += 1
            f = lambda v: "-" if v is None else f"{v:.4f}"  # noqa: E731
            print(f"{t:6s} {str(t in left):>11s} {f(ra.get('roic')):>12s} {f(rb.get('roic')):>12s}"
                  f" {f(ra.get('ev_sales')):>16s} {f(rb.get('ev_sales')):>8s}")
    print(f"\n{n} stocks had EV/sales on {before} and have none on {after}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
