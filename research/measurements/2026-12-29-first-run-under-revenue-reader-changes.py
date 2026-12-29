"""The first published run under the 2026-12-27 revenue-reader changes, against the one before.

Reads two *published* commits (each payload folded with its shards, as the page sees it) and
prints, for the stocks the two 2026-12-27 changelog entries said would move, the figures those
entries predicted: rank, composite, the four revenue metrics, Beneish, Piotroski, and whether the
stock now has revenue at all. Also checks the newest context log carries the `_ctx_tie_*` columns.

    python research/measurements/2026-12-29-first-run-under-revenue-reader-changes.py [before] [after]

Defaults: 4fdba2e (data run 2026-12-25, before) and 97954b0 (data run 2026-12-29, after).
Read-only; writes nothing.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import check_run_health as H  # noqa: E402

STOCKS = (sys.argv[3].split(",") if len(sys.argv) > 3
          else ["DTE", "XEL", "NEE", "SRE", "DUK", "AWK", "AMZN"])
METRICS = ["revenue_growth", "revenue_cagr_3yr", "ev_sales", "beneish_m_score",
           "piotroski_f_score", "operating_leverage"]


def published(ref: str) -> dict:
    read = H._git_reader(ref)
    payload = H._payload_from_text("dashboard_data.js", read("dashboard_data.js"))
    return H.fold_shards(payload, read)


def row(payload: dict, t: str) -> dict:
    tr = next((r for r in payload["table_data"] if r.get("Ticker") == t), {})
    sd = payload["stock_detail"].get(t, {})
    raw = sd.get("raw") or {}
    return {"rank": tr.get("Rank"), "composite": tr.get("Composite"),
            **{m: raw.get(m) for m in METRICS}}


def fmt(v):
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.4g}"
    return str(v)


def main(before="4fdba2e", after="97954b0"):
    a, b = published(before), published(after)
    print("raw keys changed per stock are listed below; all raw keys compared")
    print("kpis.methodology_version", a["kpis"].get("methodology_version"), "->",
          b["kpis"].get("methodology_version"))
    print("kpis.revenue_source", json.dumps(a["kpis"].get("revenue_source")), "->",
          json.dumps(b["kpis"].get("revenue_source")))
    cols = ["rank", "composite"] + METRICS
    for t in STOCKS:
        ra, rb = row(a, t), row(b, t)
        print(f"\n{t}")
        for c in cols:
            mark = "" if ra[c] == rb[c] else "   <- moved"
            print(f"  {c:20s} {fmt(ra[c]):>12s} -> {fmt(rb[c]):>12s}{mark}")
        rawa = a["stock_detail"].get(t, {}).get("raw") or {}
        rawb = b["stock_detail"].get(t, {}).get("raw") or {}
        lost = sorted(k for k in rawa if rawa.get(k) is not None and rawb.get(k) is None)
        gained = sorted(k for k in rawb if rawb.get(k) is not None and rawa.get(k) is None)
        print(f"  raw metrics lost: {lost}\n  raw metrics gained: {gained}")

    logs = sorted((ROOT / "data" / "context_log").glob("*.parquet"))
    if logs:
        import pandas as pd
        cols = [c for c in pd.read_parquet(logs[-1]).columns if c.startswith("_ctx_tie")]
        print(f"\n{logs[-1].name}: {len(cols)} _ctx_tie_* columns")


if __name__ == "__main__":
    main(*sys.argv[1:3])
