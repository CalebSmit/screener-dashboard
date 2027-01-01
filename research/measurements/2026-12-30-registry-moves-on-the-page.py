"""Did the page tell a reader when a stock's inputs moved because of the SEC's registry, not its business?

Synthesis 2026-12-30. On 2026-12-29 Sysco lost six metrics (the SEC gave its ticker to a new holding
company with no filings) and moved #279 -> #218; on 2026-12-30 it got them back, and XOM gained five.
The screener has one mechanism for exactly this - the input-churn caveat (`history.input_churn`,
`stock_summary._sentence_input_churn`, settled row 1.5): it arms at >= 2 metrics gained or lost and
is worded as a caveat. This reads three *published* pages (each folded with its shards, as the page
sees it) and prints, for the named stocks, the summary's `change` and `input_churn` sentences and the
rank. It also counts how many stocks carry an input-churn sentence on each page.

    python research/measurements/2026-12-30-registry-moves-on-the-page.py [ref ...]

Defaults: 4fdba2e (12-25), 97954b0 (12-29), a1a7422 (12-30). Read-only; writes nothing.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import check_run_health as H  # noqa: E402

STOCKS = ["SYY", "XOM", "DTE", "XEL", "AMZN"]


def published(ref: str) -> dict:
    read = H._git_reader(ref)
    payload = H._payload_from_text("dashboard_data.js", read("dashboard_data.js"))
    return H.fold_shards(payload, read)


def sentences(detail: dict) -> dict:
    """The summary is a list of {"k": kind, "t": text} (stock_summary.build_summary)."""
    return {f.get("k"): f.get("t") for f in (detail.get("summary") or [])}


def main(refs):
    for ref in refs:
        p = published(ref)
        sd = p["stock_detail"]
        ranks = {r["Ticker"]: r.get("Rank") for r in p["table_data"]}
        armed = sorted(t for t, d in sd.items() if sentences(d).get("input_churn"))
        print(f"\n=== {ref}  run_timestamp {p['kpis'].get('run_timestamp')}")
        print(f"stocks with an input-churn sentence: {len(armed)}  {armed[:20]}")
        for t in STOCKS:
            sm = sentences(sd.get(t) or {})
            print(f"  {t:5s} rank {ranks.get(t)}")
            print(f"        change:      {sm.get('change')}")
            print(f"        input_churn: {sm.get('input_churn')}")


if __name__ == "__main__":
    main(sys.argv[1:] or ["4fdba2e", "97954b0", "a1a7422"])
