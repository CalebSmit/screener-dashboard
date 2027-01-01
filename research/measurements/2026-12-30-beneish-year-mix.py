"""How much a year-mismatched revenue moves a stock's Beneish score (CLX, FERG, SKYD).

Synthesis 2026-12-30. Under the filed-revenue switch, `_beneish_revenue` / `_beneish_revenue_p`
are the filed fiscal years; every other Beneish input is Yahoo's annual statement. For CLX the
filed fiscal year is June 2025 (the SEC's companyfacts record omits its fiscal-2026 10-K), while
Yahoo's statements are on June 2026. This prints, for the named stocks, on the last page with
Yahoo's revenue (7c8431b, 2026-11-30) and today's page: the Beneish score, the Quality category
score and rank, and the two revenue inputs and receivables as published (`inp`), so the year each
figure belongs to can be read from its size.

    python research/measurements/2026-12-30-beneish-year-mix.py [before] [after]

Read-only.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import check_run_health as H  # noqa: E402

STOCKS = ["CLX", "FERG", "SKYD", "ADBE"]
KEYS = ("_beneish_revenue", "_beneish_revenue_p", "_beneish_net_receivables",
        "_beneish_net_receivables_p", "_beneish_cogs", "_beneish_cogs_p")


def published(ref):
    read = H._git_reader(ref)
    return H.fold_shards(H._payload_from_text("dashboard_data.js", read("dashboard_data.js")), read)


def find(d, key):
    """An input as published - `inp` is keyed by metric, each a dict of input -> value."""
    for v in (d.get("inp") or {}).values():
        if isinstance(v, dict) and key in v:
            return v[key]
    return None


def main(before="7c8431b", after="HEAD"):
    for ref in (before, after):
        p = published(ref)
        rows = {r["Ticker"]: r for r in p["table_data"]}
        print(f"\n=== {ref} {p['kpis'].get('run_timestamp')} revenue source "
              f"{(p['kpis'].get('revenue_source') or {}).get('source', 'yahoo')}")
        for t in STOCKS:
            d = p["stock_detail"].get(t) or {}
            r = rows.get(t) or {}
            raw = d.get("raw") or {}
            print(f"  {t:5s} rank {r.get('Rank')}  Quality {r.get('Quality') or r.get('quality_score')}"
                  f"  beneish {raw.get('beneish_m_score')}")
            print("        " + "  ".join(f"{k.replace('_beneish_', '')}={find(d, k)}" for k in KEYS))


if __name__ == "__main__":
    main(*sys.argv[1:3])
