"""The 2026-12-16 synthesis's two reopening conditions for the within-category share rule, on a page.

`research/2026-12-16-synthesis-filed-revenue-and-the-commodity-card.md` section 2 kept the share
rule for Beneish and wrote: reopen only if (1) a stock missing Beneish, where its profile weights it,
sits within 0.77 composite points of the top-25 cut, or (2) non-financial stocks without Beneish
exceed 25. This prints both for one published page.

    python research/measurements/2026-12-30-share-rule-reopening-conditions.py [ref]

Default ref HEAD. Read-only. "Non-financial" is the payload's own Sector != "Financials", the
same test the engine's `_beneish_applies` makes on GICS sector (a stock it does not apply to is
`_beneish_na` and is not "missing").
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import check_run_health as H  # noqa: E402

BOUND = 0.77


def main(ref="HEAD"):
    read = H._git_reader(ref)
    p = H.fold_shards(H._payload_from_text("dashboard_data.js", read("dashboard_data.js")), read)
    rows = sorted((r for r in p["table_data"] if r.get("Rank") is not None), key=lambda r: r["Rank"])
    cut25, cut26 = rows[24]["Composite"], rows[25]["Composite"]
    print(f"{ref} {p['kpis'].get('run_timestamp')}: #25 composite {cut25}, #26 {cut26}")
    missing = []
    for r in rows:
        d = p["stock_detail"].get(r["Ticker"]) or {}
        raw = d.get("raw") or {}
        if r.get("Sector") != "Financials" and raw.get("beneish_m_score") is None:
            missing.append(r)
    print(f"(2) non-financial ranked stocks without Beneish: {len(missing)} (reopen above 25)")
    print("    " + ", ".join(f"{r['Ticker']} #{r['Rank']}" for r in missing))
    near = [r for r in missing if abs(r["Composite"] - (cut25 + cut26) / 2) <= BOUND]
    print(f"(1) of those, within {BOUND} of the top-25 cut: {[(r['Ticker'], r['Rank'], r['Composite']) for r in near]}")


if __name__ == "__main__":
    main(*sys.argv[1:2])
