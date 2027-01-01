"""Does the filed fiscal year the revenue reader dates each stock to match the fiscal year Yahoo's
annual statements are on?

Synthesis 2026-12-30. Under the 2026-12-10 switch, Beneish (8 points of Quality) divides Yahoo's
annual receivables, cost of goods, SG&A ... by the *filed* fiscal-year revenue (`_beneish_revenue`,
`_beneish_revenue_p`), and the fragment guard compares filed fiscal-year revenue with Yahoo's
fiscal-year profit lines. Both assume the two are the same year. Nothing checks it by date.

Yahoo's annual columns are not dated in the run, but `_next_fy_end` (Yahoo `nextFiscalYearEnd`) is:
Yahoo's latest completed fiscal year ends about one year before it. This recomputes the filed fiscal
year end with the reader's own code (`filed_revenue._Company.latest_end`, annual_report=True) on the
facts cache as of the run date, and lists every scored stock where the two differ by more than the
reader's own tolerance (10 days; 52/53-week years drift).

Caveat stated in the output: `nextFiscalYearEnd` is Yahoo's calendar, not the date of the column
Yahoo served; a company Yahoo had not yet updated would show here as a mismatch it does not have.
So a mismatch is a lead to read, not a verdict.

    python research/measurements/2026-12-30-filed-vs-yahoo-fiscal-year.py [run_id]

Read-only.
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import check_run_health as H  # noqa: E402
import filed_revenue as FR  # noqa: E402


def main(run_id=None):
    read = H._git_reader("HEAD")
    p = H.fold_shards(H._payload_from_text("dashboard_data.js", read("dashboard_data.js")), read)
    run_id = run_id or p["kpis"].get("run_id")
    as_of = pd.Timestamp(str(p["kpis"]["run_timestamp"])[:10])
    raw = pd.read_parquet(ROOT / "runs" / run_id / "00_raw_fetch.parquet").set_index("Ticker")
    facts = pd.read_parquet(FR.FACTS_PATH)
    scored = {r["Ticker"]: r.get("Rank") for r in p["table_data"] if r.get("Rank") is not None}
    rows = []
    for t, g in facts[facts["ticker"].isin(scored)].groupby("ticker"):
        F = FR._Company(g, as_of)
        fy0 = F.latest_end(("net_income", "revenue"), 340, 380, annual_report=True)
        nfy = raw["_next_fy_end"].get(t) if t in raw.index else None
        if nfy is None or pd.isna(nfy) or fy0 is None:
            continue
        nfy = pd.to_datetime(nfy, unit="s") if isinstance(nfy, (int, float)) else pd.Timestamp(nfy)
        yahoo_fy0 = nfy - pd.DateOffset(years=1)
        gap = (fy0 - yahoo_fy0).days
        rows.append({"ticker": t, "rank": scored[t], "filed_fy0": fy0.date(),
                     "yahoo_fy0": yahoo_fy0.date(), "gap_days": gap,
                     "beneish": ((p["stock_detail"].get(t) or {}).get("raw") or {}).get("beneish_m_score")})
    df = pd.DataFrame(rows)
    print(f"run {run_id} as of {as_of.date()}: {len(df)} scored stocks with both dates")
    off = df[df["gap_days"].abs() > FR.TOL.days].sort_values("gap_days")
    print(f"filed fiscal year != Yahoo's latest completed fiscal year (> {FR.TOL.days} days): {len(off)}")
    print(off.to_string(index=False) if len(off) else "  none")
    print("\nCaveat: Yahoo's date is nextFiscalYearEnd minus one year - its calendar, not the column it served.")


if __name__ == "__main__":
    main(*sys.argv[1:2])
