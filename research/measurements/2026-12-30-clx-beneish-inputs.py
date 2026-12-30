"""CLX's Beneish inputs on the last Yahoo-revenue run (2026-11-30) and today's filed-revenue run.

Synthesis 2026-12-30. Reads the two runs' raw fetch - the 11-30 run from the never-pruned archive
(`scripts/archive_run.py`, `%LOCALAPPDATA%\\ScreenerArchive`), today's from `runs/` - plus today's
`00_filed_revenue.parquet`, and recomputes the M-score both ways with the engine's own function
(`factor_engine._compute_beneish_mscore`): with today's Yahoo inputs and the filed revenue the run
scored (June 2025), and with today's Yahoo inputs and Yahoo's own 11-30 revenue (the year Yahoo's
other annual lines are on). The difference is what the year mix costs CLX's Beneish.

    python research/measurements/2026-12-30-clx-beneish-inputs.py [ticker]

Read-only.
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import archive_run  # noqa: E402
import factor_engine as FE  # noqa: E402

BEFORE, AFTER = "bc44a3e11604", "9d7c659fdf20"


def raw_row(path, t):
    df = pd.read_parquet(path)
    return df[df["Ticker"] == t].iloc[0].to_dict()


def main(t="CLX"):
    arch = Path(archive_run.default_dest())
    hits = [p for p in arch.rglob(archive_run.RAW_FETCH_NAME) if BEFORE in str(p)]
    before_path = hits[0] if hits else None
    print("archive:", arch, "11-30 raw fetch:", before_path)
    after = raw_row(ROOT / "runs" / AFTER / "00_raw_fetch.parquet", t)
    filed = pd.read_parquet(ROOT / "runs" / AFTER / "00_filed_revenue.parquet")
    filed = filed[filed["Ticker"] == t].iloc[0].to_dict()
    keys = [k for k in after if k.startswith("_beneish_")]
    before = raw_row(before_path, t) if before_path else {}
    print(f"{'input':34s} {'11-30 (Yahoo)':>18s} {'12-30 Yahoo raw':>18s} {'12-30 filed':>16s}")
    for k in sorted(keys):
        print(f"{k:34s} {before.get(k, float('nan')):>18,.0f} {after.get(k, float('nan')):>18,.0f}"
              f" {filed.get(k, float('nan')) if k in filed else float('nan'):>16,.0f}")
    scored = dict(after, **{k: filed[k] for k in ("_beneish_revenue", "_beneish_revenue_p")})
    aligned = dict(after, **{k: before.get(k) for k in ("_beneish_revenue", "_beneish_revenue_p")})
    m = lambda d: FE._compute_beneish_mscore(d)
    print(f"\nM-score as scored today (filed revenue, FY to 2025-06-30): {m(scored)}")
    print(f"M-score with Yahoo's 11-30 revenue (same year as the other lines): {m(aligned)}")


if __name__ == "__main__":
    main(*sys.argv[1:2])
