"""Second reader's check on research/2026-12-26-which-concepts-are-revenue.md (2026-12-27).

The note's inventory of who files ``RegulatedAndUnregulatedOperatingRevenue`` read four SEC frames
(CY2023, CY2024, CY2025, CY2025Q3). Production's weekly refresh would download the concept for every
stock, so a company that files it only in a period those frames miss (a 2026 quarter, or 2022) would
be changed without having been measured. This reads the remaining frames the reader's horizon can
touch and lists any run ticker they name that the note's eight do not include.

Run: python research/measurements/2026-12-27-revenue-concepts-second-reader.py
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

spec = importlib.util.spec_from_file_location(
    "rc", ROOT / "research" / "measurements" / "2026-12-26-revenue-concepts.py")
rc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rc)

import pandas as pd  # noqa: E402

CONCEPT = "RegulatedAndUnregulatedOperatingRevenue"
NOTE_EIGHT = {"AWK", "D", "DTE", "DUK", "LNT", "NEE", "SRE", "XEL"}
EXTRA_FRAMES = ("CY2022", "CY2023Q4", "CY2024Q4", "CY2025Q1", "CY2025Q2", "CY2025Q4",
                "CY2026Q1", "CY2026Q2", "CY2026Q3")


def main() -> int:
    tickers = pd.read_parquet(rc.RUN / "05_final_scored.parquet")["Ticker"].tolist()
    edgar = rc.edgar_client()
    from insider_activity import ticker_map
    cik_of = ticker_map(None)
    by_cik: dict[int, list[str]] = {}
    for t in tickers:
        if t in cik_of:
            by_cik.setdefault(int(cik_of[t]), []).append(t)
    named: dict[str, list[str]] = {}
    rows_per_frame = {}
    for per in EXTRA_FRAMES:
        j = rc.cached_json(edgar, f"https://data.sec.gov/api/xbrl/frames/us-gaap/{CONCEPT}/USD/{per}.json",
                           f"frame_{CONCEPT}_{per}.json")
        rows_per_frame[per] = len(j.get("data", []))
        for row in j.get("data", []):
            for t in by_cik.get(int(row.get("cik", -1)), []):
                named.setdefault(t, []).append(per)
    out = {
        "frames_read": rows_per_frame,
        "run_tickers_named": {t: sorted(v) for t, v in sorted(named.items())},
        "outside_the_notes_eight": sorted(set(named) - NOTE_EIGHT),
    }
    print(json.dumps(out, indent=1))
    (Path(__file__).with_suffix(".json")).write_text(json.dumps(out, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
