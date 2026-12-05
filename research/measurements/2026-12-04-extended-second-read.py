"""The second read of the survivorship test's admitted rows, 2026-12-04 (owner-run, evening).

`only-size-extended` put back 5,653 company-months of departed S&P 500 members
(research/2026-10-20-free-survivorship-sources.md section 10). A second reader that had not seen
the build re-derived the admitted list from the five registered clauses (identical, both
directions) and then looked at what the clauses let through. This script is the first session's
own check of the three identity defects that reader reported, written so anybody can rerun it:

  already present   a departed symbol whose row sits beside a row for the same registrant under
                    its later symbol (same size score to the last decimal) - the company was
                    already in the month, so the row is a duplicate, not a company put back
  after a merger    FTI: built from FMC Technologies' filings for the months after it merged into
                    TechnipFMC plc (the membership revisions' own CIK changes; the predecessor
                    stops filing)
  other share class a symbol priced on another class's series (UA-C on UAA)

It changes nothing and decides nothing: the admission rule was registered before the result and
is not altered after it, and the test is not re-run without these rows (that would be a second
admission rule chosen after seeing the first one's answer). The counts are stated on the research
page beside the result (research_page.universe_sentence) and in the note's section 11.

Reads the gitignored caches (cache/v2_metrics_extended, data/survivorship, data/sec/pit,
data/universe_history); writes the JSON beside this file.

    python research/measurements/2026-12-04-extended-second-read.py
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
EXT = ROOT / "cache" / "v2_metrics_extended"
CUR = ROOT / "cache" / "v2_metrics"
OUT = Path(__file__).with_suffix(".json")
MERGER_SYMBOL, MERGER_FROM = "FTI", "2017-01-31"      # TechnipFMC plc's first month-end as the member


def main() -> int:
    static = json.loads((ROOT / "data/survivorship/static_extended.json").read_text(encoding="utf-8"))["symbols"]
    by_month = json.loads((ROOT / "data/universe_history/ciks_by_month.json").read_text(encoding="utf-8"))
    months = sorted(p.stem for p in EXT.glob("*.parquet"))
    added = 0
    dup: dict[str, dict] = {}
    merged = {"rows": 0, "first": None, "last": None, "revision_cik_differs": 0, "no_market_value": 0}
    other_class: dict[str, dict] = {}
    for m in months:
        ext = pd.read_parquet(EXT / f"{m}.parquet").set_index("Ticker")
        cur = set(pd.read_parquet(CUR / f"{m}.parquet", columns=["Ticker"]).Ticker)
        new = [t for t in ext.index if t not in cur]
        added += len(new)
        for t in new:
            a = static.get(t) or {}
            via = a.get("via_symbol")
            if via and via != t and via in ext.index and ext.at[t, "size_log_mcap"] == ext.at[via, "size_log_mcap"] \
                    and pd.notna(ext.at[t, "size_log_mcap"]):
                d = dup.setdefault(t, {"as": via, "rows": 0, "first": m, "last": m, "later_symbol_in_current_build": 0})
                d["rows"] += 1
                d["last"] = m
                d["later_symbol_in_current_build"] += int(via in cur)
            if t == MERGER_SYMBOL and m >= MERGER_FROM:
                merged["rows"] += 1
                merged["first"] = merged["first"] or m
                merged["last"] = m
                rev = ((by_month.get(m) or {}).get("ciks") or {}).get(t)
                merged["revision_cik_differs"] += int(rev is not None and int(rev) != int(a.get("cik")))
                merged["no_market_value"] += int(pd.isna(ext.at[t, "size_log_mcap"]))
        for t in new:
            a = static.get(t) or {}
            via = a.get("via_symbol")
            if via and via != t and t not in dup and "-" in t:          # a class suffix priced on another class
                o = other_class.setdefault(t, {"priced_as": via, "rows": 0, "first": m, "last": m})
                o["rows"] += 1
                o["last"] = m

    facts = pd.read_parquet(ROOT / "data/sec/pit/facts_extended.parquet", columns=["ticker", "filed", "form"])
    f = facts[(facts.ticker == MERGER_SYMBOL) & facts.form.isin(["10-K", "10-Q"])]
    merged["built_from_cik"] = (static.get(MERGER_SYMBOL) or {}).get("cik")
    merged["last_periodic_filing"] = str(pd.to_datetime(f.filed).max().date()) if len(f) else None

    n_dup = sum(d["rows"] for d in dup.values())
    n_cls = sum(o["rows"] for o in other_class.values())
    flawed = n_dup + merged["rows"] + n_cls
    out = {
        "as_of": "2026-12-04",
        "experiment": "only-size-extended",
        "months": len(months),
        "added_rows": added,
        "already_present_under_a_later_symbol": {"rows": n_dup, "symbols": dup},
        "scored_on_a_predecessor_after_a_merger": {"rows": merged["rows"], "symbols": {MERGER_SYMBOL: merged}},
        "priced_on_another_share_class": {"rows": n_cls, "symbols": other_class},
        "flawed_rows": flawed,
        "flawed_symbols": len(dup) + 1 + len(other_class),
        "share_of_added": round(flawed / added, 4) if added else None,
        "rerun_without_them": False,
        "why_not": ("The rule that admits a company was registered before the result. Dropping rows after "
                    "seeing it would be a second admission rule, which CLAUDE.md priority 3 forbids."),
    }
    OUT.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
