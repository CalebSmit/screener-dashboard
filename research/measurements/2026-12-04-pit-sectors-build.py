"""Build `research/experiments/pit_sectors.json`: each v2 stock-month's GICS sector as that month's
own revision of the S&P 500 constituents list gave it (2026-12-04, 13:00).

Why: backtest v2 ranked every month within Yahoo's *today's* sectors, while the live screener ranks
within the GICS sector of the list current when it runs - two differences (taxonomy and time) that
put 7.5% of stock-months, 11.1% in 2012-2019, in another peer group
(`research/2026-12-04-pit-sector-labels.md`, whose section 7 proposal was ACCEPTED by its second
reader the same day). `backtest_v2.with_pit_sectors` substitutes these labels at rank time; the
cached monthly metrics are not rebuilt.

The rules it follows, from that proposal:

* The labels come **only from the cached revisions** (`data/survivorship/wiki_revisions/`), keyed by
  the revision `universe_history.load_cache()` names for each month. Nothing is fetched: a missing
  revision stops the build rather than leaving a month half-labelled.
* A stock-month is matched by symbol, else by SEC registrant number - the measurement's own `match`.
* The accepted sector names are exactly the keys of the table registered for the survivorship test
  on 2026-12-03 (`SECTOR_LABEL` in `research/measurements/2026-12-03-extended-inputs.py`), written
  as GICS names, the live engine's taxonomy. The two old spellings of Telecommunication Services
  are one name. A label outside the table (one revision spells "Communications Services") is left
  out - the stock-month keeps the engine's own label, and the build prints the count.

Stored run-length encoded per ticker: `[[first_month, sector], ...]`, a new entry whenever the
label changes between two months the ticker is in a build. Covers every ticker in
`cache/v2_metrics` and `cache/v2_metrics_extended`.

    python research/measurements/2026-12-04-pit-sectors-build.py
"""
from __future__ import annotations

import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import backtest_v2 as v2  # noqa: E402

_MEAS = Path(__file__).resolve().parent


def _load(name: str, fname: str):
    spec = importlib.util.spec_from_file_location(name, _MEAS / fname)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def gics_name(raw: str | None, table: dict) -> str | None:
    """The live engine's name for a revision's sector, or None where the registered table has none."""
    if not raw or raw not in table:
        return None
    if raw in ("Telecommunication Services", "Telecommunications Services"):
        return "Telecommunication Services"
    return raw


def month_tickers(metrics_dir: Path) -> dict[str, list[str]]:
    out = {}
    for p in sorted(metrics_dir.glob("*.parquet")):
        try:
            if not pd.Timestamp(p.stem).is_month_end:
                continue
        except ValueError:
            continue
        out[p.stem] = [str(t) for t in pd.read_parquet(p, columns=["Ticker"])["Ticker"]]
    return out


def main() -> dict:
    xi = _load("extended_inputs", "2026-12-03-extended-inputs.py")
    me = _load("pit_sector_labels", "2026-12-04-pit-sector-labels.py")
    cur = month_tickers(v2.METRICS_DIR)
    ext = month_tickers(v2.EXTENDED_METRICS_DIR) if v2.EXTENDED_METRICS_DIR.is_dir() else {}
    months = sorted(set(cur) | set(ext))
    then = xi.sectors_by_month(months, True, log=lambda *_: None)
    empty = [m for m in months if not then[m]]
    if empty:
        raise SystemExit(f"no cached revision for {len(empty)} month(s), e.g. {empty[:3]} - run "
                         "research/measurements/2026-12-04-pit-sector-labels.py once online first")
    snaps = __import__("universe_history").load_cache()
    ciks = v2._load_ciks(ROOT)
    month_ciks = v2._load_month_ciks(ROOT)

    series: dict[str, list] = {}
    last: dict[str, str | None] = {}
    unlabelled = Counter()
    n = 0
    for m in months:
        mc = month_ciks.get(m, {})
        for t in sorted(set(cur.get(m, [])) | set(ext.get(m, []))):
            n += 1
            row = me.match(t, then[m], mc, ciks)
            raw = (row or {}).get("gics_sector")
            s = gics_name(raw, xi.SECTOR_LABEL)
            if s is None:
                unlabelled[raw or "(no row)"] += 1
            if t not in last or last[t] != s:
                series.setdefault(t, []).append([m, s])
                last[t] = s
    out = {
        "built_by": "python research/measurements/2026-12-04-pit-sectors-build.py",
        "note": "research/2026-12-04-pit-sector-labels.md",
        "label_table": "research/measurements/2026-12-03-extended-inputs.py SECTOR_LABEL",
        "revisions": {m: str(snaps[m].revid) for m in months},
        "stock_months": n,
        "unlabelled": dict(sorted(unlabelled.items())),
        "tickers": dict(sorted(series.items())),
    }
    path = ROOT / v2.PIT_SECTORS
    path.write_text(json.dumps(out, indent=0, sort_keys=False) + "\n", encoding="utf-8")
    print(f"{len(months)} months, {n} stock-months, {len(series)} tickers; "
          f"unlabelled {sum(unlabelled.values())}: {dict(unlabelled)}")
    print(f"wrote {path.relative_to(ROOT)} ({path.stat().st_size:,} bytes)")
    return out


if __name__ == "__main__":
    main()
