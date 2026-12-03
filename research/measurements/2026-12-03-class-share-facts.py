"""Writes ``data/sec/pit/facts_class.parquet``: the listed line's share count for Visa and Berkshire,
from the per-class facts in each filing's own XBRL instance. 2026-12-03.

WHY. The SEC's ``companyfacts`` carries only facts with no dimension, and these two companies tag
their share counts per class - so the research engine had no usable count for either
(``research/2026-11-19-engine-share-counts.md`` sections 4 and 8: Visa 176 months and Berkshire
123 went from a wrong market value to none). Section 9 of that note is the design and the
criteria, both written before this file:

* **Berkshire:** cover class A x 1,500 + cover class B, dated by the cover's own date.
* **Visa:** class A's diluted weighted average - the company's own as-converted count - for the
  shortest period ending on the filing's newest period end (the quarter in a 10-Q, the year in a
  10-K; section 9e).

The two rules are ``pit_record.berkshire_listed_line`` and ``pit_record.as_converted_average``;
this script only reads the filings and applies them. One row per filing, concept
``pit_record.LISTED_LINE``, in the facts file's own columns, so ``backtest_v2._load_facts`` can
concatenate it. The filed facts each row was made from are kept beside it in
``facts_class_raw.json`` (what a fixture in ``tests/test_class_share_count.py`` quotes).

Resumable: each filing's extracted facts are cached under ``data/sec/pit/class_cache/``, so a run
that is stopped continues. About 260 requests at 0.2 s; Berkshire's instances are large.

    python research/measurements/2026-12-03-class-share-facts.py
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import pit_record as pr  # noqa: E402
from insider_activity import Edgar, user_agent  # noqa: E402

CIKS = {"V": 1403161, "BRK-B": 1067983}
FROM = "2011-01-01"          # the engine's first month is January 2012 and a count is stale at 460 days
OUT = ROOT / "data" / "sec" / "pit" / "facts_class.parquet"
RAW = ROOT / "data" / "sec" / "pit" / "facts_class_raw.json"
CACHE = ROOT / "data" / "sec" / "pit" / "class_cache"
COLUMNS = ["ticker", "concept", "start", "end", "filed", "form", "fp", "val"]


def filings(ed, cik):
    sub = ed.s.get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json", timeout=30).json()
    blocks = [sub["filings"]["recent"]]
    for f in sub["filings"].get("files", []):
        time.sleep(0.2)
        blocks.append(ed.s.get("https://data.sec.gov/submissions/" + f["name"], timeout=30).json())
    out = set()
    for b in blocks:
        for form, acc, fdate in zip(b["form"], b["accessionNumber"], b["filingDate"]):
            if form in ("10-K", "10-Q") and fdate >= FROM:
                out.add((fdate, form, acc))
    return sorted(out)


def extract(ed, cik, acc) -> dict:
    """The class-level facts one filing's instance carries: cover counts by class member, and
    class A's diluted weighted averages by period. Cached per accession."""
    CACHE.mkdir(parents=True, exist_ok=True)
    c = CACHE / f"{acc}.json"
    if c.is_file():
        return json.loads(c.read_text(encoding="utf-8"))
    base = f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc.replace('-', '')}/"
    time.sleep(0.2)
    names = [i["name"] for i in ed.s.get(base + "index.json", timeout=30).json()["directory"]["item"]]
    inst = [n for n in names if n.endswith("_htm.xml")] or \
           [n for n in names if re.search(r"-\d{8}\.xml$", n) and "_" not in n]
    got = {"accession": acc, "instance": inst[0] if inst else None, "cover": [], "class_a_diluted_average": []}
    if inst:
        time.sleep(0.2)
        x = ed.s.get(base + inst[0], timeout=120).text
        ctx = {}
        for m in re.finditer(r"<(?:xbrli:)?context id=\"([^\"]+)\">(.*?)</(?:xbrli:)?context>", x, re.S):
            mems = re.findall(r"dimension=\"([^\"]+)\">\s*([^<\s]+)\s*<", m.group(2))
            s = re.findall(r"<(?:xbrli:)?startDate>([^<]+)<", m.group(2))
            e = re.findall(r"<(?:xbrli:)?endDate>([^<]+)<", m.group(2))
            i = re.findall(r"<(?:xbrli:)?instant>([^<]+)<", m.group(2))
            ctx[m.group(1)] = (mems, s[0].strip() if s else None, (e[0] if e else (i[0] if i else "")).strip())
        for m in re.finditer(r"<dei:EntityCommonStockSharesOutstanding\b[^>]*contextRef=\"([^\"]+)\"[^>]*>([^<]+)<", x):
            mems, _, end = ctx.get(m.group(1), ([], None, ""))
            got["cover"].append({"members": [f"{a}={b}" for a, b in mems], "date": end, "value": float(m.group(2))})
        for m in re.finditer(r"<us-gaap:WeightedAverageNumberOfDilutedSharesOutstanding\b[^>]*"
                             r"contextRef=\"([^\"]+)\"[^>]*>([^<]+)<", x):
            mems, s, end = ctx.get(m.group(1), ([], None, ""))
            if s and len(mems) == 1 and mems[0][1].endswith("CommonClassAMember"):
                got["class_a_diluted_average"].append({"start": s, "end": end, "value": float(m.group(2))})
    c.write_text(json.dumps(got, indent=1), encoding="utf-8")
    return got


def cover_by_class(got: dict) -> dict:
    """{'A': count, 'B': count, ...} from the cover facts on the class-of-stock axis alone."""
    out = {}
    for f in got["cover"]:
        if len(f["members"]) == 1 and "StatementClassOfStockAxis=" in f["members"][0]:
            m = re.search(r"CommonClass([A-Z]\d?)Member$", f["members"][0])
            if m:
                out[m.group(1)] = (f["value"], f["date"])
    return out


def row_for(ticker: str, got: dict):
    """(start, end, value, the filed facts used) for one filing, or None with a reason."""
    if ticker == "BRK-B":
        cls = cover_by_class(got)
        if "A" not in cls or "B" not in cls:
            return None, f"cover classes {sorted(cls)}"
        (a, da), (b, db) = cls["A"], cls["B"]
        return (None, max(da, db), pr.berkshire_listed_line(a, b),
                {"cover_class_a": a, "cover_class_b": b, "cover_date": max(da, db)}), ""
    avgs = sorted({(d["start"], d["end"], d["value"]) for d in got["class_a_diluted_average"]})
    pick = pr.as_converted_average(avgs)
    if pick is None:
        return None, "no class A diluted average"
    return (pick[0], pick[1], pick[2], {"class_a_diluted_averages": [list(a) for a in avgs]}), ""


def main() -> int:
    ua = user_agent()
    if not ua:
        print("no SEC contact identity configured")
        return 3
    ed = Edgar(ua)
    rows, raw, missing = [], [], []
    for t, cik in CIKS.items():
        fl = filings(ed, cik)
        print(f"{t}: {len(fl)} 10-K/10-Q filings from {fl[0][0]} to {fl[-1][0]}", flush=True)
        for fdate, form, acc in fl:
            try:
                got = extract(ed, cik, acc)
            except Exception as e:  # noqa: BLE001 - say which filing and carry on; a rerun retries it
                missing.append((t, fdate, form, acc, f"fetch failed: {e!r}"[:160]))
                continue
            r, why = row_for(t, got)
            if r is None:
                missing.append((t, fdate, form, acc, why))
                continue
            start, end, val, used = r
            rows.append({"ticker": t, "concept": pr.LISTED_LINE, "start": start, "end": end, "filed": fdate,
                         "form": form, "fp": None, "val": float(val)})
            raw.append({"ticker": t, "filed": fdate, "form": form, "accession": acc, "instance": got["instance"],
                        "listed_line": float(val), **used})
            print(f"  {fdate} {form:<5} {end}  {val / 1e6:>10.1f}M", flush=True)
    d = pd.DataFrame(rows, columns=COLUMNS)
    for c in ("start", "end", "filed"):
        d[c] = pd.to_datetime(d[c], errors="coerce")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    d.to_parquet(OUT, index=False)
    RAW.write_text(json.dumps(raw, indent=1), encoding="utf-8")
    print(f"\nwrote {OUT.relative_to(ROOT)}: {len(d)} rows ({d.groupby('ticker').size().to_dict()})")
    print(f"not used: {len(missing)}")
    for m in missing:
        print("  ", *m)
    return 0


if __name__ == "__main__":
    sys.exit(main())
