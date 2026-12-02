"""Probe: do Visa's and Berkshire's own filings carry a per-class share count?

`companyfacts` drops dimensional facts, so a cover-page count tagged per share class
(dei:EntityCommonStockSharesOutstanding on us-gaap:StatementClassOfStockAxis) never reaches it.
This reads, for a few filings of each company, the filing's own XBRL instance from the EDGAR
archive and prints every EntityCommonStockSharesOutstanding fact with its class member.

Read-only; writes nothing. Uses the owner's SEC contact identity (insider_activity.user_agent).
Run: python research/measurements/2026-12-02-class-share-counts-probe.py
"""
from __future__ import annotations

import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from insider_activity import Edgar, user_agent  # noqa: E402

CIKS = {"V": 1403161, "BRK-B": 1067983}
FORMS = {"10-K", "10-Q"}
PICK = 6  # filings per company, spread across the history


def filings(ed, cik):
    sub = ed.s.get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json", timeout=30).json()
    rows = []
    def add(block):
        for f, a, d, p in zip(block["form"], block["accessionNumber"], block["filingDate"],
                              block["primaryDocument"]):
            if f in FORMS:
                rows.append((d, f, a, p))
    add(sub["filings"]["recent"])
    for extra in sub["filings"].get("files", []):
        time.sleep(0.15)
        add(ed.s.get("https://data.sec.gov/submissions/" + extra["name"], timeout=30).json())
    return sorted(rows)


def instance_facts(ed, cik, acc):
    base = f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc.replace('-', '')}/"
    idx = ed.s.get(base + "index.json", timeout=30).json()
    names = [i["name"] for i in idx["directory"]["item"]]
    cand = [n for n in names if n.endswith("_htm.xml")] or \
           [n for n in names if re.search(r"-\d{8}\.xml$", n) and "_" not in n]
    if not cand:
        return None, names
    time.sleep(0.15)
    x = ed.s.get(base + cand[0], timeout=60).text
    # contexts with their class member, if any
    ctx = {}
    for m in re.finditer(r"<(?:xbrli:)?context id=\"([^\"]+)\">(.*?)</(?:xbrli:)?context>", x, re.S):
        mem = re.findall(r"StatementClassOfStockAxis\">([^<]+)<", m.group(2))
        inst = re.findall(r"<(?:xbrli:)?instant>([^<]+)<", m.group(2))
        ctx[m.group(1)] = (mem[0] if mem else "(no class axis)", inst[0] if inst else "")
    out = []
    for m in re.finditer(r"<dei:EntityCommonStockSharesOutstanding[^>]*contextRef=\"([^\"]+)\"[^>]*>([^<]+)<",
                         x):
        out.append((ctx.get(m.group(1), ("?", "?")), m.group(2)))
    return cand[0], out


def main():
    ua = user_agent()
    if not ua:
        print("no SEC contact identity configured; cannot probe")
        return 3
    ed = Edgar(ua)
    for t, cik in CIKS.items():
        rows = filings(ed, cik)
        print(f"\n== {t} (CIK {cik}): {len(rows)} 10-K/10-Q filings, {rows[0][0]} .. {rows[-1][0]}")
        step = max(1, len(rows) // PICK)
        for d, f, a, p in rows[::step][:PICK] + [rows[-1]]:
            time.sleep(0.2)
            try:
                name, facts = instance_facts(ed, cik, a)
            except Exception as e:  # a probe: say what failed and carry on
                print(f"  {d} {f} {a}: ERROR {e!r}")
                continue
            if name is None:
                print(f"  {d} {f} {a}: no instance found among {len(facts)} files (inline XBRL only?)")
                continue
            print(f"  {d} {f} {a} [{name}]")
            for (mem, inst), v in facts:
                print(f"      {mem:<45} as of {inst}: {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
