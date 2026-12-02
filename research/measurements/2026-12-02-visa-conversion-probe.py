"""Probe: does a Visa filing's XBRL instance carry the class B / class C conversion rates, or an
as-converted class A share count, that a class-level market value could be built from?

Prints every fact whose element name mentions conversion, as-converted or equivalent, with its
context's class member, for a handful of Visa filings across 2010-2026. Read-only.
Run: python research/measurements/2026-12-02-visa-conversion-probe.py
"""
from __future__ import annotations

import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from insider_activity import Edgar, user_agent  # noqa: E402

CIK = 1403161
ACCS = ["0001193125-10-265236", "0001403161-13-000011", "0001403161-16-000058",
        "0001403161-19-000050", "0001403161-22-000081", "0001403161-26-000134"]
PAT = re.compile(r"<([\w-]+:[\w]*(?:Conver|AsConvert|Equivalent)[\w]*)\b([^>]*)>([^<]{1,40})<", re.I)


def main():
    ua = user_agent()
    if not ua:
        print("no SEC contact identity configured")
        return 3
    ed = Edgar(ua)
    for acc in ACCS:
        base = f"https://www.sec.gov/Archives/edgar/data/{CIK}/{acc.replace('-', '')}/"
        names = [i["name"] for i in ed.s.get(base + "index.json", timeout=30).json()["directory"]["item"]]
        inst = [n for n in names if n.endswith("_htm.xml")] or \
               [n for n in names if re.search(r"-\d{8}\.xml$", n)]
        time.sleep(0.2)
        x = ed.s.get(base + inst[0], timeout=60).text
        ctx = {}
        for m in re.finditer(r"<(?:xbrli:)?context id=\"([^\"]+)\">(.*?)</(?:xbrli:)?context>", x, re.S):
            mems = re.findall(r"Axis\">([^<]+)<", m.group(2))
            per = re.findall(r"<(?:xbrli:)?(?:instant|endDate)>([^<]+)<", m.group(2))
            ctx[m.group(1)] = (",".join(mems) or "-", per[-1] if per else "")
        seen = set()
        print(f"\n== {acc} [{inst[0]}]")
        for m in PAT.finditer(x):
            cref = re.search(r"contextRef=\"([^\"]+)\"", m.group(2))
            mem, end = ctx.get(cref.group(1), ("?", "?")) if cref else ("?", "?")
            key = (m.group(1), mem, end)
            if key in seen or len(seen) > 40:
                continue
            seen.add(key)
            print(f"  {m.group(1):<70} {mem[:70]:<70} {end} {m.group(3).strip()}")
        time.sleep(0.2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
