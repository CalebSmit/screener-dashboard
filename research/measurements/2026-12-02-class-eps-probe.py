"""Probe: does each filing's XBRL instance carry EPS and net income per share class, so that an
as-converted share count on the listed line's basis can be read as net income / that class's EPS?

Visa reports EPS per class A share on an as-converted basis; Berkshire per class A equivalent
share. Prints, per filing, the duration EPS facts with their class member and the period's net
income. Read-only. Run: python research/measurements/2026-12-02-class-eps-probe.py
"""
from __future__ import annotations

import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from insider_activity import Edgar, user_agent  # noqa: E402

FILINGS = {
    1403161: ["0001403161-13-000011", "0001403161-19-000050", "0001403161-26-000134"],
    1067983: ["0001157523-12-004238", "0001193125-17-056969", "0001193125-26-452412"],
}
CONCEPTS = ("EarningsPerShareDiluted", "EarningsPerShareBasic", "NetIncomeLoss",
            "WeightedAverageNumberOfDilutedSharesOutstanding",
            "WeightedAverageNumberOfSharesOutstandingBasic")


def main():
    ua = user_agent()
    if not ua:
        print("no SEC contact identity configured")
        return 3
    ed = Edgar(ua)
    for cik, accs in FILINGS.items():
        for acc in accs:
            base = f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc.replace('-', '')}/"
            names = [i["name"] for i in ed.s.get(base + "index.json", timeout=30).json()["directory"]["item"]]
            inst = [n for n in names if n.endswith("_htm.xml")] or \
                   [n for n in names if re.search(r"-\d{8}\.xml$", n)]
            time.sleep(0.2)
            x = ed.s.get(base + inst[0], timeout=60).text
            ctx = {}
            for m in re.finditer(r"<(?:xbrli:)?context id=\"([^\"]+)\">(.*?)</(?:xbrli:)?context>", x, re.S):
                mems = re.findall(r"Axis\">([^<]+)<", m.group(2))
                s = re.findall(r"<(?:xbrli:)?startDate>([^<]+)<", m.group(2))
                e = re.findall(r"<(?:xbrli:)?endDate>([^<]+)<", m.group(2))
                if s and e:
                    ctx[m.group(1)] = (",".join(mems) or "-", s[0], e[0])
            print(f"\n== CIK {cik} {acc}")
            rows = set()
            for c in CONCEPTS:
                for m in re.finditer(rf"<us-gaap:{c}\b[^>]*contextRef=\"([^\"]+)\"[^>]*>([^<]+)<", x):
                    if m.group(1) in ctx:
                        mem, s, e = ctx[m.group(1)]
                        rows.add((e, s, c, mem, m.group(2)))
            newest = max((r[0] for r in rows), default=None)
            for r in sorted(rows):
                if r[0] == newest:
                    print(f"  {r[1]}..{r[0]} {r[2]:<48} {r[3][:60]:<60} {r[4]}")
            time.sleep(0.2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
