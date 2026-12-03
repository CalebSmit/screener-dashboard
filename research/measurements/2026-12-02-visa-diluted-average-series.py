"""Second reader's probe on the share-count note's section 9c (Visa): across every Visa 10-K and
10-Q, does the filing carry class A's diluted weighted average share count, for which periods,
and how far does each sit from the as-converted point count the live page uses?

For each filing it prints the newest period end, every class A diluted weighted-average fact
ending there with its duration in days (a 10-Q carries the quarter and the year to date; a 10-K
only the year), and the cover's class A point count. Read-only; about 130 requests at 0.2 s.
Run: python research/measurements/2026-12-02-visa-diluted-average-series.py
"""
from __future__ import annotations

import re
import sys
import time
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from insider_activity import Edgar, user_agent  # noqa: E402

CIK = 1403161


def filings(ed):
    sub = ed.s.get(f"https://data.sec.gov/submissions/CIK{CIK:010d}.json", timeout=30).json()
    blocks = [sub["filings"]["recent"]]
    for f in sub["filings"].get("files", []):
        time.sleep(0.2)
        blocks.append(ed.s.get("https://data.sec.gov/submissions/" + f["name"], timeout=30).json())
    out = []
    for b in blocks:
        for form, acc, fdate in zip(b["form"], b["accessionNumber"], b["filingDate"]):
            if form in ("10-K", "10-Q") and fdate >= "2011-01-01":
                out.append((fdate, form, acc))
    return sorted(set(out))


def main():
    ua = user_agent()
    if not ua:
        print("no SEC contact identity configured")
        return 3
    ed = Edgar(ua)
    print(f"{'filed':<11}{'form':<6}{'period end':<12}{'days':>5}{'dil avg A (M)':>15}"
          f"{'cover A (M)':>13}  note")
    for fdate, form, acc in filings(ed):
        base = f"https://www.sec.gov/Archives/edgar/data/{CIK}/{acc.replace('-', '')}/"
        time.sleep(0.2)
        try:
            names = [i["name"] for i in ed.s.get(base + "index.json", timeout=30).json()["directory"]["item"]]
        except Exception as e:  # noqa: BLE001
            print(f"{fdate:<11}{form:<6}index failed: {e}")
            continue
        inst = [n for n in names if n.endswith("_htm.xml")] or \
               [n for n in names if re.search(r"-\d{8}\.xml$", n)]
        if not inst:
            print(f"{fdate:<11}{form:<6}no instance")
            continue
        time.sleep(0.2)
        x = ed.s.get(base + inst[0], timeout=60).text
        ctx = {}
        for m in re.finditer(r"<(?:xbrli:)?context id=\"([^\"]+)\">(.*?)</(?:xbrli:)?context>", x, re.S):
            mems = ",".join(re.findall(r"Axis\">([^<]+)<", m.group(2)))
            s = re.findall(r"<(?:xbrli:)?startDate>([^<]+)<", m.group(2))
            e = re.findall(r"<(?:xbrli:)?endDate>([^<]+)<", m.group(2))
            i = re.findall(r"<(?:xbrli:)?instant>([^<]+)<", m.group(2))
            ctx[m.group(1)] = (mems, s[0] if s else None, e[0] if e else (i[0] if i else None))
        dil = []
        for m in re.finditer(r"<us-gaap:WeightedAverageNumberOfDilutedSharesOutstanding\b[^>]*"
                             r"contextRef=\"([^\"]+)\"[^>]*>([^<]+)<", x):
            mems, s, e = ctx.get(m.group(1), ("", None, None))
            if s and e and "ClassA" in mems and mems.count(":") == 1:
                days = (date.fromisoformat(e) - date.fromisoformat(s)).days
                dil.append((e, days, float(m.group(2))))
        cover = None
        for m in re.finditer(r"<dei:EntityCommonStockSharesOutstanding\b[^>]*contextRef=\"([^\"]+)\"[^>]*>([^<]+)<", x):
            if "ClassA" in ctx.get(m.group(1), ("",))[0]:
                cover = float(m.group(2))
        if not dil:
            print(f"{fdate:<11}{form:<6}{'':<12}{'':>5}{'none':>15}"
                  f"{(cover or 0) / 1e6:>13.1f}  NO CLASS A DILUTED AVERAGE")
            continue
        end = max(d[0] for d in dil)
        for e, days, v in sorted(d for d in dil if d[0] == end):
            print(f"{fdate:<11}{form:<6}{e:<12}{days:>5}{v / 1e6:>15.1f}{(cover or 0) / 1e6:>13.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
