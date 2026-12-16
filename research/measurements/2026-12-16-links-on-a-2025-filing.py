"""List the industry_links.json links whose source is a filing made in 2025, and the links on
pages that are not on sec.gov (plan/industry-view.md queue item 0, what was left on 2026-12-15).

Read-only. The filing year is the accession number's middle two digits (0000007084-26-000011 was
accepted in 2026). Run: python research/measurements/2026-12-16-links-on-a-2025-filing.py
"""
import collections
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ACC = re.compile(r"/Archives/edgar/data/(\d+)/(\d{10})(\d{2})(\d{6})/")


def rows():
    d = json.loads((ROOT / "industry_links.json").read_text(encoding="utf-8"))
    out = []
    for sec in ("industries", "stocks"):
        for name, v in d[sec].items():
            for i, link in enumerate(v.get("links", [])):
                src = link.get("source", "")
                m = ACC.search(src)
                if m and m.group(3) == "25":
                    out.append((sec, name, i, link["driver"], link.get("source_name"), src, "2025"))
                elif not m:
                    out.append((sec, name, i, link["driver"], link.get("source_name"), src, "not sec.gov"))
    return out


def main():
    rs = rows()
    by = collections.defaultdict(list)
    for r in rs:
        by[r[5]].append(r)
    kinds = collections.Counter(r[6] for r in rs)
    print(f"{len(rs)} links on {len(by)} pages: {dict(kinds)}")
    for src, group in sorted(by.items(), key=lambda x: (x[1][0][6], x[1][0][4] or "")):
        print(f"[{group[0][6]}] {group[0][4]} | {src}")
        for r in group:
            print(f"      {r[0]}: {r[1]} #{r[2]} {r[3]}")


if __name__ == "__main__":
    main()
