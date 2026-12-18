"""(Aerospace & Defense copy, same method - see the bottom of this docstring.)

Fetch each Specialty Industrial Machinery company's current 10-K for plan/industry-view.md queue
item 10 (the industries the research left thin), and write the passages a first reader needs.

The industry row in `industry_links.json` is empty ("researched, none found") and only Eaton and
A. O. Smith are pinned. The other 15 members of the published run (2026-12-18) are read here on their
own filing: AME, CMI, DOV, EMR, GEV, GNRC, IEX, IR, ITW, NDSN, OTIS, PH, PNR, ROK, XYL.

Method, written before any page was fetched (the same as 2026-12-15's script):
- the CIK from data/sec/company_tickers.json; the newest form "10-K" in the company's submissions
  (data.sec.gov), its primary document;
- one request every 1.5 s, stop on the first 403;
- pages kept, as served, under the gitignored data/sec/filings_10b/ (untrusted: read as text only);
- for each company, every passage around the words a reader looks for (KEYS) is written to
  data/sec/filings_10b/<T>.passages.txt, so the first reader writes from the page.
- The bar a link must clear is rule 4 of the plan: the filing calls the commodity a main / major /
  principal raw material or cost, or says its price moved results - not a commodity named in a list of
  risks. "None found" goes in the file's `checked` block with what the filing does say.

Aerospace & Defense (the same session, after Specialty Industrial Machinery): the 12 members of the
published run, GE included (in `checked` from 2026-12-13, never read on its own filing for this);
"titanium" and "fuel" added to KEYS before any page was read. Same bar.

Writes nothing in the repo. Run:
    python research/measurements/2026-12-18-aerospace-defense-own-filings.py [fetch|passages|verify]
"""
from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

_spec = importlib.util.spec_from_file_location(
    "own15", Path(__file__).with_name("2026-12-15-checked-companies-own-filings.py"))
own15 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(own15)

CACHE = own15.CACHE
TICKERS = ["AXON", "BA", "GD", "GE", "HII", "HWM", "LHX", "LMT", "NOC", "RTX", "TDG", "TXT"]
KEYS = ["raw material", "commodit", "steel", "copper", "aluminum", "nickel", "titanium", "fuel",
        "material cost", "input cost"]


def passages() -> int:
    for t in TICKERS:
        page = own15.text_of((CACHE / f"{t}.htm").read_text(encoding="utf-8"))
        spans = []
        for key in KEYS:
            for m in re.finditer(re.escape(key), page, re.I):
                a, b = max(0, m.start() - 450), m.start() + 550
                if spans and a <= spans[-1][1]:
                    spans[-1] = (spans[-1][0], max(b, spans[-1][1]))
                else:
                    spans.append((a, b))
                spans.sort()
        merged = []
        for a, b in sorted(spans):
            if merged and a <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(b, merged[-1][1]))
            else:
                merged.append((a, b))
        out = [f"{t} {json.loads((CACHE / 'index.json').read_text(encoding='utf-8'))[t]}"]
        out += [f"\n--- [{a}] ...{page[a:b]}..." for a, b in merged]
        (CACHE / f"{t}.passages.txt").write_text("\n".join(out), encoding="utf-8")
        print(f"{t}: {len(merged)} passages, {sum(b - a for a, b in merged):,} chars")
    return 0


if __name__ == "__main__":
    own15.TICKERS = TICKERS
    cmd = sys.argv[1] if len(sys.argv) > 1 else "fetch"
    if cmd == "passages":
        raise SystemExit(passages())
    if cmd == "verify":
        raise SystemExit(own15.verify())
    raise SystemExit(own15.fetch())
