"""Fetch the current 10-K of the last companies `plan/industry-view.md` queue item 10 names, and write
the passages a first reader needs (the 2026-12-18 scripts' method, unchanged).

Named by the 2026-12-18 (13:00) log's Next and note section 17's last line:
- Engineering & Construction, all 4 members of the published run (2026-12-18): EME, FIX, J, PWR.
  The industry row is empty ("researched, none found") and no member was read on its own filing.
- the data-centre REITs' electricity: DLR, EQIX (REIT - Specialty; the row is empty);
- Berkshire Hathaway (BRK-B; Insurance - Diversified, empty row) and Loews (L).

Method, written before any page was fetched:
- the CIK from data/sec/company_tickers.json; the newest form "10-K" in the company's submissions
  (data.sec.gov), its primary document; one request every 1.5 s, stop on the first 403;
- pages kept, as served, under the gitignored data/sec/filings_10b/ (untrusted: read as text only);
- every passage around the words in KEYS is written to data/sec/filings_10b/<T>.passages.txt.
- **The bar** is rule 4 of the plan, as on 2026-12-18: the filing calls the commodity a main / major /
  principal / primary raw material, cost or source of revenue, or its most significant exposure, or
  says its price moved results in a named year. A commodity named in a list of things used, or in a
  list of risks, does not count. Electricity counts for a data-centre owner only if the filing calls
  power a main / significant operating cost or says its price moved results; a sentence that
  customers reimburse it is recorded beside the link if the page says so (as the utilities' fuel
  recovery is). "None found" goes in `checked` with what the filing does say.
- For a conglomerate (Berkshire, Loews) a link is written only where the filing says the commodity
  moved the *company's* results, not only a subsidiary's revenue line, and names the subsidiary.

Writes nothing in the repo. Run:
    python research/measurements/2026-12-19-thin-industries-own-filings.py [fetch|passages|verify]
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


own15 = _load("own15", "2026-12-15-checked-companies-own-filings.py")
ad18 = _load("ad18", "2026-12-18-aerospace-defense-own-filings.py")

TICKERS = ["EME", "FIX", "J", "PWR", "DLR", "EQIX", "BRK-B", "L"]
KEYS = ["raw material", "commodit", "steel", "copper", "aluminum", "fuel", "diesel", "material cost",
        "input cost", "electricity", "power cost", "energy cost", "price of power", "utility cost",
        "natural gas", "crude oil"]

def spans_of(page: str, keys: list[str], before: int = 450, after: int = 550) -> list[tuple[int, int]]:
    """Every window around every key, merged only where windows overlap.

    Replaces `ad18.passages`' merge, found wrong on 2026-12-19: it merged each new window into the
    *last* span whenever the new window started before that span's end - true of any match earlier
    in the page than one already seen - so a later key's earlier passages were folded into the wrong
    span and lost (EMCOR: 1 passage where its 10-K has two on copper and steel).
    """
    import re
    wins = sorted((max(0, m.start() - before), m.start() + after)
                  for key in keys for m in re.finditer(re.escape(key), page, re.I))
    merged: list[tuple[int, int]] = []
    for a, b in wins:
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(b, merged[-1][1]))
        else:
            merged.append((a, b))
    return merged


def passages(tickers: list[str], keys: list[str]) -> int:
    import json
    index = json.loads((own15.CACHE / "index.json").read_text(encoding="utf-8"))
    for t in tickers:
        page = own15.text_of((own15.CACHE / f"{t}.htm").read_text(encoding="utf-8"))
        merged = spans_of(page, keys)
        out = [f"{t} {index[t]}"] + [f"\n--- [{a}] ...{page[a:b]}..." for a, b in merged]
        (own15.CACHE / f"{t}.passages.txt").write_text("\n".join(out), encoding="utf-8")
        print(f"{t}: {len(merged)} passages, {sum(b - a for a, b in merged):,} chars")
    return 0


# The words that would carry rule 4's bar, for re-checking a "none found" whose passages came from
# the faulty merge (the 2026-12-18 industries): any hit is read; none means the reading stands.
BAR = ["principal raw material", "primary raw material", "main raw material", "major raw material",
       "most important raw material", "most significant raw material", "significant raw material",
       "key raw material", "principal material", "most significant commodit", "primarily steel",
       "primarily copper", "primarily aluminum", "largest expense", "largest cost"]


def bar_check(tickers: list[str]) -> int:
    import re
    for t in tickers:
        page = own15.text_of((own15.CACHE / f"{t}.htm").read_text(encoding="utf-8"))
        hits = [(k, m.start()) for k in BAR for m in re.finditer(re.escape(k), page, re.I)]
        print(f"{t}: {len(hits)} bar phrase(s)")
        for k, h in hits[:4]:
            print(f"   [{k}] ...{page[max(0, h - 250): h + 300]}...")
    return 0


# The same session's second task (plan queue item 10's remainder, note section 17's last bullet): the
# four older links that read like lists - SWK steel, VRT steel, CARR steel-and-aluminum and copper -
# re-read against rule 4 itself, not against their sentence. Same bar, same fetch; a link whose filing
# says no more than a list comes out, and its filing's strongest words go in `checked` or stay beside a
# link that does clear the bar. Usage: `fetch SWK,VRT,CARR`, `passages SWK,VRT,CARR`, `barcheck ...`.
RECHECK = ["SWK", "VRT", "CARR"]

if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] in ("fetch", "passages", "verify"):
        TICKERS = sys.argv[2].split(",")
    own15.TICKERS = TICKERS
    cmd = sys.argv[1] if len(sys.argv) > 1 else "fetch"
    if cmd == "passages":
        raise SystemExit(passages(TICKERS, KEYS))
    if cmd == "barcheck":
        raise SystemExit(bar_check(sys.argv[2].split(",")))
    if cmd == "verify":
        raise SystemExit(own15.verify())
    raise SystemExit(own15.fetch())
