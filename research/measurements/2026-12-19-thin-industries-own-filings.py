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

if __name__ == "__main__":
    own15.TICKERS = TICKERS
    ad18.TICKERS = TICKERS
    ad18.KEYS = KEYS
    cmd = sys.argv[1] if len(sys.argv) > 1 else "fetch"
    if cmd == "passages":
        raise SystemExit(ad18.passages())
    if cmd == "verify":
        raise SystemExit(own15.verify())
    raise SystemExit(own15.fetch())
