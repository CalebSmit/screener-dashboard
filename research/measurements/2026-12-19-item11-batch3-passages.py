"""plan/industry-view.md queue item 11, third batch (2026-12-19, 13:00): the census flags whose sentence
comes from a list of materials - Dover (steel, copper), Amphenol (copper, gold), Kraft Heinz (dairy, meat,
coffee), Mondelez (cocoa, sugar), PulteGroup (lumber), Keurig Dr Pepper (aluminum, corn).

The bar is rule 4 as the 06:00 session read it (note sections 20-22), written here before any passage was
read: the filing calls the commodity a main / major / principal / primary / most significant raw material,
cost or revenue source, or says its price moved results in a named year (MD&A). A commodity named in a list
of things used - "including", "such as", "particularly", "especially" followed by several items - does not
count by itself. "Large quantities of commodities, including ..." is a list. The MD&A is searched for each
commodity's name next to a reported year's cost or margin change.

Pages are the current 10-Ks fetched by 2026-12-19-thin-industries-own-filings.py into the gitignored
data/sec/filings_10b/ (untrusted; read as text). Writes <T>.b3.txt there; nothing in the repo.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("thin", HERE / "2026-12-19-thin-industries-own-filings.py")
thin = importlib.util.module_from_spec(spec)
spec.loader.exec_module(thin)
own15 = thin.own15

KEYS = {
    "DOV": ["copper", "steel", "raw material"],
    "APH": ["copper", "gold", "precious metal", "raw material"],
    "KHC": ["dairy", "meat", "coffee", "commodit"],
    "MDLZ": ["cocoa", "sugar", "commodit"],
    "PHM": ["lumber", "building material"],
    "KDP": ["aluminum", "corn", "sweetener", "principal raw", "commodit", "coffee cost", "green coffee"],
    # Fourth batch, the same session (note section 24), same bar: the "principal raw materials" list
    # sentences the census cannot flag because they carry "principal" - General Mills's grains and meat
    # (and the Packaged Foods row), Hormel's pork and feed grain (and the row's meat) - and Hershey's
    # sugar on the Confectioners row (its cocoa read alongside, since Hershey inherits both).
    "GIS": ["wheat", "oats", "grain", "meat", "principal raw", "commodit"],
    "HRL": ["pork", "hog", "turkey", "grain", "feed", "principal raw"],
    "HSY": ["cocoa", "sugar", "most significant raw", "commodit"],
}


def main(tickers: list[str]) -> int:
    index = json.loads((own15.CACHE / "index.json").read_text(encoding="utf-8"))
    for t in tickers:
        page = own15.text_of((own15.CACHE / f"{t}.htm").read_text(encoding="utf-8"))
        spans = thin.spans_of(page, KEYS[t], before=300, after=400)
        out = [f"{t} {index[t]['url']}"] + [f"\n--- [{a}] ...{page[a:b]}..." for a, b in spans]
        (own15.CACHE / f"{t}.b3.txt").write_text("\n".join(out), encoding="utf-8")
        print(f"{t}: {len(spans)} passages, {sum(b - a for a, b in spans):,} chars")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1].split(",") if len(sys.argv) > 1 else list(KEYS)))
