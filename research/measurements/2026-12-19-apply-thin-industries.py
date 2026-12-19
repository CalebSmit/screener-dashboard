"""Apply the 2026-12-19 (weekend 06:00) reading of the last companies `plan/industry-view.md` queue item
10 names: Engineering & Construction (EME, FIX, J, PWR), the data-centre REITs' electricity (DLR,
EQIX), Berkshire Hathaway and Loews.

Pages fetched by 2026-12-19-thin-industries-own-filings.py (index: data/sec/filings_10b/index.json),
under the bar written into that script before any page was read (plan rule 4; for a conglomerate the
commodity must move the company's results, not one subsidiary's line).

Every `evidence` and `seen` is the page's own words (checked by `... thin-industries-own-filings.py
verify`). `second_reader` is what a second reader, given the filing and the sentence only, found -
research/2026-12-13-commodity-ties.md section 19.

Idempotent: re-running rewrites the same entries.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
INDEX = ROOT / "data" / "sec" / "filings_10b" / "index.json"
FILE = ROOT / "industry_links.json"

NAME = {"DLR": "Digital Realty", "EQIX": "Equinix"}
FISCAL = {}

# ticker -> [(driver, key, why, evidence, seen, second_reader)]
LINKS = {
    "DLR": [("electricity", None,
             # first draft "Utilities, chiefly electric power, are its largest expense" - the second
             # reader: the page says "largest expense category" and never says power is most of it
             "Utilities, power among them, are its largest expense category; it passes the vast majority through to customers.",
             "With regard to utilities expense, which is our largest expense category, the vast majority of the expense is passed directly through to our customers",
             "the cost of electric power and other utilities is a significant component of operating expenses",
             "confirmed after rewording")],
    "EQIX": [("electricity", None,
              # first draft "the main commodity ... cut its 2025 European costs" - the second reader:
              # the page says EMEA, and its cost of revenues; "main" became the page's "primarily"
              "Electricity is the primary commodity price it names; lower power prices cut its 2025 EMEA cost of revenues.",
              "fluctuations in the prices of certain commodities, primarily electricity",
              "EMEA cost of revenues was primarily due to lower utilities costs as a result of decreases in power prices in Germany, Netherlands and the United Kingdom",
              "confirmed after rewording")],
}

CHECKED = {
    # first draft "names raw materials only as an inventory line" - written from passages the faulty
    # merge had cut (see the fetch script's spans_of); the second reader quoted the Item 7A sentence
    "EME": "No main commodity named: copper and steel are examples of the commodity price risk on its materials, as is gasoline for its fleet of about 14,400 vehicles ({url}).",
    "FIX": "No main commodity named: commodities and finished products are 40-45% of its average project cost, but the materials are listed (ductwork, pipe, wire, fabricated steel and sheet metal), and it says the increased costs are in many cases recoverable and not expected to be material ({url}).",
    "J": "No commodity named as its own cost: commodity prices (oil, gas, battery materials, fertilizers) are named as affecting its customers' investment decisions ({url}).",
    "PWR": "No main commodity named: copper, steel and aluminum are listed among materials whose prices it can bear on fixed-price contracts ({url}).",
    "BRK-B": "No commodity is a main cost or revenue of the whole company: subsidiaries name their own (BNSF's fuel expense fell $256 million in 2025 on lower fuel prices; Pilot's fuel sales; Marmon's copper), each a small part of its results ({url}).",
    "L": "No commodity named: its pipeline subsidiary, Boardwalk, says its businesses have little to no direct commodity price exposure ({url}).",
}


def link(t: str, row: tuple, index: dict) -> dict:
    driver, key, why, evidence, seen, second = row
    year = FISCAL.get(t, 2025)
    return {"driver": driver, "key": key, "role": "buys", "why": why, "source": index[t]["url"],
            "source_name": f"{NAME[t]} 10-K (fiscal {year})", "evidence": evidence,
            "second_reader": second, "seen": seen}


def main() -> int:
    index = json.loads(INDEX.read_text(encoding="utf-8"))
    data = json.loads(FILE.read_text(encoding="utf-8"))
    for t, rows in LINKS.items():
        data["stocks"][t] = {"links": [link(t, r, index) for r in rows]}
    for t, note in CHECKED.items():
        data["checked"][t] = note.replace("{url}", index[t]["url"])
    data["stocks"] = dict(sorted(data["stocks"].items()))
    FILE.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"pinned {len(LINKS)} companies ({sum(len(r) for r in LINKS.values())} links); checked {len(CHECKED)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
