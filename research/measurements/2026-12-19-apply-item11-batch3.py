"""Apply the 2026-12-19 (13:00) third batch of plan/industry-view.md queue item 11: Dover, Amphenol,
Kraft Heinz, Mondelez, PulteGroup, Keurig Dr Pepper - read against plan rule 4 on each company's current
10-K (fetched by 2026-12-19-thin-industries-own-filings.py; passages by 2026-12-19-item11-batch3-passages.py).

- A link whose filing says no more than a list comes out, from the company and from any industry row that
  carries the same sentence (Beverages - Non-Alcoholic's aluminum is Keurig Dr Pepper's sentence).
- A link the filing does single out, but whose sentence was written from a list, is re-pinned to the words
  that single it out (Mondelez's cocoa, Kraft Heinz's dairy and coffee; Packaged Foods' dairy row is Kraft
  Heinz's sentence).
- A company left with no link keeps an empty list and gets a `checked` line (the 06:00 session's rule).

research/2026-12-13-commodity-ties.md section 23 has the reading and the second reader's. Idempotent.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
INDEX = ROOT / "data" / "sec" / "filings_10b" / "index.json"
FILE = ROOT / "industry_links.json"

REMOVE_STOCK = {"DOV": {"steel", "copper"}, "APH": {"copper", "gold"}, "PHM": {"lumber"},
                "MDLZ": {"sugar"}, "KHC": {"meat"}, "KDP": {"aluminum", "corn", "coffee"}}
REMOVE_ROW = {"Beverages - Non-Alcoholic": {"aluminum"}}

DAIRY = {
    "why": "It calls dairy products one of its key commodities, and hard to hedge.",
    "evidence": "hedging our costs for one of our key commodities, dairy products, is difficult because dairy futures markets are not as liquid",
    "seen": "For example, hedging our costs for one of our key commodities, dairy products, is difficult because dairy futures markets are not as liquid as many other commodities futures markets.",
}
REPIN_STOCK = {
    ("MDLZ", "cocoa"): {
        "why": "Cocoa is a critical raw material for its chocolate and biscuits; cocoa in particular raised its costs in 2025.",
        "evidence": "cocoa, which is a critical raw material for our chocolate and biscuits & baked snacks portfolios",
        "seen": "We experienced significantly higher operating costs, including higher overall raw material (particularly cocoa) that have continued to rise.",
    },
    ("KHC", "dairy products"): DAIRY,
    ("KHC", "coffee beans"): {
        "why": "In 2025 it raised some North American prices to mitigate higher input costs, mainly coffee.",
        "evidence": "Higher pricing was taken in certain categories to mitigate higher input costs, primarily in coffee.",
        "seen": "Higher pricing was taken in certain categories to mitigate higher input costs, primarily in coffee.",
    },
}
REPIN_ROW = {("Packaged Foods", "dairy products"): DAIRY}

CHECKED = {
    "DOV": "No main commodity named: it uses 'a wide variety of raw materials, primarily metals and semi-processed or finished components', and 'commodity pricing can be volatile, particularly for various grades of steel, copper, aluminum and select other commodities' - a list ({url}).",
    "APH": "No main commodity named: it 'purchases a wide variety of raw materials ... including (i) precious metals such as gold, silver and palladium, (ii) aluminum, steel, copper, titanium and metal alloy products (iii) copper wire and optical fiber, and (iv) plastic materials' - a list ({url}).",
    "KDP": "No main commodity named: its 'principal raw materials' list runs from green coffee and water to cans, bottles, sweeteners, fruit, cocoa, teas and juices (about 55% of cost of sales), and its 'principal commodities risks' list names nine; coffee has its own sourcing paragraph on price volatility, but the filing does not call it a main cost ({url}).",
    "PHM": "No main commodity named: 'the cost of certain building materials, especially lumber, steel, concrete, resin, copper, and petroleum-based materials, is influenced by changes in global commodity prices' - six items ({url}).",
}


def _repin(links: list[dict], driver: str, new: dict) -> int:
    n = 0
    for x in links:
        if x["driver"] == driver:
            x.update(new)
            x["second_reader"] = "confirmed after re-pinning (2026-12-19, section 23)"
            n += 1
    return n


def main() -> int:
    index = json.loads(INDEX.read_text(encoding="utf-8"))
    data = json.loads(FILE.read_text(encoding="utf-8"))
    for t, drivers in REMOVE_STOCK.items():
        links = data["stocks"][t]["links"]
        data["stocks"][t]["links"] = [x for x in links if x["driver"] not in drivers]
        print(t, len(links), "->", len(data["stocks"][t]["links"]), "links")
    for ind, drivers in REMOVE_ROW.items():
        links = data["industries"][ind]["links"]
        data["industries"][ind]["links"] = [x for x in links if x["driver"] not in drivers]
        print(ind, len(links), "->", len(data["industries"][ind]["links"]), "links")
    for (t, driver), new in REPIN_STOCK.items():
        assert _repin(data["stocks"][t]["links"], driver, new) == 1, (t, driver)
    for (ind, driver), new in REPIN_ROW.items():
        assert _repin(data["industries"][ind]["links"], driver, new) == 1, (ind, driver)
    for t, note in CHECKED.items():
        data["checked"][t] = note.replace("{url}", index[t]["url"])
    FILE.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
