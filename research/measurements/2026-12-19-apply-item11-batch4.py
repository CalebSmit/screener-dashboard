"""Apply the 2026-12-19 (13:00) fourth batch of plan/industry-view.md queue item 11: the "principal raw
materials" list sentences the census cannot flag (they carry "principal") - General Mills and Hormel, with the
Packaged Foods row built from them - and Hershey's sugar on the Confectioners row. Read against plan rule 4
on each company's current 10-K (passages by 2026-12-19-item11-batch3-passages.py).

- General Mills: grains stay, re-pinned from the nine-item principal list to Item 7A's four principal
  ingredients it hedges and its grain merchandising operation; meat (only in the nine-item list) comes out.
- Hormel: pork stays, re-pinned to fiscal 2026's MD&A (favorable pork input costs raised gross margin);
  feed grain ("input costs, including grain prices and fuel costs" for the turkeys it raises) comes out.
- Hershey: the Confectioners row's sugar stays, re-pinned to "most significant raw material requirements"
  (seven items, the filing's own ranking word - Smucker's reading, section 21).

research/2026-12-13-commodity-ties.md section 24 has the reading and the second reader's. Idempotent.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FILE = ROOT / "industry_links.json"

REMOVE_STOCK = {"GIS": {"meat"}, "HRL": {"feed grain"}}
REMOVE_ROW: dict[str, set[str]] = {}

GRAINS = {
    "why": "Grains are among the principal ingredients it hedges, and it runs a grain merchandising operation.",
    "evidence": "We utilize derivatives to manage price risk for our principal ingredients and energy costs, including grains (oats, wheat, and corn), oils (principally soybean), natural gas, and diesel fuel.",
    "seen": "We also have a grain merchandising operation that provides us efficient access to, and more informed knowledge of, various commodity markets, principally wheat and oats.",
}
REPIN_STOCK = {
    ("GIS", "grains and meat"): dict(GRAINS, driver="wheat, oats and corn"),
    ("HRL", "pork"): {
        "why": "Pork is one of its principal raw materials; favorable pork input costs raised its fiscal 2026 gross margin.",
        "evidence": "The principal raw materials used by the Company include pork, turkey, beef, chicken, and nuts.",
        "seen": "Gross profit as a percent of net sales increased to 16.0 percent from 15.6 percent in the prior year, as favorable pork input costs were partially offset by higher beef input costs",
    },
}
REPIN_ROW = {
    ("Packaged Foods", "wheat, oats and corn"): GRAINS,
    ("Confectioners", "sugar"): {
        "why": "Sugar is among its most significant raw material requirements, beside cocoa.",
        "evidence": "Our most significant raw material requirements include cocoa products, sugar, corn products, dairy products, wheat, peanuts and almonds.",
        "seen": "Our most significant raw material requirements include cocoa products, sugar, corn products, dairy products, wheat, peanuts and almonds.",
    },
}


def _repin(links: list[dict], driver: str, new: dict) -> int:
    n = 0
    for x in links:
        if x["driver"] == driver or x["driver"] == new.get("driver"):
            x.update(new)
            x["second_reader"] = "confirmed after re-pinning (2026-12-19, section 24)"
            n += 1
    return n


def main() -> int:
    data = json.loads(FILE.read_text(encoding="utf-8"))
    for t, drivers in REMOVE_STOCK.items():
        links = data["stocks"][t]["links"]
        data["stocks"][t]["links"] = [x for x in links if x["driver"] not in drivers]
        print(t, len(links), "->", len(data["stocks"][t]["links"]), "links")
    for ind, drivers in REMOVE_ROW.items():
        links = data["industries"][ind]["links"]
        data["industries"][ind]["links"] = [x for x in links if x["driver"] not in drivers]
    for (t, driver), new in REPIN_STOCK.items():
        assert _repin(data["stocks"][t]["links"], driver, new) == 1, (t, driver)
    for (ind, driver), new in REPIN_ROW.items():
        assert _repin(data["industries"][ind]["links"], driver, new) == 1, (ind, driver)
    FILE.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
