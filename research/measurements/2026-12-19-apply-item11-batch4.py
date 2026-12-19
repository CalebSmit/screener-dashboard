"""Apply the 2026-12-19 (13:00) fourth batch of plan/industry-view.md queue item 11: the "principal raw
materials" list sentences the census cannot flag (they carry "principal") - General Mills and Hormel, with the
Packaged Foods row built from them - and Hershey's sugar on the Confectioners row. Read against plan rule 4
on each company's current 10-K (passages by 2026-12-19-item11-batch3-passages.py).

- General Mills: meat (only in the nine-item principal list) comes out; so do grains, and the Packaged
  Foods row's grains link (the same sentence). First reading kept grains on Item 7A's short list of
  "principal ingredient and energy costs, including grains ..." and its grain merchandising operation; the
  second reader called it a close call that strictly does not meet ("including", "some of", no year named),
  and on that split Ford's steel and Keurig's coffee came out - so does this.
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
INDEX = ROOT / "data" / "sec" / "filings_10b" / "index.json"

REMOVE_STOCK = {"GIS": {"grains and meat"}, "HRL": {"feed grain"}}
REMOVE_ROW = {"Packaged Foods": {"wheat, oats and corn"}}

REPIN_STOCK = {
    ("HRL", "pork"): {
        "why": "Pork is one of its principal raw materials; favorable pork input costs raised its fiscal 2026 gross margin.",
        "evidence": "The principal raw materials used by the Company include pork, turkey, beef, chicken, and nuts.",
        "seen": "Gross profit as a percent of net sales increased to 16.0 percent from 15.6 percent in the prior year, as favorable pork input costs were partially offset by higher beef input costs",
    },
}
REPIN_ROW = {
    ("Confectioners", "sugar"): {
        "why": "Sugar is among its most significant raw material requirements, beside cocoa.",
        "evidence": "Our most significant raw material requirements include cocoa products, sugar, corn products, dairy products, wheat, peanuts and almonds.",
        "seen": "Our most significant raw material requirements include cocoa products, sugar, corn products, dairy products, wheat, peanuts and almonds.",
    },
}


CHECKED = {
    "GIS": "No main commodity named: its 'principal raw materials ... are grains (wheat, oats, and corn), meat, vegetable oils, sugar, vegetables, fruits, nuts, and other agricultural products', and it hedges 'some of our principal ingredient and energy costs, including grains'; it runs a grain merchandising operation, but no year's grain price is named as moving results ({url}).",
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
    index = json.loads(INDEX.read_text(encoding="utf-8"))
    for t, note in CHECKED.items():
        data["checked"][t] = note.replace("{url}", index[t]["url"])
    FILE.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
