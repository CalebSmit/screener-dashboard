"""Apply the 2026-12-19 (weekend 06:00) second batch of plan/industry-view.md queue item 11: Darden,
McDonald's, Hubbell, Allegion, and the Restaurants, Electrical Equipment & Parts and Security &
Protection Services rows built from their sentences - read against plan rule 4 on each company's
current 10-K (fetched by 2026-12-19-thin-industries-own-filings.py).

- A link whose filing says no more than a list comes out, from the company and from any industry row
  that carries the same sentence.
- A company left with no link of its own keeps an empty list; a row left with none is "researched, none
  found", so a member that inherits it (Allegion) says so.

research/2026-12-13-commodity-ties.md section 22 has the reading and the second reader's.
Idempotent.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
INDEX = ROOT / "data" / "sec" / "filings_10b" / "index.json"
FILE = ROOT / "industry_links.json"

# McDonald's: "The commodity markets for some of the ingredients we use, such as beef and chicken, are
# particularly volatile" - two items, singled out, the close call. Both readers refuse it under rule 4 as
# written: "such as" gives examples, and the page ranks them by how volatile their markets are, not by how
# large a cost they are; its MD&A names no commodity behind 2025's food and paper costs. The Restaurants
# row's beef link is the same sentence.
REMOVE_STOCK = {"DRI": {"beef and chicken"}, "HUBB": {"steel", "copper"}, "MCD": {"beef and chicken"}}
REMOVE_ROW = {"Restaurants": {"beef", "chicken"},"Electrical Equipment & Parts": {"steel", "copper"},
              "Security & Protection Services": {"steel", "brass and zinc"}}

CHECKED = {
    "MCD": "No main commodity named: 'The commodity markets for some of the ingredients we use, such as beef and chicken, are particularly volatile' - examples, ranked by volatility, not by cost; no commodity is named behind its food and paper costs ({url}).",
    "DRI": "No main commodity named: beef, pork, chicken, seafood, cheese, butter and produce are listed as food commodities whose prices affect its margins, and beef is one of nine costs it may hedge ({url}).",
    "HUBB": "No main commodity named: its raw materials 'primarily include steel, aluminum, brass, copper, bronze, zinc, nickel, plastics, elastomers and petrochemicals' - ten items, everything it uses ({url}).",
    "ALLE": "No main commodity named: it purchases 'a wide range of raw material, including steel, zinc, brass and other non-ferrous metals', and higher commodity prices could lower gross profit ({url}).",
}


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
    for t, note in CHECKED.items():
        data["checked"][t] = note.replace("{url}", index[t]["url"])
    FILE.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
