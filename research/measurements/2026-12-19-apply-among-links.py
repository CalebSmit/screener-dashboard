"""Apply the 2026-12-19 (weekend 06:00) re-read of plan/industry-view.md queue item 11's first batch: the
"is among its raw materials" links of Ford, Tesla, Sherwin-Williams, Smucker and Lennar, read against
plan rule 4 on each company's current 10-K (fetched by 2026-12-19-thin-industries-own-filings.py).

- A link whose filing says no more than a list comes out.
- A link whose filing says more than its sentence did is re-pinned to the stronger words.
- A company left with no link of its own keeps an empty list (it must not fall back to an industry row
  written from another company's filing), and what its filing says goes in `checked`.

research/2026-12-13-commodity-ties.md section 21 has the reading and the second reader's.
Idempotent.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
INDEX = ROOT / "data" / "sec" / "filings_10b" / "index.json"
FILE = ROOT / "industry_links.json"

# Ford's steel and aluminum: the first reading proposed keeping them on "base metals such as steel and
# aluminum face tariff-related impacts ... the net impact on us and our suppliers has been higher material
# costs"; the second reader: that cost rise is pinned on commodities as a group, beside battery metals and
# palladium, not on steel's or aluminum's price - so out, as Howmet's "mostly" was on 2026-12-18.
REMOVE = {"F": {"steel", "aluminum", "copper"},"TSLA": {"aluminum", "steel"}, "SHW": {"titanium dioxide"}, "LEN": {"lumber"}}

# ticker -> {driver: {field: new value}}
REPIN = {
    "SJM": {"peanuts": {
        # not "second only to green coffee": the page lists them, it does not say the list is ranked
        "why": "Peanuts are among the most significant raw materials it buys, by fiscal 2026 spend.",
        "evidence": "The most significant of these materials, based on 2026 annual spend, are green coffee, peanuts, oils, fats, flour, sugar, and fruit",
        "seen": "The most significant of these materials, based on 2026 annual spend, are green coffee, peanuts, oils, fats, flour, sugar, and fruit.",
        "second_reader": "confirmed"}},
}

CHECKED = {
    "F": "No main commodity named: steel, aluminum and copper are listed among base metals it buys and in its commodity price risk; 'base metals such as steel and aluminum face tariff-related impacts', but the higher material costs it reports are put on commodities as a group; material and commodity costs together are its largest cost ({url}).",
    "TSLA": "Lithium kept; aluminum and steel appear only in 'Our products use various raw materials including aluminum, steel, lithium, nickel and copper' ({url}).",
    "SHW": "Oil-based raw materials kept; titanium dioxide appears only in a list of raw materials it purchases ({url}).",
    "LEN": "No main commodity named: lumber, steel and aluminum appear in a list of imported materials on which tariffs raised costs ({url}).",
}


def main() -> int:
    index = json.loads(INDEX.read_text(encoding="utf-8"))
    data = json.loads(FILE.read_text(encoding="utf-8"))
    for t, drivers in REMOVE.items():
        links = data["stocks"][t]["links"]
        data["stocks"][t]["links"] = [x for x in links if x["driver"] not in drivers]
        print(t, len(links), "->", len(data["stocks"][t]["links"]), "links")
    for t, by_driver in REPIN.items():
        for x in data["stocks"][t]["links"]:
            for f, v in by_driver.get(x["driver"], {}).items():
                x[f] = v
    for t, note in CHECKED.items():
        data["checked"][t] = note.replace("{url}", index[t]["url"])
    FILE.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
