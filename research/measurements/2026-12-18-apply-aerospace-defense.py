"""Apply the 2026-12-18 (13:00) reading of Aerospace & Defense (plan/industry-view.md queue item 10),
after Specialty Industrial Machinery: pin the members whose own current 10-K names a main raw material, and record the rest in
`checked` with what their filing does say.

Pages fetched by 2026-12-18-aerospace-defense-own-filings.py (index: data/sec/filings_10b/index.json).
The bar (plan rule 4, written into that script before any page was read): the filing calls the
commodity a main / major / principal / primary raw material or its most significant exposure, or says
its price moved results in a named year. A commodity in a list of things used is not enough.

Every `evidence` and `seen` is the page's own words (checked by `... specialty-machinery-own-filings.py
verify`). `second_reader` is what a second reader, given the filing and the sentence only, found -
research/2026-12-13-commodity-ties.md section 18.

Idempotent: re-running rewrites the same entries.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
INDEX = ROOT / "data" / "sec" / "filings_10b" / "index.json"
FILE = ROOT / "industry_links.json"

NAME = {"BA": "Boeing"}
FISCAL = {}

# ticker -> [(driver, key, why, evidence, seen, second_reader)]
LINKS = {
    "BA": [("aluminum and titanium", None,
            "Aluminum, titanium and composites are the most important raw materials for its aerospace products.",
            "The most important raw materials required for our aerospace products are aluminum (sheet, plate, forgings and extrusions), titanium (sheet, plate, forgings and extrusions) and composites",
            "if one or more of the raw materials on which we depend (such as aluminum, titanium or composites) becomes unavailable",
            "confirmed")],
}

CHECKED = {
    "HWM": "No main commodity named: its raw material purchase obligations 'consist mostly of aluminum, titanium, cobalt, nickel, and various other metals'; no metal is called its main cost ({url}).",
    "LMT": "No main commodity named: aluminum, titanium and specialty steel are 'other important materials and components, on which certain of our products rely' ({url}).",
    "RTX": "No main commodity named: cobalt, tantalum, chromium, rhenium, nickel and titanium are listed as raw materials it sources abroad; its 2024 titanium charges came from changing suppliers under sanctions, not a price move ({url}).",
    "GD": "No commodity named: its 10-K says it depends on suppliers for raw materials and does not expect commodity prices to have a material impact on its results ({url}).",
    "HII": "No commodity named as a raw material or cost in its 10-K ({url}).",
    "LHX": "No main commodity named: metals and plastics appear only in a list of materials it sources ({url}).",
    "NOC": "No commodity named: its 10-K describes access to raw materials in general terms ({url}).",
    "TDG": "No commodity named: its 10-K says it uses various raw materials and that most contracts do not let it recover raw material price increases ({url}).",
    "TXT": "No commodity named as a raw material or cost in its 10-K ({url}).",
    "AXON": "No main commodity named: it says a significant number of its raw materials or components comprise petroleum-based products, without calling oil a main cost ({url}).",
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
