"""Apply the 2026-12-18 (13:00) reading of Specialty Industrial Machinery (plan/industry-view.md queue
item 10): pin the members whose own current 10-K names a main raw material, and record the rest in
`checked` with what their filing does say.

Pages fetched by 2026-12-18-specialty-machinery-own-filings.py (index: data/sec/filings_10b/index.json).
The bar (plan rule 4, written into that script before any page was read): the filing calls the
commodity a main / major / principal / primary raw material or its most significant exposure, or says
its price moved results in a named year. A commodity in a list of things used is not enough.

Every `evidence` and `seen` is the page's own words (checked by `... specialty-machinery-own-filings.py
verify`). `second_reader` is what a second reader, given the filing and the sentence only, found -
research/2026-12-13-commodity-ties.md section 17.

Idempotent: re-running rewrites the same entries.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
INDEX = ROOT / "data" / "sec" / "filings_10b" / "index.json"
FILE = ROOT / "industry_links.json"

NAME = {"EMR": "Emerson", "DOV": "Dover", "IR": "Ingersoll Rand", "ITW": "Illinois Tool Works",
        "PH": "Parker-Hannifin", "GNRC": "Generac", "OTIS": "Otis", "PNR": "Pentair"}
FISCAL = {"EMR": 2026, "PH": 2026}           # years to 30 September / 30 June 2026; the rest to 31 December 2025

# ticker -> [(driver, key, why, evidence, seen, second_reader)]
LINKS = {
    "EMR": [("steel and aluminum", None,
             "Steel, cast iron and aluminum are among its major raw materials.",
             "major requirements for basic raw materials include steel, cast iron, electronics, rare earth metals, aluminum and brass",
             "The Company's major requirements for basic raw materials include steel, cast iron",
             "confirmed")],
    "DOV": [("steel", None,
             "Its raw materials are primarily metals and components; prices of steel, copper and aluminum can be volatile.",
             "We use a wide variety of raw materials, primarily metals and semi-processed or finished components ... commodity pricing can be volatile, particularly for various grades of steel, copper, aluminum",
             "our operating results are exposed to such fluctuations",
             "confirmed after rewording"),
            ("copper", "copper",
             "Copper is among the metals whose volatile prices its operating results are exposed to.",
             "commodity pricing can be volatile, particularly for various grades of steel, copper, aluminum and select other commodities",
             "our operating results are exposed to such fluctuations",
             "confirmed")],
    "IR": [("steel and aluminum", None,
            "Cast iron, aluminum and steel are its most significant commodity exposures.",
            "Our most significant commodity exposures are to cast iron, aluminum and steel",
            "Our primary raw materials, directly and indirectly, are cast iron, aluminum and steel",
            "confirmed"),
           ("copper", "copper",
            "It buys many motors, so it is exposed to the price of copper, a primary component of motors.",
            "we purchase a large number of motors and, therefore, are also exposed to changes in the price of copper, which is a primary component of motors",
            "exposed to changes in the price of copper",
            "confirmed")],
    "ITW": [("steel", None,
             "Its raw materials are primarily steel, resins and chemicals.",
             "The Company uses raw materials of various types, primarily steel, resins and chemicals",
             "primarily steel, resins and chemicals, that are available from numerous commercial sources",
             "confirmed")],
    "PH": [("steel", None,
            "Steel is among the principal raw materials in its products.",
            "We primarily use steel, brass, copper, aluminum, nickel, rubber and thermoplastic materials and chemicals as the principal raw materials in our products",
            "as the principal raw materials in our products",
            "confirmed"),
           ("copper", "copper",
            "Copper is among the principal raw materials in its products.",
            "We primarily use steel, brass, copper, aluminum, nickel, rubber and thermoplastic materials and chemicals as the principal raw materials in our products",
            "as the principal raw materials in our products",
            "confirmed")],
    "GNRC": [("steel and aluminum", None,
              "Steel, copper and aluminum are its primary raw material inputs.",
              "Our primary raw material inputs are steel, copper and aluminum",
              "The principal sourced raw materials used in the manufacturing process are steel, copper and aluminum",
              "confirmed after rewording"),
             ("copper", "copper",
              "Copper is among its principal raw materials, and swings in its cost affect cost of goods sold.",
              "The principal sourced raw materials used in the manufacturing process are steel, copper and aluminum. We are susceptible to fluctuations in the cost of these commodities, impacting our costs of goods sold",
              "We are susceptible to fluctuations in the cost of these commodities",
              "confirmed")],
    "OTIS": [("steel", None,
              "Lower commodity prices, primarily steel, helped offset its rising costs in 2024.",
              "partially offset by productivity and lower commodity prices, primarily steel",
              "price increases or decreased availability of raw materials or commodities (particularly steel)",
              "confirmed after rewording")],
    "PNR": [("steel", None,
             "Mild and stainless steel are among the principal materials in its products.",
             "The principal materials we use in manufacturing our products are mild steel, stainless steel",
             "electronic components (including drives and motors), plastics (resins, fiberglass, epoxies), metals and paint",
             "confirmed")],
}

# ticker -> what its own filing says, where it names no main commodity (the `checked` block's form)
CHECKED = {
    "AME": "No main commodity named: its 10-K says only that base metals and certain steel components come from a limited number of suppliers and are subject to commodity market fluctuations ({url}).",
    "ROK": "No main commodity named: its 10-K says it buys electronic components, finished products and commodities, and names none ({url}).",
    "IEX": "No main commodity named: its 10-K says it uses a wide variety of raw materials and is exposed to commodity pricing, naming none ({url}).",
    "XYL": "No main commodity named: steel, brass, nickel, copper, aluminum, rare earth minerals and plastics appear in a list of parts and commodities 'commonly used' in its products ({url}).",
    "NDSN": "No main commodity named: its principal materials are parts (sheet metal, castings, forgings, tubing, plastic parts); natural gas and electricity are named only as its primary energy sources ({url}).",
    "CMI": "No main commodity named: it fixes the price of some platinum, palladium and iridium it buys ($65 million committed at end-2025), and does not call them principal ({url}).",
    "GEV": "No main commodity named: its 10-K says fluctuations in commodity prices can impact its cost of equipment sold, and names ferrous, non-ferrous, precious-metal and energy commodities only as groups ({url}).",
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
