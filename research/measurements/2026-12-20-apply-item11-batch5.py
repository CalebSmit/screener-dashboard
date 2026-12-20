"""Apply the 2026-12-20 (weekend 06:00) fifth batch of plan/industry-view.md queue item 11: the regulated
utilities' "uses natural gas" links, read against the bar committed in 2026-12-20-item11-utilities-gas.py
before any passage was read. Every one of the seven cards also carries a fuel-recovery link, which stays.

- Stay, re-pinned to a figure on the page that makes gas the company's largest source: Duke (natural gas and
  fuel oil 33.5% of its electric utilities' 2025 energy sources), Southern (51% of its 2025 generating mix),
  Entergy (gas plants 38% and legacy gas 8% of its utilities' 2025 sources, footnote (b): natural gas),
  Pinnacle West (combined-cycle gas, 2,014 MW, its largest group of owned capacity), WEC (gas-fired plants
  4,193 MW of 8,375 MW owned, coal 2,695 MW - the reader's close call, kept on the capacity arm of the bar as
  Pinnacle West's is; its card also says coal supplied the largest single share of 2025 sales).
- Out: Edison (gas fuels its Mountainview and peaker plants - a description of plants; about 15% of what it
  delivered in 2025 came from its own plants), Evergy (natural gas and oil 7% of its 2025 fuel mix, coal 47%).

research/2026-12-13-commodity-ties.md section 25 has the reading and the second reader's. Idempotent.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FILE = ROOT / "industry_links.json"

REMOVE_STOCK = {"EIX": {"natural gas"}, "EVRG": {"natural gas"}}

REPIN_STOCK = {
    ("DUK", "natural gas"): {
        "why": "Natural gas and fuel oil were 33.5% of its electric utilities' energy sources in 2025, more than nuclear (27.5%) or coal (14.5%); 22.5% was bought in.",
        "evidence": "Natural gas and fuel oil(a) 33.5 % 34.7 % 33.3 %",
        "seen": "Generation by Source ... 2025 ... Natural gas and fuel oil(a) 33.5 % ... Nuclear(a) 27.5 % ... Coal(a) 14.5 % ... Purchased power and net interchange 22.5 % Total sources of energy 100.0 %",
    },
    ("SO", "natural gas"): {
        "why": "Natural gas was 51% of its electric generating mix in 2025, against 20% coal and 19% nuclear.",
        "evidence": "a mix of 20% coal, 51% natural gas, and 19% nuclear in 2025",
        "seen": "The Southern Company system has transitioned from an electric generating mix of 70% coal, 15% natural gas, and 14% nuclear in 2007 to a mix of 20% coal, 51% natural gas, and 19% nuclear in 2025.",
    },
    ("ETR", "natural gas"): {
        "why": "Gas plants were 46% of its utilities' 2025 sources of generation (38% combustion-turbine and combined-cycle, 8% legacy gas), against 28% nuclear.",
        "evidence": "Utility 38 % 8 % 28 % 5 % 3 % 4 % 14 %",
        "seen": "2025 CT / CCGT (b) Legacy Gas Nuclear (c) Coal Renewables (c) (d) Purchased Power (e) MISO Purchases (f) ... Utility 38 % 8 % 28 % 5 % 3 % 4 % 14 % ... (b)Represents natural gas sourced for Simple Cycle Combustion Turbine units and Combined Cycle Gas Turbine units.",
    },
    ("PNW", "natural gas"): {
        "why": "Its gas-fired combined-cycle plants, 2,014 MW, are the largest group in the 6,257 MW it owns, ahead of nuclear (1,146 MW) and coal (970 MW).",
        "evidence": "Total Combined Cycle 2,014",
        "seen": "Nuclear: Palo Verde ... Total Nuclear 1,146 Steam: Four Corners 4, 5 ... Coal ... Total Steam 970 Combined Cycle: Redhawk 2 Gas Load Following 1,140 West Phoenix 5 Gas Load Following 874 Total Combined Cycle 2,014 Combustion Turbine: ... Total Combustion Turbine 1,708 ... Total Solar 419 Total Capacity 6,257",
    },
    ("WEC", "natural gas"): {
        "why": "Its gas-fired plants are 4,193 MW of the 8,375 MW it owns, against 2,695 MW of coal, though coal supplied the largest single share of its 2025 sales (30.5%).",
        "evidence": "Total natural gas-fired plants 44 4,193",
        "seen": "We own 8,375 MWs of generation capacity ... Total natural gas-fired plants 44 4,193 ... Total coal-fired plants 8 2,695 ... Company-owned generation: Coal 30.7 % 30.5 % ... Natural gas: Combined cycle 27.7 % 24.1 % ... Natural gas/oil peaking units 5.0 % 7.9 %",
    },
}

SECOND_READER = "confirmed after re-pinning (2026-12-20, section 25)"
READER = {"DUK": "confirmed after rewording (2026-12-20, section 25)",
          "ETR": "confirmed after rewording (2026-12-20, section 25)",
          "WEC": "close call, meets on capacity; energy caveat added (2026-12-20, section 25)"}


def main() -> int:
    data = json.loads(FILE.read_text(encoding="utf-8"))
    for t, drivers in REMOVE_STOCK.items():
        links = data["stocks"][t]["links"]
        data["stocks"][t]["links"] = [x for x in links if x["driver"] not in drivers]
        assert data["stocks"][t]["links"], f"{t} keeps its fuel-recovery link"
        print(t, len(links), "->", len(data["stocks"][t]["links"]), "links")
    for (t, driver), new in REPIN_STOCK.items():
        hit = [x for x in data["stocks"][t]["links"] if x["driver"] == driver]
        assert len(hit) == 1, (t, driver)
        hit[0].update(new)
        hit[0]["second_reader"] = READER.get(t, SECOND_READER)
    FILE.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
