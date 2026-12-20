"""Apply the 2026-12-20 (13:00) seventh batch of plan/industry-view.md queue item 11: the census's remaining
flags whose pinned words were a list or a bare "may" (bar and triage in 2026-12-20-item11-sellers-processors.py,
committed before any page was read). All eight links meet the bar on their company's current 10-K; none comes
out. Each is re-pinned to the words that meet it; the second reader's wording is taken where it differed.

- PG pulp: "in particular ... paper-based materials like pulp" (bar 2, singled out). Sentence reworded.
- CCL ship fuel: 2025 consolidated operating expenses "partially offset by: $109 million - lower fuel prices
  including the impact of the cost of emission allowances" (bar 2, named year).
- BG corn and wheat: the grain segment's 2025 and 2024 net sales moved with its corn and wheat sales prices
  (bar 1, named businesses). Reader: "sales prices", not market prices; wheat's 2025 effect was an offset.
- ADM corn: the reader found the 13% revenue share is sells evidence on a buys link; re-pinned to 2025's
  "EMEA was impacted by higher corn costs" (bar 2, named year), wheat kept beside corn.
- WY: Wood Products $4,957M of $6,905M 2025 net sales; OSB realizations down 25% (bar 1).
- OKE crude oil: "Our Refined Products and Crude segment is exposed to volumetric risk due to demand for
  Refined Products and crude oil" (bar 3, a reported segment named for it).
- Chemicals row natural gas (Dow): "Feedstock and energy costs generally follow price trends in crude oil and
  natural gas" with "purchases natural gas, primarily to generate electricity" (bar 2; the reader's close call,
  leaning to meet).

research/2026-12-13-commodity-ties.md section 27 has the reading and the second reader's. Idempotent.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FILE = ROOT / "industry_links.json"
READER = "confirmed after re-pinning (2026-12-20, section 27)"

REPIN_STOCK = {
    ("PG", "pulp"): {
        "why": "Paper-based materials like pulp are, with oil-derived resins, the commodity exposures it singles out as significant.",
        "evidence": "We have significant exposures to certain commodities and input materials, in particular certain oil-derived materials like resins and paper-based materials like pulp.",
        "seen": "We have significant exposures to certain commodities and input materials, in particular certain oil-derived materials like resins and paper-based materials like pulp.",
    },
    ("CCL", "ship fuel"): {
        "why": "Lower fuel prices, with emission-allowance costs, offset $109 million of its 2025 operating expenses; higher prices raise ship costs.",
        "evidence": "$109 million - lower fuel prices including the impact of the cost of emission allowances",
        "seen": "Consolidated Operating expenses increased by $309 million ... partially offset by: $109 million - lower fuel prices including the impact of the cost of emission allowances ... Future increases in the global price of fuel would increase the cost of our cruise ship operations",
    },
    ("BG", "corn"): {
        "why": "Higher corn sales prices and volumes helped raise its grain segment's 2025 sales; lower corn sales prices cut 2024's.",
        "evidence": "higher sales prices and volumes in our global corn business",
        "seen": "Grain Merchandising and Milling segment Net sales increased 80% ... primarily due to Net sales contributions from the Viterra Acquisition, in addition to higher sales prices and volumes in our global corn business ... 2024 Compared to 2023 ... lower average sales prices in our global corn and wheat businesses",
    },
    ("BG", "wheat"): {
        "why": "Lower wheat sales prices partly offset its grain segment's 2025 sales growth and helped cut its 2024 sales.",
        "evidence": "partially offset by lower average sales prices in our global wheat business",
        "seen": "The increase was partially offset by lower average sales prices in our global wheat business ... 2024 Compared to 2023 ... The decrease was primarily due to lower average sales prices in our global corn and wheat businesses",
    },
    ("ADM", "corn"): {
        "why": "It mills corn and wheat into sweeteners and starches; higher corn costs hurt its European sweeteners business in 2025.",
        "evidence": "Europe, the Middle East, and Africa (EMEA) was impacted by higher corn costs and increased competition.",
        "seen": "For the Starches and Sweeteners subsegment ... Europe, the Middle East, and Africa (EMEA) was impacted by higher corn costs and increased competition. ... The segment converts corn and wheat into products and ingredients used in food and beverage applications, including sweeteners, starches",
    },
    ("WY", "lumber and wood products"): {
        "why": "Wood products were $4.96 billion of its $6.91 billion 2025 sales; lower OSB prices cut them.",
        "evidence": "a $217 million decrease in oriented strand board sales attributable to a 25 percent decrease in sales realizations",
        "seen": "Total segment net sales $ 4,957 ... Net sales $ 6,905 ... a $217 million decrease in oriented strand board sales attributable to a 25 percent decrease in sales realizations",
    },
    ("OKE", "crude oil"): {
        "why": "Its Refined Products and Crude segment is exposed to volume risk from demand for refined products and crude oil.",
        "evidence": "Our Refined Products and Crude segment is exposed to volumetric risk due to demand for Refined Products and crude oil in the markets we serve.",
        "seen": "Our Refined Products and Crude segment is exposed to volumetric risk due to demand for Refined Products and crude oil in the markets we serve.",
    },
}
REPIN_ROW = {
    ("Chemicals", "natural gas"): {
        "why": "Its feedstock and energy costs generally follow natural gas and crude oil prices; it buys gas mainly for electricity.",
        "evidence": "Feedstock and energy costs generally follow price trends in crude oil and natural gas",
        "seen": "The Company also purchases natural gas, primarily to generate electricity, electric power to supplement internal generation, and steam. Feedstock and energy costs generally follow price trends in crude oil and natural gas",
    },
}


def _repin(links: list[dict], driver: str, new: dict) -> int:
    n = 0
    for x in links:
        if x["driver"] == driver:
            x.update(new)
            x["second_reader"] = READER
            n += 1
    return n


def main() -> int:
    data = json.loads(FILE.read_text(encoding="utf-8"))
    for (t, driver), new in REPIN_STOCK.items():
        assert len(new["why"].split()) <= 20, (t, driver)
        assert _repin(data["stocks"][t]["links"], driver, new) == 1, (t, driver)
    for (ind, driver), new in REPIN_ROW.items():
        assert len(new["why"].split()) <= 20, (ind, driver)
        assert _repin(data["industries"][ind]["links"], driver, new) == 1, (ind, driver)
    FILE.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
