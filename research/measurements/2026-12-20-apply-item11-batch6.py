"""Apply the 2026-12-20 (weekend 06:00) sixth batch of plan/industry-view.md queue item 11: the three other
utility links the census flags, read against the bar committed (with its sixth-batch addendum) in
2026-12-20-item11-utilities-gas.py before their pages were read.

- FirstEnergy, coal: stays, re-pinned to Item 2's generation sources ("Coal-fired:" 3,160 of the 3,677 MW it
  "controls" - the reader's word; OVEC is an entitlement, not ownership), with the filing's own qualifier that
  fuel expense has no material impact on earnings (the ENEC).
- Alliant, generation fuel: my first reading was out ("a fuel mix that includes natural gas, renewable
  resources and coal" is a list; "may not be able to pass on all of the changes in costs" is a "may"). The
  second reader found Item 1's printed table of 2025 energy sources, gas 12,440 of 33,822 thousand MWh, its
  largest row (coal 7,724) - so it stays, re-pinned to gas's share, as the section 25 utilities were. Coal does
  not single itself out and is named only as the next fuel.
- PSEG, natural gas: stays on the revenue arm of rule 4 (the reader's close call, leaning meets), re-pinned from
  a risk factor's "could reduce our margins" to its plain statement that gas prices "have a major impact on the
  price that generators receive". The nuclear production tax credit "help[s] to mitigate" downside, and paid
  nothing in 2025; the card's 20 words do not carry that (section 26 does).

research/2026-12-13-commodity-ties.md section 26 has the reading and the second reader's. Idempotent.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FILE = ROOT / "industry_links.json"

REMOVE_STOCK: dict = {}

REPIN_STOCK = {
    ("LNT", "generation fuel"): {
        "why": "Natural gas supplied 12,440 of its 33,822 thousand MWh in 2025, its largest source; coal supplied 7,724.",
        "evidence": "Gas 12,440 13,883 14,764",
        "seen": "Gas 12,440 13,883 14,764 Purchased power: Wind (b) 4,165 ... Other (b) 1,121 ... Wind (b) 5,370 ... Solar (b) 2,811 ... Coal 7,724 ... Other (b) 191 ... Total 33,822",
    },
    ("FE", "coal"): {
        "why": "Coal plants are 3,160 of the 3,677 MW it controls; fuel expense has no material impact on earnings.",
        "evidence": "Coal-fired: Harrison Power Station (Haywood, WV) 1-3 1,984",
        "seen": "Coal-fired: Harrison Power Station ... 1,984 ... Fort Martin Power Station ... 1,098 ... OVEC ... 78 ... 3,160 ... Total 3,677 ... Due to the ENEC, fuel expense has no material impact to earnings.",
    },
    ("PEG", "natural gas"): {
        "why": "In the markets where it sells power, natural gas prices have a major impact on the price generators receive.",
        "evidence": "natural gas prices have a major impact on the price that generators receive for their output",
        "seen": "In the competitive markets where we operate, participants are not guaranteed any specific rate of return on their capital investments and natural gas prices have a major impact on the price that generators receive for their output.",
    },
}

READER = {"FE": "confirmed after rewording (2026-12-20, section 26)",
          "LNT": "re-pinned on the reader's finding (2026-12-20, section 26)",
          "PEG": "close call, leans meets (2026-12-20, section 26)"}
SECOND_READER = "confirmed after re-pinning (2026-12-20, section 26)"


def main() -> int:
    data = json.loads(FILE.read_text(encoding="utf-8"))
    for t, drivers in REMOVE_STOCK.items():
        links = data["stocks"][t]["links"]
        data["stocks"][t]["links"] = [x for x in links if x["driver"] not in drivers]
        assert data["stocks"][t]["links"], f"{t} keeps a link"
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
