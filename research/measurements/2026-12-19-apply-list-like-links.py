"""Apply the 2026-12-19 (weekend 06:00) re-read of the four links note section 17 said read like lists:
Stanley Black & Decker's steel, Vertiv's steel, Carrier's steel-and-aluminum and copper.

Each re-read against plan rule 4 itself, not against its sentence (a second reader had confirmed each
sentence is on its page on 2026-12-14/15 - the question then was "does the page say this", not "does
it clear the bar"). Pages: the companies' current 10-K, fetched by
2026-12-19-thin-industries-own-filings.py (`fetch SWK,VRT,CARR`).

- A link whose filing says no more than a list comes out.
- A company left with no link of its own is kept in `stocks` with an empty list - `industry_view.load_links`:
  "A company listed with no links is kept ... and the page then states nothing for it" - so it does not
  fall back to its industry row, which was written from another company's filing (SWK's row is Snap-on's,
  CARR's is Lennox's). What its filing does say goes in `checked`.
- Vertiv keeps its copper link ("Primary commodity exposures are ... copper and aluminum").

research/2026-12-13-commodity-ties.md section 20 has the reading and the second reader's.
Idempotent.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
INDEX = ROOT / "data" / "sec" / "filings_10b" / "index.json"
FILE = ROOT / "industry_links.json"

REMOVE = {"SWK": {"steel"}, "VRT": {"steel"}, "CARR": {"steel and aluminum", "copper"}}

CHECKED = {
    "SWK": "No main commodity named: its products are made from 'resins, ferrous and non-ferrous metals including, but not limited to, steel, zinc, copper, brass, aluminum and nickel', and its commodity price exposure is 'particularly brass, nickel, resin, aluminum, copper, zinc, steel, and energy' - lists ({url}).",
    "CARR": "No main commodity named: it relies on commodity markets for 'raw materials such as copper, aluminum and steel', which exposes it to price volatility - a list; no commodity is called principal or shown moving results ({url}).",
}


def main() -> int:
    index = json.loads(INDEX.read_text(encoding="utf-8"))
    data = json.loads(FILE.read_text(encoding="utf-8"))
    for t, drivers in REMOVE.items():
        links = data["stocks"][t]["links"]
        data["stocks"][t]["links"] = [x for x in links if x["driver"] not in drivers]
        print(t, len(links), "->", len(data["stocks"][t]["links"]), "links")
    for t, note in CHECKED.items():
        data["checked"][t] = note.replace("{url}", index[t]["url"])
    FILE.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
