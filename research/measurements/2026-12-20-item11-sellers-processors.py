"""plan/industry-view.md queue item 11, seventh batch (2026-12-20, 13:00): the census's remaining flags -
the sellers, processors and the companies whose customers' spending moves with a commodity.

`2026-12-19-list-like-links-census.py` printed 39 flags this afternoon (26 company links, 13 industry rows).
Triage, written before any page in this batch was read: most flags are the company's own product or a figure
already on the link, and the census flags them only because the sentence carries no word from its list
(ADM's soy crush margin, Mosaic's product prices, Nucor's metal margin, the refiners' margins, Vistra and
Constellation's power prices, Packaging Corp's containerboard price provisions, the oil-service companies'
customer spending, the pass-through lines of Exelon, Alliant and the Regulated Gas row, FirstEnergy and
Alliant's re-pinned figures from batch 6, Copart's "particularly the per ton price for crushed car bodies",
HP's "especially ... increasing memory and storage costs", Royal Caribbean's "have ... materially and
adversely affect[ed]"). Those stand on the words already pinned; this batch reads the ones whose pinned words
are a list or a bare "may":

  PG   pulp                 "certain petroleum-derived materials like resins and paper-based materials like pulp"
  CCL  ship fuel            "Increases in fuel costs ... may adversely impact"
  BG   corn, wheat          "commodities primarily consisting of corn, wheat, barley, cotton, pulses, and sugar"
  ADM  corn                 "principal raw materials: oilseeds, corn, wheat, and other grains"
  WY   lumber and wood products  "Some of our wood products, such as lumber ..."
  OKE  crude oil            "Lower commodity prices could reduce crude oil, natural gas and NGL production"
  Chemicals row, natural gas (Dow)  "purchases natural gas, primarily to generate electricity"

The bar, rule 4 as note sections 20-26 read it:

1. A link a company SELLS stays if its own current 10-K says the commodity is a main line of what it sells -
   a segment named for it, a share of revenue or volume, or words saying that commodity's price moves its
   results. Being one item in a list of things it handles does not count.
2. A link a company BUYS stays if the filing singles it out - largest / most significant / primary / key /
   "in particular" - gives a share of cost, or says its price moved results in a named year. A list ("such
   as", "including", "primarily consisting of" six things) does not count by itself; "may" in a risk factor
   is not a named year.
3. A TIED link (customers' spending, volumes) stays if the filing names that commodity's price or volume as
   moving demand for a business the company reports - not when it appears only in a list of every
   hydrocarbon.
4. A link that stays is re-pinned to the words that meet the bar (and its sentence kept to 20 words); one that
   goes leaves the card with its other links, or with an empty list so it does not fall back to its
   industry's sentence (the 12-19 rule for Stanley and Carrier).

Pages: each company's current 10-K, fetched by 2026-12-15-checked-companies-own-filings.py's fetch (one
request every 1.5 s) into the gitignored data/sec/filings_10b/ (untrusted; read as text). Usage:
`fetch`, then `passages`, then `around <T> "<phrase>"`. Writes <T>.b7.txt there; nothing in the repo.
"""
from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("thin", HERE / "2026-12-19-thin-industries-own-filings.py")
thin = importlib.util.module_from_spec(spec)
spec.loader.exec_module(thin)
own15 = thin.own15

TICKERS = ["PG", "CCL", "BG", "ADM", "WY", "OKE", "DOW"]
# Per ticker: the commodity words a passage must contain, and the bar phrases that make it worth reading.
WORDS = {
    "PG": r"pulp|paper-based",
    "CCL": r"fuel",
    "BG": r"corn|wheat",
    "ADM": r"corn",
    "WY": r"lumber|wood products|oriented strand",
    "OKE": r"crude",
    "DOW": r"natural gas",
}
KEYS = [
    "in particular", "particularly", "significant", "primary", "principal", "largest", "key ", "majority",
    "% of", "percent of", "segment", "price of", "prices of", "prices for", "costs", "margin",
    "adversely", "favorabl", "unfavorabl", "increase", "decrease", "lower", "higher",
]


def passages(tickers: list[str]) -> int:
    index = json.loads((own15.CACHE / "index.json").read_text(encoding="utf-8"))
    for t in tickers:
        page = own15.text_of((own15.CACHE / f"{t}.htm").read_text(encoding="utf-8"))
        word = re.compile(r"(?i)" + WORDS[t])
        sents = re.split(r"(?<=[.;])\s+", page)
        hits = [x.strip()[:600] for x in sents
                if word.search(x) and any(k in x.lower() for k in KEYS) and len(x) < 900]
        seen, keep = set(), []
        for h in hits:
            if h not in seen:
                seen.add(h)
                keep.append(h)
        out = [f"{t} {index[t]['url']} filed {index[t]['filed']}"] + [f"- {h}" for h in keep]
        (own15.CACHE / f"{t}.b7.txt").write_text("\n".join(out), encoding="utf-8")
        print(f"{t}: {len(keep)} sentences; '{WORDS[t]}' x{len(word.findall(page))}")
    return 0


def around(t: str, phrase: str, after: int = 1500, n: int = 2) -> int:
    page = own15.text_of((own15.CACHE / f"{t}.htm").read_text(encoding="utf-8"))
    for k, m in enumerate(re.finditer(re.escape(phrase), page)):
        if k >= n:
            break
        print(f"- [{m.start()}] {page[max(0, m.start() - 300): m.start() + after]}\n")
    return 0


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "passages"
    if cmd == "around":
        raise SystemExit(around(sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 1500,
                                int(sys.argv[5]) if len(sys.argv) > 5 else 2))
    tickers = sys.argv[2].split(",") if len(sys.argv) > 2 else TICKERS
    if cmd == "fetch":
        own15.TICKERS = tickers
        raise SystemExit(own15.fetch())
    raise SystemExit(passages(tickers))
