"""plan/industry-view.md queue item 11, fifth batch (2026-12-20, weekend 06:00): the regulated utilities'
"uses natural gas" links - Duke, Edison, Entergy, Evergy, Pinnacle West, Southern, WEC. Each of these cards
also carries a "fuel and purchased power" link saying the cost is recovered from customers.

The bar, written here before any passage was read (rule 4 as note sections 20-24 read it, applied to a
utility):

1. The gas link stays only if the company's own current 10-K singles natural gas out - calls it its
   primary / principal / largest / main fuel or source of generation, or gives a share of its generation,
   fuel cost or capacity that makes gas the largest single fuel - OR says the price of natural gas moved
   its reported results (earnings, margin, a named charge) in a named year. Revenue moving with a
   pass-through cost does not count: the fuel-recovery link already says what that means.
2. A list of fuels ("coal, hydroelectric, natural gas, oil ..."), a list of plants, a statement that it
   buys gas or owns gas plants, or a description of how gas is procured does not count by itself.
3. A gas distribution business (Southern Company Gas, WEC's gas utilities) is "a main driver of revenue"
   only if the filing says gas *prices* move that business's results rather than passing through.
4. A link that stays is re-pinned to the words that meet the bar; one that goes leaves the company with
   its fuel-recovery link, which already names fuel cost.

Pages are the current 10-Ks the links already cite, fetched by 2026-12-19-thin-industries-own-filings.py's
fetch (one request every 1.5 s) into the gitignored data/sec/filings_10b/ (untrusted; read as text).
Usage: `fetch` then `passages`. Writes <T>.b5.txt there; nothing in the repo.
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

TICKERS = ["DUK", "EIX", "ETR", "EVRG", "PNW", "SO", "WEC"]
# Bar phrases only: "natural gas" alone appears hundreds of times in a utility 10-K.
KEYS = [
    "primary fuel", "principal fuel", "largest source", "main source", "primary source",
    "fuel mix", "generation mix", "energy mix", "sources of generation", "generation by fuel",
    "% of", "percent of",
    "natural gas prices", "price of natural gas", "prices of natural gas", "natural gas costs",
    "cost of natural gas", "higher natural gas", "lower natural gas", "gas margin",
]


def passages(tickers: list[str]) -> int:
    index = json.loads((own15.CACHE / "index.json").read_text(encoding="utf-8"))
    for t in tickers:
        page = own15.text_of((own15.CACHE / f"{t}.htm").read_text(encoding="utf-8"))
        hits = []
        for a, b in thin.spans_of(page, KEYS, before=250, after=350):
            chunk = page[a:b]
            # keep only passages that also name gas, or give a generation share
            if re.search(r"(?i)gas|generat", chunk):
                hits.append((a, b))
        out = [f"{t} {index[t]['url']} filed {index[t]['filed']}"] + [
            f"\n--- [{a}] ...{page[a:b]}..." for a, b in hits]
        (own15.CACHE / f"{t}.b5.txt").write_text("\n".join(out), encoding="utf-8")
        print(f"{t}: {len(hits)} passages, {sum(b - a for a, b in hits):,} chars;"
              f" 'natural gas' x{len(re.findall('(?i)natural gas', page))}")
    return 0


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "passages"
    tickers = sys.argv[2].split(",") if len(sys.argv) > 2 else TICKERS
    if cmd == "fetch":
        own15.TICKERS = tickers
        raise SystemExit(own15.fetch())
    raise SystemExit(passages(tickers))
