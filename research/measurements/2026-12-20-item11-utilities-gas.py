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

Sixth batch, the same session, written before its pages were read: the three other utility links the census
flags - FirstEnergy's coal ("owns coal-fired power plants"), Alliant's generation fuel ("requires natural
gas and coal") and PSEG's natural gas ("lower natural gas prices often bring lower electricity prices, which
could reduce margins on its nuclear generation"). The same bar, with "natural gas" read as the link's own
commodity: arm 1's share or a named year's result; "could" in a risk factor is not a named year. Alliant's
own gas-distribution link (rates adjust for the cost of gas) is a pass-through statement and is not in this
batch. Keys: KEYS6.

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


TICKERS6 = ["FE", "LNT", "PEG"]
KEYS6 = KEYS + ["coal-fired", "coal prices", "price of coal", "coal costs", "fuel costs", "nuclear generation",
                "power prices", "energy prices", "gross margin"]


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


BAR = re.compile(r"(?i)(primary fuel|principal fuel|largest|main source|primary source|fuel mix|generation mix"
                 r"|energy mix|% of|percent of|natural gas prices|price of natural gas|prices of natural gas"
                 r"|natural gas costs|cost of natural gas|higher natural gas|lower natural gas|gas margin|majority)")


def sentences(tickers: list[str]) -> int:
    """The sentences of each <T>.b5.txt that name gas and carry a bar phrase - the reading list."""
    for t in tickers:
        s = (own15.CACHE / f"{t}.b5.txt").read_text(encoding="utf-8")
        found = sorted({x.strip()[:450] for x in re.split(r"(?<=[.;])\s+", s)
                        if re.search(r"(?i)natural gas|gas-fired|gas generation", x) and BAR.search(x)
                        and len(x) < 700})
        print(f"===== {t} {len(found)}")
        for x in found:
            print("-", x)
    return 0


def shares(tickers: list[str]) -> int:
    """Generation / fuel / capacity share tables: 'Natural gas ... NN %' within 200 characters (bar 1's
    'largest single fuel' arm), printed with their context."""
    for t in tickers:
        page = own15.text_of((own15.CACHE / f"{t}.htm").read_text(encoding="utf-8"))
        print(f"===== {t}")
        seen = 0
        for m in re.finditer(r"(?i)(natural gas|gas-fired)[^.]{0,200}?\d{1,3}(\.\d)? ?%", page):
            ctx = page[max(0, m.start() - 300): m.end() + 200]
            if re.search(r"(?i)generat|fuel|capacity|energy mix|mwh|kwh", ctx):
                print(f"- [{m.start()}] ...{ctx}...")
                seen += 1
            if seen >= 8:
                break
    return 0


def around(t: str, phrase: str, after: int = 1800, n: int = 2) -> int:
    """The first n places a phrase occurs, with what follows - for a section the share search missed."""
    page = own15.text_of((own15.CACHE / f"{t}.htm").read_text(encoding="utf-8"))
    for k, m in enumerate(re.finditer(re.escape(phrase), page)):
        if k >= n:
            break
        print(f"- [{m.start()}] {page[m.start(): m.start() + after]}\n")
    return 0


def words(ref: str = "origin/main") -> int:
    """Words in the ten cards' link sentences, at <ref> and in the working tree (the fewer-words log line)."""
    import subprocess
    root = HERE.parents[1]
    old = json.loads(subprocess.run(["git", "show", f"{ref}:industry_links.json"], cwd=root, capture_output=True,
                                    check=True).stdout.decode("utf-8"))
    new = json.loads((root / "industry_links.json").read_text(encoding="utf-8"))
    for label, d in (("before", old), ("after", new)):
        st = d["stocks"]
        links = [x for t in TICKERS + TICKERS6 for x in st[t]["links"]]
        print(label, len(links), "links,", sum(len(x["why"].split()) for x in links), "words")
    return 0


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "passages"
    if cmd == "words":
        raise SystemExit(words())
    if cmd == "around":
        raise SystemExit(around(sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 1800,
                                int(sys.argv[5]) if len(sys.argv) > 5 else 2))
    if cmd == "shares":
        raise SystemExit(shares(sys.argv[2].split(",") if len(sys.argv) > 2 else TICKERS))
    if cmd == "sentences":
        raise SystemExit(sentences(sys.argv[2].split(",") if len(sys.argv) > 2 else TICKERS))
    tickers = sys.argv[2].split(",") if len(sys.argv) > 2 else TICKERS
    if cmd == "fetch":
        own15.TICKERS = tickers
        raise SystemExit(own15.fetch())
    raise SystemExit(passages(tickers))
