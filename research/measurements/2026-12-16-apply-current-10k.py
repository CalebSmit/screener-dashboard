"""Apply the 2026-12-16 (13:00) move: every link on a filing made in 2025 goes to the company's current
10-K (fetched by 2026-12-16-links-to-the-current-10k.py, index in data/sec/filings_10c/index.json).

22 of the 33 links had every fragment of `evidence` and `seen` on the current page word for word and move
with their sentence unchanged. The other 11 were read on the new page; what changed, and why, is in
EDITS below and in research/2026-12-13-commodity-ties.md section 16. `second_reader` is reset to
"pending" on every moved link until the second reader's verdicts are written in (SECOND_READER).

Idempotent: a link already on its current page is left alone. Run once, then `... verify`.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
INDEX = ROOT / "data" / "sec" / "filings_10c" / "index.json"
ACC = re.compile(r"/Archives/edgar/data/0*(\d+)/(\d{10})(\d{2})(\d{6})/")

CIK = {
    "91142": "AOS", "915913": "ALB", "1579241": "ALLE", "1748790": "AMCR", "1521332": "APTV",
    "1664703": "BE", "1058090": "CMG", "16918": "STZ", "900075": "CPRT", "315189": "DE",
    "1551182": "ETN", "1048911": "FDX", "47217": "HPQ", "48465": "HRL", "91419": "SJM",
    "1489393": "LYB", "80424": "PG", "884887": "RCL", "2023554": "SNDK", "1385157": "TEL",
    "1318605": "TSLA",
}
NAME = {
    "AOS": "A. O. Smith", "ALB": "Albemarle", "ALLE": "Allegion", "AMCR": "Amcor", "APTV": "Aptiv",
    "BE": "Bloom Energy", "CMG": "Chipotle", "STZ": "Constellation Brands", "CPRT": "Copart",
    "DE": "Deere", "ETN": "Eaton", "FDX": "FedEx", "HPQ": "HP", "HRL": "Hormel Foods",
    "SJM": "J.M. Smucker", "LYB": "LyondellBasell", "PG": "Procter & Gamble",
    "RCL": "Royal Caribbean", "SNDK": "Sandisk", "TEL": "TE Connectivity", "TSLA": "Tesla",
}
# The fiscal year a 10-K covers: the year its period ends in, except where the company names its
# year otherwise (Constellation's year to February 2026 is its fiscal 2026; Deere's to 2 November
# 2025 is fiscal 2025; Sandisk's to 3 July 2026 is fiscal 2026).

# (ticker, driver) -> fields replaced, from the passage read on the current page.
EDITS = {
    ("ALB", "lithium"): {
        "why": "Its Energy Storage sales and profits depend strongly on lithium market prices.",
        "evidence": "Energy Storage net sales and profitability are strongly dependent on lithium market prices, which are volatile",
        "seen": "increases or decreases in lithium market pricing could have a material impact on our results",
    },
    ("AMCR", "plastic resin"): {
        "why": "Polymer resins and films are among its major raw materials; some contracts pass price changes on to customers.",
        "evidence": "Polymer resins and films, paper, paperboard, inks, solvents, adhesives, and aluminum constitute the major raw materials we use",
        "seen": "contractual provisions that allow for pass through of raw material price fluctuations to customers within predefined periods",
    },
    ("DE", "farm commodity prices"): {
        "evidence": "impact the price of farm commodities and consequently the demand for our equipment",
        "seen": "fluctuating agricultural commodity prices, which directly affect sales of agricultural equipment",
    },
    ("HPQ", "memory chips"): {
        "evidence": "increasing memory and storage costs, and potential supply chain constraints in our Personal Systems business",
        "seen": "gross margin declines in certain businesses ... especially industry-wide memory shortages, increasing memory and storage costs",
    },
    ("SJM", "coffee beans"): {
        "seen": "significant increases in the cost of green coffee could have an adverse impact on our profitability",
    },
    ("SJM", "peanuts"): {
        "evidence": "Green coffee, peanuts, flour, sugar, oils, fats, fruit, and other ingredients are obtained from various suppliers",
        "seen": "purchase and use large quantities of many different commodities and agricultural products in the manufacturing of our products, including green coffee, peanuts",
    },
    ("SNDK", "NAND flash memory"): {
        "evidence": "periods of excess capacity leading to liquidation of excess inventories",
    },
    ("TEL", "copper"): {
        "why": "Its connectors are made with copper; it bought about 194 million pounds in fiscal 2026.",
        "evidence": "we purchased approximately 194 million pounds of copper",
    },
    ("TEL", "gold"): {
        "why": "Gold is used to plate its connectors; it bought about 106,000 ounces in fiscal 2026.",
    },
    ("TEL", "silver"): {
        "why": "Silver is also used for plating; it bought about 1.8 million ounces in fiscal 2026.",
    },
    ("TSLA", "lithium"): {
        "evidence": "raw materials including aluminum, steel, lithium, nickel and copper",
    },
    ("TSLA", "aluminum"): {
        "evidence": "raw materials including aluminum, steel, lithium, nickel and copper",
        "seen": "Our products use various raw materials including aluminum, steel, lithium, nickel and copper.",
    },
    ("TSLA", "steel"): {
        "seen": "Our products use various raw materials including aluminum, steel, lithium, nickel and copper.",
    },
}

# Filled in after the second reader: (where, name, driver) -> verdict. Empty means "pending".
SECOND_READER: dict[tuple[str, str, str], str] = {}


def fiscal_label(t: str, period: str) -> str:
    y = int(period[:4])
    return f"{NAME[t]} 10-K (fiscal {y})"


def main() -> int:
    index = json.loads(INDEX.read_text(encoding="utf-8"))
    path = ROOT / "industry_links.json"
    d = json.loads(path.read_text(encoding="utf-8"))
    moved = 0
    for sec in ("industries", "stocks"):
        for name, v in d[sec].items():
            for lk in v.get("links", []):
                m = ACC.search(lk.get("source", ""))
                if not m or m.group(1) not in CIK:
                    continue
                t = CIK[m.group(1)]
                cur = index[t]
                if lk["source"] != cur["url"] and m.group(3) == "25":
                    lk["was_source"] = lk["source"]
                    lk["source"] = cur["url"]
                    lk["source_name"] = fiscal_label(t, cur["period"])
                    lk.update(EDITS.get((t, lk["driver"]), {}))
                    lk["second_reader"] = "pending"
                    moved += 1
                key = (sec, name, lk["driver"])
                if key in SECOND_READER and lk["source"] == cur["url"]:
                    lk["second_reader"] = SECOND_READER[key]
    path.write_text(json.dumps(d, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"moved {moved} links")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
