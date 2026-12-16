"""Which stocks show an industry row's links (no `stocks` entry of their own). Read-only; used
2026-12-16 (13:00) before rewording industry rows. Industry membership from the newest run's
industry field as the published detail payload carries it."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
ROWS = sys.argv[1:] or ["Packaged Foods", "Integrated Freight & Logistics",
                        "Security & Protection Services", "Beverages - Brewers",
                        "Household & Personal Products", "Oil & Gas Midstream"]


def load(name):
    t = (ROOT / name).read_text(encoding="utf-8")
    return json.loads(t[t.index("{"): t.rstrip().rstrip(";").rindex("}") + 1])


def main():
    links = json.loads((ROOT / "industry_links.json").read_text(encoding="utf-8"))
    detail = load("dashboard_detail.js").get("detail", {})
    ind = {}
    for t, v in detail.items():
        if isinstance(v, dict) and v.get("industry"):
            ind[t] = v["industry"]
    print(f"{len(ind)} stocks with an industry")
    for row in ROWS:
        members = sorted(t for t, i in ind.items() if i == row)
        own = [t for t in members if t in links["stocks"]]
        inherit = [t for t in members if t not in links["stocks"]]
        print(f"{row}: {len(members)} members; pinned {own}; inherit {inherit}")


if __name__ == "__main__":
    main()
