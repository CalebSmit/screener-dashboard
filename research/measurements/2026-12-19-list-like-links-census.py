"""Which links in `industry_links.json` might read like lists - a census to size the next re-read
(plan/industry-view.md, after note section 20 found four company links that did not meet rule 4).

A screen, not a verdict: a link is FLAGGED when none of its own words (`why`, `evidence`, `seen`)
carries a phrase that could meet rule 4 - a rank word next to the commodity's role, a share of costs or
revenue, a dependence, a named year's move, or the pass-through / recovery wording the utilities'
links rest on. A flagged link is read against its page by a session before anything changes; an
unflagged one is not thereby confirmed. The word list was written before the census was run.

Writes nothing. Run: python research/measurements/2026-12-19-list-like-links-census.py
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

STRONG = [r"\bmain\b", r"\bmajor\b", r"\bprincipal\b", r"\bprimar", r"\blargest\b", r"\bmost\b",
          r"\bsignificant", r"\bkey\b", r"\bimportant\b", r"\bdepend", r"\d+(\.\d+)?\s?%", r"\bpercent",
          r"\bmajority\b", r"\bpredominant", r"\bchiefly\b", r"\bmostly\b", r"\blargely\b",
          r"\bsubstantial", r"\bcritical\b", r"\bessential\b", r"\bdriven\b", r"\bdriver",
          r"\b(19|20)\d\d\b", r"\brecover", r"\bpass(ed|es)?[- ]through\b", r"\bpassed\b",
          r"\bcorrelat", r"\bhighly\b", r"\bheavily\b", r"\bdirectly\b", r"\bprices? (it|we) receive",
          r"\brevenue", r"\bsales of\b", r"\bproduc(es|tion of)\b"]


def flagged(link: dict) -> bool:
    text = " ".join(str(link.get(f) or "") for f in ("why", "evidence", "seen")).lower()
    return not any(re.search(p, text) for p in STRONG)


def main() -> int:
    data = json.loads((ROOT / "industry_links.json").read_text(encoding="utf-8"))
    total = hit = 0
    for field in ("stocks", "industries"):
        rows = []
        for name, v in data[field].items():
            for x in v.get("links") or []:
                total += 1
                if flagged(x):
                    hit += 1
                    rows.append((name, x["driver"], x["why"]))
        print(f"\n{field}: {len(rows)} flagged")
        for name, d, w in rows:
            print(f"  {name:<34} {d:<22} {w}")
    print(f"\n{hit} of {total} links flagged for a re-read")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
