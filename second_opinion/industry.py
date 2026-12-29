"""The pack's industry context block (plan/second-opinion/BUILD-SPEC.md 5.4).

Read-only use of ``industry_links.json``: the researched commodity and industry ties the stock
sheet already shows. Context for the advocates and judges, never a quotable source.
"""

import json

from . import numbers, paths, words

MAX_LINKS = 3
NONE_FOUND = "I1: No commodity link was found in its own filing (researched)."
ROLE_WORDS = {"sells": "Sells", "buys": "Cost link:", "tied": "Tied to"}


def load_links(root=None) -> dict:
    try:
        return json.loads(((root or paths.SHARED_ROOT) / "industry_links.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _sentence(s: str) -> str:
    s = (s or "").strip()
    return s if not s or s[-1] in ".!?" else s + "."


def context(ticker: str, links: dict | None = None) -> tuple[list[str], list[str], dict | None]:
    """``(lines, data_gaps, ind)``: the block's lines, any lines left out, and the payload's ``ind``."""
    links = load_links() if links is None else links
    entry = (links.get("stocks") or {}).get(ticker) or {}
    rows = (entry.get("links") or [])[:MAX_LINKS]
    if not rows:
        if ticker in (links.get("checked") or {}):
            return [NONE_FOUND], [], {"drivers": [], "none_found": True}
        return [], [], None
    lines, gaps, drivers = [], [], []
    for row in rows:
        role = ROLE_WORDS.get(row.get("role"), "Tied to")
        body = f"{row.get('driver', '')}. {_sentence(row.get('why'))} Researched from {row.get('source_name', '')}."
        # The role word is this module's own fixed template ("Sells" names what the company sells,
        # it is not advice); the researched words are what the advice ban reads.
        cited = f"{row.get('why', '')} {row.get('evidence', '')} {row.get('source_name', '')}"
        if words.find_banned(body) or not numbers.check(body, cited).ok:
            gaps.append("code: an industry context line was left out (it did not pass the word or number check)")
            continue
        lines.append(f"I{len(lines) + 1}: {role} {body}")
        drivers.append(row.get("driver", ""))
    return lines, gaps, ({"drivers": drivers, "none_found": False} if lines else None)


def context_lines(ticker: str, links: dict | None = None) -> list[str]:
    return context(ticker, links)[0]
