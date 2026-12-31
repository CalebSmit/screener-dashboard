"""Federal Register rules and proposed rules, and notices from agencies a ticker's entry allows.

One request per distinct (agencies, term, types) rule; tickers that share a rule share its request.
The site's search matches a term anywhere in a document's full text, which on the first live run
(2026-12-30) gave utilities "Combined Notice of Filings" and chip makers a rule on Syria. So a
document counts only when the term is in its title or its abstract.
"""

import hashlib
import json
from datetime import date, timedelta
from urllib.parse import quote

from . import store
from .http import Failed

SOURCE = "fedreg"
API = "https://www.federalregister.gov/api/v1/documents.json"
ENTRY_FIELDS = ("fr", "names")
TYPES = {"RULE": "Rule", "PRORULE": "Proposed Rule", "NOTICE": "Notice"}
LOOKBACK_DAYS = 365
PER_PAGE = 50


def url_for(rule: dict, term: str, as_of: str) -> str:
    since = (date.fromisoformat(as_of) - timedelta(days=LOOKBACK_DAYS)).isoformat()
    parts = ["conditions[term]=" + quote(f'"{term}"')]
    parts += [f"conditions[agencies][]={a}" for a in rule["agencies"]]
    parts += [f"conditions[type][]={t}" for t in rule["types"]]
    parts += [f"conditions[publication_date][gte]={since}", "order=newest", f"per_page={PER_PAGE}"]
    return API + "?" + "&".join(parts)


def events(results: list, rule: dict, term: str, names=()) -> list[dict]:
    """Filter again in code: the type must be one the rule allows and the agency one it names."""
    allowed = {TYPES[t] for t in rule["types"]}
    out = []
    for r in results or []:
        agencies = [a for a in r.get("agencies") or [] if a.get("slug") in rule["agencies"]]
        if r.get("type") not in allowed or not agencies or not r.get("document_number"):
            continue
        field = next((f for f in ("title", "abstract") if store.matches(term, r.get(f))), None)
        if field is None:
            continue
        doc = r["document_number"]
        out.append({
            "event_key": f"fr:{doc}", "source": SOURCE,
            "kind": {"Rule": "rule", "Proposed Rule": "proposed_rule", "Notice": "notice"}[r["type"]],
            "match": {"field": field, "term": term,
                      "type": "company" if term.lower() in {n.lower() for n in names} else "topic"},
            "source_id": doc, "ids": [doc], "title": " ".join((r.get("title") or "").split()),
            "agency": agencies[0].get("name") or "", "agency_dates": {"publication_date": r.get("publication_date")},
            "record_date": r.get("publication_date"), "url": r.get("html_url") or "",
            "raw_sha256": hashlib.sha256(json.dumps(r, sort_keys=True).encode()).hexdigest()})
    return out


def fetch(http, entities: dict, as_of: str) -> dict:
    out, cache = {}, {}
    for t, e in entities.items():
        if not e.get("fr"):
            continue
        found, seen = [], set()
        for rule in e["fr"]:
            for term in rule["terms"]:
                url = url_for(rule, term, as_of)
                if url not in cache:
                    body = http.get_json(url)
                    if not isinstance(body, dict) or not isinstance(body.get("results", []), list):
                        raise Failed("unexpected_shape")
                    cache[url] = body.get("results") or []
                for ev in events(cache[url], rule, term, e.get("names") or ()):
                    if ev["event_key"] not in seen:
                        seen.add(ev["event_key"])
                        found.append(ev)
        out[t] = found
    return out
