"""Medicare coverage proposals: the CMS Coverage API's proposed-LCD report, one request a night.

Report endpoints only. The data and licence endpoints need a token that accepts medical-code
licences; that is the owner's decision and nothing here needs it. A proposal names a product
category, not a company, so the match is a topic term and the line says so.
"""

import hashlib
import json
import re

from . import store

SOURCE = "cms_coverage"
REPORT = "https://api.coverage.cms.gov/v1/reports/local-coverage-proposed-lcds"
ENTRY_FIELDS = ("coverage_terms",)
_COMMENT_END = re.compile(r"Comments? End\w*\s+(\d{2})/(\d{2})/(\d{4})", re.I)


def _iso(mdy: str | None) -> str | None:
    m = re.fullmatch(r"(\d{2})/(\d{2})/(\d{4})", (mdy or "").strip())
    return f"{m.group(3)}-{m.group(1)}-{m.group(2)}" if m else None


def events(rows: list, entry: dict) -> list[dict]:
    out = []
    for r in rows or []:
        title, note = r.get("title") or "", r.get("note") or ""
        hit = next(((f, t) for t in entry.get("coverage_terms") or [] for f, v in (("title", title), ("note", note))
                    if store.matches(t, v)), None)
        if not hit:
            continue
        m = _COMMENT_END.search(note)
        doc = str(r.get("document_display_id") or "")
        out.append({
            "event_key": f"cms_lcd:{doc}:v{r.get('document_version')}", "same_as": f"cms_lcd:{doc}|{note.strip()}",
            "source": SOURCE, "kind": "coverage_proposal", "match": {"field": hit[0], "term": hit[1], "type": "topic"},
            "source_id": doc, "ids": [doc], "title": title.strip(),
            "agency_dates": {"updated_on": _iso(r.get("updated_on")),
                             "comment_end": f"{m.group(3)}-{m.group(1)}-{m.group(2)}" if m else None},
            "record_date": _iso(r.get("updated_on")), "url": r.get("url") or "",
            "raw_sha256": hashlib.sha256(json.dumps(r, sort_keys=True).encode()).hexdigest()})
    return out


def fetch(http, entities: dict, as_of: str) -> dict:
    """``{ticker: [event, ...]}`` for every ticker with coverage terms."""
    wanted = {t: e for t, e in entities.items() if e.get("coverage_terms")}
    if not wanted:
        return {}
    rows = (http.get_json(REPORT) or {}).get("data")
    if not isinstance(rows, list):
        from .http import Failed
        raise Failed("unexpected_shape")
    return {t: events(rows, e) for t, e in wanted.items()}
