"""Routine current reports (8-K Items 7.01 and 8.01) that mention a regulator or an event.

No request: the filings and the keyword scan are the ones the flags already made (10.1's
``regulator_event``). This module only turns those flags into dated records.
"""

import hashlib
import re

SOURCE = "sec_8k_scan"
ENTRY_FIELDS = ()
_IDS = (re.compile(r"\bZ-\d{4}-\d{4}\b"), re.compile(r"\bDL?\d{5}\b"), re.compile(r"\b20\d{2}-\d{5}\b"))


def ids_in(text: str | None) -> list[str]:
    """Record numbers a filing quotes: an FDA recall number, an LCD id, a Federal Register number."""
    return sorted({m.group(0) for pat in _IDS for m in pat.finditer(text or "")})


def events(flags, filings=(), text_for=None) -> list[dict]:
    by_acc = {f.get("accession"): f for f in filings or []}
    out = []
    for fl in flags or []:
        if fl.get("code") != "regulator_event":
            continue
        acc = fl.get("accession") or ""
        cls = (fl.get("detail") or {}).get("class") or ""
        items = [i for i in ("7.01", "8.01") if i in (by_acc.get(acc, {}).get("items") or [])]
        text = text_for(acc) if text_for else None
        out.append({
            "event_key": f"sec_8k:{acc}:{cls}", "source": SOURCE, "kind": "current_report",
            "match": {"field": "body", "term": cls, "type": "company"},
            "source_id": acc, "ids": [acc] + ids_in(text), "title": "", "keyword_class": cls, "items": items,
            "agency_dates": {"filed": fl.get("filed")}, "record_date": fl.get("filed"), "url": fl.get("url") or "",
            "raw_sha256": hashlib.sha256(f"{acc}|{cls}".encode()).hexdigest()})
    return out
