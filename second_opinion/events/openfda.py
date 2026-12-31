"""FDA device recalls: openFDA's ``recall`` and ``enforcement`` endpoints, by exact firm name.

One recall event has many product rows. They are grouped by the event number (``res_event_number``
in one endpoint, ``event_id`` in the other), and the two endpoints' rows for one event merge.
"""

import hashlib
import json
from datetime import date, timedelta
from urllib.parse import quote

from .http import Failed

SOURCE = "openfda"
RECALL = "https://api.fda.gov/device/recall.json"
ENFORCEMENT = "https://api.fda.gov/device/enforcement.json"
ENTRY_FIELDS = ("fda_firms",)
LOOKBACK_DAYS = 365
LIMIT = 100
PAGE = "https://www.accessdata.fda.gov/scripts/cdrh/cfdocs/cfRES/res.cfm?id="


def urls_for(firm: str) -> tuple[str, str]:
    q = quote(f'recalling_firm:"{firm}"')
    return (f"{RECALL}?search={q}&sort=event_date_posted:desc&limit={LIMIT}",
            f"{ENFORCEMENT}?search={q}&sort=report_date:desc&limit={LIMIT}")


def _day(v) -> str | None:
    s = str(v or "")
    if len(s) == 8 and s.isdigit():
        return f"{s[:4]}-{s[4:6]}-{s[6:]}"
    return s[:10] if len(s) >= 10 else None


def events(recall_rows, enforcement_rows, firms, as_of: str) -> list[dict]:
    firms_l = {f.lower() for f in firms}
    since = (date.fromisoformat(as_of) - timedelta(days=LOOKBACK_DAYS)).isoformat()
    groups: dict = {}
    for r in recall_rows or []:
        if (r.get("recalling_firm") or "").lower() in firms_l and r.get("res_event_number"):
            g = groups.setdefault(str(r["res_event_number"]), {"recall": [], "enf": []})
            g["recall"].append(r)
    for r in enforcement_rows or []:
        if (r.get("recalling_firm") or "").lower() in firms_l and r.get("event_id"):
            g = groups.setdefault(str(r["event_id"]), {"recall": [], "enf": []})
            g["enf"].append(r)
    out = []
    for num, g in groups.items():
        posted = min((_day(r.get("event_date_posted")) for r in g["recall"] if r.get("event_date_posted")), default=None)
        report = min((_day(r.get("report_date")) for r in g["enf"] if r.get("report_date")), default=None)
        started = min((_day(r.get("event_date_initiated") or r.get("recall_initiation_date"))
                       for r in g["recall"] + g["enf"]
                       if r.get("event_date_initiated") or r.get("recall_initiation_date")), default=None)
        record_date = posted or report
        if not record_date or record_date < since:
            continue
        numbers = sorted({r.get("product_res_number") for r in g["recall"] if r.get("product_res_number")}
                         | {r.get("recall_number") for r in g["enf"] if r.get("recall_number")})
        classes = sorted({(r.get("classification") or "").replace("Class ", "") for r in g["enf"]} - {""})
        first = (g["recall"] or g["enf"])[0]
        cfres = next((r.get("cfres_id") for r in g["recall"] if r.get("cfres_id")), None)
        out.append({
            "event_key": f"fda_recall:{num}", "source": SOURCE, "kind": "device_recall",
            "match": {"field": "recalling_firm", "term": first.get("recalling_firm"), "type": "company"},
            "source_id": num, "ids": [num] + numbers, "title": "",
            "agency_dates": {"recall_initiated": started, "posted": posted, "report_date": report},
            "record_date": record_date, "classes": classes, "product_records": max(len(numbers), 1),
            "url": f"{PAGE}{cfres}" if cfres else "",
            "raw_sha256": hashlib.sha256(json.dumps(g, sort_keys=True).encode()).hexdigest()})
    out.sort(key=lambda e: e["record_date"], reverse=True)
    return out


def fetch(http, entities: dict, as_of: str) -> dict:
    out = {}
    for t, e in entities.items():
        firms = e.get("fda_firms") or []
        if not firms:
            continue
        recall, enf = [], []
        for firm in firms:
            for url, into in zip(urls_for(firm), (recall, enf)):
                body = http.get_json(url, empty_on_404=True)            # openFDA answers 404 for no match
                if body is None:
                    continue
                if not isinstance(body, dict) or not isinstance(body.get("results"), list):
                    raise Failed("unexpected_shape")
                into += body["results"]
        out[t] = events(recall, enf, firms, as_of)
    return out
