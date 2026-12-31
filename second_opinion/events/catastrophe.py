"""The insurers' disaster line. Off unless the owner turns it on (OPEN-QUESTIONS Q12).

Sector context, not a company record: federal disaster declarations of the last 30 days
(OpenFEMA) and the count of active named storms (NHC). Shown only for tickers whose entry lists
``sector_lines: [catastrophe]``. When on, the view carries OpenFEMA's required credit.
"""

import hashlib
import json
from datetime import date, timedelta
from urllib.parse import quote

from .. import settings
from .http import Failed

SOURCE = "catastrophe"
ENTRY_FIELDS = ("sector_lines",)
OPENFEMA = "https://www.fema.gov/api/open/v2/DisasterDeclarationsSummaries"
DAYS = 30


def fema_url(as_of: str) -> str:
    since = (date.fromisoformat(as_of) - timedelta(days=DAYS)).isoformat()
    return (f"{OPENFEMA}?$filter=" + quote(f"declarationDate ge '{since}'")
            + "&$orderby=" + quote("declarationDate desc") + "&$top=1000")


def summary(fema_body, storms_body, as_of: str) -> dict:
    rows = (fema_body or {}).get("DisasterDeclarationsSummaries")
    storms = (storms_body or {}).get("activeStorms")
    if not isinstance(rows, list) or not isinstance(storms, list):
        raise Failed("unexpected_shape")
    numbers = {r.get("disasterNumber"): r.get("incidentType") for r in rows if r.get("disasterNumber") is not None}
    return {
        "event_key": f"catastrophe:{as_of}", "source": SOURCE, "kind": "disaster_declarations",
        "match": {"field": "sector_lines", "term": "catastrophe", "type": "topic"},
        "source_id": as_of, "ids": [], "title": "", "declarations": len(numbers),
        "types": sorted({str(v) for v in numbers.values() if v}), "active_storms": len(storms),
        "agency_dates": {"as_of": as_of}, "record_date": as_of, "url": "",
        "raw_sha256": hashlib.sha256(json.dumps(sorted(map(str, numbers))).encode()).hexdigest()}


def fetch(http, entities: dict, as_of: str) -> dict:
    wanted = [t for t, e in entities.items() if "catastrophe" in (e.get("sector_lines") or [])]
    if not wanted:
        return {}
    ev = summary(http.get_json(fema_url(as_of)), http.get_json(settings.NHC_STORMS_URL), as_of)
    return {t: [dict(ev)] for t in wanted}
