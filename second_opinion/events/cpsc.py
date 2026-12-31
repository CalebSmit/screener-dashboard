"""Consumer product recalls (CPSC). Off until the owner says yes (OPEN-QUESTIONS Q11).

Company fields only (manufacturer, importer, distributor), never the title: "Delta" in a title
matched five unrelated products. A record that names the company only as a retailer is logged and
not shown. The API returns every record when a parameter name is misspelled, so a parameter not
on the known list is refused before any request.
"""

import hashlib
import json
from datetime import date, timedelta
from urllib.parse import quote

from . import store
from .http import Failed

SOURCE = "cpsc"
API = "https://www.saferproducts.gov/RestWebServices/Recall"
ENTRY_FIELDS = ("cpsc_entities",)
LOOKBACK_DAYS = 365
# The 23 parameters of the programmer's guide (2018-09-17). ``DateEnd`` and ``RecallFirm`` appear
# in the guide's own sample code and are not valid.
PARAMS = frozenset((
    "format", "RecallNumber", "RecallDateStart", "RecallDateEnd", "LastPublishDateStart", "LastPublishDateEnd",
    "RecallURL", "RecallTitle", "ConsumerContact", "RecallDescription", "ProductName", "ProductDescription",
    "ProductModel", "ProductType", "RecallInconjunctionCountry", "ImageURL", "Injury", "ManufacturerCountry",
    "UPC", "Hazard", "Remedy", "RemedyOption", "Manufacturer", "Retailer", "Importer", "Distributor", "RecallID"))
COMPANY_FIELDS = (("Importers", "importer", "Importer"), ("Manufacturers", "manufacturer", "Manufacturer"),
                  ("Distributors", "distributor", "Distributor"))


def url_for(**params) -> str:
    unknown = sorted(set(params) - PARAMS)
    if unknown:
        raise ValueError(f"not a CPSC Recall parameter: {', '.join(unknown)}")
    return API + "?" + "&".join(f"{k}={quote(str(v))}" for k, v in params.items())


def _names(record: dict, field: str) -> list[str]:
    return [str(x.get("Name") or "") for x in record.get(field) or [] if isinstance(x, dict)]


def classify(record: dict, entity: str) -> str | None:
    """``importer``/``manufacturer``/``distributor`` when a company field names the entity,
    ``retailer_only`` when only the retailer list does, else None."""
    for field, role, _param in COMPANY_FIELDS:
        if any(store.matches(entity, n) for n in _names(record, field)):
            return role
    if any(store.matches(entity, n) for n in _names(record, "Retailers")):
        return "retailer_only"
    return None


def events(records: list, entities_list) -> list[dict]:
    out, seen = [], set()
    for r in records or []:
        number = str(r.get("RecallNumber") or "")
        if not number or number in seen:
            continue
        hit = next(((e, classify(r, e)) for e in entities_list if classify(r, e)), None)
        if not hit:
            continue
        seen.add(number)
        entity, role = hit
        day = str(r.get("RecallDate") or "")[:10] or None
        out.append({
            "event_key": f"cpsc:{number}", "source": SOURCE, "kind": "product_recall",
            "match": {"field": role, "term": entity, "type": "company"},
            "source_id": number, "ids": [number], "title": "", "role": role, "shown": role != "retailer_only",
            "agency_dates": {"recall_date": day}, "record_date": day, "url": r.get("URL") or "",
            "raw_sha256": hashlib.sha256(json.dumps(r, sort_keys=True).encode()).hexdigest()})
    return out


def fetch(http, entities: dict, as_of: str) -> dict:
    since = (date.fromisoformat(as_of) - timedelta(days=LOOKBACK_DAYS)).isoformat()
    out = {}
    for t, e in entities.items():
        names = e.get("cpsc_entities") or []
        if not names:
            continue
        records = []
        for name in names:
            for _field, _role, param in COMPANY_FIELDS:
                body = http.get_json(url_for(format="json", RecallDateStart=since, **{param: name}))
                if not isinstance(body, list):
                    raise Failed("unexpected_shape")
                records += body
        out[t] = events(records, names)
    return out
