"""The "Official records" lines: fixed templates filled by code.

Source free text (recall reasons, abstracts) is never shown. A short title is shown only when it
passes the word check; a title that fails is dropped and the template kept. An agency's own date
appears only with its label. A row found before tracking began says so and carries no first-seen
date.
"""

import re
from datetime import date

from .. import settings, words

IN_FILINGS = {"no": "Not in the filings read; not weighed.",
              "yes": "Also named in a later filing; not weighed.",
              "not_checked": "Not weighed."}
NOT_SET_UP = "Official records: not set up for this company yet."
BEFORE = "On record before tracking began."
TITLE_MAX = 110
MERGE_DAYS = 10
SEC_PREFIX = "https://www.sec.gov/Archives/edgar/data/"
_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
# Words a recall or rule title may carry that read as a trading word on a page about a stock.
_TITLE_DROP = re.compile(r"\b(sale|sales|sold|resold|resale|sell|sells|selling|buy|buys|buying|bought|"
                         r"purchase|purchases|purchased)\b", re.I)
FR_KIND = {"rule": "rule", "proposed_rule": "proposed rule", "notice": "notice"}
SOURCE_NAMES = {"cms_coverage": "CMS Medicare Coverage Database", "fedreg": "Federal Register", "openfda": "openFDA",
                "cpsc": "U.S. Consumer Product Safety Commission", "sec_8k_scan": "SEC EDGAR",
                "catastrophe": "OpenFEMA"}


def nice(iso: str | None) -> str | None:
    try:
        d = date.fromisoformat(str(iso)[:10])
    except ValueError:
        return None
    return f"{_MONTHS[d.month - 1]} {d.day}, {d.year}"


def title_for(raw: str | None) -> str | None:
    """The title as shown, or None when it is empty or fails the word check."""
    t = " ".join((raw or "").split())
    if not t or '"' in t or _TITLE_DROP.search(t) or words.find_banned(t):
        return None
    if len(t) > TITLE_MAX:                              # a long title is cut at a word, and shows that it was
        t = t[:TITLE_MAX - 3].rsplit(" ", 1)[0].rstrip(" ,;:") + "..."
    return t


def date_of_record(row: dict) -> str | None:
    """First sight when it was recorded; for a row from before tracking, the agency's own date."""
    return row.get("first_seen_date") or row.get("record_date")


def allowed_url(url: str | None) -> str | None:
    ok = url and url.startswith(tuple(settings.RECORD_URL_PREFIXES) + (SEC_PREFIX,))
    return url if ok else None


def text_for(row: dict, in_filings: str = "not_checked") -> str | None:
    tail = IN_FILINGS[in_filings]
    back = row.get("backfill")
    dates = row.get("agency_dates") or {}
    src = row["source"]
    if src == "cms_coverage":
        title = title_for(row.get("title"))
        head = "Medicare coverage proposal on record before tracking began" if back else \
            f"Medicare coverage proposal posted, {nice(row.get('first_seen_date'))}"
        mid = f': "{title}" ({row["source_id"]})' if title else f' ({row["source_id"]})'
        end = nice(dates.get("comment_end"))
        text = f"{head}{mid}" + (f"; comments close {end}" if end else "") + \
            f". Names no company; listed here for its product category. {tail}"
        back = False
    elif src == "openfda":
        n = row.get("product_records") or 1
        cls = "Class " + " and ".join(row["classes"]) if row.get("classes") else "class not yet listed"
        text = (f"FDA device recall posted, {nice(dates.get('posted') or dates.get('report_date'))} "
                f"({cls}, {n} product record{'s' if n != 1 else ''}). {tail}")
    elif src == "fedreg":
        title = title_for(row.get("title"))
        text = (f"Federal Register {FR_KIND[row['kind']]}, {nice(dates.get('publication_date'))}, {row.get('agency')}"
                + (f': "{title}"' if title else "") + f". {tail}")
    elif src == "cpsc":
        text = (f"Consumer product recall, {nice(dates.get('recall_date'))}: {row['match']['term']} "
                f"listed as {row['role']}. {tail}")
    elif src == "sec_8k_scan":
        items = " and ".join(row.get("items") or [])
        text = (f"Current report (8-K{' Item ' + items if items else ''}), {nice(dates.get('filed'))}, "
                f"mentions: {row.get('keyword_class')}.")
        back = False                                   # a filing's date is public; nothing to label
    elif src == "catastrophe":
        n, types = row.get("declarations") or 0, [t for t in row.get("types") or [] if not words.find_banned(t)]
        text = f"Federal disaster declarations, last 30 days: {n}" + (f" ({', '.join(types)})" if types else "") + "."
        back = False
    else:
        return None
    if back:
        text += " " + BEFORE
    names = (row.get("agency") or "", (row.get("match") or {}).get("term") or "")
    return None if "None" in text.split('"')[0] or words.find_banned(text, data_names=names) else text


def in_filings(row: dict, filings, read_text) -> str:
    """Whether a filing made after the record names it: ``yes``, ``no`` or ``not_checked``."""
    since = date_of_record(row)
    later = [f for f in filings or [] if since and str(f.get("filed") or "") > since
             and str(f.get("form") or "").upper().startswith(("10-K", "10-Q", "8-K"))]
    if not later:
        return "no"
    needles = {str(x).lower() for x in [row.get("source_id")] + list(row.get("ids") or []) if x}
    if len(row.get("title") or "") >= 12:
        needles.add(row["title"].lower())
    unknown = False
    for f in later:
        text = read_text(f["accession"]) if read_text else None
        if text is None:
            unknown = True
        elif any(n in text.lower() for n in needles):
            return "yes"
    return "not_checked" if unknown else "no"


def _days_apart(a: str, b: str) -> int:
    return abs((date.fromisoformat(a[:10]) - date.fromisoformat(b[:10])).days)


def select(rows, as_of: str, *, filings=(), read_text=None) -> tuple[list[dict], int]:
    """At most three lines from the last 90 days, newest first; and how many rows were merged.

    A current report and an agency record are one line only when they share a record number and
    sit within ten days of each other. Without a shared number they stay apart: a false merge
    hides an event.
    """
    live = []
    for r in rows:
        d = date_of_record(r)
        if r.get("shown") is False or not d or d > as_of or _days_apart(d, as_of) > settings.EVENTS_WINDOW_DAYS:
            continue
        live.append(r)
    merged, also = 0, {}
    for k in [r for r in live if r["source"] == "sec_8k_scan"]:
        shared = set(k.get("ids") or []) - {k.get("source_id")}
        for a in live:
            if a["source"] != "sec_8k_scan" and shared & set(a.get("ids") or []) \
                    and _days_apart(date_of_record(k), date_of_record(a)) <= MERGE_DAYS:
                also[a["event_key"]] = k
                live = [r for r in live if r is not k]
                merged += 1
                break
    live.sort(key=lambda r: (date_of_record(r), r["event_key"]), reverse=True)
    out = []
    for r in live:
        text = text_for(r, in_filings(r, filings, read_text) if r["source"] != "sec_8k_scan" else "not_checked")
        if not text:
            continue
        line = {"text": text, "url": allowed_url(r.get("url")), "source": r["source"],
                "first_seen": r.get("first_seen_date")}
        k = also.get(r["event_key"])
        if k:
            line["text"] += f" Also in a current report (8-K), {nice(k['agency_dates'].get('filed'))}."
            line["also_url"] = allowed_url(k.get("url"))
        out.append(line)
        if len(out) == settings.EVENTS_MAX_LINES:
            break
    return out, merged


def coverage_clause(by_ticker: dict) -> str | None:
    """The coverage line's clause: how many names had a source that could not be read."""
    k = sum(1 for v in by_ticker.values() if "not_checked" in (v.get("records_checked") or {}).values())
    return f"{k} not checked for official records" if k else None
