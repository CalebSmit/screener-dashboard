"""The evidence pack (plan/second-opinion/BUILD-SPEC.md section 5).

Milestone 1 holds the pure layer: ``assemble`` sorts, trims, escapes, numbers and renders the
sources it is handed, and drops from the bottom to fit the pack cap. It reads no file, no
network and no clock. ``build`` (document selection through SEC) arrives in milestone 2.
"""

import hashlib
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timedelta

from . import settings
from .extract import EXTRACTOR_VERSION, GAP, paragraphs

# Order keys: the ``kind`` of a SourceIn, and the keys of settings.SECTION_CAPS (table 5.2).
ORDER = {
    "facts": 1, "text_change": 1.5, "10-Q Part I Item 2": 2, "10-K Item 1A added_headings": 2.5,
    "10-K Item 1A new_changed": 3, "Release": 4, "Prepared remarks": 4.5, "10-K Item 7": 5,
    "10-Q Part II Item 1A": 6, "10-K Item 9A": 7, "10-K Item 3": 8, "10-Q Part II Item 1": 8.5,
    "10-K Item 1A unchanged": 9, "10-K Item 1": 10, "insider": 11,
}
SPEAKER = {
    "facts": "computed_from_xbrl", "text_change": "computed_from_filing_text",
    "10-Q Part I Item 2": "management_mdna", "10-K Item 1A added_headings": "risk_factors",
    "10-K Item 1A new_changed": "risk_factors", "Release": "earnings_release",
    "Prepared remarks": "prepared_remarks", "10-K Item 7": "management_mdna",
    "10-Q Part II Item 1A": "risk_factors", "10-K Item 9A": "controls_and_procedures",
    "10-K Item 3": "legal_proceedings", "10-Q Part II Item 1": "legal_proceedings",
    "10-K Item 1A unchanged": "risk_factors", "10-K Item 1": "business_description",
    "insider": "computed_from_insider_filings",
}
SECTION_NAME = {            # the section= attribute of the <source> tag
    "facts": "Computed facts", "text_change": "What changed",
    "10-Q Part I Item 2": "Part I Item 2 MD&A",
    "10-K Item 1A added_headings": "Risk-factor headings added",
    "10-K Item 1A new_changed": "Item 1A Risk Factors (new or changed since prior 10-K)",
    "Release": "Earnings release", "Prepared remarks": "Prepared remarks",
    "10-K Item 7": "Item 7 MD&A", "10-Q Part II Item 1A": "Part II Item 1A Risk Factors",
    "10-K Item 9A": "Item 9A Controls and Procedures", "10-K Item 3": "Item 3 Legal Proceedings",
    "10-Q Part II Item 1": "Part II Item 1 Legal Proceedings",
    "10-K Item 1A unchanged": "Item 1A Risk Factors", "10-K Item 1": "Item 1 Business",
    "insider": "Insider transactions",
}
_FIXED_LABEL = {            # no form or date
    "facts": "Computed facts", "text_change": "What changed vs a year earlier",
    "insider": "Insider transactions",
}
_PLACE = {                  # the place part of a label, where it is not the key minus its form
    "10-K Item 1A added_headings": "Item 1A headings added since prior 10-K",
    "10-K Item 1A new_changed": "Item 1A (new or changed)",
    "10-K Item 1A unchanged": "Item 1A",
    "Release": "Exhibit 99.1 (earnings release)",
}
_DEFAULT_FORM = {"facts": "computed", "text_change": "computed", "insider": "computed",
                 "Release": "8-K", "Prepared remarks": "8-K"}
_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
MAX_FLAGS = 9
MAX_SOURCES = 99


@dataclass(frozen=True)
class SourceIn:
    kind: str
    text: str
    form: str = ""
    filed: str = ""         # YYYY-MM-DD
    period: str = ""
    accession: str = ""
    url: str = ""
    exhibit: str = ""       # "99.2" for a prepared-remarks exhibit; unused by every other kind


@dataclass(frozen=True)
class Pack:
    ticker: str
    text: str
    source_map: dict
    data_gaps: list
    combined_filer: bool
    chars: int
    dropped_sources: list = field(default_factory=list)


def _nice_date(iso: str) -> str:
    y, m, d = (int(x) for x in iso[:10].split("-"))
    return f"{_MONTHS[m - 1]} {d}, {y}"


def label(src: SourceIn) -> str:
    """What the page shows for a source, for example ``10-Q filed Nov 5, 2026, Part I Item 2``."""
    kind = src.kind
    if kind in _FIXED_LABEL:
        return _FIXED_LABEL[kind]
    form = src.form or _DEFAULT_FORM.get(kind) or (kind.split(" ", 1)[0] if " " in kind else "")
    if kind == "Prepared remarks":
        place = f"Exhibit {src.exhibit or '99.2'} (prepared remarks)"
    elif kind in _PLACE:
        place = _PLACE[kind]
    elif " " in kind:
        place = kind.split(" ", 1)[1]           # "10-Q Part I Item 2" -> "Part I Item 2"
    else:
        place = kind                             # a kind with no space is never split
    head = form
    if src.filed:
        head = f"{form} filed {_nice_date(src.filed)}".strip()
    return f"{head}, {place}" if head else place


def trim(text: str, cap) -> tuple[str, bool]:
    """Keep whole paragraphs from the head (about 70% of the room) and the tail, one gap between."""
    if cap is None or len(text) <= cap:
        return text, False
    budget = cap - len(GAP) - 4
    if budget <= 0:
        return text[:max(cap, 0)], True
    paras = paragraphs(text)
    joined = "\n\n".join(paras)
    if len(joined) <= cap:                       # only gap lines and spacing put it over the cap
        return joined, True
    head_room = int(budget * 0.70)
    head_parts, used, i = [], 0, 0
    while i < len(paras):
        need = len(paras[i]) + (2 if head_parts else 0)
        if used + need > head_room:
            break
        head_parts.append(paras[i])
        used += need
        i += 1
    if head_parts:
        head = "\n\n".join(head_parts)
    else:                                        # not even the first paragraph fits: cut it
        piece = paras[0][:head_room]
        cut = piece.rfind(" ")
        head = (piece[:cut] if cut > 0 else piece).rstrip()
        i = 1 if len(paras) > 1 else 0           # a lone paragraph also supplies the tail
    room = budget - len(head)
    tail_parts, used, j = [], 0, len(paras) - 1
    while j >= i:
        need = len(paras[j]) + (2 if tail_parts else 0)
        if used + need > room:
            break
        tail_parts.insert(0, paras[j])
        used += need
        j -= 1
    if tail_parts:
        tail = "\n\n".join(tail_parts)
    elif room > 0:                               # not even the last paragraph fits: keep its end
        piece = paras[-1][-room:]
        cut = piece.find(" ")
        tail = (piece[cut + 1:] if cut >= 0 else piece).lstrip()
    else:
        tail = ""
    return f"{head}\n\n{GAP}\n\n{tail}", True


def _escape(text: str) -> str:
    """Angle brackets become fullwidth so source text can never close a tag; NFKC maps them back."""
    return text.replace("<", "\uff1c").replace(">", "\uff1e")


def _attr(value: str) -> str:
    return _escape(str(value)).replace('"', "'").replace("\n", " ")


def _render(ticker, company, sector, built, entries, registrants, industry_lines, flags):
    combined = len(registrants) >= 2
    head = (f'<evidence_pack ticker="{_attr(ticker)}" company="{_attr(company)}" '
            f'sector="{_attr(sector)}" built="{_attr(built)}"')
    lines = [head + (' combined_filer="true">' if combined else ">")]
    if combined:
        lines.append("<registrants>" + _escape("; ".join(registrants)) + "</registrants>")
    source_map = {}
    for n, e in enumerate(entries, 1):
        sid = f"S{n:02d}"
        attrs = [f'id="{sid}"']
        for name in ("form", "period", "filed"):
            if e[name]:
                attrs.append(f'{name}="{_attr(e[name])}"')
        attrs.append(f'section="{_attr(e["section"])}"')
        attrs.append(f'speaker="{e["speaker"]}"')
        lines.append("<source " + " ".join(attrs) + ">")
        lines.append(e["text"])
        lines.append("</source>")
        source_map[sid] = {k: e[k] for k in ("form", "filed", "period", "section", "speaker",
                                             "accession", "url", "label", "kind", "text")}
    if industry_lines:
        lines.append("<industry_context>")
        lines.extend(_escape(str(x)) for x in industry_lines)
        lines.append("</industry_context>")
    if flags:
        lines.append("<code_flags>")
        lines.extend(f"F{i}: {_escape(str(f))}" for i, f in enumerate(flags[:MAX_FLAGS], 1))
        lines.append("</code_flags>")
    lines.append("</evidence_pack>")
    return "\n".join(lines), source_map


def assemble(ticker, company, sector, built, sources, *, flags=(), registrants=(),
             industry_lines=(), pack_cap=None, section_caps=None) -> Pack:
    """Sort, trim, escape, number and render ``sources``; drop from the bottom to fit the cap."""
    pack_cap = settings.PACK_CAP_CHARS if pack_cap is None else pack_cap
    caps = settings.SECTION_CAPS if section_caps is None else section_caps
    flags, registrants, industry_lines = list(flags), list(registrants), list(industry_lines)
    data_gaps: list[str] = []
    entries = []
    kept = [s for s in sources if (s.text or "").strip()]
    for s in kept:
        if s.kind not in ORDER:
            raise ValueError(f"unknown source kind {s.kind!r}")
    for s in sorted(kept, key=lambda s: ORDER[s.kind]):          # stable: same-kind order is kept
        lab = label(s)
        cap = caps.get(s.kind)
        text, trimmed = trim(s.text.strip(), cap)
        if trimmed:
            data_gaps.append(f"code: {lab} trimmed to {cap:,} characters (head and tail kept)")
        entries.append({
            "form": s.form or _DEFAULT_FORM.get(s.kind) or (s.kind.split(" ", 1)[0] if " " in s.kind else ""),
            "filed": s.filed, "period": s.period, "section": SECTION_NAME[s.kind],
            "speaker": SPEAKER[s.kind], "accession": s.accession, "url": s.url,
            "label": lab, "kind": s.kind, "text": _escape(text),
        })
    if len(entries) > MAX_SOURCES:
        raise ValueError(f"{len(entries)} sources; source ids run S01 to S{MAX_SOURCES}")
    dropped: list[str] = []
    text, source_map = _render(ticker, company, sector, built, entries, registrants, industry_lines, flags)
    while len(text) > pack_cap and entries:
        gone = entries.pop()
        dropped.append(gone["label"])
        data_gaps.append(f"code: {gone['label']} left out to keep the pack under {pack_cap:,} characters")
        text, source_map = _render(ticker, company, sector, built, entries, registrants, industry_lines, flags)
    return Pack(ticker=ticker, text=text, source_map=source_map, data_gaps=data_gaps,
                combined_filer=len(registrants) >= 2, chars=len(text), dropped_sources=dropped)


def item1a_sources(current: SourceIn, marks) -> list[SourceIn]:
    """Split a 10-K Item 1A into its new-or-changed and unchanged sources from the 4.4 marks."""
    if not marks:
        return [replace(current, kind="10-K Item 1A unchanged")]
    paras = paragraphs(current.text)
    status = {m["index"]: m["status"] for m in marks}
    moved = [p for i, p in enumerate(paras) if status.get(i, "same") in ("new", "changed")]
    same = [p for i, p in enumerate(paras) if status.get(i, "same") == "same"]
    out = []
    if moved:
        out.append(replace(current, kind="10-K Item 1A new_changed", text="\n\n".join(moved)))
    if same:
        out.append(replace(current, kind="10-K Item 1A unchanged", text="\n\n".join(same)))
    return out


# 8-K items whose filing changes the vintage, and how many months back each counts (5.3).
ITEM_LOOKBACK_MONTHS = {"1.05": 12, "3.01": 12, "4.01": 12, "5.02": 12, "4.02": 24, "2.05": 24, "2.06": 24}
NT_LOOKBACK_MONTHS = 24
_MONTH_DAYS = 365.25 / 12


def _as_date(value) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value)[:10])


def material_accessions(used, filings, as_of) -> list[str]:
    """The accessions that define a read's vintage: the filings used, plus flag-bearing 8-Ks and NT notices.

    ``filings`` are dicts with ``accession``, ``form``, ``filed`` (YYYY-MM-DD) and ``items`` (a list
    or SEC's comma-joined string). Form 4s and routine 8-Ks (7.01, 8.01, 9.01, 5.07) never count.
    """
    today = _as_date(as_of)
    out = {a for a in used if a}
    for f in filings:
        form = (f.get("form") or "").upper().strip()
        filed = f.get("filed")
        if not filed or not f.get("accession"):
            continue
        age_days = (today - _as_date(filed)).days
        if age_days < 0:
            continue
        if form.startswith("NT 10-K") or form.startswith("NT 10-Q"):
            months = NT_LOOKBACK_MONTHS
        elif form.startswith("8-K"):
            items = f.get("items") or []
            if isinstance(items, str):
                items = items.split(",")
            looks = [ITEM_LOOKBACK_MONTHS[i.strip()] for i in items if i.strip() in ITEM_LOOKBACK_MONTHS]
            if not looks:
                continue
            months = max(looks)
        else:
            continue
        if timedelta(days=age_days) <= timedelta(days=months * _MONTH_DAYS):
            out.add(f["accession"])
    return sorted(out)


def vintage(material, extractor_version: str = EXTRACTOR_VERSION) -> str:
    """Twelve hex characters naming the set of filings a read rests on."""
    body = "\n".join(sorted(material)) + "\n" + extractor_version
    return hashlib.sha256(body.encode("utf-8")).hexdigest()[:12]


def build(ticker, as_of, mode):
    """Select, fetch and section a company's filings, then assemble. Arrives in milestone 2."""
    raise NotImplementedError("pack.build needs the SEC layer of milestone 2")
