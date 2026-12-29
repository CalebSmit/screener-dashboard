"""The evidence pack (plan/second-opinion/BUILD-SPEC.md section 5).

Milestone 1 holds the pure layer: ``assemble`` sorts, trims, escapes, numbers and renders the
sources it is handed, and drops from the bottom to fit the pack cap. It reads no file, no
network and no clock. ``build`` (document selection through SEC) arrives in milestone 2.
"""

import hashlib
import re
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
    # A dropped table's own marker stays where it was (decided 2026-12-29): were it lost here, a
    # quote could run across the removed table and still pass the quote check.
    paras = [q for q in (x.strip() for x in re.split(r"\n\s*\n", text)) if q]
    joined = "\n\n".join(paras)
    if len(joined) <= cap:                       # only spacing put it over the cap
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
        # From the bottom, filing text first. The code's own short lines (no section cap: facts, what
        # changed, the insider line) go only when no filing text is left: dropping a 230-character
        # line saves nothing, and on the first measurement it went from half the packs.
        at = next((i for i in range(len(entries) - 1, -1, -1) if caps.get(entries[i]["kind"]) is not None),
                  len(entries) - 1)
        gone = entries.pop(at)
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


# ====================================================================== milestone 2: build
MODES = ("top25", "followed", "filings_only")
_TENK_KEYS = ("Item 1", "Item 1A", "Item 3", "Item 7", "Item 9A")
_TENQ_KEYS = ("Part I Item 2", "Part II Item 1", "Part II Item 1A")


@dataclass
class Built:
    """Everything one name's build produced: the pack, and what later stages and the page need."""
    pack: Pack
    ticker: str
    cik: int | None = None
    company: str = ""
    sector: str = ""
    sic: str = ""                                     # the filing list's SIC code, for the sector note
    selection: object = None
    flags: list = field(default_factory=list)
    flags_checked: dict = field(default_factory=dict)
    vintage: str = ""
    material: list = field(default_factory=list)
    text_change: object = None
    text_change_line: str = ""
    facts: object = None
    insider: object = None
    industry: dict | None = None
    registrants: list = field(default_factory=list)
    prepared: dict | None = None
    metrics_dropped: list = field(default_factory=list)   # the earlier read's measures not found now
    has_release: bool = False
    sizes: dict = field(default_factory=dict)        # kind -> characters before trimming
    statuses: dict = field(default_factory=dict)     # "10-K Item 7" -> ok | missing | pointer | ...
    stopped_early: str | None = None


class _Docs:
    """One build's view of the cache: raw documents, cleaned text and sections, each made once."""

    def __init__(self, client, cik):
        from . import extract
        self.x, self.client, self.cik = extract, client, cik
        self._text: dict = {}

    def raw(self, f: dict, filename: str | None = None) -> str | None:
        return self.client.document(self.cik, f["accession"], filename or f.get("primary"))

    def clean(self, f: dict, filename: str | None = None):
        key = (f["accession"], filename or f.get("primary"))
        if key not in self._text:
            raw = self.raw(f, filename)
            self._text[key] = self.x.html_to_text(raw) if raw else None
        return self._text[key]

    def _cache_path(self, f: dict, filename: str):
        from . import edgar
        stem = filename.rsplit(".", 1)[0]
        return (self.client.cache_dir / "text" / edgar.nodash(f["accession"])
                / f"{stem}__x{self.x.EXTRACTOR_VERSION}.json")

    def sectioned(self, f: dict, form: str, filename: str | None = None) -> dict | None:
        """``{chars_total, tables_dropped, sections: {key: {text, chars, status, data_gap}}, ...}``."""
        import json as _json
        from . import atomic, flags as _flags
        filename = filename or f.get("primary")
        if not filename:
            return None
        path = self._cache_path(f, filename)
        if path.exists():
            try:
                return _json.loads(path.read_text(encoding="utf-8"))
            except ValueError:
                pass
        doc = self.clean(f, filename)
        if doc is None:
            return None
        rec = {"extractor_version": self.x.EXTRACTOR_VERSION, "accession": f["accession"], "doc": filename,
               "chars_total": doc.chars, "tables_dropped": doc.tables_dropped,
               "sections": {k: {"text": s.text if s.status in ("ok", "pointer") else "", "chars": s.chars,
                                "status": s.status, "data_gap": s.data_gap}
                            for k, s in self.x.sections(doc, form).items()}}
        if form in ("10-K", "10-KT"):
            rec["going_concern"] = _flags.going_concern_in(doc.text)
        atomic.write_json_atomic(path, rec, indent=None)
        return rec

    def save(self, f: dict, rec: dict, filename: str | None = None) -> None:
        from . import atomic
        atomic.write_json_atomic(self._cache_path(f, filename or f.get("primary")), rec, indent=None)


def _period(f: dict) -> str:
    if not f.get("report"):
        return ""
    return ("fiscal year ended " if f["form"].startswith("10-K") else "quarter ended ") + f["report"]


def _json_cache(path, make):
    import json as _json
    from . import atomic
    if path.exists():
        try:
            return _json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            pass
    rec = make()
    if rec is not None:
        atomic.write_json_atomic(path, rec, indent=None)
    return rec


def build_full(ticker, as_of, mode="top25", *, client=None, published=None, facts_df=None,
               insider_cache=None, links=None, pack_cap=None, section_caps=None,
               previous_metrics=None) -> Built:
    """Select, fetch and section one company's filings, add the code-made sources, assemble (section 5)."""
    from . import edgar, extract, facts as facts_mod, flags as flags_mod, industry, insider, text_change
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}")
    client = client or edgar.Client()
    published = facts_mod.read_published() if published is None else published
    day = _as_date(as_of)
    row = next((r for r in published.get("table_data") or [] if r.get("Ticker") == ticker), {})
    company, sector = row.get("Company") or "", row.get("Sector") or ""
    gaps: list[str] = []
    sources: list[SourceIn] = []
    sizes: dict = {}
    statuses: dict = {}

    def add(src: SourceIn):
        if (src.text or "").strip():
            sources.append(src)
            sizes[src.kind] = sizes.get(src.kind, 0) + len(src.text.strip())

    fx = facts_mod.compute(ticker, day, facts_df, published=published)
    gaps += fx.data_gaps
    add(SourceIn("facts", fx.text, period=f"to {fx.period_end}" if fx.period_end else ""))

    cik = edgar.cik_for(ticker, client)
    sub = client.submissions(cik) if cik else None
    out = Built(pack=None, ticker=ticker, cik=cik, sector=sector, facts=fx)
    if not sub:
        gaps.append("code: SEC filing list not available for this company"
                    + (f" ({client.stopped_early})" if client.stopped_early else ""))
        sel = edgar.Selection()
    else:
        company = company or sub.get("name") or ""
        out.sic = str(sub.get("sic") or "")
        sel = edgar.select(edgar.filings(sub), as_of)
    out.selection, out.company = sel, company
    docs = _Docs(client, cik)

    def url(f, filename=None):
        return edgar.document_url(cik, f["accession"], filename or f.get("primary")) if f and cik else ""

    def take(f, form, keys):
        rec = docs.sectioned(f, form)
        if rec is None:
            gaps.append(f"code: the {form} filed {f['filed']} could not be fetched")
            for k in keys:
                statuses[f"{form} {k}"] = "not_fetched"
            return None
        for k in keys:
            s = rec["sections"].get(k) or {"status": "missing", "data_gap": None}
            statuses[f"{form} {k}"] = s["status"]
            if s.get("data_gap"):
                gaps.append(s["data_gap"])
        return rec

    def source(kind, f, text, **kw):
        return SourceIn(kind, text, form=f["form"], filed=f["filed"], period=_period(f),
                        accession=f["accession"], url=url(f), **kw)

    # --- the 10-K, with Item 1A split by what changed since the prior year's
    tenk_rec = prior_rec = None
    marks = None
    if sel.tenk:
        tenk_rec = take(sel.tenk, "10-K", _TENK_KEYS)
    if tenk_rec:
        sec = tenk_rec["sections"]
        item1a = sec.get("Item 1A", {}).get("text") or ""
        if item1a and sel.prior_tenk:
            cached = tenk_rec.get("item1a_marks")
            if cached is not None and tenk_rec.get("item1a_prior") == sel.prior_tenk["accession"]:
                marks = cached
            else:
                prior_rec = docs.sectioned(sel.prior_tenk, "10-K")
                prior_1a = ((prior_rec or {}).get("sections") or {}).get("Item 1A", {}).get("text") or ""
                if prior_1a:
                    marks = extract.item1a_marks(item1a, prior_1a)
                    tenk_rec["item1a_marks"], tenk_rec["item1a_prior"] = marks, sel.prior_tenk["accession"]
                    docs.save(sel.tenk, tenk_rec)
        if item1a:
            for s in item1a_sources(source("10-K Item 1A", sel.tenk, item1a), marks):
                add(s)
        for key, kind in (("Item 7", "10-K Item 7"), ("Item 9A", "10-K Item 9A"), ("Item 3", "10-K Item 3"),
                          ("Item 1", "10-K Item 1")):
            add(source(kind, sel.tenk, sec.get(key, {}).get("text") or ""))
    # --- the 10-Q
    tenq_rec = None
    if sel.tenq:
        tenq_rec = take(sel.tenq, "10-Q", _TENQ_KEYS)
    if tenq_rec:
        for key in _TENQ_KEYS:
            add(source(f"10-Q {key}", sel.tenq, tenq_rec["sections"].get(key, {}).get("text") or ""))
    gaps += [g for g in sel.data_gaps if g not in gaps]

    # --- registrants, from the scored filing's headers page
    scored = sel.tenq or sel.tenk
    if scored and cik:
        hdr = edgar.parse_headers(client.headers(cik, scored["accession"]))
        if len(hdr["ciks"]) >= 2:
            out.registrants = hdr["names"] if len(hdr["names"]) >= 2 else [str(c) for c in hdr["ciks"]]

    # --- the earnings release and management's prepared remarks
    if sel.release and cik:
        rel = sel.release
        hdr = edgar.parse_headers(client.headers(cik, rel["accession"]))
        ex = edgar.release_exhibit(hdr["documents"])
        if ex:
            rec = docs.sectioned(rel, extract.RELEASE_FORM, ex["filename"])
            body = ((rec or {}).get("sections") or {}).get("Release", {})
            statuses["Release"] = body.get("status", "not_fetched")
            if body.get("text"):
                out.has_release = True
                add(SourceIn("Release", body["text"], form="8-K", filed=rel["filed"], accession=rel["accession"],
                             url=url(rel, ex["filename"])))

            def find_remarks():
                got, g = edgar.prepared_remarks(
                    hdr["documents"], lambda name: getattr(docs.clean(rel, name), "text", None))
                return None if client.stopped else {"record": got, "gaps": g}
            pr = _json_cache(client.cache_dir / "prepared" / f"{edgar.nodash(rel['accession'])}__x{EXTRACTOR_VERSION}.json", find_remarks)
            pr = pr or {"record": None, "gaps": []}
            gaps += [g for g in pr["gaps"] if g not in gaps]
            if pr["record"]:
                r = pr["record"]
                out.prepared = {k: r[k] for k in ("exhibit", "description", "matched_on", "chars", "qa_cut_at")}
                add(SourceIn("Prepared remarks", r["text"], form="8-K", filed=rel["filed"],
                             accession=rel["accession"], url=url(rel, r["filename"]), exhibit=r["exhibit"]))
        else:
            statuses["Release"] = "no_exhibit"

    # --- what changed against a year earlier
    comparison = (sel.comparison_tenq if sel.tenq else sel.prior_tenk) if scored else None
    if scored and cik:
        scored_rec = tenq_rec if sel.tenq else tenk_rec
        within_year = bool(sel.tenk) and (day - _as_date(sel.tenk["filed"])).days <= 12 * _MONTH_DAYS

        def make_tc():
            if scored_rec is None:
                return None
            comp_rec = docs.sectioned(comparison, "10-Q" if sel.tenq else "10-K") if comparison else None
            if comparison and comp_rec is None:
                return None                      # not fetched tonight: try again, do not store a gap
            s_doc, c_doc = docs.clean(scored), (docs.clean(comparison) if comparison else None)

            def shape(f, rec, doc):
                return {"form": f["form"], "accession": f["accession"], "period": f.get("report", ""),
                        "text": doc.text if doc else "",
                        "sections": {k: v.get("text", "") for k, v in rec["sections"].items()}}
            pair = None
            if tenk_rec and sel.prior_tenk and within_year:
                p_rec = prior_rec or docs.sectioned(sel.prior_tenk, "10-K")
                if p_rec:
                    pair = ({"html": docs.raw(sel.tenk) or "", "filed": sel.tenk["filed"], "marks": marks,
                             "item1a": tenk_rec["sections"].get("Item 1A", {}).get("text", "")},
                            {"html": docs.raw(sel.prior_tenk) or "",
                             "item1a": p_rec["sections"].get("Item 1A", {}).get("text", "")})
            tc = text_change.record(shape(scored, scored_rec, s_doc),
                                    shape(comparison, comp_rec, c_doc) if comp_rec else None, pair)
            return tc.as_dict()
        tc_rec = _json_cache(client.cache_dir / "text_change" / f"{edgar.nodash(scored['accession'])}__x{EXTRACTOR_VERSION}.json", make_tc)
        if tc_rec:
            tc = text_change.TextChange(**tc_rec)
            out.text_change, out.text_change_line = tc, text_change.fact_line(tc)
            gaps += [g for g in tc.data_gaps if g not in gaps]
            add(SourceIn("text_change", out.text_change_line))
            if tc.added_titles and sel.tenk:
                add(source("10-K Item 1A added_headings", sel.tenk, text_change.added_headings_text(tc)))

    # --- flags: the few filings whose text a rule needs
    texts: dict = {}
    if cik:
        def read(f, with_release=False):
            name = f.get("primary") or ""
            parts = []
            if name.lower().endswith((".htm", ".html", ".txt")):
                parts.append(getattr(docs.clean(f), "text", "") or "")
            if with_release:
                ex = edgar.release_exhibit(edgar.parse_headers(client.headers(cik, f["accession"]))["documents"])
                if ex and ex["filename"].lower().endswith((".htm", ".html", ".txt")):
                    parts.append(getattr(docs.clean(f, ex["filename"]), "text", "") or "")
            return "\n\n".join(p for p in parts if p) or None

        def scan_text(f, with_release):
            path = client.cache_dir / "flag_text" / f"{edgar.nodash(f['accession'])}__x{EXTRACTOR_VERSION}.json"
            def make():
                text = read(f, with_release)
                return None if (text is None and client.stopped) else {"text": text}
            return (_json_cache(path, make) or {}).get("text")
        for f in sel.eightks:
            items = set(f.get("items") or [])
            age = (day - _as_date(f["filed"])).days
            routine = bool(items & {"7.01", "8.01"}) and age <= settings.REGULATOR_SCAN_DAYS
            if (items & {"5.02", "4.01"} and age <= 12 * _MONTH_DAYS) or routine:
                texts[f["accession"]] = scan_text(f, routine)
        for f in sel.nts + sel.uploads:
            texts[f["accession"]] = scan_text(f, False)
    nine_a = (tenk_rec or {}).get("sections", {}).get("Item 9A") if tenk_rec else None
    out.flags, out.flags_checked = flags_mod.compute(
        sel, day, texts, going_concern=(tenk_rec or {}).get("going_concern") if tenk_rec else None,
        item9a=nine_a, comparison=comparison,
        url_for=lambda f: edgar.index_url(cik, f["accession"]) if cik and f.get("accession") else "")

    if not sub:                                   # no filing list: nothing was checked, and the page says so
        out.flags_checked = {k: "not_checked" for k in out.flags_checked}

    # --- the insider line and the industry context (never in a filings-only pack)
    industry_lines: list = []
    if mode != "filings_only":
        out.insider = insider.line(ticker, day, insider_cache)
        if out.insider.data_gap:
            gaps.append(out.insider.data_gap)
        add(SourceIn("insider", out.insider.text))
        industry_lines, ind_gaps, out.industry = industry.context(ticker, links)
        gaps += ind_gaps

    # --- measures the earlier read's release or MD&A stressed that this one no longer names (4.6)
    if mode == "top25" and previous_metrics:
        from . import gates
        stressed = {i: {"text": s.text, "speaker": SPEAKER[s.kind]} for i, s in enumerate(sources)}
        out.metrics_dropped = gates.metrics_dropped(previous_metrics, stressed)
        sentence = gates.metrics_sentence(out.metrics_dropped)
        if sentence:
            at = next((i for i, s in enumerate(sources) if s.kind == "text_change"), None)
            if at is None:
                add(SourceIn("text_change", sentence))
            else:
                sources[at] = replace(sources[at], text=sources[at].text + "\n" + sentence)

    used = [f["accession"] for f in (sel.tenk, sel.tenq, sel.release) if f]
    out.material = material_accessions(used, sel.visible, day)
    out.vintage = vintage(out.material)
    pack = assemble(ticker, company, sector, day.isoformat(), sources, flags=flags_mod.pack_lines(out.flags),
                    registrants=out.registrants, industry_lines=industry_lines, pack_cap=pack_cap,
                    section_caps=section_caps)
    out.pack = replace(pack, data_gaps=gaps + pack.data_gaps)
    out.sizes, out.statuses, out.stopped_early = sizes, statuses, client.stopped_early
    return out


def build(ticker, as_of, mode="top25", **kw) -> Pack:
    """The evidence pack for one name as of a date (section 5)."""
    return build_full(ticker, as_of, mode, **kw).pack
