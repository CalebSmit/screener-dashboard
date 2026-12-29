"""Filing HTML to clean text, and clean text to sections (BUILD-SPEC.md 4.3 and 4.4).

Code only. No network, no model, no clock. The text this module produces is what the evidence
pack carries and what the quote check verifies against, so any change to the rules below must
bump ``EXTRACTOR_VERSION`` (the text cache key and the vintage both include it).
"""

import difflib
import re
from dataclasses import dataclass
from html.parser import HTMLParser

EXTRACTOR_VERSION = "1"
GAP = "[[GAP]]"

_DROP = {"script", "style", "head", "ix:header", "ix:hidden"}
_VOID = {"br", "hr", "img", "meta", "link", "input", "area", "base", "col", "embed", "source",
         "track", "wbr", "param"}
_BLOCK = {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "section", "article",
          "ul", "ol", "dt", "dd"}
_DISPLAY_NONE = re.compile(r"display\s*:\s*none", re.IGNORECASE)
_FURNITURE = re.compile(r"^\s*(?:\d{1,3}|Table of Contents|Page \d+(?: of \d+)?)\s*$", re.IGNORECASE)


@dataclass(frozen=True)
class Document:
    text: str
    tables_dropped: int
    chars: int


class _Cleaner(HTMLParser):
    """Collects prose. While ``_skip`` is non-empty the parser is inside a dropped element."""

    def __init__(self):
        super().__init__(convert_charrefs=True)      # entities arrive already unescaped
        self.out: list[str] = []
        self.tables_dropped = 0
        self._skip: list[str] = []

    def handle_starttag(self, tag, attrs):
        if self._skip:
            if tag not in _VOID:
                self._skip.append(tag)
            return
        if tag == "table":
            self.tables_dropped += 1
            self.out.append(f"\n\n{GAP}\n\n")
            self._skip.append(tag)
            return
        style = next((v for k, v in attrs if k == "style" and v), "")
        if tag in _DROP or _DISPLAY_NONE.search(style):
            if tag not in _VOID:
                self._skip.append(tag)
            return
        if tag in _BLOCK:
            self.out.append("\n")

    def handle_endtag(self, tag):
        if self._skip:
            if tag in self._skip:                    # close through any unclosed children
                while self._skip.pop() != tag:
                    pass
            return
        if tag in _BLOCK:
            self.out.append("\n")

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)
        if tag not in _VOID:
            self.handle_endtag(tag)

    def handle_data(self, data):
        if not self._skip:
            # A line break inside running HTML text is only white space; block tags make the lines.
            self.out.append(re.sub(r"\s+", " ", data.replace("\xa0", " ")))


def html_to_text(html: str) -> Document:
    """Clean prose from a filing's HTML. Tables become one ``[[GAP]]`` line each."""
    parser = _Cleaner()
    parser.feed(html or "")
    parser.close()
    text = "".join(parser.out).replace("\xa0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    lines = [ln.strip() for ln in text.split("\n")]
    lines = [ln for ln in lines if not _FURNITURE.match(ln)]     # no gap: the sentence continues
    text = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
    return Document(text=text, tables_dropped=parser.tables_dropped, chars=len(text))


# ----------------------------------------------------------------------------------------------
# Sections
# ----------------------------------------------------------------------------------------------

_SEP = r"\.?\s*[-:\u2013\u2014]?\s*"
_MDA = _SEP + r"management[\u2019']?s\s+discussion"

# form -> [(key, start pattern without the line anchor, end items, floor in characters)]
SECTION_SPECS = {
    "10-K": [
        ("Item 1", r"item\s*1" + _SEP + r"business", ("1a", "1b", "2"), 2000),
        ("Item 1A", r"item\s*1a" + _SEP + r"risk\s+factors", ("1b", "1c", "2"), 2000),
        ("Item 3", r"item\s*3" + _SEP + r"legal\s+proceedings", ("4",), 300),
        ("Item 7", r"item\s*7" + _MDA, ("7a", "8"), 2000),
        ("Item 9A", r"item\s*9a" + _SEP + r"controls\s+and\s+procedures", ("9b", "9c", "10"), 300),
    ],
    "10-Q": [
        ("Part I Item 2", r"item\s*2" + _MDA, ("3", "4"), 2000),
        ("Part II Item 1", r"item\s*1" + _SEP + r"legal\s+proceedings", ("1a", "2"), 300),
        ("Part II Item 1A", r"item\s*1a" + _SEP + r"risk\s+factors", ("2", "3", "4", "5", "6"), 300),
    ],
}
SECTION_SPECS["10-KT"] = SECTION_SPECS["10-K"]
RELEASE_FORM = "8-K EX-99.1"
RELEASE_FLOOR = 2000
FORMS = ("10-K", "10-KT", "10-Q", RELEASE_FORM)

_ANCHOR = r"(?im)^[ \t]*"
_INCORPORATED = re.compile(r"incorporated\s+(herein\s+)?by\s+reference", re.IGNORECASE)
_REFERS_TO_10K = re.compile(r"annual\s+report\s+on\s+form\s+10-k", re.IGNORECASE)


@dataclass(frozen=True)
class Section:
    key: str
    text: str
    chars: int
    status: str            # ok | missing | pointer | mdna_not_in_primary_doc
    data_gap: str | None
    candidates: int        # heading matches seen (table of contents plus body)


def _family(form: str) -> str:
    return "10-K" if form in ("10-K", "10-KT") else form


def _slice(text: str, start_pat: str, ends) -> tuple[str, int]:
    """The longest slice from a heading match to the nearest following end heading."""
    start = re.compile(_ANCHOR + start_pat)
    end = re.compile(_ANCHOR + "(?:" + "|".join(rf"item\s*{n}\b" for n in ends) + ")")
    best, count = "", 0
    for m in start.finditer(text):
        count += 1
        e = end.search(text, m.end())
        piece = text[m.start(): e.start() if e else len(text)].strip()
        if len(piece) > len(best):
            best = piece
    return best, count


def sections(doc: Document, form: str) -> dict[str, Section]:
    """Every wanted section of ``doc`` for ``form``, each with its status (4.4's guards, in order)."""
    if form == RELEASE_FORM:
        text = doc.text
        if len(text) < RELEASE_FLOOR:
            gap = "code: 8-K EX-99.1 Release not found in the primary document"
            return {"Release": Section("Release", text, len(text), "missing", gap, 1 if text else 0)}
        return {"Release": Section("Release", text, len(text), "ok", None, 1)}
    if form not in SECTION_SPECS:
        raise ValueError(f"unknown form {form!r}; expected one of {FORMS}")
    family = _family(form)
    out: dict[str, Section] = {}
    for key, start_pat, ends, floor in SECTION_SPECS[form]:
        text, count = _slice(doc.text, start_pat, ends)
        n = len(text)
        status, gap = "ok", None
        if (family == "10-K" and key == "Item 7" and 0 < n < 5000
                and _INCORPORATED.search(text[:1500])):
            status = "mdna_not_in_primary_doc"
            gap = "code: 10-K Item 7 (MD&A) is incorporated by reference; not in the primary document"
        elif n < floor:
            status = "missing"
            gap = f"code: {family} {key} not found in the primary document"
        elif (family == "10-Q" and key == "Part II Item 1A" and 300 <= n < 2000
              and _REFERS_TO_10K.search(text)):
            status = "pointer"
        out[key] = Section(key, text, n, status, gap, count)
    return out


_COVER = [
    ("10-KT", re.compile(r"\bform\s+10-KT\b", re.IGNORECASE)),
    ("10-K", re.compile(r"\bform\s+10-K\b", re.IGNORECASE)),
    ("10-Q", re.compile(r"\bform\s+10-Q\b", re.IGNORECASE)),
    (RELEASE_FORM, re.compile(r"\bEX-99\.1\b|\bpress\s+release\b", re.IGNORECASE)),
]


def detect_form(text: str) -> str | None:
    """The form named first on the document's cover (its first 4,000 characters), or None."""
    head = (text or "")[:4000]
    found = [(m.start(), form) for form, pat in _COVER if (m := pat.search(head))]
    return min(found)[1] if found else None


# ----------------------------------------------------------------------------------------------
# Paragraphs and Item 1A change marking
# ----------------------------------------------------------------------------------------------

NEW_BELOW = 0.60
SAME_FROM = 0.90
LENGTH_WINDOW = 0.40


def paragraphs(text: str) -> list[str]:
    """Blank-line blocks, stripped; empty pieces and bare gap lines dropped."""
    pieces = (p.strip() for p in re.split(r"\n\s*\n", text or ""))
    return [p for p in pieces if p and p != GAP]


def item1a_marks(current_text: str, prior_text: str) -> list[dict]:
    """One mark per current Item 1A paragraph: new, changed or same against the prior 10-K."""
    prior = paragraphs(prior_text)
    marks = []
    for i, cur in enumerate(paragraphs(current_text)):
        best = None
        for old in prior:
            if abs(len(old) - len(cur)) > LENGTH_WINDOW * len(cur):
                continue
            # autojunk=False is required: with the default an edited paragraph reads as new.
            r = difflib.SequenceMatcher(None, cur, old, autojunk=False).ratio()
            if best is None or r > best:
                best = r
        if best is None or best < NEW_BELOW:
            status = "new"
        elif best < SAME_FROM:
            status = "changed"
        else:
            status = "same"
        marks.append({"index": i, "status": status, "ratio": round(best or 0.0, 4), "chars": len(cur)})
    return marks
