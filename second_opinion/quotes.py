"""The quote check (plan/second-opinion/BUILD-SPEC.md 8.1).

A quote passes only when it is found, strictly, inside the one source it cites, without crossing
a ``[[GAP]]``. What is stored and shown is the source's own span, located through an index map,
so the page shows the filing's characters and not the model's retyping of them.
"""

import html
import re
import unicodedata
from dataclasses import dataclass

GAP = "[[GAP]]"
MIN_CHARS, MAX_CHARS = 20, 300
TRANS = {"\u2018": "'", "\u2019": "'", "\u201a": "'", "\u201b": "'", "\u2032": "'",
         "\u201c": '"', "\u201d": '"', "\u201e": '"', "\u2033": '"',
         "\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-", "\u2014": "-", "\u2212": "-",
         "\u00a0": " ", "\u2009": " ", "\u202f": " ", "\u200b": ""}
_TABLE = str.maketrans(TRANS)
_ENTITY = re.compile(r"&(#[0-9]+|#[xX][0-9a-fA-F]+|[A-Za-z][A-Za-z0-9]*);?")

REASONS = ("strict", "ellipsis", "gap_marker", "too_short", "too_long", "xbrl_rendering",
           "loose_only", "not_found")


@dataclass(frozen=True)
class Verdict:
    ok: bool
    reason: str
    span: str | None = None


def norm_mapped(s) -> tuple[str, list[tuple[int, int]]]:
    """``norm_strict(s)``, plus for every output character the ``[start, end)`` of ``s`` it came from."""
    chars: list[str] = []
    spans: list[tuple[int, int]] = []
    i, n = 0, len(s)
    while i < n:
        piece, span = s[i], (i, i + 1)
        if s[i] == "&":
            m = _ENTITY.match(s, i)
            if m and html.unescape(m.group(0)) != m.group(0):
                piece, span = html.unescape(m.group(0)), (i, m.end())
        i = span[1]
        for raw in piece:
            for ch in unicodedata.normalize("NFKC", raw).translate(_TABLE):
                if ch.isspace():
                    if chars and chars[-1] == " ":
                        spans[-1] = (spans[-1][0], span[1])     # widen the kept space
                        continue
                    ch = " "
                chars.append(ch)
                spans.append(span)
    start, end = 0, len(chars)
    while start < end and chars[start] == " ":
        start += 1
    while end > start and chars[end - 1] == " ":
        end -= 1
    return "".join(chars[start:end]), spans[start:end]


def norm_strict(s):
    return norm_mapped(s)[0]


def norm_quote_strict(q):
    q = norm_strict(q).strip(' "\'')
    if q.endswith((".", ";", ",")):
        q = q[:-1]                                # an added final punctuation mark is tolerated
    if q[:1].isalpha():
        q = q[0].lower() + q[1:]                  # first-letter case is tolerated
    return q


def norm_loose(s):                                # logged only, never a pass
    s = norm_strict(s).lower()
    s = re.sub(r"\(\d{1,2}\)|[*\u2020\u2021]+", "", s)       # footnote marks
    s = re.sub(r"(\d)\s+(st|nd|rd|th)\b", r"\1\2", s)         # "75 th"
    s = s.replace("--", "-").replace(" percent", "%")
    return re.sub(r"\s+", " ", s).strip()


XBRL_JUNK = re.compile(r"\b(us-gaap|dei|srt|ifrs-full|[a-z]{2,6}):[A-Z][A-Za-z]{3,}"
                       r"|[a-z][A-Z][a-z]+Member\b|[a-z.]Member\b|\bcontext\s*:|\bxbrli?\b", re.X)


def strict_search(q, seg):
    """The original text of ``seg`` where ``q`` matches strictly, or None."""
    s, spans = norm_mapped(seg)
    if not q:
        return None
    pat = re.compile("(?i:" + re.escape(q[0]) + ")" + re.escape(q[1:]))   # first character only
    m = pat.search(s)
    if not m:
        return None
    return seg[spans[m.start()][0]: spans[m.end() - 1][1]]


def verify(quote, source_text) -> Verdict:
    """Check ``quote`` against the exact text of the ONE cited source in the pack."""
    if "..." in quote or "\u2026" in quote:
        return Verdict(False, "ellipsis")
    if GAP in quote or "[[" in quote:
        return Verdict(False, "gap_marker")
    q = norm_quote_strict(quote)
    if len(q) < MIN_CHARS:
        return Verdict(False, "too_short")
    if len(q) > MAX_CHARS:
        return Verdict(False, "too_long")
    if XBRL_JUNK.search(quote):
        return Verdict(False, "xbrl_rendering")
    segments = source_text.split(GAP)             # a quote may not cross a gap
    for seg in segments:
        span = strict_search(q, seg)
        if span is not None:
            return Verdict(True, "strict", span=span)
    lq = norm_loose(quote).strip(' "\'.;,')
    loose = bool(lq) and any(lq in norm_loose(seg) for seg in segments)
    return Verdict(False, "loose_only" if loose else "not_found")
