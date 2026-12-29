"""What changed in a filing against the same filing a year earlier (BUILD-SPEC.md 4.6). Code only.

A description, never a prediction: the page and the prompts say what changed and nothing about
what it means for returns.
"""

import difflib
import math
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from html.parser import HTMLParser

from . import settings

_BOLD_TAGS = {"b", "strong", "i", "em"}
_BOLD_STYLE = re.compile(r"font-weight\s*:\s*(bold|[6-9]00)", re.IGNORECASE)
_VOID = {"br", "hr", "img", "meta", "link", "input", "area", "base", "col", "embed", "source", "track", "wbr"}
_NO_CHANGE = re.compile(r"no material changes|have not been any material changes|no material change", re.IGNORECASE)
_GAP_MARK = "[[GAP]]"                                # extract.GAP, the line a dropped table leaves
HEADINGS_FALLBACK_GAP = "code: Item 1A headings not parsed; paragraph marks used"
MAX_ADDED_TITLES = 5
MAX_CHURN = 0.5


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z]+", (text or "").replace(_GAP_MARK, " ").lower())   # a dropped table is not a word


def similarity(a: str, b: str) -> dict:
    """Word-use similarity of two cleaned texts: cosine of term counts, and Jaccard of word sets."""
    ta, tb = _tokens(a), _tokens(b)
    ca, cb = Counter(ta), Counter(tb)
    dot = sum(n * cb.get(w, 0) for w, n in ca.items())
    na, nb = math.sqrt(sum(n * n for n in ca.values())), math.sqrt(sum(n * n for n in cb.values()))
    cos = dot / (na * nb) if na and nb else 0.0
    sa, sb = set(ca), set(cb)
    jac = len(sa & sb) / len(sa | sb) if (sa or sb) else 0.0
    return {"cos_tf": min(round(cos, 9), 1.0), "jaccard": jac, "words_a": len(ta), "words_b": len(tb)}


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").replace("\xa0", " ")).strip().lower()


class _Bold(HTMLParser):
    """Collects each outermost run of bold or italic text."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.stack: list[bool] = []
        self.depth = 0
        self.buf: list[str] = []
        self.runs: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag in _VOID:
            return
        bold = tag in _BOLD_TAGS or bool(_BOLD_STYLE.search(dict(attrs).get("style") or ""))
        self.stack.append(bold)
        self.depth += bold

    def handle_endtag(self, tag):
        if tag in _VOID or not self.stack:
            return
        if self.stack.pop():
            self.depth -= 1
            if self.depth == 0:
                run = re.sub(r"\s+", " ", "".join(self.buf).replace("\xa0", " ")).strip()
                self.buf = []
                if run:
                    self.runs.append(run)

    def handle_data(self, data):
        if self.depth:
            self.buf.append(data)


def rf_headings(html: str, item1a_text: str) -> list[str]:
    """Risk-factor headings: bold or italic runs of 20-400 characters found inside Item 1A's text."""
    p = _Bold()
    try:
        p.feed(html or "")
        p.close()
    except Exception:  # noqa: BLE001 - a filing the parser cannot finish yields the runs seen so far
        pass
    body = _norm(item1a_text)
    out, seen = [], set()
    for run in p.runs:
        key = _norm(run)
        if 20 <= len(run) <= 400 and key not in seen and key in body:
            seen.add(key)
            out.append(run)
    return out


def _best(title: str, others: list[str]) -> float:
    return max((difflib.SequenceMatcher(None, title.lower(), o.lower(), autojunk=False).ratio() for o in others),
               default=0.0)


def rf_diff(cur: list[str], prior: list[str], thresh: float | None = None, *, marks=None) -> dict:
    """Headings added and removed between two years' Item 1A.

    With fewer than five headings on either side the count of ``new`` paragraphs (4.4's marks)
    stands in for ``added`` and ``removed`` is unknown.
    """
    thresh = settings.TEXT_CHANGE_HEADING_RATIO if thresh is None else thresh
    if min(len(cur), len(prior)) < settings.TEXT_CHANGE_MIN_HEADINGS:
        added = sum(1 for m in (marks or []) if m.get("status") == "new") if marks is not None else None
        return {"added": added, "removed": None, "total": len(cur), "added_titles": [], "basis": "paragraphs",
                "data_gap": HEADINGS_FALLBACK_GAP}
    added_titles = [t for t in cur if _best(t, prior) < thresh]
    removed = [t for t in prior if _best(t, cur) < thresh]
    if len(added_titles) > MAX_CHURN * len(cur) or len(removed) > MAX_CHURN * len(prior):
        # More than half the headings "changed": the two years were typeset differently, and the
        # count would be of formatting. Measured 2026-12-29 (one of the top 30 read 75 added, 31 removed).
        added = sum(1 for m in (marks or []) if m.get("status") == "new") if marks is not None else None
        return {"added": added, "removed": None, "total": len(cur), "added_titles": [], "basis": "paragraphs",
                "data_gap": HEADINGS_FALLBACK_GAP}
    return {"added": len(added_titles), "removed": len(removed), "total": len(cur),
            "added_titles": added_titles, "basis": "headings", "data_gap": None}


def q_update(part2_item1a_text: str | None) -> bool | None:
    """Did this 10-Q update its risk factors? None when the section is empty."""
    text = (part2_item1a_text or "").strip()
    if not text:
        return None
    if len(text) < settings.Q_UPDATE_MAX_CHARS and _NO_CHANGE.search(text):
        return False
    return True


@dataclass
class TextChange:
    form: str = ""
    accession: str = ""
    comp_accession: str | None = None
    period: str = ""                    # the scored filing's report date
    cos_tf_doc: float | None = None
    cos_tf_1a: float | None = None
    cos_tf_mdna: float | None = None
    jaccard_doc: float | None = None
    rf_added: int | None = None
    rf_removed: int | None = None
    rf_total: int | None = None
    rf_basis: str | None = None         # "headings" | "paragraphs"
    rf_tenk_filed: str | None = None
    rf_10q_updated: bool | None = None
    ref_pctile_doc: int | None = None
    ref_period: str | None = None
    added_titles: list = field(default_factory=list)
    data_gaps: list = field(default_factory=list)

    def as_dict(self) -> dict:
        return asdict(self)


def _sec(d: dict | None, *keys) -> str:
    for k in keys:
        t = ((d or {}).get("sections") or {}).get(k)
        if t:
            return t
    return ""


def _percentile(value: float, ref_values) -> int | None:
    vals = sorted(ref_values or [])
    if not vals:
        return None
    below = sum(1 for v in vals if v < value)
    return max(1, min(99, round(100 * below / len(vals))))


def record(scored: dict, comparison: dict | None, tenk_pair=None, *, ref=None) -> TextChange:
    """The text-change record of one scored filing.

    ``scored`` and ``comparison`` are ``{form, accession, period, text, sections: {key: text}}``.
    ``tenk_pair`` is ``(current, prior)`` for the latest 10-K, each ``{html, item1a, filed}``, with
    ``marks`` on the current one; pass it only when that 10-K was filed within 12 months of as_of.
    ``ref`` is ``{"values": [...], "period": "Jul-Nov 2026"}`` once Test 1 has built it.
    """
    tc = TextChange(form=scored.get("form", ""), accession=scored.get("accession", ""),
                    period=scored.get("period", ""))
    if comparison and comparison.get("text") and scored.get("text"):
        tc.comp_accession = comparison.get("accession")
        s = similarity(scored["text"], comparison["text"])
        tc.cos_tf_doc, tc.jaccard_doc = round(s["cos_tf"], 4), round(s["jaccard"], 4)
        a, b = _sec(scored, "Item 1A", "Part II Item 1A"), _sec(comparison, "Item 1A", "Part II Item 1A")
        if a and b:
            tc.cos_tf_1a = round(similarity(a, b)["cos_tf"], 4)
        a, b = _sec(scored, "Item 7", "Part I Item 2"), _sec(comparison, "Item 7", "Part I Item 2")
        if a and b:
            tc.cos_tf_mdna = round(similarity(a, b)["cos_tf"], 4)
        if ref and tc.form.startswith("10-Q"):
            tc.ref_pctile_doc = _percentile(tc.cos_tf_doc, ref.get("values"))
            tc.ref_period = ref.get("period") if tc.ref_pctile_doc is not None else None
    else:
        tc.data_gaps.append("code: no comparison filing a year earlier")
    if tc.form.startswith("10-Q"):
        tc.rf_10q_updated = q_update(_sec(scored, "Part II Item 1A"))
    if tenk_pair:
        cur, prior = tenk_pair
        d = rf_diff(rf_headings(cur.get("html", ""), cur.get("item1a", "")),
                    rf_headings(prior.get("html", ""), prior.get("item1a", "")), marks=cur.get("marks"))
        tc.rf_added, tc.rf_removed, tc.rf_total = d["added"], d["removed"], d["total"]
        tc.rf_basis, tc.rf_tenk_filed = d["basis"], cur.get("filed")
        tc.added_titles = d["added_titles"][:MAX_ADDED_TITLES]
        if d["data_gap"]:
            tc.data_gaps.append(d["data_gap"])
    return tc


def _ordinal(n: int) -> str:
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def _count(n: int, noun: str) -> str:
    return f"{n} {noun}" + ("" if n == 1 else "s")


def fact_line(tc: TextChange) -> str:
    """The one line the pack carries. Parts with no value are left out; empty when nothing is known."""
    parts = []
    if tc.cos_tf_doc is not None:
        if tc.form.startswith("10-Q"):
            head = f"What changed, 10-Q for the quarter ended {tc.period} against the same quarter a year earlier"
        else:
            head = f"What changed, 10-K for the fiscal year ended {tc.period} against the prior year's 10-K"
        note = "a lower number means more change"
        if tc.ref_pctile_doc is not None and tc.ref_period:
            note += f"; {_ordinal(tc.ref_pctile_doc)} percentile of S&P 500 10-Qs filed {tc.ref_period}"
        parts.append(f"{head}: word-use similarity {tc.cos_tf_doc:.3f} ({note}).")
    if tc.rf_10q_updated is not None:
        parts.append(f"Risk factors updated in this 10-Q: {'yes' if tc.rf_10q_updated else 'no'}.")
    if tc.rf_added is not None and tc.rf_tenk_filed:
        if tc.rf_basis == "headings":
            parts.append(f"10-K filed {tc.rf_tenk_filed}: {_count(tc.rf_added, 'risk-factor heading')} added and "
                         f"{tc.rf_removed} removed against the prior 10-K.")
        else:
            parts.append(f"10-K filed {tc.rf_tenk_filed}: {_count(tc.rf_added, 'risk-factor paragraph')} new "
                         "against the prior 10-K.")
    return " ".join(parts)


def added_headings_text(tc: TextChange) -> str:
    """The added Item 1A headings, at most five, one per paragraph: the filing's own words."""
    return "\n\n".join(tc.added_titles[:MAX_ADDED_TITLES])
