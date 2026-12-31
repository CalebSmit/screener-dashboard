"""Filing flags (plan/second-opinion/BUILD-SPEC.md 10.1). Code only: fixed phrases, no model.

``compute`` reads the filing list and the cleaned text of the few filings a rule needs. A text
that could not be fetched never fires a flag; a hard flag that could not be checked says so.
"""

import re
from datetime import date, timedelta

from . import settings

MONTH_DAYS = 365.25 / 12
HARD = ("restatement", "late_filing", "going_concern", "material_weakness")
PAGE_ONLY = ("regulator_event", "timing_slip_schedule")       # never in the pack's <code_flags>

TEXT = {
    "restatement": "Non-reliance on earlier financial statements (8-K Item 4.02)",
    "late_filing": "Late-filing notice ({form})",
    "going_concern": "Going-concern doubt stated in the latest 10-K",
    "material_weakness": "Material weakness in internal control reported in the latest 10-K (Item 9A)",
    "auditor_change": "Change of auditor (8-K Item 4.01)",
    "officer_change": "Departure of a principal executive, financial or accounting officer (8-K Item 5.02)",
    "cyber_incident": "Material cybersecurity incident reported (8-K Item 1.05)",
    "listing_notice": "Exchange listing notice (8-K Item 3.01)",
}
NT_REASON_TEXT = {"accounting_or_audit": "; reason given: accounting or audit work",
                  "transaction": "; reason given: a transaction", "other": ""}

_GOING = re.compile(r"substantial doubt (about|as to|regarding) (the |its )?(company'?s? |our )?"
                    r"ability to continue as a going concern", re.I)
_GOING_NEG = re.compile(r"\b(no|not|did not|does not|without) ", re.I)
_WEAK = re.compile(r"material weakness(es)?", re.I)
_WEAK_NEG = re.compile(r"\b(no|not|did not identify|were no|was no|there are no|remediat(ed|ion of)) ", re.I)
# Sentences every Item 9A carries whether or not there is a weakness: the auditor's description of
# its own work, and the definition of the term. Measured 2026-12-29: without this, 6 of the top 30
# were flagged on the auditor's standard sentence alone.
_WEAK_BOILERPLATE = re.compile(
    r"risk that a material weakness exists|a material weakness is a (?:control )?deficiency|"
    r"material weakness(?:es)?,? as (?:that term is )?defined|definition of (?:a )?material weakness", re.I)
_ICFR = r"internal controls? over financial reporting (?:was|were|is|are) "
_ICFR_EFFECTIVE = re.compile(_ICFR + r"effective", re.I)
_ICFR_NOT_EFFECTIVE = re.compile(_ICFR + r"(?:not effective|ineffective)", re.I)
_DISAGREE = re.compile(r"disagreement|reportable event", re.I)
_DISAGREE_NEG = re.compile(r"\b(no|there were no|there have been no) ", re.I)
_OFFICER = re.compile(r"chief executive officer|chief financial officer|chief accounting officer|"
                      r"principal (executive|financial|accounting) officer", re.I)
_LEAVING = re.compile(r"resign|retire|depart|step(ped)? down|terminat|will leave|separat", re.I)
_SUCCESSOR = re.compile(r"successor|interim|appointed|named", re.I)
_NT_ACCOUNTING = re.compile(r"restat|accounting|audit|internal control|impairment|revenue recognition|valuation of",
                            re.I)
_NT_TRANSACTION = re.compile(r"acquisition|merger|divest|spin-off|transaction", re.I)
_TOPICS = (("revenue_recognition", re.compile(r"revenue recognition|ASC 606", re.I)),
           ("non_gaap", re.compile(r"non-GAAP", re.I)),
           ("segments", re.compile(r"segment", re.I)),
           ("impairment", re.compile(r"goodwill|impairment", re.I)),
           ("liquidity", re.compile(r"going concern|liquidity", re.I)))
READ_THIS_TOPICS = ("revenue_recognition", "non_gaap")
_SCAN_NEG = re.compile(r"\b(no|not|did not|has not|have not|without|never) ", re.I)

# keyword pattern -> the fixed class phrase shown (never the filing's own words)
_FDA = "an FDA warning letter or inspection finding"
_GOV = "a government investigation or enforcement matter"
_CMS = "a Medicare coverage decision"
_RATE = "a rate case or proposed rule"
_OPS = "an operational disruption"
REGULATOR_KEYWORDS = (
    (re.compile(r"\bwarning letters?\b", re.I), _FDA), (re.compile(r"\bForm 483\b", re.I), _FDA),
    (re.compile(r"\brecall(s|ed)?\b", re.I), "a product recall"),
    (re.compile(r"\bsubpoenas?\b", re.I), _GOV), (re.compile(r"\bcivil investigative demand", re.I), _GOV),
    (re.compile(r"\bDepartment of Justice\b", re.I), _GOV), (re.compile(r"\bFederal Trade Commission\b", re.I), _GOV),
    (re.compile(r"\bconsent decree", re.I), _GOV),
    (re.compile(r"\bcoverage determination", re.I), _CMS), (re.compile(r"\bCMS\b"), _CMS),
    (re.compile(r"\brate case", re.I), _RATE), (re.compile(r"\brate order", re.I), _RATE),
    (re.compile(r"\bNotice of Proposed\b", re.I), _RATE),
    # Singular only: "cybersecurity incidents or other disruptions" is a risk list, not an event
    # (2 of 3 hits on the top 30 were that sentence, 2026-12-30).
    (re.compile(r"\bcybersecurity incident(?!s)", re.I), "a cybersecurity incident"),
    (re.compile(r"\bclass action", re.I), "a class action"),
    (re.compile(r"\bstrike\b", re.I), _OPS), (re.compile(r"\boutage", re.I), _OPS),
    (re.compile(r"\bforce majeure\b", re.I), _OPS), (re.compile(r"\bexplosion", re.I), _OPS),
    (re.compile(r"\bfire at\b", re.I), _OPS),
)


def _d(v) -> date:
    return v if isinstance(v, date) else date.fromisoformat(str(v)[:10])


def _within(filed, as_of, months: float) -> bool:
    age = (_d(as_of) - _d(filed)).days
    return 0 <= age <= months * MONTH_DAYS


def _unnegated(pattern, text: str, neg, reach: int):
    """The first match of ``pattern`` not preceded within ``reach`` characters by a negation."""
    for m in pattern.finditer(text or ""):
        if not neg.search(text[max(0, m.start() - reach):m.start()]):
            return m
    return None


def nt_reason_class(text: str | None) -> str:
    if text and _NT_ACCOUNTING.search(text):
        return "accounting_or_audit"
    if text and _NT_TRANSACTION.search(text):
        return "transaction"
    return "other"


def comment_topics(text: str | None) -> list[str]:
    found = [name for name, pat in _TOPICS if pat.search(text or "")]
    return found or ["other"]


def topics_phrase(topics) -> str:
    words = [settings.COMMENT_TOPIC_WORDS[t] for t in topics]
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1]


def officer_departure(text: str | None) -> dict | None:
    """A named principal officer leaving, or None. ``read_this`` when abrupt or with no successor named."""
    text = text or ""
    for m in _OFFICER.finditer(text):
        if _LEAVING.search(text[max(0, m.start() - 300):m.end() + 300]):
            abrupt = bool(re.search(r"effective immediately", text, re.I))
            return {"read_this": abrupt or not _SUCCESSOR.search(text)}
    return None


def regulator_scan(text: str | None) -> list[str]:
    """Fixed class phrases for regulator and event keywords in a routine 8-K, each not negated."""
    out = []
    for pat, phrase in REGULATOR_KEYWORDS:
        if phrase not in out and _unnegated(pat, text or "", _SCAN_NEG, 40):
            out.append(phrase)
    return out


def _flag(code, level, f, text, *, read_this=False, detail=None, url="") -> dict:
    return {"code": code, "level": level, "form": f.get("form", ""), "filed": f.get("filed", ""),
            "accession": f.get("accession", ""), "url": url or f.get("url", ""), "text": text,
            "read_this": bool(read_this), "detail": detail}


def filing_lag(f: dict | None) -> int | None:
    if not f or not f.get("filed") or not f.get("report"):
        return None
    return (_d(f["filed"]) - _d(f["report"])).days


def timing_slip(latest: dict | None, year_earlier: dict | None) -> dict | None:
    """The latest periodic filing came at least 10 days later after period end than a year before."""
    now, then = filing_lag(latest), filing_lag(year_earlier)
    if now is None or then is None or now - then < settings.TIMING_SLIP_LAG_DAYS:
        return None
    n = now - then
    return _flag("timing_slip", "info", latest, f"{latest['form']} filed {n} days later after quarter end than a year ago.",
                 detail={"days": n, "lag": now, "lag_year_earlier": then})


def schedule_slip(next_date, est, period_end, prior_release: dict | None, prior_period_end) -> dict | None:
    """Page-only: the next results date falls at least 7 days later in its quarter than a year ago.

    ``period_end`` is the end of the quarter the next results will report; ``prior_release`` is the
    Item 2.02 8-K that reported the same quarter a year earlier and ``prior_period_end`` its
    quarter end. An estimated date never fires.
    """
    if est or not next_date or not period_end or not prior_release or not prior_period_end:
        return None
    now = (_d(next_date) - _d(period_end)).days
    then = (_d(prior_release["filed"]) - _d(prior_period_end)).days
    if now - then < settings.TIMING_SLIP_SCHEDULE_DAYS:
        return None
    n = now - then
    return _flag("timing_slip_schedule", "info", {"form": "", "filed": str(next_date)[:10]},
                 f"Results scheduled {n} days later in the quarter than a year ago.", detail={"days": n})


def going_concern_in(tenk_text: str | None) -> bool:
    return bool(_unnegated(_GOING, tenk_text or "", _GOING_NEG, 60))


def compute(sel, as_of, texts: dict, *, tenk_text: str | None = None, going_concern: bool | None = None,
            item9a: dict | None = None, comparison=None, url_for=None) -> tuple[list[dict], dict]:
    """Every flag for one company, newest first within a code, and what was checked.

    ``sel`` is ``edgar.Selection``. ``texts`` maps an accession to the cleaned text of its primary
    document (plus its EX-99.1 for the 7.01/8.01 scan). ``item9a`` is ``{"text", "status"}`` of the
    latest 10-K's Item 9A. ``comparison`` is the periodic filing a year before the latest one.
    ``going_concern`` is the stored answer for the latest 10-K when its full text is not at hand.
    """
    url_for = url_for or (lambda f: "")
    flags: list[dict] = []
    checked = {"restatement": "checked", "late_filing": "checked",
               "going_concern": "not_checked", "material_weakness": "not_checked"}

    def add(code, level, f, text, **kw):
        flags.append(_flag(code, level, f, text, url=url_for(f), **kw))

    for f in sel.eightks:
        items = f.get("items") or []
        body = texts.get(f["accession"])
        if "4.02" in items and _within(f["filed"], as_of, 24):
            add("restatement", "hard", f, TEXT["restatement"], read_this=True)
        if not _within(f["filed"], as_of, 12):
            continue
        if "4.01" in items:
            add("auditor_change", "info", f, TEXT["auditor_change"],
                read_this=bool(_unnegated(_DISAGREE, body or "", _DISAGREE_NEG, 40)))
        if "5.02" in items and body:
            got = officer_departure(body)
            if got:
                add("officer_change", "info", f, TEXT["officer_change"], read_this=got["read_this"])
        if "1.05" in items:
            add("cyber_incident", "info", f, TEXT["cyber_incident"])
        if "3.01" in items:
            add("listing_notice", "info", f, TEXT["listing_notice"])
        if (("7.01" in items or "8.01" in items) and body
                and _within(f["filed"], as_of, settings.REGULATOR_SCAN_DAYS / MONTH_DAYS)):
            for phrase in regulator_scan(body):
                add("regulator_event", "info", f, f"Company 8-K reports {phrase}", detail={"class": phrase})
    for f in sel.nts:
        reason = nt_reason_class(texts.get(f["accession"]))
        add("late_filing", "hard", f, TEXT["late_filing"].format(form=f["form"]) + NT_REASON_TEXT[reason],
            read_this=reason == "accounting_or_audit", detail={"reason_class": reason})
    for f in sel.uploads:
        topics = comment_topics(texts.get(f["accession"])) if texts.get(f["accession"]) else ["other"]
        add("sec_comment_letters", "info", f,
            f"SEC staff comment letter on {topics_phrase(topics)}, released {f['filed']}",
            read_this=any(t in READ_THIS_TOPICS for t in topics), detail={"topics": topics})
    if tenk_text:
        going_concern = going_concern_in(tenk_text)
    if sel.tenk is not None and going_concern is not None:
        checked["going_concern"] = "checked"
        if going_concern:
            add("going_concern", "hard", sel.tenk, TEXT["going_concern"], read_this=True)
    if sel.tenk is not None and item9a and item9a.get("status") == "ok" and item9a.get("text"):
        checked["material_weakness"] = "checked"
        body = _WEAK_BOILERPLATE.sub(" ", item9a["text"])
        # Management's own conclusion decides a remediated one: "was effective" with no "not effective"
        # means the weakness described is last year's (measured 2026-12-29 on one of the top 30).
        concluded_effective = bool(_ICFR_EFFECTIVE.search(body)) and not _ICFR_NOT_EFFECTIVE.search(body)
        if not concluded_effective and _unnegated(_WEAK, body, _WEAK_NEG, 80):
            add("material_weakness", "hard", sel.tenk, TEXT["material_weakness"], read_this=True)
    slip = timing_slip(sel.tenq or sel.tenk, comparison)
    if slip:
        slip["url"] = url_for(sel.tenq or sel.tenk)
        flags.append(slip)
    flags.sort(key=lambda x: (HARD.index(x["code"]) if x["code"] in HARD else len(HARD), x["code"]))
    return flags, checked


def pack_lines(flags: list[dict]) -> list[str]:
    """The fixed phrases that go into the pack's ``<code_flags>``: everything but the page-only flags."""
    out = []
    for f in flags:
        if f["code"] in PAGE_ONLY:
            continue
        text = f["text"].rstrip(".")
        if f["code"] not in ("sec_comment_letters", "timing_slip") and f.get("filed"):
            text += f", filed {f['filed']}"
        out.append(text + ".")
    return out
