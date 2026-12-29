"""The number check for claims and falsifiers (plan/second-opinion/BUILD-SPEC.md 8.2).

Every number a claim states must appear in the source it cites or in the pack's computed facts,
in the same unit class, within 0.5%.
"""

import re
from dataclasses import dataclass, field

_NUM = re.compile(
    r"(?<![\w.])(?P<dollar>[$])?(?P<num>\d[\d,]*(?:\.\d+)?)\s*"
    r"(?P<unit>%|percent|per cent|million|billion|thousand|bps|basis points)?"
    r"(?P<cur>\s*(?:USD|dollars)\b)?",
    re.IGNORECASE,
)
_SCALE = {"million": 1e6, "billion": 1e9, "thousand": 1e3}
_FORM_NAME = re.compile(r"(?:10|8|20|40|6)-[KQF]\b")     # 10-K, 10-Q, 8-K, 20-F, 40-F, 6-K
TOLERANCE = 0.005
RETRY_HINT = "State only numbers that appear in your quote or in the computed facts."


@dataclass(frozen=True)
class Num:
    value: float
    unit: str           # pct | bps | usd | count
    scaled: bool        # written with million, billion or thousand
    text: str


@dataclass(frozen=True)
class NumberResult:
    ok: bool
    unmatched: list = field(default_factory=list)


def _ignored(digits: str, has_unit: bool) -> bool:
    """Years, small integers and nothing else: tokens that are labels, not claims."""
    if has_unit or not digits.isdigit():
        return False
    n = int(digits)
    if len(digits) == 4 and 1990 <= n <= 2100:
        return True
    return 1 <= n <= 9


def numbers_in(text, *, keep_ignored: bool = False) -> list[Num]:
    """Number tokens in ``text``. Years 1990-2100 and bare integers 1-9 are left out by default."""
    out = []
    for m in _NUM.finditer(text or ""):
        digits = m.group("num").rstrip(",")
        unit_word = (m.group("unit") or "").lower()
        money = bool(m.group("dollar") or m.group("cur"))
        if not keep_ignored and _FORM_NAME.match(text, m.start("num")):
            continue                              # "the next 10-Q": a form's name, not a figure
        if not keep_ignored and _ignored(digits, bool(unit_word) or money):
            continue
        value = float(digits.replace(",", ""))
        scaled = unit_word in _SCALE
        if scaled:
            value *= _SCALE[unit_word]
        if unit_word in ("%", "percent", "per cent"):
            unit = "pct"
        elif unit_word in ("bps", "basis points"):
            unit = "bps"
        elif money:
            unit = "usd"
        else:
            unit = "count"
        out.append(Num(value=value, unit=unit, scaled=scaled, text=m.group(0).strip()))
    return out


def same_class(a: Num, b: Num) -> bool:
    """The same unit, or money written as a scaled number with no currency beside it."""
    if a.unit == b.unit:
        return True
    return ((a.unit == "usd" and b.unit == "count" and b.scaled)
            or (b.unit == "usd" and a.unit == "count" and a.scaled))


def matches(a: Num, b: Num) -> bool:
    return same_class(a, b) and abs(a.value - b.value) <= TOLERANCE * max(abs(a.value), abs(b.value))


def check(text, cited_text, facts_text="") -> NumberResult:
    """Pass when every number in ``text`` is in the cited source or in the computed facts."""
    pool = numbers_in(cited_text, keep_ignored=True) + numbers_in(facts_text, keep_ignored=True)
    unmatched = [n.text for n in numbers_in(text) if not any(matches(n, p) for p in pool)]
    return NumberResult(ok=not unmatched, unmatched=unmatched)
