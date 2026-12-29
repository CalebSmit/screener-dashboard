"""From judge runs to Q, places and the second order (BUILD-SPEC.md section 9). Pure.

A dimension is a tuple ``(status, combined, weight)``. Nothing here reads a file, the clock or a
model; the same functions feed the log, the payload and the page.
"""

import math
from collections import Counter

from . import settings
from .models import DIMENSIONS as DIMS

WEIGHTS = settings.WEIGHTS
USABLE = ("agreed", "one_apart", "settled_by_third")
CANNOT = ("cannot_assess", None, None)
SPLIT = ("split", None, None)


def run_score(run: dict, dim: str, points_by_label: dict) -> int | None:
    """One run's score for one dimension; None is cannot_assess. A score needs a deciding point
    that exists in this run and was checked "yes"."""
    d = run[dim]
    if d["score"] == "cannot_assess":
        return None
    p = points_by_label.get(d["deciding_point"])
    if p is None or p.get("support") != "yes":
        return None
    return int(d["score"])


def combine_dim(s1, s2):
    if s1 is None and s2 is None:
        return CANNOT
    if s1 is None or s2 is None:
        return SPLIT                                   # one run could not assess
    if s1 == s2:
        return ("agreed", float(s1), 1.0)
    if abs(s1 - s2) == 1:
        return ("one_apart", (s1 + s2) / 2, 0.5)
    return SPLIT                                       # two or more apart


def q_and_a(dims: dict):
    """``(Q, a, usable count)``; Q and a are None under ``MIN_USABLE_DIMS`` usable dimensions."""
    usable = [d for d in DIMS if dims[d][0] in USABLE]
    if len(usable) < settings.MIN_USABLE_DIMS:
        return None, None, len(usable)
    w = sum(WEIGHTS[d] for d in usable)
    q = sum(WEIGHTS[d] * dims[d][1] for d in usable) / w
    a = sum(WEIGHTS[d] * dims[d][2] for d in usable) / w
    return q, a, len(usable)


def places(q, a) -> int:
    if q is None:
        return 0
    x = round(settings.PLACES_SCALE * q * a, 9)                    # rounding guards float noise
    p = int(math.copysign(math.floor(abs(x) + 0.5), x))            # half away from zero
    return max(-settings.PLACES_CAP, min(settings.PLACES_CAP, p))


def pivotal(dims: dict, d: str, s1, s2) -> bool:
    """Would places differ if the two runs had agreed on either of their scores for ``d``?"""
    now = places(*q_and_a(dims)[:2])
    for s in (s1, s2):
        alt = dict(dims)
        alt[d] = CANNOT if s is None else ("agreed", float(s), 1.0)
        if places(*q_and_a(alt)[:2]) != now:
            return True
    return False


def needs_third(dims: dict, runs: dict) -> list[str]:
    """The dimensions a third run would settle. ``runs[1][d]`` and ``runs[2][d]`` are run scores."""
    return [d for d in DIMS if dims[d][0] in ("split", "one_apart")
            and not (runs[1][d] is None and runs[2][d] is None)
            and pivotal(dims, d, runs[1][d], runs[2][d])]


def combine_three(s1, s2, s3):
    scored = [s for s in (s1, s2, s3) if s is not None]
    if len(scored) == 3:
        m = sorted(scored)[1]
        n = scored.count(m)
        if n >= 2:
            return ("settled_by_third", float(m), n / 3)
        return SPLIT                                   # all three differ
    if len(scored) == 2 and scored[0] == scored[1]:
        return ("settled_by_third", float(scored[0]), 2 / 3)
    return SPLIT


def combine_two_plus_third(run_scores: dict) -> tuple[dict, list[str]]:
    """Option B. ``run_scores``: ``{1: {dim: score}, 2: {...}}`` and, after it ran, ``3``.
    Returns the dimensions and the list a third run settles (or would settle)."""
    dims = {d: combine_dim(run_scores[1][d], run_scores[2][d]) for d in DIMS}
    third = needs_third(dims, run_scores)
    if 3 in run_scores:
        for d in third:
            dims[d] = combine_three(run_scores[1][d], run_scores[2][d], run_scores[3][d])
    return dims, third


def combine_four(scores) -> tuple:
    """Option A, one dimension: four runs, two in each case order."""
    scored = sorted(s for s in scores if s is not None)
    if not scored:
        return CANNOT
    if len(scored) < 3:
        return SPLIT
    n = len(scored)
    median = scored[n // 2] if n % 2 else (scored[n // 2 - 1] + scored[n // 2]) / 2
    spread = scored[-1] - scored[0]
    if spread > 1:
        return SPLIT
    weight = max(0.5, Counter(scored).most_common(1)[0][1] / n)
    return ("agreed" if spread == 0 else "one_apart", float(median), weight)


def single_run(scores: dict) -> dict:
    """One run (the plain judge, the prior read): each scored dimension is agreed, weight 1."""
    return {d: CANNOT if scores[d] is None else ("agreed", float(scores[d]), 1.0) for d in DIMS}


# --- the order (9.3) and the words for a move (9.4) ---------------------------------------------

def repair_cap(order: list, cap: int) -> list:
    """``order``: ``(ticker, rank, places)`` rows, ranks 1..N. Guarantees ``|rank - position| <= cap``."""
    left = list(order)
    out = []
    for i in range(1, len(order) + 1):
        eligible = [r for r in left if r[1] - cap <= i]
        due = [r for r in eligible if r[1] + cap == i]
        pick = due[0] if due else eligible[0]
        out.append(pick)
        left.remove(pick)
    return out


def second_order(rows: list) -> list:
    """``rows``: ``(ticker, composite rank, places)`` for the published top 25."""
    order = sorted(rows, key=lambda r: (r[1] - r[2], -r[2], r[1]))
    return repair_cap(order, settings.PLACES_CAP)


def moves(rows: list) -> dict:
    """``{ticker: (position, move)}``; move is composite rank minus position."""
    return {r[0]: (i, r[1] - i) for i, r in enumerate(second_order(rows), 1)}


def move_words(state: str, hard_flag: bool, places_: int, move: int) -> str:
    if state != "read":
        return "Not read tonight" if state == "failed" else "Not read yet"
    if hard_flag:
        return "Flagged in filings"
    if places_ == 0 or move == 0:
        return "About the same place"
    n = abs(move)
    return f"{n} place{'' if n == 1 else 's'} {'higher' if move > 0 else 'lower'}"


def effective_places(places_: int, *, state="read", hard_flag=False, stale=False) -> int:
    """Places are forced to 0 for a flagged, unread or stale name, and for all when paused."""
    if state != "read" or hard_flag or stale or settings.REORDER_HIDDEN:
        return 0
    return places_
