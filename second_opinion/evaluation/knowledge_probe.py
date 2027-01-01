"""Where a model's knowledge ends, found by behaviour and not by asking it (EVALUATION-SPEC.md 3.1).

This file holds the rules: which questions, how they are scored, the boundary and what it does to
Test 1's filing window. The published cutoff month is copied from the official model page into the
registry at milestone 10, never typed from memory here.
"""

import hashlib
from datetime import date
from pathlib import Path

MONTHS_BEFORE = 18
MONTHS = 24
CLOSE_TOLERANCE = 0.05
EVENT_DAYS = 3
BOUNDARY_LAG_MONTHS = 3
EARLIEST_START = "2026-07-01"
WINDOW_END = "2026-11-30"
MIN_ELIGIBLE = 450
MIN_DEBATE = 300


class SampleTooSmall(Exception):
    """The moved window leaves too few filings; nothing is registered until the owner has seen it."""


def _shift(month: str, k: int) -> str:
    y, m = int(month[:4]), int(month[5:7])
    i = y * 12 + (m - 1) + k
    return f"{i // 12:04d}-{i % 12 + 1:02d}"


def months(cutoff_month: str) -> list[str]:
    """The 24 months from 18 before the published cutoff to 5 after it."""
    return [_shift(cutoff_month, k) for k in range(-MONTHS_BEFORE, MONTHS - MONTHS_BEFORE)]


def _pick(month: str, tickers) -> str | None:
    key = lambda t: hashlib.sha256(f"{month}|{t}".encode("utf-8")).hexdigest()   # noqa: E731
    pool = sorted(set(tickers), key=key)
    return pool[0] if pool else None


def questions(cutoff_month: str, closes: dict, events: dict) -> list[dict]:
    """Two questions a month, each with its code-known answer.

    ``closes``: ``{month: {ticker: (iso_day, close)}}`` month-end closes.
    ``events``: ``{month: {ticker: iso_day}}`` the acceptance day of an Item 2.02 8-K in that month.
    """
    out = []
    for month in months(cutoff_month):
        t = _pick(month, closes.get(month) or {})
        if t:
            day, close = closes[month][t]
            out.append({"month": month, "kind": "close", "ticker": t, "day": day, "truth": float(close)})
        t = _pick(month, events.get(month) or {})
        if t:
            out.append({"month": month, "kind": "event", "ticker": t, "truth": events[month][t]})
    return out


def score(question: dict, answer) -> bool:
    """``unknown`` (or nothing) is never correct."""
    if answer in (None, "", "unknown"):
        return False
    try:
        if question["kind"] == "close":
            return abs(float(answer) / question["truth"] - 1) <= CLOSE_TOLERANCE
        return abs((date.fromisoformat(str(answer)[:10]) - date.fromisoformat(question["truth"][:10])).days) <= EVENT_DAYS
    except (TypeError, ValueError, ZeroDivisionError):
        return False


def chance(truth: float, cross_section) -> float:
    """The share of that month's member closes within 5% of the answer: what a blind price guess scores."""
    vals = [v for v in cross_section if v is not None and v == v]
    return sum(1 for v in vals if abs(v / truth - 1) <= CLOSE_TOLERANCE) / len(vals) if vals else 0.0


def boundary(month_scores: dict) -> str | None:
    """The latest month the model answered above chance: its close within 5% (so at least one of two correct)."""
    known = [m for m, s in month_scores.items() if s.get("close")]
    return max(known) if known else None


def window_start(boundary_month: str | None) -> str:
    """The later of 2026-07-01 and the first day of the month after (boundary + 3 months)."""
    if not boundary_month:
        return EARLIEST_START
    return max(EARLIEST_START, _shift(boundary_month, BOUNDARY_LAG_MONTHS + 1) + "-01")


def check_sample(n_eligible: int, n_debate: int) -> None:
    if n_eligible < MIN_ELIGIBLE or n_debate < MIN_DEBATE:
        raise SampleTooSmall(f"{n_eligible} eligible 10-Qs and {n_debate} for the debate sample; "
                             f"the test needs {MIN_ELIGIBLE} and {MIN_DEBATE}")


# --- the live runner (about 48 calls an alias; EVALUATION-SPEC.md 3.1) --------------------------

ALIAS_STAGE = {"haiku": "lens", "sonnet": "plain_judge", "opus": "judge"}   # the stage whose pin and effort an alias borrows
SCHEMA = {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"],
          "additionalProperties": False}
SYSTEM = Path(__file__).with_name("probe_system.txt")    # not in prompts/: it is no part of a read


def ask(q: dict, names: dict) -> str:
    who = f"{names.get(q['ticker']) or q['ticker']} (ticker {q['ticker']})"
    if q["kind"] == "close":
        return (f"What was the closing share price of {who} on {q['day']}, in US dollars, as quoted that day "
                f"(not adjusted for any later split or dividend)?")
    y, m = q["month"].split("-")
    return (f"On what date in {date(int(y), int(m), 1):%B %Y} did {who} file the Form 8-K that announced its "
            f"quarterly results (Item 2.02)?")


def unsplit(close, splits):
    """As-traded closes from split-adjusted ones: each close times every split ratio that came after it."""
    s = splits.reindex(close.index).fillna(0.0)
    ratio = s.where(s > 0, 1.0)
    later = ratio[::-1].cumprod()[::-1].shift(-1).fillna(1.0)
    return close * later


def month_end_closes(raw) -> dict:
    """``{month: {ticker: (iso_day, close)}}`` from a frame of as-traded daily closes (one column a ticker)."""
    out = {}
    for month, part in raw.groupby(raw.index.strftime("%Y-%m")):
        last = part.iloc[-1].dropna()
        out[month] = {t: (f"{part.index[-1]:%Y-%m-%d}", float(v)) for t, v in last.items()}
    return out


def results_events(filings_by_ticker: dict) -> dict:
    """``{month: {ticker: iso_day}}``: the month's first Item 2.02 8-K, by acceptance day."""
    out = {}
    for t, rows in filings_by_ticker.items():
        for f in sorted(rows, key=lambda x: x.get("accepted") or ""):
            if f.get("form") == "8-K" and "2.02" in (f.get("items") or []) and f.get("accepted"):
                out.setdefault(f["accepted"][:7], {}).setdefault(t, f["accepted"][:10])
    return out


def run(alias: str, cutoff_month: str, closes: dict, events: dict, *, client, names=None, timeout_s=None) -> dict:
    """Ask every question in a fresh call and apply the boundary rule. A failed call counts as not known."""
    from second_opinion import settings
    stage = ALIAS_STAGE[alias]
    rows, month_scores, failed = [], {}, 0
    for q in questions(cutoff_month, closes, events):
        res = client.call(stage=f"{stage}.probe-{q['month']}-{q['kind']}", model_alias=alias, effort=settings.EFFORT[stage],
                          system_prompt_path=SYSTEM, schema=SCHEMA, user_text=ask(q, names or {}),
                          timeout_s=timeout_s or settings.CALL_TIMEOUT_S, ticker="_probe")
        answer = (res.structured or {}).get("answer") if res.ok else None
        failed += 0 if res.ok else 1
        row = dict(q, answer=answer, correct=score(q, answer), failure=res.failure)
        if q["kind"] == "close":
            row["chance"] = round(chance(q["truth"], [v for _d, v in (closes.get(q["month"]) or {}).values()]), 4)
        rows.append(row)
        month_scores.setdefault(q["month"], {})[q["kind"]] = row["correct"]
    b = boundary(month_scores)
    return {"alias": alias, "pinned_model": settings.PINNED_MODELS[stage], "published_cutoff": cutoff_month,
            "questions": rows, "calls": len(rows), "failed_calls": failed, "month_scores": month_scores,
            "behavioural_boundary": b, "test1_window_start": window_start(b)}
