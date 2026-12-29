"""Structured falsifiers (BUILD-SPEC.md 10.6): the gates a falsifier passes at stage F4, and the
append-only file a kept one is stored in. Code only. Resolution at the next filing arrives with
the nightly job.

A falsifier is ``{metric, direction, threshold, by, text}``. A gate that fails turns it into
``not_checkable`` and records why; its text stays, having passed its own checks before this.
"""

import json
import re

from . import atomic, numbers, paths, settings

THRESHOLD = re.compile(r"^-?[0-9]+(\.[0-9]+)?$")
UNIT = {                                    # the unit a threshold is written in (PROMPTS.md 3)
    "revenue_growth_yoy": "pct", "operating_margin": "pct", "accruals_to_assets": "pct",
    "net_income": "musd", "operating_cash_flow": "musd", "free_cash_flow": "musd",
    "net_debt": "musd", "cash": "musd", "dividends_paid": "musd",
    "diluted_shares": "mshares", "cash_conversion": "times",
}
assert set(UNIT) | {"not_checkable"} == set(settings.FALSIFIER_METRICS)


def current_value(metric: str, values: dict, earnings_quality: dict | None = None):
    """The metric's latest value in the threshold's unit, from the numbers behind the computed
    facts; None when the facts do not carry it."""
    v = values or {}
    eq = earnings_quality or {}

    def get(key, scale=1e-6):
        x = v.get(key)
        return None if x is None else x * scale

    if metric == "revenue_growth_yoy":
        now, then = v.get("rev_q"), v.get("rev_q_prior")
        return None if now is None or not then else (now / then - 1) * 100
    if metric == "operating_margin":
        return get("op_margin_q", 100)
    if metric == "accruals_to_assets":
        x = eq.get("accruals_to_assets")
        return None if x is None else x * 100
    if metric == "cash_conversion":
        return eq.get("cash_conversion")
    key = {"net_income": "ni_q", "operating_cash_flow": "ocf_ttm", "free_cash_flow": "fcf_ttm",
           "net_debt": "net_debt", "cash": "cash", "dividends_paid": "dividends_ttm",
           "diluted_shares": "shares_q"}.get(metric)
    return get(key) if key else None


def threshold_quoted(metric: str, threshold: str, cited_text: str, facts_text: str) -> bool:
    """Gate 3's number half: the threshold, in the metric's unit or bare, is a number of the cited
    source or of the computed facts."""
    digits = threshold.lstrip("-")
    unit = UNIT[metric]
    forms = [digits]
    if unit == "pct":
        forms.append(f"{digits}%")
    elif unit == "musd":
        forms.append(f"{digits} million USD")
    elif unit == "mshares":
        forms.append(f"{digits} million")
    for form in forms:
        if not numbers.numbers_in(form):                 # a bare 1-9 is not a number to the check
            continue
        if numbers.check(form, cited_text, facts_text).ok:
            return True
    # "cash conversion below 1": a bare 1-9 is no number to the check, in a claim or here
    return unit == "times" and not numbers.numbers_in(digits)


def gate(f: dict, *, entity: str, values: dict, earnings_quality: dict | None,
         cited_text: str, facts_text: str) -> dict:
    """The five gates. Returns the falsifier with ``checkable`` and ``reason`` set."""
    out = {"metric": f["metric"], "direction": f["direction"], "threshold": str(f["threshold"]),
           "by": f["by"], "text": f["text"], "checkable": True, "reason": None}

    def fail(reason):
        out.update(metric="not_checkable", direction="none", threshold="none", checkable=False,
                   reason=reason)
        return out

    metric, direction, threshold = out["metric"], out["direction"], out["threshold"]
    if metric == "not_checkable":
        return fail("stated_not_checkable" if direction == "none" and threshold == "none"
                    else "direction_mismatch")
    if metric not in UNIT:
        return fail("unknown_metric")
    if direction not in ("above", "below"):                               # gate 5
        return fail("direction_mismatch")
    if entity != "company":                                               # gate 1
        return fail("not_the_filer")
    now = current_value(metric, values, earnings_quality)
    if now is None:                                                       # gate 2
        return fail("no_current_value")
    if not THRESHOLD.match(threshold):                                    # gate 3
        return fail("threshold_not_a_number")
    limit = float(threshold)
    if limit != 0 and not threshold_quoted(metric, threshold, cited_text, facts_text):
        return fail("threshold_not_in_source")
    if (direction == "below" and now < limit) or (direction == "above" and now > limit):   # gate 4
        return fail("already_met")
    return out


# --- storage (stage F9) -------------------------------------------------------------------------

def path_for(ticker: str):
    return paths.DATA_DIR / "falsifiers" / f"{ticker}.jsonl"


def rows_for(read: dict, *, prompt_version: str, read_date: str, read_accession: str | None) -> list[dict]:
    """One pending row per kept point that still has a falsifier."""
    rows = []
    for side in ("bull", "bear"):
        for p in read.get(side) or []:
            f = p.get("falsifier")
            if not f:
                continue
            rows.append({"ticker": read["ticker"], "vintage": read["vintage"],
                         "prompt_version": prompt_version, "side": side, "point_id": p["point_id"],
                         "dim": p["dimension"], "metric": f["metric"], "direction": f["direction"],
                         "threshold": f["threshold"], "by": f["by"], "read_date": read_date,
                         "read_accession": read_accession, "checkable": f["checkable"],
                         "reason": f.get("reason"), "status": "pending"})
    return rows


def load(ticker: str) -> list[dict]:
    p = path_for(ticker)
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def append(ticker: str, rows: list[dict]) -> int:
    """Add rows not already stored for the same read and point; never deletes. Returns the count added."""
    have = load(ticker)
    key = lambda r: (r["vintage"], r["prompt_version"], r["side"], r["point_id"])
    seen = {key(r) for r in have}
    new = [r for r in rows if key(r) not in seen]
    if new:
        text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in have + new)
        atomic.write_text_atomic(path_for(ticker), text)
    return len(new)
