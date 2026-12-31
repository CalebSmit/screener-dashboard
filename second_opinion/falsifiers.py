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


# --- resolution (stage B, every night, no model) -------------------------------------------------

_ANNUAL = ("10-K", "10-KT")
_PERIODIC = _ANNUAL + ("10-Q",)


def resolving_filing(row: dict, filings) -> dict | None:
    """The filing that tests a row: the first 10-K after the read's filing for ``next_10K``, the
    first 10-Q or 10-K for ``next_10Q``. Amendments never count."""
    forms = _ANNUAL if row.get("by") == "next_10K" else _PERIODIC
    read = next((f for f in filings if f.get("accession") == row.get("read_accession")), None)
    after = (read or {}).get("filed") or row.get("read_date") or ""
    later = [f for f in filings if (f.get("form") or "").upper().strip() in forms and (f.get("filed") or "") > after
             and f.get("accession") != row.get("read_accession")]
    return min(later, key=lambda f: (f["filed"], f.get("accession") or "")) if later else None


def facts_cover(facts_df, filing: dict) -> bool:
    """Whether the facts cache already holds facts filed with this filing (it is refreshed weekly)."""
    if facts_df is None or getattr(facts_df, "empty", True) or "filed" not in facts_df.columns:
        return False
    import pandas as pd
    day = pd.Timestamp(filing["filed"]).normalize()
    return bool((pd.to_datetime(facts_df["filed"]).dt.normalize() == day).any())


def resolve(ticker: str, filings, facts_df, *, now_utc: str, compute=None) -> dict:
    """Settle every pending, checkable row whose resolving filing's facts are in the cache.
    Rows are rewritten in place and never deleted. Returns counts by outcome."""
    from . import facts as facts_mod
    compute = compute or facts_mod.compute
    rows = load(ticker)
    counts = {"pending": 0, "held": 0, "broken": 0, "not_resolvable": 0}
    changed = False
    computed: dict = {}
    for r in rows:
        if r.get("status") != "pending" or not r.get("checkable"):
            continue
        f = resolving_filing(r, filings)
        if f is None or not facts_cover(facts_df, f):
            counts["pending"] += 1
            continue
        if f["accession"] not in computed:
            computed[f["accession"]] = compute(ticker, f["filed"], facts_df)
        F = computed[f["accession"]]
        value = current_value(r["metric"], F.values, F.earnings_quality)
        if value is None:
            status = "not_resolvable"
        else:
            thr = float(r["threshold"])
            met = value < thr if r["direction"] == "below" else value > thr
            status = "broken" if met else "held"
        r.update({"status": status, "resolved_accession": f["accession"],
                  "resolved_form": f.get("form"), "resolved_filed": f.get("filed"),
                  "value": None if value is None else round(value, 4), "resolved_at_utc": now_utc})
        counts[status] += 1
        changed = True
    if changed:
        atomic.write_text_atomic(path_for(ticker), "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    return counts


def all_rows() -> list[dict]:
    folder = paths.DATA_DIR / "falsifiers"
    out = []
    for p in sorted(folder.glob("*.jsonl")) if folder.exists() else []:
        out += load(p.stem)
    return out
