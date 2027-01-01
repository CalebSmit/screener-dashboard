"""The share of reads, points and fields each gate drops, by filing length and age (EVALUATION-SPEC.md 2.1).

Reads the stored reads; makes no call. Reported, never counted as a variant, never a hide-rule input.
Length is the pack's characters (the stored measure), not the scored 10-Q's sections alone; the
output says so in ``length_basis``.
"""

import re
from datetime import date

GATES = ("quote_gate", "support_gate", "advocate_gate_empty_both", "falsifier_gate", "words_gate", "min_usable_dims")
UNIT = {"quote_gate": "point", "support_gate": "point", "advocate_gate_empty_both": "read",
        "falsifier_gate": "field", "words_gate": "field", "min_usable_dims": "read"}
FLAG_POINTS = 10.0            # shortest against longest tercile, in percentage points
TERCILES = ("low", "mid", "high")


def _age_days(read: dict):
    """Days from the scored filing's period end to its filing date."""
    first = (read.get("filings_read") or [{}])[0]
    m = re.search(r"(\d{4}-\d{2}-\d{2})", str(first.get("period") or ""))
    if not m or not first.get("filed"):
        return None
    return (date.fromisoformat(first["filed"][:10]) - date.fromisoformat(m.group(1))).days


def counts(frozen: dict) -> dict:
    """One read's ``{gate: (dropped, total)}``."""
    read, measures = frozen.get("read") or {}, frozen.get("measures") or {}
    adv = {k: v for k, v in (measures.get("gates") or {}).items() if k.startswith("advocate")}
    total = sum(v.get("total", 0) for v in adv.values())
    reasons: dict = {}
    for v in adv.values():
        for r, n in (v.get("dropped") or {}).items():
            reasons[r] = reasons.get(r, 0) + n
    words = sum(n for r, n in reasons.items() if "word" in r or "advice" in r)
    quote = sum(n for r, n in reasons.items() if "quote" in r)
    sup = (measures.get("support") or {})
    pts = sup.get("points") or {}
    sup_dropped = pts.get("no", 0) + (sup.get("recheck") or {}).get("dropped", 0)
    kept = [p for side in ("bull", "bear") for p in (read.get(side) or [])]      # a stored read keeps each side as a list
    fals = [p.get("falsifier") or {} for p in kept]
    mon = read.get("monitors") or {}
    empty = int(mon.get("bull_points", 0) == 0 and mon.get("bear_points", 0) == 0)
    return {"quote_gate": (quote, total), "words_gate": (words, total),
            "support_gate": (sup_dropped, pts.get("total", 0)),
            "falsifier_gate": (sum(1 for f in fals if f.get("metric") == "not_checkable"), len(fals)),
            "advocate_gate_empty_both": (empty, 1), "min_usable_dims": (int(read.get("q") is None), 1)}


def _tercile(values: list) -> list:
    """Each value's tercile by rank (ties by position); ``None`` stays ``None``; under 3 values, all ``None``."""
    have = sorted((v, i) for i, v in enumerate(values) if v is not None)
    out = [None] * len(values)
    if len(have) < 3:
        return out
    for pos, (_, i) in enumerate(have):
        out[i] = TERCILES[min(2, pos * 3 // len(have))]
    return out


def _share(pairs) -> dict:
    d, t = sum(p[0] for p in pairs), sum(p[1] for p in pairs)
    return {"dropped": d, "total": t, "share": (d / t if t else None)}


def report(frozen_reads: list[dict]) -> dict:
    rows = [{"counts": counts(f), "length": (f.get("measures") or {}).get("pack_chars"),
             "age": _age_days(f.get("read") or {})} for f in frozen_reads]
    by = {"length": _tercile([r["length"] for r in rows]), "age": _tercile([r["age"] for r in rows])}
    gates, flagged = {}, []
    for g in GATES:
        entry = {"unit": UNIT[g], "all": _share([r["counts"][g] for r in rows])}
        for split, labels in by.items():
            entry[f"by_{split}"] = {t: _share([r["counts"][g] for r, lab in zip(rows, labels) if lab == t]) for t in TERCILES}
        lo, hi = entry["by_length"]["low"]["share"], entry["by_length"]["high"]["share"]
        entry["short_minus_long_points"] = None if lo is None or hi is None else round((lo - hi) * 100, 2)
        if entry["short_minus_long_points"] is not None and abs(entry["short_minus_long_points"]) > FLAG_POINTS:
            flagged.append(g)
        gates[g] = entry
    return {"reads": len(rows), "length_basis": "pack_chars", "age_basis": "filed minus period end, days",
            "gates": gates, "flagged": flagged,
            "lines": [f"{g}: drops {gates[g]['short_minus_long_points']:+.1f} points more of the shortest third "
                      f"than of the longest." for g in flagged]}
