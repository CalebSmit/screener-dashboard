"""The plain x3 setup's score (EVALUATION-SPEC.md section 1): three plain-judge runs on one lens output."""

from statistics import median

from second_opinion import settings
from second_opinion.models import DIMENSIONS


def _num(v):
    try:
        return float(int(str(v)))
    except (TypeError, ValueError):
        return None                               # cannot_assess


def x3(runs: list[dict]) -> dict:
    """Per dimension: with at least two scored runs, their median (with two, their mean), weight 1;
    otherwise the dimension is excluded. Q as everywhere: missing under ``MIN_USABLE_DIMS`` dimensions."""
    dims = {}
    for d in DIMENSIONS:
        scored = [x for x in (_num(r["dimensions"].get(d)) for r in runs) if x is not None]
        dims[d] = float(median(scored)) if len(scored) >= 2 else None
    usable = [d for d in DIMENSIONS if dims[d] is not None]
    if len(usable) < settings.MIN_USABLE_DIMS:
        return {"dims": dims, "q": None, "usable_dims": len(usable), "runs": len(runs)}
    w = sum(settings.WEIGHTS[d] for d in usable)
    q = sum(settings.WEIGHTS[d] * dims[d] for d in usable) / w
    return {"dims": dims, "q": q, "usable_dims": len(usable), "runs": len(runs)}
