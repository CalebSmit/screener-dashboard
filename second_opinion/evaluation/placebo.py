"""What a random reordering of the same shape would show (EVALUATION-SPEC.md 4.8). Reported, never counted."""

import numpy as np
import pandas as pd

from second_opinion.evaluation import metrics

PERMUTATIONS = 10_000
SEED = 20261231
KINDS = ("within cohort", "within sector x cohort")


def _cells(rows: pd.DataFrame, kind: str, sector_col: str) -> list[np.ndarray]:
    if kind == "within cohort":
        key = rows["_c"].astype(str)
    elif kind == "within sector x cohort":
        key = rows["_c"].astype(str) + "|" + rows[sector_col].astype(str)
    else:
        raise ValueError(kind)
    pos = np.arange(len(rows))
    return [pos[(key == k).to_numpy()] for k in sorted(key.unique()) if (key == k).sum() >= 2]


def run(df: pd.DataFrame, q_col: str, ret_col: str, controls=(), cohort_col: str = "cohort", *,
        kind: str = "within cohort", sector_col: str = "Sector", permutations: int = PERMUTATIONS,
        seed: int = SEED, min_cohort: int = metrics.MIN_COHORT) -> dict:
    """The observed incremental IC's percentile among ICs of Q shuffled inside each cell.

    Shuffling inside a cohort keeps every cohort's exact set of Q values, so the rank column is
    only permuted; the return residuals never change.
    """
    p = metrics.prepare(df, q_col, ret_col, controls, cohort_col, min_cohort)
    if p is None:
        return {"observed": None, "percentile": None, "p2_5": None, "p97_5": None, "permutations": 0, "kind": kind}
    rows, x = p["rows"], p["x"]
    rq, rr = rows["_rq"].to_numpy(), rows["_rr"].to_numpy()
    e_r = metrics.residuals(x, rr)
    observed = metrics._summary(rows, metrics.residuals(x, rq), e_r)["ic"]
    pinv = np.linalg.pinv(x)
    cells = _cells(rows, kind, sector_col)
    codes = rows["_c"].to_numpy()
    cohorts = [np.flatnonzero(codes == lab) for lab in sorted(set(codes))]
    rng = np.random.default_rng(seed)
    out = np.empty(permutations)
    for i in range(permutations):
        perm = rq.copy()
        for cell in cells:
            perm[cell] = rq[rng.permutation(cell)]
        e_q = perm - x @ (pinv @ perm)
        ics, ns = [], []
        for m in cohorts:
            ic = metrics._pearson(e_q[m], e_r[m])
            if ic == ic:
                ics.append(ic)
                ns.append(len(m))
        out[i] = np.dot(ns, ics) / sum(ns) if ns else np.nan
    out = out[~np.isnan(out)]
    pct = float((out < observed).mean() * 100) if observed is not None and len(out) else None
    return {"observed": observed, "percentile": pct, "p2_5": float(np.percentile(out, 2.5)) if len(out) else None,
            "p97_5": float(np.percentile(out, 97.5)) if len(out) else None, "permutations": int(len(out)),
            "kind": kind, "seed": seed, "values": out}


def shuffled_q(df: pd.DataFrame, q_col: str, cohort_col: str, seed: int) -> pd.Series:
    """One within-cohort shuffle of Q itself (the tests check the histogram is kept)."""
    rng = np.random.default_rng(seed)
    out = df[q_col].copy()
    for _, idx in df.groupby(cohort_col).groups.items():
        idx = list(idx)
        out.loc[idx] = df.loc[idx, q_col].to_numpy()[rng.permutation(len(idx))]
    return out
