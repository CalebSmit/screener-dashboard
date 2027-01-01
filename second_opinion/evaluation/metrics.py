"""The incremental rank IC and the hide rule (EVALUATION-SPEC.md 4.4, 4.6).

Fixed before any return is seen. No fitting, no model call.
"""

import numpy as np
import pandas as pd

MIN_COHORT = 15
HIDE_IC = -0.03
HIDE_MIN_N = 150


def frac_rank(s: pd.Series) -> pd.Series:
    """``(rank - 0.5) / n`` with average ranks for ties; a missing value stays missing."""
    n = s.notna().sum()
    return (s.rank(method="average") - 0.5) / n if n else s.astype(float)


def merge_cohorts(cohorts: pd.Series, min_n: int = MIN_COHORT) -> pd.Series:
    """Cohorts under ``min_n`` rows join the next later cohort, repeatedly; the last joins backward.

    A merged cohort carries the label of its latest member. Labels must sort in time order.
    """
    counts = cohorts.value_counts()
    groups, acc, n = [], [], 0
    for label in sorted(counts.index):
        acc.append(label)
        n += int(counts[label])
        if n >= min_n:
            groups.append(acc)
            acc, n = [], 0
    if acc:
        if groups:
            groups[-1].extend(acc)
        else:
            groups.append(acc)
    to = {label: g[-1] for g in groups for label in g}
    return cohorts.map(to)


def _design(df: pd.DataFrame, controls, cohort: pd.Series) -> np.ndarray:
    cols = [np.ones(len(df))] + [df[c].astype(float).to_numpy() for c in controls]
    labels = sorted(cohort.unique())
    cols += [(cohort == lab).astype(float).to_numpy() for lab in labels[1:]]
    return np.column_stack(cols)


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a - a.mean(), b - b.mean()
    d = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / d) if d > 0 else float("nan")


def prepare(df: pd.DataFrame, q_col: str, ret_col: str, controls=(), cohort_col: str = "cohort",
            min_cohort: int = MIN_COHORT) -> dict | None:
    """The usable rows, their merged cohorts, the two rank columns and the design matrix."""
    need = [q_col, ret_col, cohort_col, *controls]
    use = df.dropna(subset=need).copy()
    if len(use) < 3:
        return None
    use["_c"] = merge_cohorts(use[cohort_col], min_cohort)
    use["_rq"] = use.groupby("_c")[q_col].transform(frac_rank)
    use["_rr"] = use.groupby("_c")[ret_col].transform(frac_rank)
    return {"rows": use, "x": _design(use, controls, use["_c"]), "dropped": len(df) - len(use)}


def _summary(rows: pd.DataFrame, e_q: np.ndarray, e_r: np.ndarray) -> dict:
    ics, ns = [], []
    codes = rows["_c"].to_numpy()
    for lab in sorted(set(codes)):
        m = codes == lab
        ic = _pearson(e_q[m], e_r[m])
        if ic == ic:
            ics.append(ic)
            ns.append(int(m.sum()))
    k = len(ics)
    if not k:
        return {"ic": None, "se": None, "t": None, "k": 0, "n": int(len(rows)), "n_eff": 0, "cohort_ics": []}
    ic = float(np.dot(ns, ics) / sum(ns))
    se = float(np.std(ics, ddof=1) / np.sqrt(k)) if k > 1 else None
    return {"ic": ic, "se": se, "t": (ic / se if se else None), "k": k, "n": int(len(rows)),
            "n_eff": float(k * np.mean(ns)), "cohort_ics": [round(x, 6) for x in ics]}


def residuals(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    return y - x @ beta


def incremental_ic(df: pd.DataFrame, q_col: str, ret_col: str, controls=(), cohort_col: str = "cohort",
                   min_cohort: int = MIN_COHORT) -> dict:
    """Steps 1-4 of 4.4: ranks within cohort, one pooled regression, a cohort-weighted correlation."""
    p = prepare(df, q_col, ret_col, controls, cohort_col, min_cohort)
    if p is None:
        return {"ic": None, "se": None, "t": None, "k": 0, "n": 0, "n_eff": 0, "cohort_ics": [], "dropped": len(df)}
    rows = p["rows"]
    out = _summary(rows, residuals(p["x"], rows["_rq"].to_numpy()), residuals(p["x"], rows["_rr"].to_numpy()))
    out["dropped"] = p["dropped"]
    return out


def raw_ic(df: pd.DataFrame, q_col: str, ret_col: str, cohort_col: str = "cohort", min_cohort: int = MIN_COHORT) -> dict:
    """The rank IC with no controls, for context only (4.4 step 6)."""
    p = prepare(df, q_col, ret_col, (), cohort_col, min_cohort)
    if p is None:
        return {"ic": None, "k": 0, "n": 0}
    rows = p["rows"]
    out = _summary(rows, rows["_rq"].to_numpy(), rows["_rr"].to_numpy())
    return {"ic": out["ic"], "k": out["k"], "n": out["n"]}


def hide_rule(ic, n_usable: int) -> bool:
    """4.6: the debate setup's 21-day point estimate below -0.03 with at least 150 usable filings."""
    return ic is not None and n_usable >= HIDE_MIN_N and ic < HIDE_IC
