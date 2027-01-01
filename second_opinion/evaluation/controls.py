"""The controls of the primary test and the extra ones two variants name (EVALUATION-SPEC.md 4.3)."""

from datetime import date, timedelta

import pandas as pd

CATEGORY_COLS = ("valuation_score", "quality_score", "growth_score", "momentum_score", "risk_score",
                 "revisions_score", "size_score", "investment_score")
SNAPSHOT_COLS = ("size_score", "beta_pct", "return_12_1_pct")
SNAPSHOT_MAX_DAYS = 7
# The primary control list, unchanged from v4. The hide rule rests on it.
PRIMARY_CONTROLS = (["Composite"] + [f"{c}_dm" for c in CATEGORY_COLS] + list(SNAPSHOT_COLS)
                    + ["eps_seasonal_surprise", "eps_seasonal_surprise_missing",
                       "announcement_return", "announcement_return_missing"])
EXTRA_CONTROLS = {
    "q_code": ["q_code"],
    "prior_and_text": ["q_prior", "q_prior_missing", "one_minus_cos_tf_doc", "one_minus_cos_tf_doc_missing",
                       "rf_10q_updated", "rf_10q_updated_missing", "rf_added", "rf_added_missing"],
}
REGISTERED_PRIMARY = ["composite", "eight category scores sector-demeaned", "size_score", "beta_pct",
                      "return_12_1_pct", "eps_seasonal_surprise", "announcement_return", "cohort fixed effects"]


def _d(v) -> date:
    return v if isinstance(v, date) else date.fromisoformat(str(v)[:10])


def nearest_snapshot(entry, snapshot_days):
    """The newest snapshot dated at or before the entry date and no more than 7 calendar days before it."""
    e = _d(entry)
    ok = [d for d in (_d(x) for x in snapshot_days) if e - timedelta(days=SNAPSHOT_MAX_DAYS) <= d <= e]
    return max(ok) if ok else None


def snapshot_controls(snap: pd.DataFrame, ticker: str) -> dict | None:
    """One name's controls from one snapshot; category scores are demeaned by sector within it."""
    row = snap[snap["Ticker"] == ticker]
    if row.empty:
        return None
    r = row.iloc[0]
    out = {"Composite": float(r["Composite"]), "Rank": float(r["Rank"]), "Sector": r["Sector"]}
    means = snap.groupby("Sector")[list(CATEGORY_COLS)].mean()
    for c in CATEGORY_COLS:
        out[f"{c}_dm"] = float(r[c] - means.loc[r["Sector"], c]) if r[c] == r[c] else None
    for c in SNAPSHOT_COLS:
        out[c] = float(r[c]) if r[c] == r[c] else None
    return out


def cohort_of(entry) -> str:
    """The ISO week of the entry date, as a label that sorts in time order."""
    y, w, _ = _d(entry).isocalendar()
    return f"{y}-W{w:02d}"


def fill_with_flag(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """A missing value becomes 0 and a 0/1 ``<col>_missing`` column says so."""
    out = df.copy()
    out[f"{col}_missing"] = out[col].isna().astype(float)
    out[col] = out[col].astype(float).fillna(0.0)
    return out


def eps_seasonal_surprise(eps_now, eps_year_earlier, close_before):
    """Diluted EPS minus the same quarter a year earlier, over the close the day before the release."""
    if None in (eps_now, eps_year_earlier, close_before) or not close_before:
        return None
    return (eps_now - eps_year_earlier) / close_before


def announcement_return(own: float | None, member_returns) -> float | None:
    """The name's return over the release window minus the members' median over the same window."""
    vals = sorted(v for v in member_returns if v is not None and v == v)
    if own is None or not vals:
        return None
    n = len(vals)
    med = vals[n // 2] if n % 2 else (vals[n // 2 - 1] + vals[n // 2]) / 2
    return own - med
