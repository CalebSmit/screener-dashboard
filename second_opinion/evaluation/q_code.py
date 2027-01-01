"""``Q_code``: the non-model baseline the debate must beat (EVALUATION-SPEC.md 4.3, ``q_code_v1``).

Built by code from the same as-of filings. No model call, no fitting; nothing is dropped, reweighted
or re-signed after registration.
"""

import pandas as pd

from second_opinion.evaluation.metrics import frac_rank

BASELINE_ID = "q_code_v1"
COMPONENTS = {"one_minus_cos_tf_doc": -1, "rf_10q_updated": -1, "rf_added": -1,
              "hard_flag_count": -1, "timing_slip_days": -1}


def timing_slip_days(lag_days, lag_year_earlier):
    """This filing's lag (filed minus period end) minus the same form's lag a year earlier, in days."""
    if lag_days is None or lag_year_earlier is None:
        return None
    return lag_days - lag_year_earlier


def build(df: pd.DataFrame, cohort_col: str = "cohort") -> pd.DataFrame:
    """Adds ``q_code`` and a ``<component>_missing`` column per component.

    Within each cohort a component becomes its fractional rank (missing: 0.5); ``q_code`` is the
    equal-weight mean of ``1 - rank``, so higher means fewer warning signs.
    """
    out = df.copy()
    parts = []
    for comp, sign in COMPONENTS.items():
        values = out[comp].astype(float)
        out[f"{comp}_missing"] = values.isna().astype(int)
        rank = values.groupby(out[cohort_col]).transform(frac_rank).fillna(0.5)
        parts.append(1 - rank if sign < 0 else rank)
    out["q_code"] = sum(parts) / len(parts)
    return out
