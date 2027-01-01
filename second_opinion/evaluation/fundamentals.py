"""The fundamentals-outcome index (EVALUATION-SPEC.md 4.7). No prices, no model call.

The outcome of a scored 10-Q (quarter t) is read from the company's next periodic filing (t+1).
"""

import pandas as pd

from second_opinion.evaluation.metrics import frac_rank

COMPONENTS = ("rev_g", "opm_chg", "fcf_chg")
MIN_COMPONENTS = 2
REGISTERED = ["next-quarter yoy revenue growth", "next-quarter operating margin minus a year earlier",
              "trailing-four-quarter FCF change over average assets"]


def q4_flow(annual, ytd_nine_months):
    """A fiscal fourth quarter's flow: the annual figure minus the nine-month year-to-date figure."""
    if annual is None or ytd_nine_months is None:
        return None
    return annual - ytd_nine_months


def rev_g(rev_next, rev_year_earlier):
    if rev_next is None or not rev_year_earlier or rev_year_earlier <= 0:
        return None
    return rev_next / rev_year_earlier - 1


def opm_chg(op_next, rev_next, op_year_earlier, rev_year_earlier):
    if None in (op_next, op_year_earlier) or not rev_next or not rev_year_earlier:
        return None
    return op_next / rev_next - op_year_earlier / rev_year_earlier


def fcf_chg(fcf_ttm_next, fcf_ttm_year_earlier, assets_next, assets_year_earlier):
    if None in (fcf_ttm_next, fcf_ttm_year_earlier, assets_next, assets_year_earlier):
        return None
    avg = (assets_next + assets_year_earlier) / 2
    return (fcf_ttm_next - fcf_ttm_year_earlier) / avg if avg > 0 else None


def next_filing(scored: dict, filings: list[dict]) -> dict | None:
    """The company's first original 10-Q or 10-K accepted after the scored one. Never a later one."""
    after = [f for f in filings if f.get("form") in ("10-Q", "10-K")
             and str(f.get("accepted") or "") > str(scored.get("accepted") or "")
             and f.get("accession") != scored.get("accession")]
    return min(after, key=lambda f: str(f["accepted"])) if after else None


def index(df: pd.DataFrame, cohort_col: str = "cohort", sector_col: str = "Sector") -> pd.DataFrame:
    """Adds ``fund_index`` and ``components_present``.

    Within each cohort: subtract the component's sector mean, take the fractional rank, and average
    the ranks present. Fewer than two of three: no index (the caller counts it, by sector).
    """
    out = df.copy()
    ranks = []
    for comp in COMPONENTS:
        v = out[comp].astype(float)
        demeaned = v - v.groupby([out[cohort_col], out[sector_col]]).transform("mean")
        ranks.append(demeaned.groupby(out[cohort_col]).transform(frac_rank))
    r = pd.concat(ranks, axis=1)
    out["components_present"] = r.notna().sum(axis=1).astype(int)
    out["fund_index"] = r.mean(axis=1, skipna=True).where(out["components_present"] >= MIN_COMPONENTS)
    return out


def excluded_by_sector(indexed: pd.DataFrame, sector_col: str = "Sector") -> dict:
    gone = indexed[indexed["fund_index"].isna()]
    return {str(k): int(v) for k, v in gone[sector_col].value_counts().sort_index().items()}
