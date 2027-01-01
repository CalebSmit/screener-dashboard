"""The fundamentals-outcome index (EVALUATION-SPEC.md 4.7)."""

from pathlib import Path

import pandas as pd
import pytest

from second_opinion.evaluation import fundamentals as F

FIXTURE = pd.DataFrame({
    "cohort": ["W1"] * 6,
    "Sector": ["Tech", "Tech", "Tech", "Banks", "Banks", "Banks"],
    "rev_g": [0.10, 0.20, 0.30, 0.02, 0.04, None],
    "opm_chg": [0.01, -0.01, 0.03, None, None, None],
    "fcf_chg": [0.00, 0.02, 0.01, None, 0.01, None],
})


def test_fund_index_pinned_on_fixture():
    out = F.index(FIXTURE)
    assert out["components_present"].tolist() == [3, 3, 3, 1, 2, 0]
    # sector-demeaned, then ranked inside the cohort: Tech rev_g -0.1, 0, +0.1; Banks -0.01, +0.01
    # ranks by hand: rev_g 0.1, 0.5, 0.9 (of 5); opm_chg 1/2, 1/6, 5/6 (of 3); fcf_chg 0.125, 0.875, 0.5 (of 4)
    assert out["fund_index"][:3].tolist() == pytest.approx([0.725 / 3, (0.5 + 1 / 6 + 0.875) / 3, (0.9 + 5 / 6 + 0.5) / 3])
    assert out["fund_index"][4] == pytest.approx((0.7 + 0.5) / 2)
    assert F.COMPONENTS == ("rev_g", "opm_chg", "fcf_chg") and len(F.REGISTERED) == 3


def test_q4_derived_from_annual_minus_ytd():
    assert F.q4_flow(1000.0, 720.0) == 280.0 and F.q4_flow(None, 720.0) is None and F.q4_flow(1000.0, None) is None
    assert F.rev_g(110.0, 100.0) == pytest.approx(0.10) and F.rev_g(110.0, 0) is None
    assert F.opm_chg(22.0, 110.0, 15.0, 100.0) == pytest.approx(0.05)
    assert F.fcf_chg(60.0, 40.0, 1100.0, 900.0) == pytest.approx(0.02) and F.fcf_chg(60.0, None, 1.0, 1.0) is None


def test_index_needs_two_of_three():
    out = F.index(FIXTURE)
    assert out["fund_index"].isna().tolist() == [False, False, False, True, False, True]
    assert F.excluded_by_sector(out) == {"Banks": 2}


def test_outcome_uses_only_the_next_filing():
    scored = {"accession": "q2", "form": "10-Q", "accepted": "2026-08-04T16:31:07.000Z"}
    filings = [{"accession": "k", "form": "10-K", "accepted": "2027-02-20T16:00:00.000Z"},
               {"accession": "q3", "form": "10-Q", "accepted": "2026-11-03T16:00:00.000Z"},
               {"accession": "8k", "form": "8-K", "accepted": "2026-09-01T16:00:00.000Z"},
               {"accession": "q3a", "form": "10-Q/A", "accepted": "2026-10-01T16:00:00.000Z"},
               {"accession": "q1", "form": "10-Q", "accepted": "2026-05-05T16:00:00.000Z"}, scored]
    assert F.next_filing(scored, filings)["accession"] == "q3"                        # never the later 10-K
    assert F.next_filing({"accession": "k", "accepted": "2027-02-20T16:00:00.000Z"}, filings) is None


def test_fundamentals_no_llm_import():
    src = Path(F.__file__).read_text(encoding="utf-8")
    assert "second_opinion.llm" not in src and "stages" not in src
