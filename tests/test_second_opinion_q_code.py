"""``Q_code`` (EVALUATION-SPEC.md 4.3): pinned values, signs, the missing rule, no model."""

from pathlib import Path

import pandas as pd
import pytest

from second_opinion.evaluation import q_code

FIXTURE = pd.DataFrame({
    "cohort": ["W1"] * 4 + ["W2"] * 2,
    "one_minus_cos_tf_doc": [0.05, 0.10, 0.20, None, 0.1, 0.3],
    "rf_10q_updated": [0, 0, 1, 1, 0, 0],
    "rf_added": [0, 2, 5, None, 1, 1],
    "hard_flag_count": [0, 0, 0, 2, 0, 1],
    "timing_slip_days": [-1, 0, 3, 12, None, None],
})


def test_q_code_pinned_on_fixture():
    out = q_code.build(FIXTURE)
    # worked by hand, row 0 of W1: 1 - rank is 5/6 (text change, 3 present), 0.75 (tied zeros), 5/6, 0.625, 0.875
    assert out["q_code"].tolist() == pytest.approx([3.9166667 / 5, 0.6, 1.5833333 / 5, 0.3, 0.6, 0.4], abs=1e-6)
    assert out["rf_added_missing"].tolist() == [0, 0, 0, 1, 0, 0]
    assert q_code.timing_slip_days(40, 35) == 5 and q_code.timing_slip_days(40, None) is None


def test_q_code_signs():
    assert q_code.COMPONENTS == {"one_minus_cos_tf_doc": -1, "rf_10q_updated": -1, "rf_added": -1,
                                 "hard_flag_count": -1, "timing_slip_days": -1}
    base = q_code.build(FIXTURE)["q_code"]
    for comp in q_code.COMPONENTS:
        worse = FIXTURE.copy()
        worse.loc[0, comp] = 99.0
        assert q_code.build(worse)["q_code"][0] < base[0], comp


def test_q_code_missing_is_middle():
    df = pd.DataFrame({"cohort": ["W1"] * 3, **{c: [None, None, None] for c in q_code.COMPONENTS}})
    assert q_code.build(df)["q_code"].tolist() == [0.5, 0.5, 0.5]
    one = FIXTURE.copy()
    one["timing_slip_days"] = None
    assert (q_code.build(one)["timing_slip_days_missing"] == 1).all()


def test_q_code_no_llm_import():
    src = Path(q_code.__file__).read_text(encoding="utf-8")
    assert "second_opinion.llm" not in src and "import llm" not in src and "stages" not in src
