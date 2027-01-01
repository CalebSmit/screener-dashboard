"""The placebo (EVALUATION-SPEC.md 4.8): the histogram is kept, the draw is seeded, noise is not extreme."""

import numpy as np
import pandas as pd

from second_opinion.evaluation import placebo


def _panel(seed, n_cohorts=8, per=20, signal=0.0):
    rng = np.random.default_rng(seed)
    rows = []
    for c in range(n_cohorts):
        ctrl, q = rng.normal(size=per), rng.normal(size=per)
        ret = signal * q + ctrl + rng.normal(size=per)
        rows += [{"cohort": f"W{c:02d}", "q": q[i], "ret": ret[i], "ctrl": ctrl[i], "Sector": "AB"[i % 2]}
                 for i in range(per)]
    return pd.DataFrame(rows)


def test_placebo_keeps_the_histogram():
    df = _panel(1)
    shuffled = placebo.shuffled_q(df, "q", "cohort", seed=5)
    assert not shuffled.equals(df["q"])
    for c, part in df.groupby("cohort"):
        assert sorted(part["q"]) == sorted(shuffled[part.index])
    assert placebo.KINDS == ("within cohort", "within sector x cohort") and placebo.PERMUTATIONS == 10_000


def test_placebo_seeded():
    df = _panel(2, signal=0.4)
    a = placebo.run(df, "q", "ret", ["ctrl"], permutations=300, seed=11)
    b = placebo.run(df, "q", "ret", ["ctrl"], permutations=300, seed=11)
    c = placebo.run(df, "q", "ret", ["ctrl"], permutations=300, seed=12)
    assert np.array_equal(a["values"], b["values"]) and not np.array_equal(a["values"], c["values"])
    assert a["percentile"] > 97.5 and a["p2_5"] < 0 < a["p97_5"]                     # a planted signal stands out
    s = placebo.run(df, "q", "ret", ["ctrl"], kind="within sector x cohort", permutations=300, seed=11)
    assert s["observed"] == a["observed"] and s["percentile"] > 95


def test_placebo_on_pure_noise_centres_near_zero():
    extreme = 0
    for seed in range(60):
        r = placebo.run(_panel(1000 + seed), "q", "ret", ["ctrl"], permutations=200, seed=seed)
        assert abs(float(np.mean(r["values"]))) < 0.03
        extreme += r["percentile"] < 2.5 or r["percentile"] > 97.5
    assert extreme <= 8                                                               # about 5% of 60 is 3
