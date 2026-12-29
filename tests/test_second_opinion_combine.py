"""The combine rules, Q, places and the order (BUILD-SPEC.md 9.6). Arithmetic only."""

import itertools
import random

import pytest

from second_opinion import combine, settings
from second_opinion.combine import CANNOT, SPLIT

DIMS = combine.DIMS
BQ, FS, RR, FM, CA = DIMS
SCORES = [-2, -1, 0, 1, 2, None]
N = None
# the six trial reads of 9.5, (run 1, run 2) per dimension in DIMS order
TRIAL = {
    "APA": (1, [(0, 0), (1, 1), (-1, -1), (0, N), (1, 1)], 0.1875, 1.0, 0),
    "EXPE": (3, [(1, 1), (0, 0), (0, 0), (1, 1), (0, 0)], 0.45, 1.0, 1),
    "EG": (4, [(-1, -1), (0, 0), (-1, -1), (-1, -1), (1, 0)], -0.55, 0.9, -1),
    "MU": (6, [(1, 0), (1, 1), (-1, -1), (1, 1), (0, N)], 0.34375, 0.84375, 1),
    "DXCM": (11, [(1, 0), (0, 0), (-1, -1), (1, 1), (0, -1)], 0.025, 0.775, 0),
    "ED": (20, [(1, 1), (0, 0), (0, 0), (N, N), (-1, -1)], 0.0625, 1.0, 0),
}


def runs_of(pairs):
    return {1: {d: p[0] for d, p in zip(DIMS, pairs)}, 2: {d: p[1] for d, p in zip(DIMS, pairs)}}


def dims_of(pairs):
    return {d: combine.combine_dim(*p) for d, p in zip(DIMS, pairs)}


def test_combine_rule_table():
    for s1, s2 in itertools.product(SCORES, SCORES):
        got = combine.combine_dim(s1, s2)
        if s1 is None and s2 is None:
            assert got == ("cannot_assess", None, None)
        elif s1 is None or s2 is None:
            assert got == ("split", None, None)
        elif s1 == s2:
            assert got == ("agreed", float(s1), 1.0)
        elif abs(s1 - s2) == 1:
            assert got == ("one_apart", (s1 + s2) / 2, 0.5)
        else:
            assert got == ("split", None, None)
    assert combine.combine_dim(1, -1) == SPLIT                       # a sign flip is a split


def test_score_needs_a_yes_deciding_point():
    points = {"A1": {"support": "yes"}, "B2": {"support": "partly"}}
    run = {d: {"score": "+1", "deciding_point": "A1"} for d in DIMS}
    assert combine.run_score(run, BQ, points) == 1
    run[BQ] = {"score": "-2", "deciding_point": "A1"}
    assert combine.run_score(run, BQ, points) == -2
    for bad in ("none", "B2", "A4", "S12", "computed_facts", "L01"):
        run[FS] = {"score": "+1", "deciding_point": bad}
        assert combine.run_score(run, FS, points) is None
    run[RR] = {"score": "cannot_assess", "deciding_point": "A1"}
    assert combine.run_score(run, RR, points) is None


def test_q_and_a_match_the_worked_example():
    for name, (_rank, pairs, q, a, places) in TRIAL.items():
        got_q, got_a, _n = combine.q_and_a(dims_of(pairs))
        assert got_q == pytest.approx(q, abs=1e-9), name
        assert got_a == pytest.approx(a, abs=1e-9), name
        assert combine.places(got_q, got_a) == places, name
    # EG the other way: its financial-strength 0 becomes cannot_assess under the deciding-point rule
    eg = [(-1, -1), (N, N), (-1, -1), (-1, -1), (1, 0)]
    q, a, n = combine.q_and_a(dims_of(eg))
    assert n == 4 and q == pytest.approx(-0.55 / 0.85, abs=1e-9) and round(q, 4) == -0.6471
    assert a == pytest.approx(0.75 / 0.85, abs=1e-9) and round(a, 4) == 0.8824
    assert round(2.5 * q * a, 3) == -1.427 and combine.places(q, a) == -1


def test_fewer_than_three_usable_dims_gives_no_move():
    dims = dims_of([(2, 2), (2, 2), (N, N), (2, 0), (N, 1)])
    assert combine.q_and_a(dims) == (None, None, 2)
    assert combine.places(None, None) == 0
    assert combine.q_and_a(dims_of([(2, 2), (2, 2), (2, 2), (N, N), (N, N)]))[2] == settings.MIN_USABLE_DIMS


def test_places_thresholds():
    for qa, want in ((0.19, 0), (0.2, 1), (0.59, 1), (0.6, 2), (1.0, 3), (1.4, 4), (1.8, 5), (2.0, 5)):
        assert combine.places(qa, 1.0) == want, qa
        assert combine.places(-qa, 1.0) == -want, qa
    assert combine.places(2.0, 0.5) == 3 and combine.places(0.0, 1.0) == 0


TOP = ["APA", "HST", "EXPE", "EG", "BBY", "MU", "CF", "VLO"] + [f"N{i}" for i in range(9, 26)]
TOP[10], TOP[19] = "DXCM", "ED"


def trial_rows():
    place = {n: v[4] for n, v in TRIAL.items()}
    return [(t, i, place.get(t, 0)) for i, t in enumerate(TOP, 1)]


def test_order_worked_example():
    order = combine.second_order(trial_rows())
    assert [r[0] for r in order][:8] == ["APA", "EXPE", "HST", "MU", "BBY", "EG", "CF", "VLO"]
    mv = combine.moves(trial_rows())
    assert mv["EXPE"] == (2, 1) and mv["HST"] == (3, -1) and mv["MU"] == (4, 2) and mv["EG"] == (6, -2)
    assert mv["BBY"] == (5, 0) and mv["DXCM"] == (11, 0) and mv["ED"] == (20, 0)
    assert combine.move_words("read", False, 1, 1) == "1 place higher"
    assert combine.move_words("read", False, 0, -1) == "About the same place"       # HST: unmoved by the read
    assert combine.move_words("read", False, 1, 2) == "2 places higher"
    assert combine.move_words("read", False, -1, -2) == "2 places lower"
    assert combine.move_words("read", False, 1, 0) == "About the same place"
    assert combine.move_words("read", True, 3, 3) == "Flagged in filings"
    assert combine.move_words("not_read_yet", False, 0, 0) == "Not read yet"
    assert combine.move_words("failed", False, 0, 0) == "Not read tonight"
    assert combine.repair_cap(sorted(trial_rows(), key=lambda r: (r[1] - r[2], -r[2], r[1])), 5) == order


def base_rows(n=25):
    return [(f"T{i:02d}", i, 0) for i in range(1, n + 1)]


def test_lone_plus_one_moves_one_place():
    rows = base_rows()
    rows[6] = ("T07", 7, 1)
    mv = combine.moves(rows)
    assert mv["T07"] == (6, 1) and mv["T06"] == (7, -1)
    assert all(m == (int(t[1:]), 0) for t, m in mv.items() if t not in ("T06", "T07"))


def test_lone_minus_one_moves_one_place():
    rows = base_rows()
    rows[6] = ("T07", 7, -1)
    mv = combine.moves(rows)
    assert mv["T07"] == (8, -1) and mv["T08"] == (7, 1)


def test_cap_holds_on_chains():
    rng = random.Random(20261229)
    for _ in range(10_000):
        rows = [(f"T{i:02d}", i, rng.randint(-5, 5)) for i in range(1, 26)]
        order = combine.second_order(rows)
        assert sorted(order) == sorted(rows)
        assert all(abs(r[1] - i) <= 5 for i, r in enumerate(order, 1))
        plain = sorted(rows, key=lambda r: (r[1] - r[2], -r[2], r[1]))
        if all(abs(r[1] - i) <= 5 for i, r in enumerate(plain, 1)):
            assert order == plain                                   # a no-op when the sort already fits
    chains = [[5 if 21 <= i <= 25 else 0 for i in range(1, 26)],
              [5 if i % 2 else -5 for i in range(1, 26)],
              [-5 if i <= 5 else 0 for i in range(1, 26)],
              [5] * 25, [-5] * 25]
    for chain in chains:
        order = combine.second_order([(f"T{i:02d}", i, p) for i, p in enumerate(chain, 1)])
        assert all(abs(r[1] - i) <= 5 for i, r in enumerate(order, 1))


def test_flagged_and_unread_names_get_no_places():
    assert combine.effective_places(3) == 3
    assert combine.effective_places(3, hard_flag=True) == 0
    assert combine.effective_places(-2, state="failed") == 0
    assert combine.effective_places(2, state="not_read_yet") == 0
    assert combine.effective_places(2, stale=True) == 0


def test_reorder_hidden_gives_published_order(monkeypatch):
    monkeypatch.setattr(settings, "REORDER_HIDDEN", True)
    rows = [(t, r, combine.effective_places(p)) for t, r, p in trial_rows()]
    assert [r[0] for r in combine.second_order(rows)] == TOP


def test_third_run_only_when_pivotal():
    want = {"APA": [], "EXPE": [], "DXCM": [], "ED": [], "MU": [BQ], "EG": [CA]}
    for name, (_rank, pairs, *_rest) in TRIAL.items():
        assert combine.needs_third(dims_of(pairs), runs_of(pairs)) == want[name], name
    mu = dims_of(TRIAL["MU"][1])
    assert {combine.places(*combine.q_and_a(dict(mu, **{BQ: ("agreed", float(s), 1.0)}))[:2]) for s in (1, 0)} == {1, 0}
    eg = dims_of(TRIAL["EG"][1])
    assert {combine.places(*combine.q_and_a(dict(eg, **{CA: ("agreed", float(s), 1.0)}))[:2]) for s in (1, 0)} == {-1, -2}
    # a name that cannot be assessed on any dimension never gets one
    none = [(N, N)] * 5
    assert combine.needs_third(dims_of(none), runs_of(none)) == []


def test_combine_three_table():
    for s1, s2, s3 in itertools.product(SCORES, SCORES, SCORES):
        got = combine.combine_three(s1, s2, s3)
        scored = [s for s in (s1, s2, s3) if s is not None]
        if len(scored) == 3:
            m = sorted(scored)[1]
            n = scored.count(m)
            assert got == (("settled_by_third", float(m), n / 3) if n >= 2 else SPLIT)
        elif len(scored) == 2 and scored[0] == scored[1]:
            assert got == ("settled_by_third", float(scored[0]), 2 / 3)
        else:
            assert got == SPLIT
    assert combine.combine_three(1, 0, 1) == ("settled_by_third", 1.0, 2 / 3)
    assert combine.combine_three(1, 1, 1) == ("settled_by_third", 1.0, 1.0)
    assert combine.combine_three(1, 0, -1) == SPLIT and combine.combine_three(1, N, 0) == SPLIT
    # only the pivotal dimension is re-combined; the others keep their two-run values
    pairs = TRIAL["MU"][1]
    scores = runs_of(pairs)
    scores[3] = {BQ: 1, FS: -2, RR: 2, FM: -2, CA: 0}
    dims, third = combine.combine_two_plus_third(scores)
    assert third == [BQ] and dims[BQ] == ("settled_by_third", 1.0, 2 / 3)
    two = dims_of(pairs)
    assert all(dims[d] == two[d] for d in DIMS if d != BQ)
    before, third_before = combine.combine_two_plus_third(runs_of(pairs))
    assert before == two and third_before == [BQ]


def test_option_a_combine():
    assert combine.combine_four([1, 1, 1, 1]) == ("agreed", 1.0, 1.0)
    assert combine.combine_four([1, 1, 0, 1]) == ("one_apart", 1.0, 0.75)
    assert combine.combine_four([1, 0, 0, 1]) == ("one_apart", 0.5, 0.5)
    assert combine.combine_four([1, 1, N, 1]) == ("agreed", 1.0, 1.0)
    assert combine.combine_four([0, 1, N, 1]) == ("one_apart", 1.0, pytest.approx(2 / 3))
    assert combine.combine_four([2, 0, 1, 1]) == SPLIT                 # range 2
    assert combine.combine_four([1, 1, N, N]) == SPLIT                 # two scored
    assert combine.combine_four([N, 1, N, N]) == SPLIT
    assert combine.combine_four([N, N, N, N]) == CANNOT


def test_one_run_reads_are_agreed_at_weight_one():
    dims = combine.single_run({BQ: 1, FS: 0, RR: None, FM: -1, CA: 2})
    assert dims[BQ] == ("agreed", 1.0, 1.0) and dims[RR] == CANNOT
    q, a, n = combine.q_and_a(dims)
    assert n == 4 and a == 1.0 and q == pytest.approx((0.25 * 1 + 0 + 0.2 * -1 + 0.2 * 2) / 0.8)
