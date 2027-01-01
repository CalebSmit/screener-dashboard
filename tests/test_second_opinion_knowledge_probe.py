"""The knowledge-boundary probe's rules (EVALUATION-SPEC.md 3.1). No model call."""

import pytest

from second_opinion.evaluation import knowledge_probe as K

CLOSES = {m: {f"T{i}": (m + "-28", 100.0 + i) for i in range(30)} for m in K.months("2026-02")}
EVENTS = {m: {f"T{i}": m + "-15" for i in range(0, 30, 3)} for m in K.months("2026-02")}


def test_probe_questions_are_deterministic():
    ms = K.months("2026-02")
    assert len(ms) == 24 and ms[0] == "2024-08" and ms[18] == "2026-02" and ms[-1] == "2026-07"
    a, b = K.questions("2026-02", CLOSES, EVENTS), K.questions("2026-02", CLOSES, EVENTS)
    assert a == b and len(a) == 48
    assert [q["kind"] for q in a[:2]] == ["close", "event"] and len({q["ticker"] for q in a}) > 5
    thin = K.questions("2026-02", {"2026-02": CLOSES["2026-02"]}, {})
    assert len(thin) == 1 and thin[0]["month"] == "2026-02"                       # no fact, no question
    q = a[0]
    assert K.score(q, q["truth"] * 1.049) and not K.score(q, q["truth"] * 1.051) and not K.score(q, "unknown")
    e = a[1]
    assert K.score(e, e["truth"]) and K.score(e, e["truth"][:8] + "18") and not K.score(e, e["truth"][:8] + "19")
    assert not K.score(e, "not a date") and not K.score(q, None)
    assert K.chance(100.0, [96, 104, 106, 50, None]) == pytest.approx(0.5)


def test_boundary_rule_on_synthetic_scores():
    scores = {m: {"close": m <= "2026-01", "event": m <= "2025-10"} for m in K.months("2026-02")}
    assert K.boundary(scores) == "2026-01"
    scores["2026-05"] = {"close": False, "event": True}                           # an event alone is not above chance
    assert K.boundary(scores) == "2026-01"
    scores["2026-04"] = {"close": True, "event": False}                           # a later known close moves it
    assert K.boundary(scores) == "2026-04"
    assert K.boundary({m: {"close": False, "event": False} for m in K.months("2026-02")}) is None


def test_window_start_is_later_of_july_and_boundary_plus_3():
    assert K.window_start(None) == "2026-07-01"
    assert K.window_start("2026-01") == "2026-07-01"                              # +3 is April; May 1 is before July
    assert K.window_start("2026-03") == "2026-07-01"                              # +3 is June; July 1
    assert K.window_start("2026-04") == "2026-08-01"
    assert K.window_start("2026-10") == "2027-02-01"                              # across the year end


def test_probe_stops_when_sample_too_small():
    K.check_sample(450, 300)
    for n, d in ((449, 300), (600, 299)):
        with pytest.raises(K.SampleTooSmall):
            K.check_sample(n, d)
