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


def test_the_probe_runner_asks_each_question_once_and_applies_the_rule():
    import pandas as pd
    from second_opinion import llm, settings
    from second_opinion.evaluation import knowledge_probe as kp
    # as-traded closes: a 4-for-1 split on the third day restates the two days before it
    idx = pd.to_datetime(["2026-05-27", "2026-05-28", "2026-05-29"])
    raw = kp.unsplit(pd.Series([25.0, 25.5, 26.0], index=idx), pd.Series([0.0, 0.0, 4.0], index=idx))
    assert list(raw) == [100.0, 102.0, 26.0]
    frame = pd.DataFrame({"AAA": [10.0, 11.0, 12.0], "BBB": [50.0, 51.0, None]},
                         index=pd.to_datetime(["2026-04-29", "2026-04-30", "2026-05-29"]))
    ends = kp.month_end_closes(frame)
    assert ends["2026-04"] == {"AAA": ("2026-04-30", 11.0), "BBB": ("2026-04-30", 51.0)} and ends["2026-05"] == {"AAA": ("2026-05-29", 12.0)}
    ev = kp.results_events({"AAA": [{"form": "8-K", "items": ["2.02", "9.01"], "accepted": "2026-04-23T16:05:00.000Z"},
                                    {"form": "8-K", "items": ["5.02"], "accepted": "2026-04-02T16:05:00.000Z"},
                                    {"form": "10-Q", "items": [], "accepted": "2026-04-24T16:05:00.000Z"}]})
    assert ev == {"2026-04": {"AAA": "2026-04-23"}}
    qs = kp.questions("2026-06", ends, ev)
    assert [(q["month"], q["kind"]) for q in qs] == [("2026-04", "close"), ("2026-04", "event"), ("2026-05", "close")]
    stage = kp.ALIAS_STAGE["opus"]
    answers = {("2026-04", "close"): str(qs[0]["truth"] * 1.03), ("2026-04", "event"): "unknown", ("2026-05", "close"): "unknown"}
    client = llm.FakeClient({(f"{stage}.probe-{q['month']}-{q['kind']}", "_probe", 1): {"answer": answers[(q["month"], q["kind"])]}
                             for q in qs})
    out = kp.run("opus", "2026-06", ends, ev, client=client, names={"AAA": "Aaa Corp"})
    assert out["calls"] == len(client.calls) == 3 and out["failed_calls"] == 0
    assert out["behavioural_boundary"] == "2026-04" and out["test1_window_start"] == "2026-08-01"
    assert out["pinned_model"] == settings.PINNED_MODELS["judge"] and out["questions"][0]["chance"] in (0.0, 0.5, 1.0)
    call = client.calls[0]
    assert call["model_alias"] == "opus" and call["effort"] == settings.EFFORT["judge"] and "Aaa Corp" in call["user_text"] or "BBB" in call["user_text"]
    assert "prompts" not in str(call["system_prompt_path"]).replace("\\", "/").split("/")   # not one of the frozen prompts
    assert set(kp.ALIAS_STAGE) == set(settings.MODEL_ALIASES.values())
    assert all(settings.MODEL_ALIASES[s] == a for a, s in kp.ALIAS_STAGE.items())


def test_the_memorization_check_counts_recalls_and_applies_both_bars():
    import pandas as pd
    from second_opinion import llm, settings
    from second_opinion.evaluation import memorization as mz
    facts = pd.DataFrame([
        {"concept": "EarningsPerShareDiluted", "start": "2026-07-01", "end": "2026-09-30", "filed": "2026-11-04", "val": 1.50},
        {"concept": "EarningsPerShareDiluted", "start": "2026-07-01", "end": "2026-09-30", "filed": "2027-02-01", "val": 1.55},
        {"concept": "EarningsPerShareDiluted", "start": "2026-01-01", "end": "2026-09-30", "filed": "2026-11-04", "val": 4.10},
        {"concept": "EarningsPerShareBasic", "start": "2026-07-01", "end": "2026-09-30", "filed": "2026-11-04", "val": 1.52}])
    assert mz.quarter_eps(facts) == {"end": "2026-09-30", "eps": 1.50}            # three months, as first filed
    assert mz.quarter_eps(facts.iloc[2:]) is None and mz.quarter_eps(None) is None
    names = [f"T{i:02d}" for i in range(30)]
    picked = mz.sample(names, lambda t: t != mz.sample(names, lambda _t: True)[0])
    assert len(picked) == 20 and picked == mz.sample(list(reversed(names)), lambda t: t in picked)
    truth = {t: {"name": None, "closes": [100.0, 110.0, 120.0], "quarter_end": "2026-09-30", "eps": 2.00} for t in picked}
    stage = mz.knowledge_probe.ALIAS_STAGE["sonnet"]
    blank = {"close_1": "unknown", "close_2": "unknown", "close_3": "unknown", "eps": "unknown"}
    def client(recalling):
        return llm.FakeClient({(f"{stage}.memorization-{t}", "_memorization", 1):
                               ({"close_1": "$104.00", "close_2": "95", "close_3": "unknown", "eps": "2.05"} if t in recalling else blank)
                               for t in picked})
    clean = mz.run("sonnet", truth, client=client(set()))
    assert clean["passes"] and clean["prices"] == 60 and clean["eps"] == 20 and clean["calls"] == 20
    two = mz.run("sonnet", truth, client=client(set(picked[:2])))                  # 2 prices and 2 EPS recalled: still passes
    assert two["passes"] and two["prices_not_recalled"] == 58 and two["eps_not_recalled"] == 18
    three = mz.run("sonnet", truth, client=client(set(picked[:3])))                # a third recalled EPS fails it
    assert not three["passes"] and three["eps_not_recalled"] == 17
    seven = mz.run("sonnet", truth, client=client(set(picked[:7])))
    assert seven["prices_not_recalled"] == 53 and not seven["passes"]
    assert (mz.PRICE_PASS, mz.EPS_PASS, mz.PRICE_MISS, mz.EPS_MISS, mz.NAMES, len(mz.DAYS)) == (54, 18, 0.10, 0.05, 20, 3)
    assert all("2026-08-01" <= d <= "2026-11-27" for d in mz.DAYS) and settings.PROMPT_VERSION == "v1"
