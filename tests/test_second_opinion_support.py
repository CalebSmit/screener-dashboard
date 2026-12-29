"""The support mapping (BUILD-SPEC.md 8.5), on the fake night's pack and a fake model."""

import re

import pytest

from second_opinion import llm, stages
from tests import so_read
from tests.so_fakes import TICKER


@pytest.fixture()
def b(tmp_path, monkeypatch):
    return so_read.build(tmp_path, monkeypatch)


def claims_by_check(client, label):
    """``{check id: claim text}`` of one support call, as sent."""
    text = so_read.sent(client, label)["user_text"]
    return dict(re.findall(r'<item check_id="(C\d+)">.*?<claim>(.*?)</claim>', text, re.S))


def read(b, over=None, **more):
    client = so_read.fake(b, over, **more)
    return client, stages.full_read(b, client, concurrency=1)


def test_points_and_findings_get_separate_calls_shuffled_and_unlabelled(b):
    client, out = read(b)
    assert so_read.labels(client).count("support.points") == 1 and so_read.labels(client).count("support.findings") == 1
    for label, n in (("support.points", 6), ("support.findings", 6)):
        text = so_read.sent(client, label)["user_text"]
        assert len(claims_by_check(client, label)) == n and text.count("<passage ") == n
        mine = so_read.own_words(text)                       # a filing may say "customers bear the cost"
        assert "bull" not in mine and "bear" not in mine and "side=" not in text
        assert "lens=" not in text and "<falsifier" not in text
        first = re.search(r'<passage source_id="(S\d\d)"[^>]*>\n(.*?)\n</passage>', text, re.S)
        assert first.group(2) == b.pack.source_map[first.group(1)]["text"]          # the whole source, as in the pack
    claims = list(claims_by_check(client, "support.points").values())
    in_order = [p["claim"] for side in ("bull", "bear") for p in so_read.advocate_answer(b, side)["points"]]
    assert sorted(claims) == sorted(in_order) and claims != in_order                # shuffled, by a fixed seed
    assert out["measures"]["support"]["points"] == {"yes": 6, "partly": 0, "no": 0, "total": 6}


def test_no_is_dropped_and_a_missing_check_counts_as_no(b):
    client, out = read(b, {"support.points": so_read.support_answer(6, {"C2": "no"})})
    sent = claims_by_check(client, "support.points")
    shown = [p["claim"] for side in ("bull", "bear") for p in out["entry"][side]]
    assert sent["C2"] not in shown and len(shown) == 5
    r = stages.Reader(b, llm.FakeClient({("support.points", TICKER, 1): so_read.support_answer(2)}))
    items = [{"source_id": "S03", "entity": "company", "claim": f"claim {i}", "quote": "q"} for i in range(2)]
    r.call = lambda *a, **k: {"checks": so_read.support_answer(1)["checks"]}       # the model answered one of two
    got = r._support_call("points", items)
    assert sorted(v["support"] for v in got.values()) == ["no", "yes"]


def test_partly_is_rechecked_once_and_kept_only_on_yes_or_partly(b):
    over = {"support.points": so_read.support_answer(6, {"C1": "partly", "C3": "partly"}),
            "support.findings": so_read.support_answer(6, {"C4": "partly"}),
            "support.recheck": so_read.support_answer(3, {"C1": "no", "C2": "partly"})}
    client, out = read(b, over)
    assert so_read.labels(client).count("support.recheck") == 1                    # one call for the name
    recheck = claims_by_check(client, "support.recheck")
    assert len(recheck) == 3
    shown = {p["claim"]: p for side in ("bull", "bear") for p in out["entry"][side]}
    assert recheck["C1"] not in shown                                              # the second look refused it
    kept = [p for p in shown.values() if p["support"] == "partly"]
    assert kept and all(p["issues"] == ["overstates"] for p in kept)               # kept as partly, with its issues
    assert out["measures"]["support"]["recheck"] == {"sent": 3, "dropped": 1}
    assert len(shown) == 5 and sum(1 for p in shown.values() if p["support"] == "yes") == 4 or len(kept) == 2


def test_a_partly_point_cannot_decide_a_score(b):
    levels = {f"C{i}": "partly" for i in range(1, 7)}
    over = {"support.points": so_read.support_answer(6, levels), "support.recheck": so_read.support_answer(6, levels)}
    _client, out = read(b, over)
    entry = out["entry"]
    assert all(d["status"] == "cannot_assess" for d in entry["dimensions"].values())
    assert entry["q"] is None and entry["places"] == 0 and entry["state"] == "read"
    assert all(d["stated"] == ["0", "0"] for d in entry["dimensions"].values())    # what the judge wrote is still logged


def test_at_most_ten_points_and_twenty_four_findings_are_checked():
    assert stages.MAX_POINTS_CHECKED == 10 and stages.MAX_FINDINGS_CHECKED == 24
