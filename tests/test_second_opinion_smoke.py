"""The one-call smoke path on fakes: a fake SEC night and a fake model (milestone 3)."""

import json

import pytest

from second_opinion import llm, pack, paths, prompting, settings, smoke
from tests.so_fakes import AS_OF, TICKER, night


@pytest.fixture()
def built(tmp_path, monkeypatch):
    client, _http, kw = night(tmp_path)
    monkeypatch.setattr(paths, "SHARED_ROOT", kw.pop("root"))
    kw["client"] = client
    return pack.build_full(TICKER, AS_OF, "top25", **kw), kw


def _mdna(b):
    sid, src = next((k, v) for k, v in b.pack.source_map.items() if v["speaker"] == "management_mdna")
    words = src["text"].split("[[GAP]]")[0].split()
    return sid, src, " ".join(words[:12])


def test_smoke_makes_one_call_and_gates_each_finding(built, tmp_path):
    b, kw = built
    sid, src, quote = _mdna(b)
    assert src["text"].find(quote) >= 0 and len(quote) >= 20
    answer = {"lens": "business_quality", "cannot_assess": False, "not_covered": ["segment margins"],
              "headline_metrics": ["backlog"],
              "findings": [
                  {"finding": "Management describes the period's results.", "quote": quote, "source_id": sid,
                   "speaker": "management_mdna", "entity": "company", "leans": "mixed"},
                  {"finding": "Revenue grew 87.5% in the period.", "quote": quote, "source_id": sid,
                   "speaker": "risk_factors", "entity": "company", "leans": "strength"},
                  {"finding": "A fine thing to buy.", "quote": "words that are nowhere in the filing at all",
                   "source_id": sid, "speaker": "management_mdna", "entity": "company", "leans": "strength"},
                  {"finding": "Nothing.", "quote": quote, "source_id": "S77", "speaker": "other",
                   "entity": "company", "leans": "mixed"}]}
    fake = llm.FakeClient({("lens", TICKER, 1): answer})
    report = smoke.run(TICKER, as_of=AS_OF, client=fake, run_dir=tmp_path / "run", build_kwargs=kw)
    assert len(fake.calls) == 1
    sent = fake.calls[0]
    assert sent["model_alias"] == settings.MODEL_ALIASES["lens"] and sent["effort"] == settings.EFFORT["lens"]
    assert sent["system_prompt_path"].endswith("lens_system.txt") and sent["schema"] == prompting.schema("lens")
    assert sent["user_text"].startswith(b.pack.text) and '<lens name="business_quality">' in sent["user_text"]
    assert sent["timeout_s"] == settings.CALL_TIMEOUT_S
    one, two, three, four = report["findings"]
    assert one["quote_ok"] and one["speaker_ok"] and one["numbers_ok"] and not one["words_hits"]
    assert two["quote_ok"] and not two["speaker_ok"] and not two["numbers_ok"] and two["numbers_unmatched"]
    assert not three["quote_ok"] and three["quote_reason"] == "not_found" and three["words_hits"] == ["buy"]
    assert not four["quote_ok"] and four["quote_reason"] == "unknown_source"
    assert report["ok"] and report["passed"] == 1 and report["validation_error"] is None
    assert report["headline_metrics"] == ["backlog"] and ["findings[2].finding", "buy"] in report["words_hits"]
    assert json.loads((tmp_path / "run" / "smoke.json").read_text(encoding="utf-8"))["passed"] == 1


def test_smoke_reports_a_breach_and_a_failed_call(built, tmp_path):
    _b, kw = built
    bad = {"lens": "risks_red_flags", "cannot_assess": True, "findings": [], "not_covered": [],
           "headline_metrics": []}
    report = smoke.run(TICKER, as_of=AS_OF, client=llm.FakeClient({("lens", TICKER, 1): bad}), build_kwargs=kw)
    assert report["validation_error"] == ["answer: lens must be business_quality"]
    failed = llm.CallResult(ok=False, structured=None, failure="timeout", model_observed=None)
    report = smoke.run(TICKER, as_of=AS_OF, client=llm.FakeClient({("lens", TICKER, 1): failed}), build_kwargs=kw)
    assert not report["ok"] and report["failure"] == "timeout" and report["findings"] == []
    with pytest.raises(llm.AuthProblem):
        smoke.run(TICKER, as_of=AS_OF, client=llm.FakeClient({("lens", TICKER, 1): llm.AuthProblem("lens")}),
                  build_kwargs=kw)
