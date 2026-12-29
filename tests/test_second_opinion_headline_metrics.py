"""Headline metrics (BUILD-SPEC.md 4.6): the keep rule and the "not found in this one" sentence."""

from second_opinion import gates, numbers, pack, paths, words
from tests.so_fakes import AS_OF, TICKER, night

SM = {"S03": {"text": "Adjusted EBITDA and free cash flow both rose in the quarter.", "speaker": "management_mdna"},
      "S05": {"text": "Production volumes were flat. Free Cash Flow was strong.", "speaker": "earnings_release"},
      "S12": {"text": "Realized price per barrel may fall.", "speaker": "risk_factors"}}


def test_a_name_is_kept_only_when_it_is_in_the_release_or_mdna_word_for_word():
    names = ["free cash flow", "Production Volumes", "realized price per barrel", "adjusted ebitda", "net debt", "free cash flow"]
    assert gates.headline_metrics(names, SM) == ["free cash flow", "Production Volumes", "adjusted ebitda"]
    assert gates.headline_metrics([], SM) == [] and gates.headline_metrics(None, SM) == []


def test_the_sentence_lists_exactly_the_earlier_names_now_missing():
    earlier = ["free cash flow", "realized price per barrel", "net debt"]
    dropped = gates.metrics_dropped(earlier, SM)
    assert dropped == ["realized price per barrel", "net debt"]
    sentence = gates.metrics_sentence(dropped)
    assert sentence == ("Measures stressed in the earlier release or MD&A and not found in this one: "
                        "realized price per barrel, net debt.")
    assert not words.find_banned(sentence) and numbers.check(sentence, "").ok
    assert gates.metrics_sentence([]) is None and gates.metrics_dropped(["free cash flow"], SM) == []


def _build(tmp_path, monkeypatch, mode, previous):
    client, _http, kw = night(tmp_path)
    monkeypatch.setattr(paths, "SHARED_ROOT", kw.pop("root"))
    return pack.build_full(TICKER, AS_OF, mode, client=client, previous_metrics=previous, **kw)


def test_the_sentence_joins_the_what_changed_source_of_a_top25_pack(tmp_path, monkeypatch):
    plain = _build(tmp_path / "a", monkeypatch, "top25", None)
    assert plain.metrics_dropped == [] and "not found in this one" not in plain.pack.text
    release = next(s for s in plain.pack.source_map.values() if s["speaker"] == "earnings_release")["text"]
    present = next(w for w in ("net income for common stock", "net income") if w in release.lower())
    b = _build(tmp_path / "b", monkeypatch, "top25", [present, "realized price per barrel"])
    assert b.metrics_dropped == ["realized price per barrel"]
    changed = next(s for s in b.pack.source_map.values() if s["kind"] == "text_change")
    assert changed["text"].endswith("not found in this one: realized price per barrel.")
    assert changed["text"].startswith(plain.text_change_line) and b.vintage == plain.vintage


def test_nothing_in_filings_only_mode(tmp_path, monkeypatch):
    b = _build(tmp_path, monkeypatch, "filings_only", ["realized price per barrel"])
    assert b.metrics_dropped == [] and "not found in this one" not in b.pack.text
