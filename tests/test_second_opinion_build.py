"""``pack.build`` over one whole fixture night (plan/second-opinion/BUILD-ORDER.md milestone 2).

A fake SEC answers every request; nothing here touches the network, the clock or the real cache.
"""

import json

import pytest

from second_opinion import __main__ as cli
from second_opinion import edgar, extract, pack, paths, quotes
from tests.so_fakes import AS_OF, ARCHIVE, CIK, TICKER, night, night_pages


@pytest.fixture()
def run(tmp_path, monkeypatch):
    def go(mode="top25", pages=None, **over):
        client, http, kw = night(tmp_path, pages)
        monkeypatch.setattr(paths, "SHARED_ROOT", kw.pop("root"))
        kw.update(over)
        return pack.build_full(TICKER, AS_OF, mode, client=client, **kw), http, client
    return go


def _labels(b):
    return [m["label"] for m in b.pack.source_map.values()]


def test_one_night_builds_the_whole_pack(run):
    b, http, client = run()
    labels = _labels(b)
    assert labels[0] == "Computed facts" and labels[1] == "What changed vs a year earlier"
    for want in ("10-Q filed Nov 5, 2026, Part I Item 2", "8-K filed Nov 4, 2026, Exhibit 99.1 (earnings release)",
                 "8-K filed Nov 4, 2026, Exhibit 99.2 (prepared remarks)", "10-K filed Feb 19, 2026, Item 7",
                 "10-K filed Feb 19, 2026, Item 9A", "10-K filed Feb 19, 2026, Item 3", "10-K filed Feb 19, 2026, Item 1",
                 "10-K filed Feb 19, 2026, Item 1A (new or changed)", "Insider transactions"):
        assert want in labels, want
    assert b.pack.ticker == TICKER and b.company == "Northfield Power Holdings" and b.sector == "Utilities"
    assert b.pack.text.startswith("<evidence_pack") and b.pack.chars == len(b.pack.text)
    assert b.statuses["10-K Item 7"] == b.statuses["10-Q Part I Item 2"] == b.statuses["Release"] == "ok"
    assert b.statuses["10-Q Part II Item 1A"] == "pointer"
    # Every source's text is quotable as it stands in the pack.
    for m in b.pack.source_map.values():
        first = m["text"].split("\n\n")[0][:120]
        assert quotes.verify(first, m["text"]).ok or len(first.split()) < 8
    # Registrants come from the scored filing's own headers page.
    assert b.registrants == ["Northfield Power Holdings, Inc.", "Northfield Power Company of New York, Inc."]
    assert b.pack.combined_filer is True
    # Prepared remarks: found by its description, cut before the question-and-answer part.
    assert b.prepared["exhibit"] == "99.2" and b.prepared["matched_on"] == "description" and b.has_release
    remarks = next(m["text"] for m in b.pack.source_map.values() if "prepared remarks" in m["label"])
    assert "remark259" in remarks and "Analyst" not in remarks and "answer0" not in remarks
    # The text-change line: the fixture 10-Ks carry no bold risk headings, so the paragraph marks stand in.
    assert b.text_change.form == "10-Q" and b.text_change.comp_accession == "0000111111-25-000048"
    assert 0.9 < b.text_change.cos_tf_doc < 1.0 and b.text_change.rf_10q_updated is False
    assert b.text_change.rf_basis == "paragraphs" and b.text_change.rf_added == 1
    assert b.text_change_line.startswith("What changed, 10-Q for the quarter ended 2026-09-30 against the same quarter")
    assert "code: Item 1A headings not parsed; paragraph marks used" in b.pack.data_gaps
    # Flags: hard ones first; the regulator scan is found and kept off the pack.
    codes = [f["code"] for f in b.flags]
    assert codes[:2] == ["restatement", "late_filing"]
    assert {"officer_change", "sec_comment_letters", "regulator_event"} <= set(codes)
    assert next(f for f in b.flags if f["code"] == "late_filing")["detail"] == {"reason_class": "accounting_or_audit"}
    assert all(f["url"].startswith(ARCHIVE) and f["url"].endswith("-index.htm") for f in b.flags if f["accession"])
    assert "warning letter" not in b.pack.text.split("<code_flags>")[1]
    assert "F1: Non-reliance on earlier financial statements (8-K Item 4.02), filed 2025-12-15." in b.pack.text
    assert b.flags_checked == {"restatement": "checked", "late_filing": "checked", "going_concern": "checked",
                               "material_weakness": "checked"}
    # The vintage is the material accessions and the extractor version; code gaps all carry the prefix.
    assert "0000111111-26-000048" in b.material and "0000111111-26-000007" in b.material
    assert b.vintage == pack.vintage(b.material) and len(b.vintage) == 12
    assert all(g.startswith("code: ") for g in b.pack.data_gaps)
    assert b.sizes["10-K Item 7"] > 2000 and b.stopped_early is None
    assert pack.build(TICKER, AS_OF, "top25", client=client, published=b.pack and __import__(
        "tests.so_fakes", fromlist=["PUBLISHED"]).PUBLISHED).text.startswith("<evidence_pack")


def test_a_second_build_asks_sec_for_nothing(run, tmp_path):
    b1, http, client = run()
    asked = len(http.calls)
    assert asked == client.requests and client.archive_requests == asked - 1
    assert len(set(http.calls)) == asked                               # nothing fetched twice in one build
    b2, http2, client2 = run()
    assert client2.requests == 0 and http2.calls == []                 # every document, list and result is cached
    assert b2.pack.text == b1.pack.text and b2.vintage == b1.vintage and b2.flags == b1.flags
    assert b2.text_change == b1.text_change and b2.prepared == b1.prepared
    cache = tmp_path / "cache"
    assert not list(cache.rglob("*.tmp"))
    assert all(p.suffix == ".gz" for p in (cache / "docs").rglob("*") if p.is_file())      # raw filings stay compressed
    text = next((cache / "text").rglob(f"*__x{extract.EXTRACTOR_VERSION}.json"))
    assert json.loads(text.read_text(encoding="utf-8"))["extractor_version"] == extract.EXTRACTOR_VERSION
    # Only what a rule needs was read: the old 8.01 8-K and the 4.02 8-K's text were never asked for.
    assert not [u for u in http.calls if u.endswith(("k801.htm", "k402.htm", "ka.htm", "q2.htm", "reply.htm"))]


def test_a_missing_document_is_a_gap_not_a_failure(run):
    pages = night_pages()
    del pages[ARCHIVE + "000011111126000007/primary.htm"]              # the 10-K: a 404
    b, http, client = run(pages=pages)
    assert "code: the 10-K filed 2026-02-19 could not be fetched" in b.pack.data_gaps
    assert b.statuses["10-K Item 7"] == "not_fetched" and b.statuses["10-Q Part I Item 2"] == "ok"
    assert not [x for x in _labels(b) if x.startswith("10-K")] and "10-Q filed Nov 5, 2026, Part I Item 2" in _labels(b)
    assert b.flags_checked["going_concern"] == "not_checked" and b.flags_checked["material_weakness"] == "not_checked"
    assert client.not_found and b.stopped_early is None


def test_a_refusal_stops_the_night_and_caches_no_answer(run, tmp_path):
    pages = night_pages()
    pages[ARCHIVE + "000011111126000048/q3.htm"] = 403
    client, http, kw = night(tmp_path, pages)
    client._time_left = lambda: 0                                      # no pause: stop at once
    paths_root = kw.pop("root")
    import second_opinion.paths as p
    old, p.SHARED_ROOT = p.SHARED_ROOT, paths_root
    try:
        b = pack.build_full(TICKER, AS_OF, "top25", client=client, **kw)
    finally:
        p.SHARED_ROOT = old
    assert b.stopped_early == "sec_refused" and client.stopped
    asked = len(http.calls)
    assert http.calls.count(ARCHIVE + "000011111126000048/q3.htm") == 1 and asked <= 4
    cache = tmp_path / "cache"
    for folder in ("text_change", "prepared", "flag_text"):            # an unfetched answer is never stored as an answer
        assert not list((cache / folder).glob("*.json")) if (cache / folder).exists() else True
    assert b.pack.text.startswith("<evidence_pack")                    # what was in hand is still a pack


def test_no_filing_list_is_a_code_gap(run):
    pages = night_pages()
    del pages[f"https://data.sec.gov/submissions/CIK{CIK:010d}.json"]
    b, http, client = run(pages=pages)
    assert "code: SEC filing list not available for this company" in b.pack.data_gaps
    assert _labels(b) == ["Computed facts", "Insider transactions"] and b.flags == [] and b.vintage
    assert b.flags_checked["restatement"] == "not_checked"


def test_fetch_command_measures_and_reports(tmp_path, monkeypatch, capsys):
    client, http, kw = night(tmp_path)
    root = kw.pop("root")
    monkeypatch.setattr(paths, "SHARED_ROOT", root)
    monkeypatch.setattr(paths, "MEASUREMENTS_DIR", tmp_path / "measurements")
    (root / "dashboard_data.js").write_text("window.SCREENER_DATA = " + json.dumps(kw["published"]) + ";",
                                            encoding="utf-8")
    monkeypatch.setattr(edgar, "Client", lambda **k: client)
    assert cli.main(["fetch", "--top", "1", "--measure"]) == 0
    out = capsys.readouterr().out
    assert f"{TICKER} " in out and "10-K Item 7" in out and "requests:" in out
    assert "Item 1A headings fell back to paragraph marks: 1 of 1" in out
    assert "prepared-remarks exhibit with readable text: 1 of 1" in out
    rec = json.loads(next((tmp_path / "measurements").glob("section-sizes-*.json")).read_text(encoding="utf-8"))
    assert rec["tickers"] == [TICKER] and rec["kinds"]["10-K Item 7"]["n"] == 1
    assert rec["kinds"]["10-K Item 7"]["median"] == rec["kinds"]["10-K Item 7"]["p90"] > 2000
    assert rec["missing"]["10-K Item 7"] == [] and rec["requests"] == client.requests
    assert rec["industry"] == {TICKER: ["natural gas", "purchased power"]} and rec["stopped_early"] is None
    assert "@" not in out and "@" not in json.dumps(rec)               # the SEC identity is never printed or stored
    # A refusal ends the command with its own exit code.
    client.stopped = client.refused = True
    assert cli.main(["fetch", "--tickers", TICKER]) == 4
