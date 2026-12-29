"""The SEC layer (plan/second-opinion/BUILD-SPEC.md 4.1-4.2), on fakes: no network, no real clock."""

import gzip
from datetime import datetime, timezone

import pytest

from second_opinion import edgar, settings
from tests.so_fakes import AS_OF, CIK, FIX, ROWS, Clock, FakeHttp, headers_page, page, para, submissions

NOW = datetime(2026, 12, 29, 20, 0, tzinfo=timezone.utc)
A = "https://www.sec.gov/Archives/edgar/data/111111/"


def _client(tmp_path, pages=None, **kw):
    clock = Clock()
    http = FakeHttp(pages)
    c = edgar.Client(http, cache_dir=tmp_path / "cache", clock=clock.now, sleep=clock.sleep, now=lambda: NOW, **kw)
    return c, http, clock


def _sel(as_of=AS_OF, rows=ROWS):
    return edgar.select(edgar.filings(submissions(rows)), as_of)


def test_picks_latest_original_10k_10q_and_202_release():
    fl = edgar.filings(submissions())
    assert len(fl) == len(ROWS) and fl[1]["items"] == ["7.01", "9.01"] and fl[0]["items"] == []
    s = _sel()
    assert s.tenk["accession"] == "0000111111-26-000007"            # the original, not the 10-K/A
    assert s.tenk_amended == "2026-03-20"                           # recorded as information only
    assert s.prior_tenk["accession"] == "0000111111-25-000007"
    assert s.tenq["accession"] == "0000111111-26-000048"
    assert s.release["accession"] == "0000111111-26-000047"
    assert [f["accession"][-9:] for f in s.eightks] == ["26-000055", "26-000052", "26-000047", "26-000035",
                                                        "25-000070"]           # 24 months: the 2024 one is out
    assert [f["form"] for f in s.nts] == ["NT 10-Q"] and len(s.uploads) == 1 and len(s.corresp) == 1
    assert s.data_gaps == []
    # The as-of cut: on 2026-08-07 the newest 10-Q is the second quarter's and there is no release yet.
    early = _sel("2026-08-07")
    assert early.tenq["accession"] == "0000111111-26-000030" and early.release is None
    assert early.nts == [] and early.tenk["accession"] == "0000111111-26-000007"
    # An acceptance-time cut on the filing day itself: accepted 16:15 UTC.
    assert _sel(datetime(2026, 11, 5, 12, 0, tzinfo=timezone.utc)).tenq["accession"] == "0000111111-26-000030"
    assert _sel(datetime(2026, 11, 5, 17, 0, tzinfo=timezone.utc)).tenq["accession"] == "0000111111-26-000048"
    # A 10-Q filed before the latest 10-K is not "the latest 10-Q".
    assert _sel("2026-03-01").tenq is None
    assert edgar.select([], AS_OF).tenk is None


def test_ex991_found_from_index_headers():
    text = (FIX / "headers" / "0000111111-26-000007-index-headers.html").read_text(encoding="utf-8")
    h = edgar.parse_headers(text)
    assert [(d["type"], d["filename"]) for d in h["documents"]] == [("10-K", "primary.htm"), ("EX-99.1", "ex991.htm")]
    assert edgar.release_exhibit(h["documents"])["filename"] == "ex991.htm"
    assert edgar.release_exhibit([{"type": "EX-99", "filename": "pr.htm", "description": ""}])["filename"] == "pr.htm"
    assert edgar.release_exhibit([{"type": "EX-31.1", "filename": "c.htm", "description": ""}]) is None
    assert edgar.parse_headers(None) == {"ciks": [], "names": [], "documents": []}
    assert edgar.headers_url(CIK, "0000111111-26-000007") == A + "000011111126000007/0000111111-26-000007-index-headers.html"
    assert edgar.document_url("0000111111", "0000111111-26-000007", "primary.htm") == A + "000011111126000007/primary.htm"


def test_combined_filer_from_registrants():
    text = (FIX / "headers" / "0000111111-26-000007-index-headers.html").read_text(encoding="utf-8")
    h = edgar.parse_headers(text)
    assert h["ciks"] == [111111, 222222]
    assert h["names"] == ["Northfield Power Holdings, Inc.", "Northfield Power Company of New York, Inc."]
    one = edgar.parse_headers(headers_page([("10-Q", "q3.htm", "10-Q")]))      # EDGAR's tagged form of the page
    assert one["ciks"] == [CIK] and one["names"] == ["Northfield Power Holdings, Inc."]


def test_archive_requests_are_paced(tmp_path):
    pages = {A + f"00001111112600000{n}/d.htm": "x" for n in range(1, 5)}
    pages["https://data.sec.gov/submissions/CIK0000111111.json"] = '{"filings": {"recent": {}}}'
    c, http, clock = _client(tmp_path, pages)
    times = []
    for url in list(pages)[:4]:
        c.get_text(url)
        times.append(clock.t)
    assert [b - a for a, b in zip(times, times[1:])] == [settings.SEC_ARCHIVE_MIN_INTERVAL_S] * 3
    assert all(b - a >= 1.0 for a, b in zip(times, times[1:]))
    before = len(clock.sleeps)
    c.submissions(CIK)                                   # data.sec.gov keeps the client's own floor
    assert len(clock.sleeps) == before and c.archive_requests == 4 and c.requests == 5
    clock.t += 5                                         # time has passed on its own: no extra wait
    c.get_text(list(pages)[0])
    assert len(clock.sleeps) == before


def test_403_pauses_once_then_stops_sec_traffic(tmp_path):
    bad, other = A + "000011111126000048/q3.htm", A + "000011111126000007/primary.htm"
    c, http, clock = _client(tmp_path, {bad: 403, other: "<p>fine</p>"})
    assert c.document(CIK, "0000111111-26-000048", "q3.htm") is None
    assert clock.sleeps.count(settings.SEC_REFUSAL_PAUSE_S) == 1             # one pause, one retry
    assert http.calls == [bad, bad] and c.refused and c.stopped and c.stopped_early == "sec_refused"
    assert c.document(CIK, "0000111111-26-000007", "primary.htm") is None    # never asked
    assert c.submissions(CIK) is None and c.headers(CIK, "0000111111-26-000007") is None
    assert http.calls == [bad, bad]                                           # never a loop
    with pytest.raises(edgar.SecRefused):
        c.get_text(other)
    # A refusal that clears after the pause is one pause and no stop.
    c, http, clock = _client(tmp_path / "b", {bad: [403, "<p>back</p>"], other: 403})
    assert c.document(CIK, "0000111111-26-000048", "q3.htm") == "<p>back</p>"
    assert c.refused and not c.stopped and clock.sleeps.count(600) == 1
    assert c.document(CIK, "0000111111-26-000007", "primary.htm") is None    # the second refusal: no second pause
    assert c.stopped and clock.sleeps.count(600) == 1
    # With under twenty minutes of the night left there is no pause at all.
    c, http, clock = _client(tmp_path / "c", {bad: 429}, time_left=lambda: 600)
    assert c.document(CIK, "0000111111-26-000048", "q3.htm") is None
    assert c.stopped and 600 not in clock.sleeps and http.calls == [bad]
    # A 404 is skipped and logged; a server error is a missing document; neither stops anything.
    c, http, clock = _client(tmp_path / "d", {other: 500})
    assert c.document(CIK, "0000111111-26-000048", "q3.htm") is None and c.not_found == [bad]
    assert c.document(CIK, "0000111111-26-000007", "primary.htm") is None and c.failed == [other]
    assert not c.refused and not c.stopped and c.stopped_early is None


def test_no_identity_means_no_request(tmp_path, monkeypatch):
    import insider_activity
    monkeypatch.setattr(edgar, "user_agent", lambda: None)
    monkeypatch.setattr(insider_activity, "Edgar", lambda *a, **k: pytest.fail("a client was built with no identity"))
    c = edgar.Client(cache_dir=tmp_path / "cache", now=lambda: NOW)
    assert c.identity_missing and c.http is None and c.stopped_early == "sec_identity_missing"
    assert c.submissions(CIK) is None and c.document(CIK, "0000111111-26-000007", "primary.htm") is None
    assert c.headers(CIK, "0000111111-26-000007") is None and c.requests == 0
    # The identity itself: an address-less string is no identity.
    monkeypatch.undo()
    monkeypatch.setattr(insider_activity, "user_agent", lambda: None)
    monkeypatch.setattr(edgar.paths, "SHARED_ROOT", tmp_path)
    assert edgar.user_agent() is None
    (tmp_path / "data" / "sec").mkdir(parents=True)
    (tmp_path / "data" / "sec" / "user_agent.txt").write_text("research no address", encoding="utf-8")
    assert edgar.user_agent() is None


def test_cache_by_accession_is_reused(tmp_path):
    url = A + "000011111126000007/primary.htm"
    hdr = edgar.headers_url(CIK, "0000111111-26-000007")
    sub = "https://data.sec.gov/submissions/CIK0000111111.json"
    import json
    c, http, clock = _client(tmp_path, {url: "<p>caf\u00e9 \u2019</p>", hdr: "headers", sub: json.dumps(submissions())})
    assert c.document(CIK, "0000111111-26-000007", "primary.htm") == "<p>caf\u00e9 \u2019</p>"
    assert c.document(CIK, "0000111111-26-000007", "primary.htm") == "<p>caf\u00e9 \u2019</p>"
    assert c.headers(CIK, "0000111111-26-000007") == c.headers(CIK, "0000111111-26-000007") == "headers"
    assert c.submissions(CIK)["name"] and c.submissions(CIK)["name"]
    assert http.calls == [url, hdr, sub]
    stored = tmp_path / "cache" / "docs" / "111111" / "000011111126000007" / "primary.htm.gz"
    assert gzip.decompress(stored.read_bytes()).decode("utf-8") == "<p>caf\u00e9 \u2019</p>"     # kept compressed
    assert not list((tmp_path / "cache").rglob("*.tmp"))
    # A second client the same night reuses all three; one a day later refetches only the filing list.
    c2 = edgar.Client(FakeHttp(), cache_dir=tmp_path / "cache", now=lambda: NOW)
    assert c2.document(CIK, "0000111111-26-000007", "primary.htm") and c2.submissions(CIK)["name"]
    assert c2.requests == 0
    later = FakeHttp({sub: json.dumps(submissions(name="Renamed"))})
    c3 = edgar.Client(later, cache_dir=tmp_path / "cache", now=lambda: NOW.replace(day=30))
    assert c3.submissions(CIK)["name"] == "Renamed" and later.calls == [sub]
    # A Windows-1252 body (EDGAR sends no charset) is read as what it is, not as Latin-1.
    raw = type("R", (), {"text": "wrong", "content": "the company\u2019s".encode("cp1252")})()
    assert edgar._body(raw) == "the company\u2019s"


def test_comparison_filing_is_same_quarter_a_year_earlier():
    s = _sel()
    assert s.comparison_tenq["accession"] == "0000111111-25-000048"         # report date 2025-09-30
    assert s.comparison_tenq["form"] == "10-Q"
    q2 = _sel("2026-08-07")
    assert q2.comparison_tenq is None and q2.data_gaps == [edgar.NO_COMPARISON]   # no 10-Q for 2025-06-30
    # Twenty days either side of a year counts; a 10-Q/A never does.
    rows = [r for r in ROWS if r[0] != "0000111111-25-000048"]
    near = rows + [("0000111111-25-000049", "10-Q", "2025-11-20", "2025-10-18", "", "q.htm")]
    assert _sel(rows=near).comparison_tenq["accession"] == "0000111111-25-000049"
    far = rows + [("0000111111-25-000049", "10-Q", "2025-11-30", "2025-10-25", "", "q.htm")]
    assert _sel(rows=far).comparison_tenq is None
    amended = rows + [("0000111111-25-000049", "10-Q/A", "2025-11-20", "2025-09-30", "", "q.htm")]
    assert _sel(rows=amended).comparison_tenq is None
    # With no 10-Q after the 10-K, the 10-K is the scored filing and its comparison is last year's.
    assert _sel("2026-03-01").data_gaps == []
    only = [r for r in ROWS if r[1] != "10-K" or r[2] > "2026"]
    assert edgar.NO_COMPARISON in _sel("2026-03-01", rows=only).data_gaps


def test_prepared_remarks_exhibit_found_and_qa_cut():
    remarks = ("Prepared remarks of the Chief Financial Officer\n\n" + para(260, "word")
               + "\n\nQuestion-and-Answer Session\n\nAnalyst: what about next year? " + para(50, "answer"))
    docs = [{"type": "8-K", "filename": "k202.htm", "description": "8-K"},
            {"type": "EX-99.1", "filename": "ex991.htm", "description": "PRESS RELEASE"},
            {"type": "EX-99.2", "filename": "ex992.htm", "description": "CFO Commentary"},
            {"type": "EX-99.3", "filename": "slides.htm", "description": "Supplemental slides"}]
    texts = {"ex992.htm": remarks, "slides.htm": "Slide 1"}
    asked = []

    def read(name):
        asked.append(name)
        return texts.get(name)
    got, gaps = edgar.prepared_remarks(docs, read)
    assert got["exhibit"] == "99.2" and got["matched_on"] == "description" and gaps == []
    assert got["text"].endswith("word259") and "Analyst" not in got["text"] and "answer0" not in got["text"]
    assert got["qa_cut_at"] == remarks.index("Question-and-Answer") and got["chars"] == len(got["text"])
    assert asked == ["ex992.htm"]                                   # the release itself is never re-read here
    # The image-only exhibit: matched by its description, under 1,000 characters of text.
    got, gaps = edgar.prepared_remarks([docs[1], docs[3]], read)
    assert got is None and gaps == [edgar.NO_READABLE_EXHIBIT]
    got, gaps = edgar.prepared_remarks([docs[1], {"type": "EX-99.2", "filename": "deck.pdf",
                                                  "description": "Shareholder letter"}], read)
    assert got is None and gaps == [edgar.NO_READABLE_EXHIBIT]
    # Matched on its own first 2,000 characters when the description says nothing.
    plain = dict(docs[2], description="EX-99.2")
    got, _ = edgar.prepared_remarks([docs[1], plain], lambda n: "Letter to Shareholders\n\n" + para(300, "w"))
    assert got["matched_on"] == "text" and got["qa_cut_at"] is None
    # Nothing matches without the pattern, and nothing before EX-99.1 is looked at.
    got, gaps = edgar.prepared_remarks([docs[1], plain], lambda n: "Financial tables " + para(300, "w"))
    assert got is None and gaps == []
    assert edgar.prepared_remarks([docs[2], docs[1]], read) == (None, [])
    assert edgar.cut_qa("Remarks\nQ&A\nmore") == ("Remarks", 8) and edgar.cut_qa("the q&a went well") == ("the q&a went well", None)


def test_cik_lookup_normalises_the_ticker(tmp_path):
    import json
    d = tmp_path / "data" / "universe_history"
    d.mkdir(parents=True)
    (d / "ticker_ciks.json").write_text(json.dumps({"ciks": {"BRK-B": 1067983, "NFP": CIK}}), encoding="utf-8")
    assert edgar.cik_for("brk.b", root=tmp_path) == 1067983 and edgar.cik_for("NFP", root=tmp_path) == CIK
    assert edgar.normalise("brk.b") == "BRK-B" and edgar.nodash("0000111111-26-000007") == "000011111126000007"
    assert page("x") == "<html><body><p>x</p></body></html>"
