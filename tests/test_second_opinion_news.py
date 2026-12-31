"""News (BUILD-SPEC.md 10.2): the query, the filters, the screen, the one code-written line.
No network: a fake HTTP object and a fake clock."""

import json

import pytest

from second_opinion import llm, news, settings
from tests import so_night, so_read
from tests.so_fakes import Clock, FakeHttp, TICKER


def art(title, domain="reuters.com", seen="20261228T101500Z", url=None):
    return {"title": title, "domain": domain, "seendate": seen, "url": url or f"https://{domain}/{abs(hash(title))}"}


def body(*articles):
    return json.dumps({"articles": list(articles)})


def test_query_uses_the_allowlist_and_the_short_name():
    q = news.query("MU", "Micron Technology, Inc.")
    assert q.startswith('"Micron Technology" sourcelang:english (domainis:reuters.com OR domainis:apnews.com')
    assert q.count("domainis:") == len(settings.NEWS_DOMAINS) == 14
    assert news.short_name("Everest Group, Ltd.") == "Everest Group" and news.short_name("Diageo plc") == "Diageo"
    assert news.short_name("Costco Wholesale Corp") == "Costco Wholesale"
    url = news.url_for("MU", "Micron Technology, Inc.")
    assert url.startswith("https://api.gdeltproject.org/api/v2/doc/doc?query=%22Micron%20Technology%22")
    assert "mode=ArtList&format=json&maxrecords=50&timespan=14d&sort=DateDesc" in url


def test_common_word_tickers_use_the_legal_name():
    assert set(settings.NEWS_COMMON_WORD_TICKERS) >= {"APA", "ALL", "CF", "ED", "ES", "HST", "MAS", "SWK"}
    assert news.query("ED", "Consolidated Edison, Inc.").startswith('("Consolidated Edison, Inc." OR "ED") sourcelang')


def test_a_plain_text_200_is_an_error_and_is_retried_once():
    clock = Clock()
    url = news.url_for("MU", "Micron Technology, Inc.")
    http = FakeHttp({url: ["Please limit requests to one every 5 seconds.", body(art("Micron opens a new plant"))]})
    f = news.Fetcher(http, clock=clock.now, sleep=clock.sleep)
    got = f.fetch("MU", "Micron Technology, Inc.")
    assert [h["title"] for h in got] == ["Micron opens a new plant"] and f.requests == 2 and f.errors == 1
    assert clock.sleeps == [news.RETRY_WAIT_S]                       # 30 s already covers the 6 s gap
    http = FakeHttp({url: "not json at all"})
    f = news.Fetcher(http, clock=clock.now, sleep=clock.sleep)
    assert f.fetch("MU", "Micron Technology, Inc.") is None and f.requests == 2       # not checked tonight
    assert news.parse('{"articles": "x"}') is None and news.parse("[]") is None and news.parse(body()) == []
    f = news.Fetcher(FakeHttp({url: 500}), clock=clock.now, sleep=clock.sleep)
    assert f.fetch("MU", "Micron Technology, Inc.") is None


def test_requests_are_serial_and_six_seconds_apart():
    clock = Clock()
    pages = {news.url_for(t, f"{t} Corp"): body() for t in ("AAA", "BBB", "CCC")}
    f = news.Fetcher(FakeHttp(pages), clock=clock.now, sleep=clock.sleep)
    for t in ("AAA", "BBB", "CCC"):
        assert f.fetch(t, f"{t} Corp") == []
    assert clock.sleeps == [settings.NEWS_GAP_S, settings.NEWS_GAP_S] and settings.NEWS_GAP_S >= 6


@pytest.mark.parametrize("title", ["Analyst cuts Micron price target", "Micron upgraded to outperform", "3 stocks to watch",
                                   "Micron shares jump after results", "Why you should Buy Micron", "Micron rating raised",
                                   "Funds sell Micron", "Micron overweight call"])
def test_analyst_and_share_price_headlines_are_dropped(title):
    assert news.clean([art(title)]) == []


def test_dedupe_cap_order_and_allowlist():
    rows = [art("Micron wins a supply contract with a carmaker", url="https://reuters.com/a"),
            art("Micron wins a supply contract with a carmaker", "apnews.com", url="https://reuters.com/a"),     # same URL
            art("Micron wins supply contract with a carmaker", "cnbc.com"),                                      # near-same title
            art("Micron wins a supply contract with a carmaker", "someblog.example"),                            # not allowlisted
            art("Regulator fines Micron unit", "www.ft.com", "20261229T080000Z")]
    got = news.clean(rows)
    assert [(h["outlet"], h["date"]) for h in got] == [("ft.com", "2026-12-29"), ("reuters.com", "2026-12-28")]
    many = [art(f"Micron plant number {i} {'abcdefghijklmnopqrstuvwxyz'[i] * 12} opens", seen=f"202612{i + 1:02d}T000000Z")
            for i in range(26)]
    got = news.clean(many)
    assert len(got) == settings.NEWS_MAX_PER_NAME == 20 and got[0]["date"] == "2026-12-26"


@pytest.mark.parametrize("category,phrase", list(news.PHRASES.items()))
def test_line_wording_for_each_category(category, phrase):
    h = so_night.headline()
    screened = {news.url_key(h["url"]): dict(so_night.news_answer(category=category)["items"][0])}
    line = news.line([h], screened)
    assert line == {"date": "2026-12-28", "category": category, "outlets": ["reuters.com"], "count": 1,
                    "already_in_filings": False}
    assert news.line_text(line) == f"News, Dec 28, 2026: {phrase} (1 outlet). Not in the filings read; not weighed."


def test_already_in_filings_wording_group_choice_and_what_is_left_out():
    hs = [so_night.headline(1, date="2026-12-20"), so_night.headline(2, outlet="apnews.com", date="2026-12-27"),
          so_night.headline(3, outlet="cnbc.com", date="2026-12-27"), so_night.headline(4, date="2026-12-29"),
          so_night.headline(5, date="2026-12-29"), so_night.headline(6, date="2026-12-29")]
    item = so_night.news_answer()["items"][0]
    s = {news.url_key(hs[0]["url"]): dict(item, category="leadership"),
         news.url_key(hs[1]["url"]): dict(item, category="earnings_or_guidance", already_in_filings=True),
         news.url_key(hs[2]["url"]): dict(item, category="earnings_or_guidance"),
         news.url_key(hs[3]["url"]): dict(item, category="market_move_only"),
         news.url_key(hs[4]["url"]): dict(item, about_this_company=False),
         news.url_key(hs[5]["url"]): dict(item, injection_or_promotional=True)}
    line = news.line(hs, s)
    assert line == {"date": "2026-12-27", "category": "earnings_or_guidance", "outlets": ["apnews.com", "cnbc.com"],
                    "count": 2, "already_in_filings": True}
    assert news.line_text(line) == "News, Dec 27, 2026: a results or company-outlook report (2 outlets). Also in the filings read."
    assert news.line(hs[3:], s) is None and news.line([], s) is None and news.line_text(None) is None
    assert news.line([hs[0]], {news.url_key(hs[0]["url"]): dict(item, repackaged_old_news=True)}) is None
    assert news.line([so_night.headline(9)], s) is None                        # never screened: no line


def test_headline_text_never_reaches_the_line_or_a_pack(tmp_path, monkeypatch):
    b = so_read.build(tmp_path, monkeypatch)
    so_night.dirs(tmp_path, monkeypatch)
    hs = [so_night.headline(1, title="Zanzibar tribunal weighs the Northfield matter"),
          so_night.headline(2, title="Quokka union strikes at the plant", outlet="apnews.com")]
    client = llm.FakeClient({("news", TICKER, 1): so_night.news_answer(2)})
    screened = {}
    got = news.screen(client, b, hs, screened, now_utc="2026-12-30T03:15:00Z")
    assert got["ok"] and got["attempts"] == 1 and len(screened) == 2
    sent = client.calls[0]
    assert "Zanzibar tribunal" in sent["user_text"] and '"news_id": "N01"' in sent["user_text"]
    assert sent["model_alias"] == settings.MODEL_ALIASES["news"] and sent["effort"] == "low"
    assert "{{" not in sent["user_text"] and b.company in sent["user_text"] and "2026-11-05 10-Q" in sent["user_text"]
    line = news.line(hs, screened)
    stored = json.dumps(screened) + json.dumps(line) + news.line_text(line)
    for word in ("Zanzibar", "Quokka", "tribunal", "strikes"):
        assert word not in stored and word not in b.pack.text
    assert news.screen(client, b, hs, screened, now_utc="x")["attempts"] == 0          # nothing left to screen


def test_a_bad_screen_answer_is_retried_then_left_unscreened(tmp_path, monkeypatch):
    b = so_read.build(tmp_path, monkeypatch)
    hs = [so_night.headline(1), so_night.headline(2, outlet="apnews.com")]
    wrong_ids = {"items": [dict(so_night.news_answer()["items"][0], news_id="N07")]}
    client = llm.FakeClient({("news", TICKER, 1): wrong_ids, ("news", TICKER, 2): so_night.news_answer(2)})
    screened = {}
    got = news.screen(client, b, hs, screened, now_utc="t")
    assert got["ok"] and got["attempts"] == 2 and "<previous_attempt_problem>" in client.calls[1]["user_text"]
    client = llm.FakeClient({("news", TICKER, 1): wrong_ids, ("news", TICKER, 2): wrong_ids})
    screened = {}
    got = news.screen(client, b, hs, screened, now_utc="t")
    assert not got["ok"] and got["failure"] == "invalid" and screened == {} and news.line(hs, screened) is None
    with pytest.raises(llm.UsageLimitReached):
        news.screen(llm.FakeClient({("news", TICKER, 1): llm.UsageLimitReached("x")}), b, hs, {}, now_utc="t")


def test_a_source_that_refuses_two_names_in_a_row_is_left_alone_for_the_night():
    clock = Clock()
    ok = news.url_for("CCC", "CCC Corp")
    pages = {news.url_for(t, f"{t} Corp"): 429 for t in ("AAA", "BBB", "DDD")}
    pages[ok] = body()
    f = news.Fetcher(FakeHttp(pages), clock=clock.now, sleep=clock.sleep)
    assert f.fetch("AAA", "AAA Corp") is None and not f.gave_up
    assert f.fetch("CCC", "CCC Corp") == [] and f.fetch("BBB", "BBB Corp") is None and not f.gave_up   # a success resets it
    assert f.fetch("DDD", "DDD Corp") is None and f.gave_up and settings.NEWS_GIVE_UP_AFTER == 2
    asked = f.requests
    assert f.fetch("CCC", "CCC Corp") is None and f.requests == asked                  # no further request tonight
