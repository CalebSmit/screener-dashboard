"""The industry context block (plan/second-opinion/BUILD-SPEC.md 5.4) and the build that carries it."""

import hashlib

import pytest

from second_opinion import flags, industry, numbers, pack, paths, quotes, words
from tests.so_fakes import AS_OF, LINKS, TICKER, night

I1 = ("I1: Tied to natural gas. It recovers the cost of the gas it buys for customers and earns no margin on it. "
      "Researched from Northfield Power 10-K (fiscal 2025).")
I2 = ("I2: Cost link: purchased power. Electricity bought for customers is about 30% of operating cost. "
      "Researched from Northfield Power 10-K (fiscal 2025).")


@pytest.fixture()
def built(tmp_path, monkeypatch):
    def run(mode="top25", **over):
        client, http, kw = night(tmp_path)
        monkeypatch.setattr(paths, "SHARED_ROOT", kw.pop("root"))
        kw.update(over)
        return pack.build_full(TICKER, AS_OF, mode, client=client, **kw), http, client
    return run


def test_industry_lines_from_links():
    lines, gaps, ind = industry.context(TICKER, LINKS)
    assert lines == [I1, I2] and gaps == []                          # two links, in file order
    assert ind == {"drivers": ["natural gas", "purchased power"], "none_found": False}
    assert industry.context_lines(TICKER, LINKS) == lines
    four = {"stocks": {"X": {"links": [dict(LINKS["stocks"][TICKER]["links"][0], driver=f"d{i}") for i in range(4)]}}}
    assert len(industry.context_lines("X", four)) == 3               # at most three
    sells = {"stocks": {"X": {"links": [dict(LINKS["stocks"][TICKER]["links"][0], role="sells", driver="crude oil")]}}}
    assert industry.context_lines("X", sells)[0].startswith("I1: Sells crude oil. ")


def test_no_link_found_line():
    lines, gaps, ind = industry.context("NOLINK", LINKS)
    assert lines == ["I1: No commodity link was found in its own filing (researched)."] and gaps == []
    assert ind == {"drivers": [], "none_found": True}


def test_unknown_ticker_gives_no_block(built):
    assert industry.context("ZZZ", LINKS) == ([], [], None)
    assert industry.context(TICKER, {}) == ([], [], None)
    b, _, _ = built(links={"stocks": {}, "checked": {}})
    assert "<industry_context>" not in b.pack.text and b.industry is None


def test_industry_block_is_not_quotable(built):
    b, _, _ = built()
    assert f"<industry_context>\n{I1}\n{I2}\n</industry_context>" in b.pack.text
    assert not [sid for sid in b.pack.source_map if sid.startswith("I")]          # no source id: nothing to cite
    quote = "It recovers the cost of the gas it buys for customers and earns no margin on it."
    assert quote in b.pack.text
    assert not any(quotes.verify(quote, m["text"]).ok for m in b.pack.source_map.values())


def test_industry_block_never_trimmed_and_counted_in_cap(built):
    b, _, _ = built()
    bare, _, _ = built(links={})
    block = f"<industry_context>\n{I1}\n{I2}\n</industry_context>\n"
    assert b.pack.chars == len(b.pack.text) == bare.pack.chars + len(block)
    small, _, _ = built(pack_cap=3000)
    assert block in small.pack.text and small.pack.dropped_sources                # sources go; the block stays whole
    assert small.pack.chars < b.pack.chars


def test_industry_block_absent_in_filings_only(built):
    b, _, _ = built("filings_only")
    assert "<industry_context>" not in b.pack.text and b.industry is None
    assert b.insider is None and "Insider transactions" not in b.pack.text
    assert "<code_flags>" in b.pack.text                                        # the filings are all still there
    assert "10-K filed Feb 19, 2026, Item 7" in [m["label"] for m in b.pack.source_map.values()]
    with pytest.raises(ValueError):
        pack.build(TICKER, AS_OF, "everything")


def test_industry_lines_pass_word_and_number_checks():
    for line, row in zip(industry.context_lines(TICKER, LINKS), LINKS["stocks"][TICKER]["links"]):
        body = line.split(" ", 1)[1]
        assert numbers.check(body, f"{row['why']} {row['evidence']} {row['source_name']}").ok
        for role in industry.ROLE_WORDS.values():
            body = body.removeprefix(role + " ")
        assert words.find_banned(body) == []
    advice = dict(LINKS["stocks"][TICKER]["links"][0], why="Investors should buy it when gas is cheap.")
    wrong = dict(LINKS["stocks"][TICKER]["links"][1], driver="purchased power (45% of cost)")   # a figure of its own
    lines, gaps, ind = industry.context("X", {"stocks": {"X": {"links": [advice, wrong, LINKS["stocks"][TICKER]["links"][0]]}}})
    assert lines == [I1] and len(gaps) == 2 and all(g.startswith("code: ") for g in gaps)
    assert ind == {"drivers": ["natural gas"], "none_found": False}


def test_job_never_writes_industry_links(tmp_path, monkeypatch):
    client, http, kw = night(tmp_path)
    root = kw.pop("root")
    monkeypatch.setattr(paths, "SHARED_ROOT", root)
    path = root / "industry_links.json"
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    kw.pop("links")                                                   # read from the file, as the night does
    b = pack.build_full(TICKER, AS_OF, "top25", client=client, **kw)
    assert I1 in b.pack.text and flags.pack_lines(b.flags)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before
    written = [p for p in tmp_path.rglob("*") if p.is_file() and root not in p.parents]
    assert written and all((tmp_path / "cache") in p.parents for p in written)      # the cache, and nothing else
