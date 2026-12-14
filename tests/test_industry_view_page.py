"""What the page prints about commodities and industries, read back from the page (2026-12-13).

``tests/test_industry_view.py`` holds the arithmetic. This module runs **the generator's own page**
(``generate_dashboard.generate_html()``, never the committed ``index.html``) and reads the sentences
its JavaScript writes - the second step a payload check cannot see (``plan/claims-mutation-audit.md``).

Two kinds of test, per CLAUDE.md row "premise->red":

* hand-made fixtures with literal expected text, for every branch - one commodity, two, one with
  and one against, a commodity the market block does not describe, an industry of its own and
  another one, no price series, no industries block at all;
* the published payload, for every stock and every industry it carries - skipped loudly while the
  published context file has no ``industries`` block (it arrives with the first data run after
  2026-12-13). Nothing names a stock, a run or a day, and nothing reads the clock.

Claims: ``context.commodity_tie``, ``context.commodity_price``, ``context.industry_tie``,
``context.industry_medians``. The data loop's publish gate runs this module because those claims
name it.
"""

from __future__ import annotations

import html as htmllib
import json
import re
import shutil
import statistics
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import generate_dashboard as gd  # noqa: E402
import industry_view as iv  # noqa: E402
from tests import sheet_warm  # noqa: E402

try:
    from playwright import sync_api
except Exception:  # noqa: BLE001
    sync_api = None

FILES = ("dashboard_data.js", "dashboard_context.js", "dashboard_detail.js")


def _payload(name: str) -> dict:
    p = ROOT / name
    if not p.exists():
        pytest.skip(f"MISSING DATA: no published {name}")
    s = p.read_text(encoding="utf-8")
    return json.loads(s[s.index("=") + 1:].rstrip().rstrip(";"))


def _text(h: str) -> str:
    return re.sub(r"\s+", " ", htmllib.unescape(re.sub(r"<[^>]+>", " ", re.sub(r"</?b>", "", h or "")))).strip()


@pytest.fixture(scope="module")
def data() -> dict:
    return _payload("dashboard_data.js")


@pytest.fixture(scope="module")
def context() -> dict:
    return _payload("dashboard_context.js")


@pytest.fixture(scope="module")
def browser():
    if sync_api is None:
        pytest.skip("playwright not installed")
    with sync_api.sync_playwright() as p:
        try:
            b = p.chromium.launch()
        except Exception as exc:  # noqa: BLE001
            pytest.skip(f"no usable chromium: {exc}")
        yield b
        b.close()


@pytest.fixture(scope="module")
def site(tmp_path_factory) -> Path:
    for f in FILES:
        if not (ROOT / f).exists():
            pytest.skip(f"MISSING DATA: no published {f}")
    d = tmp_path_factory.mktemp("industries")
    (d / "index.html").write_text(gd.generate_html(methodology_html="<p>m</p>", data_timestamp="t",
                                                   data_version="v"), encoding="utf-8")
    for f in FILES:
        shutil.copy(ROOT / f, d / f)
    return d


def _open(browser, site: Path, width: int):
    phone = width <= 760
    ctx = browser.new_context(viewport={"width": width, "height": 812 if phone else 1000},
                              is_mobile=phone, has_touch=phone)
    pg = ctx.new_page()
    errors: list[str] = []
    pg.on("pageerror", lambda e: errors.append(str(e)))
    pg.goto((site / "index.html").as_uri(), wait_until="load", timeout=60000)
    pg.wait_for_function("typeof renderIndustries === 'function' && typeof D !== 'undefined' && "
                         "window.SCREENER_CONTEXT !== undefined && D.market !== undefined", timeout=60000)
    sheet_warm.settle(pg)
    sheet_warm.detail_loaded(pg)
    return ctx, pg, errors


@pytest.fixture(scope="module")
def page(browser, site):
    ctx, pg, errors = _open(browser, site, 1440)
    yield pg
    ctx.close()
    assert not errors, errors


# A hand-made block: two industries in one sector, one in another. Built from the page's own first
# six rows so the member table has real ranks to print; the figures are literals.
FIXTURE_JS = """() => {
    const t = D.table_data.slice(0, 6).map(r => r.Ticker);
    D.industries = { tie_threshold: 0.2, ind_threshold: 0.3, min_weeks: 40, min_others: 3, measured: 497, tied: 36,
        all: { n: 498, r1m: -0.0355, r3m: 0.0125 },
        list: [ { n: 'Fixture Drillers', sec: 'Fixture Energy', t: [t[0], t[1], t[2]], r1m: -0.023, r3m: -0.115, tie: [['oil', 1, 2]] },
                { n: 'Fixture Pipelines', sec: 'Fixture Energy', t: [t[3]], r1m: 0.055, r3m: 0.02 },
                { n: 'Fixture Airlines', sec: 'Fixture Travel', t: [t[4], t[5]], r1m: 0.031, r3m: 0.09, tie: [['oil', -1, 2], ['gold', 1, 1]] } ] };
    D.market = Object.assign({}, D.market, { commodities: [
        { k: 'oil', label: 'Crude oil', short: 'Oil', unit: 'a barrel', source: 'FRED series DCOILWTICO, West Texas Intermediate spot',
          last: 84.21, date: '2026-12-08', c1m: -0.1077, c3m: -0.1061, c1y: 0.4263, measured: 497, tied: 29 },
        { k: 'gold', label: 'Gold', short: 'Gold', unit: 'an ounce', source: 'front-month gold futures, Yahoo Finance GC=F',
          last: 3743.7, date: '2026-12-11', c1m: -0.0642, c3m: -0.1509, c1y: -0.132, measured: 497, tied: 5 },
        { k: 'copper', label: 'Copper', short: 'Copper', unit: 'a pound', source: 'front-month copper futures, Yahoo Finance HG=F',
          last: 5.39, date: '2026-12-11', c1m: -0.1411, c3m: -0.167, c1y: -0.007, measured: 497, tied: 5 } ] });
    const ctx = [ { tie: [['oil', 0.363, 52]], io: [0.83, 52] },
                  { tie: [['oil', 0.21, 52]], io: [-0.04, 52] },
                  { tie: [['copper', 0.498, 52], ['gold', 0.351, 51]], io: [0.12, 52] },
                  { ix: ['Fixture Drillers', 0.53, 52] },
                  { tie: [['oil', -0.284, 52]] },
                  { tie: [['gold', 0.31, 52], ['oil', -0.25, 52], ['silver', 0.4, 52]] } ];
    t.forEach((k, i) => { const s = D.stock_detail[k], c = Object.assign({}, s.ctx || {});
        delete c.tie; delete c.io; delete c.ix;
        s.ctx = Object.assign(c, ctx[i], { r1m: [-0.034, 0.004, -0.071, 0.055, 0.02, 0.042][i] }); });
    return t;
}"""


@pytest.fixture()
def fixture(page):
    saved = page.evaluate("() => { window.__ind = [D.industries, D.market, JSON.stringify(D.table_data.slice(0, 6).map(r => D.stock_detail[r.Ticker].ctx || null))]; return 1; }")
    assert saved == 1
    tickers = page.evaluate(FIXTURE_JS)
    yield tickers
    page.evaluate("""() => { const [i, m, c] = window.__ind; D.industries = i; D.market = m;
        JSON.parse(c).forEach((x, k) => { const s = D.stock_detail[D.table_data[k].Ticker]; if (x === null) delete s.ctx; else s.ctx = x; });
        IN_DONE = false; document.getElementById('industries-body').innerHTML = ''; }""")


CARD_JS = ("t => { const s = D.stock_detail[t]; return { bits: ctxBits(s), card: tieCard(s.ctx || {}), "
           "note: tieNote(s.ctx), ind: industryCard(t, s.ctx) }; }")
OIL_NOW = "Crude oil is down 10.8% over one month and down 10.6% over three ($84.21 a barrel, Dec 8)."
GOLD_NOW = "Gold is down 6.4% over one month and down 15.1% over three ($3,743.70 an ounce, Dec 11)."
COPPER_NOW = "Copper is down 14.1% over one month and down 16.7% over three ($5.39 a pound, Dec 11)."


# --------------------------------------------------------------------------- context.commodity_tie
def test_a_stock_tied_to_crude_oil_says_so_first_and_the_card_prints_its_figures(page, fixture):
    got = page.evaluate(CARD_JS, fixture[0])
    assert _text(got["bits"][0]) == "Moves with crude oil", got["bits"]
    assert _text(got["card"]) == (
        "Moves with crude oil 36% Crude oil’s weekly moves explained 36% of this stock’s over the past 52 "
        "weeks, the market’s move taken out of both; they moved the same way. " + OIL_NOW +
        " This is how the price has moved, not why.")
    assert _text(got["note"]) == "Moves with crude oil The score has no input for commodity prices. ›"


def test_a_stock_that_moves_against_crude_oil_says_which_way(page, fixture):
    got = page.evaluate(CARD_JS, fixture[4])
    assert _text(got["bits"][0]) == "Moves against crude oil"
    txt = _text(got["card"])
    assert txt.startswith("Moves against crude oil 28% Crude oil’s weekly moves explained 28% of this stock’s")
    assert "they moved opposite ways." in txt and "the same way" not in txt
    assert _text(got["note"]).startswith("Moves against crude oil The score has no input")


def test_a_stock_tied_to_two_commodities_names_both_strongest_first_each_with_its_own_figures(page, fixture):
    got = page.evaluate(CARD_JS, fixture[2])
    assert _text(got["bits"][0]) == "Moves with copper and gold"
    assert _text(got["card"]) == (
        "Moves with copper and gold "
        "Copper’s weekly moves explained 50% of this stock’s over the past 52 weeks, the market’s move taken "
        "out of both; they moved the same way. " + COPPER_NOW + " "
        "Gold’s weekly moves explained 35% of this stock’s over the past 51 weeks, the market’s move taken "
        "out of both; they moved the same way. " + GOLD_NOW + " This is how the price has moved, not why.")
    assert _text(got["note"]) == "Moves with copper and gold The score has no input for commodity prices. ›"


def test_with_one_and_against_another_says_each_and_a_commodity_the_page_cannot_describe_is_not_named(page, fixture):
    got = page.evaluate(CARD_JS, fixture[5])                 # gold +31%, oil -25%, and "silver": not in the market block
    assert _text(got["bits"][0]) == "Moves with gold, against crude oil"
    txt = _text(got["card"])
    assert txt.startswith("Moves with gold, against crude oil Gold’s weekly moves explained 31% of this stock’s")
    assert "Crude oil’s weekly moves explained 25% of this stock’s over the past 52 weeks, the market’s move taken " \
           "out of both; they moved opposite ways." in txt
    assert "ilver" not in txt and "40%" not in txt


def test_a_stock_the_payload_gives_no_tie_says_nothing(page, fixture):
    """The threshold is the engine's (``tests/test_industry_view.py``): the page prints what it is given."""
    got = page.evaluate(CARD_JS, fixture[3])
    assert got["card"] == "" and got["note"] == ""
    assert not any(w in " ".join(got["bits"]).lower() for w in ("crude", "gold", "copper", "moves "))
    page.evaluate("t => { D.stock_detail[t].ctx.tie = [['silver', 0.6, 52]]; }", fixture[3])
    got = page.evaluate(CARD_JS, fixture[3])
    assert got["card"] == "" and got["note"] == "", "a commodity with no price block has nothing to say"


def test_the_first_screen_of_a_tied_stocks_sheet_says_so_and_leads_to_the_card(page, fixture):
    """The owner's case: the note has to be where a reader looks first, not two screens down."""
    page.evaluate("t => openStockDetail(t)", fixture[0])
    page.wait_for_function("document.querySelector('#modal-tie .tie-note')", timeout=10000)
    got = page.evaluate("""() => { const n = document.querySelector('#modal-tie .tie-note').getBoundingClientRect();
        const body = document.querySelector('#stock-modal .modal-body').getBoundingClientRect();
        return { top: n.top, bottom: n.bottom, view: innerHeight, inBody: n.top >= body.top }; }""")
    assert got["inBody"] and got["bottom"] <= got["view"], f"the note is not on the sheet's first screen: {got}"
    page.evaluate("document.querySelector('#modal-tie .tie-note').click()")
    page.wait_for_function("""() => { const c = document.getElementById('ctx-tie'); if (!c) return false;
        const b = c.getBoundingClientRect(); return b.top >= 0 && b.top < innerHeight; }""", timeout=10000)
    page.evaluate("t => openStockDetail(t)", fixture[3])     # no tie: no note, and none left over from the last stock
    page.wait_for_function("t => document.getElementById('modal-ticker').textContent.includes(t)", arg=fixture[3], timeout=10000)
    assert page.evaluate("document.getElementById('modal-tie').innerHTML") == ""
    page.evaluate("closeModal()")


def test_without_an_industries_block_no_stock_claims_a_tie_and_the_section_says_so(page, fixture):
    page.evaluate("() => { D.industries = undefined; IN_DONE = false; renderIndustries(); }")
    got = page.evaluate(CARD_JS, fixture[0])
    assert got["card"] == "" and got["ind"] == "" and got["note"] == "" and not any("crude" in b.lower() for b in got["bits"])
    assert _text(page.evaluate("document.getElementById('industries-body').innerHTML")) == \
        "The industry view arrives with the next data run."


# --------------------------------------------------------------------------- context.commodity_price
@pytest.mark.parametrize("k, c1m, c3m, want", [
    ("oil", -0.1077, -0.1061, OIL_NOW),
    ("oil", 0.0421, -0.0004, "Crude oil is up 4.2% over one month and down 0.04% over three ($84.21 a barrel, Dec 8)."),
    ("gold", 0.0, 0.25, "Gold is flat over one month and up 25.0% over three ($3,743.70 an ounce, Dec 11)."),
    ("copper", -0.1411, -0.167, COPPER_NOW),
])
def test_the_price_sentence_prints_the_payloads_changes_price_unit_and_date(page, fixture, k, c1m, c3m, want):
    page.evaluate("([k, a, b]) => { const m = commOf(k); m.c1m = a; m.c3m = b; }", [k, c1m, c3m])
    assert _text(page.evaluate("k => commNow(commOf(k))", k)) == want


def test_a_commodity_without_its_changes_states_the_tie_and_claims_no_price(page, fixture):
    page.evaluate("() => { delete commOf('oil').c3m; }")
    txt = _text(page.evaluate(CARD_JS, fixture[0])["card"])
    assert "explained 36% of this stock’s over the past 52 weeks" in txt
    assert "Crude oil is" not in txt and "barrel" not in txt


# --------------------------------------------------------------------------- context.industry_tie
def test_the_industry_card_prints_the_industrys_median_and_the_stocks_tie_to_the_others_in_it(page, fixture):
    assert _text(page.evaluate(CARD_JS, fixture[0])["ind"]) == (
        "Industry Fixture Drillers 3 companies in this run. Their median one-month move is −2.3%; "
        "all 498 stocks, −3.5%. The others’ weekly moves explained 83% of this stock’s, the market’s taken out. "
        "See the industry")
    against = _text(page.evaluate(CARD_JS, fixture[1])["ind"])       # -4%: it did not move with them
    assert against.endswith("all 498 stocks, −3.5%. See the industry") and "explained" not in against
    page.evaluate("t => { D.stock_detail[t].ctx.io = [0.004, 52]; }", fixture[1])
    assert "explained" not in _text(page.evaluate(CARD_JS, fixture[1])["ind"]), "0.4% is not a share worth a sentence"
    page.evaluate("t => { D.stock_detail[t].ctx.io = [0.012, 52]; }", fixture[1])
    assert "weekly moves explained 1% of this stock’s" in _text(page.evaluate(CARD_JS, fixture[1])["ind"])


def test_another_industry_is_named_with_its_share_and_a_way_to_it(page, fixture):
    assert _text(page.evaluate(CARD_JS, fixture[3])["ind"]) == (
        "Industry Fixture Pipelines 1 company in this run. See the industry "       # a median of one is the stock
        "It has also moved with Fixture Drillers: that industry’s weekly moves explained 53% of this stock’s. "
        "See Fixture Drillers")
    page.evaluate("t => openStockDetail(t)", fixture[3])
    page.wait_for_function("document.querySelectorAll('#modal-context .ctx-ind-go').length === 2", timeout=10000)
    page.evaluate("document.querySelectorAll('#modal-context .ctx-ind-go')[1].click()")
    page.wait_for_function("document.getElementById('stock-modal').style.display !== 'flex'", timeout=10000)
    assert page.evaluate("[...document.querySelectorAll('details.in-ind[open]')].map(d => d.dataset.ind)") == ["Fixture Drillers"]
    page.evaluate("toggleSection('sec-industries')")


# --------------------------------------------------------------------------- context.industry_medians
SECTION_JS = """() => { IN_DONE = false; renderIndustries();
    const host = document.getElementById('industries-body');
    return { comm: [...host.querySelectorAll('.in-comm tbody tr')].map(r => r.innerHTML),
        note: (host.querySelector('.in-oil') || {}).innerHTML || '', foot: [...host.querySelectorAll('.modal-note')].pop().innerHTML,
        sectors: [...host.querySelectorAll('details.in-sector')].map(d => ({ head: d.querySelector(':scope > summary').innerHTML,
            inds: [...d.querySelectorAll('details.in-ind')].map(x => x.querySelector('summary').innerHTML) })) }; }"""


def test_the_section_lists_each_commodity_and_each_industry_under_its_sector_and_tags_only_the_tied(page, fixture):
    got = page.evaluate(SECTION_JS)
    assert [_text(r) for r in got["comm"]] == [
        "Crude oil $84.21 a barrel, Dec 8 −10.8% −10.6% 29", "Gold $3,743.70 an ounce, Dec 11 −6.4% −15.1% 5",
        "Copper $5.39 a pound, Dec 11 −14.1% −16.7% 5"]
    assert _text(got["note"]) == (
        "Stocks: how many of 497 moved with or against it over the past year. Its weekly moves explained 20% or "
        "more of theirs, the market’s taken out of both. 36 stocks in all, marked below. This is how prices "
        "moved, not why, and a stock without a mark can still depend on a commodity.")
    assert _text(got["foot"]).endswith(
        "Prices: crude oil, FRED series DCOILWTICO, West Texas Intermediate spot; gold, front-month gold futures, "
        "Yahoo Finance GC=F; copper, front-month copper futures, Yahoo Finance HG=F.")
    assert [_text(s["head"]) for s in got["sectors"]] == [
        "Fixture Energy 2 industries · 4 companies", "Fixture Travel 1 industry · 2 companies"]
    assert [[_text(i) for i in s["inds"]] for s in got["sectors"]] == [
        ["Fixture Drillers Moves with crude oil 3 companies −2.3%", "Fixture Pipelines 1 company +5.5%"],
        ["Fixture Airlines Moves with gold, against crude oil 2 companies +3.1%"]]
    page.evaluate("() => { D.market = Object.assign({}, D.market); delete D.market.commodities; }")
    got = page.evaluate(SECTION_JS)
    assert got["comm"] == [] and got["note"] == "" and "Prices:" not in got["foot"], "no price series, no commodity claimed"
    assert all("Moves" not in _text(i) for s in got["sectors"] for i in s["inds"])


def test_opening_an_industry_prints_its_members_in_the_payloads_order_with_their_own_figures(page, fixture, data):
    page.evaluate(SECTION_JS)
    got = page.evaluate("""() => { const d = document.querySelector('details.in-ind[data-ind="Fixture Drillers"]');
        d.parentNode.open = true; d.open = true; inMembers(d);
        return { line: d.querySelector('.in-line').innerHTML,
                 rows: [...d.querySelectorAll('tbody tr')].map(r => [...r.children].map(c => c.innerHTML)) }; }""")
    assert _text(got["line"]) == (
        "Median one-month move −2.3%, three-month −11.5%. All 498 stocks: −3.5% and +1.3%. "
        "2 of these 3 moved with crude oil.")
    rows = {r["Ticker"]: r for r in data["table_data"]}
    want_move, want_tie = ["−3.4%", "+0.4%", "−7.1%"], ["+36% oil", "+21% oil", "+50% copper +35% gold"]
    assert len(got["rows"]) == 3
    for i, cells in enumerate(got["rows"]):
        t = fixture[i]
        assert _text(cells[0]) == str(rows[t]["Rank"])
        assert _text(cells[1]).startswith(t + " ") or _text(cells[1]) == t
        assert _text(cells[2]) == f"{rows[t]['Composite']:.1f}"
        assert _text(cells[3]) == want_move[i] and _text(cells[4]) == want_tie[i]
    got = page.evaluate("""() => { const d = document.querySelector('details.in-ind[data-ind="Fixture Airlines"]');
        d.parentNode.open = true; d.open = true; inMembers(d);
        return { line: d.querySelector('.in-line').innerHTML, ties: [...d.querySelectorAll('tbody tr')].map(r => r.children[4].innerHTML) }; }""")
    assert _text(got["line"]).endswith("2 of these 2 moved against crude oil. 1 of these 2 moved with gold.")
    assert [_text(x) for x in got["ties"]] == ["−28% oil", "+31% gold −25% oil"], "a commodity with no price block is not printed"
    one = page.evaluate("""() => { const d = document.querySelector('details.in-ind[data-ind="Fixture Pipelines"]');
        d.parentNode.open = true; d.open = true; inMembers(d); return d.querySelector('tbody tr').children[4].innerHTML; }""")
    assert _text(one) == "—"


def test_the_home_tile_charts_each_commoditys_month(page, fixture):
    page.evaluate("renderTileViz()")
    got = page.evaluate("""() => { const v = document.querySelector('#sec-industries .tile-viz');
        return v ? { label: v.getAttribute('aria-label'), text: v.innerText.replace(/\\s+/g, ' ').trim() } : null; }""")
    assert got == {"label": "Crude oil −10.8%, Gold −6.4%, Copper −14.1% over one month",
                   "text": "Crude oil −10.8% Gold −6.4% Copper −14.1% One-month move"}, got
    page.evaluate("() => { D.market = Object.assign({}, D.market); delete D.market.commodities; "
                  "document.querySelector('#sec-industries .tile-viz').remove(); renderTileViz(); }")
    assert page.evaluate("document.querySelector('#sec-industries .tile-viz')") is None, "no price, no chart"


def test_see_the_industry_closes_the_sheet_and_opens_that_industry(page, fixture):
    page.evaluate("t => openStockDetail(t)", fixture[4])
    page.wait_for_function("document.getElementById('stock-modal').style.display === 'flex'", timeout=10000)
    page.wait_for_function("document.querySelector('#modal-context .ctx-ind-go')", timeout=10000)
    assert "Moves against crude oil" in page.evaluate("document.getElementById('modal-ctx-teaser').innerText")
    page.evaluate("document.querySelector('#modal-context .ctx-ind-go').click()")
    page.wait_for_function("document.getElementById('stock-modal').style.display !== 'flex'", timeout=10000)
    got = page.evaluate("""() => ({ collapsed: document.getElementById('sec-industries').classList.contains('collapsed'),
        open: [...document.querySelectorAll('details.in-ind[open]')].map(d => d.dataset.ind),
        sector: [...document.querySelectorAll('details.in-sector[open]')].map(d => d.dataset.sector),
        rows: document.querySelectorAll('details.in-ind[open] tbody tr').length })""")
    assert got == {"collapsed": False, "open": ["Fixture Airlines"], "sector": ["Fixture Travel"], "rows": 2}
    page.evaluate("toggleSection('sec-industries')")
    assert page.evaluate("document.getElementById('sec-industries').classList.contains('collapsed')")


def test_the_section_is_closed_until_asked_for_and_reachable_from_the_bar_and_the_palette(page):
    html = gd.generate_html(methodology_html="<p>m</p>", data_timestamp="t", data_version="v")
    assert 'class="section collapsible-section collapsed" id="sec-industries"' in html
    assert """<a href="#sec-industries" onclick="goToSection('sec-industries');return false">Industries</a>""" in html
    assert "{ label: 'Industries', hint: 'Section', run: () => goToSection('sec-industries') }" in html
    assert html.index('id="sec-industries"') < html.index('id="sec-market"')


def test_on_a_phone_the_open_section_fits_the_screen(browser, site):
    ctx, pg, errors = _open(browser, site, 375)
    try:
        # The premise is the closed section's own height once its summary line is written: the
        # line arrives with the context file, after the page is usable, so a height read before it
        # is a different section (the rehearsal of the first payload to carry the block, 2026-12-13).
        pg.evaluate(FIXTURE_JS)
        pg.evaluate("contextMetas()")
        pg.evaluate("document.fonts ? document.fonts.ready.then(() => 1) : 1")     # a late web font re-wraps the line
        closed = "Math.round(document.getElementById('sec-industries').getBoundingClientRect().height)"
        assert pg.evaluate("document.getElementById('meta-industries').textContent") == "3 industries · 36 stocks tied to a commodity"
        before = pg.evaluate(closed)
        assert before <= 130, f"closed, the section is a heading and one summary line, not {before}px"
        pg.evaluate("goToIndustry('Fixture Drillers')")
        pg.wait_for_function("document.querySelectorAll('details.in-ind[open] tbody tr').length === 3", timeout=10000)
        got = pg.evaluate("""() => ({ over: document.documentElement.scrollWidth - document.documentElement.clientWidth,
            // a long company name ends in an ellipsis by design (.in-co); nothing else may be cut
            inner: Math.max(...[...document.querySelectorAll('#industries-body *:not(.in-co)')].map(e => e.scrollWidth - e.clientWidth)),
            cut: getComputedStyle(document.querySelector('#industries-body .in-co')).textOverflow,
            who: [...document.querySelectorAll('#industries-body *:not(.in-co)')].filter(e => e.scrollWidth - e.clientWidth > 1)
                .map(e => e.tagName + '.' + e.className + ' ' + e.scrollWidth + '/' + e.clientWidth + ' ' + (e.textContent || '').slice(0, 30)),
            comm: document.querySelectorAll('#industries-body .in-comm tbody tr').length,
            two: document.querySelectorAll('details.in-ind[open] tbody tr:nth-child(3) .in-tie').length,
            right: Math.max(...[...document.querySelectorAll('#industries-body *')].map(e => e.getBoundingClientRect().right)) })""")
        assert got["comm"] == 3 and got["two"] == 2, got       # the widest row there is: two commodities on one stock
        assert got["over"] <= 0 and got["inner"] <= 1 and got["right"] <= 375 and got["cut"] == "ellipsis", got
        pg.evaluate("toggleSection('sec-industries')")
        # wait for the height rather than read it once: the fold animates, and a loaded parallel
        # suite caught it 5px short of closed (gate 1, 2026-12-13)
        try:
            pg.wait_for_function("h => " + closed + " === h", arg=before, timeout=8000)
        except Exception:  # noqa: BLE001 - the assertion below reports what was seen
            pass
        assert pg.evaluate(closed) == before, "closed again, the section is as short as it was"
    finally:
        ctx.close()
    assert not errors, errors


# --------------------------------------------------------------------------- the published payload
def _published(context: dict) -> dict:
    ind = context.get("industries")
    if not ind or not ind.get("list"):
        pytest.skip("MISSING DATA: the published context file carries no industries block yet "
                    "(it arrives with the first data run after 2026-12-13)")
    return ind


PARA = re.compile(r"(Crude oil|Gold|Copper)’s weekly moves explained (\d+)% of this stock’s over the past (\d+) weeks, "
                  r"the market’s move taken out of both; they moved (the same way|opposite ways)\.")


def test_every_published_commodity_tie_is_printed_as_published_and_only_at_the_threshold(page, context):
    ind = _published(context)
    ctxs = {t: (c or {}) for t, c in (context.get("ctx") or {}).items()}
    comm = {m["k"]: m for m in (context.get("market") or {}).get("commodities") or []}
    if not comm:
        assert not any(c.get("tie") for c in ctxs.values()) and not ind.get("tied")
        pytest.skip("MISSING DATA: the published run carries no commodity price series")
    assert ind["tie_threshold"] == iv.TIE_THRESHOLD and ind["min_weeks"] == iv.MIN_WEEKS
    assert set(comm) <= {c["k"] for c in iv.COMMODITIES}
    tied = {t: c["tie"] for t, c in ctxs.items() if c.get("tie")}
    assert ind["tied"] == len(tied)
    for k, m in comm.items():
        assert m["tied"] == sum(1 for ties in tied.values() if any(x[0] == k for x in ties)), k
        assert "d" not in m and "v" not in m, "the daily history stays out of the page"
    got = page.evaluate("ts => Object.fromEntries(ts.map(t => [t, tieCard((D.stock_detail[t] || {}).ctx || {})]))", sorted(ctxs))
    bad = []
    for t in ctxs:
        txt, ties = _text(got[t]), tied.get(t)
        if not ties:
            if txt:
                bad.append((t, "a card with no tie in the payload"))
            continue
        shares = [abs(x[1]) for x in ties]
        if shares != sorted(shares, reverse=True) or min(shares) < ind["tie_threshold"] \
                or min(x[2] for x in ties) < ind["min_weeks"] or not {x[0] for x in ties} <= set(comm):
            bad.append((t, "payload", ties))
            continue
        paras = PARA.findall(txt)
        want = [(comm[x[0]]["label"], x[1] > 0, x[2]) for x in ties]
        if [(p[0], p[3] == "the same way", int(p[2])) for p in paras] != want \
                or any(abs(int(p[1]) - int(abs(x[1]) * 100 + 0.5)) > 1 for p, x in zip(paras, ties)):
            bad.append((t, txt[:160], ties))
        head = txt.split("’s weekly moves")[0]
        if ("Moves with " in head) != any(x[1] > 0 for x in ties) or ("against " in head) != any(x[1] < 0 for x in ties):
            bad.append((t, "direction", head[:80]))
    assert not bad, bad[:5]


def test_every_published_industry_figure_follows_from_its_members(page, context, data):
    ind = _published(context)
    ctxs = {t: (c or {}) for t, c in (context.get("ctx") or {}).items()}
    rank = {r["Ticker"]: r["Rank"] for r in data["table_data"]}
    comm = [m["k"] for m in (context.get("market") or {}).get("commodities") or []]
    seen: list[str] = []
    own = {}
    for r in ind["list"]:
        seen += r["t"]
        own.update({t: r for t in r["t"]})
        ranks = [rank.get(t, 10 ** 9) for t in r["t"]]
        assert ranks == sorted(ranks), (r["n"], "members are in rank order")
        for key in ("r1m", "r3m"):
            vals = [ctxs[t][key] for t in r["t"] if ctxs.get(t, {}).get(key) is not None]
            if vals:
                assert r[key] == pytest.approx(statistics.median(vals), abs=6e-5), (r["n"], key)
            else:
                assert key not in r, (r["n"], key)
        want = []
        for k in comm:
            for sign in (1, -1):
                n = sum(1 for t in r["t"] for x in ctxs.get(t, {}).get("tie") or [] if x[0] == k and x[1] * sign > 0)
                if n and 2 * n >= len(r["t"]):
                    want.append([k, sign, n])
        assert sorted(r.get("tie") or []) == sorted(want), (r["n"], "marked when at least half its stocks are tied one way")
    assert len(seen) == len(set(seen)), "a stock is in one industry"
    every = [c["r1m"] for c in ctxs.values() if c.get("r1m") is not None]
    assert ind["all"]["n"] == len(every)
    assert ind["all"]["r1m"] == pytest.approx(statistics.median(every), abs=6e-5)
    # the ties to industries: its own only where there are others enough to take a median of,
    # another only above the higher bar, above its own, and never its own
    assert ind["ind_threshold"] == iv.IND_THRESHOLD and ind["min_others"] == iv.MIN_OTHERS
    size = {r["n"]: len(r["t"]) for r in ind["list"]}
    named = {}
    for t, c in ctxs.items():
        if c.get("io"):
            assert t in own and size[own[t]["n"]] - 1 >= ind["min_others"] and c["io"][1] >= ind["min_weeks"], t
        if c.get("ix"):
            name, share, weeks = c["ix"]
            assert share >= ind["ind_threshold"] and weeks >= ind["min_weeks"] and size[name] >= ind["min_others"], t
            assert name != own[t]["n"] and (not c.get("io") or share > c["io"][0]), t
            named[t] = c["ix"]
    got = page.evaluate("ts => Object.fromEntries(ts.map(t => [t, industryCard(t, (D.stock_detail[t] || {}).ctx || {})]))", sorted(own))
    bad = []
    for t in own:
        txt, c = _text(got[t]), ctxs.get(t, {})
        m = re.search(r"It has also moved with (.+?): that industry’s weekly moves explained (\d+)% of this stock’s\.", txt)
        if (t in named) != bool(m) or (m and (m.group(1) != named[t][0] or abs(int(m.group(2)) - int(named[t][1] * 100 + 0.5)) > 1)):
            bad.append((t, txt[-150:], named.get(t)))
        o = re.search(r"The others’ weekly moves explained (\d+)% of this stock’s, the market’s taken out\.", txt)
        shown = bool(c.get("io")) and c["io"][0] >= 0.005      # under half a percent it did not move with them
        if shown != bool(o) or (o and abs(int(o.group(1)) - int(c["io"][0] * 100 + 0.5)) > 1):
            bad.append((t, txt[:200], c.get("io")))
    assert not bad, bad[:5]
