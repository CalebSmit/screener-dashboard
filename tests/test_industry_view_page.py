"""What the page prints about crude oil and industries, read back from the page (2026-12-13).

``tests/test_industry_view.py`` holds the arithmetic. This module runs **the generator's own page**
(``generate_dashboard.generate_html()``, never the committed ``index.html``) and reads the sentences
its JavaScript writes - the second step a payload check cannot see (``plan/claims-mutation-audit.md``).

Two kinds of test, per CLAUDE.md row "premise->red":

* hand-made fixtures with literal expected text, for every branch - a tie with oil, a tie against
  it, a figure just under the threshold, no oil series, no industries block at all;
* the published payload, for every stock and every industry it carries - skipped loudly while the
  published context file has no ``industries`` block (it arrives with the first data run after
  2026-12-13). Nothing names a stock, a run or a day, and nothing reads the clock.

Claims: ``context.oil_tie``, ``context.oil_price``, ``context.industry_medians``. The data loop's
publish gate runs this module because those claims name it.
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
    D.industries = { tie_threshold: 0.2, min_weeks: 40, all: { n: 498, r1m: -0.0355, r3m: 0.0125 },
        list: [ { n: 'Fixture Drillers', sec: 'Fixture Energy', t: [t[0], t[1], t[2]], r1m: -0.023, r3m: -0.115, ot: 0.353 },
                { n: 'Fixture Pipelines', sec: 'Fixture Energy', t: [t[3]], r1m: 0.055, r3m: 0.02, ot: 0.11 },
                { n: 'Fixture Airlines', sec: 'Fixture Travel', t: [t[4], t[5]], r1m: 0.031, r3m: 0.09, ot: -0.284 } ] };
    D.market = Object.assign({}, D.market, { oil: { id: 'DCOILWTICO', label: 'Crude oil (WTI)', source: 'FRED series DCOILWTICO',
        last: 84.21, date: '2026-12-08', c1m: -0.1077, c3m: -0.1061, c1y: 0.4263, measured: 497, tied: 29 } });
    const ties = [0.363, 0.05, 0.2, 0.11, -0.284, 0.199];
    t.forEach((k, i) => { const s = D.stock_detail[k]; s.ctx = Object.assign({}, s.ctx || {}, { ot: ties[i], on: 52, r1m: [-0.034, 0.004, -0.071, 0.055, 0.02, 0.042][i] }); });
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
           "note: tieNote(s.ctx), ind: industryCard(t) }; }")


# --------------------------------------------------------------------------- context.oil_tie
def test_a_stock_tied_to_crude_oil_says_so_first_and_the_card_prints_its_figures(page, fixture):
    got = page.evaluate(CARD_JS, fixture[0])
    assert _text(got["bits"][0]) == "Moves with crude oil", got["bits"]
    assert _text(got["card"]) == (
        "Moves with crude oil 36% Crude oil’s weekly moves explained 36% of this stock’s over the past 52 "
        "weeks, the market’s move taken out of both; they moved the same way. Crude is down 10.8% over one "
        "month and down 10.6% over three ($84.21 a barrel, Dec 8). This is how the price has moved, not why.")
    assert _text(got["note"]) == "Moves with crude oil The score has no input for the price of oil. ›"


def test_a_stock_that_moves_against_crude_oil_says_which_way(page, fixture):
    got = page.evaluate(CARD_JS, fixture[4])
    assert _text(got["bits"][0]) == "Moves against crude oil"
    txt = _text(got["card"])
    assert txt.startswith("Moves against crude oil 28% Crude oil’s weekly moves explained 28% of this stock’s")
    assert "they moved opposite ways." in txt and "the same way" not in txt
    assert _text(got["note"]).startswith("Moves against crude oil The score has no input")


def test_the_note_appears_at_the_threshold_and_not_a_hair_under_it(page, fixture):
    at, under, low = (page.evaluate(CARD_JS, fixture[i]) for i in (2, 5, 1))
    assert "Moves with crude oil 20%" in _text(at["card"]) and "crude oil" in _text(at["bits"][0])
    assert at["note"] != ""
    for got in (under, low):                                 # 19.9% and 5%
        assert got["card"] == "" and got["note"] == "" and not any("crude" in b.lower() for b in got["bits"]), got


def test_the_first_screen_of_a_tied_stocks_sheet_says_so_and_leads_to_the_card(page, fixture):
    """The owner's case: the note has to be where a reader looks first, not two screens down."""
    page.evaluate("t => openStockDetail(t)", fixture[0])
    page.wait_for_function("document.querySelector('#modal-tie .tie-note')", timeout=10000)
    got = page.evaluate("""() => { const n = document.querySelector('#modal-tie .tie-note').getBoundingClientRect();
        const body = document.querySelector('#stock-modal .modal-body').getBoundingClientRect();
        return { top: n.top, bottom: n.bottom, view: innerHeight, inBody: n.top >= body.top }; }""")
    assert got["inBody"] and got["bottom"] <= got["view"], f"the note is not on the sheet's first screen: {got}"
    page.evaluate("document.querySelector('#modal-tie .tie-note').click()")
    page.wait_for_function("""() => { const c = document.getElementById('ctx-oil'); if (!c) return false;
        const b = c.getBoundingClientRect(); return b.top >= 0 && b.top < innerHeight; }""", timeout=10000)
    page.evaluate("t => openStockDetail(t)", fixture[1])     # 5%: no note, and none left over from the last stock
    page.wait_for_function("t => document.getElementById('modal-ticker').textContent.includes(t)", arg=fixture[1], timeout=10000)
    assert page.evaluate("document.getElementById('modal-tie').innerHTML") == ""
    page.evaluate("closeModal()")


def test_without_an_oil_price_the_card_still_states_the_tie_and_claims_no_price(page, fixture):
    page.evaluate("() => { D.market = Object.assign({}, D.market); delete D.market.oil; }")
    txt = _text(page.evaluate(CARD_JS, fixture[0])["card"])
    assert "explained 36% of this stock’s over the past 52 weeks" in txt
    assert "Crude is" not in txt and "barrel" not in txt


def test_without_an_industries_block_no_stock_claims_a_tie_and_the_section_says_so(page, fixture):
    page.evaluate("() => { D.industries = undefined; IN_DONE = false; renderIndustries(); }")
    got = page.evaluate(CARD_JS, fixture[0])
    assert got["card"] == "" and got["ind"] == "" and not any("crude" in b.lower() for b in got["bits"])
    assert _text(page.evaluate("document.getElementById('industries-body').innerHTML")) == \
        "The industry view arrives with the next data run."


# --------------------------------------------------------------------------- context.oil_price
@pytest.mark.parametrize("c1m, c3m, want", [
    (-0.1077, -0.1061, "Crude is down 10.8% over one month and down 10.6% over three ($84.21 a barrel, Dec 8)."),
    (0.0421, -0.0004, "Crude is up 4.2% over one month and down 0.04% over three ($84.21 a barrel, Dec 8)."),
    (0.0, 0.25, "Crude is flat over one month and up 25.0% over three ($84.21 a barrel, Dec 8)."),
])
def test_the_oil_sentence_prints_the_payloads_changes(page, fixture, c1m, c3m, want):
    page.evaluate("([a, b]) => { D.market.oil.c1m = a; D.market.oil.c3m = b; }", [c1m, c3m])
    assert _text(page.evaluate("oilNow()")) == want


# --------------------------------------------------------------------------- context.industry_medians
def test_the_industry_card_prints_the_industrys_median_beside_all_stocks(page, fixture):
    assert _text(page.evaluate(CARD_JS, fixture[0])["ind"]) == (
        "Industry Fixture Drillers 3 companies in this run. Their median one-month move is −2.3%; "
        "all 498 stocks, −3.5%. See the industry")
    assert _text(page.evaluate(CARD_JS, fixture[3])["ind"]) == \
        "Industry Fixture Pipelines 1 company in this run. See the industry"       # a median of one is the stock


SECTION_JS = """() => { IN_DONE = false; renderIndustries();
    const host = document.getElementById('industries-body');
    return { oil: (host.querySelector('.in-oil') || {}).innerHTML || '',
        sectors: [...host.querySelectorAll('details.in-sector')].map(d => ({ head: d.querySelector(':scope > summary').innerHTML,
            inds: [...d.querySelectorAll('details.in-ind')].map(x => x.querySelector('summary').innerHTML) })) }; }"""


def test_the_section_lists_each_industry_under_its_sector_and_tags_only_the_tied(page, fixture):
    got = page.evaluate(SECTION_JS)
    assert _text(got["oil"]) == (
        "Crude oil is down 10.8% over one month and down 10.6% over three ($84.21 a barrel, Dec 8). Over the "
        "past year 29 of 497 stocks moved with it or against it: crude’s weekly moves explained 20% or more of "
        "theirs, the market’s taken out of both. Those are in bold below. This is how prices moved, not why, "
        "and a stock without the mark can still depend on oil.")
    assert [_text(s["head"]) for s in got["sectors"]] == [
        "Fixture Energy 2 industries · 4 companies", "Fixture Travel 1 industry · 2 companies"]
    assert [[_text(i) for i in s["inds"]] for s in got["sectors"]] == [
        ["Fixture Drillers Moves with crude oil 3 companies −2.3%", "Fixture Pipelines 1 company +5.5%"],
        ["Fixture Airlines Moves against crude oil 2 companies +3.1%"]]


def test_opening_an_industry_prints_its_members_in_the_payloads_order_with_their_own_figures(page, fixture, data):
    page.evaluate(SECTION_JS)
    got = page.evaluate("""() => { const d = document.querySelector('details.in-ind[data-ind="Fixture Drillers"]');
        d.parentNode.open = true; d.open = true; inMembers(d);
        return { line: d.querySelector('.in-line').innerHTML,
                 rows: [...d.querySelectorAll('tbody tr')].map(r => [...r.children].map(c => c.innerHTML)) }; }""")
    assert _text(got["line"]) == (
        "Median one-month move −2.3%, three-month −11.5%. All 498 stocks: −3.5% and +1.3%. Crude oil’s weekly "
        "moves explained a median 35% of these stocks’; they moved the same way.")
    rows = {r["Ticker"]: r for r in data["table_data"]}
    want_move, want_tie, bold = ["−3.4%", "+0.4%", "−7.1%"], ["+36%", "+5%", "+20%"], [True, False, True]
    assert len(got["rows"]) == 3
    for i, cells in enumerate(got["rows"]):
        t = fixture[i]
        assert _text(cells[0]) == str(rows[t]["Rank"])
        assert _text(cells[1]).startswith(t + " ") or _text(cells[1]) == t
        assert _text(cells[2]) == f"{rows[t]['Composite']:.1f}"
        assert _text(cells[3]) == want_move[i] and _text(cells[4]) == want_tie[i]
        assert ("<b>" in cells[4]) is bold[i], "bold marks a tie at the threshold, and only that"


def test_the_home_tile_charts_crude_oil_beside_the_largest_industries_that_move_with_it(page, fixture):
    page.evaluate("renderTileViz()")
    got = page.evaluate("""() => { const v = document.querySelector('#sec-industries .tile-viz');
        return v ? { label: v.getAttribute('aria-label'), text: v.innerText.replace(/\\s+/g, ' ').trim() } : null; }""")
    assert got == {"label": "Crude oil −10.8%, Fixture Drillers −2.3% over one month",
                   "text": "Crude oil −10.8% Fixture Drillers −2.3% One-month move; these industries have moved with crude oil"}, got
    page.evaluate("() => { D.market = Object.assign({}, D.market); delete D.market.oil; "
                  "document.querySelector('#sec-industries .tile-viz').remove(); renderTileViz(); }")
    assert page.evaluate("document.querySelector('#sec-industries .tile-viz')") is None, "no oil price, no chart"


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
        assert pg.evaluate("document.getElementById('meta-industries').textContent").startswith("3 industries")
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
            right: Math.max(...[...document.querySelectorAll('#industries-body *')].map(e => e.getBoundingClientRect().right)) })""")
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


def test_every_published_tie_is_printed_as_published_and_only_at_the_threshold(page, context):
    ind = _published(context)
    ctxs = {t: (c or {}) for t, c in (context.get("ctx") or {}).items()}
    measured = {t: c for t, c in ctxs.items() if "ot" in c}
    oil = (context.get("market") or {}).get("oil") or {}
    if not measured:
        assert "measured" not in oil or oil["measured"] == 0
        pytest.skip("MISSING DATA: the published run measured no tie to crude oil (no oil series that night)")
    assert ind["tie_threshold"] == iv.TIE_THRESHOLD and ind["min_weeks"] == iv.MIN_WEEKS
    tied = {t for t, c in measured.items() if abs(c["ot"]) >= ind["tie_threshold"]}
    assert oil.get("measured") == len(measured) and oil.get("tied") == len(tied)
    assert all(c["on"] >= ind["min_weeks"] for c in measured.values())
    got = page.evaluate("ts => Object.fromEntries(ts.map(t => [t, tieCard((D.stock_detail[t] || {}).ctx || {})]))",
                        sorted(measured))
    bad = []
    for t, c in measured.items():
        txt = _text(got[t])
        if t not in tied:
            if txt:
                bad.append((t, "printed under the threshold"))
            continue
        share = int(abs(c["ot"]) * 100 + 0.5)
        m = re.match(r"Moves (with|against) crude oil (\d+)% Crude oil’s weekly moves explained (\d+)% of this "
                     r"stock’s over the past (\d+) weeks, the market’s move taken out of both; they moved "
                     r"(the same way|opposite ways)\.", txt)
        if not m:
            bad.append((t, txt[:120]))
        elif (m.group(1) == "with") != (c["ot"] > 0) or (m.group(5) == "the same way") != (c["ot"] > 0) \
                or abs(int(m.group(2)) - share) > 1 or m.group(2) != m.group(3) or int(m.group(4)) != c["on"]:
            bad.append((t, txt[:120], c))
    assert not bad, bad[:5]


def test_every_published_industry_figure_is_the_median_of_its_members(context, data):
    ind = _published(context)
    ctxs = {t: (c or {}) for t, c in (context.get("ctx") or {}).items()}
    rank = {r["Ticker"]: r["Rank"] for r in data["table_data"]}
    seen: list[str] = []
    for r in ind["list"]:
        seen += r["t"]
        ranks = [rank.get(t, 10 ** 9) for t in r["t"]]
        assert ranks == sorted(ranks), (r["n"], "members are in rank order")
        for key in ("r1m", "r3m", "ot"):
            vals = [ctxs[t][key] for t in r["t"] if ctxs.get(t, {}).get(key) is not None]
            if vals:
                assert r[key] == pytest.approx(statistics.median(vals), abs=6e-5), (r["n"], key)
            else:
                assert key not in r, (r["n"], key)
    assert len(seen) == len(set(seen)), "a stock is in one industry"
    every = [c["r1m"] for c in ctxs.values() if c.get("r1m") is not None]
    assert ind["all"]["n"] == len(every)
    assert ind["all"]["r1m"] == pytest.approx(statistics.median(every), abs=6e-5)
