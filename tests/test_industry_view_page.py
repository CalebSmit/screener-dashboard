"""What the page prints about what moves a stock, read back from the page (2026-12-13).

``tests/test_industry_view.py`` holds the arithmetic. This module runs **the generator's own page**
(``generate_dashboard.generate_html()``, never the committed ``index.html``) and reads the sentences
its JavaScript writes - the second step a payload check cannot see (``plan/claims-mutation-audit.md``).

A link is **researched** (``industry_links.json``: what a source says the business depends on) and
a share is **measured** (how prices moved). The page states a link only from the first and shows
the second beside it.

Two kinds of test, per CLAUDE.md row "premise->red":

* hand-made fixtures with literal expected text, for every branch - a link the price followed, one
  it did not, one it moved against, a link with no price series, a company pinned apart from its
  industry, an industry researched with nothing found, one never researched, no block at all;
* the published payload, for every stock and every industry it carries - skipped loudly while the
  published context file has no ``industries`` block (it arrives with the first data run after
  2026-12-13). Nothing names a stock, a run or a day, and nothing reads the clock.

Claims: ``context.researched_links``, ``context.commodity_tie``, ``context.commodity_price``,
``context.industry_tie``, ``context.industry_medians``. The data loop's publish gate runs this
module because those claims name it.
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
from tests.examples import payload_files as _payload_files  # noqa: E402 - every payload file, buckets included
sys.path.insert(0, str(ROOT))

import generate_dashboard as gd  # noqa: E402
import industry_view as iv  # noqa: E402
from tests import sheet_warm  # noqa: E402

try:
    from playwright import sync_api
except Exception:  # noqa: BLE001
    sync_api = None

FILES = _payload_files()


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
# six rows so the member table has real ranks to print; the figures and sentences are literals.
FIXTURE_JS = """() => {
    const t = D.table_data.slice(0, 6).map(r => r.Ticker);
    const L = (d, k, r, w, sn) => ({ d: d, k: k, r: r, w: w, s: 'https://example.org/' + sn.toLowerCase().replace(/ /g, '-'), sn: sn });
    D.industries = { tie_threshold: 0.2, ind_threshold: 0.3, min_weeks: 40, min_others: 3, measured: 497, tied: 61, price_only: 14,
        researched: '2026-12-13', all: { n: 498, r1m: -0.0355, r3m: 0.0125 },
        stocks: { [t[5]]: [L('gold', 'gold', 'buys', 'It uses gold in its products.', 'Company filing')] },
        list: [ { n: 'Fixture Drillers', sec: 'Fixture Energy', t: [t[0], t[1], t[2]], r1m: -0.023, r3m: -0.115,
                  lk: [L('crude oil', 'oil', 'sells', 'It sells the oil it pumps.', 'EIA'), L('natural gas', 'gas', 'sells', 'It sells the gas it pumps.', 'EIA')] },
                { n: 'Fixture Pipelines', sec: 'Fixture Energy', t: [t[3]], r1m: 0.055, r3m: 0.02, lk: [] },
                { n: 'Fixture Airlines', sec: 'Fixture Travel', t: [t[4], t[5]], r1m: 0.031, r3m: 0.09,
                  lk: [L('jet fuel', 'oil', 'buys', 'Fuel is one of its largest costs.', 'BTS'), L('lithium', null, 'tied', 'Its batteries need lithium.', 'USGS')] } ] };
    D.market = Object.assign({}, D.market, { commodities: [
        { k: 'oil', label: 'Crude oil', short: 'Oil', unit: 'a barrel', source: 'FRED series DCOILWTICO, West Texas Intermediate spot',
          last: 84.21, date: '2026-12-08', c1m: -0.1077, c3m: -0.1061, c1y: 0.4263, measured: 497, tied: 29 },
        { k: 'gold', label: 'Gold', short: 'Gold', unit: 'an ounce', source: 'front-month gold futures, Yahoo Finance GC=F',
          last: 3743.7, date: '2026-12-11', c1m: -0.0642, c3m: -0.1509, c1y: -0.132, measured: 497, tied: 5 },
        { k: 'copper', label: 'Copper', short: 'Copper', unit: 'a pound', source: 'front-month copper futures, Yahoo Finance HG=F',
          last: 5.39, date: '2026-12-11', c1m: -0.1411, c3m: -0.167, c1y: -0.007, measured: 497, tied: 5 } ] });
    const ctx = [ { tie: [['oil', 0.363, 52]], io: [0.83, 52] },
                  { tie: [['oil', 0.05, 52]], io: [-0.04, 52] },
                  { tie: [['oil', -0.31, 52]], io: [0.12, 52] },
                  { ix: ['Fixture Drillers', 0.53, 52] },
                  { tie: [['oil', -0.284, 52]] },
                  { tie: [['gold', 0.31, 52]] } ];
    t.forEach((k, i) => { const s = D.stock_detail[k], c = Object.assign({}, s.ctx || {});
        s.flags = Object.assign({}, s.flags || {}, { is_bank: false });     // stated, never inherited from the day's stock
        delete c.tie; delete c.io; delete c.ix; delete c.vf;     // vf: APA, row 1 on 2026-12-16, carries one
        s.ctx = Object.assign(c, ctx[i], { r1m: [-0.034, 0.004, -0.071, 0.055, 0.02, 0.042][i] }); });
    IND_SRC = null;
    return t;
}"""


@pytest.fixture()
def fixture(page):
    saved = page.evaluate("() => { window.__ind = [D.industries, D.market, JSON.stringify(D.table_data.slice(0, 6).map(r => D.stock_detail[r.Ticker].ctx || null)), "
                          "JSON.stringify(D.table_data.slice(0, 6).map(r => D.stock_detail[r.Ticker].flags || null))]; return 1; }")
    assert saved == 1
    tickers = page.evaluate(FIXTURE_JS)
    yield tickers
    page.evaluate("""() => { const [i, m, c, f] = window.__ind; D.industries = i; D.market = m;
        JSON.parse(f).forEach((x, k) => { const s = D.stock_detail[D.table_data[k].Ticker]; if (x === null) delete s.flags; else s.flags = x; });
        JSON.parse(c).forEach((x, k) => { const s = D.stock_detail[D.table_data[k].Ticker]; if (x === null) delete s.ctx; else s.ctx = x; });
        IND_SRC = null; IN_DONE = false; document.getElementById('industries-body').innerHTML = ''; }""")


CARD_JS = ("t => { const s = D.stock_detail[t]; return { bits: ctxBits(s), card: movesCard(t, s.ctx || {}), "
           "note: tieNote(s) }; }")
HEAD = "What moves this stock Share of its moves 1 month "
# the definition opens from "How this is worked out"; the caveat after it is always on the card
_SHARE = (" Share is how much of this stock’s weekly moves each explained over the past year, the market’s move taken "
          "out of both; a striped bar moved the opposite way. 1 month is that commodity’s or industry’s own move.")
GLOSS = _SHARE + " Links are researched for its industry. Bars show how prices moved, not why."
GLOSS_OWN = _SHARE + " Links are researched for this company. Bars show how prices moved, not why."
# a company that sells a commodity, and is not scored as a bank (claim context.sells_valuation)
VAL = (" Its Valuation score reads its latest year’s revenue, earnings and cash flow, so a strong year "
       "for what it sells can raise that score.")
GLOSS_NONE = _SHARE + " Bars show how prices moved, not why."
NOTE_TAIL = " The score has no input for commodity prices. ›"


# --------------------------------------------------------------------------- context.researched_links
def test_a_linked_stock_says_what_its_business_is_tied_to_first_and_the_card_shows_each_link_with_its_source(page, fixture):
    got = page.evaluate(CARD_JS, fixture[0])
    assert _text(got["bits"][0]) == "Revenue tied to crude oil and natural gas", got["bits"]
    assert _text(got["note"]) == "Revenue tied to crude oil and natural gas" + NOTE_TAIL
    assert _text(got["card"]) == (
        HEAD + "Crude oil its revenue 36% −10.8% It sells the oil it pumps. Its price has moved with crude oil. EIA "
        "Natural gas its revenue It sells the gas it pumps. EIA "                        # no price series for it in this run
        "Fixture Drillers its industry 83% −2.3% 3 companies in this run. See the industry" + VAL + GLOSS)
    assert 'href="https://example.org/eia" target="_blank" rel="noopener noreferrer">EIA</a>' in got["card"]


def test_costs_and_other_ties_are_worded_as_such_and_a_link_with_no_price_series_claims_no_figure(page, fixture):
    got = page.evaluate(CARD_JS, fixture[4])
    assert _text(got["bits"][0]) == "Costs tied to jet fuel, tied to lithium"
    assert _text(got["note"]) == "Costs tied to jet fuel, tied to lithium" + NOTE_TAIL
    assert _text(got["card"]) == (
        HEAD + "Jet fuel a cost 28% −10.8% Fuel is one of its largest costs. Its price has moved against crude oil. BTS "
        "Lithium tied to it Its batteries need lithium. USGS "
        "Fixture Airlines its industry — +3.1% 2 companies in this run, too few to measure against. See the industry" + GLOSS)
    assert got["card"].count("mv-against") == 1 and got["card"].count("mv-nobar") == 1 and got["card"].count("mv-plain") == 1


def test_a_company_pinned_apart_from_its_industry_shows_its_own_links(page, fixture):
    got = page.evaluate(CARD_JS, fixture[5])
    assert _text(got["bits"][0]) == "Costs tied to gold" and "jet fuel" not in _text(got["card"])
    assert _text(got["card"]).startswith(
        HEAD + "Gold a cost 31% −6.4% It uses gold in its products. Its price has moved with gold. Company filing "
        "Fixture Airlines its industry") and _text(got["card"]).endswith(GLOSS_OWN)


def test_a_researched_industry_with_no_link_says_none_was_found_and_an_unresearched_one_says_nothing(page, fixture):
    got = page.evaluate(CARD_JS, fixture[3])
    assert got["note"] == "" and not any("tied" in b.lower() for b in got["bits"])
    assert _text(got["card"]) == (
        HEAD + "No commodity link was found for this industry. "
        "Fixture Pipelines its industry 1 company in this run, too few to measure against. See the industry "
        "Fixture Drillers another industry 53% −2.3% It has moved more with this industry than with its own. "
        "See Fixture Drillers" + GLOSS_NONE)
    page.evaluate("() => { delete D.industries.list[1].lk; }")
    txt = _text(page.evaluate(CARD_JS, fixture[3])["card"])
    assert "No commodity link" not in txt and txt.startswith(HEAD + "Fixture Pipelines its industry"), \
        "none found is a finding; not researched is not"
    # a company set apart from its industry with no link of its own and no reading: nothing is stated
    page.evaluate("t => { D.industries.stocks[t] = []; delete D.industries.read; }", fixture[0])
    got = page.evaluate(CARD_JS, fixture[0])
    assert got["note"] == "" and _text(got["card"]).startswith(HEAD + "Fixture Drillers its industry 83%")
    # ... and once its own filing was read and named none (`read`, 2026-12-21), that is said - and its
    # industry's links are not
    page.evaluate("t => { D.industries.read = [t]; }", fixture[0])
    got = page.evaluate(CARD_JS, fixture[0])
    txt = _text(got["card"])
    assert got["note"] == "" and txt.startswith(
        HEAD + "No commodity link was found in its own filing. Fixture Drillers its industry 83%")
    assert "for this industry" not in txt and txt.endswith(GLOSS_NONE)


# --------------------------------------------------------------------------- context.sells_valuation
def test_a_company_that_sells_a_commodity_is_told_its_valuation_reads_the_latest_year(page, fixture):
    """research/2026-12-14-commodity-exposure-in-a-sector-relative-score.md section 8: once a card,
    for a revenue-side link only, and never for a bank, whose Valuation is P/B and earnings yield."""
    sells = _text(page.evaluate(CARD_JS, fixture[0])["card"])
    assert sells.count(VAL.strip()) == 1, "once a card, however many commodities it sells"
    for i in (3, 4, 5):                       # no link; costs and another tie; costs, pinned apart
        assert "Valuation score" not in _text(page.evaluate(CARD_JS, fixture[i])["card"]), i
    page.evaluate("t => { D.stock_detail[t].flags.is_bank = true; }", fixture[0])
    assert "Valuation score" not in _text(page.evaluate(CARD_JS, fixture[0])["card"]), "a bank's Valuation is not flows"
    page.evaluate("t => { D.stock_detail[t].flags.is_bank = false; }", fixture[0])
    assert not __import__("stock_summary").advice_terms_in(VAL)


def test_the_valuation_sentence_names_only_the_flows_the_stocks_own_score_read(page, fixture):
    """Synthesis 2026-12-16: with revenue read from the filings, APA's and XOM's Valuation had no
    EV/sales, so "reads its latest year's revenue" was false for them. ``ctx.vf`` (written by
    ``industry_view.valuation_flows``) names the flows read; absent, all three were."""
    t = fixture[0]
    page.evaluate("t => { D.stock_detail[t].ctx.vf = ['earnings', 'cash flow']; }", t)
    card = _text(page.evaluate(CARD_JS, t)["card"])
    assert ("Its Valuation score reads its latest year’s earnings and cash flow, so a strong year for what it "
            "sells can raise that score.") in card and "revenue, earnings" not in card
    page.evaluate("t => { D.stock_detail[t].ctx.vf = ['cash flow']; }", t)
    assert "reads its latest year’s cash flow, so" in _text(page.evaluate(CARD_JS, t)["card"])
    page.evaluate("t => { D.stock_detail[t].ctx.vf = []; }", t)
    assert "Valuation score" not in _text(page.evaluate(CARD_JS, t)["card"]), "read no flow: says nothing"
    page.evaluate("t => { delete D.stock_detail[t].ctx.vf; }", t)
    assert VAL.strip() in _text(page.evaluate(CARD_JS, t)["card"]), "positive control: all three read"


def test_valuation_flows_reads_the_stocks_own_percentiles():
    import industry_view as iv
    full = {"pct": {"ev_sales": 40, "earnings_yield": 70, "ev_ebitda": 60, "fcf_yield": 80}}
    assert iv.valuation_flows(full) is None
    no_rev = {"pct": {"ev_sales": None, "earnings_yield": 70, "ev_ebitda": 60, "fcf_yield": 80}}
    assert iv.valuation_flows(no_rev) == ["earnings", "cash flow"]
    assert iv.valuation_flows({"pct": {"fcf_yield": 80}}) == ["cash flow"]
    assert iv.valuation_flows({"pct": {}}) == []
    assert iv.valuation_flows({**no_rev, "wp": {"valuation": "bank"}}) is None, "a bank's card says nothing"
    assert iv.valuation_flows({**no_rev, "wp": {"quality": "pio_lowval"}}) == ["earnings", "cash flow"]


def test_the_valuation_the_sentence_describes_is_flows_over_the_latest_year():
    """What makes context.sells_valuation true: every metric with weight in the generic Valuation
    profile divides by (or into) revenue, earnings or cash flow measured over the trailing twelve
    months - nothing averaged over a cycle - and the bank profile, which the card leaves out, does not."""
    import yaml
    import factor_engine as fe
    import metric_lineage as ml
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    prof = fe.metric_weight_profiles(cfg, "valuation")
    weighted = sorted(m for m, w in prof["generic"].items() if w > 0)
    assert weighted == ["earnings_yield", "ev_ebitda", "ev_sales", "fcf_yield"], weighted
    flows = {"earnings_yield": "netIncome", "ev_ebitda": "ebitda_used", "ev_sales": "totalRevenue", "fcf_yield": "fcf_used"}
    for m in weighted:
        assert flows[m] in [i[1] for i in ml.LINEAGE[m]["inputs"]], m
        assert re.search(r"(?i)trailing-12-month|\(TTM\)", (ml.LINEAGE[m]["how"] or "") + " ".join(i[0] for i in ml.LINEAGE[m]["inputs"])), m
    assert prof["bank"]["pb_ratio"] > 0, "the bank exception is the reason the card checks is_bank"
    import industry_view as iv
    assert sorted(iv.VALUATION_FLOWS) == weighted, "valuation_flows must name every weighted metric's flow"
    assert iv.VALUATION_FLOWS["ev_sales"] == "revenue" and set(iv.VALUATION_FLOWS.values()) == set(iv.FLOW_ORDER)


def test_a_price_pattern_alone_names_nothing(page, fixture):
    """The owner's three examples: a share price that moved with a commodity its business has
    nothing to do with. Without a researched link no surface names the commodity."""
    page.evaluate("t => { D.stock_detail[t].ctx.tie = [['copper', 0.6, 52], ['gold', 0.4, 52]]; }", fixture[3])
    got = page.evaluate(CARD_JS, fixture[3])
    text = _text(got["card"]) + " " + " ".join(got["bits"]) + got["note"]
    assert "opper" not in text and "old" not in text.replace("threshold", ""), text[:200]


# --------------------------------------------------------------------------- context.commodity_tie
def test_the_card_says_whether_the_price_has_followed_each_link(page, fixture):
    followed, not_followed, against = (page.evaluate(CARD_JS, fixture[i])["card"] for i in (0, 1, 2))
    assert "Crude oil its revenue 36% −10.8% It sells the oil it pumps. Its price has moved with crude oil." in _text(followed)
    assert "Crude oil its revenue 5% −10.8% It sells the oil it pumps. Its price has not followed crude oil this year." in _text(not_followed)
    assert "Crude oil its revenue 31% −10.8% It sells the oil it pumps. Its price has moved against crude oil." in _text(against)
    assert "mv-against" in against and "mv-against" not in followed and "mv-against" not in not_followed
    widths = [float(re.search(r'<i style="width:([\d.]+)%"', c).group(1)) for c in (followed, not_followed, against)]
    assert widths == [36.3, 5.0, 31.0], "a bar is as long as its share"
    page.evaluate("t => { D.stock_detail[t].ctx.tie = [['oil', 0.2, 52]]; }", fixture[1])
    assert "Its price has moved with crude oil." in _text(page.evaluate(CARD_JS, fixture[1])["card"]), "at the threshold"
    page.evaluate("t => { D.stock_detail[t].ctx.tie = [['oil', -0.199, 52]]; }", fixture[1])
    assert "has not followed crude oil" in _text(page.evaluate(CARD_JS, fixture[1])["card"]), "a hair under it"


def test_the_first_screen_of_a_linked_stocks_sheet_says_so_and_leads_to_the_card(page, fixture):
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
    page.evaluate("t => openStockDetail(t)", fixture[3])     # no link: no note, and none left over from the last stock
    page.wait_for_function("t => document.getElementById('modal-ticker').textContent.includes(t)", arg=fixture[3], timeout=10000)
    assert page.evaluate("document.getElementById('modal-tie').innerHTML") == ""
    page.evaluate("closeModal()")


def test_without_an_industries_block_no_stock_claims_a_link_and_the_section_says_so(page, fixture):
    page.evaluate("() => { D.industries = undefined; IND_SRC = null; IN_DONE = false; renderIndustries(); }")
    got = page.evaluate(CARD_JS, fixture[0])
    assert got["card"] == "" and got["note"] == "" and not any("tied" in b.lower() for b in got["bits"])
    assert _text(page.evaluate("document.getElementById('industries-body').innerHTML")) == \
        "The industry view arrives with the next data run."


# --------------------------------------------------------------------------- context.commodity_price
@pytest.mark.parametrize("c1m, want", [(-0.1077, "−10.8%"), (0.0421, "+4.2%"), (0.0, "0.0%")])
def test_a_links_one_month_figure_is_the_commoditys_and_its_price_is_on_the_figure(page, fixture, c1m, want):
    page.evaluate("v => { commOf('oil').c1m = v; }", c1m)
    card = page.evaluate(CARD_JS, fixture[0])["card"]
    assert _text(card).startswith(HEAD + "Crude oil its revenue 36% " + want + " It sells")
    assert 'title="$84.21 a barrel, Dec 8"' in card


# --------------------------------------------------------------------------- context.industry_tie
def test_the_industry_row_gives_the_stocks_tie_to_the_others_in_it_and_the_industrys_month(page, fixture):
    assert "Fixture Drillers its industry 83% −2.3% 3 companies in this run. See the industry" in _text(page.evaluate(CARD_JS, fixture[0])["card"])
    assert "Fixture Drillers its industry 0% −2.3% 3 companies in this run." in _text(page.evaluate(CARD_JS, fixture[1])["card"]), \
        "it moved against them: no share of its moves, not a negative one"
    assert "Fixture Drillers its industry 12% −2.3%" in _text(page.evaluate(CARD_JS, fixture[2])["card"])


def test_another_industry_is_a_row_with_its_share_and_a_way_to_it(page, fixture):
    assert "Fixture Drillers another industry 53% −2.3% It has moved more with this industry than with its own. See Fixture Drillers" \
        in _text(page.evaluate(CARD_JS, fixture[3])["card"])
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


def test_the_section_lists_each_commodity_and_each_industry_under_its_sector_with_what_it_is_tied_to(page, fixture):
    got = page.evaluate(SECTION_JS)
    assert [_text(r) for r in got["comm"]] == [
        "Crude oil $84.21 a barrel, Dec 8 −10.8% −10.6% 29", "Gold $3,743.70 an ounce, Dec 11 −6.4% −15.1% 5",
        "Copper $5.39 a pound, Dec 11 −14.1% −16.7% 5"]
    assert _text(got["note"]) == (
        "Stocks: companies whose business is tied to it, from company filings and agency sources. In an industry’s "
        "table, Moves with is the share of a stock’s weekly moves the commodity’s explained over the past year, the "
        "market’s taken out of both. That is how prices moved, not why.")
    assert _text(got["foot"]).endswith(
        "Prices: crude oil, FRED series DCOILWTICO, West Texas Intermediate spot; gold, front-month gold futures, "
        "Yahoo Finance GC=F; copper, front-month copper futures, Yahoo Finance HG=F.")
    assert [_text(s["head"]) for s in got["sectors"]] == [
        "Fixture Energy 2 industries · 4 companies", "Fixture Travel 1 industry · 2 companies"]
    assert [[_text(i) for i in s["inds"]] for s in got["sectors"]] == [
        ["Fixture Drillers Revenue tied to crude oil and natural gas 3 companies −2.3%", "Fixture Pipelines 1 company +5.5%"],
        ["Fixture Airlines Costs tied to jet fuel, tied to lithium 2 companies +3.1%"]]
    page.evaluate("() => { D.market = Object.assign({}, D.market); delete D.market.commodities; }")
    got = page.evaluate(SECTION_JS)
    assert got["comm"] == [] and got["note"] == "" and "Prices:" not in got["foot"], "no price series, no price claimed"
    assert "Revenue tied to crude oil" in _text(got["sectors"][0]["inds"][0]), "the link is research, not a price: it stays"


def test_opening_an_industry_prints_its_links_and_its_members_in_the_payloads_order_with_their_own_figures(page, fixture, data):
    page.evaluate(SECTION_JS)
    got = page.evaluate("""() => { const d = document.querySelector('details.in-ind[data-ind="Fixture Drillers"]');
        d.parentNode.open = true; d.open = true; inMembers(d);
        return { lines: [...d.querySelectorAll('.in-line')].map(x => x.innerHTML),
                 rows: [...d.querySelectorAll('tbody tr')].map(r => [...r.children].map(c => c.innerHTML)) }; }""")
    assert [_text(x) for x in got["lines"]] == [
        "Median one-month move −2.3%, three-month −11.5%. All 498 stocks: −3.5% and +1.3%.",
        "Revenue tied to crude oil. It sells the oil it pumps. EIA", "Revenue tied to natural gas. It sells the gas it pumps. EIA"]
    rows = {r["Ticker"]: r for r in data["table_data"]}
    want_move, want_tie, bold = ["−3.4%", "+0.4%", "−7.1%"], ["+36% oil", "+5% oil", "−31% oil"], [True, False, True]
    assert len(got["rows"]) == 3
    for i, cells in enumerate(got["rows"]):
        t = fixture[i]
        assert _text(cells[0]) == str(rows[t]["Rank"])
        assert _text(cells[1]).startswith(t + " ") or _text(cells[1]) == t
        assert _text(cells[2]) == f"{rows[t]['Composite']:.1f}"
        assert _text(cells[3]) == want_move[i] and _text(cells[4]) == want_tie[i]
        assert ("<b>" in cells[4]) is bold[i], "bold marks a share at the threshold, and only that"
    one = page.evaluate("""() => { const d = document.querySelector('details.in-ind[data-ind="Fixture Pipelines"]');
        d.parentNode.open = true; d.open = true; inMembers(d);
        return { n: d.querySelectorAll('.in-line').length, tie: d.querySelector('tbody tr').children[4].innerHTML }; }""")
    assert one["n"] == 1 and _text(one["tie"]) == "—"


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
    assert "Costs tied to jet fuel" in page.evaluate("document.getElementById('modal-ctx-teaser').innerText")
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


def test_on_a_phone_the_open_section_and_the_card_fit_the_screen(browser, site):
    ctx, pg, errors = _open(browser, site, 375)
    try:
        # The premise is the closed section's own height once its summary line is written: the
        # line arrives with the context file, after the page is usable, so a height read before it
        # is a different section (the rehearsal of the first payload to carry the block, 2026-12-13).
        pg.evaluate(FIXTURE_JS)
        pg.evaluate("contextMetas()")
        pg.evaluate("document.fonts ? document.fonts.ready.then(() => 1) : 1")     # a late web font re-wraps the line
        closed = "Math.round(document.getElementById('sec-industries').getBoundingClientRect().height)"
        assert pg.evaluate("document.getElementById('meta-industries').textContent") == "3 industries · 61 companies tied to a commodity"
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
            right: Math.max(...[...document.querySelectorAll('#industries-body *')].map(e => e.getBoundingClientRect().right)) })""")
        assert got["comm"] == 3, got
        assert got["over"] <= 0 and got["inner"] <= 1 and got["right"] <= 375 and got["cut"] == "ellipsis", got
        pg.evaluate("toggleSection('sec-industries')")
        # wait for the height rather than read it once: the fold animates, and a loaded parallel
        # suite caught it 5px short of closed (gate 1, 2026-12-13)
        try:
            pg.wait_for_function("h => " + closed + " === h", arg=before, timeout=8000)
        except Exception:  # noqa: BLE001 - the assertion below reports what was seen
            pass
        assert pg.evaluate(closed) == before, "closed again, the section is as short as it was"
        # the card, in the sheet: every row inside the card, the page not wider than the screen
        tickers = pg.evaluate("D.table_data.slice(0, 6).map(r => r.Ticker)")
        pg.evaluate("t => openStockDetail(t)", tickers[4])
        pg.wait_for_function("document.querySelector('#modal-context #ctx-tie .mv-row')", timeout=10000)
        folded = pg.evaluate("""() => { const p = document.querySelector('#ctx-tie .ctx-why'), b = p.previousElementSibling;
            return [b.textContent, b.getAttribute('aria-expanded'), getComputedStyle(p).display,
                    getComputedStyle(document.querySelector('#ctx-tie .ctx-gloss')).display]; }""")
        assert folded == ["How this is worked out", "false", "none", "block"], "the definition is folded; the caveat never is"
        card = pg.evaluate("""() => { const c = document.getElementById('ctx-tie'), b = c.getBoundingClientRect();
            return { over: document.documentElement.scrollWidth - document.documentElement.clientWidth, rows: c.querySelectorAll('.mv-row').length,
                out: [...c.querySelectorAll('*')].filter(e => { const r = e.getBoundingClientRect(); return r.width && (r.right > b.right + 1 || r.left < b.left - 1); }).map(e => e.className),
                inner: [...c.querySelectorAll('*')].filter(e => e.scrollWidth - e.clientWidth > 1).map(e => e.className + ' ' + e.scrollWidth + '/' + e.clientWidth) }; }""")
        assert card["rows"] == 3 and card["over"] <= 0 and not card["out"] and not card["inner"], card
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


def _links_of(ind: dict) -> dict:
    out, apart = {}, ind.get("stocks") or {}
    for r in ind["list"]:
        for t in r["t"]:
            out[t] = apart[t] if t in apart else r.get("lk") or []      # set apart with no link: nothing is stated
    return out


def test_every_published_link_is_sourced_and_no_commodity_is_named_without_one(page, context):
    ind = _published(context)
    ctxs = {t: (c or {}) for t, c in (context.get("ctx") or {}).items()}
    comm = {m["k"]: m for m in (context.get("market") or {}).get("commodities") or []}
    links = _links_of(ind)
    if not any(links.values()):
        pytest.skip("MISSING DATA: the published run carries no researched links")
    assert ind["tie_threshold"] == iv.TIE_THRESHOLD and ind["min_weeks"] == iv.MIN_WEEKS
    assert set(comm) <= {c["k"] for c in iv.COMMODITIES}
    assert ind["tied"] == sum(1 for lk in links.values() if lk)
    for k, m in comm.items():
        assert m["tied"] == sum(1 for lk in links.values() if any(x["k"] == k for x in lk)), k
        assert "d" not in m and "v" not in m, "the daily history stays out of the page"
    for lk in links.values():
        for x in lk:
            assert x["s"].startswith("https://") and x["w"] and x["sn"] and x["r"] in iv.ROLES, x
    cards = page.evaluate("ts => Object.fromEntries(ts.map(t => { const s = D.stock_detail[t] || {}; "
                          "return [t, [movesCard(t, s.ctx || {}), tieNote(s)]]; }))", sorted(links))
    labels = {m["label"].lower() for m in comm.values()}
    bad = []
    for t, lk in links.items():
        card, note = _text(cards[t][0]), _text(cards[t][1])
        ties = ctxs.get(t, {}).get("tie") or []
        want_keys = list(dict.fromkeys(x["k"] for x in lk if x["k"] in comm))
        if [x[0] for x in ties] != [k for k in want_keys if k in [y[0] for y in ties]] or not {x[0] for x in ties} <= set(want_keys) \
                or any(x[2] < ind["min_weeks"] for x in ties):
            bad.append((t, "a tie the links do not name, or out of order", ties, want_keys))
            continue
        if bool(lk) != bool(note):
            bad.append((t, "note", note[:60]))
        for x in lk:
            if x["w"] not in card or x["sn"] not in card or (x["d"][0].upper() + x["d"][1:]) not in card:
                bad.append((t, "link not printed", x["d"]))
        for k, share, _n in ties:
            lab = comm[k]["label"].lower()
            verdict = ("has moved with " if share >= ind["tie_threshold"] else "has moved against " if share <= -ind["tie_threshold"]
                       else "has not followed ") + lab
            if verdict not in card:
                bad.append((t, "verdict", verdict))
        named = {lab for lab in labels if ("with " + lab) in card or ("against " + lab) in card or ("followed " + lab) in card}
        if named != {comm[x[0]]["label"].lower() for x in ties}:
            bad.append((t, "a commodity named without a link", sorted(named)))
    assert not bad, bad[:5]


def test_every_published_industry_figure_follows_from_its_members(page, context, data):
    ind = _published(context)
    ctxs = {t: (c or {}) for t, c in (context.get("ctx") or {}).items()}
    rank = {r["Ticker"]: r["Rank"] for r in data["table_data"]}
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
        assert "tie" not in r, "an industry is marked by its researched link, never by a count of prices"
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
    got = page.evaluate("ts => Object.fromEntries(ts.map(t => [t, movesCard(t, (D.stock_detail[t] || {}).ctx || {})]))", sorted(own))
    bad = []
    for t in own:
        txt, c = _text(got[t]), ctxs.get(t, {})
        m = re.search(r" another industry ([\d.]+)% ", txt)
        if (t in named) != bool(m) or (m and (abs(float(m.group(1)) - named[t][1] * 100) > 1
                                              or (named[t][0] + " another industry") not in txt)):
            bad.append((t, txt[-260:], named.get(t)))
        o = re.search(re.escape(own[t]["n"]) + r" its industry ([\d.]+)% ", txt)      # a share under 1% prints a decimal
        if bool(c.get("io")) != bool(o) or (o and abs(float(o.group(1)) - max(c["io"][0], 0) * 100) > 1):
            bad.append((t, txt[:200], c.get("io")))
    assert not bad, bad[:5]
