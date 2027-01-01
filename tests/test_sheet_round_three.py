"""The stock sheet, round three (owner-run, 2026-10-27; ``plan/ui-elevation.md`` "Round three - the
sheet").

What this pins:

- **the scroll-spy** - a tab the reader chose stays lit until they scroll by hand (Price targets and
  Peers used to light Data, because the sheet ends before they reach its top), and scrolling freely
  lights every shown tab in order over the sheet's last screen;
- **Company snapshot has a tab** ("Financials"), in reading order;
- **the first open is warm** - once the page is idle the top stock's sheet is laid out unseen, one
  section at a time, and leaves nothing behind: the sheet closed, no history entry, no title, focus
  untouched, and a reader who opens a stock first ends it;
- **an unscored category says why** (claim ``drilldown.unscored_category``): the engine's rule, the
  published payload agreeing with it on every stock, and the display-only ``flags.px_rejected``;
- **empty sections say so**, and **sector peers** open their own sheet, show their rank and name
  their remove buttons.

Presentation only, except ``flags.px_rejected`` (display-only, never scored). Browser tests skip
loudly where Playwright or Chromium is missing, like ``test_dashboard_browser``; every wait is a
condition with an 8 s timeout.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import generate_dashboard as gd

ROOT = Path(__file__).resolve().parent.parent
PAGE = ROOT / "index.html"
PAYLOAD = ROOT / "dashboard_data.js"
from tests import examples  # noqa: E402 - the stock a browser test opens (2026-11-04)
from tests import sheet_warm  # noqa: E402
WAIT = 8000
CATS = ["valuation", "quality", "growth", "momentum", "risk", "revisions", "size", "investment"]

pytestmark = pytest.mark.skipif(not PAGE.exists() or not PAYLOAD.exists(),
                                reason="generated dashboard not present")


def _payload() -> dict:
    txt = PAYLOAD.read_text(encoding="utf-8")
    data = json.loads(txt[txt.index("{"):txt.rindex("}") + 1])
    # every shard folded back (`pct` is in dashboard_detail.js since 2026-11-26), as the page has it
    sys.path.insert(0, str(ROOT / "scripts"))
    import check_run_health as health
    return health.fold_shards(data, health._dir_reader(ROOT))


@pytest.fixture(scope="module")
def cfg():
    import yaml
    with open(ROOT / "config.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# an unscored category, without a browser
# ---------------------------------------------------------------------------

def test_the_engine_leaves_a_category_unscored_only_when_no_weighted_metric_has_data(cfg):
    """The rule the sheet states, run through the engine itself: blank every weighted Momentum
    metric for one stock and Momentum goes NaN; leave one and it is scored; blank only a
    zero-weight one and nothing changes."""
    from factor_engine import compute_category_scores, compute_sector_percentiles, metric_weight_profiles
    from tests.test_scoring import _make_df

    weighted = [m for m, w in metric_weight_profiles(cfg, "momentum")["generic"].items() if w > 0]
    unweighted = [m for m, w in metric_weight_profiles(cfg, "momentum")["generic"].items() if not w > 0]
    assert weighted, "momentum has no weighted metric"

    def score(blank):
        df = _make_df(60)
        v = df.index[0]
        for m in blank:
            df.loc[v, m] = np.nan
        df = compute_category_scores(compute_sector_percentiles(df), cfg)
        return df.loc[v, "momentum_score"]

    assert pd.isna(score(weighted))
    assert pd.notna(score(weighted[1:]))
    if unweighted:
        assert pd.notna(score(unweighted))


def test_every_published_unscored_category_has_no_weighted_metric_with_data():
    """On the published payload, in both directions: a category is null exactly when no metric
    carrying weight in the table this stock was scored with (``wp``) has a percentile - so the
    reason the sheet prints is the engine's, for every stock."""
    D = _payload()
    profiles = D["weights"]["profiles"]
    unscored = 0
    for t, s in D["stock_detail"].items():
        for c in CATS:
            table = profiles[c].get((s.get("wp") or {}).get(c) or "generic") or profiles[c]["generic"]
            weighted = [m for m, w in table.items() if w and w > 0]
            has = [m for m in weighted if s["pct"].get(m) is not None]
            assert (s["cat_scores"].get(c) is None) == (not has), (t, c, has)
            unscored += s["cat_scores"].get(c) is None
    # No floor on ``unscored``: a run in which every category is scored is a good day, not a red
    # one (CLAUDE.md row "data->red", 2026-11-03). The browser test below builds its own unscored
    # category when the day's data has none.


def test_the_price_history_categories_are_built_only_from_the_price_history(cfg):
    """The sheet names a rejected price history on Momentum and Risk only, because every metric
    that carries weight in either - in every weight table - is withheld when the series is
    rejected (``compute_metrics`` on a rejected record), and the page's list says the same."""
    from factor_engine import PRICE_SERIES_DERIVED_FIELDS, compute_metrics, metric_weight_profiles
    raw = {"Ticker": "TEST", "Company": "Test Co", "Sector": "Consumer Staples",
           "currentPrice": 48.73, "fiftyTwoWeekHigh": 50.17,
           "_price_series_rejected": "series mixes pre- and post-split prices"}
    for f in PRICE_SERIES_DERIVED_FIELDS:
        raw[f] = np.nan
    row = compute_metrics([raw], pd.Series(dtype=float), risk_free_rate=0.045).iloc[0]
    for cat in ("momentum", "risk"):
        for table in metric_weight_profiles(cfg, cat).values():
            for m, w in table.items():
                if w and w > 0:
                    assert pd.isna(row[m]), (cat, m, row[m])
    js = gd._js_workings()
    assert "const PRICE_HISTORY_CATS = ['momentum', 'risk'];" in js


def test_the_rejection_reason_is_published_and_never_scored():
    """``flags.px_rejected`` carries the engine's own reason string, null otherwise, and is
    display-only: no scoring module reads it and it never appears in ``raw`` / ``pct``."""
    from tests.test_bot_payload_contract import _frame
    df = _frame()
    df["_price_series_rejected"] = ["series mixes pre- and post-split prices across a 2:1 split", None, np.nan]
    detail = json.loads(gd.prepare_dashboard_data({
        "df": df, "meta": {"run_date": "2026-10-27", "start_time": "2026-10-27T02:00:00"},
        "weights": {}, "sens_df": None, "corr_df": None, "cfg": {},
    }))["stock_detail"]
    assert detail["AAA"]["flags"]["px_rejected"].startswith("series mixes")
    assert detail["BRK-B"]["flags"]["px_rejected"] is None
    assert detail["CCC"]["flags"]["px_rejected"] is None
    for s in detail.values():
        assert "px_rejected" not in (s.get("raw") or {}) and "px_rejected" not in (s.get("pct") or {})
    for mod in ("factor_engine.py", "run_screener.py", "portfolio_constructor.py", "presets.py", "calc_trace.py"):
        assert "px_rejected" not in (ROOT / mod).read_text(encoding="utf-8"), mod


# ---------------------------------------------------------------------------
# markup
# ---------------------------------------------------------------------------

def test_company_snapshot_has_a_tab_in_reading_order():
    html = PAGE.read_text(encoding="utf-8")
    nav = html[html.index('class="modal-nav"'):]
    nav = nav[:nav.index("</nav>")]
    targets = re.findall(r"goToModal\('([a-z-]+)'\)", nav)
    assert targets[-3:] == ["section-snapshot", "section-peers", "section-provenance"]
    assert targets[0] == "section-price-targets"  # the analysts' range leads the sheet (owner, 2027-01-01)
    assert ">Financials</a>" in nav


# ---------------------------------------------------------------------------
# in a browser
# ---------------------------------------------------------------------------

sync_api = pytest.importorskip("playwright.sync_api", reason="playwright not installed")


@pytest.fixture(scope="module")
def browser():
    with sync_api.sync_playwright() as p:
        try:
            b = p.chromium.launch()
        except Exception as exc:  # noqa: BLE001
            pytest.skip(f"no usable chromium: {exc}")
        yield b
        b.close()


def _open(browser, width=1280, height=900, touch=False, hash_=""):
    ctx = browser.new_context(viewport={"width": width, "height": height}, has_touch=touch, is_mobile=touch)
    page = ctx.new_page()
    errors: list[str] = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(PAGE.as_uri() + hash_, wait_until="load", timeout=60000)
    page.wait_for_function("document.querySelectorAll('#universe-tbody tr[data-t]').length > 0", timeout=30000)
    return ctx, page, errors


def _sheet(page, t):
    page.evaluate(f"openStockDetail({json.dumps(t)})")
    page.wait_for_function("document.getElementById('stock-modal').style.display === 'flex'", timeout=WAIT)


def _detail_in(page, probe="JPM"):
    """Wait until ``dashboard_detail.js`` has arrived *and been merged* into ``D.stock_detail``.

    A test that writes into the payload and then opens a sheet has to do this first, because the
    sheet-only fields are fetched on demand (2026-11-08) and the loader's merge would otherwise
    put back exactly what the test deleted - which is a flake, not a failure: the pre-warm
    usually wins the race on a local file:// page and loses it under load.

    Both halves are waited on deliberately. ``DETAIL_LOADED`` says the script evaluated;
    ``financials`` being present on a stock says the *merge* ran, which is the step that would
    undo the write. Every stock has a ``financials`` block on a good run."""
    # Every file asked for (one per bucket since 2026-12-24 - a test writing into any stock needs
    # them all merged first), then the page-wide flag, then a stock carrying the block.
    page.evaluate("ensureDetail()")
    page.wait_for_function("typeof DETAIL_LOADED !== 'undefined' && DETAIL_LOADED", timeout=WAIT)
    page.wait_for_function("(t) => !!(D.stock_detail[t] || {}).financials", arg=probe, timeout=WAIT)


def _settled(page):
    """The context payload is in (its arrival re-renders Before you decide, which moves every section
    below it), the detail shard is in (since 2026-11-26 it carries `pct`, and its arrival redraws the
    category workings - the 11-26 13:00 gate 1 timed out here under parallel load without this wait),
    and the sheet's body has stopped scrolling for ten frames."""
    page.wait_for_function("typeof CTX_LOADED !== 'undefined' && CTX_LOADED", timeout=WAIT)
    sheet_warm.detail_loaded(page)
    page.wait_for_function("""() => new Promise(r => { const b = document.querySelector('#stock-modal .modal-body');
        let last = -1, same = 0; const f = () => { if (b.scrollTop === last) same++; else { same = 0; last = b.scrollTop; }
        if (same >= 10) r(true); else requestAnimationFrame(f); }; f(); })""", timeout=WAIT)


def _arrived(page, sid):
    """The jump to a section is over: its top is at the top of the body, or the body is at its end."""
    page.wait_for_function(f"""() => {{ const b = document.querySelector('#stock-modal .modal-body'), el = document.getElementById('{sid}');
        return el.getBoundingClientRect().top - b.getBoundingClientRect().top <= 10 || b.scrollTop + b.clientHeight >= b.scrollHeight - 2; }}""",
                           timeout=WAIT)
    _settled(page)


LIT = "(() => { const a = document.querySelector('#stock-modal .modal-nav a.active'); return a ? a.getAttribute('href').slice(1) : null; })()"


def test_a_chosen_tab_stays_lit_at_the_end_of_the_sheet(browser):
    """APA at 1280: Price targets and Peers cannot reach the top of a sheet that ends below them,
    and both used to light Data. Each tab, clicked in turn, lights itself and is aria-current."""
    ctx, page, errors = _open(browser)
    try:
        _sheet(page, examples.stock("APA"))
        _settled(page)
        tabs = page.evaluate("[...document.querySelectorAll('#stock-modal .modal-nav a')].filter(a => !a.hidden).map(a => a.getAttribute('href').slice(1))")
        assert "section-snapshot" in tabs
        for t in tabs:
            page.click(f"#stock-modal .modal-nav a[href='#{t}']")
            page.wait_for_function(f"""() => {{ const a = document.querySelector("#stock-modal .modal-nav a[href='#{t}']");
                return a.classList.contains('active') && a.getAttribute('aria-current') === 'location' &&
                       document.querySelectorAll('#stock-modal .modal-nav a.active').length === 1; }}""", timeout=WAIT)
        # still lit once the smooth scroll has settled at the end of the sheet
        _arrived(page, "section-provenance")
        assert page.evaluate(LIT) == "section-provenance"
        page.click("#stock-modal .modal-nav a[href='#section-peers']")
        page.wait_for_function(f"{LIT} === 'section-peers'", timeout=WAIT)
        _arrived(page, "section-peers")
        assert page.evaluate(LIT) == "section-peers"
        # the reader scrolling by hand releases it: back at the top, the first tab is lit
        page.mouse.move(900, 500)
        page.mouse.wheel(0, -400)
        page.wait_for_function("SPY_PIN === null", timeout=WAIT)
        page.evaluate("document.querySelector('#stock-modal .modal-body').scrollTop = 0")
        # the sheet's first section is lit: the analysts' range since 2027-01-01 (owner), Scores before
        first = page.evaluate("document.querySelector('#stock-modal .modal-nav a:not([hidden])').getAttribute('href').slice(1)")
        assert first == "section-price-targets"
        page.wait_for_function(f"{LIT} === '{first}'", timeout=WAIT)
        assert errors == []
    finally:
        ctx.close()


def test_scrolling_freely_lights_every_tab_in_order(browser):
    """With every section open, stepping down the sheet lights the shown tabs in reading order -
    none skipped, none out of order - and the last one at the bottom."""
    ctx, page, errors = _open(browser, 375, 812, touch=True)
    try:
        _sheet(page, "JPM")
        _settled(page)
        page.evaluate("document.querySelectorAll('#stock-modal .collapsible.collapsed').forEach(s => s.classList.remove('collapsed'))")
        tabs = page.evaluate("[...document.querySelectorAll('#stock-modal .modal-nav a')].filter(a => !a.hidden).map(a => a.getAttribute('href').slice(1))")
        seen = page.evaluate("""async () => {
            const b = document.querySelector('#stock-modal .modal-body');
            const frame = () => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)));
            const out = [];
            for (let y = 0; ; y += 60) {
                b.scrollTop = y;
                await frame();
                const a = document.querySelector('#stock-modal .modal-nav a.active');
                const id = a && a.getAttribute('href').slice(1);
                if (id && out[out.length - 1] !== id) out.push(id);
                if (b.scrollTop + b.clientHeight >= b.scrollHeight - 1) break;
            }
            return out; }""")
        assert seen == tabs, (seen, tabs)
        assert errors == []
    finally:
        ctx.close()


WARM_DONE = "typeof SHEET_WARM !== 'undefined' && SHEET_WARM.state === 'done'"


def test_the_first_sheet_is_laid_out_unseen_and_leaves_nothing_behind(browser):
    ctx, page, errors = _open(browser, 375, 812, touch=True)
    try:
        before = page.evaluate("({ title: document.title, url: location.href, hist: history.length, focus: document.activeElement === document.body })")
        page.wait_for_function(WARM_DONE, timeout=WAIT)
        st = page.evaluate("""() => ({ ticker: SHEET_WARM.ticker, open: sheetOpen(), display: document.getElementById('stock-modal').style.display,
            warm: document.querySelectorAll('#stock-modal.sheet-warm, #stock-modal .warm-skip').length,
            filled: document.getElementById('modal-ticker').textContent,
            title: document.title, url: location.href, hist: history.length, focus: document.activeElement === document.body,
            overflow: document.body.style.overflow })""")
        top = page.evaluate("D.table_data.slice().sort((a, b) => a.Rank - b.Rank)[0].Ticker")
        assert st["ticker"] == top and st["filled"] == top          # it did lay out the top stock
        assert st["open"] is False and st["display"] == "none" and st["warm"] == 0
        assert (st["title"], st["url"], st["hist"], st["focus"]) == (before["title"], before["url"], before["hist"], before["focus"])
        assert st["overflow"] == ""
        # a real open after it is an ordinary open, of the stock asked for
        _sheet(page, "JPM")
        assert page.evaluate("document.getElementById('modal-ticker').textContent") == "JPM"
        assert page.evaluate("getComputedStyle(document.getElementById('stock-modal')).visibility") == "visible"
        assert errors == []
    finally:
        ctx.close()


def test_opening_a_stock_first_ends_the_warm_up(browser):
    ctx, page, errors = _open(browser, 375, 812, touch=True, hash_="#stock=JPM")
    try:
        page.wait_for_function("document.getElementById('stock-modal').style.display === 'flex'", timeout=WAIT)
        page.wait_for_function(WARM_DONE, timeout=WAIT)
        st = page.evaluate("""() => ({ t: document.getElementById('modal-ticker').textContent,
            warm: document.querySelectorAll('#stock-modal.sheet-warm, #stock-modal .warm-skip').length,
            vis: getComputedStyle(document.getElementById('stock-modal')).visibility })""")
        assert st == {"t": "JPM", "warm": 0, "vis": "visible"}
        assert errors == []
    finally:
        ctx.close()


def test_an_unscored_tile_names_its_metrics_and_a_rejected_price_history(browser):
    ctx, page, errors = _open(browser, 375, 812, touch=True)
    try:
        # The reason names metrics from their percentiles, which are in dashboard_detail.js since
        # 2026-11-26: this is the loaded state, so wait for it (the waiting state, "Not scored: no
        # data", is tests/test_percentiles_in_detail_shard.py's).
        assert page.evaluate("() => typeof ensureDetail === 'function' ? ensureDetail() : true"), \
            "dashboard_detail.js did not load"
        t, cats = page.evaluate("""() => { const C = ['valuation','quality','growth','momentum','risk','revisions','size','investment'];
            for (const t of Object.keys(D.stock_detail)) { const n = C.filter(c => D.stock_detail[t].cat_scores[c] == null);
                if (n.length) return [t, n]; }
            // None today (row "data->red"): leave one stock's Growth with no weighted metric that has
            // data, which is exactly the engine's condition for an unscored category.
            const t = Object.keys(D.stock_detail).find(k => D.stock_detail[k].cat_scores.growth != null);
            const s = D.stock_detail[t], P = D.weights.profiles.growth;
            const table = P[(s.wp || {}).growth || 'generic'] || P.generic;
            for (const [m, w] of Object.entries(table)) if (w > 0) s.pct[m] = null;
            s.cat_scores.growth = null;
            return [t, ['growth']]; }""")
        assert t, "the payload has no stock to show"
        _sheet(page, t)
        subs = page.evaluate("""() => [...document.querySelectorAll('#stock-modal .modal-score-card.is-na .modal-score-sub')].map(e => e.textContent)""")
        assert len(subs) == len(cats)
        # since 2026-11-19 a weighted unscored category adds what it counts for: "; counted at 50.0, 2.5 of 5 points"
        fill_tail = r"(; counted at [\d.]+, [\d.]+ of [\d.]+ points)?"
        assert all(re.fullmatch(r"Not scored: (none of its \d+ metrics has data|its one metric has no data)" + fill_tail, x)
                   for x in subs), subs
        # the workings name the metrics, by the published labels
        c = cats[0]
        note = page.evaluate(f"document.querySelector('#cat-detail-{c} .wk-unscored').textContent")
        labels = page.evaluate(f"unscoredWhy('{c}', D.stock_detail['{t}']).metrics")
        assert labels and all(lbl in note for lbl in labels), (note, labels)
        # the rule the payload states (weights.missing_category_score, 2026-11-19): counted at the
        # sector median at full weight; a payload built before it shared the weight out
        if page.evaluate("typeof D.weights.missing_category_score === 'number'"):
            fill = page.evaluate("fmt(D.weights.missing_category_score, 'score')")
            assert f"it counts at {fill}, the sector median, at its full weight" in note, note
        else:
            assert "its weight is shared across the others" in note, note
        # a rejected price history (no stock has one today): Momentum and Risk give the engine's reason.
        # The stock is any one with every category scored, never a named ticker (row "data->red").
        px = page.evaluate("""() => { const t = Object.keys(D.stock_detail).find(k => { const c = D.stock_detail[k].cat_scores;
                return Object.values(c).every(v => v != null); });
            const s = D.stock_detail[t]; s.flags = s.flags || {};
            s.cat_scores.momentum = null; s.cat_scores.risk = null; s.flags.px_rejected = 'series mixes pre- and post-split prices across a 2:1 split';
            return t; }""")
        _sheet(page, px)
        subs = page.evaluate("""() => [...document.querySelectorAll('#stock-modal .modal-score-card.is-na .modal-score-sub')].map(e => e.textContent)""")
        assert len(subs) == 2 and all(re.fullmatch(r"Not scored: price history rejected" + fill_tail, x) for x in subs), subs
        note = page.evaluate("document.querySelector('#cat-detail-risk .wk-unscored').textContent")
        assert "rejected this stock’s daily price history (series mixes pre- and post-split prices across a 2:1 split)" in note
        # Quality is not built from the price history and never claims it
        assert "price history" not in page.evaluate(f"unscoredWhy('quality', D.stock_detail['{px}']).long")
        assert errors == []
    finally:
        ctx.close()


def test_empty_sections_say_so(browser):
    """The three panels that can have nothing to show say so rather than drawing an empty box.

    The peers panel is emptied by removing the nine figures its table prints, not by removing a
    block that holds them: since 2026-11-08 the open stock's row is built by `buildPeerRow` from
    `raw` + `financials`, the same function every peer's row goes through, so there is no longer
    a `self_metrics` block to delete. Nulling `financials` alone leaves six of the nine columns,
    and a panel that can still print a P/E and a D/E must not claim nothing was published -
    which is what the previous version of this test would have asserted."""
    ctx, page, errors = _open(browser)
    try:
        _detail_in(page)
        page.evaluate("""() => { const s = D.stock_detail.JPM;
            s.pt_mean = s.pt_high = s.pt_low = null; s.financials = null;
            ['revenue_growth', 'earnings_yield', 'roic', 'roe', 'debt_equity', 'fcf_yield']
                .forEach(k => { s.raw[k] = null; }); }""")
        _sheet(page, "JPM")
        got = page.evaluate("['modal-price-targets', 'modal-snapshot', 'modal-peers'].map(id => document.getElementById(id).textContent.trim())")
        assert got == ["No analyst price target was published for this stock in this run.",
                       "No financial figures were published for this stock in this run.",
                       "No peer figures were published for this stock in this run."]
        assert errors == []
    finally:
        ctx.close()


def test_the_peers_panel_still_prints_the_columns_it_has(browser):
    """The other half of the sentence above: `financials` alone missing is not "nothing published".

    Mkt Cap, Net Margin and Div Yield come from `financials`; the other six columns come from
    `raw`. With `financials` gone the panel must still draw the table with those six - the
    2026-11-08 unification is what makes this distinction visible, because the empty state now
    asks whether any of the nine columns exists rather than whether one payload block does.

    The em-dash is the point, not an ellipsis: `financials` ships on demand since 2026-11-08, so
    a cell still *waiting* for it says so. This is the other state - the file has landed and the
    figure is not in it - which is why ``_detail_in`` comes first."""
    ctx, page, errors = _open(browser)
    try:
        _detail_in(page)
        page.evaluate("""() => { Object.keys(D.stock_detail).forEach(t => { D.stock_detail[t].financials = null; }); }""")
        _sheet(page, "JPM")
        page.wait_for_selector("#modal-peers .peer-table", state="attached", timeout=WAIT)
        cells = page.evaluate("""() => { const r = document.querySelector('#modal-peers tr.peer-row-self');
            return [...r.querySelectorAll('td')].map(e => e.textContent.trim()); }""")
        # the three financials-fed columns are em-dashes, and the P/E and D/E are not
        assert cells.count("—") >= 3, cells
        assert "…" not in cells, cells
        assert any(c.endswith("x") for c in cells), cells
        assert "No peer figures were published" not in page.evaluate(
            "document.getElementById('modal-peers').textContent")
        assert errors == []
    finally:
        ctx.close()


def test_a_peer_opens_its_own_sheet_and_shows_its_rank(browser):
    ctx, page, errors = _open(browser, 375, 812, touch=True)
    try:
        _sheet(page, "JPM")
        page.click("#stock-modal .modal-nav a[href='#section-peers']")
        page.wait_for_selector("#modal-peers .peer-open", state="visible", timeout=WAIT)
        rows = page.evaluate("""() => [...document.querySelectorAll('#modal-peers tbody tr:not(.peer-row-median)')].map(r => [
            r.querySelector('.peer-ticker').textContent.trim(), r.querySelector('.peer-td-rank').textContent.trim(),
            (r.querySelector('.peer-remove-btn') || {}).ariaLabel || null])""")
        D = _payload()
        for tick, rank, rm in rows:
            assert rank == "#%d" % D["stock_detail"][tick]["rank"], (tick, rank)
            assert (rm is None) == (tick == "JPM")
            assert rm is None or rm == f"Remove {tick} from the comparison"
        assert page.evaluate("document.querySelector('#modal-peers th.peer-th-action').textContent.trim()") == "Remove"
        # the peer's ticker is a real button, 44 px on a touch screen, and opens that stock
        peer = rows[1][0]
        assert page.evaluate("document.querySelector('#modal-peers .peer-open').getBoundingClientRect().height") >= 44
        page.click(f"#modal-peers .peer-open >> text='{peer}'")
        page.wait_for_function(f"document.getElementById('modal-ticker').textContent === {json.dumps(peer)}", timeout=WAIT)
        assert page.evaluate("sheetOpen()")
        assert errors == []
    finally:
        ctx.close()
