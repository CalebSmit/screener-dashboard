"""The navigation layer: search palette, stock links, stepping, compare.

WHY THIS EXISTS - 2026-10-07 (owner-run UI pass 2, ``plan/dashboard-redesign-master.md``).

The owner asked for the page to be better to move around in. A 502-stock tool had one way to
reach a stock - scroll to the table, find it, click - and no way to point anyone else at one.
This pass added:

* a search palette (Ctrl/Cmd+K) that reaches any stock or section from anywhere;
* ``#stock=TICKER`` links that open a stock, with the browser's back closing the sheet;
* J / K to step through the table's current order without closing the drilldown;
* a side-by-side comparison that takes the composite gap between two stocks apart into the
  category points that make it.

The last one says how a number is computed, so it is held to the same rule as every other such
sentence on the page (``claims.py``, ``compare.composite_gap``): the payload must make it true.
Those checks live in ``test_calculation_reproducibility.py``, which the data loop's publish gate
runs; this module holds the markup and browser checks, which it does not.

The browser tests skip where Playwright or Chromium is absent, like ``test_dashboard_browser``.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import generate_dashboard as gd  # noqa: E402
import stock_summary  # noqa: E402

PAGE = ROOT / "index.html"
PAYLOAD = ROOT / "dashboard_data.js"
from tests import examples  # noqa: E402 - the stock a browser test opens (2026-11-04)
EX = examples.stock("EXPE")  # a stock with every section of the sheet
CMP2 = examples.stock("HST", exclude=(EX,))
CMP3 = examples.stock("BBY", exclude=(EX, CMP2))
CATS = ["valuation", "quality", "growth", "momentum", "risk", "revisions", "size", "investment"]


@pytest.fixture(scope="module")
def html() -> str:
    return gd.generate_html(methodology_html="<p>m</p>", data_timestamp="t", data_version="v")


# ---------------------------------------------------------------------------
# markup the generator emits
# ---------------------------------------------------------------------------

def test_the_drilldown_reads_in_the_order_its_jump_links_promise(html):
    """The first version's jump links said Why / Scores / How it adds up / The workings / Price
    targets, and the body ran Why / Scores / About / History / Price targets / ... / How it adds
    up / The workings - so 'How it adds up' jumped past four sections. Reading order is the nav."""
    nav = html[html.index('class="modal-nav"'):]
    nav = nav[:nav.index("</nav>")]
    targets = re.findall(r'goToModal\(\'([a-z-]+)\'\)', nav)
    # the investor pass (2026-10-15) puts the eight-score profile before the reasons: the shape first
    # 'The case against' (owner, 2026-10-27) follows the case for, before the arithmetic
    # the analysts' range leads the sheet (owner, 2027-01-01: "just needs to get moved to the top")
    assert targets[:6] == ["section-price-targets", "modal-score-row", "modal-summary", "modal-case",
                           "section-contribution", "section-categories"]
    body = html[html.index('<div class="modal-body">'):html.index("<!-- Methodology Modal -->")]
    positions = [body.index('id="%s"' % t) for t in targets]
    assert positions == sorted(positions), list(zip(targets, positions))


def test_section_titles_match_the_jump_links(html):
    # (each title's span carries a class and a phone hint since the phone pass, 2026-11-22)
    assert re.search(r'<span class="collapsible-t"[^>]*>How it adds up</span>', html)
    assert re.search(r'<span class="collapsible-t"[^>]*>The workings</span>', html)


def test_the_navigation_layer_wraps_rather_than_forks_the_drilldown(html):
    """Everything that opens a stock (rows, Top 5, movers, holdings, peers, the palette) must get
    links and stepping, which only holds if the one opener is wrapped, not copied."""
    js = gd._js_ux()
    assert "const _baseOpenStockDetail = openStockDetail;" in js
    assert "openStockDetail = function(" in js
    assert "const _baseCloseModal = closeModal;" in js
    assert html.count("function openStockDetail(") == 1


def test_overlays_and_controls_are_present(html):
    for marker in ('id="palette"', 'id="pal-input"', 'id="compare-modal"', 'id="cmp-tray"',
                   'id="shortcuts"', 'id="mt-prev"', 'id="mt-next"', 'id="mt-compare"',
                   'id="mt-hold"', 'id="mt-link"', 'class="cmdk-btn"', 'id="guide"'):
        assert marker in html, marker
    assert "initUX();" in html


def test_the_trap_chart_is_html_not_a_clipping_canvas(html):
    assert 'id="vt-chart"' not in html
    assert 'id="trap-bars"' in html


def test_new_copy_carries_no_advice_language(html):
    """The guide, compare view, toolbar and shortcuts are prose a student reads first."""
    def text_of(fragment: str) -> str:
        return re.sub(r"<[^>]+>", " ", fragment)

    guide = html[html.index('<section class="guide"'):html.index("<!-- Top 5 Stocks -->")]
    overlays = html[html.index("<!-- Search palette"):html.index('<footer class="dashboard-footer">')]
    js_strings = " ".join(re.findall(r"'([^'\n]{12,})'", gd._js_ux()))
    for name, chunk in (("guide", text_of(guide)), ("overlays", text_of(overlays)), ("js", js_strings)):
        assert stock_summary.advice_terms_in(chunk) == [], (name, stock_summary.advice_terms_in(chunk))


def test_storage_is_guarded_everywhere_it_is_touched():
    """Per-viewer conveniences only, and the page must work with storage blocked."""
    js = gd._js_ux()
    for m in re.finditer(r"localStorage\.(getItem|setItem)", js):
        before = js[max(0, m.start() - 60):m.start()]
        assert "try {" in before, js[m.start() - 80:m.end() + 20]


def test_the_claim_is_registered():
    import claims
    ids = {c.id for c in claims.CLAIMS}
    assert "compare.composite_gap" in ids


# ---------------------------------------------------------------------------
# in a browser
# ---------------------------------------------------------------------------

sync_api = None
try:  # pragma: no cover - environment dependent
    from playwright import sync_api  # type: ignore
except Exception:  # noqa: BLE001
    pass

needs_browser = pytest.mark.skipif(sync_api is None or not PAGE.exists() or not PAYLOAD.exists(),
                                   reason="playwright or the generated dashboard is not present")


@pytest.fixture(scope="module")
def browser():
    with sync_api.sync_playwright() as p:
        try:
            b = p.chromium.launch()
        except Exception as exc:  # noqa: BLE001
            pytest.skip(f"no usable chromium: {exc}")
        yield b
        b.close()


def _open(browser, width=1440, height=900, hash_=""):
    ctx = browser.new_context(viewport={"width": width, "height": height})
    page = ctx.new_page()
    errors: list[str] = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(PAGE.as_uri() + hash_, wait_until="load", timeout=60000)
    page.wait_for_function("document.querySelectorAll('#universe-tbody tr[data-t]').length > 0", timeout=30000)
    return ctx, page, errors


@needs_browser
def test_ctrl_k_finds_a_stock_and_opens_it_with_a_link(browser):
    ctx, page, errors = _open(browser)
    try:
        page.keyboard.press("Control+k")
        assert page.is_visible("#pal-input")
        page.keyboard.type("jpm")
        first = page.inner_text("#pal-list .pal-item.sel .pal-t")
        assert first == "JPM"
        page.keyboard.press("Enter")
        page.wait_for_selector("#stock-modal .modal-body", state="visible")
        assert page.inner_text("#modal-ticker") == "JPM"
        assert page.evaluate("location.hash") == "#stock=JPM"
        assert not page.is_visible("#pal-input")
        assert errors == []
    finally:
        ctx.close()


@needs_browser
def test_a_company_name_finds_its_ticker(browser):
    ctx, page, _ = _open(browser)
    try:
        page.evaluate("openPalette()")
        page.keyboard.type(examples.search_text(EX))
        assert page.inner_text("#pal-list .pal-item.sel .pal-t") == EX
        page.keyboard.press("Escape")
        assert not page.is_visible("#pal-input")
    finally:
        ctx.close()


@needs_browser
def test_a_stock_link_opens_that_stock_on_load(browser):
    ctx, page, errors = _open(browser, hash_="#stock=MSFT")
    try:
        page.wait_for_selector("#stock-modal .modal-body", state="visible")
        assert page.inner_text("#modal-ticker") == "MSFT"
        page.keyboard.press("Escape")
        assert page.evaluate("location.hash") == ""
        assert errors == []
    finally:
        ctx.close()


@needs_browser
def test_back_closes_the_sheet_instead_of_leaving(browser):
    ctx, page, _ = _open(browser)
    try:
        page.evaluate(f"openStockDetail({EX!r})")
        page.wait_for_selector("#stock-modal .modal-body", state="visible")
        page.go_back()
        page.wait_for_timeout(200)
        assert not page.evaluate("sheetOpen()")
        assert page.url.startswith(PAGE.as_uri())  # still on the page
    finally:
        ctx.close()


@needs_browser
def test_j_and_k_step_through_the_tables_current_order(browser):
    ctx, page, _ = _open(browser)
    try:
        page.select_option("#filter-sector", "Health Care")
        page.wait_for_timeout(250)
        order = page.evaluate("tableState.filtered.map(r => r.Ticker)")
        page.evaluate(f"openFromRow('{order[0]}')")
        page.wait_for_selector("#stock-modal .modal-body", state="visible")
        page.keyboard.press("j")
        page.keyboard.press("j")
        assert page.evaluate("UX.current") == order[2]
        assert page.inner_text("#mt-pos").startswith("3 of %d" % len(order))
        page.keyboard.press("k")
        assert page.evaluate("UX.current") == order[1]
        assert page.evaluate("location.hash") == "#stock=" + order[1]
        page.go_back()  # stepping replaced, did not push: one back closes the sheet
        page.wait_for_timeout(200)
        assert not page.evaluate("sheetOpen()")
    finally:
        ctx.close()


@needs_browser
def test_compare_lines_up_scores_and_reconciles_the_gap(browser):
    ctx, page, errors = _open(browser)
    try:
        page.evaluate(f"openStockDetail({EX!r})")
        page.wait_for_selector("#stock-modal .modal-body", state="visible")
        page.keyboard.press("c")
        page.keyboard.press("j")
        page.keyboard.press("c")
        page.keyboard.press("Escape")
        assert page.is_visible("#cmp-tray")
        page.click("#cmp-open")
        page.wait_for_selector("#cmp-body .cmp-table", state="visible")
        assert page.evaluate("document.querySelectorAll('#cmp-body .cmp-table thead th').length") == 3
        lines = page.evaluate("""() => [...document.querySelectorAll('#cmp-body .gap-block')[0].querySelectorAll('.gap-row:not(.gap-total) .num')]
            .map(e => parseFloat(e.textContent.replace('\\u2212', '-')))""")
        total = page.evaluate("""() => parseFloat(document.querySelector('#cmp-body .gap-total .num').textContent.replace('\\u2212', '-'))""")
        assert len(lines) >= 8
        # each line and the total are shown to 0.1, so the shown figures can differ by up to half a
        # tenth per line - the page says "rounding aside"
        assert abs(sum(lines) - total) <= 0.05 * (len(lines) + 1) + 1e-9, (lines, total)
        assert not page.is_visible("#cmp-tray")  # the tray never covers the comparison
        page.keyboard.press("Escape")
        assert not page.is_visible("#compare-modal .cmp-content")
        assert errors == []
    finally:
        page.evaluate("clearCompare()")
        ctx.close()


@needs_browser
def test_phone_compare_and_sheet_do_not_scroll_the_page_sideways(browser):
    ctx, page, _ = _open(browser, 375, 812)
    try:
        page.evaluate(f"UX.compare = {[EX, CMP2, CMP3]!r}; saveCompare(); openStockDetail({EX!r})")
        page.wait_for_selector("#stock-modal .modal-body", state="visible")
        page.wait_for_timeout(350)
        assert page.evaluate("document.documentElement.scrollWidth") <= 376
        tools = page.evaluate("""() => { const r = document.querySelector('#stock-modal .modal-tools').getBoundingClientRect(); return [r.left, r.right]; }""")
        assert tools[0] >= 0 and tools[1] <= 376, tools
        page.evaluate("closeModal(); openCompare()")
        page.wait_for_timeout(300)
        box = page.evaluate("""() => { const r = document.querySelector('#compare-modal .cmp-content').getBoundingClientRect(); return [r.left, r.right]; }""")
        assert box[0] >= 0 and box[1] <= 376, box
    finally:
        page.evaluate("clearCompare()")
        ctx.close()


@needs_browser
@pytest.mark.parametrize("w, chips", [(375, False), (1280, True)])
def test_the_tray_shows_chips_or_a_count_never_both(browser, w, chips):
    """Below 420px the count replaces the chips. 2026-11-06: a later bare `.cmp-chips` rule won the
    cascade, so a phone showed both - the second chip cut to "MI" under "3 stocks", the third hidden."""
    ctx, page, _ = _open(browser, w, 812)
    try:
        page.evaluate(f"UX.compare = {[EX, CMP2, CMP3]!r}; saveCompare()")
        got = page.evaluate("""() => { const v = s => { const e = document.querySelector(s); return !!e && getComputedStyle(e).display !== 'none'; };
            const kids = [...document.querySelectorAll('#cmp-tray > *')].filter(e => getComputedStyle(e).display !== 'none')
                .map(e => e.getBoundingClientRect()).sort((a, b) => a.left - b.left);
            return { chips: v('#cmp-chips'), count: v('#cmp-count'),
                     overlap: kids.some((r, i) => i && r.left < kids[i - 1].right - 0.5 && r.top < kids[i - 1].bottom && kids[i - 1].top < r.bottom) }; }""")
        assert got["chips"] is chips and got["count"] is (not chips), got
        assert not got["overlap"], got
    finally:
        page.evaluate("clearCompare()")
        ctx.close()


@needs_browser
@pytest.mark.parametrize("w, label", [(375, False), (1280, True)])
def test_the_calculation_button_is_a_chevron_on_a_phone(browser, w, label):
    """Below 760px each metric row's toggle is the chevron alone; its aria-label names the metric.
    2026-11-06: two more specific rules beat the phone ones, so every row carried an 82px
    "Calculation" pill and the metric names wrapped."""
    ctx, page, _ = _open(browser, w, 812)
    try:
        # on a phone The workings arrives folded (the phone pass, 2026-11-22): open it as its tab does
        page.evaluate(f"openStockDetail({EX!r}); goToModal('section-categories'); toggleAllWorkings(true)")
        page.wait_for_selector("#modal-categories .wk-more", state="visible")
        got = page.evaluate("""() => [...document.querySelectorAll('#modal-categories .wk-more')].map(b => ({
            label: getComputedStyle(b.querySelector('.wk-more-t')).display !== 'none',
            w: b.getBoundingClientRect().width, name: b.getAttribute('aria-label') || '' }))""")
        assert got and all(g["label"] is label for g in got), got[:3]
        assert all(g["name"].startswith("Show how ") for g in got), got[:3]
        if not label:
            assert max(g["w"] for g in got) <= 48, got[:3]
    finally:
        ctx.close()


def _payload_map(key: str) -> dict:
    import json
    t = (ROOT / "dashboard_data.js").read_text(encoding="utf-8")
    return json.loads(t[t.index("{"):t.rindex("}") + 1]).get(key) or {}


@needs_browser
def test_a_link_to_a_second_share_class_opens_the_ranked_line(browser):
    """A link naming a company's second listed class said "No stock ... in this run" while the
    company sat ranked under its other class (2026-11-06). The pair is read from today's payload,
    so the test asserts the rule, not which classes exist."""
    classes = {k: v for k, v in _payload_map("share_classes").items() if v.get("scored_as")}
    if not classes:
        pytest.skip("MISSING DATA: no second share class in the published payload")
    second, sc = sorted(classes.items())[0]
    ctx, page, errors = _open(browser, hash_="#stock=" + second.lower())
    try:
        page.wait_for_function("UX.current !== null", timeout=15000)
        got = page.evaluate("({cur: UX.current, hash: location.hash, toast: document.getElementById('toast').textContent})")
        assert got["cur"] == sc["scored_as"] and got["hash"] == "#stock=" + sc["scored_as"], got
        assert got["toast"] == f"{second} is a second share class of {sc['company']}, ranked once as {sc['scored_as']}", got
        # a saved second class opens its company's line from the holdings card, as a renamed one does
        page.evaluate(f"closeModal(); holdings = [{second!r}]; renderHoldings()")
        page.evaluate("document.querySelector('.holding-note .link-btn').click()")
        page.wait_for_function(f"UX.current === {sc['scored_as']!r}", timeout=10000)
        page.evaluate("closeModal(); holdings = []; renderHoldings()")
        assert errors == []
    finally:
        ctx.close()


@needs_browser
def test_a_link_to_an_unscored_member_says_why(browser):
    unscored = _payload_map("unscored")
    if not unscored:
        pytest.skip("MISSING DATA: every member was scored in the published run")
    t, name = sorted(unscored.items())[0]
    ctx, page, _ = _open(browser, hash_="#stock=" + t)
    try:
        page.wait_for_function("document.getElementById('toast').textContent.length > 0", timeout=15000)
        msg = page.evaluate("document.getElementById('toast').textContent")
        assert msg.startswith(f"{name or t} is in the S&P 500, but this run left it unscored"), msg
        assert "&amp;" not in msg
        assert page.evaluate("UX.current") is None
    finally:
        ctx.close()


@needs_browser
def test_a_link_to_a_section_opens_it(browser):
    """A pasted .../#sec-track landed on the closed tile (2026-11-06); the header's links already
    opened their section. On load, and on a hash change while the page is open."""
    ctx, page, errors = _open(browser, hash_="#sec-track")
    try:
        page.wait_for_function("!document.getElementById('sec-track').classList.contains('collapsed')", timeout=10000)
        assert page.evaluate("document.getElementById('sec-market').classList.contains('collapsed')")
        page.evaluate("location.hash = '#sec-market'")
        page.wait_for_function("!document.getElementById('sec-market').classList.contains('collapsed')", timeout=10000)
        assert page.evaluate("UX.current") is None and errors == []
    finally:
        ctx.close()


@needs_browser
def test_a_saved_name_that_left_says_where_it_last_ranked(browser):
    """history.last carries each departed name's last rank and date (2026-11-06); the holdings card
    for one now prints it. Read from today's payload, so the test asserts the rule, not the name."""
    gone = _payload_map("history").get("last") or {}
    if not gone:
        pytest.skip("MISSING DATA: no departed name in the published history")
    t, (rank, date) = sorted(gone.items())[0]
    ctx, page, _ = _open(browser)
    try:
        page.evaluate(f"holdings = [{t!r}]; renderHoldings()")
        note = page.evaluate("document.querySelector('.holding-note-unscored').textContent")
        pretty = page.evaluate(f"prettyDate({date!r})")
        assert note.endswith(f"It last ranked #{rank} on {pretty}."), note
    finally:
        page.evaluate("holdings = []; renderHoldings()")
        ctx.close()


@needs_browser
def test_a_renamed_company_is_found_under_its_old_symbol(browser):
    """A saved holding, a link or a search for a symbol the company has since changed was told it
    "has left the S&P 500" while it sat ranked under its new one (2026-11-06). history.renamed maps
    old -> new by SEC registrant (track_record.renamed_symbols). Read from today's payload."""
    ren = _payload_map("history").get("renamed") or {}
    if not ren:
        pytest.skip("MISSING DATA: no renamed company in the published history")
    old, new = sorted(ren.items())[0]
    assert not set(ren) & set(_payload_map("share_classes")), "a second share class is not a rename"
    ctx, page, errors = _open(browser, hash_="#stock=" + old)
    try:
        page.wait_for_function("UX.current !== null", timeout=15000)
        got = page.evaluate("({cur: UX.current, toast: document.getElementById('toast').textContent})")
        assert got == {"cur": new, "toast": f"{old} now trades as {new}"}, got
        page.evaluate("closeModal()")
        rank = page.evaluate(f"D.stock_detail[{new!r}].rank")
        assert page.evaluate(f"notInRunText({old!r})").startswith(f"It now trades as <strong>{new}</strong>, ranked #{rank} of ")
        page.evaluate(f"holdings = [{old!r}]; renderHoldings()")
        assert page.evaluate("document.querySelector('.holding-unscored .holding-rank').textContent") == f"#{rank}"
        page.evaluate("document.querySelector('.holding-note .link-btn').click()")
        page.wait_for_function(f"UX.current === {new!r}", timeout=10000)
        assert errors == []
    finally:
        page.evaluate("closeModal(); holdings = []; renderHoldings()")
        ctx.close()


@needs_browser
def test_the_guide_dismisses_and_stays_dismissed(browser):
    ctx, page, _ = _open(browser)
    try:
        assert page.is_visible("#guide")
        page.click("#guide .guide-close")
        page.wait_for_selector("#guide", state="hidden", timeout=10000)
        # The same allowance `_open` gives the first load (2026-11-02: under three suites at once,
        # the reload of a 6 MB page is what ran out of time, not the dismissal it checks).
        page.reload(wait_until="load", timeout=60000)
        page.wait_for_function("document.querySelectorAll('#universe-tbody tr[data-t]').length > 0",
                               timeout=30000)
        page.wait_for_timeout(500)
        assert not page.is_visible("#guide")
    finally:
        ctx.close()


@needs_browser
def test_the_workings_csv_redoes_the_arithmetic_on_its_own(browser, tmp_path):
    """The download is only worth having if a student can rebuild the score from the file alone:
    category points add to the composite, and each category's metric points add to its score."""
    import csv
    ctx, page, errors = _open(browser)
    try:
        page.evaluate("openStockDetail('JPM')")
        page.wait_for_selector("#stock-modal .modal-body", state="visible")
        # The file's metric rows come from dashboard_detail.js (pct, raw, inp); downloaded before it
        # lands they are missing. Failed once in the 2026-12-18 13:00 gate 1, never alone.
        from tests import sheet_warm
        sheet_warm.detail_loaded(page)
        with page.expect_download() as dl:
            page.click("#modal-categories .wk-download")
        path = tmp_path / "w.csv"
        dl.value.save_as(path)
        rows = list(csv.reader(path.read_text(encoding="utf-8-sig").splitlines()))
        composite = float(next(r for r in rows if r[:1] == ["Composite"] and len(r) == 2)[1])
        start = next(i for i, r in enumerate(rows) if r[:1] == ["Category"] and "Points" in r) + 1
        cat_points = []
        for r in rows[start:start + 8]:
            cat_points.append(float(r[3]))
        assert abs(sum(cat_points) - composite) < 0.06, (cat_points, composite)
        metric_rows = [r for r in rows if len(r) == 7 and r[0] == "Valuation" and r[1] != "Metric"]
        score_row = next(r for r in metric_rows if r[1] == "Category score")
        pts = [float(r[5]) for r in metric_rows if r[1] != "Category score" and r[5]]
        assert abs(sum(pts) - float(score_row[5])) < 1e-3
        jpm = page.evaluate("D.stock_detail.JPM.cat_scores.valuation")
        assert abs(float(score_row[5]) - jpm) < 0.06
        assert any(r[:1] == ["Field"] for r in rows), "the reported inputs section is missing"
        assert errors == []
    finally:
        ctx.close()


@needs_browser
def test_a_trap_bar_lists_exactly_the_flagged_stocks_in_that_sector(browser):
    ctx, page, errors = _open(browser)
    try:
        page.evaluate("toggleSection('sec-analytics')")
        page.wait_for_timeout(200)
        row = page.query_selector("#trap-bars .trap-row[data-sector]")
        sector = row.get_attribute("data-sector")
        flagged = int(row.inner_text().split(" of ")[0].split()[-1])
        row.click()
        page.wait_for_timeout(300)
        assert page.input_value("#filter-sector") == sector
        assert page.input_value("#filter-vt") == "vt"
        assert page.evaluate("tableState.filtered.length") == flagged
        assert page.evaluate("tableState.filtered.every(r => r.Value_Trap_Flag && r.Sector === %s)" % json.dumps(sector))
        assert errors == []
    finally:
        ctx.close()


@needs_browser
def test_every_metric_row_shows_its_own_numbers(browser):
    """The owner's two asks, 2026-10-07. First: the workings showed a percentile and a direction
    but 'no numbers anywhere ... going into the scoring'. Then, seeing them on every row: 'a
    little cluttery ... maybe if they click on each one, they can see the calculation. But it
    should be easy to recognize ... that it is an option'. So: rows are quiet, every scored row
    carries a labelled Calculation control, the whole row opens it, and the card it opens leads
    with the stock's figures through the formula, its rank, and percentile x weight = points."""
    ctx, page, errors = _open(browser)
    try:
        page.evaluate(f"openStockDetail({EX!r})")
        page.wait_for_selector("#stock-modal .modal-body", state="visible")
        # the figures through the formula ride dashboard_detail.js (2026-11-22), which the sheet
        # has just asked for; the waiting state itself is tests/test_detail_payload_split.py's
        # (this stock's file - one per bucket since 2026-12-24, so not the page-wide state)
        assert page.evaluate("t => ensureDetail([t])", EX) is True
        page.evaluate("openWorkings('valuation')")
        page.wait_for_timeout(300)
        assert "Select any metric to see the numbers behind it" in page.inner_text("#modal-categories")
        assert page.evaluate("document.querySelectorAll('#modal-categories .wk-card').length") == 0, "calculations must start closed"
        rows = page.evaluate("""() => [...document.querySelectorAll('#modal-categories tr.metric-row')]
            .filter(r => !r.classList.contains('wk-nodata'))
            .map(r => [r.dataset.metric, !!r.querySelector('.wk-more'), r.classList.contains('wk-click')])""")
        assert len(rows) > 20 and all(r[1] and r[2] for r in rows), [r for r in rows if not (r[1] and r[2])]
        assert page.inner_text("#cat-detail-valuation tr[data-metric='fcf_yield'] .wk-more").strip() == "Calculation"
        # the whole row opens it, not only the control
        page.click("#cat-detail-valuation tr[data-metric='fcf_yield'] .metric-raw")
        card = page.inner_text("#cat-detail-valuation tr.wk-detail .wk-card")
        raw = page.inner_text("#cat-detail-valuation tr[data-metric='fcf_yield'] .metric-raw").strip()
        assert "free cash flow" in card and "enterprise value" in card and "=" in card, card
        assert raw in card, (raw, card)
        assert "Ranked" in card and "median" in card and "×" in card and "points" in card, card
        assert page.get_attribute("#cat-detail-valuation tr[data-metric='fcf_yield'] .wk-more", "aria-expanded") == "true"
        # every scored metric on the page has a calculation line in its card
        missing = page.evaluate("""() => {
            const s = D.stock_detail[UX.current], out = [];
            Object.keys(D.lineage).forEach(m => {
                if (s.raw[m] === null || s.raw[m] === undefined) return;
                const h = metricDetailHtml(m, s, null);
                if (h.indexOf('>Calculation<') < 0) out.push(m);
            });
            return out; }""")
        assert missing == [], missing
        assert errors == []
    finally:
        ctx.close()


@needs_browser
def test_unused_metrics_say_why(browser):
    """Owner: 'it should say a little bit about why something was not used in the score'."""
    ctx, page, errors = _open(browser)
    try:
        page.evaluate(f"openStockDetail({EX!r})")
        page.wait_for_selector("#stock-modal .modal-body", state="visible")
        page.evaluate("openWorkings('valuation')")
        off = page.inner_text("#cat-detail-valuation .wk-off")
        assert "P/B Ratio" in off and "banks and insurers" in off, off
        assert "Dividend Yield" in off and "no weight" in off, off
        page.evaluate("openStockDetail('JPM')")
        page.wait_for_timeout(300)
        page.evaluate("openWorkings('valuation')")
        off = page.inner_text("#cat-detail-valuation .wk-off")
        assert "FCF Yield" in off and "Not used for banks" in off, off
        rows = page.evaluate("[...document.querySelectorAll('#modal-categories .wk-off-row')].map(r => r.querySelector('.wk-off-why').textContent.trim())")
        assert rows and all(len(r) > 20 for r in rows), rows
        assert errors == []
    finally:
        ctx.close()


@needs_browser
def test_jumping_inside_the_sheet_never_lifts_its_header(browser):
    """scrollIntoView() inside the sheet also scrolled the fixed overlay holding it, lifting the
    header 164px off the screen (found by screenshot, 2026-10-07). The overlay must not scroll."""
    ctx, page, _ = _open(browser, 1440, 1000)
    try:
        page.evaluate(f"openStockDetail({EX!r})")
        page.wait_for_selector("#stock-modal .modal-body", state="visible")
        for js in ("openWorkings('valuation')", "goToModal('section-peers')", "openWorkings('risk')"):
            page.evaluate(js)
            page.wait_for_timeout(500)
            top = page.evaluate("document.querySelector('#stock-modal .modal-content').getBoundingClientRect().top")
            assert abs(top) < 1, (js, top)
        page.click("#cat-detail-risk tr.metric-row.wk-click .wk-more")
        page.wait_for_timeout(200)
        assert abs(page.evaluate("document.querySelector('#stock-modal .modal-content').getBoundingClientRect().top")) < 1
    finally:
        ctx.close()




@needs_browser
def test_arrow_keys_walk_the_rankings_past_the_rendered_window(browser):
    ctx, page, _ = _open(browser)
    try:
        page.focus("#universe-tbody tr[data-t]")
        first = page.evaluate("document.activeElement.dataset.t")
        assert first == page.evaluate("tableState.filtered[0].Ticker")
        for _ in range(60):  # well past the rows rendered at load
            page.keyboard.press("ArrowDown")
        assert page.evaluate("document.activeElement.dataset.t") == page.evaluate("tableState.filtered[60].Ticker")
        page.keyboard.press("End")
        assert page.evaluate("document.activeElement.dataset.t") == page.evaluate("tableState.filtered[tableState.filtered.length - 1].Ticker")
        page.keyboard.press("Enter")
        page.wait_for_selector("#stock-modal .modal-body", state="visible")
    finally:
        ctx.close()


@needs_browser
def test_tab_stays_inside_an_open_drilldown(browser):
    ctx, page, _ = _open(browser)
    try:
        page.evaluate(f"openStockDetail({EX!r})")
        page.wait_for_selector("#stock-modal .modal-body", state="visible")
        for _ in range(80):
            page.keyboard.press("Tab")
            assert page.evaluate("document.querySelector('#stock-modal .modal-content').contains(document.activeElement)")
    finally:
        ctx.close()


@needs_browser
def test_context_panels_render_without_errors(browser):
    """Before you decide, Market Backdrop and Track Record render from the published payload,
    and the context filter narrows the table without touching the ranking."""
    ctx, page, errors = _open(browser)
    try:
        page.wait_for_function("typeof CTX_LOADED !== 'undefined' && CTX_LOADED", timeout=30000)
        has_ctx = page.evaluate("Object.values(D.stock_detail).some(s => s.ctx)")
        if not has_ctx:
            pytest.skip("payload predates the context layer")
        t = page.evaluate("Object.keys(D.stock_detail).find(k => (D.stock_detail[k].ctx || {}).s200)")
        page.evaluate(f"openStockDetail('{t}')")
        page.wait_for_selector("#stock-modal .modal-body", state="visible")
        body = page.inner_text("#modal-context")
        assert "Context only; none of these readings enters the score" in body and "200-day" in body
        assert page.evaluate("!!document.querySelector('#modal-context .pc-svg')")
        page.keyboard.press("Escape")
        if page.evaluate("!!(D.market && D.market.series)"):
            page.evaluate("goToSection('sec-market')")
            assert "FRED" in page.inner_text("#market-body")
        if page.evaluate("!!(D.track && D.track.available)"):
            page.evaluate("goToSection('sec-track')")
            tb = page.inner_text("#track-body")
            assert "not a portfolio to follow" in tb and "Read with care" in tb
        before = page.evaluate("tableState.filtered.map(r => r.Rank)")
        page.select_option("#filter-ctx", "up")
        page.wait_for_timeout(200)
        after = page.evaluate("tableState.filtered.map(r => r.Rank)")
        assert 0 < len(after) < len(before)
        assert after == sorted(after)                      # still in rank order; ranks unchanged
        assert page.evaluate("tableState.filtered.every(r => trendOf((D.stock_detail[r.Ticker] || {}).ctx) === 'up')")
        assert errors == []
    finally:
        ctx.close()


@needs_browser
def test_reporting_soon_is_a_calendar_not_a_leaderboard(browser):
    """Reporting Soon lists every scored stock reporting within the window of the run date,
    ordered by date then rank - never by the size of the expected move - and opens the sheet."""
    ctx, page, errors = _open(browser)
    try:
        page.wait_for_function("typeof CTX_LOADED !== 'undefined' && CTX_LOADED", timeout=30000)
        page.evaluate("goToSection('sec-reporting')")
        page.wait_for_selector("#reporting-body .rp-controls")
        for days in (7, 14):
            page.evaluate(f"setReporting('days', {days})")
            want = page.evaluate(f"""(() => {{
                const run = String(D.kpis.run_timestamp).slice(0, 10);
                return D.table_data.filter(r => {{
                    const e = (D.stock_detail[r.Ticker] || {{}}).earn;
                    if (!e || !e.d) return false;
                    const d = Math.round((new Date(e.d + 'T00:00:00') - new Date(run + 'T00:00:00')) / 86400000);
                    return d >= 0 && d <= {days};
                }}).map(r => r.Ticker).sort();
            }})()""")
            got = page.evaluate("[...document.querySelectorAll('#reporting-body .rp-row .rp-tk')].map(e => e.textContent)")
            assert sorted(got) == want
            keys = page.evaluate("""[...document.querySelectorAll('#reporting-body .rp-row .rp-tk')].map(e => {
                const t = e.textContent; return [D.stock_detail[t].earn.d, D.table_data.find(r => r.Ticker === t).Rank]; })""")
            assert keys == sorted(keys)                        # date, then rank
        page.evaluate("localStorage.removeItem('screener_holdings_v1'); setReporting('scope', 'held')")
        assert "None of your saved holdings" in page.inner_text("#reporting-body")
        # 60, not 14: on 2026-12-23 no company reported within 14 days (the holiday lull)
        page.evaluate("setReporting('scope', 'all'); setReporting('days', 60)")
        first = page.evaluate("document.querySelector('#reporting-body .rp-row .rp-tk').textContent")
        page.click("#reporting-body .rp-row")
        page.wait_for_selector("#stock-modal .modal-body", state="visible")
        assert first in page.inner_text("#stock-modal .modal-header, #stock-modal")
        # The ban is on the tool's prose, not on the index's membership: this panel prints
        # every listed company's legal name, and on 2026-11-10 Best Buy's entering the
        # fourteen-day window discarded a healthy run (stock_summary.without_data_names).
        from stock_summary import advice_terms_in, without_data_names
        from tests.advice_ban import data_names
        panel = without_data_names(page.inner_text("#reporting-body"), data_names(page))
        assert advice_terms_in(panel) == []
        assert errors == []
    finally:
        ctx.close()


@needs_browser
def test_column_tooltips_state_the_published_weights(browser):
    """Each category header lists exactly the metrics with weight in the run's own table."""
    ctx, page, errors = _open(browser)
    try:
        bad = page.evaluate("""(() => {
            const out = [];
            document.querySelectorAll('#universe-table th[data-wcat]').forEach(th => {
                const t = th.title;
                if (t.indexOf('@') >= 0) out.push(th.dataset.wcat + ': placeholder left');
                const g = D.weights.profiles[th.dataset.wcat].generic;
                Object.entries(g).forEach(([m, w]) => {
                    const lab = (D.metric_meta[m] || {}).label || m;
                    const listed = t.indexOf(lab + ' (') >= 0;
                    if (w > 0 && !listed) out.push(th.dataset.wcat + ': missing ' + lab);
                });
            });
            return out;
        })()""")
        assert bad == []
        assert errors == []
    finally:
        ctx.close()


@needs_browser
def test_a_weighting_reorders_the_table_and_back_restores_it(browser):
    """The Weighting selector shows another profile's engine-computed ranking, blanks the
    run-to-run deltas that belong to the published ranking, and never touches table_data."""
    ctx, page, errors = _open(browser)
    try:
        if not page.evaluate("!!(D.profiles && D.profiles.c && D.profiles.c.value)"):
            pytest.skip("payload predates investor profiles")
        pub = page.evaluate("D.table_data.map(r => r.Ticker + ':' + r.Rank).join(',')")
        page.select_option("#filter-profile", "value")
        page.wait_for_timeout(200)
        got = page.evaluate("tableState.filtered.slice(0, 20).map(r => [r.Ticker, r.Rank])")
        want = page.evaluate("Object.entries(D.profiles.c.value).sort((a, b) => a[1][1] - b[1][1]).slice(0, 20).map(e => [e[0], e[1][1]])")
        assert [r for _, r in got] == sorted(r for _, r in got)
        assert {t for t, _ in got} == {t for t, _ in want}
        assert "Value weighting" in page.inner_text("#profile-note")
        assert page.evaluate("document.querySelectorAll('#universe-tbody .delta-cell.pos, #universe-tbody .delta-cell.neg').length") == 0
        assert page.evaluate("D.table_data.map(r => r.Ticker + ':' + r.Rank).join(',')") == pub
        page.click("#profile-note .link-btn")
        page.wait_for_timeout(200)
        assert page.evaluate("tableState.data === D.table_data") and page.evaluate("document.getElementById('profile-note').hidden")
        assert errors == []
    finally:
        ctx.close()
