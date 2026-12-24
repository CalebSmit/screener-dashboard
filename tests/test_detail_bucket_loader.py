"""The detail loader keeps its state per bucket (2026-12-23; `plan/universe-expansion.md` phase 1,
bucketing step 2).

Step 1 put each stock's bucket in first paint (`db`). This step makes every reader of the sheet-only
shard ask about **its own stock's** file - `detailReady(s)`, `detailFailedFor(s)`, `detailPending(s, k)`
- instead of the page-wide `DETAIL_LOADED` / `DETAIL_FAILED`, and makes the sheet, the peer table and
the reporting calendar ask only for the files their stocks sit in. Every bucket still maps to the one
`dashboard_detail.js` (`detailFileOf`), so nothing on the wire changes; step 3 changes only that
function. What step 2 has to hold is therefore checked by pointing one bucket at a second file that is
refused, on the real page:

1. naming a stock asks only for its own file, and a stock in another bucket is not touched by it;
2. a refused file marks only the stocks in its bucket as failed - another stock is still ready -
   and `ensureDetail` resolves per ticker (true for one, false for the other);
3. the page-wide flags stay a summary: any file failed -> `DETAIL_FAILED`, not every file landed ->
   not `DETAIL_LOADED` (the existing tests and `tests/sheet_warm.py` read them);
4. no reader of the shard's state is left on the page-wide flags (source check, with the list of
   the places allowed to set or summarise them).

The two stocks' buckets are set in the test, so it does not depend on which run the committed
payload came from or whether that run carried `db`. No sheet is opened (# detail: nothing here reads
a sheet's fields; the test waits on the loader's own promises).
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

from tests import sheet_warm

ROOT = Path(__file__).resolve().parent.parent
PAGE = ROOT / "index.html"
PAYLOAD = ROOT / "dashboard_data.js"
GEN = ROOT / "generate_dashboard.py"

READY = "document.querySelectorAll('#universe-tbody tr[data-t]').length > 0"
REFUSED = "./dashboard_detail_bucket_test.js"


# --------------------------------------------------------------------------- 4. source
def test_no_reader_is_left_on_the_page_wide_flags():
    src = GEN.read_text(encoding="utf-8")
    start = src.index("    // Since 2026-12-23 (plan/universe-expansion.md phase 1, step 2) the state is kept per file")
    end = src.index("function loadContext(", start)
    outside = src[:start] + src[end:]
    hits = [m.group(0) for m in re.finditer(r"DETAIL_(LOADED|FAILED|PENDING)\b", outside)]
    assert hits == [], (
        "a reader outside the loader asks about the whole page rather than its own stock's bucket: "
        f"{hits} - use detailReady(s) / detailFailedFor(s) / detailPending(s, k)")


def test_the_sheet_asks_for_its_own_and_its_peers_buckets():
    src = GEN.read_text(encoding="utf-8")
    about = src[src.index("function renderAbout("):]
    about = about[:about.index("function toggleAbout")]
    assert "requestDetail([ticker].concat(" in about and "s.peers" in about
    peers = src[src.index("function renderPeerComparison("):][:6000]
    assert "requestDetail(tableTickers)" in peers


# --------------------------------------------------------------------------- 1-3. the page
sync_api = pytest.importorskip("playwright.sync_api", reason="playwright not installed")


@pytest.fixture(scope="module")
def browser():
    if not PAGE.exists() or not PAYLOAD.exists():
        pytest.skip("generated dashboard not present")
    with sync_api.sync_playwright() as p:
        try:
            b = p.chromium.launch()
        except Exception as exc:  # noqa: BLE001
            pytest.skip(f"no usable chromium: {exc}")
        yield b
        b.close()


def test_a_refused_bucket_fails_only_its_own_stocks(browser):
    ctx = browser.new_context(viewport={"width": 1440, "height": 900})
    page = ctx.new_page()
    errors: list[str] = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    asked: list[str] = []

    def refuse(route):
        asked.append(route.request.url)
        route.abort()

    page.route("**/dashboard_detail_bucket_test.js*", refuse)
    try:
        page.goto(PAGE.as_uri(), wait_until="load", timeout=60000)
        page.wait_for_function(READY, timeout=30000)
        sheet_warm.settle(page)
        # Two stocks by rank, never by name; their buckets are set here, so the premise is the test's.
        a, b = page.evaluate("D.table_data.slice().sort((x, y) => x.Rank - y.Rank).slice(0, 2).map(r => r.Ticker)")
        page.evaluate("""([a, b, refused]) => {
            D.stock_detail[a].db = 0; D.stock_detail[b].db = 1;
            const real = detailFileOf;   // the page's own address for any other bucket (2026-12-24)
            detailFileOf = bucket => bucket === 1 ? refused : real(bucket); }""", [a, b, REFUSED])

        assert page.evaluate("t => ensureDetail([t])", [a]) is True
        assert asked == [], "naming one stock asked for another bucket's file"
        assert page.evaluate("t => ensureDetail([t])", [b]) is False
        assert len(asked) == 1, asked

        st = page.evaluate("""([a, b]) => { const A = D.stock_detail[a], B = D.stock_detail[b];
            return { aReady: detailReady(A), aFailed: detailFailedFor(A), bReady: detailReady(B),
                     bFailed: detailFailedFor(B), bInFlight: detailInFlightFor(B),
                     loaded: DETAIL_LOADED, failed: DETAIL_FAILED, pending: DETAIL_PENDING,
                     files: detailFilesFor([a, b]).length }; }""", [a, b])
        assert st == {"aReady": True, "aFailed": False, "bReady": False, "bFailed": True, "bInFlight": False,
                      "loaded": False, "failed": True, "pending": False, "files": 2}, st
        # A failed file is retried when asked again (the next sheet), and fails again here.
        assert page.evaluate("t => ensureDetail([t])", [b]) is False
        assert len(asked) == 2, asked
        assert errors == []
    finally:
        ctx.close()


def test_with_one_file_every_stock_moves_together(browser):
    """A payload with no `detail_files` (no buckets, or one shard built by hand): one file holds
    every bucket, so naming any stock lands every stock. Since 2026-12-24 the published payload
    names a file per bucket, so the map is removed here - the premise is the test's own; the
    per-bucket layout is tests/test_detail_bucket_files.py's."""
    ctx = browser.new_context(viewport={"width": 1440, "height": 900})
    page = ctx.new_page()
    try:
        page.goto(PAGE.as_uri(), wait_until="load", timeout=60000)
        page.wait_for_function(READY, timeout=30000)
        sheet_warm.settle(page)
        if page.evaluate("() => !!D.detail_files"):
            # Only the one-file form is served beside a page without the map; a published page that
            # has one serves no dashboard_detail.js, so this case is not reachable on it.
            if not (ROOT / "dashboard_detail.js").exists():
                pytest.skip("the published page is split per bucket and serves no one-file shard")
            page.evaluate("() => { D.detail_files = null; }")
        t = page.evaluate("D.table_data.slice().sort((x, y) => x.Rank - y.Rank)[0].Ticker")
        assert sheet_warm.detail_loaded(page, [t]) == "loaded"
        st = page.evaluate("""() => ({ files: detailFilesFor(null).length, loaded: DETAIL_LOADED,
            ready: Object.values(D.stock_detail).every(s => detailReady(s)),
            attr: document.documentElement.dataset.detail })""")
        assert st == {"files": 1, "loaded": True, "ready": True, "attr": "loaded"}, st
    finally:
        ctx.close()
