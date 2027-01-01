"""Look at CLX's EV/sales row and Data provenance with the regenerated revenue_source (synthesis 2026-12-30).

Copies the published page files to a temporary folder, writes the generator's page and the payload
with `kpis.revenue_source` rebuilt by this tree's `generate_dashboard._revenue_source` from the
published run, opens CLX at 1440 and 375 px, opens Valuation's EV/sales row, prints the row's and
Data provenance's text, and writes screenshots to logs/design/ (gitignored). Changes no repo file.

    python research/measurements/2026-12-30-look-at-clx-ev-sales.py [TICKER]
"""
import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import generate_dashboard as gd  # noqa: E402
from examples import payload_files  # noqa: E402

PREFIX = "window.SCREENER_DATA = "


def main(t="CLX"):
    from playwright.sync_api import sync_playwright
    tmp = Path(tempfile.mkdtemp(prefix="clx-look-"))
    for f in payload_files():
        shutil.copy(ROOT / f, tmp / f)
    text = (tmp / "dashboard_data.js").read_text(encoding="utf-8")
    body = text[text.index(PREFIX) + len(PREFIX):].rstrip().rstrip(";")
    data = json.loads(body)
    run = ROOT / "runs" / data["kpis"]["run_id"]
    meta = json.loads((run / "meta.json").read_text(encoding="utf-8"))
    data["kpis"]["revenue_source"] = gd._revenue_source(meta, gd._run_filed_revenue(run))
    print("left_out now names", t, ":", t in data["kpis"]["revenue_source"]["left_out"])
    (tmp / "dashboard_data.js").write_text(PREFIX + json.dumps(data) + ";", encoding="utf-8")
    (tmp / "index.html").write_text(gd.generate_html(methodology_html="<p>m</p>", data_timestamp="t",
                                                     data_version="v"), encoding="utf-8")
    out = ROOT / "logs" / "design"
    out.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        b = p.chromium.launch()
        for w, h in ((1440, 900), (375, 812)):
            pg = b.new_page(viewport={"width": w, "height": h})
            pg.goto((tmp / "index.html").as_uri(), wait_until="load", timeout=60000)
            pg.wait_for_function("typeof openStockDetail === 'function' && window.SCREENER_CONTEXT", timeout=60000)
            pg.evaluate(f"openStockDetail({t!r})")
            pg.wait_for_function("t => ensureDetail([t])", arg=t, timeout=60000)
            pg.evaluate("ensureDetail([%r])" % t)
            pg.wait_for_timeout(1500)
            pg.evaluate("openWorkings('valuation')")
            pg.wait_for_timeout(500)
            row = pg.locator("#cat-detail-valuation tr[data-metric='ev_sales'] .wk-more")
            if row.count():
                row.scroll_into_view_if_needed()
                row.click()
                pg.wait_for_timeout(800)
            card = pg.evaluate("""() => { const c = document.querySelector('#cat-detail-valuation tr.wk-detail .wk-card');
                                          if (c && c.textContent.trim()) return c.textContent.replace(/\\s+/g, ' ');
                                          const d = document.createElement('div');
                                          d.innerHTML = metricDetailHtml('ev_sales', D.stock_detail[UX.current], null);
                                          return '(rendered, not opened) ' + d.textContent.replace(/\\s+/g, ' '); }""")
            evrow = pg.evaluate("""() => { const r = document.querySelector("#cat-detail-valuation tr[data-metric='ev_sales']");
                                          return r ? r.textContent.replace(/\\s+/g, ' ') : null; }""")
            off = pg.evaluate("""() => { const e = document.querySelector('#cat-detail-valuation .wk-off');
                                        return e ? e.textContent.replace(/\\s+/g, ' ') : null; }""")
            print(f"--- {w}px ev_sales row: {evrow}\n--- not-used list: {off}")
            prov = pg.evaluate("""() => { const e = document.getElementById('provenance-revenue');
                                          return e ? e.textContent.replace(/\\s+/g, ' ') : null; }""")
            print(f"\n--- {w}px EV/sales card:\n{card}\n--- provenance-revenue:\n{prov}")
            card_el = pg.locator("#cat-detail-valuation tr.wk-detail .wk-card").first
            target = card_el if card_el.count() else pg.locator("#cat-detail-valuation")
            target.screenshot(path=str(out / f"2026-12-30-{t}-ev-sales-{w}.png"))
            pg.close()
        b.close()
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main(*sys.argv[1:2])
