"""Does tests/test_every_panel_reads_clean.py read the panels dashboard_detail.js fills?

Retrospective 2026-12-11. The sweep opens every stock's sheet inside one synchronous evaluate().
`openStockDetail` asks for dashboard_detail.js but cannot wait for it inside that loop, so whether
the metric rows, "Why it ranks here" and the reported figures are on screen depends on whether the
idle pre-warm happened to load the file first. This prints, for the fixture as written and with
`sheet_warm.detail_loaded` called first: the detail state at sweep time, the text length of one
sheet, and the sweep's hit count.

Run: python research/measurements/2026-12-11-panel-sweep-reads-the-detail-file.py
"""
from __future__ import annotations

import importlib.util
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import generate_dashboard as gd  # noqa: E402
from playwright import sync_api  # noqa: E402
from tests import sheet_warm  # noqa: E402

spec = importlib.util.spec_from_file_location("t", ROOT / "tests" / "test_every_panel_reads_clean.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

ONE = """() => { const t = D.table_data[0].Ticker; openStockDetail(t);
  const e = document.getElementById('stock-modal'); const n = e ? e.innerText.length : -1;
  closeModal(); return n; }"""


def main() -> None:
    d = Path(tempfile.mkdtemp())
    (d / "index.html").write_text(gd.generate_html(methodology_html="<p>m</p>", data_timestamp="t",
                                                   data_version="v"), encoding="utf-8")
    for f in ("dashboard_data.js", "dashboard_context.js", "dashboard_detail.js"):
        shutil.copy(ROOT / f, d / f)
    with sync_api.sync_playwright() as p:
        b = p.chromium.launch()
        for wait in (False, True):
            for trial in range(3):
                pg = b.new_page(viewport={"width": 375, "height": 812})
                pg.goto((d / "index.html").as_uri(), wait_until="load", timeout=60000)
                pg.wait_for_function("typeof openStockDetail === 'function' && typeof D !== 'undefined' && "
                                     "Object.values(D.stock_detail).some(s => s.ctx)", timeout=60000)
                if wait:
                    sheet_warm.detail_loaded(pg)
                state = pg.evaluate("document.documentElement.dataset.detail || 'unset'")
                chars = pg.evaluate(ONE)
                out = pg.evaluate(mod.SWEEP, mod.BROKEN)
                print(f"wait_for_detail={wait} trial={trial}: detail={state!r}, one sheet "
                      f"{chars} chars, opened {out['n']}, hits {len(out['hits'])} {out['hits'][:3]}")
                pg.close()
        b.close()
    shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    main()
