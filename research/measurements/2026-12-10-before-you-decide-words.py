"""Words in a stock's "Before you decide" (OWNER_FOCUS.md 2026-12-09 "Fewer words", item 3).

Opens the committed index.html in Chromium, renders the section for every stock with a context
record, and counts words two ways:
  * as loaded - innerText of #modal-context, research paragraphs clamped (clamped text still counts:
    it is in the column, and the owner asked for the text itself to be shorter);
  * research only - the .ctx-why paragraphs.
Also the height of the section at 375px for one stock (tests/examples.EX).

Usage: python research/measurements/2026-12-10-before-you-decide-words.py [label]
Prints JSON. Read-only: it never writes a published file.
"""
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from playwright.sync_api import sync_playwright  # noqa: E402
from tests import examples  # noqa: E402

PAGE = ROOT / "index.html"
JS = r"""() => {
  const out = {};
  const ts = Object.keys(D.stock_detail).filter(t => D.stock_detail[t].ctx);
  for (const t of ts) {
    renderContext(t, D.stock_detail[t]);
    const host = document.getElementById('modal-context');
    const all = host.innerText.split(/\s+/).filter(Boolean).length;
    let why = 0;
    host.querySelectorAll('.ctx-why').forEach(p => { why += p.textContent.split(/\s+/).filter(Boolean).length; });
    out[t] = [all, why];
  }
  return out;
}"""


def main():
    label = sys.argv[1] if len(sys.argv) > 1 else "now"
    ex = examples.EX if hasattr(examples, "EX") else None
    with sync_playwright() as p:
        b = p.chromium.launch()
        page = b.new_page(viewport={"width": 1440, "height": 900})
        page.goto(PAGE.as_uri(), wait_until="load", timeout=60000)
        page.wait_for_function("!!window.SCREENER_CONTEXT && document.querySelectorAll('#universe-tbody tr[data-t]').length > 0", timeout=60000)
        page.evaluate("openStockDetail(Object.keys(D.stock_detail)[0])")
        page.wait_for_timeout(1500)
        counts = page.evaluate(JS)
        ph = b.new_page(viewport={"width": 375, "height": 812}, is_mobile=True, has_touch=True)
        ph.goto(PAGE.as_uri(), wait_until="load", timeout=60000)
        ph.wait_for_function("!!window.SCREENER_CONTEXT && document.querySelectorAll('#universe-tbody tr[data-t]').length > 0", timeout=60000)
        t = ex or "EXPE"
        ph.evaluate(f"openStockDetail({t!r})")
        ph.wait_for_timeout(2500)
        ph.evaluate("goToModal('section-context')")
        ph.wait_for_timeout(1500)
        h = ph.evaluate("document.getElementById('modal-context').getBoundingClientRect().height")
        cards = ph.evaluate("[...document.querySelectorAll('#modal-context .ctx-card')].map(c => "
                            "[c.querySelector('.ctx-h').innerText.split('\\n')[0], c.innerText.split(/\\s+/).filter(Boolean).length])")
        b.close()
    alls = [v[0] for v in counts.values()]
    whys = [v[1] for v in counts.values()]
    print(json.dumps({
        "label": label, "stocks": len(counts),
        "words_median": statistics.median(alls), "words_max": max(alls),
        "research_words_median": statistics.median(whys), "research_words_max": max(whys),
        "example": t, "example_words": counts.get(t), "example_height_375": round(h), "example_cards_375": cards,
    }, indent=1))


if __name__ == "__main__":
    main()
