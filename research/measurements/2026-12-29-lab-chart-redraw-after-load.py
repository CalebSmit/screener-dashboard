"""Does the lab page redraw its chart after the test's _goto has returned, on a touch viewport?

Run from the repo root: python <this file> [trials]
Logs, per trial: ms from _goto's return to each `resize` event and to each replacement of #ch-bars svg.
"""
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path.cwd()
PAGE = ROOT / "lab.html"
WAIT = 30000
INIT = """
window.__ev = [];
window.addEventListener('resize', () => window.__ev.push(['resize', performance.now(), innerWidth, innerHeight]));
new MutationObserver(ms => { for (const m of ms) for (const n of m.addedNodes)
    if (n.nodeName && n.nodeName.toLowerCase() === 'svg' && n.parentNode && n.parentNode.id === 'ch-bars')
        window.__ev.push(['svg', performance.now()]); }).observe(document, {childList: true, subtree: true});
"""

trials = int(sys.argv[1]) if len(sys.argv) > 1 else 8
with sync_playwright() as p:
    browser = p.chromium.launch()
    late = 0
    for i in range(trials):
        ctx = browser.new_context(viewport={"width": 375, "height": 900}, has_touch=True, is_mobile=True)
        ctx.add_init_script(INIT)
        page = ctx.new_page()
        page.goto(PAGE.as_uri() + "#size-effect", wait_until="load", timeout=60000)
        page.wait_for_function("window.LAB_STATE && window.LAB_STATE() && window.LAB_STATE().id === 'size-effect'", timeout=WAIT)
        page.wait_for_function("!document.querySelector('#lab [aria-busy=\"true\"]')", timeout=WAIT)
        t0 = page.evaluate("performance.now()")
        page.wait_for_timeout(4000)
        ev = page.evaluate("window.__ev")
        after = [(k, round(t - t0), *rest) for k, t, *rest in ev if t > t0]
        before = [(k, round(t - t0), *rest) for k, t, *rest in ev if t <= t0]
        fonts = page.evaluate("[...document.fonts].filter(f => f.status === 'loaded').length")
        late += bool([e for e in after if e[0] == 'svg'])
        print(f"trial {i}: before goto returned {before}; AFTER {after}; faces loaded {fonts}")
        ctx.close()
    print(f"{late} of {trials} trials redrew #ch-bars after _goto returned")
    browser.close()
