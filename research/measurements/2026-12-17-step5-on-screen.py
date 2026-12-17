"""Phase 3 step 5: words on screen and height of the Excel / command-line sections, opened, at 1440 and 375px.

    git show <rev>:index.html > _before.html   (in the repo root, so the payload files resolve)
    python research/measurements/2026-12-17-step5-on-screen.py index.html _before.html

Opens the Methodology, opens one section from its heading (then, as "+subs", every sub-heading in it
as well - the new section opens to five sub-headings), and reads the words a reader sees (`innerText`
of that section's shown elements) and the height from its first shown element to its last (the heading excluded: it is sticky on a phone). Writes a screenshot of each opened
section to the system temp directory. Read-only: it never writes a file in the repo.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
TITLES = ("Portfolio construction", "Outputs", "Factor-exposure diagnostics", "Reproducibility",
          "Running it yourself", "If you run the code")

JS = """([title, subs]) => {
  const b = document.querySelector('#methodology-modal .methodology-body');
  const h = [...b.querySelectorAll('h2.m-acc')].find(e => e.textContent.trim().startsWith(title));
  if (!h) return null;
  if (h.getAttribute('aria-expanded') !== 'true') h.click();
  const k = h.dataset.msecHead;
  if (subs) [...b.querySelectorAll('h3.m-acc3')].filter(s => s.dataset.msec === k)
      .forEach(s => { if (s.getAttribute('aria-expanded') !== 'true') s.click(); });
  const on = e => e.getClientRects().length > 0;
  const els = [...b.querySelectorAll('[data-msec]')].filter(e => e.dataset.msec === k).filter(on);
  const words = els.map(e => e.innerText).join(' ').split(/\\s+/).filter(Boolean).length;
  const top = Math.min(...els.map(e => e.getBoundingClientRect().top));   // the heading is sticky on a phone
  const bottom = Math.max(...els.map(e => e.getBoundingClientRect().bottom));
  return {words, height: Math.round(bottom - top), sw: document.documentElement.scrollWidth};
}"""


def main() -> None:
    files = sys.argv[1:] or ["index.html"]
    out = Path(tempfile.gettempdir())
    with sync_playwright() as p:
        br = p.chromium.launch()
        for f in files:
            for w, h in ((1440, 900), (375, 812)):
                pg = br.new_page(viewport={"width": w, "height": h})
                pg.goto((ROOT / f).as_uri())
                pg.wait_for_function("typeof openMethodology === 'function'", timeout=30000)
                pg.evaluate("openMethodology()")
                pg.wait_for_function(
                    "document.querySelectorAll('#methodology-modal .methodology-body h2.m-acc').length > 0",
                    timeout=15000)
                words = height = 0
                for t in TITLES:
                    for subs in (False, True):
                        r = pg.evaluate(JS, [t, subs])
                        if r is None:
                            break
                        print(f"{f:<14}{w:>5}px  {t + (' +subs' if subs else ''):<34} {r}")
                        if subs:
                            words, height = words + r["words"], height + r["height"]
                        hd = pg.locator("#methodology-modal h2.m-acc", has_text=t).first
                        hd.scroll_into_view_if_needed()
                        pg.screenshot(path=str(out / f"step5-{Path(f).stem}-{w}-{t.split()[0]}-{int(subs)}.png"))
                print(f"{f:<14}{w:>5}px  everything opened: {words} words, {height}px")
                pg.close()
        br.close()
    print("screenshots in", out)


if __name__ == "__main__":
    main()
