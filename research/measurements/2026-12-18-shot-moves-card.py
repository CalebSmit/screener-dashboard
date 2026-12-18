"""Look at "What moves this stock" for three Specialty Industrial Machinery cards after the 2026-12-18 (13:00) reading (GNRC and DOV pinned, XYL none found), at
1440 and 375, on the page `scripts/rehearse_publish.py` leaves in logs/rehearse-publish/site/ (the page
the next data run publishes).

  TEL  - three links, figures moved to fiscal 2026, the longest sentence (20 words);
  ALLE - inherits its industry row (Security & Protection Services), both links reworded;
  KMI  - inherits Oil & Gas Midstream, source moved to sec.gov, one link reworded.

Prints the card's text and height, the page's scrollWidth, and any JS error; saves a shot of the card.
Usage: python research/measurements/2026-12-16-shot-moves-card.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
SITE = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "logs" / "rehearse-publish" / "site" / "dashboard.html"
OUT = ROOT / "logs" / "design"
WIDTHS = {"desktop": (1440, 1000), "mobile": (375, 812)}
TICKERS = tuple(sys.argv[2].split(",")) if len(sys.argv) > 2 else ("GNRC", "DOV", "XYL")


def main():
    from playwright.sync_api import sync_playwright
    from tests.sheet_warm import detail_loaded
    if not SITE.exists():
        sys.exit(f"no regenerated page at {SITE} - run scripts/rehearse_publish.py first")
    OUT.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch()
        for label, (w, h) in WIDTHS.items():
            for ticker in TICKERS:
                page = browser.new_context(viewport={"width": w, "height": h}).new_page()
                errors = []
                page.on("pageerror", lambda e: errors.append(str(e)))
                page.goto(SITE.as_uri(), wait_until="load", timeout=60_000)
                page.wait_for_function("!!window.SCREENER_CONTEXT", timeout=60_000)
                page.evaluate(f"openStockDetail('{ticker}')")
                page.wait_for_selector("#stock-modal .modal-body", state="visible")
                detail_loaded(page)
                page.wait_for_selector("#ctx-tie", state="attached", timeout=30_000)
                from tests.phone import open_section
                open_section(page, "modal-context")   # a phone folds the section; wide screens no-op
                page.evaluate("""() => { const c = document.getElementById('ctx-tie');
                    let e = c; while (e) { if (e.tagName === 'DETAILS') e.open = true;
                      if (e.classList && e.classList.contains('collapsed') && e.id) goToModal(e.id);
                      e = e.parentElement; }
                    c.scrollIntoView({block: 'start'}); }""")
                page.wait_for_timeout(300)
                hidden = page.evaluate("""() => { const out = []; let e = document.getElementById('ctx-tie');
                    while (e && e !== document.body) { const s = getComputedStyle(e);
                      if (s.display === 'none' || s.visibility === 'hidden' || e.hidden)
                        out.push(e.tagName + '#' + e.id + '.' + e.className); e = e.parentElement; } return out; }""")
                if hidden:
                    print(f"    hidden by: {hidden}")
                    page.context.close()
                    continue
                card = page.locator("#ctx-tie")
                text = card.inner_text()
                height = card.evaluate("e => Math.round(e.getBoundingClientRect().height)")
                sw = page.evaluate("document.documentElement.scrollWidth")
                shot = OUT / f"2026-12-18-moves-{ticker}-{label}.png"
                card.screenshot(path=str(shot))
                print(f"\n=== {ticker} at {label} ({w}px): card {height}px, page scrollWidth {sw} -> {shot.name}")
                print("    " + text.replace("\n", "\n    ")[:1400])
                if errors:
                    print(f"    JS ERRORS: {errors}")
                page.context.close()
        browser.close()


if __name__ == "__main__":
    main()
