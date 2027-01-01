"""A local preview of the view (BUILD-SPEC.md 13.8): the page with the view on, built beside the data.

Nothing here is tracked or published. It reads the root payloads as they are and writes a folder
under ``data/second_opinion/preview/`` that opens from disk.
"""

import re
import shutil
from pathlib import Path

from . import paths, publish, view


def _scripts(root: Path):
    import sys
    if str(root / "scripts") not in sys.path:
        sys.path.insert(0, str(root / "scripts"))


def build(root: Path | None = None, out: Path | None = None, latest_path: Path | None = None, as_of: str | None = None,
          *, detail_patch: dict | None = None, links: dict | None = None) -> Path:
    """Write the preview folder and return its page. ``detail_patch`` and ``links`` are for tests."""
    import generate_dashboard as gd
    root = Path(root or paths.REPO_ROOT)
    _scripts(root)
    import check_run_health as health
    import rebuild_page
    out = Path(out or paths.DATA_DIR / "preview")
    out.mkdir(parents=True, exist_ok=True)
    page = (root / "index.html").read_text(encoding="utf-8")
    stamp_on_page = re.search(r'<span id="gen-time">([^<]*)</span>', page)
    for name in gd.payload_file_names(root):
        if name != gd.SECOND_OPINION_FILE:
            shutil.copy2(root / name, out / name)
    data = health.fold_shards(health._parse_payload_file(root / "dashboard_data.js"), health._dir_reader(root))
    latest_path = Path(latest_path or paths.LATEST)
    # The preview shows the stored read whatever its age: the freshness rule is for the published page.
    stamp = as_of or (view.load_latest(latest_path, "")[0] or {}).get("finished_at_local") or data["kpis"]["run_timestamp"]
    detail = data["stock_detail"]
    for t, patch in (detail_patch or {}).items():
        detail[t] = dict(detail.get(t) or {}, **patch)
    payload = view.build_payload(latest_path, data["table_data"], detail, stamp,
                                 history=publish.recent_logs(paths.LOG_DIR, 10), enabled=True, links=links)
    so_version = gd.write_second_opinion_payload(out / gd.SECOND_OPINION_FILE, payload)
    det = root / gd.DETAIL_FILE
    html = gd.generate_html(
        methodology_html=gd._load_methodology_html(), data_timestamp=stamp_on_page.group(1) if stamp_on_page else "",
        data_version=rebuild_page._version(root / "dashboard_data.js", "window.SCREENER_DATA = "),
        context_version=rebuild_page._version(root / gd.CONTEXT_FILE, "window.SCREENER_CONTEXT = "),
        detail_version=rebuild_page._version(det, "window.SCREENER_DETAIL = ") if det.exists() else "none",
        second_opinion_version=so_version, second_opinion_enabled=True)
    (out / "index.html").write_text(html, encoding="utf-8")
    return out / "index.html"
