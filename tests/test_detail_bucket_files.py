"""One detail file per bucket (2026-12-24; `plan/universe-expansion.md` phase 1, bucketing step 3).

Steps 1 and 2 gave each stock a bucket (`db`) and made the page keep the shard's state per file, with
every bucket still mapped to the one `dashboard_detail.js`. This step writes one file per bucket -
`dashboard_detail_<NN>.js` - and publishes their addresses, each with its own version, in first paint
(`detail_files`), so the page never builds a file name (row 0.8's rule) and every reader of the
published payload finds the files from the payload itself. Measured on the 2026-12-24 02:00 run: 17
files, a median 58 KB gzipped each, against 1,009 KB for the one file a sheet used to fetch.

What has to hold, each checked here:

1. **The split loses nothing and doubles nothing:** the union of the bucket files is exactly what
   `split_detail` makes, each stock in its own bucket's file; a stock with no bucket goes to the
   one-file `dashboard_detail.js`; a payload with no buckets at all is the one-file form unchanged.
2. **`split_detail` alone still means one shard** - it drops any `detail_files` it finds, so a test
   that rebuilds a page from a published payload does not send it to files that shard is not in.
3. **The sweep:** writing a run's files removes every detail file of the pattern it did not write
   (the one-file form included), and nothing else - a run with fewer buckets must not leave Pages
   serving an old run's figures. The same for installing a run's files at the root.
4. **The staged check** (`scripts/check_detail_files.py`, run by the data loop after staging and by
   the code loop's gate 3) refuses a named file that is missing and a bucket file nobody names.
5. **The health gate folds every bucket file back**, and a named file that is missing raises rather
   than letting the gate judge half a payload.
6. **On the real page**, built from the published payload split into buckets here: naming one stock
   fetches only its bucket's file, opening a sheet fetches its own and its default peers' buckets and
   nothing else, and the sheet's figures arrive.

The buckets in 6 are assigned by this test, so its premise does not depend on what the committed
payload carries.
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import generate_dashboard as gd  # noqa: E402
import check_detail_files as cdf  # noqa: E402
import check_run_health as h  # noqa: E402

from tests import sheet_warm  # noqa: E402


def _built(n: int = 9, buckets=(0, 0, 0, 1, 1, 1, 2, 2, None)) -> dict:
    sd = {}
    for i in range(n):
        t = f"T{i}"
        s = {"composite": 50.0 + i, "about": f"Company {i} makes things.", "raw": {"pe": 10.0 + i},
             "pct": {"pe": 0.5}}
        if buckets[i] is not None:
            s["db"] = buckets[i]
        sd[t] = s
    return {"stock_detail": sd, "table_data": [{"Ticker": t} for t in sd]}


# --------------------------------------------------------------------------- 1-2. the split
def test_the_bucket_files_together_are_the_one_shard_exactly():
    data = _built()
    whole = gd.split_detail(copy.deepcopy(data))["detail"]
    files, manifest = gd.split_detail_files(data)
    union: dict = {}
    for name, shard in files.items():
        assert not set(shard["detail"]) & set(union), f"{name} repeats a stock"
        union.update(shard["detail"])
    assert union == whole
    assert manifest == {"0": "dashboard_detail_00.js", "1": "dashboard_detail_01.js", "2": "dashboard_detail_02.js"}
    assert set(files["dashboard_detail_01.js"]["detail"]) == {"T3", "T4", "T5"}
    assert set(files[gd.DETAIL_FILE]["detail"]) == {"T8"}          # the stock with no bucket
    assert not any(k in s for s in data["stock_detail"].values() for k in gd.DETAIL_KEYS)


def test_no_buckets_is_the_one_file_form_unchanged():
    data = _built(buckets=(None,) * 9)
    files, manifest = gd.split_detail_files(data)
    assert manifest == {} and list(files) == [gd.DETAIL_FILE] and len(files[gd.DETAIL_FILE]["detail"]) == 9


def test_with_every_stock_bucketed_the_one_file_is_not_written():
    data = _built(buckets=(0, 0, 0, 1, 1, 1, 2, 2, 2))
    files, _ = gd.split_detail_files(data)
    assert gd.DETAIL_FILE not in files


def test_split_detail_alone_drops_a_manifest_it_finds():
    data = _built()
    data["detail_files"] = {"0": "./dashboard_detail_00.js?v=x"}
    gd.split_detail(data)
    assert "detail_files" not in data


def test_the_file_name_is_a_fixed_function_of_the_bucket():
    assert gd.detail_bucket_file(3) == "dashboard_detail_03.js"
    assert gd.detail_bucket_file(117) == "dashboard_detail_117.js"
    assert gd.is_detail_file("dashboard_detail.js") and gd.is_detail_file("dashboard_detail_07.js")
    for other in ("dashboard_data.js", "dashboard_detail_bucket_test.js", "dashboard_detail_07.json"):
        assert not gd.is_detail_file(other), other


# --------------------------------------------------------------------------- 3. the sweep
def test_writing_a_run_sweeps_every_detail_file_it_did_not_write(tmp_path):
    for name in ("dashboard_detail.js", "dashboard_detail_00.js", "dashboard_detail_05.js",
                 "dashboard_detail_bucket_test.js", "dashboard_data.js"):
        (tmp_path / name).write_text("old", encoding="utf-8")
    removed = gd.write_detail_files(tmp_path, {"dashboard_detail_00.js": '{"detail":{}}',
                                               "dashboard_detail_01.js": '{"detail":{}}'})
    assert removed == ["dashboard_detail.js", "dashboard_detail_05.js"]
    assert gd.detail_file_names(tmp_path) == ["dashboard_detail_00.js", "dashboard_detail_01.js"]
    assert (tmp_path / "dashboard_detail_bucket_test.js").exists() and (tmp_path / "dashboard_data.js").exists()
    assert (tmp_path / "dashboard_detail_00.js").read_text(encoding="utf-8") == 'window.SCREENER_DETAIL = {"detail":{}};'


def test_installing_a_run_at_the_root_sweeps_too(tmp_path):
    run, root = tmp_path / "run", tmp_path / "root"
    run.mkdir(), root.mkdir()
    (run / "dashboard_detail_00.js").write_text("new", encoding="utf-8")
    (root / "dashboard_detail.js").write_text("old whole", encoding="utf-8")
    (root / "dashboard_detail_09.js").write_text("old bucket", encoding="utf-8")
    assert gd.install_detail_files(run, root) == ["dashboard_detail.js", "dashboard_detail_09.js"]
    assert gd.detail_file_names(root) == ["dashboard_detail_00.js"]
    # A run folder with no shard (a run that wrote no page) leaves the root alone.
    empty = tmp_path / "empty"
    empty.mkdir()
    assert gd.install_detail_files(empty, root) == [] and gd.detail_file_names(root) == ["dashboard_detail_00.js"]


def test_the_payload_file_list_names_the_one_file_when_there_is_no_shard(tmp_path):
    assert gd.payload_file_names(tmp_path) == ["dashboard_data.js", gd.CONTEXT_FILE, gd.DETAIL_FILE]
    (tmp_path / "dashboard_detail_02.js").write_text("x", encoding="utf-8")
    assert gd.payload_file_names(tmp_path)[-1] == "dashboard_detail_02.js"


# --------------------------------------------------------------------------- 4. the staged check
def test_the_check_refuses_a_missing_file_and_a_stale_one():
    payload = {"detail_files": {"0": "./dashboard_detail_00.js?v=a", "1": "./dashboard_detail_01.js?v=b"}}
    assert cdf.problems(payload, {"dashboard_detail_00.js", "dashboard_detail_01.js"}) == []
    assert cdf.problems(payload, {"dashboard_detail_00.js", "dashboard_detail_01.js", gd.DETAIL_FILE}) == []
    missing = cdf.problems(payload, {"dashboard_detail_00.js"})
    assert len(missing) == 1 and "dashboard_detail_01.js" in missing[0] and "not there" in missing[0]
    stale = cdf.problems(payload, {"dashboard_detail_00.js", "dashboard_detail_01.js", "dashboard_detail_02.js"})
    assert len(stale) == 1 and "dashboard_detail_02.js" in stale[0] and "stale" in stale[0]
    assert cdf.problems({}, {gd.DETAIL_FILE}) == []
    assert cdf.problems({}, set()) != []


def test_the_check_passes_on_the_committed_tree():
    """Whatever layout the committed payload has, it and the files beside it agree."""
    if not (ROOT / "dashboard_data.js").exists():
        pytest.skip("MISSING DATA: no published payload")
    assert cdf.main([]) == 0


def test_both_runners_call_it():
    data_run = (ROOT / "scripts" / "data-run.ps1").read_text(encoding="utf-8")
    assert "'scripts/check_detail_files.py', '--index'" in data_run
    # after staging, before the commit
    assert data_run.index("check_detail_files.py") > data_run.index("$DataArtifacts = @(")
    assert data_run.index("check_detail_files.py") < data_run.index("@('commit', '-m', $headline)")
    assert "'dashboard_detail_*.js'" in data_run.split("function Undo-RunArtifacts", 1)[1].split("}", 1)[0]
    code_run = (ROOT / "scripts" / "nightly-screener.ps1").read_text(encoding="utf-8")
    assert "'scripts/check_detail_files.py'" in code_run


# --------------------------------------------------------------------------- 5. the fold
def _write_site(folder: Path, data: dict) -> None:
    files, manifest = gd.split_detail_files(data)
    if manifest:
        data["detail_files"] = {b: f"./{n}?v=t" for b, n in manifest.items()}
    (folder / "dashboard_data.js").write_text("window.SCREENER_DATA = " + json.dumps(data) + ";", encoding="utf-8")
    gd.write_detail_files(folder, {n: json.dumps(s) for n, s in files.items()})


def test_the_health_gate_folds_every_bucket_file_back(tmp_path):
    _write_site(tmp_path, _built())
    text = (tmp_path / "dashboard_data.js").read_text(encoding="utf-8")
    payload = h.fold_shards(json.loads(text[text.index("{"):text.rindex("}") + 1]), h._dir_reader(tmp_path))
    assert all(s.get("about") for s in payload["stock_detail"].values())


def test_a_named_bucket_file_that_is_missing_raises(tmp_path):
    _write_site(tmp_path, _built())
    (tmp_path / "dashboard_detail_01.js").unlink()
    text = (tmp_path / "dashboard_data.js").read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="dashboard_detail_01.js"):
        h.fold_shards(json.loads(text[text.index("{"):text.rindex("}") + 1]), h._dir_reader(tmp_path))


# --------------------------------------------------------------------------- 6. the page
def test_the_page_reads_a_buckets_address_from_the_payload():
    src = gd.generate_html(methodology_html="<p>m</p>", data_timestamp="t", data_version="v")
    fn = src[src.index("function detailFileOf(bucket)"):][:300]
    assert "D.detail_files" in fn and "DETAIL_SRC" in fn


sync_api = pytest.importorskip("playwright.sync_api", reason="playwright not installed")


@pytest.fixture(scope="module")
def site(tmp_path_factory):
    """The published page split into buckets here: every stock's bucket set by this test (runs of 40
    in rank order), so the premise is the test's own."""
    from tests import examples
    names = examples.payload_files()
    for f in names:
        if not (ROOT / f).exists():
            pytest.skip(f"MISSING DATA: no published {f}")
    text = (ROOT / "dashboard_data.js").read_text(encoding="utf-8")
    data = h.fold_shards(json.loads(text[text.index("{"):text.rindex("}") + 1]), h._dir_reader(ROOT))
    ctx = gd.split_context(data)
    ranked = sorted((r for r in data["table_data"] if r.get("Rank")), key=lambda r: (r["Rank"], r["Ticker"]))
    order = [r["Ticker"] for r in ranked] + sorted(set(data["stock_detail"]) - {r["Ticker"] for r in ranked})
    for i, t in enumerate(order):
        data["stock_detail"][t]["db"] = i // 40
    d = tmp_path_factory.mktemp("buckets")
    files, manifest = gd.split_detail_files(data)
    data["detail_files"] = {b: f"./{n}?v=t" for b, n in manifest.items()}
    (d / "dashboard_data.js").write_text("window.SCREENER_DATA = " + gd.payload_json(data) + ";", encoding="utf-8")
    (d / gd.CONTEXT_FILE).write_text("window.SCREENER_CONTEXT = " + gd.payload_json(ctx) + ";", encoding="utf-8")
    gd.write_detail_files(d, {n: gd.payload_json(s) for n, s in files.items()})
    (d / "index.html").write_text(gd.generate_html(methodology_html="<p>m</p>", data_timestamp="t",
                                                   data_version="v"), encoding="utf-8")
    return d, data, ranked


@pytest.fixture(scope="module")
def browser():
    with sync_api.sync_playwright() as p:
        try:
            b = p.chromium.launch()
        except Exception as exc:  # noqa: BLE001
            pytest.skip(f"no usable chromium: {exc}")
        yield b
        b.close()


def _open(browser, d: Path):
    ctx = browser.new_context(viewport={"width": 1440, "height": 900})
    page = ctx.new_page()
    errors: list[str] = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    asked: list[str] = []
    page.on("request", lambda r: asked.append(r.url.rsplit("/", 1)[-1].split("?", 1)[0])
            if "dashboard_detail" in r.url else None)
    page.goto((d / "index.html").as_uri(), wait_until="load", timeout=60000)
    page.wait_for_function("typeof D !== 'undefined' && typeof openStockDetail === 'function'", timeout=60000)
    sheet_warm.settle(page)
    return ctx, page, asked, errors


def test_naming_one_stock_fetches_only_its_buckets_file(browser, site):
    d, data, ranked = site
    ctx, page, asked, errors = _open(browser, d)
    try:
        t = ranked[45]["Ticker"]                                    # bucket 1, by this test's rule
        assert sheet_warm.detail_loaded(page, [t]) == "loaded"
        assert asked == ["dashboard_detail_01.js"], asked
        st = page.evaluate("""t => ({ mine: detailReady(D.stock_detail[t]),
            first: detailReady(D.stock_detail[D.table_data.slice().sort((x, y) => x.Rank - y.Rank)[0].Ticker]),
            about: !!D.stock_detail[t].about || !D.stock_detail[t].hasOwnProperty('db') })""", t)
        assert st["mine"] is True and st["first"] is False, st
        assert errors == []
    finally:
        ctx.close()


def test_a_sheet_fetches_its_own_and_its_peers_buckets_and_nothing_else(browser, site):
    d, data, ranked = site
    ctx, page, asked, errors = _open(browser, d)
    try:
        t = ranked[0]["Ticker"]
        want = {gd.detail_bucket_file(data["stock_detail"][t]["db"])}
        for p in data["stock_detail"][t].get("peers") or []:
            if p.get("ticker") in data["stock_detail"]:
                want.add(gd.detail_bucket_file(data["stock_detail"][p["ticker"]]["db"]))
        page.evaluate("t => openStockDetail(t)", t)
        assert sheet_warm.detail_loaded(page, [t]) == "loaded"
        page.wait_for_function("() => !document.querySelector('#modal-about') || "
                               "!/Loading/.test(document.querySelector('#modal-about').textContent)", timeout=30000)
        assert set(asked) == want, (sorted(set(asked)), sorted(want))
        assert len(asked) == len(set(asked)), f"a file was fetched twice: {asked}"
        assert errors == []
    finally:
        ctx.close()
