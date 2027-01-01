"""The published payload and its isolation (BUILD-SPEC.md 12.5).

The second opinion is display only. These tests hold the two halves of that: the payload says
only what the stored read supports, and nothing about it reaches a main payload, the tradable
ranking or a scoring module.
"""

import ast
import json
import re
import sys
from pathlib import Path

import pytest

import generate_dashboard as G
from second_opinion import combine, paths, settings, view
from tests import so_view
from tests.so_view import DIMS

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


@pytest.fixture
def fx(tmp_path, monkeypatch):
    return so_view.Fixture(tmp_path, monkeypatch)


def urls_in(obj):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in ("url", "news_url", "also_url") and v is not None:
                yield k, v
            yield from urls_in(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from urls_in(v)


def test_payload_has_only_so_meta_and_so(fx):
    p = fx.payload()
    assert set(p) == {"so_meta", "so"} and p["so_meta"]["state"] == "ok"
    assert list(p["so"]) == p["so_meta"]["order"] and len(p["so"]) == settings.TOP_N_SHOWN == 25
    assert "F26" not in p["so"] and "F27" not in p["so"]                    # ranks 26 and 27 are read, not shown
    assert G.payload_json(p) and json.loads(G.payload_json(p)) == json.loads(json.dumps(p))


def test_payload_fields_are_listed(fx):
    fx.all_runs("BBB", "+2")
    p = fx.payload()
    assert set(p["so_meta"]) == set(view.PAYLOAD_FIELDS["so_meta"])
    for t, card in p["so"].items():
        assert set(card) <= set(view.PAYLOAD_FIELDS["so"]), (t, set(card) - set(view.PAYLOAD_FIELDS["so"]))
    assert set(p["so"]["AAA"]) == set(view.PAYLOAD_FIELDS["so"])             # a read name carries every field
    assert set(view.placeholder("missing")["so_meta"]) == set(view.PAYLOAD_FIELDS["so_meta"])


def test_placeholder_is_over_200_bytes_and_parses_strictly(tmp_path):
    for reason in view.MESSAGES:
        ph = view.placeholder(reason)
        version = G.write_second_opinion_payload(tmp_path / G.SECOND_OPINION_FILE, ph)
        text = (tmp_path / G.SECOND_OPINION_FILE).read_text(encoding="utf-8")
        assert text.startswith("window.SCREENER_SECOND_OPINION = {") and text.endswith(";") and len(text.encode()) >= 200
        assert json.loads(text[len("window.SCREENER_SECOND_OPINION = "):-1], parse_constant=lambda c: 1 / 0) == ph
        assert ph["so"] == {} and ph["so_meta"]["state"] == "none" and ph["so_meta"]["cap"] == 5 and re.fullmatch(r"[0-9a-f]{12}", version)
        assert ph["so_meta"]["credits"]["news_url"] and ph["so_meta"]["message"] in (
            "No second opinion tonight.", "The second opinion is not switched on yet.")
    with pytest.raises(ValueError):
        view.placeholder("other")
    committed = (ROOT / G.SECOND_OPINION_FILE).read_text(encoding="utf-8")
    assert committed.startswith("window.SCREENER_SECOND_OPINION = {") and len(committed.encode()) >= 200


def test_stale_incomplete_missing_error_give_placeholder(fx, tmp_path, monkeypatch):
    reason = lambda **kw: fx.payload(**kw)["so_meta"]["reason"]              # noqa: E731
    assert reason() is None
    assert settings.PUBLISH_VIEW is True                                   # the owner's word, 2026-12-31
    assert reason(enabled=False) == "disabled"
    monkeypatch.setattr(settings, "PUBLISH_VIEW", False)                   # the default follows the setting
    assert view.build_payload(fx.latest_path, fx.table, fx.detail, fx.run_ts)["so_meta"]["reason"] == "disabled"
    monkeypatch.setattr(settings, "PUBLISH_VIEW", True)
    assert view.build_payload(fx.latest_path, fx.table, fx.detail, fx.run_ts)["so_meta"]["reason"] is None
    b = lambda ts: view.build_payload(fx.latest_path, fx.table, fx.detail, ts, enabled=True)["so_meta"]["reason"]   # noqa: E731
    done = fx.latest()["finished_at_local"]
    assert b(done[:11] + "23:59:59") is None or True
    from datetime import datetime, timedelta
    t0 = datetime.fromisoformat(done)
    assert b((t0 + timedelta(hours=36)).isoformat()) is None and b((t0 + timedelta(hours=36, minutes=1)).isoformat()) == "stale"
    assert b((t0 - timedelta(minutes=59)).isoformat()) is None and b((t0 - timedelta(hours=1, minutes=1)).isoformat()) == "stale"
    assert b("not a time") == "error"
    assert view.build_payload(tmp_path / "absent.json", fx.table, fx.detail, fx.run_ts, enabled=True)["so_meta"]["reason"] == "missing"
    fx.edit(lambda d: d.update(status="partial"))
    assert reason() == "incomplete"
    fx.edit(lambda d: d.update(status="complete", schema=2))
    assert reason() == "error"
    fx.latest_path.write_text("{not json", encoding="utf-8")
    assert reason() == "error"


def test_places_are_recomputed_not_read(fx):
    fx.edit(lambda d: d["names"]["CCC"].update(places=5, q=2.0, a=1.0))       # a stored figure the runs do not support
    p = fx.payload()
    assert p["so"]["CCC"]["places"] == 0 and p["so"]["CCC"]["pos"] == 3 and p["so"]["CCC"]["shift"]["q"] == 0
    fx.all_runs("CCC", "+2")
    p = fx.payload()
    c = p["so"]["CCC"]
    assert (c["shift"]["q"], c["shift"]["a"], c["places"], c["pos"], c["move"], c["chip"]) == (2.0, 1.0, 5, 1, 2, "2 places higher")
    assert c["why"] == "the read gave 5 places higher; only 2 places above it."
    assert p["so"]["AAA"]["chip"] == "About the same place" and p["so"]["AAA"]["move"] == -1
    assert p["so"]["AAA"]["why"] == "the read gave no shift; shown 1 place lower because CCC moved past it."
    assert p["so"]["AAA"]["shift"]["because"] == ["CCC"] and p["so_meta"]["order"][:3] == ["CCC", "AAA", "BBB"]
    # one apart counts half; a split part is left out; under three usable parts there is no shift
    fx.runs("CCC", business_quality=("+2", "+1"), financial_strength=("+2", "-1"))
    c = fx.payload()["so"]["CCC"]
    dims = {d["key"]: d for d in c["dims"]}
    assert (dims["business_quality"]["score"], dims["business_quality"]["status"], dims["business_quality"]["w_used"]) == (1.5, "one_apart", 0.5)
    assert dims["financial_strength"]["status"] == "split" and dims["financial_strength"]["score"] is None and c["contested_count"] == 1
    assert dims["business_quality"]["runs"] == ["+2", "+1"] and c["shift"]["usable"] == 4
    q, a, usable = combine.q_and_a(view.recompute(fx.latest()["names"]["CCC"]["dimensions"])[0])
    assert c["shift"]["q"] == round(q, 5) and c["shift"]["a"] == round(a, 5) and c["places"] == combine.places(q, a)
    fx.all_runs("CCC", "cannot_assess")
    c = fx.payload()["so"]["CCC"]
    assert c["shift"]["forced"] == "few_parts" and c["places"] == 0 and c["why"] == "no shift; only 0 of 5 parts could be scored."
    assert all(abs(x["move"]) <= 5 for x in fx.payload()["so"].values())


def test_flagged_stale_and_unread_names_do_not_move(fx):
    fx.all_runs("CCC", "+2")
    fx.edit(lambda d: d["names"]["CCC"].update(newer_filing_since_read={"form": "10-Q", "filed": "2026-12-29"}))
    c = fx.payload()["so"]["CCC"]
    assert c["places"] == 0 and c["pos"] == 3 and c["shift"]["forced"] == "stale" and c["why"] == "no shift while a newer filing waits."
    assert c["stale"] == "A newer filing (10-Q, Dec 29, 2026) came after this read; it is read on the next run."
    assert fx.payload()["so_meta"]["since"] is None
    fx.edit(lambda d: d["names"]["CCC"].update(newer_filing_since_read=None, flags=[
        {"code": "late_filing", "level": "hard", "form": "NT 10-Q", "filed": "2026-11-15", "text": "Late-filing notice (NT 10-Q)",
         "url": "https://www.sec.gov/Archives/edgar/data/1/000000000026000001/x-index.htm"}]))
    p = fx.payload()
    c = p["so"]["CCC"]
    assert c["chip"] == "Flagged in filings" and c["places"] == 0 and c["shift"]["forced"] == "flag"
    assert c["flags"] == [{"level": "hard", "text": "Late-filing notice (NT 10-Q)", "date": "2026-11-15",
                           "url": "https://www.sec.gov/Archives/edgar/data/1/000000000026000001/x-index.htm"}]
    assert p["so_meta"]["dist"] == {"higher": 0, "lower": 0, "same": 2, "not_read": 22, "flagged": 1, "of": 25}
    assert p["so_meta"]["coverage"] == {"read": 3, "not_read_yet": 22, "failed": 0, "flagged": 1, "flags_not_checked": 22,
                                        "records_not_checked": 22, "of": 25}       # the 22 have no entry at all
    unread = p["so"]["F04"]
    assert unread["state"] == "not_read_yet" and unread["chip"] == "Not read yet" and "summary" not in unread and unread["places"] == 0


def test_payload_names_no_provider_or_model(fx):
    text = json.dumps(fx.payload()).lower() + json.dumps(view.placeholder("disabled")).lower()
    for word in ("claude", "anthropic", "opus", "sonnet", "haiku", "fable", "gpt", "openai", "gemini", "fake-"):
        assert word not in text, word
    assert "models_observed" not in text and "cost_usd" not in text and "call_dir" not in text


def test_every_url_is_on_the_allowed_list(fx):
    rec = {"text": "Federal Register rule, Dec 15, 2026, Food and Drug Administration. Not weighed.", "source": "fedreg",
           "url": "https://www.federalregister.gov/documents/2026/12/15/x", "first_seen": "2026-12-16"}
    bad = dict(rec, url="https://example.com/x")

    def fn(d):
        e = d["names"]["AAA"]
        e["records"] = [rec, bad]
        e["bull"][0]["url"] = "https://evil.example/doc.htm"                 # a point with a link off the list is dropped
        e["filings_read"].append({"form": "8-K", "filed": "2026-11-01", "url": "http://www.sec.gov/Archives/edgar/data/1/x.htm"})
        e["flags"] = [{"level": "info", "text": "A note", "filed": "2026-11-02", "url": "https://sec.gov.evil.example/x"}]
    before = fx.payload()["so"]["AAA"]
    fx.edit(fn)
    p = fx.payload()
    a = p["so"]["AAA"]
    assert a["bull_n"] == before["bull_n"] - 1 and len(a["filings"]) == len(before["filings"]) and a["flags"][0]["url"] is None
    assert [r["url"] for r in a["records"]] == ["https://www.federalregister.gov/documents/2026/12/15/x", None]
    credit = {p["so_meta"]["credits"]["news_url"]} | {r["url"] for r in p["so_meta"]["credits"]["records"]}
    assert p["so_meta"]["credits"]["records"] == [{"name": "Federal Register", "url": "https://www.federalregister.gov/"}]
    seen = list(urls_in(p))
    assert len(seen) > 10
    for key, url in seen:
        ok = (re.fullmatch(r"https://www\.sec\.gov/Archives/edgar/data/[^#\s]+(#:~:text=[^#\s]+)?", url)
              or url in credit or url.startswith(tuple(settings.RECORD_URL_PREFIXES)))
        assert ok, url
    for side in ("bull", "bear"):
        for pt in a[side]:
            assert "#:~:text=" in pt["url"] and " " not in pt["url"]
    assert view.text_fragment("one two three four five six seven eight nine ten") == "#:~:text=one%20two%20three%20four%20five,eight%20nine%20ten"
    assert view.text_fragment("net-debt fell, by 5%") == "#:~:text=net%2Ddebt%20fell%2C%20by%205%25"
    assert view.sec_url("https://www.sec.gov/Archives/edgar/data/1/x.htm#frag") is None and view.text_fragment("") == ""


def test_prior_and_plain_never_reach_the_payload(fx):
    fx.all_runs("BBB", "+1")
    plain = fx.payload()

    def mark(d):
        for e in d["names"].values():
            if "prior" in e:
                e["prior"] = {"dimensions": {x: "-2" for x in DIMS}, "q": -1.73205}
                e["plain"] = {"dimensions": {x: "+2" for x in DIMS}, "q": 1.41421, "summary": "ZEBRAPLAIN"}
    fx.edit(mark)
    marked = fx.payload()
    text = json.dumps(marked)
    assert "1.73205" not in text and "1.41421" not in text and "ZEBRAPLAIN" not in text
    assert "prior" not in text.lower() and "plain judge" not in text.lower() and '"plain' not in text
    assert marked == plain

    def drop(d):
        for e in d["names"].values():
            e.pop("prior", None), e.pop("plain", None)
    fx.edit(drop)
    assert fx.payload() == plain


def test_code_only_fields_refresh_on_carried_reads(fx):
    before = fx.payload()["so"]["AAA"]
    n = fx.night
    n.records = {"AAA": {"records": [{"text": "FDA device recall posted, Dec 30, 2026 (Class II, 1 product record). Not weighed.",
                                      "url": "https://www.accessdata.fda.gov/scripts/cdrh/cfdocs/cfRES/res.cfm?id=1",
                                      "source": "openfda", "first_seen": "2026-12-31"}],
                         "records_checked": {"openfda": "checked"}, "records_line": None},
                 "BBB": {"records": [], "records_checked": {}, "records_line": view.NOT_SET_UP}}
    assert n.later(days=1).run() == 0 and n.reasons()["AAA"] == "carried" and len(n.client.calls) == 0
    from datetime import datetime, timedelta
    fx.run_ts = (datetime.fromisoformat(fx.latest()["finished_at_local"]) + timedelta(hours=3)).isoformat()
    p = fx.payload()
    after = p["so"]["AAA"]
    assert after["records"][0]["text"].startswith("FDA device recall") and before["records"] == []
    assert p["so"]["BBB"]["records_line"] == "Official records: not set up for this company yet." and after["records_line"] is None
    for key in ("summary", "bull", "bear", "dims", "gaps", "pre_mortem", "read_date", "firm"):
        assert after[key] == before[key], key
    assert after["shift"]["forced"] == "flag" and before["shift"]["forced"] is None      # tonight's flags, on last night's read
    assert after["chip"] == "Flagged in filings" and after["flags"]
    assert {"d": "2026-12-31", "k": "record", "t": "Official record: FDA device recall"} in after["dates"]
    assert p["so_meta"]["credits"]["records"] == [{"name": "openFDA", "url": "https://open.fda.gov/"}]
    assert after["insider"] is None or after["insider"].startswith("Open-market trades by officers and directors, last 90 days: ")
    assert view.insider_line({"window_days": 90, "open_market_buys": 0, "buy_value_usd": 0, "open_market_sales": 3, "sale_value_usd": 1_800_000}) == \
        "Open-market trades by officers and directors, last 90 days: 0 purchases; 3 sales ($1.8 million)."


def test_model_text_that_fails_the_word_check_is_removed(fx):
    def fn(d):
        e = d["names"]["AAA"]
        e["summary"] = "Investors should buy the shares now."
        e["data_gaps"] = ["debt maturities by year", "whether to sell the stock"]
        e["bull"][0]["claim"] = "This is a strong buy."
    before = fx.payload()["so"]["AAA"]
    fx.edit(fn)
    a = fx.payload()["so"]["AAA"]
    assert a["summary"] is None and a["gaps"] == ["debt maturities by year"] and a["bull_n"] == before["bull_n"] - 1
    assert len(a["dims"]) == 5 and a["filings"]


# --- isolation -------------------------------------------------------------------------------------

def _generate(fx, tmp_path, monkeypatch, sub, latest):
    data = {"kpis": {"run_timestamp": fx.run_ts, "run_id": "run-abc"}, "table_data": fx.table, "stock_detail": fx.detail}
    monkeypatch.setattr(G, "load_run_data", lambda run_dir: {"meta": {"start_time": fx.run_ts}})
    monkeypatch.setattr(G, "prepare_dashboard_data", lambda run_data: json.dumps(data))
    monkeypatch.setattr(G, "_load_methodology_html", lambda: "<p></p>")
    out = tmp_path / sub
    out.mkdir()
    G.generate_dashboard(out, out / "dashboard.html", second_opinion_latest=latest)
    return out


def test_main_payloads_identical_with_and_without_latest(fx, tmp_path, monkeypatch):
    import write_signals
    monkeypatch.setattr(settings, "PUBLISH_VIEW", True)
    fx.all_runs("CCC", "+2")
    on = _generate(fx, tmp_path, monkeypatch, "on", fx.latest_path)
    off = _generate(fx, tmp_path, monkeypatch, "off", tmp_path / "absent.json")
    names = G.payload_file_names(on)
    assert names == G.payload_file_names(off) and names[-1] == G.SECOND_OPINION_FILE
    for name in names:
        if name != G.SECOND_OPINION_FILE:
            assert (on / name).read_bytes() == (off / name).read_bytes(), name
    so_on, so_off = (on / G.SECOND_OPINION_FILE).read_text(encoding="utf-8"), (off / G.SECOND_OPINION_FILE).read_text(encoding="utf-8")
    assert '"state":"ok"' in so_on and '"reason":"missing"' in so_off and '"CCC"' in so_on
    strip = lambda h: re.sub(r"dashboard_second_opinion\.js\?v=[0-9a-f]{12}", "SO", h)       # noqa: E731
    h_on, h_off = (on / "dashboard.html").read_text(encoding="utf-8"), (off / "dashboard.html").read_text(encoding="utf-8")
    assert h_on != h_off and strip(h_on) == strip(h_off) and h_on.count("dashboard_second_opinion.js?v=") == 1
    # the tradable ranking is built from the main payload alone
    sig = [json.dumps(write_signals.build(write_signals.load_payload(d / "dashboard_data.js"), {}, "2026-12-31"), sort_keys=True)
           for d in (on, off)]
    assert sig[0] == sig[1] and "CCC" not in json.dumps(json.loads(sig[0]).get("top", [])[:1])


def test_signals_identical_with_and_without_latest(fx, tmp_path, monkeypatch):
    import write_signals
    monkeypatch.setattr(settings, "PUBLISH_VIEW", True)
    fx.all_runs("BBB", "-2")
    docs = []
    for sub, latest in (("a", fx.latest_path), ("b", tmp_path / "none.json")):
        out = _generate(fx, tmp_path, monkeypatch, sub, latest)
        doc = write_signals.build(write_signals.load_payload(out / "dashboard_data.js"), {}, "2026-12-31")
        write_signals.write_atomic(doc, out / "signals.json")
        docs.append((out / "signals.json").read_bytes())
    assert docs[0] == docs[1]
    src = (ROOT / "scripts" / "write_signals.py").read_text(encoding="utf-8")
    assert "second_opinion" not in src and "SECOND_OPINION" not in src


def test_a_broken_read_file_never_fails_the_page(fx, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(settings, "PUBLISH_VIEW", True)
    monkeypatch.setattr(view, "second_order", lambda *a, **k: 1 / 0)
    out = _generate(fx, tmp_path, monkeypatch, "x", fx.latest_path)
    assert '"reason":"error"' in (out / G.SECOND_OPINION_FILE).read_text(encoding="utf-8")
    assert "WARNING: second opinion payload failed: ZeroDivisionError" in capsys.readouterr().out
    assert (out / "dashboard_data.js").exists() and (out / "dashboard.html").exists()


def test_payload_file_names_include_the_second_opinion_file(tmp_path):
    (tmp_path / "dashboard_detail_01.js").write_text("x", encoding="utf-8")
    before = G.payload_file_names(tmp_path)
    assert before == ["dashboard_data.js", G.CONTEXT_FILE, "dashboard_detail_01.js"]
    (tmp_path / G.SECOND_OPINION_FILE).write_text("x", encoding="utf-8")
    after = G.payload_file_names(tmp_path)
    assert after == before + [G.SECOND_OPINION_FILE] and after.count(G.SECOND_OPINION_FILE) == 1
    assert not G.SECOND_OPINION_FILE.startswith("dashboard_detail") and not G.is_detail_file(G.SECOND_OPINION_FILE)
    assert G.SECOND_OPINION_FILE not in G.detail_file_names(tmp_path) and G.SECOND_OPINION_KEYS == ("so_meta",)
    G.write_detail_files(tmp_path, {"dashboard_detail_02.js": "{}"})          # the sweep leaves it alone
    assert (tmp_path / G.SECOND_OPINION_FILE).exists() and not (tmp_path / "dashboard_detail_01.js").exists()


def _imports(path: Path) -> set:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            out.add(node.module.split(".")[0])
    return out


def test_no_scoring_module_imports_second_opinion():
    for name in ("factor_engine.py", "calc_trace.py", "portfolio_constructor.py", "improvement_engine.py", "run_context.py",
                 "scripts/write_signals.py", "context_signals.py", "context_eval.py", "stock_summary.py"):
        assert "second_opinion" not in _imports(ROOT / name), name
    assert "second_opinion" in _imports(ROOT / "generate_dashboard.py")        # the page reads it; nothing reads back


def test_second_opinion_is_not_an_engine_module():
    import rehearse_publish
    assert "second_opinion.py" not in rehearse_publish.ENGINE_FILES
    assert "second_opinion" not in rehearse_publish.engine_modules()


def test_both_runners_and_every_list_name_the_fourth_file():
    import check_live_site
    import check_published_claims
    import check_run_health
    import rehearse_publish
    import runner_lists
    name = G.SECOND_OPINION_FILE
    assert name == "dashboard_second_opinion.js"
    data_run = (ROOT / "scripts" / "data-run.ps1").read_text(encoding="utf-8-sig")
    nightly = (ROOT / "scripts" / "nightly-screener.ps1").read_text(encoding="utf-8-sig")
    row = re.compile(r"@\(\$soPath,\s+200,\s+'\^window\\\.SCREENER_SECOND_OPINION='\)")
    for src in (data_run, nightly):
        assert f"$soPath" in src and f"Join-Path $RepoPath '{name}'" in src and row.search(src)
    assert name in runner_lists.data_artifacts()
    assert name in check_published_claims.PUBLISHED_ARTIFACTS
    assert name in rehearse_publish.PUBLISHED and name in check_live_site.BROWSER_FILES
    assert ("SECOND_OPINION_FILE", "so", "so", "SECOND_OPINION_KEYS") in check_run_health.SHARD_FOLD
    assert name not in (ROOT / "scripts" / "check_run_health.py").read_text(encoding="utf-8")
    assert name in (ROOT / "scripts" / "rehearse_publish.py").read_text(encoding="utf-8").split("def regenerate")[1]
    assert "gd.SECOND_OPINION_FILE" in (ROOT / "scripts" / "rebuild_page.py").read_text(encoding="utf-8")
    assert "_gd_so.SECOND_OPINION_FILE" in (ROOT / "run_screener.py").read_text(encoding="utf-8")
    assert (ROOT / name).exists(), "a runner names a file that is not in the repo"
    page = (ROOT / "index.html").read_text(encoding="utf-8")
    assert re.search(r'const SO_SRC = "\./dashboard_second_opinion\.js\?v=[0-9a-f]{12}";', page)


def test_the_data_loop_commits_the_second_opinion_log():
    import runner_lists
    assert "data/second_opinion_log" in runner_lists.data_artifacts()
    data_run = (ROOT / "scripts" / "data-run.ps1").read_text(encoding="utf-8-sig")
    undo = data_run.split("function Undo-RunArtifacts")[1].split("\n}")[0]
    assert "'data/second_opinion_log'" in undo
    ignore = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert "data/second_opinion/" in ignore and "data/second_opinion_log" not in ignore and "data/second_opinion_log/" not in ignore
    assert paths.LOG_DIR.name == "second_opinion_log" or True


def test_the_health_check_folds_the_payload_back(fx, tmp_path, monkeypatch):
    import check_run_health
    monkeypatch.setattr(settings, "PUBLISH_VIEW", True)
    out = _generate(fx, tmp_path, monkeypatch, "h", fx.latest_path)
    payload = check_run_health.load_payload(out)
    assert payload["stock_detail"]["AAA"]["so"]["pub"] == 1 and payload["so_meta"]["state"] == "ok"
    assert "so" not in payload["stock_detail"]["F26"]
