"""Official records (BUILD-SPEC.md 10.5): stage A2, on a fake HTTP client and a fixed clock.

Fixtures: ``cms_*``, ``openfda_*`` and ``fr_*`` are cut from the agencies' own responses of
2026-12-30 (contact fields removed); ``cpsc_delta.json`` is written by hand from the records the
research describes, because that source is off and was never called.
"""

import hashlib
import json
from pathlib import Path

import pytest

from second_opinion import edgar, flags, nightly, paths, settings, words
from second_opinion.events import catastrophe, cms_coverage, cpsc, fedreg, lines, openfda, sec_8k_scan, store
from second_opinion.events import run as events_run
from second_opinion.events.http import Failed, Http
from tests import so_night, so_read
from tests.so_fakes import Clock, FakeHttp

FIX = Path(__file__).parent / "fixtures" / "second_opinion" / "events"
ROOT = Path(__file__).resolve().parents[1]
NOW = "2026-12-04T03:10:00Z"
DAY = "2026-12-03"
ON = {"cms_coverage": True, "fedreg": True, "openfda": True, "sec_8k_scan": True, "cpsc": False, "catastrophe": False}
DXCM = {"cik": 1093557, "names": ["DexCom", "Dexcom, Inc."], "fda_firms": ["Dexcom, Inc."], "cpsc_entities": [],
        "coverage_terms": ["glucose monitor", "continuous glucose"], "sector_lines": [],
        "fr": [{"agencies": ["centers-for-medicare-medicaid-services", "food-and-drug-administration"],
                "terms": ["continuous glucose"], "types": ["RULE", "PRORULE"]}]}
MAS = {"cik": 62996, "names": ["Masco Corporation"], "fda_firms": [], "cpsc_entities": ["Masco", "Delta Faucet"],
       "coverage_terms": [], "fr": [], "sector_lines": []}
BBY = dict(MAS, cik=764478, names=["Best Buy"], cpsc_entities=["Best Buy Purchasing"])


def fix(name):
    return (FIX / name).read_text(encoding="utf-8")


def pages(as_of=DAY, cms="cms_proposed_with_glucose.json", **over):
    recall, enf = openfda.urls_for("Dexcom, Inc.")
    out = {cms_coverage.REPORT: fix(cms), recall: fix("openfda_recall.json"), enf: fix("openfda_enforcement.json"),
           fedreg.url_for(DXCM["fr"][0], "continuous glucose", as_of): fix("fr_continuous_glucose.json")}
    out.update(over)
    return out


def a2(tmp_path, http_pages, *, as_of=DAY, now=NOW, entities=None, tickers=("DXCM",), sources=ON, **kw):
    clock = Clock()
    fake = http_pages if isinstance(http_pages, FakeHttp) else FakeHttp(http_pages)
    http = Http(fake, clock=clock.now, sleep=clock.sleep)
    got = events_run.run(list(tickers), as_of=as_of, now_utc=now, http=http, entities=entities or {"DXCM": DXCM},
                         sources=sources, folder=tmp_path / "events", clock=clock.now, read_text=lambda acc: None,
                         flags_by_ticker=kw.pop("flags_by_ticker", {t: [] for t in tickers}), **kw)
    got["fake"], got["clock"] = fake, clock
    return got


def texts(got, ticker="DXCM"):
    return [r["text"] for r in got["by_ticker"][ticker]["records"]]


def test_events_cms_dexcom_replay(tmp_path):
    # tracking had begun: the night before, the report did not list the proposal
    before = a2(tmp_path, pages("2026-12-02", cms="cms_proposed_without_glucose.json"), as_of="2026-12-02",
                now="2026-12-03T03:10:00Z", sources=dict(ON, openfda=False, fedreg=False))
    assert texts(before) == [] and before["by_ticker"]["DXCM"]["records_checked"]["cms_coverage"] == "checked"
    got = a2(tmp_path, pages(), sources=dict(ON, openfda=False, fedreg=False))
    assert texts(got) == ['Medicare coverage proposal posted, Dec 3, 2026: "Glucose Monitors" (DL33822); comments close '
                          'Jan 16, 2027. Names no company; listed here for its product category. '
                          'Not in the filings read; not weighed.']
    rec = got["by_ticker"]["DXCM"]["records"][0]
    assert rec["url"] == "https://www.cms.gov/medicare-coverage-database/view/lcd.aspx?lcdid=40282&ver=13"
    assert rec["source"] == "cms_coverage" and rec["first_seen"] == "2026-12-03"
    row = store.Store(tmp_path / "events").for_ticker("DXCM")[0]
    assert row["event_key"] == "cms_lcd:DL33822:v13" and row["match"] == {"field": "title", "term": "glucose monitor", "type": "topic"}
    assert row["agency_dates"] == {"updated_on": "2026-11-24", "comment_end": "2027-01-16"}      # the agency's date is earlier
    assert row["first_seen_utc"] == NOW and row["backfill"] is False and len(row["raw_sha256"]) == 64
    # a company with no coverage terms gets nothing from a proposal that names no company
    other = a2(tmp_path / "o", pages(), entities={"MAS": MAS}, tickers=("MAS",), sources=dict(ON, openfda=False, fedreg=False))
    assert texts(other, "MAS") == [] and other["fake"].calls == []


def test_events_cms_uses_reports_only(tmp_path):
    got = a2(tmp_path, pages())
    assert got["fake"].calls and all("/v1/reports/" in u for u in got["fake"].calls if "coverage.cms.gov" in u)
    assert not [u for u in got["fake"].calls if "/v1/data/" in u or "license-agreement" in u]
    http = Http(FakeHttp({}))
    for url in ("https://api.coverage.cms.gov/v1/data/lcd/?lcdid=40282", "https://api.coverage.cms.gov/v1/metadata/license-agreement/"):
        with pytest.raises(ValueError):
            http.get_json(url)
    assert http.http.calls == []
    source = "".join(p.read_text(encoding="utf-8") for p in (ROOT / "second_opinion" / "events").glob("*.py") if p.name != "http.py")
    assert "/v1/data/" not in source and "license-agreement" not in source


def test_events_openfda_groups_res_event():
    recall, enf = json.loads(fix("openfda_recall.json"))["results"], json.loads(fix("openfda_enforcement.json"))["results"]
    assert len([r for r in recall if r["res_event_number"] == "98639"]) == 3
    got = openfda.events(recall, enf, ["Dexcom, Inc."], "2026-12-30")
    assert [e["event_key"] for e in got] == ["fda_recall:98968", "fda_recall:98639"]      # 97607 is over a year old
    ev = got[1]
    assert ev["product_records"] == 3 and ev["classes"] == ["II"] and ev["source_id"] == "98639"
    assert ev["ids"] == ["98639", "Z-2163-2026", "Z-2164-2026", "Z-2165-2026"]
    assert ev["agency_dates"] == {"recall_initiated": "2026-04-14", "posted": "2026-05-11", "report_date": "2026-05-20"}
    assert openfda.events(recall, [], ["Dexcom, Inc."], "2026-12-30")[1]["classes"] == []                 # no report yet
    assert openfda.events([], enf, ["Dexcom, Inc."], "2026-12-30")[0]["agency_dates"]["posted"] is None    # only the report
    assert openfda.events(recall, enf, ["Dexcom"], "2026-12-30") == []                                    # exact firm names only
    row = dict(got[0], backfill=False, first_seen_date="2026-06-24")
    assert lines.text_for(row, "no") == ("FDA device recall posted, Jun 24, 2026 (Class II, 1 product record). "
                                         "Not in the filings read; not weighed.")
    assert lines.text_for(dict(got[1], backfill=True), "not_checked") == (
        "FDA device recall posted, May 11, 2026 (Class II, 3 product records). Not weighed. On record before tracking began.")
    assert lines.allowed_url(got[0]["url"]) == "https://www.accessdata.fda.gov/scripts/cdrh/cfdocs/cfRES/res.cfm?id=220303"
    assert "sold" not in lines.text_for(row, "no") and "stolen" not in json.dumps({k: v for k, v in got[0].items()})


def test_events_cpsc_company_fields_only(tmp_path):
    records = json.loads(fix("cpsc_delta.json"))
    mas = cpsc.events(records, MAS["cpsc_entities"])
    assert [(e["source_id"], e["role"], e["shown"]) for e in mas] == [("25-301", "manufacturer", True)]  # not Delta Max, not Delta Cycle
    assert mas[0]["match"] == {"field": "importer", "term": "Delta Faucet", "type": "company"} or \
        mas[0]["match"] == {"field": "manufacturer", "term": "Masco", "type": "company"}
    bby = cpsc.events(records, BBY["cpsc_entities"])
    assert [(e["source_id"], e["role"], e["shown"]) for e in bby] == [("26-102", "importer", True), ("26-140", "retailer_only", False)]
    assert cpsc.events(records, ["Best Buy"])[0]["source_id"] == "26-044" and cpsc.events(records, ["Best Buy"])[0]["shown"] is False
    # through the stage: the retailer-only record is stored and never shown
    urls = {cpsc.url_for(format="json", RecallDateStart="2025-12-30", **{p: "Best Buy Purchasing"}): fix("cpsc_delta.json")
            for p in ("Importer", "Manufacturer", "Distributor")}
    first = a2(tmp_path, urls, as_of="2026-12-30", entities={"BBY": BBY}, tickers=("BBY",), sources=dict(ON, cpsc=True))
    assert texts(first, "BBY") == []                                                       # all of it is backfill, over 90 days old
    stored = store.Store(tmp_path / "events").for_ticker("BBY")
    assert {(r["source_id"], r["shown"]) for r in stored} == {("26-102", True), ("26-140", False)}
    shown = lines.select([dict(r, backfill=False, first_seen_date="2026-12-29") for r in stored], "2026-12-30")[0]
    assert [r["text"] for r in shown] == ["Consumer product recall, Jul 9, 2026: Best Buy Purchasing listed as importer. "
                                          "Not in the filings read; not weighed."]
    assert shown[0]["url"].startswith("https://www.cpsc.gov/Recalls/")
    off = a2(tmp_path / "off", urls, as_of="2026-12-30", entities={"BBY": BBY}, tickers=("BBY",))
    assert off["fake"].calls == [] and "cpsc" not in off["by_ticker"]["BBY"]["records_checked"]       # off by default
    assert settings.EVENT_SOURCES["cpsc"] is False and settings.EVENT_SOURCES["catastrophe"] is False


def test_events_cpsc_param_guard():
    assert cpsc.url_for(format="json", Importer="Best Buy Purchasing").endswith("?format=json&Importer=Best%20Buy%20Purchasing")
    fake = FakeHttp({})
    for bad in ("RecallFirm", "DateEnd", "Manufacturers", "importer"):
        with pytest.raises(ValueError, match="not a CPSC Recall parameter"):
            Http(fake).get_json(cpsc.url_for(format="json", **{bad: "Masco"}))
    assert fake.calls == [] and len(cpsc.PARAMS) >= 23


def test_events_fr_filters():
    rule = DXCM["fr"][0]
    rows = json.loads(fix("fr_continuous_glucose.json"))["results"]
    got = fedreg.events(rows, rule, "continuous glucose", DXCM["names"])
    assert len(rows) == 3 and [e["source_id"] for e in got] == ["2026-25662"]       # the other two name the term only deep in the text
    assert got[0]["agency"] == "Food and Drug Administration" and got[0]["kind"] == "rule"
    assert got[0]["match"] == {"field": "title", "term": "continuous glucose", "type": "topic"}
    in_abstract = dict(rows[1], abstract="Payment for continuous glucose monitors under the benefit.")
    assert fedreg.events([in_abstract], rule, "continuous glucose")[0]["match"]["field"] == "abstract"
    text = lines.text_for(dict(got[0], backfill=False, first_seen_date="2026-12-17"), "no")
    assert text.startswith('Federal Register rule, Dec 17, 2026, Food and Drug Administration: "Medical Devices; Clinical Chemistry')
    assert text.endswith('..." . Not in the filings read; not weighed.'.replace('" .', '".')) and len(text) < 230
    assert fedreg.events(rows, dict(rule, agencies=["federal-trade-commission"]), "continuous glucose") == []      # agency filter
    assert fedreg.events(rows, dict(rule, types=["PRORULE"]), "continuous glucose") == []                         # type filter
    # an FTC premerger notice that names the company: a NOTICE, and the rule allows only rules
    notice = {"title": "Granting of Requests for Early Termination of the Waiting Period Under the Premerger Notification Rules",
              "abstract": "Early termination was granted for the transaction of Expedia Group, Inc.",
              "type": "Notice", "document_number": "2026-20011", "publication_date": "2026-10-01",
              "html_url": "https://www.federalregister.gov/documents/2026/10/01/2026-20011/granting-of-requests",
              "agencies": [{"name": "Federal Trade Commission", "slug": "federal-trade-commission"}]}
    ftc = {"agencies": ["federal-trade-commission"], "terms": ["Expedia"], "types": ["RULE", "PRORULE"]}
    assert fedreg.events([notice], ftc, "Expedia", ["Expedia"]) == []
    allowed = fedreg.events([notice], dict(ftc, types=["NOTICE"]), "Expedia", ["Expedia"])
    assert allowed[0]["kind"] == "notice" and allowed[0]["match"]["type"] == "company"
    url = fedreg.url_for(rule, "continuous glucose", "2026-12-30")
    assert "conditions[term]=%22continuous%20glucose%22" in url and "conditions[type][]=RULE&conditions[type][]=PRORULE" in url
    assert "conditions[agencies][]=food-and-drug-administration" in url and "conditions[publication_date][gte]=2025-12-30" in url


def test_events_8k_scan():
    yes = "On March 4, 2025, the Company received a warning letter from the U.S. Food and Drug Administration following inspections."
    no = "The Company has received no warning letter and no Form 483 observations following the inspection."
    filing = {"accession": "0001093557-25-000047", "form": "8-K", "filed": "2026-11-20", "items": ["7.01", "8.01"]}

    def scan(text):
        fl = [flags._flag("regulator_event", "info", filing, f"Company 8-K reports {p}", detail={"class": p},
                          url="https://www.sec.gov/Archives/edgar/data/1093557/000109355725000047/0001093557-25-000047-index.htm")
              for p in flags.regulator_scan(text)]
        return sec_8k_scan.events(fl, [filing], lambda acc: text)

    got = scan(yes)
    assert len(got) == 1 and got[0]["keyword_class"] == "an FDA warning letter or inspection finding" and got[0]["items"] == ["7.01", "8.01"]
    shown, _ = lines.select([dict(got[0], tickers=["DXCM"], backfill=True, first_seen_date=None)], "2026-12-03")
    assert [r["text"] for r in shown] == ["Current report (8-K Item 7.01 and 8.01), Nov 20, 2026, mentions: "
                                          "an FDA warning letter or inspection finding."]
    assert shown[0]["url"].startswith("https://www.sec.gov/Archives/edgar/data/")
    assert scan(no) == []
    # a risk list is not an event; a named incident is
    assert scan("Risks include the impact of cybersecurity incidents or other disruptions to our systems.") == []
    assert [e["keyword_class"] for e in scan("The Company activated its cybersecurity incident response process.")] == ["a cybersecurity incident"]
    assert sec_8k_scan.events([{"code": "officer_change", "accession": "x"}]) == []
    assert sec_8k_scan.ids_in("recall Z-2574-2026 under LCD DL33822, see 2026-25662") == ["2026-25662", "DL33822", "Z-2574-2026"]


def test_events_dating(tmp_path):
    first = a2(tmp_path, pages(cms="cms_proposed_without_glucose.json"), sources=dict(ON, openfda=False, fedreg=False),
               as_of="2026-12-02", now="2026-12-03T03:00:00Z")
    assert first["log"]["new"] == 0
    a2(tmp_path, pages(), sources=dict(ON, openfda=False, fedreg=False))
    # the same row a week later, and again under a new version with the same note: its date never moves
    later = json.loads(fix("cms_proposed_with_glucose.json"))
    later["data"][0] = dict(later["data"][0], document_version=14, updated_on="12/09/2026")
    again = a2(tmp_path, pages("2026-12-10", **{cms_coverage.REPORT: json.dumps(later)}), as_of="2026-12-10",
               now="2026-12-11T03:00:00Z", sources=dict(ON, openfda=False, fedreg=False))
    rows = store.Store(tmp_path / "events").for_ticker("DXCM")
    assert len(rows) == 1 and rows[0]["first_seen_utc"] == NOW and rows[0]["first_seen_date"] == DAY and again["log"]["new"] == 0
    assert "posted, Dec 3, 2026" in texts(again)[0]
    # a changed note is a new event
    later["data"][0]["note"] = "(Comments End 02/15/2027)"
    moved = a2(tmp_path, {cms_coverage.REPORT: json.dumps(later)}, as_of="2026-12-20", now="2026-12-21T03:00:00Z",
               sources=dict(ON, openfda=False, fedreg=False))
    assert moved["log"]["new"] == 1 and "comments close Feb 15, 2027" in texts(moved)[0] and len(texts(moved)) == 2
    # the first sight of a source for a ticker is backfill: labelled, undated, never point-in-time
    fresh = a2(tmp_path / "fresh", pages(), sources=dict(ON, openfda=False, fedreg=False))
    row = store.Store(tmp_path / "fresh" / "events").for_ticker("DXCM")[0]
    assert row["backfill"] is True and row["first_seen_utc"] is None and row["first_seen_date"] is None
    assert texts(fresh) == ['Medicare coverage proposal on record before tracking began: "Glucose Monitors" (DL33822); comments '
                            'close Jan 16, 2027. Names no company; listed here for its product category. '
                            'Not in the filings read; not weighed.']
    assert fresh["by_ticker"]["DXCM"]["records"][0]["first_seen"] is None
    assert store.point_in_time([row]) == [] and len(store.point_in_time(rows)) == 1
    # changing a ticker's terms starts its backfill again, so an old record is not dated today
    wider = dict(DXCM, coverage_terms=["glucose monitor", "vitamin D assay"])
    a2(tmp_path, pages("2026-12-21"), as_of="2026-12-21", now="2026-12-22T03:00:00Z", entities={"DXCM": wider},
       sources=dict(ON, openfda=False, fedreg=False))
    added = [r for r in store.Store(tmp_path / "events").for_ticker("DXCM") if r["source_id"] == "DL40481"]
    assert len(added) == 1 and added[0]["backfill"] is True
    lines_file = (tmp_path / "events" / "events.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines_file) == 3 and all(json.loads(x)["tickers"] == ["DXCM"] for x in lines_file)       # append-only


def _row(source, key, day, ids, **kw):
    base = {"event_key": key, "source": source, "tickers": ["DXCM"], "source_id": ids[0] if ids else "", "ids": ids, "title": "",
            "backfill": False, "first_seen_date": day, "record_date": day, "url": "", "match": {"term": ""}}
    base.update(kw)
    return base


def test_events_dedupe_cross_source(tmp_path):
    fda = _row("openfda", "fda_recall:98968", "2026-11-24", ["98968", "Z-2574-2026"], classes=["II"], product_records=1,
               agency_dates={"posted": "2026-11-24"})
    k8 = _row("sec_8k_scan", "sec_8k:A1:a product recall", "2026-11-28", ["A1", "Z-2574-2026"], keyword_class="a product recall",
              items=["8.01"], agency_dates={"filed": "2026-11-28"},
              url="https://www.sec.gov/Archives/edgar/data/1093557/000109355726000099/a1-index.htm")
    shown, merged = lines.select([fda, k8], "2026-12-03")
    assert merged == 1 and len(shown) == 1 and shown[0]["source"] == "openfda"
    assert shown[0]["text"].endswith("Not in the filings read; not weighed. Also in a current report (8-K), Nov 28, 2026.")
    assert shown[0]["also_url"] == k8["url"]
    # no shared number: two lines, however close the dates
    apart, merged = lines.select([fda, dict(k8, ids=["A1"])], "2026-12-03")
    assert merged == 0 and [r["source"] for r in apart] == ["sec_8k_scan", "openfda"]
    # a shared number eleven days apart: still two lines
    far, merged = lines.select([fda, dict(k8, first_seen_date="2026-12-06", agency_dates={"filed": "2026-12-06"})], "2026-12-08")
    assert merged == 0 and len(far) == 2
    # within a source, one key is one row whatever is fetched again
    st = store.Store(tmp_path / "events")
    assert st.add("openfda", "DXCM", "h", [fda, dict(fda)], NOW) == 1 and st.add("openfda", "DXCM", "h", [fda], NOW) == 0
    # at most three lines, newest first, nothing older than 90 days
    many = [_row("openfda", f"fda_recall:{i}", f"2026-11-{i:02d}", [str(i)], classes=["II"], product_records=1,
                 agency_dates={"posted": f"2026-11-{i:02d}"}) for i in (5, 9, 2, 20)]
    old = _row("openfda", "fda_recall:1", "2026-08-01", ["1"], classes=["I"], product_records=1, agency_dates={"posted": "2026-08-01"})
    top, _ = lines.select(many + [old], "2026-12-03")
    assert [r["text"].split("posted, ")[1][:12].rstrip(" (") for r in top] == ["Nov 20, 2026", "Nov 9, 2026", "Nov 5, 2026"]
    assert len(top) == settings.EVENTS_MAX_LINES


def test_events_words():
    cms = _row("cms_coverage", "cms_lcd:DL1:v1", "2026-12-01", ["DL1"], title="Sale of resold glucose sensors",
               agency_dates={"comment_end": "2027-01-16"})
    assert lines.text_for(cms, "no") == ("Medicare coverage proposal posted, Dec 1, 2026 (DL1); comments close Jan 16, 2027. "
                                         "Names no company; listed here for its product category. Not in the filings read; not weighed.")
    fr = _row("fedreg", "fr:2026-1", "2026-12-01", ["2026-1"], kind="proposed_rule", agency="Federal Trade Commission",
              title="Rule on the Sale of Resold Tickets; You Should Buy Now", agency_dates={"publication_date": "2026-12-01"})
    assert lines.text_for(fr, "yes") == ("Federal Register proposed rule, Dec 1, 2026, Federal Trade Commission. "
                                         "Also named in a later filing; not weighed.")
    kept = lines.text_for(dict(fr, title="Unfair or Deceptive Fees"), "not_checked")
    assert kept == 'Federal Register proposed rule, Dec 1, 2026, Federal Trade Commission: "Unfair or Deceptive Fees". Not weighed.'
    rows = [cms, fr, dict(fr, kind="rule"), dict(fr, kind="notice"),
            _row("openfda", "fda_recall:1", "2026-12-01", ["1"], classes=["I", "II"], product_records=2, agency_dates={"posted": "2026-12-01"}),
            _row("openfda", "fda_recall:2", "2026-12-01", ["2"], classes=[], product_records=1, agency_dates={"report_date": "2026-12-01"}),
            _row("cpsc", "cpsc:1", "2026-12-01", ["1"], role="manufacturer", match={"term": "Stanley Black & Decker"},
                 agency_dates={"recall_date": "2026-12-01"}),
            _row("sec_8k_scan", "sec_8k:A:x", "2026-12-01", ["A"], keyword_class="a product recall", items=["7.01"],
                 agency_dates={"filed": "2026-12-01"}),
            _row("catastrophe", "catastrophe:2026-12-01", "2026-12-01", [], declarations=3, types=["Fire", "Flood", "Severe Storm"],
                 agency_dates={})]
    seen = set()
    for row in rows:
        for back in (False, True):
            for state in lines.IN_FILINGS:
                text = lines.text_for(dict(row, backfill=back), state)
                assert text and words.find_banned(text) == [] and "None" not in text, text
                assert not lines._TITLE_DROP.search(text), text
                seen.add(text)
    assert len(seen) > 30
    for fixed in list(lines.IN_FILINGS.values()) + [lines.NOT_SET_UP, lines.BEFORE, settings.OPENFEMA_CREDIT] + list(lines.SOURCE_NAMES.values()):
        assert words.find_banned(fixed) == [], fixed
    assert lines.text_for(rows[-1]) == "Federal disaster declarations, last 30 days: 3 (Fire, Flood, Severe Storm)."
    assert lines.text_for(dict(rows[-1], declarations=0, types=[])) == "Federal disaster declarations, last 30 days: 0."
    assert lines.title_for('A "quoted" title') is None and lines.title_for("  ") is None
    # a link outside the listed official sites is not shown; the line still is
    assert lines.allowed_url("https://example.com/x") is None and lines.allowed_url("https://www.federalregister.gov/documents/2026/x")


class Slow(FakeHttp):
    """A host that never answers."""

    def get(self, url):
        self.calls.append(url)
        raise TimeoutError("timed out")


@pytest.mark.parametrize("bad", [500, "timeout", "<html>Service temporarily unavailable</html>", "", "   ", '"a string"', 403])
def test_events_failure_paths(tmp_path, bad):
    fake = Slow({}) if bad == "timeout" else FakeHttp(pages(**{cms_coverage.REPORT: bad}))
    got = a2(tmp_path, fake, sources=dict(ON, openfda=bad == "timeout", fedreg=False))
    v = got["by_ticker"]["DXCM"]
    assert v["records_checked"]["cms_coverage"] == "not_checked" and v["records_checked"]["sec_8k_scan"] == "checked"
    assert v["records"] == [] and "cms_coverage" in got["log"]["not_checked"] and got["log"]["reasons"]["cms_coverage"]
    assert lines.coverage_clause(got["by_ticker"]) == "1 not checked for official records"
    assert got["fake"].calls.count(cms_coverage.REPORT) == 2 and got["clock"].sleeps[0] == 30       # one retry after 30 s
    assert got["log"]["refusals"] == (2 if bad == 403 else 0)
    # a failed source is not marked seen: when it answers, what it holds is still backfill, not "new today"
    ok = a2(tmp_path, pages(), sources=dict(ON, openfda=False, fedreg=False))
    assert "before tracking began" in texts(ok)[0] and lines.coverage_clause(ok["by_ticker"]) is None


def test_events_budget_and_stage_never_raise(tmp_path):
    clock = Clock()
    http = Http(FakeHttp(pages(**{cms_coverage.REPORT: 500})), clock=clock.now, sleep=clock.sleep, budget_s=20)
    with pytest.raises(Failed):                                     # no room for a 30 s retry inside the budget
        http.get_json(cms_coverage.REPORT)
    assert clock.sleeps == [] and http.http.calls == [cms_coverage.REPORT]
    clock.t += 30
    with pytest.raises(Failed, match="time_budget"):
        http.get_json("https://api.fda.gov/device/recall.json?x")
    # pacing: a second apart on one host, none between hosts
    clock = Clock()
    http = Http(FakeHttp({"https://a.example/1": "{}", "https://a.example/2": "{}", "https://b.example/1": "{}"}),
                clock=clock.now, sleep=clock.sleep)
    for u in ("https://a.example/1", "https://b.example/1", "https://a.example/2"):
        assert http.get_json(u) == {}
    assert clock.sleeps == [settings.EVENTS_HOST_GAP_S] and http.stats["a.example"]["requests"] == 2
    # whatever breaks inside the stage, the night gets an answer
    got = events_run.run(["DXCM"], as_of=DAY, now_utc=NOW, entities={"DXCM": None}, http=FakeHttp({}),
                         sources=ON, folder=tmp_path / "e")
    assert got["by_ticker"]["DXCM"]["records"] == [] and set(got["by_ticker"]["DXCM"]["records_checked"].values()) == {"not_checked"}
    got = events_run.run(["DXCM"], as_of=DAY, now_utc=NOW, entities=None, http=FakeHttp({}), sources=ON,
                         folder=Path("\0bad"))
    assert got["log"]["reasons"] and got["by_ticker"]["DXCM"]["records"] == []
    assert not paths.EVENTS_DIR.exists() or not list(paths.EVENTS_DIR.glob("events.jsonl"))


def test_events_in_filings():
    row = _row("openfda", "fda_recall:98968", "2026-11-24", ["98968", "Z-2574-2026"])
    old = {"accession": "A-OLD", "form": "10-Q", "filed": "2026-11-05"}
    new = {"accession": "A-NEW", "form": "8-K", "filed": "2026-12-01"}
    form4 = {"accession": "A-F4", "form": "4", "filed": "2026-12-02"}
    assert lines.in_filings(row, [old, form4], lambda a: "Z-2574-2026") == "no"            # nothing filed since
    assert lines.in_filings(row, [old, new], lambda a: "a recall, number z-2574-2026.") == "yes"
    assert lines.in_filings(row, [old, new], lambda a: "nothing relevant") == "no"
    assert lines.in_filings(row, [old, new], lambda a: None) == "not_checked"               # the text is not on this PC
    cms = _row("cms_coverage", "k", "2026-12-03", ["DL33822"], title="Glucose Monitors")
    assert lines.in_filings(cms, [dict(new, filed="2026-12-10")], lambda a: "the proposed LCD, Glucose Monitors, would") == "yes"


def test_event_entities_yaml(tmp_path):
    entities = events_run.load_entities()
    assert events_run.problems(entities, edgar.cik_for) == []
    top30 = ("APA HST EG BBY DXCM CF MPC SNDK EXPE MU ES PSX MAS VLO ED HAS EOG EXPD SWK ACGL DECK ALL ALLE EVRG HPQ "
             "NTAP HIG TRV ADBE IT").split()                          # the run of 2026-12-30; the file was written for it
    assert set(top30) <= set(entities)
    for t, e in entities.items():
        assert all(isinstance(e[k], list) for k in events_run.LISTS), t
        assert e["names"], t
    # a name with no entry gets the line, and nothing is asked on its behalf
    got = events_run.run(["DXCM", "ZZZZ"], as_of=DAY, now_utc=NOW, entities={"DXCM": DXCM}, http=FakeHttp({}),
                         sources={"sec_8k_scan": True}, folder=tmp_path / "events", flags_by_ticker={"DXCM": []})
    assert got["by_ticker"]["ZZZZ"] == {"records": [], "records_checked": {}, "records_line": lines.NOT_SET_UP}
    assert got["by_ticker"]["DXCM"]["records_line"] is None
    bad = {"ED": {"cik": 5, "names": ["Con"], "fda_firms": [], "cpsc_entities": [], "coverage_terms": ["ed"], "sector_lines": [],
                  "fr": [{"agencies": ["x"], "terms": ["abc"], "types": ["MEMO"]}]}}
    found = events_run.problems(bad, lambda t: 1047862)
    assert len(found) == 6 and any("ticker map" in p for p in found) and any("bare ticker" in p for p in found)
    assert store.matches("glucose monitor", "Glucose Monitors") and not store.matches("Delta", "EcoFlow DeltaMax")
    assert not store.matches("Masco", "Damasco Ltd.") and store.matches("HP Inc.", "HP Inc. of Palo Alto")


def test_events_catastrophe_line_is_off_and_sector_only(tmp_path):
    fema = {"DisasterDeclarationsSummaries": [{"disasterNumber": 4967, "incidentType": "Severe Storm"},
                                              {"disasterNumber": 4967, "incidentType": "Severe Storm"},
                                              {"disasterNumber": 4966, "incidentType": "Flood"}]}
    ev = catastrophe.summary(fema, {"activeStorms": []}, "2026-12-30")
    assert ev["declarations"] == 2 and ev["types"] == ["Flood", "Severe Storm"] and ev["active_storms"] == 0
    with pytest.raises(Failed):
        catastrophe.summary(fema, {"storms": []}, "2026-12-30")
    eg = dict(MAS, cik=1095073, names=["Everest Group"], cpsc_entities=[], sector_lines=["catastrophe"])
    urls = {catastrophe.fema_url("2026-12-30"): json.dumps(fema), settings.NHC_STORMS_URL: '{"activeStorms": []}'}
    on = a2(tmp_path, urls, as_of="2026-12-30", entities={"EG": eg, "MAS": MAS}, tickers=("EG", "MAS"),
            sources=dict(ON, catastrophe=True))
    assert texts(on, "EG") == ["Federal disaster declarations, last 30 days: 2 (Flood, Severe Storm)."] and texts(on, "MAS") == []
    off = a2(tmp_path / "off", urls, as_of="2026-12-30", entities={"EG": eg}, tickers=("EG",))
    assert off["fake"].calls == [] and texts(off, "EG") == []
    assert "not endorsed by FEMA" in settings.OPENFEMA_CREDIT


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def test_events_display_only(tmp_path, monkeypatch):
    published = [ROOT / n for n in ("dashboard_data.js", "dashboard_context.js", "index.html", "signals.json")]
    before = [_sha(p) for p in published]
    b = so_read.build(tmp_path, monkeypatch)
    record = {"text": 'Medicare coverage proposal posted, Dec 3, 2026: "Zebra Widgets" (DL99999). Not weighed.',
              "url": "https://www.cms.gov/medicare-coverage-database/view/lcd.aspx?lcdid=1", "source": "cms_coverage",
              "first_seen": "2026-12-03"}

    def night(sub, records):
        monkeypatch.setattr(paths, "DATA_DIR", tmp_path / "unset")
        n = so_night.Night(tmp_path / sub, monkeypatch, b, ("AAA", "BBB"))
        n.records = records
        assert n.run() == 0
        return n

    off = night("off", {})
    a_off, off_reasons, off_calls = off.latest()["names"]["AAA"], off.reasons(), len(off.client.calls)
    on = night("on", {"AAA": {"records": [record], "records_checked": {"cms_coverage": "checked", "openfda": "not_checked"}}})
    a_on = on.latest()["names"]["AAA"]
    assert a_on["records"] == [record] and a_on["records_checked"]["openfda"] == "not_checked" and a_off["records"] == []
    for key in ("q", "a", "places", "dimensions", "bull", "bear", "summary", "usable_dims", "vintage", "plain", "prior"):
        assert a_on[key] == a_off[key], key
    assert on.reasons() == off_reasons and len(on.client.calls) == off_calls
    sent = json.dumps([c["user_text"] for c in on.client.calls])
    assert "Zebra Widgets" not in sent and "DL99999" not in sent and "Zebra" not in b.pack.text
    frozen = json.loads(nightly.vintage_path("AAA", b.vintage).read_text(encoding="utf-8"))
    assert "Zebra" not in json.dumps(frozen["raw_stage_outputs"])
    # a carried read gets tonight's records, and they still change nothing else
    on.records = {}
    assert on.later(days=1).run() == 0 and on.latest()["names"]["AAA"]["records"] == [] and on.reasons()["AAA"] == "carried"
    kw = on.events_asked[-1][1]
    assert set(kw) == {"as_of", "now_utc", "flags_by_ticker", "filings_by_ticker", "log"} and set(kw["flags_by_ticker"]) == {"AAA", "BBB"}
    assert [_sha(p) for p in published] == before
    # nothing that scores, packs or publishes imports the records code
    for name in ("pack.py", "stages.py", "combine.py", "gates.py", "prompting.py", "facts.py", "flags.py"):
        assert "events" not in (ROOT / "second_opinion" / name).read_text(encoding="utf-8").split('"""', 2)[-1].replace("event_", ""), name
    for name in ("factor_engine.py", "generate_dashboard.py", "run_screener.py", "portfolio_constructor.py"):
        assert "second_opinion.events" not in (ROOT / name).read_text(encoding="utf-8"), name


def test_a_broken_records_stage_does_not_end_the_night(tmp_path, monkeypatch):
    b = so_read.build(tmp_path, monkeypatch)
    n = so_night.Night(tmp_path, monkeypatch, b, ("AAA",))

    def boom(tickers, **kw):
        raise RuntimeError("records down")

    assert n.run(events=boom) == 0
    assert n.latest()["names"]["AAA"]["state"] == "read" and n.latest()["names"]["AAA"]["records"] == []
    assert n.status()["events_not_checked"] == ["stage"] and n.run_json()["events"]["not_checked"] == ["stage"]
    assert n.run(dry_run=True) == 0 and len(n.events_asked) == 0                 # a dry run records nothing


def test_raw_responses_are_kept_thirty_days(tmp_path):
    for day in ("2026-11-01", "2026-11-25", "2026-12-03"):
        store.save_raw("fedreg", day, {"https://x/1": "{}"}, tmp_path)
    assert sorted(p.name for p in (tmp_path / "raw" / "fedreg").iterdir()) == ["2026-11-25.json.gz", "2026-12-03.json.gz"]
    store.save_raw("fedreg", "2026-12-04", {}, tmp_path)
    assert not (tmp_path / "raw" / "fedreg" / "2026-12-04.json.gz").exists()
    got = a2(tmp_path / "f", pages(), save_fixtures=tmp_path / "fx")
    index = json.loads((tmp_path / "fx" / "openfda" / "index.json").read_text(encoding="utf-8"))
    assert len(index) == 2 and (tmp_path / "fx" / "cms_coverage" / "01.json").exists() and got["log"]["requests"] == 4
