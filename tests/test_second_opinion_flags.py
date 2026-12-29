"""The v4 flag rules (plan/second-opinion/BUILD-SPEC.md 10.1): each fires on its fixture, not
outside its lookback, and each negation suppresses it."""

from second_opinion import edgar, flags
from tests.so_fakes import AS_OF, ROWS, submissions

EXTRA = [
    ("0000111111-26-000058", "8-K", "2026-12-05", "2026-12-05", "4.01", "k401.htm"),
    ("0000111111-26-000057", "8-K", "2026-10-02", "2026-10-02", "1.05", "k105.htm"),
    ("0000111111-26-000056", "8-K", "2026-09-02", "2026-09-02", "3.01", "k301.htm"),
    ("0000111111-25-000060", "8-K", "2025-11-02", "2025-11-02", "4.01,1.05,3.01", "old.htm"),   # past 12 months
    ("0000111111-24-000080", "NT 10-K", "2024-11-20", "2024-09-30", "", "nt_old.htm"),          # past 24 months
]
OK_9A = {"status": "ok", "text": "Management concluded that internal control over financial reporting was effective."}


def _sel(rows=ROWS + EXTRA, as_of=AS_OF):
    return edgar.select(edgar.filings(submissions(rows)), as_of)


def _codes(fl):
    return [f["code"] for f in fl]


def _run(texts=None, **kw):
    return flags.compute(_sel(), AS_OF, texts or {}, **kw)


def test_item_flags_fire_inside_their_lookback_only():
    fl, checked = _run()
    by = {}
    for f in fl:
        by.setdefault(f["code"], []).append(f)
    assert [f["filed"] for f in by["restatement"]] == ["2025-12-15"]        # 24 months; the 2024 one is out
    assert by["restatement"][0]["level"] == "hard" and by["restatement"][0]["text"].endswith("(8-K Item 4.02)")
    assert [f["filed"] for f in by["auditor_change"]] == ["2026-12-05"]     # 12 months
    assert [f["filed"] for f in by["cyber_incident"]] == ["2026-10-02"]
    assert [f["filed"] for f in by["listing_notice"]] == ["2026-09-02"]
    assert [f["form"] for f in by["late_filing"]] == ["NT 10-Q"] and by["late_filing"][0]["level"] == "hard"
    assert [f["form"] for f in by["sec_comment_letters"]] == ["UPLOAD"]     # CORRESP alone never fires
    assert all(set(f) == {"code", "level", "form", "filed", "accession", "url", "text", "read_this", "detail"}
               for f in fl)
    assert _codes(fl)[:2] == ["restatement", "late_filing"]                 # hard flags first
    assert checked == {"restatement": "checked", "late_filing": "checked", "going_concern": "not_checked",
                       "material_weakness": "not_checked"}
    rows = [r for r in ROWS + EXTRA if r[1] != "UPLOAD"]
    assert "sec_comment_letters" not in _codes(flags.compute(_sel(rows), AS_OF, {})[0])
    assert flags.compute(edgar.Selection(), AS_OF, {})[0] == []


def test_going_concern_and_its_negations():
    doubt = "There is substantial doubt about the Company's ability to continue as a going concern."
    fl, checked = _run(tenk_text="Risks. " + doubt)
    assert "going_concern" in _codes(fl) and checked["going_concern"] == "checked"
    assert next(f for f in fl if f["code"] == "going_concern")["form"] == "10-K"
    for neg in ("Management concluded there is no substantial doubt about its ability to continue as a going concern.",
                "These conditions did not raise substantial doubt regarding our ability to continue as a going concern.",
                "The plan was completed without substantial doubt as to the company's ability to continue as a going concern."):
        fl, checked = _run(tenk_text=neg)
        assert "going_concern" not in _codes(fl) and checked["going_concern"] == "checked"
    # The stored answer stands in when the full text is not at hand; no answer means not checked.
    assert "going_concern" in _codes(_run(going_concern=True)[0])
    assert _run(going_concern=False)[1]["going_concern"] == "checked"
    assert _run()[1]["going_concern"] == "not_checked"
    assert flags.going_concern_in(doubt) and not flags.going_concern_in("a going concern basis of accounting")


def test_material_weakness_and_its_negations():
    weak = {"status": "ok", "text": "Management identified a material weakness in controls over revenue."}
    fl, checked = _run(item9a=weak)
    assert "material_weakness" in _codes(fl) and checked["material_weakness"] == "checked"
    for neg in ("We did not identify any material weakness.", "There were no material weaknesses.",
                "Management completed the remediation of the material weakness reported last year.",
                "Controls are not subject to a material weakness."):
        fl, checked = _run(item9a={"status": "ok", "text": neg})
        assert "material_weakness" not in _codes(fl) and checked["material_weakness"] == "checked", neg
    # The auditor's own standard sentence and the definition are in every Item 9A; neither is a weakness.
    for boiler in ("Our audit included assessing the risk that a material weakness exists, and testing controls.",
                   "A material weakness is a deficiency, or a combination of deficiencies, in internal control.",
                   "Management found no material weaknesses, as defined in the standards."):
        assert "material_weakness" not in _codes(_run(item9a={"status": "ok", "text": boiler})[0]), boiler
    both = "Our audit included assessing the risk that a material weakness exists. We identified a material weakness."
    assert "material_weakness" in _codes(_run(item9a={"status": "ok", "text": both})[0])
    # A weakness reported last year and since remediated: management's conclusion decides.
    fixed = ("Management has concluded that our internal control over financial reporting was effective. "
             "As previously disclosed, we identified material weaknesses in the prior year. " + "x " * 60
             + "With respect to the previously reported material weaknesses, the work is complete.")
    assert "material_weakness" not in _codes(_run(item9a={"status": "ok", "text": fixed})[0])
    still = fixed.replace("was effective", "was not effective")
    assert "material_weakness" in _codes(_run(item9a={"status": "ok", "text": still})[0])
    for missing in (None, {"status": "missing", "text": ""}):
        fl, checked = _run(item9a=missing)
        assert checked["material_weakness"] == "not_checked" and "material_weakness" not in _codes(fl)
    assert _run(item9a=OK_9A)[1]["material_weakness"] == "checked"


def test_auditor_change_read_this_on_a_disagreement():
    acc = "0000111111-26-000058"

    def read_this(text):
        return next(f for f in _run({acc: text})[0] if f["code"] == "auditor_change")["read_this"]
    assert read_this("The firm was dismissed following a disagreement on revenue timing.") is True
    assert read_this("A reportable event occurred during the period.") is True
    assert read_this("There were no disagreements with the former auditor.") is False
    assert read_this("During that period there have been no reportable events.") is False
    assert read_this(None) is False


def test_pack_lines_leave_out_the_page_only_flags():
    fl, _ = _run({"0000111111-26-000055": "The company received a warning letter from the agency."})
    assert "regulator_event" in _codes(fl)
    lines = flags.pack_lines(fl)
    assert not [ln for ln in lines if "warning letter" in ln] and len(lines) == len(fl) - 1
    assert "Late-filing notice (NT 10-Q), filed 2026-11-12." in lines
    assert "Non-reliance on earlier financial statements (8-K Item 4.02), filed 2025-12-15." in lines
    assert all(ln.endswith(".") and not ln.endswith("..") for ln in lines)
    slip = flags.schedule_slip("2027-02-20", False, "2026-12-31", {"filed": "2026-02-05"}, "2025-12-31")
    assert flags.pack_lines([slip]) == []
