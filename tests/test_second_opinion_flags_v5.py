"""The v5 flag rules (plan/second-opinion/BUILD-SPEC.md 10.1, the cases listed at its end)."""

import re

from second_opinion import edgar, flags, settings
from tests.so_fakes import AS_OF, ROWS, submissions

NT, K502, UPLOAD, K701, K801 = ("0000111111-26-000050", "0000111111-26-000052", "0000111111-26-000040",
                                "0000111111-26-000055", "0000111111-26-000035")
# The words of DexCom's March 2025 8-K, as the spec quotes them.
DXCM = "On March 4, 2025, the Company received a warning letter from the U.S. Food and Drug Administration."


def _run(texts=None, rows=ROWS, **kw):
    sel = edgar.select(edgar.filings(submissions(rows)), AS_OF)
    return flags.compute(sel, AS_OF, texts or {}, **kw)[0]


def _one(fl, code):
    got = [f for f in fl if f["code"] == code]
    return got[0] if got else None


def test_nt_reason_class():
    f = _one(_run({NT: "The registrant needs additional time to complete its review of revenue recognition."}),
             "late_filing")
    assert f["detail"] == {"reason_class": "accounting_or_audit"} and f["read_this"] is True
    assert f["text"] == "Late-filing notice (NT 10-Q); reason given: accounting or audit work"
    f = _one(_run({NT: "Delay caused by the pending merger with another company."}), "late_filing")
    assert f["detail"]["reason_class"] == "transaction" and not f["read_this"]
    assert f["text"].endswith("; reason given: a transaction")
    for text in ("A severe storm closed the registrant's offices.", None):
        f = _one(_run({NT: text}), "late_filing")
        assert f["detail"]["reason_class"] == "other" and f["text"] == "Late-filing notice (NT 10-Q)" and not f["read_this"]
    assert flags.nt_reason_class("work on the audit and the acquisition") == "accounting_or_audit"   # accounting first


def test_officer_change_is_narrowed_to_principal_officers():
    director = "On November 18, the Board elected Jane Roe as a director and approved her compensation."
    assert _one(_run({K502: director}), "officer_change") is None            # a director-only 5.02 does not fire
    assert _one(_run({}), "officer_change") is None                          # nor one whose text was not read
    cfo = ("John Doe, Chief Financial Officer, notified the Company of his decision to resign, "
           "effective immediately. Mary Major was appointed interim Chief Financial Officer.")
    f = _one(_run({K502: cfo}), "officer_change")
    assert f["read_this"] is True and f["level"] == "info" and f["filed"] == "2026-11-20"
    planned = ("The Chief Executive Officer will retire on June 30, 2027. The Board named Pat Poe as his successor.")
    assert _one(_run({K502: planned}), "officer_change")["read_this"] is False
    nobody = "The principal accounting officer will depart the Company on January 15, 2027."
    assert _one(_run({K502: nobody}), "officer_change")["read_this"] is True      # no successor or interim named
    far = "The Chief Executive Officer spoke. " + "x " * 400 + "A plant manager resigned."
    assert _one(_run({K502: far}), "officer_change") is None                 # more than 300 characters apart


def test_comment_letter_topics():
    f = _one(_run({UPLOAD: "Please tell us how you applied ASC 606 to these contracts."}), "sec_comment_letters")
    assert f["detail"] == {"topics": ["revenue_recognition"]} and f["read_this"] is True
    assert f["text"] == "SEC staff comment letter on revenue recognition, released 2026-09-15"
    f = _one(_run({UPLOAD: "We note your disclosure about cybersecurity risk management."}), "sec_comment_letters")
    assert f["detail"] == {"topics": ["other"]} and f["read_this"] is False
    assert f["text"] == "SEC staff comment letter on other matters, released 2026-09-15"
    many = "Your non-GAAP measure excludes goodwill impairment; revise the segment disclosure and discuss liquidity."
    f = _one(_run({UPLOAD: many}), "sec_comment_letters")
    assert f["detail"]["topics"] == ["non_gaap", "segments", "impairment", "liquidity"] and f["read_this"]
    assert f["text"] == ("SEC staff comment letter on non-GAAP measures, segment reporting, impairment and "
                         "liquidity or going concern, released 2026-09-15")
    assert _one(_run({}), "sec_comment_letters")["detail"] == {"topics": ["other"]}    # a letter that was not read


def test_comment_topics_have_no_underscore():
    names = [n for n, _ in flags._TOPICS] + ["other"]
    assert set(names) == set(settings.COMMENT_TOPIC_WORDS)
    for n in range(1, len(names) + 1):
        phrase = flags.topics_phrase(names[:n])
        assert "_" not in phrase and phrase
    for f in _run({UPLOAD: "ASC 606 and non-GAAP", NT: "audit", K502: "chief financial officer resigned"}):
        assert "_" not in f["text"], f["text"]


def test_timing_slip_and_its_tolerance():
    # The fixture: 10-Q filed 36 days after quarter end, 37 days a year earlier - no slip.
    sel = edgar.select(edgar.filings(submissions()), AS_OF)
    assert flags.filing_lag(sel.tenq) == 36 and flags.filing_lag(sel.comparison_tenq) == 37
    assert _one(flags.compute(sel, AS_OF, {}, comparison=sel.comparison_tenq)[0], "timing_slip") is None
    late = dict(sel.tenq, filed="2026-11-16")                                 # 47 days: ten later than 37
    f = flags.timing_slip(late, sel.comparison_tenq)
    assert f["text"] == "10-Q filed 10 days later after quarter end than a year ago." and f["detail"]["days"] == 10
    assert flags.timing_slip(dict(sel.tenq, filed="2026-11-15"), sel.comparison_tenq) is None    # nine: inside
    assert flags.timing_slip(sel.tenq, None) is None and flags.timing_slip(None, sel.tenq) is None
    rows = [r if r[0] != "0000111111-26-000048" else (r[0], r[1], "2026-11-20", r[3], r[4], r[5]) for r in ROWS]
    sel = edgar.select(edgar.filings(submissions(rows)), AS_OF)
    fl = flags.compute(sel, AS_OF, {}, comparison=sel.comparison_tenq)[0]
    assert _one(fl, "timing_slip")["text"] == "10-Q filed 14 days later after quarter end than a year ago."
    assert [ln for ln in flags.pack_lines(fl) if "days later" in ln] == [
        "10-Q filed 14 days later after quarter end than a year ago."]        # the filing part is in the pack


def test_schedule_part_and_estimated_dates():
    prior = {"filed": "2026-02-05", "form": "8-K"}                            # 36 days after 2025-12-31
    f = flags.schedule_slip("2027-02-12", False, "2026-12-31", prior, "2025-12-31")       # 43 days: seven later
    assert f["text"] == "Results scheduled 7 days later in the quarter than a year ago."
    assert f["code"] == "timing_slip_schedule" and f["code"] in flags.PAGE_ONLY
    assert flags.schedule_slip("2027-02-11", False, "2026-12-31", prior, "2025-12-31") is None
    assert flags.schedule_slip("2027-02-20", True, "2026-12-31", prior, "2025-12-31") is None   # est=True suppresses
    assert flags.schedule_slip("2027-02-20", False, "2026-12-31", None, None) is None


def test_regulator_event_scan():
    f = _one(_run({K701: DXCM}), "regulator_event")
    assert f["detail"] == {"class": "an FDA warning letter or inspection finding"} and f["filed"] == "2026-12-10"
    assert "warning letter" in f["text"] and f["level"] == "info"
    assert _one(_run({K701: "The Company has received no warning letter from the agency."}), "regulator_event") is None
    assert _one(_run({K801: DXCM}), "regulator_event") is None                # an 8.01 8-K older than 90 days
    assert flags.regulator_scan("CMS issued a national coverage determination.") == ["a Medicare coverage decision"]
    assert flags.regulator_scan("our cms platform") == [] and flags.regulator_scan("a striker scored") == []
    assert flags.regulator_scan("A strike began and the plant declared force majeure.") == ["an operational disruption"]
    assert flags.regulator_scan("The Department of Justice issued a subpoena; a class action followed.") == [
        "a government investigation or enforcement matter", "a class action"]
    assert flags.regulator_scan("The company did not receive a subpoena.") == []
    assert flags.regulator_scan(None) == []
    for _, phrase in flags.REGULATOR_KEYWORDS:
        assert re.fullmatch(r"an? [A-Za-z ,-]+", phrase)                      # fixed phrases, never filing text


def test_which_flags_enter_the_pack():
    texts = {K701: DXCM, K502: "The Chief Financial Officer resigned effective immediately.", NT: "audit",
             UPLOAD: "ASC 606"}
    fl = _run(texts)
    codes = {f["code"] for f in fl}
    assert {"regulator_event", "officer_change", "late_filing", "sec_comment_letters", "restatement"} <= codes
    lines = flags.pack_lines(fl)
    assert len(lines) == len(fl) - 1 and not [ln for ln in lines if "warning letter" in ln]
    assert "SEC staff comment letter on revenue recognition, released 2026-09-15." in lines
    assert "Late-filing notice (NT 10-Q); reason given: accounting or audit work, filed 2026-11-12." in lines
