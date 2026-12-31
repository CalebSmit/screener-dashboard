"""The five falsifier gates (BUILD-SPEC.md 10.6) and the append-only store."""

from second_opinion import falsifiers, paths

FACTS = ("Operating margin, quarter ended 2026-09-30: 19.4%. Same quarter a year earlier: 18.0%.\n"
         "Free cash flow (operating cash flow minus capital expenditure), four quarters to 2026-09-30: 1,043.0 million USD.\n"
         "Diluted shares, quarter ended 2026-09-30: 196.0 million.")
VALUES = {"rev_q": 1966e6, "rev_q_prior": 1917e6, "op_margin_q": 0.194, "ni_q": 230e6, "ocf_ttm": 1206e6,
          "fcf_ttm": 1043e6, "net_debt": 2635e6, "cash": 610e6, "dividends_ttm": 255e6, "shares_q": 196e6}
EQ = {"accruals_to_assets": -0.0526, "cash_conversion": 1.3}


def f(metric="operating_margin", direction="below", threshold="18.0", by="next_10Q", text="Operating margin falls below 18.0%."):
    return {"metric": metric, "direction": direction, "threshold": threshold, "by": by, "text": text}


def gate(falsifier, *, entity="company", values=VALUES, eq=EQ, cited="", facts=FACTS):
    return falsifiers.gate(falsifier, entity=entity, values=values, earnings_quality=eq,
                           cited_text=cited, facts_text=facts)


def failed(out, reason):
    return (out["checkable"] is False and out["reason"] == reason and out["metric"] == "not_checkable"
            and out["direction"] == "none" and out["threshold"] == "none")


def test_a_sound_falsifier_stays_checkable_and_keeps_its_fields():
    out = gate(f())
    assert out == {"metric": "operating_margin", "direction": "below", "threshold": "18.0", "by": "next_10Q",
                   "text": "Operating margin falls below 18.0%.", "checkable": True, "reason": None}


def test_gate_1_a_point_about_a_subsidiary_cannot_be_tested_on_the_filers_facts():
    out = gate(f(), entity="Northfield Gas Company")
    assert failed(out, "not_the_filer") and out["text"] == "Operating margin falls below 18.0%."
    assert failed(gate(f(), entity="not_stated"), "not_the_filer")


def test_gate_2_no_current_value_no_test():
    assert failed(gate(f(), values={"rev_q": 1.0}), "no_current_value")
    assert failed(gate(f("cash_conversion", "below", "0"), eq={}), "no_current_value")
    assert failed(gate(f("revenue_growth_yoy", "below", "0"), values={"rev_q": 5.0, "rev_q_prior": None}), "no_current_value")


def test_gate_3_the_threshold_is_a_number_of_the_quote_or_the_facts_in_the_metrics_unit():
    assert gate(f(threshold="18.0"))["checkable"]                                  # 18.0% is in the facts
    assert failed(gate(f(threshold="17.5")), "threshold_not_in_source")
    assert failed(gate(f(threshold="18.0"), facts="Operating margin, quarter ended 2026-09-30: 19.4%."), "threshold_not_in_source")
    only_margin = "Operating margin, quarter ended 2026-09-30: 19.4%."
    assert gate(f(threshold="18.0"), facts=only_margin, cited="the margin target of 18.0% set last year")["checkable"]
    assert gate(f(threshold="18.0"), facts=only_margin, cited="a row of the table: 18.0 and nothing else")["checkable"]
    assert failed(gate(f(threshold="about 18")), "threshold_not_a_number")
    assert failed(gate(f(threshold="18%")), "threshold_not_a_number")
    money = f("free_cash_flow", "below", "1043.0", text="Free cash flow falls under the latest four quarters.")
    assert failed(gate(money, values=dict(VALUES, fcf_ttm=2000e6)), None) is False     # in the facts, not yet met
    assert gate(money, values=dict(VALUES, fcf_ttm=2000e6))["checkable"]
    assert failed(gate(f("free_cash_flow", "below", "900"), values=VALUES), "threshold_not_in_source")
    assert gate(f("diluted_shares", "above", "196.0"))["checkable"]


def test_gate_3_zero_needs_no_quoted_zero():
    assert gate(f("free_cash_flow", "below", "0", text="Free cash flow turns negative."), facts="")["checkable"]
    assert gate(f("revenue_growth_yoy", "below", "0"), facts="")["checkable"]
    assert gate(f("cash_conversion", "below", "1"), facts="")["checkable"]            # a bare 1-9 is no number to the check


def test_gate_4_a_test_already_met_tests_nothing():
    assert failed(gate(f("operating_margin", "below", "19.4"), values=dict(VALUES, op_margin_q=0.18)), "already_met")
    assert failed(gate(f("free_cash_flow", "above", "0")), "already_met")
    assert failed(gate(f("accruals_to_assets", "below", "0")), "already_met")          # it is -5.26% now
    assert gate(f("operating_margin", "above", "19.4"), values=dict(VALUES, op_margin_q=0.18))["checkable"]


def test_gate_5_direction_and_metric_must_agree():
    assert failed(gate(f(direction="none")), "direction_mismatch")
    assert failed(gate(f("not_checkable", "below", "18.0")), "direction_mismatch")
    assert failed(gate(f("not_checkable", "none", "none")), "stated_not_checkable")


def test_current_values_are_in_the_thresholds_unit():
    cv = lambda m: falsifiers.current_value(m, VALUES, EQ)
    assert round(cv("revenue_growth_yoy"), 2) == 2.56 and round(cv("operating_margin"), 1) == 19.4
    assert cv("net_income") == 230.0 and cv("free_cash_flow") == 1043.0 and cv("diluted_shares") == 196.0
    assert round(cv("accruals_to_assets"), 2) == -5.26 and cv("cash_conversion") == 1.3
    assert cv("dividends_paid") == 255.0 and cv("net_debt") == 2635.0 and cv("cash") == 610.0
    assert set(falsifiers.UNIT) == set(falsifiers.settings.FALSIFIER_METRICS) - {"not_checkable"}


def test_rows_are_appended_once_and_never_deleted(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "DATA_DIR", tmp_path)
    kept = gate(f())
    read = {"ticker": "NFP", "vintage": "abc", "bull": [{"point_id": "P1", "dimension": "business_quality", "falsifier": kept},
                                                         {"point_id": "P2", "dimension": "capital_allocation", "falsifier": None}],
            "bear": [{"point_id": "P1", "dimension": "risk_red_flags", "falsifier": gate(f(direction="none"))}]}
    rows = falsifiers.rows_for(read, prompt_version="v1", read_date="2026-12-29", read_accession="0000111111-26-000048")
    assert [(r["side"], r["point_id"], r["checkable"], r["status"]) for r in rows] == [
        ("bull", "P1", True, "pending"), ("bear", "P1", False, "pending")]
    assert falsifiers.append("NFP", rows) == 2 and falsifiers.append("NFP", rows) == 0
    later = [dict(rows[0], vintage="def")]
    assert falsifiers.append("NFP", later) == 1
    stored = falsifiers.load("NFP")
    assert len(stored) == 3 and stored[0]["threshold"] == "18.0" and stored[2]["vintage"] == "def"
    assert falsifiers.path_for("NFP") == tmp_path / "falsifiers" / "NFP.jsonl"


# --- resolution at the next filing (milestone 5) -------------------------------------------------

import json as _json
from types import SimpleNamespace

import pandas as pd
import pytest

FILINGS = [{"accession": "A-10Q-3", "form": "10-Q", "filed": "2026-11-05"},
           {"accession": "A-8K", "form": "8-K", "filed": "2026-12-10"},
           {"accession": "A-10KA", "form": "10-K/A", "filed": "2027-01-15"},
           {"accession": "A-10K", "form": "10-K", "filed": "2027-02-18"},
           {"accession": "A-10Q-1", "form": "10-Q", "filed": "2027-05-06"}]


def stored(tmp_path, monkeypatch, *rows):
    monkeypatch.setattr(paths, "DATA_DIR", tmp_path / "so")
    base = {"ticker": "NFP", "vintage": "v1", "prompt_version": "p", "side": "bull", "dim": "financial_strength",
            "metric": "operating_margin", "direction": "below", "threshold": "18.0", "by": "next_10Q",
            "read_date": "2026-12-29", "read_accession": "A-10Q-3", "checkable": True, "reason": None, "status": "pending"}
    falsifiers.append("NFP", [dict(base, point_id=f"P{i}", **r) for i, r in enumerate(rows, 1)])


def facts_filed(*days):
    return pd.DataFrame({"ticker": "NFP", "filed": pd.to_datetime(list(days)), "val": 1.0})


def computed(**values):
    return lambda ticker, as_of, df: SimpleNamespace(values=values, earnings_quality={"cash_conversion": 1.1}, as_of=as_of)


def test_which_filing_resolves_a_row():
    row = {"by": "next_10Q", "read_accession": "A-10Q-3", "read_date": "2026-12-29"}
    assert falsifiers.resolving_filing(row, FILINGS)["accession"] == "A-10K"          # a 10-K counts for next_10Q
    assert falsifiers.resolving_filing(dict(row, read_accession="A-10K"), FILINGS)["accession"] == "A-10Q-1"
    assert falsifiers.resolving_filing(dict(row, by="next_10K", read_accession="A-10K"), FILINGS) is None
    assert falsifiers.resolving_filing(dict(row, read_accession="A-10Q-1"), FILINGS) is None     # nothing filed since
    assert falsifiers.resolving_filing(dict(row, read_accession="gone"), FILINGS)["accession"] == "A-10K"   # by read date


def test_next_10k_ignores_a_10q_and_an_amendment():
    later = FILINGS[:1] + [{"accession": "A-10Q-0", "form": "10-Q", "filed": "2026-12-30"}] + FILINGS[2:]
    row = {"by": "next_10K", "read_accession": "A-10Q-3", "read_date": "2026-12-29"}
    assert falsifiers.resolving_filing(row, later)["accession"] == "A-10K"
    assert falsifiers.resolving_filing(dict(row, by="next_10Q"), later)["accession"] == "A-10Q-0"


def test_rows_stay_pending_until_the_filings_facts_exist(tmp_path, monkeypatch):
    stored(tmp_path, monkeypatch, {})
    for facts_df in (None, facts_filed("2026-11-05"), pd.DataFrame()):
        got = falsifiers.resolve("NFP", FILINGS, facts_df, now_utc="t", compute=computed(op_margin_q=0.10))
        assert got == {"pending": 1, "held": 0, "broken": 0, "not_resolvable": 0}
        assert falsifiers.load("NFP")[0]["status"] == "pending"
    assert falsifiers.resolve("NFP", FILINGS[:2], facts_filed("2027-02-18"), now_utc="t", compute=computed())["pending"] == 1


def test_held_broken_and_not_resolvable(tmp_path, monkeypatch):
    stored(tmp_path, monkeypatch, {}, {"threshold": "25.0", "direction": "above"}, {"threshold": "15.0"},
           {"metric": "net_debt", "threshold": "100"}, {"metric": "cash_conversion", "threshold": "1.5"},
           {"checkable": False, "metric": "not_checkable", "direction": "none", "threshold": "none", "reason": "already_met"})
    before = falsifiers.path_for("NFP").read_text(encoding="utf-8")
    seen = []

    def compute(ticker, as_of, df):
        seen.append(as_of)
        return computed(op_margin_q=0.171)(ticker, as_of, df)

    got = falsifiers.resolve("NFP", FILINGS, facts_filed("2026-11-05", "2027-02-18"), now_utc="2027-02-20T03:00:00Z",
                             compute=compute)
    assert got == {"pending": 0, "held": 2, "broken": 2, "not_resolvable": 1} and seen == ["2027-02-18"]   # computed once
    rows = falsifiers.load("NFP")
    assert [r["status"] for r in rows] == ["broken", "held", "held", "not_resolvable", "broken", "pending"]
    assert rows[0]["value"] == pytest.approx(17.1) and rows[0]["resolved_accession"] == "A-10K"
    assert rows[0]["resolved_at_utc"] == "2027-02-20T03:00:00Z" and rows[3]["value"] is None
    assert rows[4]["value"] == 1.1 and "resolved_accession" not in rows[5]
    assert len(rows) == len(before.splitlines()) == 6                                  # a row is never deleted
    again = falsifiers.resolve("NFP", FILINGS, facts_filed("2027-02-18"), now_utc="later", compute=compute)
    assert again == {"pending": 0, "held": 0, "broken": 0, "not_resolvable": 0}        # settled rows are not touched
    assert falsifiers.load("NFP")[0]["resolved_at_utc"] == "2027-02-20T03:00:00Z"
    assert len(falsifiers.all_rows()) == 6
    for line in falsifiers.path_for("NFP").read_text(encoding="utf-8").splitlines():
        _json.loads(line)


def test_resolution_reads_the_real_fact_lines(tmp_path, monkeypatch):
    """With the real ``facts.compute``: net income of the quarter filed with the next 10-Q."""
    stored(tmp_path, monkeypatch, {"metric": "net_income", "threshold": "140", "read_accession": "A-10Q-2", "read_date": "2026-08-10"},
           {"metric": "net_income", "threshold": "200", "read_accession": "A-10Q-2", "read_date": "2026-08-10"})
    rows = [("2026-07-01", "2026-09-30", "2026-11-05", 150e6), ("2025-07-01", "2025-09-30", "2025-11-06", 120e6)]
    df = pd.DataFrame([{"ticker": "NFP", "concept": "NetIncomeLoss", "start": s, "end": e, "filed": f, "form": "10-Q",
                        "fp": "Q3", "val": v} for s, e, f, v in rows])
    for c in ("start", "end", "filed"):
        df[c] = pd.to_datetime(df[c])
    filings = [{"accession": "A-10Q-2", "form": "10-Q", "filed": "2026-08-06"}] + FILINGS[:1]
    assert falsifiers.resolve("NFP", filings, df, now_utc="t") == {"pending": 0, "held": 1, "broken": 1, "not_resolvable": 0}
    got = falsifiers.load("NFP")
    assert [(r["status"], r["value"]) for r in got] == [("held", 150.0), ("broken", 150.0)]
