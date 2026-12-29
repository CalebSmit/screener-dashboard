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
