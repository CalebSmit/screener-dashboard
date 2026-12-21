"""What the methodology says about value and momentum among large companies.

`research/2026-10-12-value-and-momentum-among-large-companies.md`: the screener ranks 500 large
companies, and the premia its Valuation and Momentum sections once cited were all-stock figures.
Each section now says what the published evidence is among the largest stocks and, for momentum,
what the public data shows since 2000. The generator cannot read the Factor Lab (no pipeline
module may), so the figures are written out there and held to the lab's data here: a refresh
that changes the picture fails this instead of leaving the page wrong.

These read the generator's output, not the committed page (CLAUDE.md rule 10).
"""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

import factor_lab as fl

ROOT = Path(__file__).resolve().parents[1]
NOTE = ROOT / "research" / "2026-10-12-value-and-momentum-among-large-companies.md"


@pytest.fixture(scope="module")
def overview() -> str:
    import run_screener
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    return run_screener.build_screener_overview(cfg)


def section(text: str, start: str, end: str) -> str:
    i = text.index(start)
    return text[i: text.index(end, i)]


@pytest.fixture(scope="module")
def split() -> dict:
    return fl.load_published()["split"]


def test_valuation_says_the_premium_is_mostly_a_small_company_result(overview):
    sec = section(overview, "### 1. Valuation", "### 2.")
    assert "**Among large companies.**" in sec and "mostly a small-company result" in sec
    assert "Israel & Moskowitz 2013" in sec and "Asness, Frazzini, Israel & Moskowitz" in sec
    assert "lab.html#big-and-small" in sec and NOTE.name in sec
    # the figures are the paper's (Table 3, largest size quintile, book-to-market), as the note records them
    assert "3.7% a year" in sec and "2.2% after adjusting for market risk" in sec
    note = NOTE.read_text(encoding="utf-8")
    assert "| High minus low, return | 3.70 (1.90) | 7.49 (2.95) |" in note
    assert "| High minus low, CAPM alpha | 2.19 (1.14) | 10.24 (4.23) |" in note


def test_book_value_carries_no_weight_outside_banks():
    """ "those are the measures weighted here; book value carries no weight outside banks" """
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    val = cfg["metric_weights"]["valuation"]
    assert val["pb_ratio"] == 0
    earnings_and_cash = val["fcf_yield"] + val["earnings_yield"] + val["ev_ebitda"]
    assert earnings_and_cash >= 80, val


def test_momentum_says_what_the_last_quarter_century_shows(overview, split):
    sec = section(overview, "### 4. Momentum", "### 5.")
    assert "**Among large companies, and lately.**" in sec and "Israel & Moskowitz 2013" in sec
    assert "7.5% a year" in sec and "about 38%" in sec
    assert "not on the last quarter-century" in sec and NOTE.name in sec
    # "about 0.6% a month from 1963 to 1999 and about 0.1% a month since 2000"
    early = fl.split_run(split, "196307", "199912")["factors"]["momentum"]["big"]
    late = fl.split_run(split, "200001", "209912")["factors"]["momentum"]["big"]
    assert "about 0.6% a month from 1963 to 1999" in sec and 0.55 <= early["mean"] < 0.65
    assert "about 0.1% a month since 2000" in sec and 0.05 <= late["mean"] < 0.15
    assert abs(late["t"]) < 2 < early["t"]
    # "the lowest stretch of that length in the record"
    series, n = split["momentum"]["big"], len([m for m in split["months"] if m >= "200001"])
    windows = [sum(series[i:i + n]) / n for i in range(len(series) - n + 1)]
    assert "the lowest stretch of that length in the record" in sec
    assert windows[-1] == min(windows)


def test_momentum_outside_the_panic_state_is_as_the_page_says(overview, split):
    """ "between 0.3% and 0.4% a month since 2000 outside the panic state the rule below watches for" -
    the state as known before each month, at the rule's own two numbers. It read "about 0.3%" (checked
    as 0.25 to 0.35) until the lab's refresh of 2026-12-04 added September 2026 and the average went
    from 0.33 to 0.35; the sentence was changed, not the bound stretched."""
    pub = fl.load_published()
    months, trail, vol = pub["momentum"]["months"], pub["market"]["trail"]["24"], pub["market"]["vol"]["126"]
    at = {m: i for i, m in enumerate(months)}
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))["momentum_regime"]
    assert (cfg["return_window_months"], cfg["vol_window_days"]) == (24, 126)
    inside, outside = [], []
    for i, m in enumerate(split["months"]):
        j = at.get(m)
        if m < "200001" or j is None or trail[j] is None or vol[j] is None:
            continue
        (inside if trail[j] < 0 and vol[j] > cfg["vol_threshold"] else outside).append(split["momentum"]["big"][i])
    out, ins = fl.mean_t(outside), fl.mean_t(inside)
    assert "between 0.3% and 0.4% a month since 2000 outside the panic state" in section(overview, "### 4. Momentum", "### 5.")
    assert 0.3 <= out["mean"] < 0.4 and ins["mean"] < -1 and len(inside) < 60 < len(outside)


QUALITY_NOTE = ROOT / "research" / "2026-12-07-what-is-quality-for.md"


def test_quality_says_what_it_is_for_among_large_companies(overview, split):
    """`research/2026-12-07-what-is-quality-for.md` section 9.1, decided by its second reader the same
    day: the Quality section states the category's evidence at the strength the sources support.
    The lab's figures are held to the lab's data, like Momentum's above."""
    sec = section(overview, "### 2. Quality", "### 3.")
    assert "**What Quality is for, among large companies.**" in sec and QUALITY_NOTE.name in sec
    # Novy-Marx (2013), largest size quintile, as the note checked against the manuscript (p. 13)
    assert "0.26% a month" in sec and "t-statistic of 1.88" in sec and "Novy-Marx 2013" in sec
    note = QUALITY_NOTE.read_text(encoding="utf-8")
    assert "| Largest size quintile | **0.26 (1.88)** |" in note
    prof = fl.split_run(split, "196307", "209912")["factors"]["profitability"]
    assert "about 0.2% a month since 1963" in sec and 0.15 <= prof["big"]["mean"] < 0.25
    # "Less than half ... is on the side a ranking like this one holds ... about 0.1% a month"
    assert "beat the market by about 0.1% a month" in sec and 0.05 <= prof["long"]["mean"] < 0.15
    assert "Less than half" in sec and prof["long"]["mean"] < prof["big"]["mean"] / 2
    assert "deserve to be cheap" in sec and "value-trap flag" in sec


def test_quality_no_longer_overstates_its_sources(overview):
    """The two sentences the note's section 9.1 found stronger than any source read: ROIC as "the single
    best measure of business quality", and the F-Score as "highly predictive" for cheap stocks and
    uninformative for expensive ones "because the market has already priced in quality" - Piotroski
    (2000) tested cheap stocks only and found the effect weak among the largest third (reprint p. 19)."""
    for stale in ("single best measure of business quality", "the F-Score is highly predictive",
                  "the market has already priced in quality"):
        assert stale not in overview, stale
    assert "Piotroski (2000) tested it only among cheap stocks" in overview
    assert "weak among the largest third of companies" in overview


def test_quality_does_not_lend_roic_gross_profits_evidence(overview):
    """`research/2026-12-21-the-form-of-profitability.md` section 8.2, decided by its second reader the
    same day: "ROIC measures profitability, the part of quality with the strongest published evidence
    (Novy-Marx 2013; ...)" lent ROIC the evidence of gross profit - Novy-Marx (2013) sorts on gross
    profit over assets, and his 2014 head-to-head finds gross profit subsumes ROIC. The evidence is
    stated for profitability, and each cited paper's measure is named."""
    sec = section(overview, "### 2. Quality", "### 3.")
    assert "ROIC measures profitability, the part of quality with the strongest" not in overview
    assert "Profitability, measured here by gross profit over assets and ROIC, has the strongest" in sec
    assert "(Novy-Marx 2013, on gross profit;" in sec


def test_design_decisions_does_not_rank_the_categories_evidence_against_their_own_sections(overview):
    """Until 2026-12-17 the Design decisions table gave the reason for the two 22% weights as "These are
    the two most robust factors in academic literature" and called Growth and Momentum "powerful but
    noisier" - while Valuation's own section says the value premium is "mostly a small-company result"
    and Momentum's that it is the factor that "holds up best in the largest stocks". The row now points
    to each category's section. It also says "each" of three pairs, so the pairs must share a weight."""
    for stale in ("two most robust factors in academic literature", "powerful but noisier"):
        assert stale not in overview, stale
    row = next(ln for ln in overview.splitlines() if "**Valuation + Quality as the two largest categories**" in ln)
    assert "evidence among large companies" in row and "(Valuation's is)" in row
    assert "mostly a small-company result" in section(overview, "### 1. Valuation", "### 2.")
    fw = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))["factor_weights"]
    assert fw["valuation"] == fw["quality"] and fw["growth"] == fw["momentum"] and fw["size"] == fw["investment"], fw
    assert max(fw, key=fw.get) in ("valuation", "quality")


def test_the_note_keeps_the_weights_and_says_why():
    note = NOTE.read_text(encoding="utf-8")
    assert "**No weight is proposed to change.**" in note
    assert "The lab and the literature disagree, so the weight stays" in note
    for name in ("Israel, R. & Moskowitz, T. (2013)", "Bhattacharya, D., Li, W.-H. & Sonaer, G. (2017)",
                 "Hou, K., Xue, C. & Zhang, L. (2020)", "McLean, R. D. & Pontiff, J. (2016)"):
        assert name in note, name
    assert (ROOT / "research" / "measurements" / "2026-10-12-large-company-value-momentum.py").exists()
