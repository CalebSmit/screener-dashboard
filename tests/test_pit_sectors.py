"""Backtest v2 ranks each month within that month's GICS sector (2026-12-04, 13:00).

`research/2026-12-04-pit-sector-labels.md` measured that v2 ranked within Yahoo's *today's* sectors
while the live screener ranks within the GICS sector of the constituents list current when it runs:
5,127 stock-months (7.5%) in another peer group. Its section 7 proposal was ACCEPTED by a second
reader (section 8) with five pass/fail criteria written before the build. Each is a test here:

(a) the label differences against the months as cached equal the note's 5,127 within 1%;
(b) every month's peer groups use GICS names - no "Technology", no "Unknown";
(c) Fiserv is Information Technology through 2023-02 and Financials from 2023-03 (134 and 42 months);
(d) the 2016, 2018 and 2023 reclassifications appear between the bracketing months;
(e) the extended months' departed members get the GICS sector their admission recorded.

(c) and (d) read only the committed label file. (a), (b) and (e) need the gitignored v2 cache and
skip loudly without it.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

import backtest_v2 as v2
import v2_experiments as X

ROOT = Path(__file__).resolve().parents[1]
TABLE = v2.load_pit_sectors()
GICS = {"Information Technology", "Financials", "Health Care", "Consumer Discretionary",
        "Consumer Staples", "Materials", "Telecommunication Services", "Communication Services",
        "Industrials", "Energy", "Utilities", "Real Estate"}


def _label(t: str, m: str):
    return v2.pit_sector(TABLE.get(t), m)


def _need_cache(path: Path) -> None:
    if not path.is_dir() or not any(path.glob("*.parquet")):
        pytest.skip(f"MISSING DATA: {path} is not built here (it is gitignored)")


def _xi():
    spec = importlib.util.spec_from_file_location(
        "extended_inputs", ROOT / "research" / "measurements" / "2026-12-03-extended-inputs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------ the mechanism
def test_the_label_in_force_is_the_latest_on_or_before_the_month():
    s = [["2012-01-31", "Information Technology"], ["2023-03-31", "Financials"]]
    assert v2.pit_sector(s, "2011-12-31") is None
    assert v2.pit_sector(s, "2023-02-28") == "Information Technology"
    assert v2.pit_sector(s, "2023-03-31") == "Financials"
    assert v2.pit_sector(s, "2026-08-31") == "Financials"
    assert v2.pit_sector([["2019-12-31", None]], "2019-12-31") is None
    assert v2.pit_sector(None, "2019-12-31") is None


def test_a_stock_month_with_no_label_keeps_the_engines_and_is_counted():
    df = pd.DataFrame({"Ticker": ["AAA", "BBB"], "Sector": ["Technology", "Unknown"]})
    table = {"AAA": [["2015-01-31", "Information Technology"]]}
    out = v2.with_pit_sectors(df, "2015-06-30", table)
    assert list(out["Sector"]) == ["Information Technology", "Unknown"]
    assert out.attrs["pit_sector_kept"] == 1
    assert list(df["Sector"]) == ["Technology", "Unknown"], "the input frame is not modified"


def test_the_file_is_built_from_the_cached_revisions_with_one_known_gap():
    raw = json.loads((ROOT / v2.PIT_SECTORS).read_text(encoding="utf-8"))
    assert raw["built_by"] == "python research/measurements/2026-12-04-pit-sectors-build.py"
    assert len(raw["revisions"]) == 176
    # the one spelling the registered table does not map (LYV, 2019-12) - left out, not patched in
    assert raw["unlabelled"] == {"Communications Services": 1}


def test_the_file_is_hashed_as_a_source_read_at_run_time():
    """A changed label file must stale every ledger row, or a re-labelling could move a result
    while the ledger called it current."""
    assert X.DATA_SOURCES["pit_sectors"] == v2.PIT_SECTORS.as_posix()
    assert "pit_sectors" in X.SOURCES_READ_AT_RUN


def test_every_ranking_path_uses_the_months_own_sectors():
    src = (ROOT / "backtest_v2.py").read_text(encoding="utf-8")
    assert "rank_month(with_pit_sectors(metrics, as_of), cfg, state)" in src
    vsrc = (ROOT / "v2_experiments.py").read_text(encoding="utf-8")
    assert "v2.with_pit_sectors(df, p.stem, table)" in vsrc


# ------------------------------------------------------------------ criteria (c) and (d)
def test_c_fiserv_is_technology_then_financials():
    months = sorted(json.loads((ROOT / v2.PIT_SECTORS).read_text(encoding="utf-8"))["revisions"])
    labels = [_label("FISV", m) for m in months]
    assert labels.count("Information Technology") == 134
    assert labels.count("Financials") == 42
    assert _label("FISV", "2023-02-28") == "Information Technology"
    assert _label("FISV", "2023-03-31") == "Financials"


@pytest.mark.parametrize("ticker,before,after", [
    ("SPG", ("2015-12-31", "Financials"), ("2016-12-31", "Real Estate")),
    ("AMT", ("2015-12-31", "Financials"), ("2016-12-31", "Real Estate")),
    ("GOOGL", ("2018-08-31", "Information Technology"), ("2018-10-31", "Communication Services")),
    ("META", ("2018-08-31", "Information Technology"), ("2018-10-31", "Communication Services")),
    ("NFLX", ("2018-08-31", "Information Technology"), ("2018-10-31", "Communication Services")),
    ("DIS", ("2018-08-31", "Consumer Discretionary"), ("2018-10-31", "Communication Services")),
    ("CMCSA", ("2018-08-31", "Consumer Discretionary"), ("2018-10-31", "Communication Services")),
    ("V", ("2023-02-28", "Information Technology"), ("2023-04-30", "Financials")),
    ("MA", ("2023-02-28", "Information Technology"), ("2023-04-30", "Financials")),
])
def test_d_the_public_reclassifications_are_where_they_happened(ticker, before, after):
    assert _label(ticker, before[0]) == before[1]
    assert _label(ticker, after[0]) == after[1]


# ------------------------------------------------------------------ criteria (a), (b), (e)
def test_a_the_differences_are_the_notes():
    _need_cache(v2.METRICS_DIR)
    yahoo = dict(_xi().SECTOR_LABEL)                     # GICS name -> the cached months' name
    differ = n = 0
    for p in sorted(v2.METRICS_DIR.glob("*.parquet")):
        df = pd.read_parquet(p, columns=["Ticker", "Sector"])
        for t, s in zip(df["Ticker"], df["Sector"]):
            g = _label(str(t), p.stem)
            if g is None:
                continue
            n += 1
            differ += yahoo[g] != s
    print(f"{differ} of {n} stock-months relabelled")
    assert abs(differ - 5127) <= 0.01 * 5127, differ


def test_b_every_peer_group_is_a_gics_sector():
    _need_cache(v2.METRICS_DIR)
    months = X.load_months()
    seen = set()
    for _m, (df, _state) in months.items():
        seen |= set(df["Sector"])
    assert seen <= GICS, sorted(seen - GICS)
    assert not {"Technology", "Unknown", "Financial Services", "Healthcare"} & seen


def test_e_the_departed_members_get_the_sector_their_admission_recorded():
    _need_cache(v2.EXTENDED_METRICS_DIR)
    static = ROOT / v2.EXTENDED_STATIC
    if not static.is_file():
        pytest.skip(f"MISSING DATA: {v2.EXTENDED_STATIC} is not built here")
    xi = _xi()
    symbols = json.loads(static.read_text(encoding="utf-8"))["symbols"]
    checked, wrong = 0, []
    for p in sorted(v2.EXTENDED_METRICS_DIR.glob("*.parquet")):
        present = set(pd.read_parquet(p, columns=["Ticker"])["Ticker"].astype(str))
        for sym, rec in symbols.items():
            got = (rec.get("months") or {}).get(p.stem)
            if got is None or sym not in present:
                continue
            raw = got.get("_gics_sector")
            if raw not in xi.SECTOR_LABEL:
                continue
            checked += 1
            want = "Telecommunication Services" if "Telecom" in raw else raw
            if _label(sym, p.stem) != want:
                wrong.append((p.stem, sym, raw, _label(sym, p.stem)))
    print(f"{checked} admitted stock-months checked")
    assert checked > 0
    assert not wrong, wrong[:10]
