"""Each stock's detail bucket, `db` (2026-12-22; `plan/universe-expansion.md` phase 1, bucketing step 1).

The detail shard (`dashboard_detail.js`) is one file today: the first sheet a reader opens costs the
whole of it (1,075 KB gzipped on 2026-11-28). Step 3 cuts it into ~32-stock files. The key was
measured before anything was built (`research/measurements/2026-11-28-detail-shard-buckets.py`): a
sheet reads its own stock **and its five default peers**, which are the nearest by market cap inside
the sector, so the key that keeps a sheet to one file is the sector cut into contiguous market-cap
runs - not a hash of the ticker, which scatters a peer set over five files.

Step 1 is the generator only: every stock carries its bucket in first paint, and nothing reads it
yet. What these tests hold:

1. the assignment rule itself (sector, market cap largest first, missing last, ties by ticker,
   near-equal runs of about 32, numbered from 0 across sectors);
2. through the real generator, every stock's default peers sit in at most two buckets, one of them
   its own - the property the whole design rests on;
3. `db` stays in first paint (the loader will need it before the shard arrives).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import generate_dashboard as gd  # noqa: E402

CATEGORIES = ["valuation", "quality", "growth", "momentum", "risk", "revisions", "size", "investment"]


def _frame(sizes: dict, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for sector, n in sizes.items():
        for i in range(n):
            rows.append({"Ticker": f"{sector[:3].upper()}{i:03d}", "Company": f"{sector} {i}",
                         "Sector": sector, "_mcap": float(np.exp(rng.normal(24, 1.5)))})
    df = pd.DataFrame(rows)
    df["Composite"] = rng.uniform(20, 80, len(df)).round(2)
    df["Rank"] = df["Composite"].rank(ascending=False, method="first").astype(int)
    df["Value_Trap_Flag"] = False
    df["Growth_Trap_Flag"] = False
    for cat in CATEGORIES:
        df[cat + "_score"] = 50.0
    return df


# --------------------------------------------------------------------------- 1. the rule
def test_runs_are_contiguous_in_market_cap_order_within_a_sector():
    df = _frame({"Energy": 100})
    b = gd.detail_buckets(df)
    order = df.sort_values("_mcap", ascending=False)["Ticker"].tolist()
    ids = [b[t] for t in order]
    assert ids == sorted(ids), "a bucket must be a contiguous run of the sector's market-cap order"
    assert ids[0] == 0, "the largest company opens the first bucket"


def test_run_count_is_the_sector_size_over_32_rounded_and_never_zero():
    b = gd.detail_buckets(_frame({"Energy": 100, "Utilities": 10, "Materials": 48}))
    per = {}
    for t, i in b.items():
        per.setdefault(t[:3], set()).add(i)
    assert len(per["ENE"]) == 3          # round(100 / 32) = 3
    assert len(per["UTI"]) == 1          # round(10 / 32) = 0 -> at least one
    assert len(per["MAT"]) == 2          # round(48 / 32) = round(1.5) = 2


def test_runs_are_near_equal_in_length():
    b = gd.detail_buckets(_frame({"Energy": 100}))
    sizes = pd.Series(list(b.values())).value_counts()
    assert sizes.max() - sizes.min() <= 1, sizes.to_dict()


def test_buckets_are_numbered_from_zero_across_sectors_in_name_order():
    b = gd.detail_buckets(_frame({"Utilities": 40, "Energy": 70}))
    assert sorted(set(b.values())) == list(range(len(set(b.values()))))
    assert max(b[t] for t in b if t.startswith("ENE")) < min(b[t] for t in b if t.startswith("UTI")), \
        "Energy sorts before Utilities, so its buckets come first whatever order the frame is in"


def test_a_missing_market_cap_goes_last_and_ties_go_by_ticker():
    df = pd.DataFrame({"Ticker": ["ZZZ", "AAA", "MMM", "BBB"], "Sector": ["S"] * 4,
                       "_mcap": [5.0, 5.0, np.nan, 9.0]})
    b = gd.detail_buckets(df, size=1)    # one stock per bucket exposes the order
    assert [t for t, _ in sorted(b.items(), key=lambda kv: kv[1])] == ["BBB", "AAA", "ZZZ", "MMM"]


def test_a_stock_with_no_sector_has_no_bucket_and_an_empty_frame_none():
    df = pd.DataFrame({"Ticker": ["AAA", "BBB"], "Sector": ["S", None], "_mcap": [1.0, 2.0]})
    assert gd.detail_buckets(df) == {"AAA": 0}
    assert gd.detail_buckets(pd.DataFrame()) == {}


def test_without_a_market_cap_column_there_are_no_buckets():
    """Runs in ticker order would scatter every peer set - worse than one file. The 2026-12-22
    measurement first ran on the scored frame, which carries no `_mcap`, and read 3 files for 64 sheets."""
    assert gd.detail_buckets(pd.DataFrame({"Ticker": ["AAA", "BBB"], "Sector": ["S", "S"]})) == {}


def test_the_assignment_is_deterministic_whatever_the_row_order():
    df = _frame({"Energy": 70, "Utilities": 33})
    a = gd.detail_buckets(df)
    b = gd.detail_buckets(df.sample(frac=1.0, random_state=3).reset_index(drop=True))
    assert a == b


# --------------------------------------------------------------------------- 2/3. through the generator
@pytest.fixture(scope="module")
def built() -> tuple[dict, dict]:
    df = _frame({"Information Technology": 80, "Financials": 70, "Energy": 23, "Utilities": 31})
    data = json.loads(gd.prepare_dashboard_data({
        "df": df, "meta": {"run_date": "2026-12-22"},
        "weights": {}, "sens_df": None, "corr_df": None, "cfg": {},
    }))
    detail = gd.split_detail(data)
    return data, detail


def test_every_stock_carries_its_bucket(built):
    data, _ = built
    sd = data["stock_detail"]
    assert sd and all(isinstance(s.get("db"), int) for s in sd.values())


def test_every_stocks_default_peers_sit_in_at_most_two_buckets_one_its_own(built):
    """The property the design rests on: a sheet with its peers reads one file, two at a run edge."""
    sd = built[0]["stock_detail"]
    checked = 0
    for t, s in sd.items():
        peers = [p["ticker"] for p in s.get("peers") or []]
        if not peers:
            continue
        ids = {s["db"]} | {sd[p]["db"] for p in peers}
        assert len(ids) <= 2, (t, ids)
        checked += 1
    assert checked == len(sd), "every stock in a sector of 23+ has peers - the test must check them all"


def test_the_bucket_stays_in_first_paint(built):
    """The loader needs to know which file to ask for before any file of the shard has arrived."""
    data, detail = built
    assert "db" not in gd.DETAIL_KEYS
    assert all("db" not in part for part in detail["detail"].values())
    assert all("db" in s for s in data["stock_detail"].values())
