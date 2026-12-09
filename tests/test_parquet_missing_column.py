"""A column a parquet file does not have is checked for, never assumed to raise (2026-12-09).

``pd.read_parquet(path, columns=[..., "missing"])`` raises on some pyarrow builds and on others
returns the frame without the column - pyarrow 23.0.0 did the second on the 2026-12-09 scheduled
session, and ``check_run_health.run_size_bands`` then raised a KeyError outside its ``try``
(``tests/test_per_band_gates.py`` went red with no commit). The readers below ask for the column.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import track_record  # noqa: E402


def test_a_snapshot_without_the_recorded_price_is_skipped(tmp_path):
    pd.DataFrame({"Ticker": ["AAA"], "Composite": [50.0]}).to_parquet(tmp_path / "2026-08-03.parquet")
    pd.DataFrame({"Ticker": ["AAA"], "price_at_scoring": [10.0]}).to_parquet(tmp_path / "2026-08-04.parquet")
    out = track_record.recorded_closes(["AAA"], tmp_path)
    assert list(out["AAA"].dropna()) == [10.0]
