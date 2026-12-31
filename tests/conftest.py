"""Shared fixtures for Multi-Factor Screener tests."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml


def pytest_addoption(parser):
    parser.addoption("--regen", action="store_true", default=False,
                     help="Regenerate golden file")

# Ensure project root is importable
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

FIXTURES = Path(__file__).resolve().parent / "fixtures"


@pytest.fixture
def cfg():
    """Load the production config.yaml."""
    with open(ROOT / "config.yaml") as f:
        return yaml.safe_load(f)


@pytest.fixture
def mock_raw_data():
    """Load 10-ticker mock data fixture."""
    with open(FIXTURES / "mock_ticker_data.json") as f:
        return json.load(f)


@pytest.fixture
def mock_market_returns():
    """Load mock S&P 500 daily returns."""
    with open(FIXTURES / "mock_market_returns.json") as f:
        data = json.load(f)
    return pd.Series(data["returns"], index=pd.to_datetime(data["dates"]))


@pytest.fixture
def sample_universe_df():
    """A small universe DataFrame for testing."""
    return pd.DataFrame([
        {"Ticker": "AAPL", "Company": "Apple Inc.", "Sector": "Information Technology"},
        {"Ticker": "MSFT", "Company": "Microsoft Corp.", "Sector": "Information Technology"},
        {"Ticker": "JPM", "Company": "JPMorgan Chase", "Sector": "Financials"},
        {"Ticker": "JNJ", "Company": "Johnson & Johnson", "Sector": "Health Care"},
        {"Ticker": "XOM", "Company": "Exxon Mobil", "Sector": "Energy"},
        {"Ticker": "PG", "Company": "Procter & Gamble", "Sector": "Consumer Staples"},
        {"Ticker": "HD", "Company": "Home Depot", "Sector": "Consumer Discretionary"},
        {"Ticker": "NEE", "Company": "NextEra Energy", "Sector": "Utilities"},
        {"Ticker": "AMT", "Company": "American Tower", "Sector": "Real Estate"},
        {"Ticker": "LIN", "Company": "Linde PLC", "Sector": "Materials"},
    ])


# ---------------------------------------------------------------------------
# The second opinion (plan/second-opinion/BUILD-SPEC.md section 2, invariant I7)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def _so_absent_dir(tmp_path_factory):
    """One empty folder per test session for the paths the fixture below swaps in."""
    return tmp_path_factory.mktemp("so_latest")


@pytest.fixture(autouse=True)
def _second_opinion_reads_nothing_real(monkeypatch, _so_absent_dir):
    """No test reads this PC's real ``latest.json``, the tracked daily logs or the investor feed.

    The evening job writes ``data/second_opinion/latest.json`` on the owner's PC and nowhere
    else, so a test that read it would pass or fail on something no commit changed (CLAUDE.md
    settled row "premise->red"). A test that needs one passes its own path explicitly.
    """
    from second_opinion import paths as so_paths
    from second_opinion import settings as so_settings

    latest = _so_absent_dir / "absent.json"
    log_dir = _so_absent_dir / "log"
    feed_dir = _so_absent_dir / "feed"
    log_dir.mkdir(exist_ok=True)
    feed_dir.mkdir(exist_ok=True)
    monkeypatch.setattr(so_paths, "LATEST", latest)
    monkeypatch.setattr(so_paths, "LOG_DIR", log_dir)
    monkeypatch.setattr(so_paths, "FEED_DIR", feed_dir)
    monkeypatch.setattr(so_paths, "USAGE_MARKER", _so_absent_dir / "logs" / ".usage-limited")
    monkeypatch.setattr(so_paths, "LOCK", _so_absent_dir / "logs" / ".second-opinion.lock")
    monkeypatch.setattr(so_paths, "EVENTS_DIR", _so_absent_dir / "events")
    monkeypatch.setattr(so_settings, "FOLLOW_FILE", str(_so_absent_dir / "followed-absent.json"))
    yield
    latest.unlink(missing_ok=True)
