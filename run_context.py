#!/usr/bin/env python3
"""
Run Context — Reproducibility infrastructure for the Multi-Factor Screener.

Provides:
  - run_id generation (UUID4)
  - Config snapshot saving
  - Run metadata recording (timestamps, versions, parameters)
  - Intermediate data artifact saving
  - Structured JSON logging

Usage:
    ctx = RunContext()          # generates run_id, creates runs/{run_id}/
    ctx.save_config(cfg)       # snapshot config.yaml
    ctx.save_artifact("raw_data", df)   # save intermediate DataFrame
    ctx.log.info("message", extra={"ticker": "AAPL"})
    ctx.save_metadata({...})   # save final run metadata
"""

import hashlib
import json
import logging
import platform
import shutil
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent
RUNS_DIR = ROOT / "runs"


def run_start_time(run_dir: Path) -> datetime | None:
    """When a run started, read from its own ``meta.json`` - never the folder's mtime.

    None when the folder has no readable ``meta.json`` or no parseable ``start_time``. A
    timezone-aware stamp is converted to local naive time so every run compares on one clock
    (``RunContext`` writes naive local time).
    """
    try:
        with open(Path(run_dir) / "meta.json", encoding="utf-8") as f:
            raw = json.load(f).get("start_time") or ""
        dt = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
    except (OSError, ValueError, TypeError, AttributeError):
        return None
    if dt.tzinfo is not None:
        dt = dt.astimezone().replace(tzinfo=None)
    return dt


def latest_run_dir(runs_dir: Path | None = None) -> Path | None:
    """The most recent completed run: the newest ``meta.json`` ``start_time`` under ``runs/``.

    **One definition for every reader** (2026-10-16). ``check_run_health`` used to pick the
    newest folder by *filesystem mtime* while ``generate_dashboard`` picked by ``start_time``, so
    the data loop's health gate and the generator it then ran could judge and publish two
    different runs - and OneDrive rewrites folder mtimes when it syncs, which is why the
    generator had already moved off mtime. Only a folder with a parseable ``meta.json`` counts
    (``save_metadata`` writes it at step 10, so a run that crashed earlier, a ``--dry-run`` husk
    or a run still in progress is never "latest"); folders named ``test*`` are fixtures.
    Returns None when there is no such folder. ``tests/test_latest_run.py``.
    """
    runs_dir = Path(runs_dir) if runs_dir is not None else RUNS_DIR
    if not runs_dir.is_dir():
        return None
    dated = []
    for d in runs_dir.iterdir():
        if not d.is_dir() or d.name.startswith("test"):
            continue
        started = run_start_time(d)
        if started is not None:
            dated.append((started, d.name, d))
    if not dated:
        return None
    return max(dated)[2]


class _JSONFormatter(logging.Formatter):
    """Structured JSON log formatter."""

    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "ts": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
            "level": record.levelname,
            "module": record.module,
            "func": record.funcName,
            "msg": record.getMessage(),
        }
        # Merge any extra fields (ticker, metric, value, etc.)
        for key in ("ticker", "metric", "value", "fetch_time_ms",
                     "phase", "step", "count", "run_id"):
            val = getattr(record, key, None)
            if val is not None:
                entry[key] = val
        return json.dumps(entry, default=str)


class RunContext:
    """Manages a single pipeline run's metadata, artifacts, and logging."""

    def __init__(self, run_id: str | None = None):
        self.run_id = run_id or uuid.uuid4().hex[:12]
        self.start_time = datetime.now()
        # Wall-clock seconds per phase of the run (provenance only; phase_timing.py).
        from phase_timing import PhaseClock
        self.phases = PhaseClock()
        self.run_dir = RUNS_DIR / self.run_id
        self.run_dir.mkdir(parents=True, exist_ok=True)

        # Set up structured file logger
        self.log = logging.getLogger(f"screener.{self.run_id}")
        self.log.setLevel(logging.DEBUG)
        self.log.propagate = False

        # Remove existing handlers to avoid duplicates on re-init
        self.log.handlers.clear()

        # JSON file handler
        log_path = self.run_dir / "run.log"
        fh = logging.FileHandler(str(log_path), encoding="utf-8")
        fh.setFormatter(_JSONFormatter())
        self.log.addHandler(fh)

        # Console handler (human-readable)
        ch = logging.StreamHandler(sys.stdout)
        ch.setFormatter(logging.Formatter(
            "%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S"))
        ch.setLevel(logging.INFO)
        self.log.addHandler(ch)

        self.log.info("Run started", extra={"run_id": self.run_id})

    def save_config(self, cfg: dict) -> Path:
        """Save a snapshot of the config used for this run."""
        path = self.run_dir / "config.yaml"
        with open(path, "w") as f:
            yaml.dump(cfg, f, default_flow_style=False, sort_keys=False)
        self.log.info("Config snapshot saved", extra={"phase": "init"})
        return path

    def config_hash(self, cfg: dict, scoring_schema: int | None = None) -> str:
        """Compute a deterministic hash of scoring-relevant config keys.

        Includes 'universe' so that two runs with different excluded tickers
        or different market-cap thresholds produce different cache keys.

        Also the run's **methodology version** (2026-10-22): ``run_screener.py`` records it in
        ``meta.json`` and the generator publishes it as ``kpis.methodology_version``, which
        ``scripts/check_run_health.py``'s rank-continuity gate reads. ``scoring_schema`` is for
        replaying a past commit's version with that commit's counter
        (``research/measurements/2026-10-22-input-gates-replay.py``); leave it None.
        """
        relevant = {
            "factor_weights": cfg.get("factor_weights", {}),
            "metric_weights": cfg.get("metric_weights", {}),
            "data_quality": cfg.get("data_quality", {}),
            "sector_neutral": cfg.get("sector_neutral", {}),
            "value_trap_filters": cfg.get("value_trap_filters", {}),
            "universe": cfg.get("universe", {}),
            # The regime rule changes the factor weights a scored table was built with
            # (2026-10-12), so a cache made under one setting is not served under another.
            "momentum_regime": cfg.get("momentum_regime", {}),
            # Which share class represents a company decides *who is in the percentile
            # population* (2026-10-21), so a table scored under one declaration must not be
            # served under another: Alphabet ranks 179 on GOOGL and 101 on GOOG.
            "share_classes": cfg.get("share_classes", {}),
            # Bump when scoring code changes what a cached scored table contains
            # (columns, not just values). The cache is keyed by config alone, so
            # without this a warm start serves a table built by the previous engine:
            # on 2026-10-07 a warm start loaded scores that lacked the per-stock
            # weight-table and coverage columns the dashboard now needs to
            # reproduce them. 2 = weight profiles + applicable coverage recorded.
            # 3 = `max_drawdown_1y` measured on the price path, and the two
            # closes it was measured between recorded as `_mdd_peak` /
            # `_mdd_trough` / their dates (2026-10-08). Without the bump a warm
            # start served the 02:00 table, which both carried the old drawdown
            # and lacked those columns, so the dashboard refused to publish -
            # correctly, but for a reason that reads as a scoring bug.
            # 4 = beta's covariance/variance and every term of Jensen's alpha
            # recorded (`_beta_cov`, `_beta_var`, `_ja_*`, 2026-10-09).
            # 5 = revenue-growth window, Piotroski 3/8/9 annual, one EBITDA, weighted-only
            # coverage (2026-10-09) - all scoring changes a same-day cache must not hide.
            # 6 = forward EPS growth on MSCI's 12-month basis and the balance-sheet prior guard.
            # 7 = the 2026-10-09 metric audit: operating income, period-indexed statements,
            # zero-estimate placeholder, total-return market, midpoint percentiles, surprises.
            # 8 = no forward EPS growth from a loss base (2026-10-09, after the rehearsals).
            # 9 = bank-like financials by GICS sub-industry; 10 = Beneish skips all Financials.
            # 11 = Beneish not counted as missing for Financials; stale history not a FEG base.
            # 12 = the year-ago quarter / balance sheet chosen by date, not column four
            # (2026-10-19): BRK-B, FERG and SKYD score differently from the 02:00 table.
            # 13 = the bank P/B is market value / common equity at the balance-sheet date
            # (2026-10-20), which needs the new raw field `commonEquity`: without the bump a warm
            # start would serve a table fetched before it existed and every bank-like stock would
            # lose 60% of its Valuation weight.
            # 14 = bank ROE and ROA are net income over the AVERAGE of the balance sheet now
            # and a year earlier (2026-10-20), no longer the source's `.info` ratios. The inputs
            # already exist, so a warm start would not fail - it would quietly serve 46 stocks'
            # ROE and ROA on the old construction, which is worse.
            # 15 = one company, one ranked line (2026-10-21). The `share_classes` key above
            # catches a change to the *declaration*, but not the arrival of the rule itself:
            # the cached table is a 501-row scored frame holding both lines of Alphabet, Fox
            # and News Corp, built when the sector percentiles counted all of them. A warm
            # start would publish it unchanged - the whole change would silently not happen,
            # and the Communication Services percentiles would still be computed over 22 rows.
            # 16 = each stock's published price carries the NYSE session it is from
            # (`_price_date`, 2026-10-22): a warm start would serve a table without the column and
            # the health check's price-freshness gate would find no price dated at all.
            # 17 = residual momentum in place of Jensen's alpha (2026-11-24): a new raw field
            # (`_rm_closes`) and new columns (`residual_momentum`, `_rm_*`); a warm start would
            # serve a table with neither and a quarter of Momentum missing for every stock.
            # 18 = Sharpe's and Sortino's terms recorded (`_sr_ret`, `_sr_rf`, `_sr_vol`,
            # `_so_dd`, 2026-12-31) so their rows can show the division; no value changes, but a
            # warm start would serve a table without them and both rows would lose their line.
            "scoring_schema": 18 if scoring_schema is None else scoring_schema,
        }
        raw = json.dumps(relevant, sort_keys=True)
        return hashlib.sha256(raw.encode()).hexdigest()[:12]

    def save_artifact(self, name: str, df: pd.DataFrame) -> Path:
        """Save an intermediate DataFrame as Parquet."""
        path = self.run_dir / f"{name}.parquet"
        df.to_parquet(str(path), index=False)
        self.log.info(f"Artifact saved: {name} ({len(df)} rows)",
                      extra={"phase": "artifact", "step": name, "count": len(df)})
        return path

    def save_universe(self, tickers: list, failed: list) -> Path:
        """Save the universe of tickers scored and failed."""
        data = {
            "scored": sorted(tickers),
            "failed": sorted(failed),
            "scored_count": len(tickers),
            "failed_count": len(failed),
        }
        path = self.run_dir / "universe.json"
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
        return path

    def save_effective_weights(self, cfg: dict,
                               factor_weights: dict | None = None,
                               momentum_regime: dict | None = None) -> Path:
        """Save the weights the composite was actually built from.

        `cfg` carries the configured weights after the revisions/investment
        auto-disables, which mutate the shared config dict and so are already
        visible here. The volatility-regime adjustment is *not*: it returns a
        deep copy inside `run_factor_engine`, so the caller never sees it.
        Pass those through explicitly as `factor_weights`.

        Writes both, because the dashboard needs to show the arithmetic that
        was actually done (`factor_weights`) *and* explain why it differs from
        the published methodology (`base_factor_weights`).
        """
        base = cfg.get("factor_weights", {})
        effective = factor_weights if factor_weights else base
        data = {
            "factor_weights": dict(effective),
            "metric_weights": cfg.get("metric_weights", {}),
            "base_factor_weights": dict(base),
            "factor_weights_adjusted": dict(effective) != dict(base),
        }
        # The market-state reading the momentum regime rule made for this run: the two
        # figures it compared and the thresholds, so the page can print what was checked
        # on a day the rule changed nothing as well as on a day it did.
        if momentum_regime:
            data["momentum_regime"] = dict(momentum_regime)
        # What a category a stock had no score for counted as in this run's composites (2026-11-19).
        # Recorded per run because it is a fact about how *these* composites were built: a page
        # regenerated from an older run, scored when the weight was shared out instead, must say so
        # and be checked by that rule (generate_dashboard passes this through; calc_trace reads it).
        try:
            from factor_engine import MISSING_CATEGORY_SCORE
            data["missing_category_score"] = MISSING_CATEGORY_SCORE
        except Exception:  # noqa: BLE001 - provenance must never lose a run
            pass
        # The metric-weight tables the scorer resolved (bank / Piotroski-conditional
        # / generic), so the dashboard can print the weights that were used rather
        # than re-deriving them. A failure here must not lose the run.
        try:
            from factor_engine import published_weight_profiles
            data["profiles"] = published_weight_profiles(cfg)
        except Exception:  # noqa: BLE001
            pass
        path = self.run_dir / "effective_weights.json"
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
        return path

    def save_metadata(self, extra: dict | None = None) -> Path:
        """Save run metadata (call at end of pipeline)."""
        end_time = datetime.now()
        meta = {
            "run_id": self.run_id,
            "start_time": self.start_time.isoformat(),
            "end_time": end_time.isoformat(),
            "elapsed_seconds": round((end_time - self.start_time).total_seconds(), 1),
            "git_sha": _get_git_sha(),
            "python_version": sys.version,
            "platform": platform.platform(),
            "packages": _get_package_versions(),
        }
        if extra:
            meta.update(extra)
        path = self.run_dir / "meta.json"
        with open(path, "w") as f:
            json.dump(meta, f, indent=2, default=str)
        self.log.info("Run metadata saved", extra={"run_id": self.run_id})
        return path

    def update_metadata(self, extra: dict) -> Path:
        """Add keys to an existing ``meta.json`` without touching any key already there.

        For records only known after ``save_metadata`` ran - the phase timing, which runs to
        the end of the pipeline. A key that is already present is never overwritten, so this
        cannot move ``start_time`` / ``end_time``, which the health check and the generator
        key on."""
        path = self.run_dir / "meta.json"
        with open(path) as f:
            meta = json.load(f)
        for k, v in extra.items():
            if k not in meta:
                meta[k] = v
        with open(path, "w") as f:
            json.dump(meta, f, indent=2, default=str)
        return path


def _get_git_sha() -> str:
    """Get the current git commit SHA, or 'unknown' if not in a git repo."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=5,
            cwd=str(ROOT),
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass
    return "unknown"


def _get_package_versions() -> dict:
    """Get versions of key dependencies."""
    versions = {}
    for pkg in ["yfinance", "pandas", "numpy", "scipy", "openpyxl",
                "pyyaml", "pyarrow", "pydantic"]:
        try:
            import importlib.metadata
            versions[pkg] = importlib.metadata.version(pkg)
        except Exception:
            versions[pkg] = "unknown"
    return versions
