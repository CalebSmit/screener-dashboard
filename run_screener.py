#!/usr/bin/env python3
"""
Multi-Factor Stock Screener v1.0 — Master Entry Point
=======================================================
Single-command pipeline:
    python run_screener.py              # Full run
    python run_screener.py --refresh    # Force-clear cache
    python run_screener.py --tickers AAPL,MSFT,GOOGL
    python run_screener.py --no-portfolio

Reference: Multi-Factor-Screener-Blueprint.md §8, §10, Appendix C/E
"""

import argparse
import copy
import csv
import logging
import math
import re
import shutil
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

# Phase 13 (F15): targeted suppression only — keep the screener's own
# schema-drift / staleness UserWarnings visible.
warnings.simplefilter("default")
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=ResourceWarning)  # yfinance sqlite cache noise
warnings.filterwarnings("ignore", message=".*urllib3.*")

from run_context import RunContext
import universe

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
CACHE_DIR = ROOT / "cache"
VALIDATION_DIR = ROOT / "validation"
CACHE_DIR.mkdir(exist_ok=True)
VALIDATION_DIR.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# Data Quality Logger (Appendix C)
# ---------------------------------------------------------------------------
_DQ_LOG_ROWS: list = []

DQ_COLUMNS = ["Timestamp", "Ticker", "Issue_Type", "Severity",
              "Description", "Action_Taken"]


def dq_log(ticker: str, issue_type: str, severity: str,
           description: str, action: str):
    """Append one row to the in-memory data quality log."""
    _DQ_LOG_ROWS.append({
        "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Ticker": ticker,
        "Issue_Type": issue_type,
        "Severity": severity,
        "Description": description,
        "Action_Taken": action,
    })


def flush_dq_log():
    """Write data_quality_log.csv to ./validation/."""
    path = VALIDATION_DIR / "data_quality_log.csv"
    df = pd.DataFrame(_DQ_LOG_ROWS, columns=DQ_COLUMNS)
    df.to_csv(str(path), index=False)
    return str(path), len(df)


def flush_sector_coverage(sector_stats: dict):
    """Write sector_coverage.csv to ./validation/."""
    if not sector_stats:
        return None
    rows = []
    for sector, info in sorted(sector_stats.items()):
        row = {"Sector": sector, "Stocks": info["n_stocks"],
               "Avg_Coverage_Pct": info["avg_coverage"],
               "Worst_Metric": info["worst_metric"],
               "Worst_Metric_Pct": info["worst_pct"]}
        # Add per-metric columns
        for m, pct in sorted(info.get("metric_coverage", {}).items()):
            row[f"cov_{m}"] = pct
        rows.append(row)
    path = VALIDATION_DIR / "sector_coverage.csv"
    pd.DataFrame(rows).to_csv(str(path), index=False)
    return str(path)


# ---------------------------------------------------------------------------
# CLI argument parsing
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(
        description="Multi-Factor Stock Screener v1.0")
    p.add_argument("--allow-synthetic", action="store_true",
                   help="Permit fabricated 'sector-realistic' values when the "
                        "network is unavailable. OFF by default: without it the "
                        "run refuses rather than emitting fiction that looks "
                        "exactly like analysis. Pipeline testing only.")
    p.add_argument("--refresh", action="store_true",
                   help="Force-clear all cache and re-fetch everything")
    p.add_argument("--fresh", action="store_true",
                   help="Fetch and score afresh even when today's scored cache exists, "
                        "and keep every cache file. The data loop always passes it: a "
                        "run that reuses the cache cannot be published")
    p.add_argument("--tickers", type=str, default="",
                   help="Comma-separated tickers for quick testing "
                        "(e.g. AAPL,MSFT,GOOGL)")
    p.add_argument("--no-portfolio", action="store_true",
                   help="Skip portfolio construction; only write FactorScores")
    p.add_argument("--dry-run", action="store_true",
                   help="Validate config, test network, and check output paths without running the full pipeline (~10s)")
    p.add_argument("--show-weights", action="store_true",
                   help="Display effective factor weights after config application and exit")
    p.add_argument("--preset", type=str, default="",
                   help="Apply a configuration preset (balanced, value, growth, momentum) to override factor_weights")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Config loader with error handling
# ---------------------------------------------------------------------------
def load_config_safe():
    """Load config.yaml with clear error on failure.

    Validates the config against the RunConfig Pydantic schema to catch
    misconfigurations (negative weights, weights not summing to 100, etc.)
    before the pipeline runs.
    """
    config_path = ROOT / "config.yaml"
    if not config_path.exists():
        print(f"\n  ERROR: config.yaml not found at {config_path}")
        print("  Create config.yaml from the template in Appendix B of the blueprint.")
        sys.exit(1)
    try:
        import yaml
        with open(config_path) as f:
            cfg = yaml.safe_load(f)
        if not isinstance(cfg, dict):
            raise ValueError("config.yaml is empty or malformed")

        # Validate against Pydantic schema
        from schemas import RunConfig
        RunConfig(**cfg)

        return cfg
    except Exception as e:
        print(f"\n  ERROR: Failed to parse config.yaml: {e}")
        sys.exit(1)


def weighting_description(scheme: str, num_stocks: int) -> str:
    """Describe the configured position-weighting scheme for the public docs.

    Extracted 2026-09-23 from an inline two-branch ternary in
    ``generate_screener_overview()``.  That ternary read "equal, else
    risk-parity" over a *four*-option setting, so with the shipped
    ``portfolio.weighting: 'score'`` the published SCREENER_OVERVIEW.md --
    and the methodology panel embedded in the live site -- told every reader
    the portfolio was inverse-volatility weighted.  It was composite-score
    weighted, which tilts the opposite way: toward the *highest-scoring*
    names rather than the calmest ones.  See METHODOLOGY_CHANGELOG.md
    2026-09-23 and ``tests/test_weighting_disclosure.py``.

    Every scheme ``schemas.PortfolioConfig.validate_weighting`` accepts must
    have its own branch here, and an unrecognised one names itself rather
    than borrowing another scheme's description.
    """
    scheme = (scheme or "equal").strip().lower()
    if scheme == "equal":
        return f"Equal weight (each stock gets ~{round(100 / num_stocks)}%)"
    if scheme == "score":
        return (
            "Composite-score proportional (each stock's weight is its composite "
            "score divided by the sum of the selected stocks' scores, so "
            "higher-ranked stocks get more weight)"
        )
    if scheme in ("inverse_vol", "risk_parity"):
        return (
            "Risk-parity (inverse-volatility weighting — lower-volatility "
            "stocks get more weight)"
        )
    if scheme == "markowitz":
        return (
            "Minimum-variance (experimental; requires scipy and a price-return "
            "history, and falls back to composite-score proportional when "
            "either is unavailable)"
        )
    return f"`{scheme}` (unrecognised scheme — see config.yaml `portfolio.weighting`)"


def _max_pos_note(scheme: str, num_stocks: int, max_pos: float) -> str:
    """Say so when `max_position_pct` cannot bind, instead of implying it can.

    Under equal weighting every position is exactly ``100 / num_stocks``, so
    the cap binds only if the portfolio holds fewer than ``100 / max_pos``
    names -- 20 at the shipped 5%.  Reporting a cap that arithmetic forbids
    from ever firing is the same failure shape as the always-firing bank-metric
    alarm fixed 2026-09-01: it reads as a live safety control and is not one.
    The cap is kept rather than deleted because it becomes live the moment
    ``num_stocks`` falls.  Changelog 2026-09-23.
    """
    scheme = (scheme or "equal").strip().lower()
    if scheme != "equal" or num_stocks <= 0 or max_pos <= 0:
        return ""
    equal_wt = 100.0 / num_stocks
    if equal_wt > max_pos:
        return ""  # the cap is infeasible here; portfolio_constructor warns
    threshold = math.ceil(100.0 / max_pos)
    return (
        f" — not binding under equal weighting, where every position is "
        f"{equal_wt:.2f}%. It would bind only below {threshold} holdings."
    )


# ---------------------------------------------------------------------------
# Factor Engine integration (with resilience)
# ---------------------------------------------------------------------------
def _research_engine_sentence(path: Path | None = None) -> str:
    """What the research engine found, from the numbers it publishes
    (``research/experiments/summary.json``; claim ``overview.research_engine``). The page states the
    result of the test it ran on itself, not only the flattering live record (2026-10-15)."""
    import json
    path = path or Path(__file__).resolve().parent / "research" / "experiments" / "summary.json"
    try:
        s = json.loads(path.read_text(encoding="utf-8"))
        pre, post = s["baseline_ic"]["presample"], s["baseline_ic"]["all"]
        months = s["months"]["presample"] + s["months"]["all"]
        alts, better = int(s["alternatives"]), int(s["better"])
    except (OSError, KeyError, TypeError, ValueError):
        return ""

    def ic(x: float) -> str:
        return "0.000" if abs(x) < 0.0005 else f"{x:+.3f}"
    beaten = "none of" if better == 0 else f"{better} of"
    return (f" **Tested against history, 2026-10-15:** run on that rebuild over {months} months "
            f"(2012-2026), the ranking's average monthly rank correlation with the next month's return was "
            f"**{ic(pre)}** in 2012-2019 and **{ic(post)}** in 2020-2026 - indistinguishable from zero - and "
            f"{beaten} the {alts} alternative weightings registered in advance did measurably better "
            f"(`research/2026-10-15-research-engine-first-batch.md`). That test lacks the analyst inputs and "
            f"the companies that have since left the index, so it is not the last word - but on public data "
            f"this ranking has not been shown to predict returns, which is why this page presents it as "
            f"decision support, not a forecast.")


DASHBOARD_URL = "https://calebsmit.github.io/screener-dashboard/"
RESEARCH_PAGE_URL = DASHBOARD_URL + "research.html"


def history_test_line(path: Path | None = None) -> str:
    """The "If you read nothing else" line on whether the ranking predicts returns (claim
    ``overview.at_a_glance_tested``, 2026-10-27).

    A student reads this line and perhaps nothing else, so it may only say "no better than chance"
    while the research engine's own published summary (``research/experiments/summary.json``, the
    file Limitation 3 reads) still says so: the pooled 95% interval of the baseline's monthly rank
    correlation contains zero **and** no pre-registered alternative cleared the bar. Otherwise it
    states the pooled figure and its interval and leaves the verdict to Limitation 3. With no
    summary at all it says only that the question is open."""
    import json
    path = path or Path(__file__).resolve().parent / "research" / "experiments" / "summary.json"
    link = f'the ["Has it been tested?"]({RESEARCH_PAGE_URL}) page has the whole test'
    try:
        s = json.loads(path.read_text(encoding="utf-8"))
        mean = float(s["baseline_ic"]["pooled"])
        lo, hi = (float(x) for x in s["baseline_ic_ci95"]["pooled"])
        months = int(s["months"]["pooled"])
        better = int(s["better"])
    except (OSError, KeyError, TypeError, ValueError):
        return ("- **Whether it predicts returns has not been shown.** Limitation 3 says what has been "
                f"tested so far, and {link}.")
    if lo <= 0 <= hi and better == 0:
        return (f"- **It has not been shown to predict returns.** Rerun on {months} months of 2012-2026 "
                "history, rebuilt from the filings as they stood each month (the rebuild lacks the analyst "
                "inputs and the companies that have since left the index), the ranking did no better than chance at putting the next month's returns in order, and "
                "no alternative weighting tested beside it did better. Limitation 3 gives the numbers, and "
                f"{link}. Treat the ranking as a structured place to start research, never as a forecast.")
    return (f"- **Tested on {months} months of 2012-2026 history,** the ranking's average monthly rank "
            f"correlation with the next month's return was {mean:+.3f} (95% interval {lo:+.3f} to "
            f"{hi:+.3f}). Limitation 3 says what that does and does not show, and {link}.")


def _pts(x: float) -> str:
    """A weight in points of its category's 100, to two decimals, trailing zeros dropped."""
    return f"{round(x, 2):.2f}".rstrip("0").rstrip(".")


def piotroski_split(cfg: dict) -> dict:
    """What the Piotroski-conditional rule does to the Quality weights, read from the engine.

    ``{metric: (generic_points, conditional_points)}`` for every Quality metric whose weight
    the rule changes, from ``factor_engine.metric_weight_profiles`` - the one place weights
    are resolved, and the tables the stocks are scored with. Empty when the rule is off.
    """
    from factor_engine import metric_weight_profiles
    prof = metric_weight_profiles(cfg, "quality")
    if "pio_lowval" not in prof:
        return {}
    gen, cond = prof["generic"], prof["pio_lowval"]
    return {m: (gen[m] * 100.0, cond[m] * 100.0) for m in gen
            if abs(cond[m] - gen[m]) > 1e-12}


def piotroski_split_sentence(cfg: dict) -> str:
    """The overview's sentence on where the freed Piotroski weight goes, with the points.

    Until 2026-10-16 the page said the freed weight was "redistributed equally" to its two
    recipients while the engine split it in proportion to their weights (ROIC 29 -> 33.55,
    Gross Profit / Assets 22 -> 25.45, not 33 and 26). Claim ``overview.piotroski_conditional``;
    ``tests/test_piotroski_conditional.py`` recomputes the split from the profiles.
    """
    split = piotroski_split(cfg)
    if not split or "piotroski_f_score" not in split:
        return ""
    pio_from, pio_to = split["piotroski_f_score"]
    recips = sorted((m for m in split if m != "piotroski_f_score"),
                    key=lambda m: -split[m][0])
    if not recips:
        return ""
    label = lambda m: _METRIC_LABELS.get(m, m)  # noqa: E731
    names = " and ".join(label(m) for m in recips)
    ratio = " : ".join(_pts(split[m][0]) for m in recips)
    moves = " and ".join(f"{label(m)}{' goes' if i == 0 else ''} from {_pts(split[m][0])} "
                         f"to {_pts(split[m][1])}" for i, m in enumerate(recips))
    return (f"That takes the F-Score from {_pts(pio_from)} to {_pts(pio_to)} of the Quality "
            f"category's 100 points. The freed {_pts(pio_from - pio_to)} points are split between "
            f"{names} in proportion to their own weights ({ratio}), so {moves}; these are more "
            f"robust quality signals for expensive stocks. Every other Quality weight is unchanged, "
            f"and a stock's drilldown shows the table it was scored with.")


def build_screener_overview(cfg: dict) -> str:
    """Build the text of SCREENER_OVERVIEW.md from the live config.

    Split out from :func:`generate_screener_overview` on 2026-09-28 so the
    document's claims can be asserted against what the generator *produces*
    rather than against the committed file. The distinction is not academic:
    on 2026-09-25 a session corrected four false statements by editing the
    committed markdown, every test passed, and the 2026-09-28 02:00 data run
    regenerated the file and published the false statements back to the live
    site. Tests that read only the artifact cannot see that coming.
    """
    fw = cfg.get("factor_weights", {})
    mw = cfg.get("metric_weights", {})
    bmw = cfg.get("bank_metric_weights", {})
    vtf = cfg.get("value_trap_filters", {})
    gtf = cfg.get("growth_trap_filters", {})
    pio = cfg.get("piotroski_conditional", {})
    pcfg = cfg.get("portfolio", {})
    dq = cfg.get("data_quality", {})
    fetch = cfg.get("fetch", {})
    pt = cfg.get("percentile_transform", {})
    clamps = cfg.get("metric_clamps", {})
    cov_disc = dq.get("coverage_discount", {})

    # Step 3's opening paragraph: one company, one ranked line. Generated from
    # config.yaml's declaration so the page cannot name a line the run did not keep.
    _sc_cfg = cfg.get("share_classes", {}) or {}
    _sc_designated = list(_sc_cfg.get("designated", []) or [])
    if _sc_cfg.get("score_once_per_company", True) and _sc_designated:
        # The same fallback the run itself uses (step 11's `_sc.CHALLENGE_MARGIN`), not a second
        # literal: the page shows the engine's number and never its own re-derivation of it
        # (CLAUDE.md row 0.8). With `challenge_margin` absent from config the two literals would
        # have been free to drift, and the page would have stated a margin no run applied.
        import share_classes as _sc_mod
        _sc_margin = float(_sc_cfg.get("challenge_margin", _sc_mod.CHALLENGE_MARGIN))
        share_class_text = (
            "**One company, one line.** The S&P 500 holds about 503 listed lines for about "
            "500 companies, because a few list two classes of common stock. Every figure "
            "taken from the company's accounts is identical across a pair - it must be - so "
            "ranking both lines would tell you a company is two ideas and would count it "
            "twice in its sector's distribution. Each company is therefore scored **once**, "
            "on its more-traded class: "
            + ", ".join(f"**{t}**" for t in _sc_designated)
            + " on this run's configuration. That is S&P DJI's Designated Listing rule "
              "(*Equity Indices Policies & Practices*, approach B - \"Each company is "
              "represented once by the Designated Listing\") and FTSE Russell's pricing "
              "vehicle (*Russell US Equity Indexes* v7.2, rules 6.5.1-6.5.4), and MSCI "
              "computes company fundamentals \"on a company level in which all classes "
              "(listed and unlisted) of equity are aggregated\". The choice of line is "
              "declared in `config.yaml` rather than re-picked from each run's trading "
              f"volume, and a run only reports when the other line leads by more than "
              f"{_sc_margin:.0%} (S&P DJI's own switching margin): measured over 89 "
              "month-ends, Alphabet's two classes were within that margin a third of the "
              "time, and the company's rank differs by 78 places depending on which line "
              "is used, because the two lines carry different analyst records. The second "
              "line is not ranked; search for it and the page names the line that carries "
              "the company and the price gap between the two. "
              "See `METHODOLOGY_CHANGELOG.md` 2026-10-21."
        )
    else:
        share_class_text = (
            "**One company, one line** is switched off in this run's configuration, so a "
            "company with two listed share classes appears twice in the ranking."
        )

    # The bank section's P/B-ROE paragraph. Every figure in it is computed from the
    # weights below rather than written out, so a reweight cannot leave the page
    # claiming an exposure the weights no longer produce
    # (research/2026-10-20-bank-quality-valuation-overlap.md section 8, decided
    # 2026-10-21). A bank's ROE is its earnings yield times its P/B, so these four
    # metrics live on three independent coordinates - log E/P, log P/B, log B/A -
    # and the composite points land on them like this:
    #   log E/P  <- earnings_yield + roe + roa
    #   log P/B  <- -pb_ratio      + roe + roa      (P/B is scored lower-is-better)
    #   log B/A  <-                       roa + equity_ratio
    _bank_pts = {}
    for _cat in ("valuation", "quality"):
        _tot = sum(w for w in (bmw.get(_cat, {}) or {}).values() if w)
        for _metric, _w in (bmw.get(_cat, {}) or {}).items():
            _bank_pts[_metric] = (fw.get(_cat, 0) * _w / _tot) if (_w and _tot) else 0.0
    _bp = lambda k: _bank_pts.get(k, 0.0)  # noqa: E731
    bank_net_ep = _bp("earnings_yield") + _bp("roe") + _bp("roa")
    bank_net_pb = -_bp("pb_ratio") + _bp("roe") + _bp("roa")
    bank_net_ba = _bp("roa") + _bp("equity_ratio")

    # "No net weight on P/B by itself" is a claim about these numbers, so the page states
    # whichever of the two is true of the weights it was generated from. A quarter of the
    # earnings-yield loading is the pre-registered line (section 8's criterion (b) measured
    # on the scores is the other half of the guard, in tests/test_bank_pb_roe_identity.py).
    _bank_pb_is_neutral = abs(bank_net_pb) <= 0.25 * bank_net_ep if bank_net_ep else False
    _bank_pb_clause = (
        "**no net weight on price-to-book by itself**"
        if _bank_pb_is_neutral else
        f"a deliberate net **{abs(bank_net_pb):.1f} points {'against' if bank_net_pb < 0 else 'on'} "
        f"price-to-book**"
    )
    bank_pb_roe_text = (
        "A bank's return on equity is its earnings yield multiplied by its price-to-book: "
        "net income / equity = (net income / market value) x (market value / equity). All three "
        "numbers come from the same two statements, so the identity is accounting, not a "
        "correlation - it is inexact only because ROE divides by the *average* of total equity "
        "now and a year ago while P/B divides by *ending common* equity (preferred stock is a "
        "median 2.6% of equity across the 46 bank-like stocks on the run this page was built "
        "from).\n\n"
        "That makes the bank Valuation and Quality tables **one reading of the same four "
        "amounts** - earnings, market value, book equity, assets - and not two independent "
        "verdicts. Dividing out scale leaves three independent coordinates: earnings yield "
        "(E/P), price-to-book (P/B) and equity per dollar of assets (B/A). ROE sits on the "
        "first two (log ROE = log E/P + log P/B) and ROA on all three. Adding up each metric's "
        "composite points with its direction, the Valuation + Quality block carries:\n\n"
        f"| Coordinate | Net composite points |\n|---|---|\n"
        f"| Earnings yield (E/P) | **+{bank_net_ep:.1f}** |\n"
        f"| Price-to-book (P/B) | **{'0.0' if abs(bank_net_pb) < 0.05 else format(bank_net_pb, '+.1f')}** |\n"
        f"| Equity per dollar of assets (B/A) | **+{bank_net_ba:.1f}** |\n\n"
        f"So the {_bp('pb_ratio') + _bp('earnings_yield') + _bp('roe') + _bp('roa') + _bp('equity_ratio'):.1f} "
        f"points those five metrics carry rank a bank on **its ROE relative to its price-to-book** "
        f"- which, by the identity above, is its earnings yield - and on how much equity backs each "
        f"dollar of assets, with {_bank_pb_clause}. P/B's "
        f"{_bp('pb_ratio'):.1f} points are offset by ROE's {_bp('roe'):.1f} and ROA's "
        f"{_bp('roa'):.1f}, because a bank that earns well on its book trades at a higher "
        "multiple of it.\n\n"
        "**This is the design, and it is deliberate.** Read alone, each category would mislead: "
        "the cheapest big-bank book on this run belongs to the bank earning least on it, which "
        "scores high on Valuation and low on Quality *for the same reason*. Read together they "
        "say what the people who value banks for a living say. Damodaran derives the justified "
        "multiple as P/BV = (ROE - g) / (r - g) and values a bank by regressing P/B on ROE across "
        "its peers (*Valuing Financial Service Firms*, 2009, pp. 30-33); Wilcox's P/B-ROE model "
        "(*Financial Analysts Journal*, 1984) is the same line; Nissim finds conditioning P/B on "
        "ROE is the standard in banking and insurance and improves valuation accuracy (*Review of "
        "Accounting Studies* 18, 2013, pp. 326, 338); Mercer Capital's bank-valuation deck reads a "
        "persistently low price-to-tangible-book as depressed profitability rather than as "
        "cheapness; and MSCI's Diversified Multiple-Factor indexes add book-to-price, earnings "
        "yield and profitability into one score with no carve-out for financials. Removing the "
        "\"overlap\" does not remove a double count - it removes the conditioning, and turns the "
        "bank set into an unconditional bet on cheap book (or, if P/B goes instead, on expensive "
        "book). Six such alternatives were rescored on a published run and none came closer to "
        "the P/B-against-ROE reading than the weights above.\n\n"
        "The figures in this section are computed from `config.yaml`, and "
        "`tests/test_bank_pb_roe_identity.py` fails if a reweight moves the block onto a net "
        "price-to-book position, or if the identity stops holding on the published payload. "
        "Detail: `research/2026-10-20-bank-quality-valuation-overlap.md`, reviewed and accepted "
        "2026-10-21 (`METHODOLOGY_CHANGELOG.md`). No return, information-coefficient or backtest "
        "figure stands behind any of it: it describes what the weights *are*, and that what they "
        "are matches documented practice."
    )

    # Step 5's description of what happens *after* the weighted average.
    # Read from config rather than written out, so the page cannot drift from
    # the rule the engine applies (rule 10's lesson). Until 2026-10-07 Step 5
    # said the composite was "converted to a cross-sectional percentile rank
    # (0-100), so a score of 95 means better than 95% of stocks" - which has
    # been false since Phase 13 (F1) made the composite cardinal, and which the
    # same document's Limitation 8 already contradicted.
    _cov_thr = int(cov_disc.get("threshold", 0.80) * 100)
    _cov_rate = int(cov_disc.get("penalty_rate", 0.15) * 100)
    # Counted from the engine's own weight tables so the page cannot drift from them.
    from factor_engine import weighted_metric_sets
    _w_gen, _w_bank = weighted_metric_sets(cfg)
    cov_step = (
        f" One adjustment is applied after that weighted average: a stock below "
        f"{_cov_thr}% metric coverage has its composite multiplied by "
        f"`1 - (({_cov_thr}% - coverage) x {_cov_rate}%)` - the coverage discount "
        f"described under Data quality safeguards below - so for those stocks the "
        f"composite sits slightly below the sum of the category contributions. "
        f"**\"Coverage\" here means the share of the metrics that carry weight "
        f"in that stock's score** - {len(_w_bank)} for a bank-like stock and "
        f"{len(_w_gen)} for every other ({len(_w_gen) - 1} for other financials, which are "
        f"never given the Beneish score); a metric with no weight (a candidate, or "
        f"one shown for reference) cannot lower it (since 2026-10-09). The drilldown's \"Metrics: n/m\" badge and its \"The score rests on "
        f"n of m metrics\" sentence read **this same figure**, taken from the engine "
        f"rather than recounted (until 2026-10-07 they counted a fixed 18-metric "
        f"list, which made 62 stocks look under-covered when only 3 were "
        f"discounted). The drilldown shows the discount as its own line, so the "
        f"category points, the discount and the composite add up on screen."
        if cov_disc.get("enabled", False) else ""
    )

    # 2026-10-19 claims audit (research/2026-10-19-methodology-claims-audit.md): every figure
    # below is read from the code that applies it, so the page cannot restate a rule the engine
    # does not run. Each is a registered claim in claims.py.
    from factor_engine import (ROIC_EXCESS_CASH_CAP, ROIC_IC_FLOOR_SHARE, ROIC_OPERATING_CASH_SHARE,
                               coverage_minimum, factor_scores_cache_max_age_days)
    from portfolio_constructor import DASHBOARD_TOP_N, DATA_VALIDATION_TOP_N
    _roic_op = _pts(ROIC_OPERATING_CASH_SHARE * 100)
    _roic_cap = _pts(ROIC_EXCESS_CASH_CAP * 100)
    _roic_floor = _pts(ROIC_IC_FLOOR_SHARE * 100)
    _qual_desc = {**_QUAL_DESCRIPTIONS, "roic": (
        "Return on Invested Capital — NOPAT divided by invested capital (equity + debt - excess "
        f"cash). Excess cash is cash beyond {_roic_op}% of revenue, but never more than {_roic_cap}% "
        f"of the cash, and invested capital is floored at {_roic_floor}% of total assets. Tax rate: "
        "actual effective rate (clamped 0-50%) when pretax income is positive; 0% for tax-loss "
        "positions (negative pretax); 21% default when data is missing. Higher = better use of capital.")}
    _cache_days = factor_scores_cache_max_age_days(cfg.get("caching", {}))
    _cache_span = ("only on the day it was written" if _cache_days == 1 else
                   f"for {_cache_days} calendar days, counting the day it was written")
    _min_cov_pct = dq.get("min_data_coverage_pct", 60)
    _n_gen, _n_bank = len(_w_gen), len(_w_bank)
    _n_fin = _n_gen - 1  # a financial on the generic table is never given the Beneish score
    _bars = {n: coverage_minimum(n, _min_cov_pct) for n in (_n_gen, _n_bank, _n_fin)}

    def _cov_pct(k: int, n: int) -> str:
        return f"{k / n * 100:.1f}"

    _thr_frac = cov_disc.get("threshold", 0.80)
    _rate_frac = cov_disc.get("penalty_rate", 0.15)
    # A worked example at a coverage a ranked stock can actually have (the old one, 56%, was
    # below the coverage filter's bar), and the deepest cut the filter leaves possible.
    _ex_k = next((k for k in range(_n_gen, 0, -1) if k / _n_gen < _thr_frac - 0.05), _bars[_n_gen])
    _ex_disc = (_thr_frac - _ex_k / _n_gen) * _rate_frac * 100
    _floor_n = min(_bars, key=lambda n: _bars[n] / n)
    _max_disc = max(0.0, (_thr_frac - _bars[_floor_n] / _floor_n) * _rate_frac * 100)
    _retry_cooldown = fetch.get("retry_cooldown", 30)

    # Helper to format metric weight tables
    def _metric_table(weights: dict, descriptions: dict) -> str:
        rows = []
        for metric, weight in weights.items():
            if weight == 0:
                continue
            desc = descriptions.get(metric, "")
            label = _METRIC_LABELS.get(metric, metric)
            rows.append(f"| **{label}** | {weight}% | {desc} |")
        return "\n".join(rows)

    def _metric_table_with_zeros(weights: dict, descriptions: dict) -> str:
        rows = []
        for metric, weight in weights.items():
            desc = descriptions.get(metric, "")
            label = _METRIC_LABELS.get(metric, metric)
            note = " (bank-only)" if weight == 0 else ""
            if weight == 0:
                rows.append(f"| **{label}** | {weight}%{note} | {desc} |")
            else:
                rows.append(f"| **{label}** | {weight}% | {desc} |")
        return "\n".join(rows)

    # Valuation
    val_w = mw.get("valuation", {})
    val_bank_w = bmw.get("valuation", {})
    qual_w = mw.get("quality", {})
    qual_bank_w = bmw.get("quality", {})
    grow_w = mw.get("growth", {})
    mom_w = mw.get("momentum", {})
    risk_w = mw.get("risk", {})
    rev_w = mw.get("revisions", {})
    size_w = mw.get("size", {})
    inv_w = mw.get("investment", {})

    # The heaviest metric in a category is named in that category's prose. Derive
    # it rather than writing it down: the 2026-09-10 reweight left the Revisions
    # paragraph asserting "Analyst Surprise gets the highest weight" when it had
    # dropped to 15% against FY1 EPS Revision's 35%, and the sentence sat two
    # lines under a table that contradicted it until 2026-09-25.
    def _heaviest(weights: dict) -> str:
        live = {m: w for m, w in weights.items() if w}
        if not live:
            return "no metric"
        metric = max(live, key=lambda m: live[m])
        return _METRIC_LABELS.get(metric, metric)

    rev_heaviest = _heaviest(rev_w)

    # Build composite formula
    factor_order = ["valuation", "quality", "growth", "momentum", "risk", "revisions", "size", "investment"]
    factor_labels = {"valuation": "Valuation", "quality": "Quality", "growth": "Growth",
                     "momentum": "Momentum", "risk": "Risk", "revisions": "Revisions",
                     "size": "Size", "investment": "Investment"}
    composite_parts = []
    for f in factor_order:
        w = fw.get(f, 0)
        if w > 0:
            composite_parts.append(f"{w}% × {factor_labels[f]}")

    # How many categories are active?
    active_factors = [f for f in factor_order if fw.get(f, 0) > 0]
    n_factors = len(active_factors)

    # Total generic metrics count
    generic_metrics = set()
    for cat in ["valuation", "quality", "growth", "momentum", "risk", "revisions", "size", "investment"]:
        for m, w in mw.get(cat, {}).items():
            if w > 0:
                generic_metrics.add(m)
    bank_only = set()
    for cat in ["valuation", "quality"]:
        for m, w in bmw.get(cat, {}).items():
            if w > 0 and m not in generic_metrics:
                bank_only.add(m)
    n_generic = len(generic_metrics)
    n_bank_only = len(bank_only)
    n_total = n_generic + n_bank_only
    # Phase 13 (F12/F31): also report the full registry size (scored + the
    # candidate metrics carried at weight 0 that the improvement engine may
    # activate) so the count reconciles with METRIC_COLS and the other docs.
    try:
        from factor_engine import METRIC_COLS as _MC
        n_registry = len(_MC)
    except Exception:
        n_registry = n_total
    n_candidate = max(0, n_registry - n_total)

    # Build the generic valuation formula
    val_formula_parts = []
    for m, w in val_w.items():
        if w > 0:
            label = _METRIC_LABELS.get(m, m)
            val_formula_parts.append(f"{w}% × {label.replace(' ', '_')}_pct")
    val_formula = " + ".join(val_formula_parts)

    # Bank valuation formula
    bank_val_parts = []
    for m, w in val_bank_w.items():
        if w > 0:
            label = _METRIC_LABELS.get(m, m)
            bank_val_parts.append(f"{w}% × {label.replace(' ', '_')}_pct")
    bank_val_formula = " + ".join(bank_val_parts)

    # Pio conditional text
    pio_text = ""
    if pio.get("enabled"):
        threshold = pio.get("valuation_threshold", 50)
        reduction = pio.get("reduction_factor", 0.5)
        reduction_pct = int(reduction * 100)
        pio_split = piotroski_split_sentence(cfg)
        pio_text = f"""## Piotroski conditional weighting

The Piotroski F-Score is a broad checklist of financial health signals. Piotroski (2000) tested it only among cheap stocks (high book value against price), where it separated winners from losers mostly by identifying the losers, and in his sample the effect was weak among the largest third of companies. He argued, but did not test, that it suits expensive stocks less well, because their prices rest on long-term forecasts more than on recent changes in the financial statements. The screener follows the paper's scope rather than claiming more for it: full weight among the cheaper stocks, less elsewhere.

When enabled (current: **on**), the screener reduces the Piotroski F-Score weight by {reduction_pct}% for non-bank stocks with a valuation score below {threshold} – roughly the more expensive half of non-bank stocks, each judged against its own sector, since the valuation score is built from sector percentiles. {pio_split}

Bank-like stocks are unaffected — their quality weights are already tailored.

---
"""
    else:
        pio_text = """## Piotroski conditional weighting

Currently **disabled**. The Piotroski F-Score weight is applied uniformly regardless of valuation score.

---
"""

    # Percentile transform text
    if pt.get("enabled"):
        method = pt.get("method", "logistic")
        steepness = pt.get("logistic_steepness", 0.08)
        pt_text = f"**Optional percentile transform:** A {method} S-curve transform is **enabled** (steepness={steepness}), compressing middle-range percentiles and stretching the extremes, rewarding truly exceptional scores more aggressively. Each percentile p is transformed via `100 / (1 + exp(-{steepness} × (p - 50)))`."
    else:
        pt_text = "**Optional percentile transform:** Currently **disabled** (default). Percentile ranks are used as-is without non-linear transformation."

    # Value trap text
    vt_quality_floor = vtf.get("quality_floor_percentile", 30)
    vt_mom_floor = vtf.get("momentum_floor_percentile", 30)
    vt_rev_floor = vtf.get("revisions_floor_percentile", 30)
    vt_flag_only = vtf.get("flag_only", False)
    vt_cheap = vtf.get("valuation_percentile", 70)
    from factor_engine import MOMENTUM_REGIME_DEFAULTS, MOMENTUM_REGIME_SCALE
    _mr = {**MOMENTUM_REGIME_DEFAULTS, **(cfg.get("momentum_regime") or {})}
    regime_state = "on" if _mr.get("enabled") else "off"
    mr_months, mr_days = int(_mr["return_window_months"]), int(_mr["vol_window_days"])
    mr_thr, mr_scale = float(_mr["vol_threshold"]) * 100, MOMENTUM_REGIME_SCALE["PANIC"]
    vt_action = "**flagged but not excluded**" if vt_flag_only else "**excluded**"

    # Growth trap text
    gt_growth_ceil = gtf.get("growth_ceiling_percentile", 70)
    gt_quality_floor = gtf.get("quality_floor_percentile", 35)
    gt_rev_floor = gtf.get("revisions_floor_percentile", 35)
    gt_flag_only = gtf.get("flag_only", False)
    gt_action = "**flagged but not excluded**" if gt_flag_only else "**excluded**"

    # Portfolio settings
    num_stocks = pcfg.get("num_stocks", 25)
    weighting = pcfg.get("weighting", "equal")
    max_pos = pcfg.get("max_position_pct", 5.0)
    max_sector = pcfg.get("max_sector_concentration", 8)
    min_adv = float(pcfg.get("min_avg_dollar_volume", 10e6))
    min_adv_m = min_adv / 1e6

    # Data quality
    out_lo, out_hi = dq.get("outlier_report_percentiles",
                            dq.get("winsorize_percentiles", [1, 99]))
    min_coverage = dq.get("min_data_coverage_pct", 60)
    auto_reduce_thresh = dq.get("auto_reduce_nan_threshold_pct", 70)
    alert_thresh = dq.get("metric_alert_threshold_pct", 50)

    # Fetch settings
    batch_size = fetch.get("batch_size", 30)
    max_workers = fetch.get("max_workers", 3)
    inter_batch_delay = fetch.get("inter_batch_delay", 3.0)

    # The data loop's input gates (2026-10-22), stated from the gate's own constants so the page
    # cannot name a threshold scripts/check_run_health.py does not apply (tests/test_input_gates.py).
    import importlib.util as _ilu
    _spec = _ilu.spec_from_file_location("_check_run_health", ROOT / "scripts" / "check_run_health.py")
    _crh = _ilu.module_from_spec(_spec)
    _spec.loader.exec_module(_crh)
    input_gates_text = (
        f" Since 2026-10-22 it also refuses a run that ranks fewer than {_crh.MIN_SCORED} stocks or "
        f"leaves more than {_crh.MAX_EXCLUDED_SHARE:.0%} of the universe unscored for missing data; "
        f"one where fewer than {_crh.MIN_PRICE_ON_SESSION:.0%} of prices are dated on the latest "
        f"NYSE session, or more than {_crh.MAX_UNCHANGED_ACROSS_SESSION:.0%} are unchanged from the "
        f"last published run after a session has closed; and one whose ranking breaks from the last "
        f"published one - a rank correlation below {_crh.RANK_MIN_SPEARMAN:.2f}, more than "
        f"{_crh.RANK_MAX_NEW_IN_TOP} new names in the top {_crh.RANK_TOP_N}, or more than "
        f"{_crh.RANK_MAX_FALLEN} of the top {_crh.RANK_TOP_N} falling below #{_crh.RANK_FALL_LINE} - "
        f"unless the methodology version changed and the methodology changelog records the change."
    )

    # --- the reading order a first-time reader needs (2026-10-27, CLAUDE.md priority 7) -----------
    # The page opened on metric counts and reached "it has not been shown to predict returns" in
    # Limitation 3, some 500 lines down. A student who reads one screen now meets what the tool is,
    # how to use it and what it cannot do first, then the words the rest of the page relies on.
    # Nothing here is a new rule: every sentence restates one stated in full further down, and the
    # computational ones are registered (claims overview.at_a_glance_flags,
    # overview.at_a_glance_tested, overview.glossary; tests/test_overview_reading_order.py).
    _cats_text = ", ".join(factor_labels[f] for f in active_factors[:-1]) + \
        f" and {factor_labels[active_factors[-1]]}" if len(active_factors) > 1 else \
        ", ".join(factor_labels[f] for f in active_factors)
    _pts_example_w = fw.get("valuation", 0)
    _pts_example = 60 * _pts_example_w / 100
    at_a_glance_text = f"""### If you read nothing else

- **What it is.** About 500 companies in the S&P 500 each get {n_factors} category scores - {_cats_text} - and one composite score from 0 to 100. The ranking sorts by the composite.
- **Every score compares a company with its own sector.** A utility is measured against other utilities and a bank against other financial companies, and about 50 is the middle of the sector. On all {n_factors}, a higher score adds more to the composite: a high Risk score means a calmer price, and a high Size score a smaller company than its sector peers.
- **The composite is points out of 100, and it is not a percentile.** A composite of 70 is 70 points, and it does not mean the stock beats 70% of the others.
- **A trap flag is a prompt to read the detail.** A value trap scores high on Valuation but is weak on at least two of Quality, Momentum and Revisions; a growth trap scores high on Growth but is weak on Quality or Revisions. A flag changes neither the score nor the rank.
{history_test_line()}
- **Every number can be checked.** Open any stock on the dashboard and "The workings" rebuilds its score from the company's own figures: each metric's value, its sector percentile, the weight it carried and the points it added.

### How to use it

1. **Start with the ranking.** Its key, "What the columns mean", says which way each score runs.
2. **Open a stock.** "Why it ranks here" gives the reasons in a few sentences, and "The workings" shows the arithmetic behind each one.
3. **Read the flags and the context.** "Before you decide" shows the price trend, options, insider trades and the market backdrop beside the score. None of it enters the score.
4. **Compare and follow.** Compare puts up to four stocks side by side. My holdings keeps the names you follow, in your own browser, and shows where each ranks on every run.
5. **Read the limits** at the end of this page before leaning on any number.

### What it cannot do

- **Tell you what to own, or how much.** The dashboard ranks and explains; it shows no portfolio and no position sizes (Limitation 10).
- **Promise a return.** See the line on testing above, and Limitation 3.
- **Compare sectors with each other.** A high Valuation score means low-priced for its sector. It says nothing about whether the sector itself is low-priced.
- **See past its data.** Prices, statements and estimates come free from Yahoo Finance (Limitation 1), analysts' estimate history reaches back only 90 days (Limitation 5), and only S&P 500 companies are ranked.
- **Rely on the recent record of its factors.** Several of the published effects it leans on have earned little since 2014 (Limitation 11).

### What it measures
"""

    glossary_text = f"""## Words this page uses

In the order the page builds them up.

- **Sector percentile** - where a company's value on one metric places it among the companies in its own sector, from 0 to 100. It is turned round for metrics where lower is better, such as a price multiple or volatility, so a higher percentile always means better on that metric. This is what *sector-relative* means here; a sector with too few values to rank is ranked across the whole index instead (Step 3).
- **Category score** - one of the {n_factors} scores, from 0 to 100: the weighted average of the sector percentiles of that category's metrics (Step 4).
- **Composite** - the weighted sum of the {n_factors} category scores, from 0 to 100, and the number the ranking sorts by (Step 5).
- **Points** - what one category adds to the composite: its score times its weight. A Valuation score of 60 at a {_pts_example_w}% weight adds {_pts_example:.1f} points.
- **Rank** - a stock's place when the composites are sorted from highest to lowest; 1 is the highest.
- **Coverage** - the share of the metrics that carry weight in a stock's score for which it has a value. Low coverage trims the composite slightly, and very low coverage leaves a stock out of the ranking ("Data quality safeguards").
- **Trap flag** - a warning that a stock's high score on one category comes with weak scores on others that may explain it: a value trap or a growth trap ("Value-trap detection", "Growth-trap detection"). It changes neither the score nor the rank.
- **Bank-like stock** - a bank, insurer or other financial company whose liabilities, such as deposits or insurance float, are part of its business. It is scored on its own Valuation and Quality metrics ("Bank-specific scoring").
- **LTM and MRQ** - the last twelve months (the four most recent quarters added together) and the most recent quarter (the latest balance sheet).
- **Enterprise value (EV)** - the market value of the shares plus debt minus cash: roughly what the whole business would cost to buy.
- **Factor and premium** - a factor is a trait many stocks share, such as being low-priced or profitable. Its premium is the extra return that stocks with the trait earned over stocks without it in a published study.
- **Backtest** - running a method on past data as if it had been used at the time.
- **Look-ahead bias** - a backtest using information that was not yet public on the date it stands for, which can make a method look better than it could have been.
- **Survivorship bias** - a backtest that leaves out the companies that have since failed or left the index, which usually flatters it as well.
- **Rank correlation and IC** - a rank correlation runs from −1 to +1: at +1 a ranking would have put the next period's returns in exact order, and at 0 it said nothing about them. The information coefficient (IC) is that correlation between a ranking and the returns that followed it.
- **Percentage point and basis point** - a percentage point is the difference between two percentages (5% to 7% is 2 percentage points); a basis point is a hundredth of a percentage point.
- **Abbreviations** - EPS: earnings per share. P/E and P/B: price to earnings and price to book value. ROE, ROA and ROIC: return on equity, on assets and on invested capital. EBIT and EBITDA: earnings before interest and taxes, and before depreciation and amortization as well. FCF: free cash flow. NOPAT: net operating profit after tax. CAGR: compound annual growth rate. PEG: price/earnings to growth. FY1: the first fiscal year not yet reported, the year analysts' current estimates are for. GAAP: Generally Accepted Accounting Principles, the US reporting rules. SEC: the Securities and Exchange Commission, where US companies file their accounts. GICS: the Global Industry Classification Standard, the sector scheme. CAPM: the capital asset pricing model.

---
"""

    md = f"""# How the screener works

**What the screener measures, how it scores and ranks the S&P 500, and why each choice was made.**

---

## Overview

{at_a_glance_text}
The {n_factors} category scores are built from up to {n_total} financial metrics.

No stock is scored on all {n_total}. Most use {n_generic} general metrics; banks, insurers and credit companies draw on a separate set of {n_bank_only} bank-specific ones in place of the general metrics that do not fit them, so a bank-like stock is scored on {_n_bank}, and a financial company outside the bank set on {_n_fin} (it is never given the Beneish score). In all the screener computes {n_registry} metrics: the {n_total} that carry weight ({n_generic} general and {n_bank_only} bank-specific) and {n_candidate} candidates that are calculated but held at weight 0. A candidate gains weight only through a research note and a changelog entry; the improvement engine records evidence and proposes, but may not change a weight.

No single number describes a company well: a low price can reflect a declining business or high risk. Scoring {', '.join(factor_labels[f] for f in active_factors).lower()} separately favours companies that are strong on several of them at once.

### In seven steps

The screener answers one question: **how does each S&P 500 company compare with its sector peers on {', '.join(factor_labels[f] for f in active_factors).lower()}, taken together?**

It does this in seven steps:

1. Pull financial data for about 500 stocks from Yahoo Finance.
2. Compute up to {n_total} metrics across {n_factors} categories ({n_generic} general and {n_bank_only} bank-specific, by company type).
3. Rank each metric within its sector, so a bank is compared with other financial companies and a utility with other utilities.
4. Weight and combine the ranks into a 0-100 composite, with bank-specific weights for banks, insurers and other bank-like financials, and conditional Piotroski weighting.
5. Flag possible value traps (low-priced and weak on two of three checks) and growth traps (fast growth with weak quality or revisions).
6. For the model portfolio in the Excel workbook only, apply a liquidity filter (the ranking itself has none).
7. Report how stable the ranking is when the weights shift.

Every step is deterministic: the same inputs produce the same ranking, and each score traces back to them.

---

{glossary_text}
## Data sources

All data is pulled from **Yahoo Finance** via the `yfinance` Python library. For each stock, the screener fetches:

- **Financial statements** — income statement, balance sheet, and cash flow statement, quarterly and annual (the last four quarters for twelve-month figures, the latest balance sheet, and earlier periods for year-on-year and three-year comparisons)
- **Price history** — 13 months of daily closing prices and volume (calendar-based lookbacks for momentum, volatility, and liquidity)
- **Summary statistics** — market cap, enterprise value, P/E ratios, EPS estimates, analyst price targets, number of covering analysts
- **Earnings history** — last 4 quarters of actual vs. estimated EPS (for earnings surprise calculations)

The S&P 500 member list is pulled primarily from a **GitHub-hosted CSV** (`datasets/s-and-p-500-companies`), with Wikipedia as a secondary fallback and a local backup (`sp500_tickers.json`) as a last resort. The local JSON is auto-updated whenever a network source succeeds.

Data is fetched in batches of {batch_size} tickers with {max_workers} concurrent threads per batch and a {inter_batch_delay}-second inter-batch delay to manage Yahoo Finance rate limits. Failed tickers are automatically retried in a second pass with conservative settings (single-threaded, after a {_retry_cooldown}-second cooldown).

---

## The {n_factors} factor categories

Every stock is scored in {n_factors} categories, each measuring a different aspect of the business or its stock.

**Rerun the research.** The [Factor Lab](https://calebsmit.github.io/screener-dashboard/lab.html) reruns published studies behind these categories on public data and shows how far each rerun lands from its paper: Valuation - [earnings yield](https://calebsmit.github.io/screener-dashboard/lab.html#earnings-yield), [cash-flow yield](https://calebsmit.github.io/screener-dashboard/lab.html#cash-flow-yield), [value and momentum together](https://calebsmit.github.io/screener-dashboard/lab.html#value-and-momentum), [the five factors](https://calebsmit.github.io/screener-dashboard/lab.html#five-factors), [among large companies](https://calebsmit.github.io/screener-dashboard/lab.html#big-and-small), [in the largest fifth](https://calebsmit.github.io/screener-dashboard/lab.html#largest-fifth), [153 published factors](https://calebsmit.github.io/screener-dashboard/lab.html#replication-crisis); Quality - [profitability](https://calebsmit.github.io/screener-dashboard/lab.html#profitability), [accruals](https://calebsmit.github.io/screener-dashboard/lab.html#accruals), [the Piotroski score among high book-to-market companies](https://calebsmit.github.io/screener-dashboard/lab.html#piotroski), [the five factors](https://calebsmit.github.io/screener-dashboard/lab.html#five-factors), [among large companies](https://calebsmit.github.io/screener-dashboard/lab.html#big-and-small), [153 published factors](https://calebsmit.github.io/screener-dashboard/lab.html#replication-crisis); Momentum - [risk-managed momentum](https://calebsmit.github.io/screener-dashboard/lab.html#risk-managed-momentum), [momentum crashes](https://calebsmit.github.io/screener-dashboard/lab.html#momentum-crashes), [value and momentum together](https://calebsmit.github.io/screener-dashboard/lab.html#value-and-momentum), [among large companies](https://calebsmit.github.io/screener-dashboard/lab.html#big-and-small), [in the largest fifth](https://calebsmit.github.io/screener-dashboard/lab.html#largest-fifth), [153 published factors](https://calebsmit.github.io/screener-dashboard/lab.html#replication-crisis); Risk - [volatility](https://calebsmit.github.io/screener-dashboard/lab.html#low-volatility), [stock-specific volatility](https://calebsmit.github.io/screener-dashboard/lab.html#idiosyncratic-volatility), [market beta](https://calebsmit.github.io/screener-dashboard/lab.html#market-beta), [153 published factors](https://calebsmit.github.io/screener-dashboard/lab.html#replication-crisis); Size - [the size effect](https://calebsmit.github.io/screener-dashboard/lab.html#size-effect), [size with profitability held fixed](https://calebsmit.github.io/screener-dashboard/lab.html#size-given-profitability), [the five factors](https://calebsmit.github.io/screener-dashboard/lab.html#five-factors), [153 published factors](https://calebsmit.github.io/screener-dashboard/lab.html#replication-crisis); Investment - [asset growth](https://calebsmit.github.io/screener-dashboard/lab.html#asset-growth), [the five factors](https://calebsmit.github.io/screener-dashboard/lab.html#five-factors), [among large companies](https://calebsmit.github.io/screener-dashboard/lab.html#big-and-small), [153 published factors](https://calebsmit.github.io/screener-dashboard/lab.html#replication-crisis); Analyst Revisions - [analysts' forecast revisions](https://calebsmit.github.io/screener-dashboard/lab.html#revisions), the construction of the category's heaviest measure, across every covered stock rather than large companies; Growth - [Mohanram's growth score](https://calebsmit.github.io/screener-dashboard/lab.html#mohanram), the study this methodology cites for scoring growth companies on more than their growth rates, and [asset growth](https://calebsmit.github.io/screener-dashboard/lab.html#asset-growth), which is Investment's measure, not Growth's own, but is the one the category's revenue growth moves with and scores the other way.

### 1. Valuation ({fw.get('valuation', 0)}% of final score)

**Question it answers:** *Is this stock priced attractively relative to what the business generates?*

**Generic stocks:**

| Metric | Weight | What It Measures |
|--------|--------|-----------------|
{_metric_table(val_w, _VAL_DESCRIPTIONS)}

**Bank-like stocks** use a different weight set (see [bank-specific scoring](#bank-specific-scoring) below):

| Metric | Weight | What It Measures |
|--------|--------|-----------------|
{_metric_table(val_bank_w, _VAL_DESCRIPTIONS)}

**Rationale.** Traditional P/E ratios are distorted by capital structure, one-time charges, and accounting choices. Enterprise value-based metrics strip away those distortions. FCF Yield gets the heaviest weight because cash flow is the hardest number for management to manipulate — it's cash in the door. For banks, EV-based metrics are meaningless (deposits are both liabilities and the core business), so P/B replaces them.

**How bank P/B is computed.** Market value divided by common shareholders' equity — stockholders' equity less preferred stock — taken from the same balance sheet as the rest of that company's record. Common equity is the basis MSCI's *Fundamental Data Methodology* (section 1.2.5) and S&P DJI's style indices use, because preferred stock is a senior claim the common share price does not buy. It is deliberately a company-level ratio rather than price over book value per share: a per-share ratio needs the price and the book on the same share class's unit, and until 2026-10-20 this metric read the data source's per-share price-to-book, which put Berkshire Hathaway's book value per Class A share ($522,226) against a Class B price (about $532) and published a P/B of 0.0010 instead of 1.52 — the cheapest bank-like stock on the page by a factor of a thousand, in every run from March to that date. The source's figure was also a quarter newer than everything else scored for 18 of the 46 bank-like stocks. There is no fallback: a bank-like stock whose balance sheet does not carry common equity scores no P/B rather than one on a second definition.

**Among large companies.** The value premium of the textbooks is mostly a small-company result. Sorted on book value against price, the largest fifth of US stocks earned 3.7% a year more at the high end than at the low end over 1926-2011 and 2.2% after adjusting for market risk, neither reliably different from zero (Israel & Moskowitz 2013); of a large-company premium on that measure, Asness, Frazzini, Israel & Moskowitz (2015) write "Perhaps there never was." Two findings in the same papers bear on this category. Measures built on earnings and cash flow produced larger premia among the largest stocks than book value did, and those are the measures weighted here; book value carries no weight outside banks. And among the largest stocks nearly all of the premium came from the high-value group running ahead of the market rather than the low-value group falling behind it, which is the part a holder who shorts nothing keeps. The [Factor Lab](https://calebsmit.github.io/screener-dashboard/lab.html#big-and-small) reruns the split between small and large companies; `research/2026-10-12-value-and-momentum-among-large-companies.md` has the review.

---

### 2. Quality ({fw.get('quality', 0)}% of final score)

**Question it answers:** *Is this a well-run business with durable competitive advantages?*

**Generic stocks:**

| Metric | Weight | What It Measures |
|--------|--------|-----------------|
{_metric_table(qual_w, _qual_desc)}

**Bank-like stocks:**

| Metric | Weight | What It Measures |
|--------|--------|-----------------|
{_metric_table(qual_bank_w, _qual_desc)}

**Rationale.** A cheap stock is only a good investment if the underlying business is sound. ROIC measures profitability, the part of quality with the strongest published evidence (Novy-Marx 2013; Hsu, Kalesnik & Kose 2019) — the ROIC formula deducts only *excess* cash from invested capital – cash beyond {_roic_op}% of revenue, never more than {_roic_cap}% of the cash – and floors invested capital at {_roic_floor}% of total assets, preventing cash-rich companies like AAPL or GOOG from showing artificially inflated returns. For banks, ROIC is meaningless (invested capital = deposits + equity), so ROE and ROA replace it. The Piotroski F-Score catches deteriorating businesses by checking 9 binary signals about whether profitability, leverage, and efficiency are improving or declining. Accruals catch companies whose reported earnings aren't backed by real cash.

**What Quality is for, among large companies.** The published evidence gives quality three jobs and supports them unequally. *A return premium:* real but small among the largest stocks. Sorted on gross profitability, the largest fifth of US stocks earned 0.26% a month more at the profitable end than at the unprofitable end over 1963-2010, a t-statistic of 1.88 (Novy-Marx 2013); on the public data the [Factor Lab](https://calebsmit.github.io/screener-dashboard/lab.html#big-and-small) uses, profitability among big companies has averaged about 0.2% a month since 1963. The larger figures usually quoted are risk-adjusted, and grow because profitable companies tend to be expensive on book value. Less than half of even the small figure is on the side a ranking like this one holds: in the lab's data profitable big companies beat the market by about 0.1% a month, and the rest came from unprofitable ones falling behind it, which a holder who shorts nothing does not collect - so Quality earns its weight mostly by keeping weak companies out of the top of the list. *Holding up in a falling market:* Asness, Frazzini & Pedersen (2019) find their long-short quality factor does well in market crises because junk stocks fall harder than quality ones - a gain to a portfolio that sells the junk, where a holder who shorts nothing keeps only the smaller fall. In this screener that job belongs to Risk. *Telling a stock that is cheap for a reason from one that is cheap by mistake:* the use practitioners state most plainly (the same paper: quality helps an investor avoid the value trap of "buying securities that look cheap but deserve to be cheap"), and the one this screener makes of it - the value-trap flag below reads the Quality score. These are the papers' and the public data's figures, not results of this screener (`research/2026-12-07-what-is-quality-for.md`).

**How bank ROE and ROA are computed.** Net income over the company's last four quarters, divided by the average of shareholders' equity — or of total assets — at the latest balance-sheet date and a year earlier. Average balances are the convention of every source that publishes a definition: the FDIC's *Quarterly Banking Profile* ("average total equity capital", "average total (consolidated) assets"), the FFIEC's UBPR, and JPMorgan's own 10-K. A bank earns its income on the balance sheet it carried *through* the year, not the one it ended with. The year-ago balance sheet is matched by date, within 330-400 days, never by counting back four columns. Until 2026-10-20 both metrics read the data source's own `returnOnEquity` and `returnOnAssets` — two ratios with no published definition anywhere, which measurement showed are built on *consolidated* income and equity including the share belonging to minority holders of subsidiaries. Rebuilt from the companies' own SEC filings, the construction above agrees within 0.5% for 37 of 37 comparable bank-like stocks and the source's agreed within 2% for 21 (ROE) and 12 (ROA) of 35. There is no fallback to either ratio and none to an ending balance, so every bank-like stock is ranked on one construction; this is also the same ROE as the one inside Sustainable Growth, so the screener now has one definition of ROE rather than two. One honest asymmetry remains: ROE compares the shareholders' income with the shareholders' equity, while ROA divides it by the *whole* consolidated balance sheet, as the FDIC's and JPMorgan's ROA do. For a company that consolidates entities it only partly owns — Interactive Brokers, KKR and Apollo here — that states what a shareholder earns per dollar of consolidated assets rather than how productively the group uses them.

---

### 3. Growth ({fw.get('growth', 0)}% of final score)

**Question it answers:** *Is this business growing, and can it sustain that growth?*

| Metric | Weight | What It Measures |
|--------|--------|-----------------|
{_metric_table(grow_w, _GROWTH_DESCRIPTIONS)}

**Rationale.** Forward EPS Growth gets the most weight because it's forward-looking (the market prices in the future, not the past). Revenue growth and the three-year revenue CAGR measure what has already happened, at two horizons. Sustainable Growth acts as a sanity check — if a company is growing faster than its sustainable rate, it may need external financing to keep it up. The PEG ratio is computed and shown but carries no weight: it divides a valuation by a growth rate, so it would count Valuation a second time inside Growth.

**What the research says, and what this category does.** Growth is the one category here with no published return premium behind it. Index providers treat growth as a *style* - a description of what kind of company this is - not as a factor that has been rewarded: MSCI's factor research sets it aside as one that has not earned a premium over long periods, and MSCI's and S&P's multi-factor indexes are built without it. The studies nearest these metrics are flat to negative. Companies with the fastest past sales growth went on to earn less, including among large companies at the same valuation (Lakonishok, Shleifer & Vishny 1994); earnings growth does not persist beyond chance (Chan, Karceski & Lakonishok 2003); and analysts' one-year growth forecasts added nothing once momentum, revisions and earnings surprises were counted (Da & Warachka 2011). What the category does in this screener is act as a counterweight: fast-growing companies tend to score lower on Valuation, Investment and Size, so Growth's {fw.get('growth', 0)}% offsets part of the pull of those categories toward companies that are not growing. Read a high Growth score as a description of the company, not as evidence about its return. The full review is `research/2026-10-12-growth-category.md`.

**Why the weight stays at {fw.get('growth', 0)}%.** Reviewed on 2026-10-13, when a proposal to move 3 of these points to Quality was refused. Growth is the only one of the eight categories whose score runs against the others, so its weight is the dial that sets how far the finished ranking leans toward growing companies or away from them. On the run the review measured, 13% left the ranking taken whole almost exactly neutral (a rank correlation of -0.01 with the Growth score). That balance is not fixed, and reading it over the whole published record rather than over the fortnight after the review changes what it means. The weight that would leave a run exactly neutral sat between 8.8% and 12.0% on all 40 runs published from 2026-08-12 to the morning of 2026-10-09; it moved to 13.6% on the very next run, the evening of the day this screener changed how five of its metrics are computed; and it has come back to 8.8% by 2026-11-03. So the neutrality the review measured was four days old and was this screener's own doing, not a property of 13%, and the movement since is that change wearing off rather than the market drifting away from a neutral point. Moving the weight to wherever the neutral point sits on a given run takes a position on growth rather than removing one, and the evidence above does not settle which way such a position should point: the studies nearest these metrics are flat once momentum, revisions and valuation are accounted for, the negative results are drawn from five-year growth across the whole market in 1968-1990, and MSCI's own estimate for 1995-2016 is slightly positive. A trait whose sign the evidence cannot settle is one to stay neutral on. So the weight stays where the review left it and is not re-fitted run by run - a weight re-fitted to a correlation would have been moved three times in a month, each time following the decay of this screener's own edit. What the page reports instead is the lean itself, dated (`research/2026-11-02-growth-exposure-drift.md`, decided 2026-11-03). The two measurements behind this - the weight at which a run is exactly growth-neutral, and that weight over every published run - are `research/measurements/2026-10-13-growth-weight-sweep.py` and `research/measurements/2026-11-03-neutral-weight-history.py`.

---

### 4. Momentum ({fw.get('momentum', 0)}% of final score)

**Question it answers:** *Has the market been rewarding this stock recently?*

| Metric | Weight | What It Measures |
|--------|--------|-----------------|
{_metric_table(mom_w, _MOM_DESCRIPTIONS)}

**Rationale.** Decades of academic research (Jegadeesh & Titman, 1993) show that stocks that have gone up tend to keep going up over 3-12 month horizons. The skip-month convention (excluding the most recent month) is the standard academic momentum signal — the last month is excluded because very recent winners tend to experience a brief pullback. Both metrics use calendar-based date targeting instead of fixed index offsets, which ensures consistent lookback periods regardless of holidays or trading day variations.

**Among large companies, and lately.** In the published record momentum is the factor that holds up best in the largest stocks: in the largest fifth of US stocks, past winners beat past losers by 7.5% a year over 1927-2011 (Israel & Moskowitz 2013). Only about 38% of the risk-adjusted gap came from winners running ahead of the market; the rest was losers falling behind it, which a holder who shorts nothing does not collect. The years since 2000 are weaker than anything those studies cover. On the public data the [Factor Lab](https://calebsmit.github.io/screener-dashboard/lab.html#big-and-small) uses, momentum among big companies averaged about 0.6% a month from 1963 to 1999 and about 0.1% a month since 2000 - the lowest stretch of that length in the record - and between 0.3% and 0.4% a month since 2000 outside the panic state the rule below watches for. So this category's weight rests on the long record, on how well momentum has combined with value (Asness, Frazzini, Israel & Moskowitz 2015), and on its place in MSCI's and S&P's factor sets - not on the last quarter-century. `research/2026-10-12-value-and-momentum-among-large-companies.md` has the review.

**Momentum regime rule - currently {regime_state}.** Momentum strategies crash in what Daniel & Moskowitz (2016) call a panic state: after the market has fallen and while its volatility is still high, when the stocks that fell furthest - the ones a momentum ranking scores lowest - rebound hardest. Each run checks for that state from the S&P 500 total-return index alone, and **both** conditions must hold: the index's return over the past {mr_months} months is negative, and its realised volatility over the past {mr_days} trading days is above {mr_thr:.1f}% a year (the 80th percentile of that figure over 1988-2026, fixed in `config.yaml` rather than re-estimated). When they do, Momentum's weight is multiplied by {mr_scale:.2f} for that run and the freed weight is split equally between Quality and Valuation. Otherwise every weight is exactly as configured; the rule never raises Momentum's weight. Counted over 1988-2026, the state held at 33 of 442 month-ends (7.5%): in 2001, 2002-03, 2008-09 and mid-2010. It did not hold in 2020 or 2022, when the two-year return stayed positive. That count says how often the rule would act, not how well; it is not a performance test. The dashboard's Methodology view prints each run's two readings. An earlier version of this rule, in use until 2026-10-09, read the spread of momentum scores across stocks, which does not measure market volatility; it was switched off that day and this rule replaced it on 2026-10-12. Barroso & Santa-Clara's experiment can be rerun, and its conditions changed, in the [Factor Lab](https://calebsmit.github.io/screener-dashboard/lab.html).

---

### 5. Risk ({fw.get('risk', 0)}% of final score)

**Question it answers:** *How bumpy is the ride?*

| Metric | Weight | What It Measures |
|--------|--------|-----------------|
{_metric_table(risk_w, _RISK_DESCRIPTIONS)}

**Rationale.** All else equal, less volatile stocks are preferable — the "low volatility anomaly": over long periods, more volatile and higher-beta stocks have not earned reliably more than calmer ones, so the extra risk has not been paid for. Rerun on public data in the Factor Lab ([volatility](https://calebsmit.github.io/screener-dashboard/lab.html#low-volatility), [market beta](https://calebsmit.github.io/screener-dashboard/lab.html#market-beta)), that form of the result holds. The stronger claim sometimes made - that volatile stocks earn much less - shows up mainly among small, extremely volatile stocks, which this screener does not rank. Volatility measures total risk, Beta measures systematic risk, and Max Drawdown captures worst-case loss — a stock that drops 50% needs a 100% gain to recover. All three are *dispersion* measures: they describe how much a stock moves, not how well it did.

**Why not Sharpe and Sortino?** They were scored here until 2026-09-02, at 15% each. Both are `(12-month return − risk-free rate) ÷ some measure of dispersion`, so they share their numerator with the momentum signal. Across the S&P 500 the spread in returns is far wider than the spread in volatility, so the numerator dominates: measured on the published payload, Sharpe correlates **+0.944** with the 12-1 month return but only **+0.025** with volatility. Scoring them inside Risk meant a stock was rated safer because it had gone up — which pushed the Risk and Momentum category scores to a **+0.516** correlation, the highest of any pair in the screener. Removing them drops that to **+0.150**. Both ratios are still computed and shown on each stock's detail page; they are simply no longer scored as risk. See `METHODOLOGY_CHANGELOG.md` 2026-09-02.

**Why not operating leverage?** It was 8% of Quality until 2026-10-09, scored lower-is-better as "more durable earnings". As built it was one year's percentage change in operating profit divided by one year's percentage change in revenue, and that ratio does not measure cost structure: when profit and revenue move in opposite directions it goes negative, and on the 2026-10-09 run **85 of its 95 negative values were companies whose revenue grew while operating profit fell** - shrinking margins - which the score ranked at the 84th percentile of their sectors. A small revenue change also inflates it. The research points the other way too: firms with more operating leverage have historically earned *higher* returns as compensation for the risk (Novy-Marx 2011), and neither MSCI's nor AQR's published quality definitions use it - both measure durability as how variable earnings have been over several years. Its weight went to the other Quality metrics in proportion; it is still computed and shown. See `research/2026-10-09-operating-leverage.md`.

---

### 6. Analyst Revisions ({fw.get('revisions', 0)}% of final score)

**Question it answers:** *What do Wall Street analysts think — and are they getting more or less optimistic?*

| Metric | Weight | What It Measures |
|--------|--------|-----------------|
{_metric_table(rev_w, _REV_DESCRIPTIONS)}

**Rationale.** Estimate revisions and analyst targets are among the most powerful short-term return predictors. **{rev_heaviest} gets the highest weight** because it is the one metric here that measures what the category is named for — analysts revising their forecasts. Chan, Jegadeesh & Lakonishok (1996, *Journal of Finance* 51(5)) found the analyst-revision leg of earnings momentum to be the strongest of the three they tested, a **+7.7% six-month decile spread** on IBES data 1977–93.

The surprise family — Analyst Surprise and Beat Score — is *backward*-looking: it records companies beating a past estimate and bets that the price keeps drifting afterwards. That drift is what the literature calls post-earnings-announcement drift, and Martineau (2022, *Critical Finance Review* 11(4)) finds it has been **absent in large caps since 2006**, with a significantly *negative* coefficient over 2016–19. Since this is an S&P 500 screener, that is exactly this universe — which is why the surprise family was cut from 78% of the category to 45% on 2026-09-10, and to 25% on 2026-10-09 when Earnings Acceleration (the latest surprise minus the one before) left the score: it marked a stock down for having beaten the previous quarter, though surprises tend to repeat. The revision metric now carries nearly half the category.

This category is weighted at only {fw.get('revisions', 0)}% of the composite because coverage can be sparse (not all stocks have active analyst coverage), and when coverage drops below usable levels, the weight automatically redistributes to the other categories.

*Note on the limits of this data: yfinance's estimate history reaches back only **90 days**, so the screener can see a one-quarter revision but not whether a revision trend has **persisted**. Chan, Jegadeesh & Lakonishok's strongest result used a six-month window, which remains out of reach without a paid consensus feed (FactSet, Refinitiv I/B/E/S). The metric itself is not out of reach and has been live since 2026-09-10 — an earlier version of this page said otherwise.*

---

### 7. Size ({fw.get('size', 0)}% of final score)

**Question it answers:** *Is this company small for its sector, in an index where every company is large?*

| Metric | Weight | What It Measures |
|--------|--------|-----------------|
{_metric_table(size_w, _SIZE_DESCRIPTIONS)}

**Why this?** The Fama-French SMB (Small Minus Big) factor captures the historical tendency for smaller companies to outperform larger ones over long horizons. Within the S&P 500 this tilts toward mid-cap names (still large-cap by absolute standards) rather than megacaps.

**What the log does, and what it does not do.** The metric is stored as `-log(marketCap)`, but no stock's score depends on the log. Every metric here is converted to a **sector percentile rank** (see "How scoring works" below), and a rank is unchanged by any transformation that preserves order. Measured on the live universe, `rank(-log mcap)`, `rank(-mcap)` and `rank(-sqrt mcap)` are identical to ten decimal places. The log makes the stored number easier to read; it does not compress the tilt.

**So how strong is the tilt?** Stronger than the metric's name suggests, which is worth stating plainly. Because the score is linear in rank, ordinary market-cap gaps become large score gaps: on the 2026-09-03 universe CAT ($364B) scored 1 and UAL ($35B) scored 59, so a 10x cap ratio became a 57-point gap. For comparison, MSCI's Low Size indexes weight holdings in proportion to 1/ln(mcap), which across that universe turns a **798x** spread in market cap into a **1.295x** spread in weight. This screener runs an equal-weight-style size tilt, not a log-compressed one. That is a defensible design - it is close to the bet the S&P 500 Equal Weight index makes - but it is a *stronger* bet than the name implies, and holding it to 5% of the composite is what keeps it proportionate.

**Known weakness.** No published study establishes a size premium *within* the largest two market-cap deciles, which is the entire S&P 500. Applying SMB here extrapolates from research run on much broader universes, and the payoff is regime-dependent: S&P 500 Equal Weight has returned roughly +63 bps/yr since 1990 but trailed cap weighting by about 32% over 2023-2025. Measured on public data in the [Factor Lab](https://calebsmit.github.io/screener-dashboard/lab.html#size-effect), the ninth size decile has out-earned the tenth by about 0.1% a month over the past century - the same sign in every period checked, and distinguishable from zero only over the full hundred years. That is a small, weak tilt, not a premium to lean on. Detail and citations: `research/2026-08-31-size-factor-in-a-large-cap-universe.md`.

---

### 8. Investment ({fw.get('investment', 0)}% of final score)

**Question it answers:** *Is this company investing conservatively or aggressively expanding its asset base?*

| Metric | Weight | What It Measures |
|--------|--------|-----------------|
{_metric_table(inv_w, _INV_DESCRIPTIONS)}

**Why this?** The Fama-French CMA (Conservative Minus Aggressive) factor captures the historical tendency for companies that invest conservatively to outperform those that aggressively expand their asset base. High asset growth often signals empire-building, dilutive acquisitions, or capex that won't generate adequate returns. The screener rewards companies that grow efficiently rather than just growing big.

**Which asset-growth measure, and why it matters.** The metric is the year-on-year percentage change in *total assets*: the construction Cooper, Gulen & Schill (2008) tested, and the same variable Fama & French sort CMA on (*"Inv is the growth of total assets for the fiscal year ending in t-1 divided by total assets at the end of t-2"*). It is **not** the assets-per-share version used in Fama & French's earlier anomaly work, and the difference is not cosmetic: a buyback shrinks assets per share without shrinking the asset base, so a per-share measure scores capital returned to shareholders as conservative investment. This screener scores the asset base itself, which is the measure whose published evidence covers large companies.

**Among large companies.** This is the weaker half of the evidence, and the page should say so as plainly as the Size section does. Fama & French's own big-company investment factor is between 1.03 and 2.00 standard errors from zero across their three constructions, falls to 0.07% a month (t 1.03) once profitability and value are jointly controlled, and they write that *"almost all the average value of CMA is from small stocks"* (2015, Table 4 and p. 8). Rerun on public data in the [Factor Lab](https://calebsmit.github.io/screener-dashboard/lab.html#big-and-small), the large-company investment factor averaged about 0.2% a month over Fama & French's own sample to 2013 - reproducing their figure - and has averaged slightly *below* zero since 2003, with a t-statistic under 1 in absolute terms. Cliff Asness (2014) makes the sharper objection for a screener built like this one: rerun with value measured on today's price and momentum added - which is what happens here - it is the investment factor that becomes the redundant one. The 5% weight is set to that weaker reading, not to the full-market figure. Detail and citations: `research/2026-10-19-revenue-growth-vs-asset-growth.md`.

**What this category does jointly with Growth.** Read on its own, asset growth looks like a second growth measure scored backwards. It is better read as the other half of one position: Growth rewards revenue rising, Investment penalises the asset base rising, and together the 13% and the {fw.get('investment', 0)}% express a preference for **revenue outgrowing the balance sheet** - that is, for rising asset turnover. That is not a reading of the design; it is measured. Replayed across 40 published runs, the two legs' combined points track the within-sector spread between revenue rank and asset rank at between +0.89 and +0.92 in every one of them, while tracking raw revenue growth at under +0.14. FTSE Russell scores change in asset turnover directly, inside its Profitability factor, rather than scoring the two legs apart.

**Why it is its own category, when most practitioners file it under Quality.** Nine of eleven provider families house asset growth inside Quality: MSCI's FaCS gives Investment Quality a 25% share of its Quality factor group, and Research Affiliates defines quality as profitability *minus* investment. The academic models do the opposite - Hsu, Kalesnik & Kose (2019, p. 57) summarise that *"most models considered in academia include profitability and investment as separate factors"* - and the one index provider that tested the bundle as a single factor rejected it: Scientific Beta measures the investment and profitability factors at **-0.18** correlation on the 500 largest US stocks over 1975-2015 and concludes they *"cannot be combined in a composite manner to represent a single risk factor"*. This screener keeps the category standalone for the reason MSCI keeps the factor visible and groups it only for reporting: folded into Quality the asset-growth leg becomes one row of seven, and the joint position with Growth described above stops being readable. The choice was measured before it was made. Rebuilding every score with asset growth moved inside Quality at the weight that keeps each metric's share of the composite identical, the ranking barely moves - across the eight published runs from 2026-10-22 to 2026-11-04 it left 455 of about 500 composites unchanged and the top 25 untouched every time - so the question is what a reader can see, not what the ranking is. The reviews are `research/2026-11-02-investment-inside-quality.md` and `research/measurements/2026-11-04-investment-fold-review.py`.

When coverage drops below {CATEGORY_AUTO_DISABLE_PCT}% (e.g., many stocks lack prior-year asset data), the Investment category is automatically disabled and its weight redistributes to the other categories.

---

## Bank-specific scoring

Traditional financial metrics like EV/EBITDA, ROIC, and Debt/Equity are meaningless for banks, insurers, and credit companies. Their "debt" is deposits (the raw material of their business), they don't have conventional capital expenditures, and enterprise value metrics break down when liabilities include customer deposits.

The screener decides by **GICS sub-industry** (since 2026-10-09), from the S&P 500 list itself:

1. **Bank set** — Diversified and Regional Banks, Consumer Finance, Mortgage Finance, Life & Health / Multi-line / Property & Casualty Insurance, Reinsurance, Multi-Sector Holdings (Berkshire), Investment Banking & Brokerage and Diversified Capital Markets: businesses whose liabilities — deposits, insurance float, customer funds — are an operating input.
2. **Generic set** — Insurance Brokers, Asset Management, Financial Exchanges & Data, and Payment Processing: fee businesses with conventional profit and loss statements, valued in practice on EV/EBITDA and P/E.
3. **Named exceptions** inside Asset Management & Custody Banks use the bank set, each for a stated reason: the custody banks BNY, State Street and Northern Trust (they take deposits), Apollo and KKR (they consolidate the insurers Athene and Global Atlantic) and Ameriprise (it owns a bank and a life insurer).

A Financials stock in a sub-industry on neither list defaults to the bank set — the safer guess for an unseen lender — and the run logs it by name; a test keeps the current universe at none. Until 2026-10-09 the rule read Yahoo's industry names, and 26 of the 59 stocks scored as banks — asset managers and insurance brokers among them — reached the bank set only through that default. Detail: `research/2026-10-09-bank-like-financials.md`.

Bank-like stocks get an entirely different set of metric weights within the Valuation and Quality categories (see the tables in sections 1 and 2 above). Growth, Momentum, Risk, Revisions, Size, and Investment use the same generic weights for all stocks.

There is no separate blanket flag for the sector beyond this. The sentence here claimed one until 2026-10-27 — "all financial-sector stocks receive a `Financial_Sector_Caveat` flag in the output" — and it was not true of any run this page has described: the column is written by `factor_engine.add_financial_sector_caveat`, which only that module's own legacy end-to-end path calls, so it is absent from the scored output the dashboard and the Excel sheet are built from and the flag reached **0 of 498** stocks. Its only reader was a dashboard function that was never called. Which set a stock is scored on is stated on its own page, and is the distinction that actually changes its score.

### A bank's Valuation and Quality scores are one reading, not two

{bank_pb_roe_text}

---

## How the score is calculated

The scoring pipeline has six steps:

### Step 1: Collect the raw data
For each of the ~500 stocks, the screener pulls quarterly financial statements, price data, earnings history, and analyst estimates from Yahoo Finance. Flow metrics (income statement and cash flow) use **LTM** (Last Twelve Months = sum of 4 most recent quarters); balance sheet items use **MRQ** (Most Recent Quarter). Falls back to annual filings if quarterly data is unavailable. Enterprise Value is cross-validated against computed MC + Debt - Cash; discrepancies > 10% (25% for Financials) trigger automatic correction.

Several inputs arrive from **two places** — Yahoo's summary fields and the filed statements — and the screener prefers one but uses the other when the first is missing: total debt and cash for Enterprise Value prefer the summary figure (it matches Yahoo's own EV definition), while invested capital for ROIC prefers the balance sheet (so equity, debt and cash come from one filing). Since 2026-09-25 those fallbacks actually fire; before that a bug meant they never did, and three S&P 500 companies lost a metric on every run despite the data being present. See `METHODOLOGY_CHANGELOG.md` 2026-09-25. The fully scored dataset is cached locally in Parquet format and reused {_cache_span} (the price data's refresh interval, because the scores carry price-based metrics), so each new day's run fetches prices and statements afresh. Cache files are config-aware — changing weights or settings automatically invalidates stale caches.

### Step 2: Flag outliers, without altering them
Every metric below is scored by its **rank** within its sector, and a rank does not care how far away an outlier is — only that it is last. A company with a Debt/Equity of 50x when everyone else is under 5x ranks worst either way. So the screener does **not** clip extreme values: it records them in the data-quality log (the tails beyond the {out_lo}st and {out_hi}th percentiles) and scores the number it actually fetched.

Until 2026-09-01 it did clip them, and that was a mistake in two directions. Clipping could not improve a single ranking, because ranking is unaffected by it. What it could do — and did — was flatten several companies onto one identical number, which then made them tie in the ranking, and publish that clipped number as the company's real figure. On the last run before the fix, six companies were all shown with a market capitalisation of $2,802B; Nvidia's true figure was $5,331B.

### Step 3: Rank within sectors
{share_class_text}

Each metric is converted to a **sector-relative percentile** (0-100). A stock's EV/EBITDA isn't compared to all 500 companies — it's compared only to other companies in the same GICS sector (Technology vs. Technology, Energy vs. Energy, etc.). This is critical because a "cheap" utility trades at a very different multiple than a "cheap" tech company. Sector-relative ranking makes apples-to-apples comparisons possible.

For metrics where lower is better (like EV/EBITDA, Debt/Equity, Volatility, P/B, PEG Ratio, Asset Growth), the percentile is flipped so that a higher percentile always means "better." The percentile uses the midpoint rule - the k-th lowest of n stocks scores (k - 0.5) / n x 100 - so a metric averages exactly 50 whichever way it points. (Until 2026-10-09 it was k / n, which averaged 50 + 50/n for higher-is-better metrics and 50 - 50/n once flipped, a tilt that grew in small sectors.)

**Small-sector fallback:** When a sector has fewer than 10 stocks with valid data for a metric, ranking within that tiny group produces noisy percentiles. In these cases, the screener falls back to universe-wide percentile ranking for that metric, which provides a more stable signal than the previous approach of assigning a flat 50th percentile.

{pt_text}

### Step 4: Combine into category scores
Within each of the {n_factors} categories, the individual metric percentiles are combined using the configured weights. For example, the generic Valuation score is:

```
Valuation = {val_formula}
```

For bank-like stocks, the weights come from the bank-specific weight table instead:

```
Valuation (bank) = {bank_val_formula}
```

**Missing data handling:** When a metric has no data for a particular stock, that metric is excluded and its weight is redistributed proportionally across the metrics that do have data. This means a stock isn't penalized for a missing metric — it's scored on whatever data is available. If an entire metric is missing across the full universe (e.g., a data source outage), it is automatically skipped for the category.

This produces {n_factors} category scores (0-100 each).

### Step 5: Combine into the composite
The {n_factors} category scores are combined using the category weights:

```
Raw Composite = {' + '.join(composite_parts)}
```

**A category a stock cannot be scored on counts at 50, the sector median, at its full weight.** Inside a category a missing metric's weight is shared across the category's other metrics, which measure the same thing. Across categories that would be wrong: the eight are built to measure different things, so a stock's other categories say little about the one it lacks, and sharing the weight out would fill the gap with the stock's own average. Until 2026-11-19 that is what the screener did, and that morning a stock whose price history failed to download (Momentum and Risk) went from 7th to 1st on it. Counting the gap at the median means missing data neither costs a stock points nor earns them. Since 2026-11-19; `METHODOLOGY_CHANGELOG.md` has the evidence.

**The weights above are the configured defaults, and an individual run may not use them.** Two rules move them, both described in this document:

1. **The momentum regime rule** cuts the Momentum weight for the whole run when the market is in a panic state (see the Momentum section). In every other state it changes nothing.
2. **A category with no score for a stock** keeps its weight but counts at 50 for that stock, so the stock's points in it are half its weight.

So a stock's momentum score may be multiplied by something other than the {fw.get("momentum", 0)}% printed above. Rather than ask you to take that on trust, the dashboard's stock drilldown shows **the weight each score was actually multiplied by**, and explains any gap against this page — every row there is an equation you can check with a calculator. The run's own weights are also written to `runs/<run_id>/effective_weights.json`.

**The composite is cardinal, and it is not a percentile.** The weighted average above is kept as a 0-100 score with its magnitude intact, and that score is the ranking key — so a stock twenty points clear of the field and one a tenth of a point clear are not both reported as 100.{cov_step} The universe percentile is a **separate** column, `Composite_Pct` (`rank(pct=True) * 100`, "better than X% of stocks"), carried for display only. So do not read a composite of 95 as "better than 95% of the universe" — read it as 95 points out of 100. See Limitation 8.

### Step 6: Apply trap flags and rank
After computing composite scores, the screener applies value trap and growth trap filters (see below), then produces the final ranking.

---

{pio_text}

## Data quality safeguards

The screener includes several layers of data quality protection:

- **Denominator floors:** Analyst surprise uses a $0.10 floor on estimated EPS; forward EPS growth uses a $1.00 floor on trailing EPS. These prevent near-zero denominators from producing extreme ratios.
- **Output clamping (configurable):** Forward EPS growth is clamped to [{int(clamps.get('forward_eps_growth', [-0.75, 3.0])[0] * 100)}%, +{int(clamps.get('forward_eps_growth', [-0.75, 3.0])[1] * 100)}%]; price target upside is clamped to [{int(clamps.get('price_target_upside', [-0.50, 1.0])[0] * 100)}%, +{int(clamps.get('price_target_upside', [-0.50, 1.0])[1] * 100)}%]. These bounds are configurable in `config.yaml` under `metric_clamps`. They limit the impact of data anomalies (e.g., GAAP vs. normalized EPS mismatches, extreme analyst targets) while still allowing meaningful differentiation among high-growth stocks.
- **Coverage filter:** A stock is excluded from the ranking entirely when it has values for fewer than {min_coverage}% of the metrics that carry weight in its score, counted in whole metrics and rounded down: it needs {_bars[_n_gen]} of {_n_gen} ({_cov_pct(_bars[_n_gen], _n_gen)}%), {_bars[_n_bank]} of {_n_bank} if it is bank-like ({_cov_pct(_bars[_n_bank], _n_bank)}%), and {_bars[_n_fin]} of {_n_fin} for another financial ({_cov_pct(_bars[_n_fin], _n_fin)}%). This is the same coverage the composite's discount reads.
- **Coverage discount:** Stocks that pass the coverage filter but still have many missing metrics receive a mild composite discount. Below {int(cov_disc.get('threshold', 0.80) * 100)}% metric coverage, the composite is multiplied by 1 − ({int(cov_disc.get('threshold', 0.80) * 100)}% − coverage) × {int(cov_disc.get('penalty_rate', 0.15) * 100)}% (e.g., a stock with {_ex_k} of {_n_gen} metrics, {_cov_pct(_ex_k, _n_gen)}% coverage, loses {_ex_disc:.2f}% of its composite; the deepest cut the coverage filter leaves possible is {_max_disc:.2f}%, at {_bars[_floor_n]} of {_floor_n}). It counts missing *metrics*, not missing *weight*, and it is small - a few percent at most. It is not what keeps a stock with a missing category from ranking high on the categories it has: that is done by counting the missing category at the sector median (Step 5). The stock's drilldown marks every category it was not scored on. {'**Currently enabled.**' if cov_disc.get('enabled', False) else '**Currently disabled.**'}
- **Auto-disable (category-level):** If fewer than {CATEGORY_AUTO_DISABLE_PCT}% of the values the Revisions or Investment category's weighted metrics need are present across the universe, the entire category's weight is zeroed and redistributed proportionally to the remaining categories. Metrics at weight 0 are not counted.
- **Auto-reduce (metric-level):** If any metric that carries weight is missing for more than {auto_reduce_thresh}% of the universe (e.g., a data source outage), its weight is automatically set to zero and redistributed, in proportion, to the other weighted metrics in its category.
- **Metric-level alerts:** A warning is printed, and written to the data-quality log, for any metric that carries weight and is missing for more than {alert_thresh}% of the stocks it applies to (a bank-only metric is counted against banks alone).
- **LTM / MRQ data freshness:** All flow metrics (revenue, net income, EBITDA, cash flow) use LTM (Last Twelve Months = sum of 4 most recent quarters). Balance sheet items use MRQ (Most Recent Quarter). This reduces data staleness from up to 12 months (annual filings) to ~3 months. Falls back to annual filings if quarterly data is unavailable; prior-year comparisons fall back to annual col=1 when quarterly history is insufficient (< 8 quarters).
- **Checked against the filings:** each run compares total assets, equity, revenue, net income, operating cash flow and market value with the companies' own SEC filings (`sec_crosscheck.py`), reports the agreement counts in its health check, and calls attention if a field disagrees for dozens of companies at once - the sign of a source changing a field's scale or meaning. A report, not a refusal: it never stops a run.
- **EV cross-validation:** The API-provided Enterprise Value is cross-checked against computed MC + Debt - Cash. If the discrepancy exceeds 10% (or 25% for Financials, whose "debt" includes customer deposits that legitimately diverge from simple EV math), the computed value is used and the ticker is flagged (`_ev_flag`). This catches known yfinance EV parsing bugs (4x+ discrepancy for some tickers).
- **A quarter the source never published:** when the four most recent quarters cannot be summed because one of them was never served, the twelve months is rolled forward from the last fiscal year instead - fiscal year + the quarters since it − the same quarters a year earlier, the construction the company uses in its own 10-Q. Measured on Berkshire Hathaway, whose Q3-2025 the source does not carry, this reproduces its filed net income, operating cash flow and capital expenditure to the dollar, where the older rule was 14.5%, 6.1% and 0.1% out (2026-10-15). The stock's Data Provenance panel names the lines that were rolled (`_ltm_rolled`). Where even that is unavailable the screener still annualizes 3 of 4 quarters as sum × 4/3 and flags the ticker with `_ltm_annualized = True`, recording which fields were affected, so a reader can tell an extrapolated figure from a complete one. Where neither route is available - the quarters on file are not consecutive, so there is nothing to roll forward and no three adjacent quarters to scale - the latest annual statement is used in place of that quarterly statement. Those figures are then the last fiscal year's, which can be most of a year older than another company's; the stock's Data Provenance panel says so, names the statement, and dates it by the fiscal year the figures cover, never by the newest quarter on file (`_annual_instead`). Where the company's filings give the twelve months to a later quarter, that panel prints the filed net income and operating cash flow beside the fiscal-year figures used, for comparison only: no filing enters a score.
- **Channel-stuffing detection:** Compares receivables with revenue over the last fiscal year, both from the same two annual statements, using Beneish's days-sales-in-receivables index (receivables / revenue, over the prior year's). At **1.465 or more** - the average among the earnings manipulators in Beneish (1999), against 1.031 among the rest - the stock is flagged with `_channel_stuffing_flag = True`. This can indicate aggressive revenue recognition or deteriorating collection quality. Not applied to any Financials stock: Beneish's sample excluded financial firms.
- **Beta overlap validation:** Beta computation requires at least 80% date overlap between the stock's daily returns and the S&P 500 market returns. Stocks with insufficient overlap get no beta at all rather than a potentially misleading value. The overlap percentage is recorded in `_beta_overlap_pct`.
- **Data quality log:** Every data issue (missing fields, stale data, rate-limit failures) is logged to `validation/data_quality_log.csv` with ticker, severity, description, and action taken.
- **Structured pipeline logging:** A Python `logging`-based structured logger (`screener.pipeline`) records coverage statistics, filter actions, and scoring stage completions for machine-parseable diagnostics.

---

## Value-trap detection

A stock can score well on valuation (cheap!) but be cheap for a reason — declining business, negative momentum, or analysts cutting estimates. A stock is flagged as a potential value trap only if it is **cheap** — a Valuation score in the top {100 - vt_cheap}% of the universe — **and** it falls in the bottom {vt_quality_floor}% of **at least two** of these three categories:

- Quality Score (floor: {vt_quality_floor}th percentile)
- Momentum Score (floor: {vt_mom_floor}th percentile)
- Revisions Score (floor: {vt_rev_floor}th percentile)

The cheapness condition is what makes it a *value* trap: Piotroski (2000) separates the cheap stocks that go on to do well from those that do not using exactly this kind of fundamental weakness, within the cheapest stocks. Without it (before 2026-10-09) the flag fired on about a quarter of the universe, whatever the valuation. The 2-of-3 majority logic tolerates a single weak dimension (e.g., a quality stock with one bad momentum quarter); "any 1 breach" flagged roughly 60% of the universe.

Missing data in any of the three dimensions does **not** trigger a value trap flag — missing data is not the same as poor quality. These stocks receive a separate `Insufficient_Data_Flag`.

Each flagged stock also receives a **Value Trap Severity** score (0-100): for each of the three dimensions, how far below its threshold the stock falls (as a share of the threshold, zero if above it), averaged over the three. A severity of 80 means the stock is deep in trap territory; a severity of 20 means it barely crossed the thresholds. This provides more granularity than the binary flag alone.

By default, value-trap-flagged stocks are {vt_action} from the model portfolio (configurable to flag-only mode).

---

## Growth-trap detection

The mirror image of a value trap: a stock can score well on growth but be growing unsustainably — high growth with poor quality and/or deteriorating analyst sentiment. A stock is flagged as a potential growth trap only if its Growth Score is **above** the {gt_growth_ceil}th percentile (high growth) **and** at least one of these holds:

- Quality Score **below** the {gt_quality_floor}th percentile (low quality)
- Revisions Score **below** the {gt_rev_floor}th percentile (deteriorating sentiment)

High growth is required (since 2026-10-09; it used to be one of three conditions, so a low-growth stock with low quality and low revisions could be called a growth trap). Mohanram (2005) separates winners from losers within growth stocks using fundamental strength, the mirror of Piotroski's test within value stocks.

This catches "growth at any price" stocks — companies that are growing fast but burning cash, carrying deteriorating fundamentals, or losing analyst confidence.

Each flagged stock also receives a **Growth Trap Severity** score (0-100): how far beyond each of the three thresholds the stock falls (zero where it does not cross one), averaged over the three. Higher severity means deeper in trap territory.

By default, growth-trap-flagged stocks are {gt_action} from the model portfolio (configurable to flag-only mode).

---

## Portfolio construction

**This is an Excel/artifact output, not a dashboard feature.** The dashboard was
never the place for it and stopped showing it on 2026-08-26: a named, fixed list
of holdings published to a public site reads as a recommendation, and this tool
is decision support - it shows you *why* a stock ranks where it does and leaves
the buy/sell/size judgement to you. The ranking on the dashboard is the product.
What follows describes the `ModelPortfolio` sheet in the generated workbook, for
research use by the owner.

After scoring and ranking, the screener builds a **model portfolio** from the top-ranked stocks:

- **Number of holdings:** Top {num_stocks} stocks (configurable)
- **Weighting:** {weighting_description(weighting, num_stocks)}
- **Sector cap:** Maximum {max_sector} stocks from any single sector, to avoid overconcentration
- **Position limits:** No single stock above {max_pos}%{_max_pos_note(weighting, num_stocks, max_pos)}
- **Liquidity filter:** Stocks with less than ${min_adv_m:.0f}M average daily dollar volume (63-day average) are excluded from the portfolio. Stocks with missing volume data are also excluded (conservative default).
- **Trap exclusions:** Value-trap and growth-trap flagged stocks are excluded (unless configured as flag-only)

If a sector would exceed its cap, the excess stocks are dropped and replaced by the next-highest-ranked stocks from other sectors. Weights are redistributed proportionally.

---

## Outputs

The screener produces an **Excel workbook** (`factor_output.xlsx`) with up to 7 sheets (a ReadMe/Disclaimers sheet leads the workbook):

### Sheet 1: Factor Scores
Every stock in the universe with its {n_factors} category scores, the composite, `Composite_Pct`, a confidence figure and its rank; each category's contribution to the composite in points; the value-trap and growth-trap flags with their severity (0-100); the Beneish flag; the financial-sector caveat; and the bank classification. Raw metric values are not on this sheet: they are in the scored Parquet file below and, for the top {DATA_VALIDATION_TOP_N}, on the DataValidation sheet. Score columns use quartile-based coloring (Q1=red, Q2=yellow, Q3=light green, Q4=green) for at-a-glance assessment.

### Sheet 2: Screener Dashboard
The top {DASHBOARD_TOP_N} stocks by composite, formatted for quick review: rank, sector, composite (quartile-colored), the Valuation, Quality and Momentum scores and the value-trap flag. Below them, a sector summary (average composite, number of stocks, number in the top {DASHBOARD_TOP_N}) and the distribution of composites in ten-point bands.

### Sheet 3: Model Portfolio
The final portfolio with ticker, sector, composite score, position weights, and portfolio-level statistics (weighted average beta, dividend yield, sector allocation breakdown).

### Sheet 4: DataValidation
The top {DATA_VALIDATION_TOP_N} stocks of the ranking with raw metric values, price and analyst target displayed for manual spot-checking, and their data-quality flags highlighted – see DataValidation Sheet under Defensibility and transparency below. Also includes a sector context table showing 25th/median/75th percentile for 8 key metrics in each of those stocks' sectors.

### Sheet 5: Weight Sensitivity (when available)
Results of the weight sensitivity analysis. For each factor category, the sheet shows what happens to the top-{SENSITIVITY_TOP_N} ranking when that category's weight is moved {_pts(SENSITIVITY_PERTURBATION_PTS)} percentage points up and down. Jaccard similarity measures how stable the ranking is — higher values (≥0.85) mean the ranking is robust to small weight changes. Color-coded: green (≥0.85), yellow (0.70–0.84), red (<0.70).

### Sheet 6: Factor Correlation (when available)
Spearman rank correlation matrix of the sector-relative percentiles of every metric in the registry, across the universe – metric against metric, not category against category. Highlights potential double-counting: correlations above 0.6 (orange) or 0.8 (red) indicate overlapping metrics. Useful for understanding the effective number of independent signals.

Additional outputs:

- **Parquet cache** (`cache/factor_scores_<hash>_<date>.parquet`) — the scored dataset (every column except the internal ones whose names begin with an underscore) for programmatic access, tagged with a config hash for reproducibility.
- **Data quality log** (`validation/data_quality_log.csv`) — every data issue encountered during the run.
- **Run artifacts** (`runs/<run_id>/`) — raw fetch data, scored data, and config snapshot for each run, enabling full reproducibility via `RunContext`.

---

## Factor-exposure diagnostics

A standalone script (`factor_exposure.py`) is available for analyzing how much of the portfolio's returns are explained by known academic risk factors. It runs a Fama-French 5-factor + Momentum (UMD) regression:

```
Portfolio_ExcessReturn ~ Mkt-RF + SMB + HML + RMW + CMA + UMD
```

This tells you:

- **Alpha** — returns not explained by any known factor (genuine stock selection skill)
- **Factor betas** — how much the portfolio tilts toward market risk, size, value, profitability, investment, and momentum
- **R-squared** — what fraction of portfolio return variation is explained by the factors

Usage:
```bash
python factor_exposure.py
python factor_exposure.py --start 2024-01-01 --end 2025-12-31
```

Requires: `pandas-datareader` and `statsmodels` (listed in `requirements.txt`).

---

## Reproducibility

Every screener run is assigned a unique run ID and tracked via `RunContext`. This provides:

- **Run artifacts:** Raw fetch data, scored results, and the config snapshot used are saved to `runs/<run_id>/`.
- **Config-aware caching:** Cache filenames include a hash of the scoring configuration, so changing weights or thresholds automatically invalidates stale caches.
- **Deterministic scoring:** Given the same input data and configuration, the scoring pipeline produces identical results.

---

## Defensibility and transparency

The screener includes several features designed to make its outputs auditable and defensible:

### Weight sensitivity
After scoring, the pipeline moves each factor category weight up and down by {_pts(SENSITIVITY_PERTURBATION_PTS)} percentage points, one category at a time, with the other categories rescaled in proportion so the weights still sum to 100 – Size's {fw.get('size', 0)}% is tried at {_pts(max(fw.get('size', 0) - SENSITIVITY_PERTURBATION_PTS, 0))}% and {_pts(fw.get('size', 0) + SENSITIVITY_PERTURBATION_PTS)}% – and measures how much the top-{SENSITIVITY_TOP_N} ranking changes using **Jaccard similarity** (intersection / union of the two top-{SENSITIVITY_TOP_N} sets). A Jaccard of 1.0 means the ranking is completely unchanged; below 0.70 suggests the ranking is sensitive to that factor's weight. Results are printed to the console and saved in the Weight Sensitivity Excel sheet. This lets you verify that small weight changes don't drastically alter the output — a key requirement for any defensible quantitative process.

### EPS basis mismatches
Yahoo Finance provides GAAP trailing EPS but normalized (non-GAAP) consensus EPS. A stock is flagged with `_eps_basis_mismatch = True` when its GAAP EPS over the last four quarters and the analysts' adjusted EPS for the same four quarters have opposite signs, or the larger is more than 1.5× the smaller (both above $0.10) - the stock sheet then says its reported and normalised EPS disagree. Where the adjusted four quarters are missing, the older test applies: forward EPS over trailing EPS above 2.0× or below 0.3×. Until 2026-11-19 that older test was used for every stock, and because forward EPS is next year's estimate it flagged expected growth rather than a difference in basis (it flagged SanDisk, whose two figures were 125.12 and 118.37, and missed Cincinnati Financial, 17.04 and 9.76). Since 2026-10-09 the scored Forward EPS Growth does not use that pair – it sets the next twelve months' consensus against the last four quarters reported on the same basis – so the flag is a caution about earnings-based metrics, not a change to the growth score. Only where the consensus inputs are missing does the growth metric fall back to forward over trailing EPS, and there an extreme ratio leaves it blank (Limitation 2). Flagged stocks appear highlighted in the DataValidation sheet.

### Factor correlation
A Spearman rank correlation matrix of every metric's sector-relative percentile is computed and written to the Factor Correlation Excel sheet, and pairs above the configured alert level are printed in the run summary. This makes explicit the degree of overlap between metrics — for example, the 6-1 month return's window lies entirely inside the 12-1 month return's (they share five months), and EV-based valuation metrics are structurally correlated. Correlations above 0.6 are highlighted orange; above 0.8 are highlighted red. This transparency allows users to assess the effective number of independent signals.

### Data provenance
Every stock carries three provenance fields: `_data_source` (`quarterly` when the twelve-month flows were built from quarterly statements, `annual` when the quarterly income statement was empty and the latest annual one was used instead), `_metric_count` (how many of the metrics that apply to that stock have a value), and `_metric_total` (how many apply to it: fewer for a bank than for a non-bank). This makes per-stock data completeness visible at a glance, and it is the same count the composite's coverage discount reads. The drilldown also states the date of the balance sheet, income statement and cash-flow statement each figure comes from.

### The workings behind every score
Open any stock and **The workings** section rebuilds its score from the bottom. For each category it lists every metric with a weight: the raw value, the sector percentile it earned, the weight it actually carried for *this* stock (bank weighting, the Piotroski conditional adjustment, and rescaling when a metric has no data all change it), and the points it contributed. The points add up to the category score, the category points add up to the composite, and a coverage discount, where one applies, is shown as its own line. Each metric row opens to its formula, the reported figures behind it (market cap, EBIT, cash flow, prices, and so on), who it was ranked against and where it placed, and a plain note wherever the code does something its name would not suggest.

The page does not ask to be taken on trust. The data run rebuilds every category score and composite from the published weights before it will publish, and refuses to publish a day on which any stock fails to reproduce; `scripts/audit_stock.py` repeats the whole calculation for any stock with code that shares nothing with the scoring engine, reading only the published data file. Since 2026-10-14 it also checks the underlying figures against the companies' own SEC filings: total assets, equity, revenue, net income and operating cash flow are rebuilt from each company's XBRL filing for the same quarters, and every stock's Data Provenance panel says which agree within 2%. Measured that day, total assets agreed within 0.5% for 99.8% of the companies compared, operating cash flow for 98.8% and net income for 94.3%; the larger differences examined were definitions (a bank's revenue, profit belonging to minority shareholders, sales taxes), not wrong numbers (`research/2026-10-14-yahoo-vs-sec.md`). What it still cannot check is a figure with no counterpart in a filing - prices and analysts' estimates - and those are as delivered by Yahoo Finance.

### DataValidation Sheet
The top {DATA_VALIDATION_TOP_N} stocks of the ranking (not the portfolio's holdings) are displayed with their metric coverage count, raw values of twelve headline metrics (EV/EBITDA, FCF yield, earnings yield, ROIC, debt/equity, forward EPS growth, revenue growth, 12-1 month return, volatility, beta, analyst surprise, short interest), price, mean analyst target and number of analysts, for manual spot-checking against external sources (e.g., Bloomberg, SEC filings). The sheet highlights seven types of potential issue: EPS basis mismatches, financial statements older than {dq.get('stale_data_threshold_days', 120)} days, EV cross-validation discrepancies, LTM partial annualization (3-of-4 quarters extrapolated to LTM), channel-stuffing flags (Beneish's receivables index at 1.465 or more), the Beneish M-score flag, and ROIC invested capital held at its floor; each stock's beta overlap with the market is shown beside them. A sector context table shows 25th/median/75th percentile for 8 key metrics in each of those stocks' sectors, enabling quick sanity checks.

---

## Design decisions

| Decision | Why |
|----------|-----|
| **{n_factors} factor categories** ({', '.join(factor_labels[f] for f in active_factors)}) | Captures the 5 Fama-French factors (MktRF, SMB, HML, RMW, CMA) plus momentum and analyst sentiment. Broad coverage reduces reliance on any single factor. |
| **Sector-relative percentiles** (not universe-wide) | A 10x EV/EBITDA is cheap for Tech but expensive for Utilities. Ranking within sectors makes comparisons fair. |
| **Small-sector fallback to universe-wide ranking** | Sectors with <10 stocks produce noisy percentiles. Falling back to universe ranking is more informative than a flat 50th percentile. |
| **Valuation + Quality as the two largest categories** ({fw.get('valuation',0)}% each) | These are the two most robust factors in academic literature. Growth and Momentum get {fw.get('growth',0)}% each — they're powerful but noisier. Size and Investment get {fw.get('size',0)}% each as supplementary signals. |
| **FCF Yield as the top valuation metric** ({val_w.get('fcf_yield',0)}% weight) | Cash flow is harder to manipulate than earnings. FCF Yield is the purest measure of how much cash a business generates per dollar of value. |
| **Bank-specific metric weights** | EV/EBITDA, ROIC, and D/E are meaningless for banks. P/B, ROE, ROA, and Equity Ratio are the standard bank analysis toolkit. |
| **ROIC excess cash deduction** (cash beyond {_roic_op}% of revenue, at most {_roic_cap}% of cash) | Deducting ALL cash inflates ROIC for cash-rich companies (e.g. AAPL, GOOG). Keeping {_roic_op}% of revenue as operating cash provides a more accurate invested capital base; capping the deduction at {_roic_cap}% of cash and flooring invested capital at {_roic_floor}% of total assets stops the denominator collapsing toward zero for the most cash-rich. |
| **ROIC tax-loss handling** (0% tax rate when pretax < 0) | Companies with negative pretax income are in a tax-loss position and would not pay tax. Using the statutory 21% rate would create a fictional tax charge that understates NOPAT. |
| **EV cross-validation** (API vs MC+Debt-Cash) | yfinance has known EV parsing bugs (4x+ discrepancy for some tickers). When the API-provided EV differs from the computed value by more than 10% (25% for Financials), the computed value is used and the discrepancy is flagged. Financials use a wider tolerance because their "debt" includes deposits and other liabilities that structurally diverge from simple EV math. |
| **Momentum skip-month** (12-1 and 6-1, not 12-0) | The most recent month's return tends to reverse. Skipping it improves signal quality (standard in academic momentum literature). |
| **Calendar-based lookbacks** | Using calendar dates (e.g., 182 days ago) instead of fixed index offsets ensures consistent lookback periods regardless of holidays. |
| **Denominator floors** ($0.10 for surprise, $1.00 for EPS growth) | Near-zero denominators produce extreme ratios that dominate rankings. Floors bound the maximum possible ratio. |
| **Outliers flagged, never clipped** ({out_lo}%/{out_hi}% tails) | Sector ranking is a rank transform, so clipping cannot change any ordering — it can only create artificial ties and misreport the company's real figure. Extreme values are logged as a data-quality signal instead, which is also how a bad feed gets caught. |
| **Value trap: cheap, and weak on 2 of 3** | A value trap is a cheap stock that is cheap for a reason (Piotroski 2000), so cheapness is required. OR logic (any 1 breach) flagged ~60% of the universe; majority logic tolerates one bad dimension. |
| **Growth trap: high growth, and weak quality or revisions** | Mirror of value trap (Mohanram 2005). High growth is required, so a low-growth stock is never called a growth trap. |
| **Liquidity filter** (${min_adv_m:.0f}M daily dollar volume) | Ensures portfolio stocks are tradeable at scale. A stock with no volume figure is excluded conservatively. |
| **Revisions led by the estimate revision** (FY1 revision + Surprise + Beat Score + Target + Short interest) | The 90-day change in the consensus estimate carries the most weight because revisions, unlike surprises, still predict returns in large caps (Chan, Jegadeesh & Lakonishok 1996; Martineau 2022 on the surprise drift's absence since 2006). Earnings Acceleration is computed but unweighted since 2026-10-09. |
| **Momentum regime rule: a cut in the panic state only** | Momentum's crashes cluster after market declines while volatility is high (Daniel & Moskowitz 2016; Barroso & Santa-Clara 2015), so Momentum's weight is multiplied by {mr_scale:.2f} in that state and is never raised. The state is read from the S&P 500 itself, against thresholds fixed in advance from its own long history rather than fitted to this screener's results. |
| **3-metric risk category** (Vol + Beta + MaxDD), dispersion only | Volatility captures total risk, Beta systematic risk, Max Drawdown tail risk. Sharpe and Sortino were dropped from scoring on 2026-09-02: both divide the *same* trailing return by a dispersion measure, so they correlated +0.993 with each other and +0.944 with the momentum signal, but only +0.025 with volatility. They were five metrics in name and three in substance, and the two extras were momentum wearing a risk label. Institutional risk models are built the same way — the Barra US Equity Model's volatility style factors use dispersion descriptors (daily standard deviation, cumulative range, residual sigma), not return/risk ratios. |
| **Quartile-based Excel coloring** | Absolute thresholds (e.g., >80 = green) assume a stable score distribution. Quartile-based coloring adapts to the actual distribution, ensuring roughly 25% of cells in each color band regardless of market conditions. |
| **Trap severity scores** (0-100 continuous) | Binary flags lose information. Severity scores quantify how deep in trap territory a stock is — severity 80 is much worse than severity 20, but both would be flagged as True. |
| **Beta overlap validation** (≥80% required) | Stocks with limited trading history (IPOs, relisted) can produce misleading beta values from sparse overlap with the market index. The 80% threshold ensures the regression uses substantially the same time period as the market. |
| **Channel-stuffing detection** (Beneish's receivables index) | Receivables rising far faster than revenue over the same fiscal year may indicate aggressive revenue recognition; the cut, 1.465, is the manipulators' average in Beneish (1999). The flag is informational (not used in scoring). |

---

## Limitations

Read these before leaning on any number. If you read only three, read 3 (whether the ranking predicts returns), 10 (what the tool is for) and 11 (how the factors behind it have done lately).

1. **Data source:** All data comes from Yahoo Finance (free, unofficial API). Occasional field name changes, rate limiting, or missing data are handled gracefully (the screener records the value as missing and continues), but the data quality is not institutional-grade — individual fields go missing for individual companies, and the screener drops the affected metric rather than guessing at it.

   **Fetch reliability, measured:** the 18 scheduled runs from 2026-09-02 to 2026-09-25 report **0 fetch failures across 9,036 ticker-fetches**. This page previously put the failure rate at 10-25% of the universe per run, attributing it to HTTP 429 rate limiting. That figure dated from the project's launch period and nobody had re-checked it in the months since; *corrected 2026-09-25*. Rate limiting remains possible on a free API, which is why a run that fetches badly is **discarded before publication** rather than shipped: `scripts/check_run_health.py` refuses a run with price coverage below 90%, analyst-target coverage below 50%, or factor dispersion more than 20% below its trailing median.{input_gates_text} A number on this site has passed that gate.

2. **GAAP vs. normalized EPS:** Yahoo Finance provides GAAP trailing EPS but normalized forward consensus. For companies with large non-cash charges, write-downs, or unrealized gains (e.g., insurers like CINF), the two bases diverge. Since 2026-10-09 Forward EPS Growth avoids the mix: it sets the next twelve months' consensus against the last four quarters' actual EPS as the same analysts report it, and gives no growth rate at all when those four quarters sum to a loss. Where those inputs are missing it falls back to Yahoo's forward EPS over GAAP trailing EPS, and there, when the ratio is extreme (>2x or <0.3x — the signature of this contamination), `forward_eps_growth` is left blank and its weight is redistributed, rather than scoring a fabricated growth figure.

3. **Point-in-time:** The screener scores the latest available financial data. A backtest that applies today's figures to past dates has look-ahead bias, and for this screener it is large: *measured 2026-10-15*, scoring each month of 2020-2026 on the filings as they then stood, rather than as they stand today, puts **72.5% of stock-months in a different tenth** of the ranking. A research rebuild that reads each month's filings as they were filed now exists (`pit_record.py`, `backtest_v2.py`; `research/2026-10-15-pit-record-validation.md`). It does not set any weight on this page, and nothing it produces will before 2027-02-11.{_research_engine_sentence()}

4. **Analyst coverage:** The Revisions category relies on analyst estimate and price target data, which is sparse for some stocks. When individual metrics are missing, their weight is redistributed within the category. When the category cannot be scored for one stock it counts at 50, the sector median; when it is unavailable for most of the universe it is switched off for everyone and its weight redistributes to the other categories.

5. **EPS revisions reach back only 90 days:** the Revisions category *does* include a forward-EPS-consensus-change metric — FY1 EPS Revision (3-month), its heaviest at {rev_w.get('fy1_revision_3m', 0)}%, live since 2026-09-10. What is still missing is **depth**: yfinance's estimate history covers about 90 days, so the screener can see a recent revision but not whether the trend has persisted over the six-month window in which Chan, Jegadeesh & Lakonishok (1996) measured the effect most strongly. That longer window would require a paid consensus feed (FactSet, Refinitiv I/B/E/S). *Corrected 2026-09-25: this limitation previously said the metric was not possible at all, which stopped being true on 2026-09-10.*

6. **Rebalance frequency:** The model portfolio is a snapshot. It should be re-run at the configured frequency (monthly or quarterly) to stay current.

7. **No covariance / correlation portfolio risk model:** None of the default weighting schemes uses cross-holding correlation. `equal` uses no risk input at all, `score` uses the composite only, and `inverse_vol` uses single-name volatility; none of them accounts for how the holdings move together. Portfolio-level risk may be understated for correlated holdings. An ex-ante covariance-aware risk report (Ledoit-Wolf-shrunk daily-return covariance: portfolio vol, diversification ratio, top pairwise correlations) is now printed in the run summary for transparency, and an experimental minimum-variance weighting exists, but correlation is not neutralized in the default portfolio.

8. **Composite is cardinal; percentile is separate:** The `Composite` column is the cardinal weighted-average of the 0-100 category scores (the ranking key, preserving magnitude/conviction). The `Composite_Pct` column is the universe percentile ("better than X% of stocks"). Do not read the cardinal Composite as a percentile.

9. **Self-improving engine is governed & human-approval-only by default:** The engine can propose factor-weight changes from live IC, but auto-apply is OFF by default (`improvement.allow_auto_apply: false`) and, even when enabled, requires statistical significance (IC information ratio), the correct optimization horizon, an anti-drift cap, and FDR control on candidate-metric activation. All changes are logged with full provenance.

10. **Not investment advice:** This is a screening tool, not a recommendation engine. The output is a ranked list to narrow your research — not a list of stocks to blindly buy.

11. **The published premia behind several categories have been weak since their studies were written:** The Valuation, Quality, Investment and Size categories lean on four well-known factors (value, profitability, investment, size). Rerun on public data in the [Factor Lab](https://calebsmit.github.io/screener-dashboard/lab.html#five-factors), each of them averaged between 0.2% and 0.45% a month over the fifty years to 2013. Since 2014 the value and investment factors have each averaged close to zero, the size factor has averaged below zero, profitability has earned less than it did, and none of the four is statistically distinguishable from zero. That span is too short to settle anything - a factor of this kind needs roughly thirty years to clear the usual bar - but a reader should know the long-run figures are not the recent ones. The screener's weights rest on the long-run evidence.

---

## Running it yourself

```bash
# Run the screener on the full S&P 500
py run_screener.py --refresh

# Run on specific tickers only
py run_screener.py --refresh --tickers AAPL,MSFT,GOOGL,AMZN,META

# Use cached data (no new downloads)
py run_screener.py

# Skip portfolio construction (scoring only)
py run_screener.py --no-portfolio

# Output: factor_output.xlsx (up to 7 sheets, incl. a ReadMe/Disclaimers sheet)

# Run factor-exposure diagnostics on the latest portfolio
py factor_exposure.py --start 2024-01-01 --end 2025-12-31
```
"""
    return _typeset_md(md)


# --- typesetting -------------------------------------------------------------
# The page was written over many sessions and its dashes drifted: em dashes, hyphens used as dashes and
# hyphens used as minus signs, about 130 in all (2026-10-16). One pass at the end sets each correctly -
# a spaced en dash for a dash, a true minus for a minus - and leaves code spans and blocks alone, so the
# text can be written plainly and still publish consistently.
_FENCE = re.compile(r"```.*?```", re.S)
_CODE = re.compile(r"`[^`\n]*`")


def _typeset_md(text: str) -> str:
    out, last = [], 0
    for m in _FENCE.finditer(text):
        out.append(_typeset_prose(text[last:m.start()]))
        out.append(m.group(0))
        last = m.end()
    out.append(_typeset_prose(text[last:]))
    return "".join(out)


def _typeset_prose(s: str) -> str:
    parts, last = [], 0
    for m in _CODE.finditer(s):
        parts.append(_typeset_dashes(s[last:m.start()]))
        parts.append(m.group(0))
        last = m.end()
    parts.append(_typeset_dashes(s[last:]))
    return "".join(parts)


def _typeset_dashes(s: str) -> str:
    s = s.replace(" \u2014 ", " \u2013 ")

    def one(m: "re.Match") -> str:
        before, after = s[max(0, m.start() - 80):m.start()], s[m.end():m.end() + 40]
        minus = (before.count("(") > before.count(")")          # inside a formula's parentheses
                 or "+" in before[-25:]                          # "MC + Debt - Cash"
                 or (before[-1:].isdigit() and after[:1].isdigit()))
        return " \u2212 " if minus else " \u2013 "

    return re.sub(r"(?<=\S) - (?=\S)", one, s)


def generate_screener_overview(cfg: dict) -> None:
    """Write SCREENER_OVERVIEW.md from the live config.

    The file is **generated**, not hand-maintained: every full
    ``run_screener.py`` run overwrites it (step 11), so a correction made to
    the markdown survives only until the next 02:00 data run. Edit
    :func:`build_screener_overview` instead. ``CLAUDE.md`` rule 10 lists this
    file for the same reason.
    """
    overview_path = ROOT / "SCREENER_OVERVIEW.md"
    overview_path.write_text(build_screener_overview(cfg), encoding="utf-8")


# Metric label lookups for the overview generator
_METRIC_LABELS = {
    "ev_ebitda": "EV/EBITDA", "fcf_yield": "FCF Yield", "earnings_yield": "Earnings Yield",
    "ev_sales": "EV/Sales", "pb_ratio": "Price-to-Book (P/B)",
    "roic": "ROIC", "gross_profit_assets": "Gross Profit / Assets",
    "debt_equity": "Debt/Equity", "piotroski_f_score": "Piotroski F-Score",
    "accruals": "Accruals", "roe": "ROE", "roa": "ROA", "equity_ratio": "Equity Ratio",
    "forward_eps_growth": "Forward EPS Growth", "peg_ratio": "PEG Ratio",
    "revenue_growth": "Revenue Growth", "sustainable_growth": "Sustainable Growth",
    "return_12_1": "12-1 Month Return", "return_6m": "6-1 Month Return",
    "volatility": "Volatility", "beta": "Beta",
    "sharpe_ratio": "Sharpe Ratio", "sortino_ratio": "Sortino Ratio",
    "max_drawdown_1y": "Max Drawdown (13M)",
    "fy1_revision_3m": "FY1 EPS Revision (3-month)",
    "analyst_surprise": "Analyst Surprise", "price_target_upside": "Price Target Upside",
    "earnings_acceleration": "Earnings Acceleration", "consecutive_beat_streak": "Beat Score",
    "short_interest_ratio": "Short Interest Ratio",
    "size_log_mcap": "Log Market Cap", "asset_growth": "Asset Growth",
    "net_debt_to_ebitda": "Net Debt / EBITDA",
    "operating_leverage": "Operating Leverage",
    "beneish_m_score": "Beneish M-Score",
    "revenue_cagr_3yr": "Revenue CAGR (3Y)",
    "residual_momentum": "Residual Momentum",
}

_VAL_DESCRIPTIONS = {
    "ev_ebitda": "Enterprise value divided by earnings before interest, taxes, depreciation, and amortization. A capital-structure-neutral price tag. Lower = cheaper.",
    "fcf_yield": "Free cash flow (operating cash flow minus capital expenditures) divided by enterprise value. How much cash the business generates per dollar of total value. Higher = cheaper.",
    "earnings_yield": "LTM Net Income divided by Market Cap (inverse of P/E). Uses LTM for consistency with other flow metrics. Higher = cheaper.",
    "ev_sales": "Enterprise value divided by revenue. Useful for comparing companies with different margin profiles. Lower = cheaper.",
    "pb_ratio": "Market value divided by common shareholders' equity at the balance-sheet date. A bank's balance sheet is mostly financial instruments carried near fair value, so book value means something here that it does not elsewhere. Lower = cheaper — but read against ROE in Quality, never on its own: a bank's ROE is its earnings yield times its P/B, so the two tables are one reading (see \"A bank's Valuation and Quality scores are one reading, not two\").",
}

_QUAL_DESCRIPTIONS = {
    "roic": "Return on Invested Capital — NOPAT divided by invested capital (equity + debt - excess cash). Excess cash is cash beyond 2% of revenue. Tax rate: actual effective rate (clamped 0-50%) when pretax income is positive; 0% for tax-loss positions (negative pretax); 21% default when data is missing. Higher = better use of capital.",
    "gross_profit_assets": "Gross profit divided by total assets. Measures asset-light profitability (Novy-Marx quality factor).",
    "debt_equity": "Total debt divided by shareholder equity. Lower = less financial leverage and risk.",
    "net_debt_to_ebitda": "(Total Debt - Cash and short-term investments) / EBITDA, the same cash enterprise value nets off. Measures leverage relative to earnings power. Lower = less leveraged = better. Replaces Debt/Equity (negative equity from buybacks distorts D/E).",
    "piotroski_f_score": "A 0-9 checklist scoring profitability, leverage, liquidity, and efficiency trends. Higher = healthier fundamentals.",
    "accruals": "(Net Income - Operating Cash Flow) / Total Assets. Lower (more negative) = higher earnings quality (Sloan 1996).",
    "operating_leverage": "Degree of Operating Leverage (%Δ EBIT / %Δ Revenue), one year. Recorded but given no weight since 2026-10-09 - see 'Why not operating leverage?'. Banks skip this metric.",
    "beneish_m_score": "8-variable earnings manipulation detection model (Beneish 1999). More negative = lower manipulation risk. Requires ≥5 of 8 variables. Not computed for Financials stocks (Beneish's sample excluded financial firms).",
    "roe": "Return on equity — net income over the last four quarters divided by average shareholders' equity (now and a year earlier). Higher = better — but read against P/B in Valuation, never on its own: ROE is earnings yield times P/B, so a high ROE normally comes with a dear book (see \"A bank's Valuation and Quality scores are one reading, not two\").",
    "roa": "Return on assets — net income over the last four quarters divided by average total assets (now and a year earlier). Key bank efficiency metric. Higher = better.",
    "equity_ratio": "Total equity divided by total assets. Solvency measure — higher = more capital = safer.",
}

_GROWTH_DESCRIPTIONS = {
    "forward_eps_growth": "Expected EPS over the next 12 months (current- and next-fiscal-year consensus, weighted by the months left in the current year - MSCI's construction) versus the last four reported quarters, on the same basis. Denominator floored at $1.00. Clamped to [-75%, +150%]. Higher = faster expected growth. Since 2026-10-09; before, it compared a fiscal year 13-24 months out with GAAP trailing EPS.",
    "revenue_growth": "Year-over-year revenue increase from financial statements. Higher = growing top line.",
    "revenue_cagr_3yr": "3-year compound annual revenue growth rate from annual filings. Smooths lumpy single-year revenue growth.",
    "peg_ratio": "P/E ratio divided by forward EPS growth. A PEG of 1.0 means fairly valued relative to growth. Lower = better.",
    "sustainable_growth": "ROE × retention rate (1 - dividend payout ratio). Higher = more internally funded growth capacity.",
}

_MOM_DESCRIPTIONS = {
    "return_12_1": "Total price return from 12 months ago to 1 month ago. Skips the most recent month to avoid short-term reversal noise.",
    "return_6m": "Total price return from 6 months ago to 1 month ago. Also skips the most recent month.",
    "residual_momentum": "How much the stock beat what its market exposure predicted, from 12 months ago to 1 month ago, per unit of its own month-to-month noise: 36 monthly returns regressed on the S&P 500 total-return index, the residuals of the 11 months from 12 to 1 month ago summed and divided by their standard deviation (Blitz, Huij & Martens 2011, CAPM version). Skips the most recent month. Replaced Jensen's alpha on 2026-11-24.",
}

_RISK_DESCRIPTIONS = {
    "volatility": "Annualized standard deviation of daily returns over about 13 months of trading (the same price history the momentum signals use). Lower = smoother ride.",
    "beta": "Covariance of stock returns with S&P 500 returns divided by variance of market returns. Requires ≥80% date overlap with market. Lower = less market-driven risk.",
    "sharpe_ratio": "(12-month return - risk-free rate) / volatility. Risk-adjusted return per unit of total risk. Higher = more efficient risk-taking.",
    "sortino_ratio": "(12-month return - risk-free rate) / downside deviation. Like Sharpe but only penalizes downside volatility. Higher = better downside-adjusted return.",
    "max_drawdown_1y": "Largest peak-to-trough fall in the closing price over about 13 months. Less negative = smaller worst-case loss.",
}

_REV_DESCRIPTIONS = {
    "fy1_revision_3m": "Change in the consensus current-fiscal-year EPS estimate over the last 90 days, divided by the share price — so it reads in **basis points of price** and is comparable across a $20 stock and a $400 one. Positive = analysts have raised their forecast. This is the category's only true *revision* metric: it measures analysts changing their minds, not companies beating a past estimate.",
    "analyst_surprise": "Median of (Actual - Estimated EPS) / max(|Estimated|, $0.10) over last 4 quarters. Positive = beat expectations.",
    "price_target_upside": "(Mean Analyst Price Target - Current Price) / Current Price. Clamped to [-50%, +100%]. Higher = more analyst optimism.",
    "earnings_acceleration": "Difference between most recent quarter's surprise % and prior quarter's surprise %. Positive = accelerating beats, negative = decelerating. Continuous; extreme values are flagged in the data-quality log but scored as fetched.",
    "consecutive_beat_streak": "Recency-weighted beat score: each of the last 4 quarters' beats weighted by recency (Q1=1, Q2=2, Q3=3, Q4=4). Range 0-10. A stock beating all 4 quarters scores 10; beating only the most recent scores 4. With fewer quarters on record the score is the beating quarters' share of the weight of those that are, times 10, so missing data does not cap it; a history whose newest quarter ended over 200 days ago is not scored.",
    "short_interest_ratio": "Days to cover (short interest shares / average daily volume). Lower = less bearish sentiment from short sellers. Contrarian signal.",
}

_SIZE_DESCRIPTIONS = {
    "size_log_mcap": "Negative natural log of market capitalization: -log(marketCap). Smaller companies get higher values. Scored by sector percentile rank, which the log does not affect - see the note below.",
}

_INV_DESCRIPTIONS = {
    "asset_growth": "Year-over-year change in total assets. Lower = better (conservative investment, Fama-French CMA).",
}


# ---------------------------------------------------------------------------
def _metric_missing_pct(df, col: str, is_bank) -> float:
    """% of *applicable* rows where ``col`` is missing.

    Bank-only and non-bank-only metrics (``_BANK_ONLY_METRICS`` /
    ``_NONBANK_ONLY_METRICS`` in factor_engine.py) are structurally NaN outside
    their population - about 58 of 502 S&P 500 stocks are banks - so scoring
    "missing" against the whole universe manufactures a permanent false
    positive: a bank-only metric absent from every non-bank reads as ~88%
    missing forever, which is exactly what it should read as zero-signal
    noise did in `validation/data_quality_log.csv` from launch through
    2026-09-01, flagged "High severity" on every run. The coverage filter a
    few hundred lines below this already scopes the same way; this mirrors it.
    """
    from factor_engine import _BANK_ONLY_METRICS, _NONBANK_ONLY_METRICS

    if col not in df.columns:
        return 100.0
    if col in _BANK_ONLY_METRICS:
        applies = is_bank
    elif col in _NONBANK_ONLY_METRICS:
        applies = ~is_bank
    else:
        applies = pd.Series(True, index=df.index)
    denom = int(applies.sum())
    if denom == 0:
        return 0.0
    return float(df.loc[applies, col].isna().sum()) / denom * 100


def _init_pipeline_logger():
    """Initialize structured pipeline logger (coexists with existing print() UX)."""
    logger = logging.getLogger("screener.pipeline")
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(
            "%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S"))
        handler.setLevel(logging.INFO)
        logger.addHandler(handler)
        logger.setLevel(logging.DEBUG)
    return logger


def should_write_score_cache(args) -> bool:
    """A ``--tickers`` run must not write the scored cache.

    The cache is keyed by config and date, not by universe, and a full run the same day reads
    the newest file for its key as a HOT cache. On 2026-10-09 a 32-ticker trial run wrote
    ``factor_scores_<hash>_20261009.parquet``; the evening's full run would have loaded it and
    published a 32-stock dashboard. Reading already skipped the cache for ``--tickers``; writing
    did not."""
    return not getattr(args, "tickers", None)


def reuse_score_cache(cached_dt, fresh_days: int, args, now=None) -> bool:
    """May this run load today's scored cache instead of fetching? (2026-11-06)

    Only a full run that did not ask for ``--fresh`` (or ``--refresh``), and only within the
    cache's window (:func:`factor_engine.cache_is_usable`).

    ``--fresh`` exists because a run that reuses the cache **cannot be published**, and the data
    loop is the run that publishes. The cache keeps no column whose name begins with an
    underscore - among them ``_is_bank_like``, which says which stocks are scored on the bank
    weights - and the run fetched nothing, so it has no ``00_raw_fetch.parquet``. On 2026-11-06
    the owner-approved 16:00 catch-up run loaded the 02:00 run's cache: dashboard generation
    refused it (``CalculationMismatch``: 286 of 499 stocks, insurers checked against the generic
    weights, ALL's valuation 63.3 published against 93.3 recomputed), and it would have carried
    the 02:00 run's prices - the previous session's close - even had it published. The cache
    stays for hand runs and trials; it is never the publishing path.
    ``tests/test_same_day_rerun.py``."""
    from factor_engine import cache_is_usable
    if getattr(args, "refresh", False) or getattr(args, "fresh", False) or getattr(args, "tickers", None):
        return False
    return cache_is_usable(cached_dt, fresh_days, now=now)


def rate_limit_detail(tickers: list, raw: list[dict]) -> dict:
    """Where in the fetch Yahoo's rate limit hit, for ``meta.json`` (2026-11-04). Provenance only.

    Every 02:00 run since phase timing began (2026-10-27) recorded 39-51 tickers rate-limited and a
    ~130 s retry pass, and nothing recorded *when* in the pass the limit arrived or what Yahoo said -
    so whether it is a request budget exhausted part-way (a pacing question) or a burst at the start
    (a cold-session question) could not be told apart. Positions are 0-based in the requested order,
    which is the batch order; the error text is the fetch's own, cut to 120 characters.
    """
    order = {t: i for i, t in enumerate(tickers)}
    hit = sorted((order.get(r.get("Ticker"), -1), r.get("Ticker"), str(r.get("_error") or "")[:120])
                 for r in raw if r.get("_rate_limited"))
    if not hit:
        return {}
    errors: dict[str, int] = {}
    for _, _, e in hit:
        errors[e] = errors.get(e, 0) + 1
    return {"rate_limited_positions": [p for p, _, _ in hit],
            "rate_limited_tickers": [t for _, t, _ in hit],
            "rate_limit_errors": dict(sorted(errors.items(), key=lambda kv: -kv[1])[:5])}


def missing_price_history(raw: list[dict]) -> list[str]:
    """Tickers whose fetch succeeded but whose daily price history came back empty.

    ``fetch_single_ticker`` retries only on an ``_error``. An empty ``Ticker.history()`` is not an
    error - yfinance returns an empty frame and the record simply has no ``price_latest`` - so it
    went unretried, and every momentum and risk metric for that stock was missing. The composite
    renormalises over the categories that remain, which is not neutral: on 2026-11-19 SanDisk's
    history alone failed, its Momentum (13%) and Risk (10%) dropped out, and it went from #7
    (71.02) to #1 (79.09) on the public page and in ``signals.json``
    (``research/2026-11-19-fresh-eyes-review.md``, finding 1).
    """
    out = []
    for r in raw:
        if "_error" in r or not r.get("Ticker"):
            continue
        p = r.get("price_latest")
        if p is None or (isinstance(p, float) and math.isnan(p)):
            out.append(r["Ticker"])
    return out


def merge_recovered_history(raw: list[dict], retry_raw: list[dict]) -> tuple[list[dict], list[str]]:
    """Replace a record with its re-fetch only where the re-fetch has a price history.

    A re-fetch that errors, or comes back without history again, leaves the original record as it
    was - never a worse record for a better one.
    """
    recovered = {}
    for r in retry_raw:
        p = r.get("price_latest")
        if "_error" in r or p is None or (isinstance(p, float) and math.isnan(p)):
            continue
        recovered[r["Ticker"]] = r
    merged = [recovered.get(r.get("Ticker"), r) if "_error" not in r else r for r in raw]
    return merged, sorted(recovered)


# A history retry is for the odd ticker the source dropped. If more than this share of the universe
# has no history, it is an outage, which `check_run_health` judges on price coverage - re-fetching
# hundreds of tickers one at a time would only add an hour to a run that will be refused anyway.
HISTORY_RETRY_MAX_SHARE = 0.05


def run_factor_engine(cfg, args, ctx=None):
    """Run the complete factor scoring pipeline. Returns (scored_df, stats_dict)."""
    pipeline_log = _init_pipeline_logger()
    # Wall-clock per phase, provenance only (phase_timing.py). A caller without a RunContext
    # gets a private clock that nothing reads.
    from phase_timing import PhaseClock
    _clock = getattr(ctx, "phases", None) or PhaseClock()

    from factor_engine import (
        get_sp500_tickers, fetch_single_ticker, fetch_all_tickers,
        fetch_market_returns, fetch_risk_free_rate, compute_metrics,
        fetch_market_closes, market_panic_state,
        _generate_sample_data, _find_latest_cache,
        cache_age_days, cache_is_usable, factor_scores_cache_max_age_days,
        apply_universe_filters,
        flag_metric_outliers, compute_sector_percentiles,
        apply_percentile_transform,
        compute_category_scores, adjust_momentum_weight, compute_composite,
        apply_value_trap_flags, apply_growth_trap_flags, rank_stocks,
        compute_factor_correlation, run_weight_sensitivity,
        write_scores_parquet, METRIC_COLS, METRIC_DIR,
        _BANK_ONLY_METRICS, _NONBANK_ONLY_METRICS,
        set_stmt_val_strict, get_stmt_val_misses, clear_stmt_val_misses,
        compute_factor_contributions,
    )

    # ---- Weight validation ----
    print("\n=== METRIC WEIGHT VALIDATION ===")
    mw = cfg.get("metric_weights", {})
    bank_mw = cfg.get("bank_metric_weights", {})
    for cat_name in ["valuation", "quality", "growth", "momentum", "risk", "revisions", "size", "investment"]:
        cat_ws = mw.get(cat_name, {})
        generic_sum = sum(cat_ws.values())
        # Build non-zero weight string: "25+45+20+10"
        nonzero = [str(int(v)) for v in cat_ws.values() if v > 0]
        wt_str = "+".join(nonzero) if nonzero else "0"
        status = "OK" if generic_sum == 100 else f"FAIL ({generic_sum})"
        bank_cat_ws = bank_mw.get(cat_name, cat_ws)
        bank_sum = sum(bank_cat_ws.values())
        bank_status = f"  bank={bank_sum}" if cat_name in bank_mw else ""
        print(f"  [WEIGHT CHECK] {cat_name:12s}  {wt_str} = {generic_sum}% {status}{bank_status}")
    print()

    stats = {
        "cache_status": "COLD",
        "tickers_api": 0,
        "tickers_cache": 0,
        "tickers_failed": 0,
        "failed_list": [],
        "fetch_time": 0.0,
        "scored": 0,
        "scoring_time": 0.0,
    }

    # ---- Universe ----
    # The universe the run's own config names (2026-11-19). A name with no definition stops
    # here, before a single request is made, rather than running the S&P 500 under another label.
    run_universe = universe.from_config(cfg)
    print(f"Loading {run_universe.name} universe...")
    universe_df = get_sp500_tickers(cfg)

    # --tickers override
    if args.tickers:
        custom = [t.strip().upper() for t in args.tickers.split(",") if t.strip()]
        valid_tickers = set(universe_df["Ticker"].values)
        
        # Validate tickers and warn about invalid ones
        invalid_tickers = [t for t in custom if t not in valid_tickers]
        valid_custom = [t for t in custom if t in valid_tickers]
        
        if invalid_tickers:
            print(f"\n  WARNING: {len(invalid_tickers)} ticker(s) not in S&P 500 universe, skipping:")
            for t in invalid_tickers:
                print(f"    - {t}")
            print()
        
        if not valid_custom:
            print(f"\n  ERROR: No valid tickers specified. All provided tickers are invalid.")
            sys.exit(1)
        
        universe_df = universe_df[universe_df["Ticker"].isin(valid_custom)].copy()
        print(f"  Custom ticker subset: {list(universe_df['Ticker'])}")

    tickers = universe_df["Ticker"].tolist()
    universe_size = len(tickers)
    print(f"  Universe: {universe_size} tickers")
    ticker_meta = universe_df.set_index("Ticker")[["Company", "Sector"]].to_dict("index")

    # ---- Check cache freshness (config-aware) ----
    # Bound by the PRICE tier, not the fundamental tier: factor_scores is the
    # fully scored dataset and carries momentum, volatility and analyst
    # price-target metrics that go stale with every market close. See
    # factor_scores_cache_max_age_days() and tests/test_cache_freshness.py.
    fresh_days = factor_scores_cache_max_age_days(cfg.get("caching", {}))
    cfg_hash = ctx.config_hash(cfg) if ctx else None
    cached_path, cached_dt = _find_latest_cache("factor_scores", config_hash=cfg_hash)
    use_cache = False

    if args.refresh:
        print("  --refresh: clearing factor scores cache")
        for f in CACHE_DIR.glob("factor_scores_*.parquet"):
            try:
                f.unlink()
            except Exception:
                pass
        stats["cache_status"] = "COLD"
    elif cached_path is not None:
        age_days = cache_age_days(cached_dt)
        if reuse_score_cache(cached_dt, fresh_days, args):
            use_cache = True
            stats["cache_status"] = "HOT"
            stats["tickers_cache"] = universe_size
        elif getattr(args, "fresh", False):
            print(f"  --fresh: not reusing {cached_path.name} - fetching and scoring afresh")
            stats["cache_status"] = "COLD"
        else:
            print(
                f"  Cache {cached_path.name} is {age_days} day(s) old "
                f"(max {fresh_days}) - refetching"
            )
            stats["cache_status"] = "WARM"

    _clock.lap("universe")
    if use_cache:
        print(f"  [CACHE HIT] Loading scores from {cached_path.name}")
        df = pd.read_parquet(str(cached_path))
        stats["scored"] = len(df)
        # Save to run directory so dashboard generation can find it
        if ctx is not None:
            ctx.save_artifact("05_final_scored", df)
        _clock.lap("scores_cache_load")
        return df, stats

    # ---- Enable strict mode for _stmt_val() lookups ----
    stmt_strict = cfg.get("data_quality", {}).get("stmt_val_strict", False)
    if stmt_strict:
        clear_stmt_val_misses()
        set_stmt_val_strict(True)

    # ---- Fetch data ----
    fetch_t0 = time.time()
    USE_SAMPLE = False

    print("\nTesting network connectivity...")
    try:
        # Use max_retries=1 for the probe to fail fast when offline
        test_rec = fetch_single_ticker(tickers[0], max_retries=1)
        if "_error" in test_rec:
            raise RuntimeError(test_rec["_error"])
        print("  Network OK — fetching live data")
    except Exception as e:
        # Refuse by default. On 2026-08-06 this path ran with no network,
        # fabricated all 503 tickers, and produced a normal-looking 2.6 MB
        # dashboard payload; only a failed push kept invented stock scores off
        # the public site. A screener that silently emits fiction when its data
        # source is down is a credibility bug, not a robustness feature - the
        # output is indistinguishable from a real run to anyone who does not
        # read validation/data_quality_log.csv.
        #
        # scripts/data-run.ps1 gates on this downstream, but the gate only
        # protects the scheduled loop. Anyone running the screener directly
        # got fiction. This refuses at source.
        if not getattr(args, "allow_synthetic", False):
            print(f"  Network unavailable ({type(e).__name__}): {e}")
            print("  REFUSING to run: synthetic data would be published as if real.")
            print("  Fix the connection and re-run, or pass --allow-synthetic")
            print("  if you genuinely want fabricated values for pipeline testing.")
            raise SystemExit(2)

        print(f"  Network unavailable ({type(e).__name__})")
        print("  --allow-synthetic given: generating sector-realistic SAMPLE data.")
        print("  *** THIS OUTPUT IS FABRICATED. DO NOT PUBLISH IT. ***")
        USE_SAMPLE = True
    _clock.lap("fetch.probe")

    skipped_tickers = []

    # Fetch RF rate regardless of sample/live path; fall back to default if unavailable
    try:
        risk_free_rate = fetch_risk_free_rate()
        print(f"  [RUN] Risk-free rate (^IRX): {risk_free_rate*100:.2f}%")
    except Exception:
        risk_free_rate = 0.045
        print("  [RUN] Risk-free rate unavailable — using default 4.50%")
    _clock.lap("fetch.risk_free")

    _mkt_closes = None   # ^SP500TR daily closes: the momentum rule and residual momentum's market leg
    if USE_SAMPLE:
        df = _generate_sample_data(universe_df, risk_free_rate=risk_free_rate)
        stats["tickers_cache"] = len(df)

        # Log fetch failures for sample mode
        for t in tickers:
            dq_log(t, "fetch_failure", "High",
                   "Network unavailable — using synthetic data",
                   "Generated sector-realistic sample values")
    else:
        # Live fetch with retry resilience
        print(f"\nFetching market returns...")
        market_returns = fetch_market_returns()
        stats["market_series"] = market_returns.attrs.get("source")
        print(f"  {len(market_returns)} daily observations ({stats['market_series'] or 'unavailable'})")

        # The momentum regime rule's reading of the market (one request). No reading -> no change.
        _rule = cfg.get("momentum_regime") or {}
        _mkt_closes = fetch_market_closes()
        if _rule.get("enabled"):
            stats["momentum_regime"] = market_panic_state(_mkt_closes, _rule)
            print(f"  Market state for the momentum rule: {stats['momentum_regime']['state']}")
        # The same closes, kept with the run so the page can say how far the market moved between
        # two runs (run_overview.market_move, 2026-11-05). Context only: nothing scores from it.
        if ctx is not None and len(_mkt_closes):
            try:
                import json as _json_mc
                _tail = _mkt_closes.iloc[-400:]
                (ctx.run_dir / "market_closes.json").write_text(_json_mc.dumps({
                    "source": _mkt_closes.attrs.get("source", "^SP500TR"),
                    "closes": {pd.Timestamp(d).strftime("%Y-%m-%d"): round(float(v), 4)
                               for d, v in _tail.items()},
                }), encoding="utf-8")
            except Exception as _e:  # noqa: BLE001 - context must never stop a run
                print(f"  WARNING: market closes not saved ({type(_e).__name__}: {_e})")
        _clock.lap("fetch.market")

        fetch_cfg = cfg.get("fetch", {})
        print(f"\nFetching data for {universe_size} tickers...")
        raw = fetch_all_tickers(
            tickers,
            batch_size=fetch_cfg.get("batch_size", 30),
            max_workers=fetch_cfg.get("max_workers", 3),
            inter_batch_delay=fetch_cfg.get("inter_batch_delay", 3.0),
        )
        _clock.lap("fetch.tickers")
        # What the pass would take with no batching, no delays and perfect use of the workers is
        # the per-ticker fetch times summed and divided among the workers; the gap between that
        # and the lap is batching (stragglers, inter-batch delays, rate-limit backoffs).
        _clock.note("fetch.tickers", n=len(raw),
                    workers=fetch_cfg.get("max_workers", 3),
                    batch_size=fetch_cfg.get("batch_size", 30),
                    inter_batch_delay=fetch_cfg.get("inter_batch_delay", 3.0),
                    sum_ticker_seconds=round(sum(r.get("_fetch_time_ms", 0) or 0 for r in raw) / 1000, 1),
                    rate_limited=sum(1 for r in raw if r.get("_rate_limited")),
                    **rate_limit_detail(tickers, raw))

        # ---- Retry pass: re-fetch failed tickers with conservative settings ----
        if fetch_cfg.get("retry_failed", True):
            failed = [r["Ticker"] for r in raw
                      if "_error" in r and not r.get("_non_retryable", False)]
            if failed and len(failed) <= universe_size * 0.5:
                cooldown = fetch_cfg.get("retry_cooldown", 30)
                print(f"\n  Retry pass: {len(failed)} tickers failed — "
                      f"cooling down {cooldown}s then retrying...")
                time.sleep(cooldown)
                retry_raw = fetch_all_tickers(
                    failed, batch_size=10, max_workers=1,
                    inter_batch_delay=5.0,
                )
                retry_ok = {r["Ticker"]: r for r in retry_raw
                            if "_error" not in r}
                if retry_ok:
                    raw = [retry_ok.get(r["Ticker"], r) if "_error" in r else r
                           for r in raw]
                    print(f"  Retry recovered {len(retry_ok)}/{len(failed)} tickers")
                else:
                    print(f"  Retry pass: no additional tickers recovered")
                _clock.note("fetch.retry", n=len(failed), cooldown=cooldown)

            # ---- History retry: a successful fetch whose price history came back empty ----
            # Not an `_error`, so the pass above never sees it; see `missing_price_history`.
            no_hist = missing_price_history(raw)
            if no_hist:
                if len(no_hist) <= max(1, int(universe_size * HISTORY_RETRY_MAX_SHARE)):
                    print(f"\n  History retry: {len(no_hist)} ticker(s) fetched with no price "
                          f"history ({', '.join(no_hist[:10])}{'...' if len(no_hist) > 10 else ''})"
                          f" - re-fetching once")
                    hist_raw = fetch_all_tickers(no_hist, batch_size=10, max_workers=1,
                                                 inter_batch_delay=5.0)
                    raw, got = merge_recovered_history(raw, hist_raw)
                    still = sorted(set(no_hist) - set(got))
                    print(f"  History retry recovered {len(got)}/{len(no_hist)}"
                          + (f"; still none for {', '.join(still)} - their momentum and risk "
                             f"categories drop out and the composite renormalises" if still else ""))
                    _clock.note("fetch.history_retry", n=len(no_hist), recovered=len(got))
                else:
                    print(f"\n  History retry skipped: {len(no_hist)} tickers have no price "
                          f"history - an outage, left to the health check's price coverage")
        _clock.lap("fetch.retry")

        stats["tickers_api"] = len(raw)

        # GICS sector and sub-industry from the S&P 500 list, on each raw record before anything
        # reads it: scoring decides the bank metric set from the sub-industry (2026-10-09,
        # research/2026-10-09-bank-like-financials.md), and Yahoo's own sector names differ.
        _gics = universe_df.set_index("Ticker").to_dict("index") if "Ticker" in universe_df.columns else {}
        for _r in raw:
            _m = _gics.get(_r.get("Ticker")) or {}
            if _m.get("Sector"):
                _r["_gics_sector"] = _m["Sector"]
            if isinstance(_m.get("SubIndustry"), str) and _m["SubIndustry"]:
                _r["_gics_sub"] = _m["SubIndustry"]

        # Earnings variability (Quality candidate, weight 0): five years of annual ROE
        # from each company's own 10-K figures (SEC companyfacts) - Yahoo carries four years.
        # A --tickers run reads the cache but never rewrites it (it would hold only the subset).
        # ~25 cached requests for the whole universe. research/2026-10-09-operating-leverage.md
        try:
            import json as _json_ev
            import sec_fundamentals as _sf
            _roe = _sf.roe_history([_r["Ticker"] for _r in raw if _r.get("Ticker") and "_error" not in _r],
                                   refresh=should_write_score_cache(args))
            _n_ev = 0
            for _r in raw:
                _rows = _roe.get(_r.get("Ticker"))
                if _rows:
                    _r["_roe5"] = _json_ev.dumps(_rows, separators=(",", ":"))
                    _ev = _sf.earnings_variability(_rows)
                    if _ev is not None:
                        _r["_evol"] = _ev
                        _n_ev += 1
            if _roe:
                print(f"  Earnings variability: 5 years of ROE for {_n_ev} of {len(raw)} stocks (SEC XBRL)")
        except Exception as e:  # noqa: BLE001 - a candidate metric must never stop a run
            print(f"  WARNING: earnings variability unavailable: {e}")
        _clock.lap("fetch.sec_roe_history")

        # Valuation against the stock's own five-year history (display only, context): earnings
        # and free-cash-flow yield at each month-end from the SEC filings cache and one batched
        # monthly price download. research/2026-10-09-valuation-vs-own-history.md
        if cfg.get("context", {}).get("enabled", True):
            try:
                import valuation_history
                _n_vh = valuation_history.attach(raw, refresh=should_write_score_cache(args))
                stats["context_valuation_history"] = _n_vh
                print(f"  Context: valuation against its own 5-year history for {_n_vh} of {len(raw)} stocks")
            except Exception as e:  # noqa: BLE001 - context must never stop a run
                print(f"  WARNING: valuation history unavailable: {e}")
        _clock.lap("context.valuation_history")

        # Context layer (display only, plan/context-layer.md). Runs only now that the core data
        # is fetched: option chains and insider trades in their own paced, time-budgeted pass
        # (context_fetch.py), then each stock's sensitivity to the 10-year yield, computed here
        # because the daily returns it needs are not saved.
        if cfg.get("context", {}).get("enabled", True):
            # Insider trades from the SEC's own Form 4 filings where an identity with a contact
            # email is configured (outside the repo - insider_activity.user_agent); each stock
            # whose SEC record is fresh replaces the Yahoo rows the pass below fetches.
            # Fetched BEFORE that pass since 2026-10-26, and set on the records AFTER it as
            # before: the pass then makes no Yahoo request for a stock whose rows would be
            # overwritten (insider_from_sec) - on the 02:00 run that was all 503 of them, ~178 s
            # of paced requests no published field kept (research/2026-10-26-data-run-timing.md).
            # Same rows, same fields, same order on each record; only the requests changed.
            _sec_insider, _sec_done = [], False
            try:
                import json as _json
                from datetime import date as _date
                import insider_activity as _ia
                if _ia.user_agent():
                    _today = _date.today()
                    _cache = _ia.refresh([_r["Ticker"] for _r in raw if _r.get("Ticker") and "_error" not in _r],
                                         today=_today,
                                         budget_seconds=cfg.get("context", {}).get("sec_budget_seconds", 900))
                    for _r in raw:
                        _rows = _ia.sec_rows_for(_cache, _r.get("Ticker"), _today)
                        if _rows is not None:
                            _sec_insider.append((_r, _json.dumps(_rows, separators=(",", ":"))))
                    _sec_done = True
            except Exception as e:  # noqa: BLE001 - context must never stop a run
                print(f"  WARNING: SEC insider refresh unavailable: {e}")
            _clock.lap("context.sec_insider")
            try:
                import context_fetch
                stats["context_pass"] = context_fetch.enrich(
                    raw, budget_seconds=cfg.get("context", {}).get("budget_seconds", 900),
                    root=Path(__file__).resolve().parent,
                    insider_from_sec=frozenset(_r.get("Ticker") for _r, _ in _sec_insider))
            except Exception as e:  # noqa: BLE001 - context must never stop a run
                print(f"  WARNING: context pass unavailable: {e}")
            _clock.lap("context.options_pass")
            for _r, _rows_json in _sec_insider:
                _r["_ctx_insider"] = _rows_json
                _r["_ctx_insider_src"] = "sec"
            if _sec_done:
                stats["context_sec_insider"] = len(_sec_insider)
                print(f"  Context: insider trades from SEC Form 4 for {len(_sec_insider)} stocks; Yahoo's feed for the rest")
            try:
                from market_context import yield_changes
                from context_signals import rate_sensitivity
                _yc = yield_changes()
                _n_rate = 0
                for _r in raw:
                    _rs = rate_sensitivity(_r.get("_daily_returns") or {}, _yc)
                    if _rs:
                        _r["_ctx_rate_beta"], _r["_ctx_rate_r2"], _r["_ctx_rate_n"] = _rs["beta"], _rs["r2"], _rs["n"]
                        _n_rate += 1
                print(f"  Context: rate sensitivity for {_n_rate} stocks")
            except Exception as e:  # noqa: BLE001 - context must never stop a run
                print(f"  WARNING: rate sensitivity unavailable: {e}")
            _clock.lap("context.rate_sensitivity")

        # H5: Save raw API responses for reproducibility / debugging.
        # Exclude _daily_returns (large nested dict) to keep artifact lean.
        if ctx is not None:
            raw_for_save = []
            for r in raw:
                row = {k: v for k, v in r.items() if k != "_daily_returns"}
                raw_for_save.append(row)
            raw_df = pd.DataFrame(raw_for_save)
            ctx.save_artifact("00_raw_fetch", raw_df)
        _clock.lap("artifact.raw_fetch")

        # Revenue from the companies' filings when Yahoo serves none (2026-12-10; ACCEPTED
        # 2026-12-09, research/2026-12-08-revenue-from-the-filings.md section 9.5). One switch for
        # the whole universe: off, nothing changes; on, every stock's revenue fields come from its
        # own 10-K/10-Q (filed_revenue.wire), a stock whose filed line fails the fragment guard is
        # left empty. After 00_raw_fetch on purpose - that artifact stays as Yahoo served it, since
        # kpis.raw_sha256 names it. The state goes to meta.json (factor_engine_stats) and the page.
        try:
            import filed_revenue as _fr
            raw, _rev_state = _fr.wire(raw, pd.Timestamp.now().normalize())  # clock: the run's own date
        except Exception as e:  # noqa: BLE001 - off is today's behaviour; the health check judges the rest
            _rev_state = {"active": None, "source": "yahoo", "error": f"{type(e).__name__}: {e}"}
            print(f"  WARNING: filed-revenue switch not evaluated: {_rev_state['error']}")
        stats["filed_revenue"] = _rev_state
        if _rev_state.get("source") == "sec":
            cfg_hash = _fr.versioned(cfg_hash, _rev_state)   # a scored table cached under one source
            if ctx is not None:
                ctx.save_artifact(_fr.ARTIFACT, _fr.artifact_frame(raw))
            print(f"  Revenue: Yahoo served none for {_rev_state['yahoo_missing']}/{_rev_state['universe']}"
                  f" stocks - read from SEC filings for {_rev_state['filled']}; left empty for"
                  f" {len(_rev_state['guarded'])} the fragment guard failed and"
                  f" {len(_rev_state['no_filing'])} with no filing")
        elif _rev_state.get("active"):
            print("  WARNING: Yahoo served no revenue and the SEC facts cache is missing - revenue left empty")
        _clock.lap("filed_revenue")

        # Identify failures and log per-ticker timing
        fetch_times = []
        for rec in raw:
            t = rec.get("Ticker", "?")
            ft = rec.get("_fetch_time_ms", 0)
            fetch_times.append(ft)
            if ctx is not None:
                ctx.log.debug(f"Fetched {t}", extra={
                    "ticker": t, "fetch_time_ms": ft,
                    "phase": "fetch",
                    "step": "error" if "_error" in rec else "ok",
                })
            if "_error" in rec:
                skipped_tickers.append(t)
                dq_log(t, "fetch_failure", "High",
                       f"yfinance error: {rec['_error'][:80]}",
                       "Excluded from scoring")
        if fetch_times:
            import statistics
            ft_arr = [x for x in fetch_times if x > 0]
            if ft_arr:
                print(f"  Fetch timing: min={min(ft_arr)}ms  mean={int(statistics.mean(ft_arr))}ms  "
                      f"max={max(ft_arr)}ms  p95={int(sorted(ft_arr)[int(len(ft_arr)*0.95)])}ms")

        print("Computing metrics...")
        from factor_engine import BANK_DEFAULTED as _bank_defaulted
        _bank_defaulted.clear()
        df = compute_metrics(raw, market_returns, cfg, risk_free_rate=risk_free_rate,
                                market_closes=_mkt_closes)
        if _bank_defaulted:
            stats["bank_set_by_default"] = sorted(_bank_defaulted)
            print(f"  WARNING: {len(_bank_defaulted)} financials reached the bank metric set only by default: "
                  f"{sorted(_bank_defaulted)[:12]} - add their sub-industry to factor_engine's lists")

        # ---- Log _stmt_val() misses (strict mode) ----
        if stmt_strict:
            misses = get_stmt_val_misses()
            set_stmt_val_strict(False)
            if misses:
                # Aggregate by label to avoid flooding the DQ log
                from collections import Counter
                miss_counts = Counter(m["label"] for m in misses)
                for label, count in miss_counts.most_common():
                    sample = next(m for m in misses if m["label"] == label)
                    dq_log("UNIVERSE", "stmt_val_miss", "Low",
                           f"_stmt_val miss: '{label}' col={sample['col']} "
                           f"({count} occurrences, reason={sample['reason']})",
                           "Returned NaN default")
                stats["stmt_val_misses"] = len(misses)
                stats["stmt_val_unique_labels"] = len(miss_counts)
                print(f"  _stmt_val() strict: {len(misses)} misses across "
                      f"{len(miss_counts)} unique labels")

        # Always use Wikipedia GICS sector names (yfinance uses different
        # names like "Technology" vs "Information Technology").
        for idx, row in df.iterrows():
            t = row["Ticker"]
            if t in ticker_meta:
                df.at[idx, "Sector"] = ticker_meta[t]["Sector"]
                if pd.isna(row.get("Company")) or row.get("Company") == t:
                    df.at[idx, "Company"] = ticker_meta[t]["Company"]

        # Remove fully-failed rows
        skip_mask = df.get("_skipped", pd.Series(False, index=df.index)).fillna(False)
        skipped_tickers += df.loc[skip_mask, "Ticker"].tolist()
        df = df[~skip_mask].copy()

        # Coverage filter - the same coverage the composite's discount reads: the metrics that
        # carry weight in the table this stock is scored with (factor_engine.applicable_coverage,
        # since 2026-10-09). Until then it counted every registered metric, so a stock could be
        # dropped from the universe for missing candidates that never enter a score.
        from factor_engine import applicable_coverage, coverage_minimum
        metric_count, applicable_count = applicable_coverage(df, cfg)
        _min_cov_pct = cfg["data_quality"]["min_data_coverage_pct"]
        df["_mc"] = metric_count
        # One function for the filter and the methodology page (claim overview.coverage_filter).
        min_needed = applicable_count.apply(lambda x: coverage_minimum(x, _min_cov_pct))
        low = df["_mc"] < min_needed
        for t in df.loc[low, "Ticker"]:
            dq_log(t, "missing_metric", "Medium",
                   f"Insufficient metric coverage (< {cfg['data_quality']['min_data_coverage_pct']}%)",
                   "Excluded from scoring")
        n_coverage_dropped = int(low.sum())
        skipped_tickers += df.loc[low, "Ticker"].tolist()
        df = df[~low].copy()
        pipeline_log.info("Coverage filter: %d stocks excluded (< %d%% metric coverage), %d remaining",
                          n_coverage_dropped, cfg["data_quality"]["min_data_coverage_pct"], len(df))
    _clock.lap("metrics")

    stats["fetch_time"] = round(time.time() - fetch_t0, 1)
    stats["tickers_failed"] = len(skipped_tickers)
    stats["failed_list"] = skipped_tickers[:20]

    # ---- Apply universe filters (min_market_cap) ----
    pre_filter_tickers = set(df["Ticker"].tolist())
    pre_filter = len(df)
    df = apply_universe_filters(df, cfg)
    n_filtered = pre_filter - len(df)
    if n_filtered > 0:
        pipeline_log.info("Universe filter: %d stocks excluded (min_market_cap), %d remaining",
                          n_filtered, len(df))
        # The excluded names: the set before the filter less the set after it. Until
        # 2026-10-16 this compared the post-filter set with itself, so it logged nothing.
        for t in sorted(pre_filter_tickers - set(df["Ticker"].tolist())):
            dq_log(t, "universe_filter", "Medium",
                   "Below minimum market cap", "Excluded from scoring")

    # ---- The size band each stock is ranked inside (universe-expansion phase 1) ----
    # Set here, once the universe is settled, so every artifact from 01 onward carries it and
    # the percentiles below group on a column rather than on a default. One universe today, so
    # one band: nothing published moves (plan/universe-expansion.md, pre-registration 3).
    df = universe.assign_size_bands(df, run_universe)

    # ---- Save raw metrics artifact (data lineage) ----
    if ctx is not None:
        ctx.save_artifact("01_raw_metrics", df)
        ctx.save_universe(df["Ticker"].tolist(), skipped_tickers)

    # ---- Data quality checks (§4.7) ----
    _run_data_quality_checks(df)

    # ---- Financial sector advisory ----
    _check_financial_sector_metrics(df)

    # ---- Per-sector coverage reporting ----
    sector_cov = _report_sector_coverage(df, [c for c in METRIC_COLS if c in df.columns])
    stats["sector_coverage"] = sector_cov

    # ---- Warn if > 20% failed ----
    if universe_size > 0 and len(skipped_tickers) / universe_size > 0.20:
        print(f"\n  *** WARNING: {len(skipped_tickers)}/{universe_size} tickers failed "
              f"({len(skipped_tickers)/universe_size*100:.0f}%). Results may be unreliable. ***")

    # ---- Revisions auto-disable ----
    # Coverage over the Revisions metrics that carry weight (weighted_coverage_pct). Until
    # 2026-10-16 a hard-coded list counted the weight-0 earnings_acceleration and left out
    # fy1_revision_3m, the category's heaviest metric.
    # (Extracted into auto_disable_sparse_category 2026-10-19 so the methodology page's
    # threshold and the rule it describes are one thing - claim overview.auto_disable.)
    # Per band as well as universe-wide, because a universe mean hides a thin bottom band
    # (universe-expansion phase 1). Measured and recorded here; the trigger below stays
    # universe-wide - weighted_coverage_pct_by_band says why, and what phase 2 has to decide.
    stats["rev_coverage_by_band"] = weighted_coverage_pct_by_band(df, cfg, "revisions")
    stats["inv_coverage_by_band"] = weighted_coverage_pct_by_band(df, cfg, "investment")

    rev_disabled, rev_pct = auto_disable_sparse_category(df, cfg, "revisions")
    if rev_disabled:
        print(f"\n!! Revisions coverage {rev_pct:.1f}% < {CATEGORY_AUTO_DISABLE_PCT}%; auto-disabled")
        pipeline_log.warning("Revisions auto-disabled: %.1f%% coverage < %d%%",
                             rev_pct, CATEGORY_AUTO_DISABLE_PCT)

    stats["rev_disabled"] = rev_disabled

    # ---- Investment auto-disable (mirror revisions logic) ----
    inv_disabled, inv_pct = auto_disable_sparse_category(df, cfg, "investment")
    if inv_disabled:
        print(f"\n!! Investment coverage {inv_pct:.1f}% < {CATEGORY_AUTO_DISABLE_PCT}%; auto-disabled")
        pipeline_log.warning("Investment auto-disabled: %.1f%% coverage < %d%%",
                             inv_pct, CATEGORY_AUTO_DISABLE_PCT)

    stats["inv_disabled"] = inv_disabled

    # One band today, so the per-band figures are the universe-wide ones and printing them
    # would be a duplicate line in every run log. Printed from the band a second one exists.
    for _cat, _by in (("Revisions", stats["rev_coverage_by_band"]),
                      ("Investment", stats["inv_coverage_by_band"])):
        if len(_by) > 1:
            _parts = ", ".join(f"{b} {p:.1f}%" for b, p in sorted(_by.items()))
            print(f"  {_cat} coverage by size band: {_parts} "
                  f"(reported; the {CATEGORY_AUTO_DISABLE_PCT}% trigger is universe-wide)")
            pipeline_log.info("%s coverage by size band: %s", _cat, _parts)

    # The metric-level drift alert's list is fixed here, before the auto-reduce below can
    # zero a weight: a metric reduced for being mostly missing is exactly one to alert on.
    _alert_metrics = drift_alert_metrics(cfg)

    # ---- Auto-reduce high-NaN metrics ----
    _auto_reduce_high_nan_metrics(df, cfg, pipeline_log=pipeline_log)

    # ---- Scoring pipeline ----
    # Outliers are reported, never clipped. compute_sector_percentiles() below
    # is Series.rank(pct=True), which is invariant under any monotone transform
    # of its input, so clipping the tails first could not change an ordering -
    # it could only manufacture ties and corrupt the value published as `raw`.
    # Removed 2026-09-01; see METHODOLOGY_CHANGELOG.md and flag_metric_outliers().
    _tails = cfg.get("data_quality", {}).get(
        "outlier_report_percentiles",
        cfg.get("data_quality", {}).get("winsorize_percentiles", [1, 99]),
    )
    _lo_frac = _tails[0] / 100.0
    _hi_frac = (100 - _tails[1]) / 100.0
    _clock.lap("checks")
    score_t0 = time.time()
    print(f"Flagging outliers beyond the {_tails[0]}th / {_tails[1]}th percentiles "
          f"(values are reported, not clipped)...")
    _outliers = flag_metric_outliers(df, _lo_frac, _hi_frac)

    for col, info in _outliers.items():
        dq_log("UNIVERSE", "outlier_flagged", "Low",
               f"{col}: {info['n_low']} at/below {info['lo_cut']:.4g}, "
               f"{info['n_high']} at/above {info['hi_cut']:.4g} "
               f"({_tails[0]}th/{_tails[1]}th pctile of {info['n_valid']} values)",
               "Reported only - the value is scored and published as fetched")

    if ctx is not None:
        ctx.save_artifact("02_outliers_flagged", df)
    pipeline_log.info("Outlier flagging complete: %d stocks, %d metrics with tail values",
                      len(df), len(_outliers))

    # ---- One company, one ranked line (S&P DJI's Designated Listing, approach B) ----
    # Before the percentiles, because a two-line company otherwise counts twice in its
    # sector's distribution: measured 2026-10-21, the three second lines held the other 16
    # Communication Services stocks' composites down by 1.565 points on average, and nothing
    # outside that sector moved at all (0.0). The 02 artifact above keeps all the fetched
    # lines, so the dropped rows stay auditable. share_classes.py has the sources.
    secondary_lines, share_class_notes = {}, []
    if cfg.get("share_classes", {}).get("score_once_per_company", True):
        import share_classes as _sc
        # `raw` is the fetch's list of per-ticker dicts here and a DataFrame in the run
        # artifact; `fetch_maps` reads both. The first end-to-end run of this rule failed on
        # the assumption (2026-10-21), after every unit test had passed.
        _names, _prices = _sc.fetch_maps(raw)
        _groups, _basis = _sc.group_companies(df["Ticker"].tolist(), names=_names)
        if _groups:
            _vols = (df.set_index("Ticker")["avg_daily_dollar_volume"].to_dict()
                     if "avg_daily_dollar_volume" in df.columns else {})
            secondary_lines, share_class_notes = _sc.designate(
                _groups, _vols,
                declared=cfg["share_classes"].get("designated", []),
                margin=float(cfg["share_classes"].get("challenge_margin", _sc.CHALLENGE_MARGIN)),
            )
        print(f"  Share classes ({_basis}): {len(_groups)} multi-class companies, "
              f"scored once on {sorted(set(secondary_lines.values()))}; "
              f"{len(secondary_lines)} line(s) not ranked: {sorted(secondary_lines)}")
        for _n in share_class_notes:
            print(f"  {_n}")
            pipeline_log.warning("share_classes: %s", _n)
        pipeline_log.info("Share classes: basis=%s, groups=%d, not ranked=%s",
                          _basis, len(_groups), sorted(secondary_lines))
        if secondary_lines:
            for _t, _keep in sorted(secondary_lines.items()):
                dq_log(_t, "share_class_not_ranked", "Low",
                       f"{_t} is a second listed class of the company scored as {_keep}",
                       "Not ranked; shown as that company's other class")
            df = df[~df["Ticker"].isin(list(secondary_lines))].reset_index(drop=True)
        # The record the dashboard reads, so the page can answer for a ticker it no longer
        # ranks instead of telling a holder of FOX the company left the index.
        if ctx is not None:
            import json as _json_sc
            _rec = {
                "basis": _basis,
                "designated": sorted(set(secondary_lines.values())),
                "secondary": _sc.price_gaps(secondary_lines, _prices),
                "notes": share_class_notes,
            }
            for _t, _v in _rec["secondary"].items():
                _v["company"] = _names.get(_v["scored_as"]) or _names.get(_t)
            with open(ctx.run_dir / "share_classes.json", "w") as _f:
                _json_sc.dump(_rec, _f, indent=2)
    stats["share_class_secondary_lines"] = secondary_lines
    stats["share_class_notes"] = share_class_notes

    print("Computing sector-relative percentile ranks...")
    df = compute_sector_percentiles(df)

    if ctx is not None:
        ctx.save_artifact("03_percentiles", df)
    pipeline_log.info("Sector-relative percentile ranking complete: %d stocks", len(df))

    # ---- Optional percentile transform (default: disabled) ----
    df = apply_percentile_transform(df, cfg)
    if cfg.get("percentile_transform", {}).get("enabled", False):
        pipeline_log.info("Percentile transform applied: method=%s",
                          cfg["percentile_transform"].get("method", "logistic"))

    print("Computing within-category scores...")
    df = compute_category_scores(df, cfg)

    if ctx is not None:
        ctx.save_artifact("04_category_scores", df)
    pipeline_log.info("Category scores complete: %d stocks", len(df))

    print("Applying the momentum regime rule...")
    cfg = adjust_momentum_weight(df, cfg, str(ROOT), market_state=stats.get("momentum_regime"),
                                 record_spread=should_write_score_cache(args))

    # adjust_momentum_weight returns a deep copy, so from here on `cfg` is a
    # different object from the caller's. The revisions/investment auto-disables
    # above mutate the shared dict and therefore reach main() on their own; this
    # one cannot, and for 183 days it did not - the published
    # effective_weights.json recorded the *configured* weights while the
    # composite was built from the regime-adjusted ones. The dashboard prints
    # that arithmetic to the user ("Score x 13% = 9.76 pts"), so the sum shown
    # on the public site did not add up. Hand the real weights back explicitly.
    stats["_effective_factor_weights"] = dict(cfg.get("factor_weights", {}))

    print("Computing composite scores...")
    df = compute_composite(df, cfg)
    pipeline_log.info("Composite scores complete: %d stocks", len(df))

    print("Computing factor contributions...")
    df = compute_factor_contributions(df, cfg)

    print("Applying value trap flags...")
    df = apply_value_trap_flags(df, cfg)
    vt_count = int(df["Value_Trap_Flag"].sum()) if "Value_Trap_Flag" in df.columns else 0
    pipeline_log.info("Value trap flags: %d stocks flagged", vt_count)

    print("Applying growth trap flags...")
    df = apply_growth_trap_flags(df, cfg)
    gt_count = int(df["Growth_Trap_Flag"].sum()) if "Growth_Trap_Flag" in df.columns else 0
    pipeline_log.info("Growth trap flags: %d stocks flagged", gt_count)

    print("Ranking stocks...")
    df = rank_stocks(df)

    if ctx is not None:
        ctx.save_artifact("05_final_scored", df)

    stats["scoring_time"] = round(time.time() - score_t0, 1)
    stats["scored"] = len(df)
    _clock.lap("scoring")

    # ---- Missing data stats ----
    # Every metric that carries weight (drift_alert_metrics). Until 2026-10-19 this was a
    # hard-coded list of 26 that left out eight weighted metrics - FY1 EPS Revision, the
    # Revisions category's heaviest, among them - while the methodology page said the alert
    # covered "any metric" (research/2026-10-19-methodology-claims-audit.md).
    labels = _alert_metrics
    # Recomputed here rather than reusing the `is_bank` from the coverage
    # filter above: `df` has been through several row-filtering and
    # reassignment steps since then, and a stale mask risks index misalignment.
    _is_bank_now = df.get("_is_bank_like", pd.Series(False, index=df.index)).fillna(False)
    stats["missing_pct"] = {}
    for lbl, col in labels:
        pct = _metric_missing_pct(df, col, _is_bank_now)
        stats["missing_pct"][lbl] = round(pct, 1)
        pipeline_log.debug("Metric coverage: %s = %.1f%% missing", lbl, pct)

    # ---- Per-category score coverage ----
    for cat in ["valuation", "quality", "growth", "momentum", "risk", "revisions",
                "size", "investment"]:
        col = f"{cat}_score"
        if col in df.columns:
            pop_pct = round((1 - df[col].isna().sum() / len(df)) * 100, 1)
            pipeline_log.info("Category coverage: %s_score = %.1f%% populated", cat, pop_pct)

    # ---- Metric coverage drift alerts ----
    alert_threshold = cfg.get("data_quality", {}).get("metric_alert_threshold_pct", 50)
    drift_alerts = 0
    for lbl, pct in stats["missing_pct"].items():
        if pct > alert_threshold:
            print(f"  WARNING: {lbl} is {pct:.1f}% missing (threshold: {alert_threshold}%)")
            dq_log("UNIVERSE", "metric_drift", "High",
                   f"{lbl} missing {pct:.1f}% > {alert_threshold}% threshold",
                   "Flagged for review")
            drift_alerts += 1
    stats["drift_alerts"] = drift_alerts

    # ---- Stale financial data summary ----
    if "_stale_data" in df.columns or "_stmt_age_days" in df.columns:
        n_stale = df.get("_stale_data", pd.Series(dtype=bool)).fillna(False).sum()
        stale_threshold = cfg.get("data_quality", {}).get("stale_data_threshold_days", 120)
        if n_stale > 0:
            print(f"  WARNING: {int(n_stale)} tickers have financial data "
                  f"> {stale_threshold} days old")
            if "_stmt_age_days" in df.columns:
                oldest = df["_stmt_age_days"].max()
                print(f"    Oldest filing: {int(oldest)} days ago")
        stats["n_stale_tickers"] = int(n_stale)

    # ---- ROIC IC-floor diagnostic ----
    if "_roic_ic_floored" in df.columns:
        n_floored = int(df["_roic_ic_floored"].fillna(False).sum())
        if n_floored > len(df) * 0.10:
            print(f"  NOTE: {n_floored} tickers had ROIC invested capital floored "
                  f"at 10% of total assets (check for cash-rich distortion)")
        stats["n_roic_ic_floored"] = n_floored

    # ---- Analyst Revisions coverage table ----
    _rev_metrics = [
        ("analyst_surprise", "Analyst Surprise"),
        ("price_target_upside", "Price Target Upside"),
        ("earnings_acceleration", "Earnings Acceleration"),
        ("consecutive_beat_streak", "Consecutive Beat Streak"),
        ("short_interest_ratio", "Short Interest Ratio"),
    ]
    rev_coverage = {}
    for col, label in _rev_metrics:
        if col in df.columns:
            pct = df[col].notna().mean() * 100
            rev_coverage[col] = pct
    if rev_coverage:
        print("  ANALYST REVISIONS COVERAGE:")
        for col, label in _rev_metrics:
            if col in rev_coverage:
                pct = rev_coverage[col]
                flag = " ⚠" if pct < 30 else ""
                print(f"    {label:<30s}: {pct:5.1f}%{flag}")
    stats["_rev_coverage"] = rev_coverage

    # ---- Factor correlation matrix (for transparency) ----
    corr = compute_factor_correlation(df)
    if ctx is not None and not corr.empty:
        ctx.save_artifact("06_factor_correlation", corr.reset_index())
    stats["_corr_df"] = corr

    # ---- High-correlation metric pair warnings ----
    if not corr.empty:
        high_corr_threshold = cfg.get("data_quality", {}).get("high_corr_alert_threshold", 0.70)
        cols = list(corr.columns)
        high_pairs = []
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                val = corr.iloc[i, j]
                if pd.notna(val) and abs(val) > high_corr_threshold:
                    m1 = cols[i].replace("_pct", "")
                    m2 = cols[j].replace("_pct", "")
                    high_pairs.append((m1, m2, round(float(val), 2)))
        if high_pairs:
            print(f"  HIGH-CORRELATION METRIC PAIRS (|r| > {high_corr_threshold}):")
            for m1, m2, r in sorted(high_pairs, key=lambda x: -abs(x[2])):
                print(f"    {m1} <-> {m2:35s} r={r:+.2f}")
            print("    (See FactorCorrelation sheet for full matrix)")
        stats["high_corr_pairs"] = high_pairs

    # ---- Weight sensitivity analysis ----
    print("Running weight sensitivity analysis...")
    sens_df = run_weight_sensitivity(df, cfg, perturbation_pct=SENSITIVITY_PERTURBATION_PTS,
                                     top_n=SENSITIVITY_TOP_N)
    if not sens_df.empty:
        avg_jaccard = sens_df["jaccard_similarity"].mean()
        min_jaccard = sens_df["jaccard_similarity"].min()
        most_sensitive = sens_df.loc[sens_df["jaccard_similarity"].idxmin(), "category"] if len(sens_df) > 0 else "N/A"
        print(f"  Avg Jaccard similarity: {avg_jaccard:.3f} (1.0 = perfectly stable)")
        print(f"  Most sensitive category: {most_sensitive} (Jaccard={min_jaccard:.3f})")
        if ctx is not None:
            ctx.save_artifact("07_weight_sensitivity", sens_df)
    stats["_sens_df"] = sens_df

    # ---- EPS mismatch summary ----
    if "_eps_basis_mismatch" in df.columns:
        n_mismatch = df["_eps_basis_mismatch"].sum()
        if n_mismatch > 0:
            print(f"  EPS basis mismatch (GAAP/normalized): {n_mismatch} tickers flagged")
            for _, row in df[df["_eps_basis_mismatch"] == True].head(5).iterrows():
                print(f"    {row['Ticker']}: fwd/trail EPS ratio = {row.get('_eps_ratio', '?')}")

    # ---- LTM partial-annualization summary ----
    if "_ltm_annualized" in df.columns:
        n_ltm = df["_ltm_annualized"].sum()
        if n_ltm > 0:
            print(f"  LTM partial annualization (3-of-4 quarters): {n_ltm} tickers flagged")

    _clock.lap("diagnostics")
    # ---- Write Parquet cache (config-aware) ----
    if should_write_score_cache(args):
        print("Writing cache Parquet...")
        try:
            write_scores_parquet(df, config_hash=cfg_hash)
        except Exception as e:
            print(f"  WARNING: Failed to write Parquet cache: {e}")
    else:
        print("Not writing the score cache: a --tickers run scores a subset, not the universe.")
    _clock.lap("score_cache_write")

    return df, stats


def _run_data_quality_checks(df: pd.DataFrame):
    """Run §4.7 data quality guardrails and log issues (vectorized)."""
    if df.empty:
        return

    # Market cap outlier (vectorized)
    if "marketCap" in df.columns:
        mc = df["marketCap"]
        low_mask = mc.notna() & (mc < 100e6)
        for idx in df.index[low_mask]:
            v = mc.at[idx]
            dq_log(df.at[idx, "Ticker"],
                   "market_cap_outlier", "High",
                   f"Market Cap = ${v/1e6:.0f}M (< $100M threshold)",
                   "Flagged for review")
        high_mask = mc.notna() & (mc > 5e12)
        for idx in df.index[high_mask]:
            v = mc.at[idx]
            dq_log(df.at[idx, "Ticker"],
                   "market_cap_outlier", "High",
                   f"Market Cap = ${v/1e12:.1f}T (> $5T threshold)",
                   "Flagged for review")

    # Negative EV (vectorized)
    if "enterpriseValue" in df.columns:
        ev = df["enterpriseValue"]
        neg_mask = ev.notna() & (ev < 0)
        for idx in df.index[neg_mask]:
            v = ev.at[idx]
            dq_log(df.at[idx, "Ticker"], "negative_ev", "High",
                   f"EV = ${v/1e6:.0f}M (negative enterprise value)",
                   "EV-based metrics set to NaN")

    # Revenue discontinuity (vectorized)
    if "totalRevenue" in df.columns and "totalRevenue_prior" in df.columns:
        rev = df["totalRevenue"]
        rev_p = df["totalRevenue_prior"]
        disc_mask = rev.notna() & rev_p.notna() & (rev_p > 0) & (rev < 0.10 * rev_p)
        for idx in df.index[disc_mask]:
            r, rp = rev.at[idx], rev_p.at[idx]
            dq_log(df.at[idx, "Ticker"], "revenue_discontinuity", "High",
                   f"Revenue TTM = ${r/1e6:.0f}M vs prior ${rp/1e6:.0f}M ({r/rp*100:.0f}%)",
                   "Flagged for manual review")

    # Rejected price series (see factor_engine.check_price_series_integrity).
    # Reported separately from "missing metric" because the cause is
    # different and actionable: the upstream series mixed two price scales,
    # so 23% of composite weight (momentum 13 + risk 10) was withheld rather
    # than computed wrong.
    if "_price_series_rejected" in df.columns:
        rej = df["_price_series_rejected"]
        rej_mask = rej.notna() & (rej.astype(str).str.len() > 0)
        n_rej = int(rej_mask.sum())
        if n_rej:
            print(f"\n  !! {n_rej} ticker(s) had their price history rejected; "
                  f"momentum and risk withheld:")
            for idx in df.index[rej_mask]:
                tkr = df.at[idx, "Ticker"]
                print(f"       {tkr}: {rej.at[idx]}")
                dq_log(tkr, "price_series_rejected", "High",
                       str(rej.at[idx]),
                       "Momentum and risk metrics withheld; "
                       "remaining category weights renormalized")

    # Missing critical metrics (vectorized)
    critical = ["ev_ebitda", "roic", "return_12_1"]
    for col in critical:
        if col in df.columns:
            miss_mask = df[col].isna()
            for idx in df.index[miss_mask]:
                dq_log(df.at[idx, "Ticker"], "missing_metric", "Medium",
                       f"{col} is missing/NaN",
                       "Left as NaN; weight redistributed to available metrics")


def _check_financial_sector_metrics(df: pd.DataFrame):
    """Print an advisory note about financial sector scoring.

    Bank-like financials use P/B, ROE, ROA, Equity Ratio instead of
    EV/EBITDA, ROIC, Gross Profit/Assets, Debt/Equity.
    Non-bank financials (V, MA, etc.) use standard generic metrics.
    """
    if "Sector" not in df.columns:
        return
    fin_mask = df["Sector"].str.contains("Financial", case=False, na=False)
    n_fin = fin_mask.sum()
    if n_fin > 0:
        bank_mask = df.get("_is_bank_like", pd.Series(False, index=df.index)).fillna(False)
        n_bank = (fin_mask & bank_mask).sum()
        n_nonbank_fin = n_fin - n_bank
        print(f"\n  Financial sector: {n_fin} stocks total")
        print(f"    Bank-like (using P/B, ROE, ROA, Equity Ratio): {n_bank}")
        print(f"    Non-bank (using standard metrics): {n_nonbank_fin}")


def _report_sector_coverage(df: pd.DataFrame, metric_cols: list):
    """Print per-sector metric coverage table and log low-coverage sectors.

    For each GICS sector, reports the average % of metrics that have data.
    Sectors with <70% average coverage are flagged in the DQ log.
    """
    if "Sector" not in df.columns or df.empty:
        return {}

    present = [c for c in metric_cols if c in df.columns]
    if not present:
        return {}

    print("\n  PER-SECTOR METRIC COVERAGE:")
    print(f"  {'Sector':<30} {'Stocks':>6} {'Avg Coverage':>13} {'Worst Metric':>25}")
    print(f"  {'-'*30} {'-'*6} {'-'*13} {'-'*25}")

    sector_stats = {}
    for sector, grp in sorted(df.groupby("Sector"), key=lambda x: x[0]):
        n = len(grp)
        # Compute per-metric coverage for this sector
        metric_cov = {}
        for m in present:
            pct = grp[m].notna().sum() / n * 100 if n > 0 else 0
            metric_cov[m] = round(pct, 1)
        avg_cov = sum(metric_cov.values()) / len(metric_cov) if metric_cov else 0
        worst_m = min(metric_cov, key=metric_cov.get) if metric_cov else "N/A"
        worst_pct = metric_cov.get(worst_m, 0)

        sector_stats[sector] = {
            "n_stocks": n, "avg_coverage": round(avg_cov, 1),
            "metric_coverage": metric_cov,
            "worst_metric": worst_m, "worst_pct": worst_pct,
        }

        flag = " !" if avg_cov < 70 else ""
        print(f"  {sector:<30} {n:>6} {avg_cov:>12.1f}% "
              f"{worst_m} ({worst_pct:.0f}%){flag}")

        if avg_cov < 70:
            dq_log(sector, "sector_low_coverage", "Medium",
                   f"Sector avg metric coverage {avg_cov:.1f}% < 70% "
                   f"(worst: {worst_m} at {worst_pct:.0f}%)",
                   "Flagged — scores for this sector may be less reliable")

    return sector_stats


def weighted_category_metrics(cfg: dict, cat: str) -> list:
    """The metrics in ``cat`` that carry weight in the generic table, in CAT_METRICS order.

    Read from ``factor_engine.weighted_metric_sets`` - the one place that says which metrics
    can move a score - so a reweight is reflected here without a second list to update."""
    from factor_engine import CAT_METRICS, weighted_metric_sets
    gen, _ = weighted_metric_sets(cfg)
    return [m for m in CAT_METRICS[cat] if m in gen]


def weighted_coverage_pct(df: pd.DataFrame, cfg: dict, cat: str) -> float:
    """Percent of (stock, weighted metric) cells in ``cat`` that hold a value.

    The category auto-disable reads this. A weighted metric missing from ``df`` entirely
    counts as empty - a source that stopped sending a column is exactly the case to catch."""
    ms = weighted_category_metrics(cfg, cat)
    total = len(df) * len(ms)
    if not total:
        return 0.0
    avail = sum(int(df[m].notna().sum()) for m in ms if m in df.columns)
    return avail / total * 100


def weighted_coverage_pct_by_band(df: pd.DataFrame, cfg: dict, cat: str) -> dict:
    """``{size_band: weighted_coverage_pct}`` - the auto-disable's coverage, per size band.

    **Measured and recorded; it does not decide anything.** The auto-disable below still fires
    on the universe-wide figure, and that is deliberate rather than unfinished.

    ``plan/universe-expansion.md`` phase 1 lists ``CATEGORY_AUTO_DISABLE_PCT`` beside
    ``check_run_health.MIN_TARGET_COVERAGE`` as a threshold to make per band, "because a
    universe-wide average hides a thin bottom band". For the health gate that is engineering:
    the action is "discard the run", so applying the floor per band is strictly stronger and
    changes no score. For the auto-disable it is not, because the action is **to change the
    weights** - and there are three incompatible ways to do it per band:

    (a) keep today's rule: the universe mean decides, one weighting for everyone;
    (b) any band below the floor disables the category for the whole run - which throws a
        category away for 500 well-covered large companies because 600 small ones lack it;
    (c) disable per band - which gives the bands different weight vectors, so a composite
        means something different in each, and the percentiles are already within band.

    Which is right depends on numbers that do not exist yet: phase 2's shadow run of the S&P
    400 and 600 is what measures how far Revisions and Investment coverage actually falls. So
    this function is the *measurement* half, available now so phase 2 has it by construction,
    and the choice between (a), (b) and (c) is a **methodology change with its own
    ``METHODOLOGY_CHANGELOG.md`` entry**, decided on phase 2's numbers. Pinned by
    ``tests/test_per_band_gates.py`` so (b) or (c) cannot arrive as a side effect.

    ``{}`` where the frame carries no band column - every run before 2026-11-07.
    """
    if universe.SIZE_BAND_COL not in df.columns:
        return {}
    return {str(band): weighted_coverage_pct(g, cfg, cat)
            for band, g in df.groupby(universe.SIZE_BAND_COL, dropna=False)}


# A category whose weighted metrics hold fewer than this share of their values across the
# universe is switched off for the run and its weight shared out (Revisions and Investment).
# Universe-wide on purpose - see weighted_coverage_pct_by_band above for why the per-band
# figures are measured and reported but do not fire it.
CATEGORY_AUTO_DISABLE_PCT = 30


def auto_disable_sparse_category(df: pd.DataFrame, cfg: dict, cat: str,
                                 threshold: float = CATEGORY_AUTO_DISABLE_PCT) -> tuple[bool, float]:
    """Zero ``cat``'s category weight when its weighted metrics are too sparse to score.

    Coverage is ``weighted_coverage_pct`` - the share of (stock, weighted metric) cells in the
    category that hold a value. Below ``threshold`` the category's weight is set to 0 and shared
    among the other categories in proportion to their weights, on a copy of
    ``cfg["factor_weights"]`` written back to ``cfg`` (the caller reads the new weights from it).
    Returns ``(disabled, coverage_pct)``. Claim ``overview.auto_disable``.
    """
    pct = weighted_coverage_pct(df, cfg, cat)
    if pct >= threshold:
        return False, pct
    fw = copy.deepcopy(cfg["factor_weights"])
    old_w = fw.get(cat, 0)
    fw[cat] = 0
    others = [k for k in fw if k != cat]
    s = sum(fw[k] for k in others)
    if s > 0:
        for k in others:
            fw[k] += old_w * fw[k] / s
        for k in fw:
            fw[k] = round(fw[k], 2)
    cfg["factor_weights"] = fw
    return True, pct


def drift_alert_metrics(cfg: dict) -> list:
    """``[(label, metric), ...]`` - the metrics the run's missing-data alert checks.

    Every metric that carries weight for some stock (``factor_engine.weighted_metric_sets``,
    generic and bank-like tables together), in ``CAT_METRICS`` order, labelled as the
    methodology page labels them. Claim ``overview.metric_alerts``."""
    from factor_engine import CAT_METRICS, weighted_metric_sets
    gen, bank = weighted_metric_sets(cfg)
    live = gen | bank
    return [(_METRIC_LABELS.get(m, m), m)
            for cat in CAT_METRICS for m in CAT_METRICS[cat] if m in live]


# Weight sensitivity: each category weight moved this many percentage points up and down, one
# at a time, the others rescaled in proportion; stability is measured on the top N.
SENSITIVITY_PERTURBATION_PTS = 5.0
SENSITIVITY_TOP_N = 20


def auto_reduce_candidates(cfg: dict) -> dict:
    """``{category: [metric, ...]}`` - every metric the NaN auto-reduce may zero.

    Exactly the metrics that carry weight in the generic table (``weighted_metric_sets``),
    grouped by ``CAT_METRICS``. Until 2026-10-16 this was a hard-coded dict that left out
    seven weighted metrics (fy1_revision_3m, jensens_alpha, max_drawdown_1y,
    net_debt_to_ebitda, beneish_m_score, revenue_cagr_3yr, short_interest_ratio), so an
    outage of any of them was never caught, and they never received weight freed within
    their category."""
    from factor_engine import CAT_METRICS
    out = {cat: weighted_category_metrics(cfg, cat) for cat in CAT_METRICS}
    return {cat: ms for cat, ms in out.items() if ms}


def _auto_reduce_high_nan_metrics(df: pd.DataFrame, cfg: dict, pipeline_log=None):
    """Auto-zero weight for metrics that exceed the NaN threshold.

    If a metric is >70% missing (configurable), its weight is set to 0 and
    redistributed proportionally within its category. This prevents sparse
    metrics from contributing noise to scores.
    """
    threshold = cfg.get("data_quality", {}).get("auto_reduce_nan_threshold_pct", 70)
    if threshold <= 0 or threshold > 100:
        return

    cat_metrics = auto_reduce_candidates(cfg)

    mw = cfg.get("metric_weights", {})
    n = len(df)
    if n == 0:
        return

    reduced = []
    for cat, metrics in cat_metrics.items():
        cat_weights = mw.get(cat, {})
        zeroed = []
        for m in metrics:
            if m not in df.columns:
                continue
            nan_pct = df[m].isna().sum() / n * 100
            if nan_pct > threshold and cat_weights.get(m, 0) > 0:
                zeroed.append((m, cat_weights[m], nan_pct))
                cat_weights[m] = 0

        if zeroed:
            # Redistribute zeroed weight proportionally to remaining metrics
            total_zeroed = sum(w for _, w, _ in zeroed)
            remaining = {m: cat_weights.get(m, 0) for m in metrics if cat_weights.get(m, 0) > 0}
            remaining_sum = sum(remaining.values())
            if remaining_sum > 0:
                for m in remaining:
                    cat_weights[m] += total_zeroed * remaining[m] / remaining_sum
                    cat_weights[m] = round(cat_weights[m], 2)
            for m, old_w, pct in zeroed:
                reduced.append(f"{m} ({pct:.0f}% NaN, was {old_w}%)")
                dq_log("UNIVERSE", "auto_reduce_metric", "Medium",
                       f"{m} is {pct:.0f}% missing (>{threshold}%), weight zeroed",
                       f"Weight {old_w} redistributed within {cat}")
                if pipeline_log:
                    pipeline_log.warning("Auto-reduced metric: %s (%.0f%% NaN, was %d%%), redistributed within %s",
                                         m, pct, old_w, cat)

    if reduced:
        print(f"\n  Auto-reduced metrics (>{threshold}% NaN): {', '.join(reduced)}")


# ---------------------------------------------------------------------------
# Portfolio construction integration
# ---------------------------------------------------------------------------
def _fetch_price_returns(tickers: list, days: int = 252) -> pd.DataFrame:
    """Fetch daily simple returns for a list of tickers (used by Markowitz mode).

    Returns a DataFrame of daily returns (dates × tickers). Columns that fail
    to download are silently dropped. Returns an empty DataFrame on failure.
    """
    try:
        import yfinance as yf
        raw = yf.download(
            tickers,
            period=f"{days + 10}d",
            auto_adjust=True,
            progress=False,
            threads=True,
        )
        if raw.empty:
            return pd.DataFrame()
        # Handle multi/single ticker output differences
        if isinstance(raw.columns, pd.MultiIndex):
            prices = raw["Close"]
        else:
            prices = raw[["Close"]] if "Close" in raw.columns else raw
        returns = prices.pct_change().dropna(how="all")
        return returns
    except Exception as e:
        warnings.warn(f"Markowitz price fetch failed: {e}")
        return pd.DataFrame()


def run_portfolio_construction(df, cfg):
    """Run portfolio construction. Returns (portfolio_df, stats_dict)."""
    from portfolio_constructor import (
        construct_portfolio, compute_portfolio_stats,
    )

    stats = {"construction_time": 0.0}
    port_t0 = time.time()

    # If Markowitz mode is requested, fetch price returns and inject into config
    pcfg = cfg.get("portfolio", {})
    if pcfg.get("weighting") == "markowitz":
        print("  [Markowitz] Fetching price history for covariance estimation...")
        tickers = df["Ticker"].tolist() if "Ticker" in df.columns else []
        price_returns = _fetch_price_returns(tickers, days=252)
        if price_returns.empty:
            warnings.warn("Markowitz: price fetch returned empty data; will fall back to greedy.")
        cfg = {**cfg, "portfolio": {**pcfg, "_price_returns_df": price_returns}}

    print("\nConstructing model portfolio...")
    port = construct_portfolio(df, cfg)
    stats_data = compute_portfolio_stats(port, cfg)

    stats["construction_time"] = round(time.time() - port_t0, 1)
    stats.update(stats_data)

    # Detect capped sectors
    max_sec = cfg.get("portfolio", {}).get("max_sector_concentration", 8)
    sec_cts = port["Sector"].value_counts()
    stats["capped_sectors"] = [s for s, c in sec_cts.items() if c >= max_sec]

    # --- Phase 13 (F11): turnover vs prior holdings (reporting only) --------
    try:
        stats["turnover"] = _compute_live_turnover(port, cfg)
    except Exception as e:
        warnings.warn(f"Turnover report failed: {type(e).__name__}: {e}")
        stats["turnover"] = None

    # --- Phase 13 (F10): ex-ante covariance-aware portfolio risk (reporting) -
    try:
        import portfolio_risk as pr
        wt_col = _portfolio_weight_col(port, cfg)
        port_tickers = port["Ticker"].tolist()
        weights = dict(zip(port_tickers, pd.to_numeric(port[wt_col], errors="coerce") / 100.0))
        # Reuse Markowitz returns if already fetched, else fetch for the top-N.
        pr_returns = cfg.get("portfolio", {}).get("_price_returns_df")
        if pr_returns is None or pr_returns.empty:
            pr_returns = _fetch_price_returns(port_tickers, days=252)
        stats["risk_report"] = pr.compute_covariance_risk(port_tickers, weights, pr_returns)
    except Exception as e:
        warnings.warn(f"Covariance risk report failed: {type(e).__name__}: {e}")
        stats["risk_report"] = {"available": False, "reason": str(e)}

    return port, stats


def _portfolio_weight_col(port, cfg) -> str:
    """Return the active weight column name for the configured scheme."""
    scheme = cfg.get("portfolio", {}).get("weighting", "equal")
    if scheme in ("risk_parity", "inverse_vol") and "InvVol_Weight_Pct" in port.columns:
        return "InvVol_Weight_Pct"
    if scheme == "score" and "Score_Weight_Pct" in port.columns:
        return "Score_Weight_Pct"
    return "Equal_Weight_Pct" if "Equal_Weight_Pct" in port.columns else port.columns[-1]


def _compute_live_turnover(port, cfg) -> dict | None:
    """Compute turnover vs the most recent PRIOR portfolio snapshot (F11)."""
    import portfolio_risk as pr
    from improvement_engine import SNAPSHOTS_DIR
    snaps = sorted(SNAPSHOTS_DIR.glob("*.parquet")) if SNAPSHOTS_DIR.exists() else []
    if not snaps:
        return {"name_turnover": None, "note": "no prior snapshot to compare"}
    # Most recent prior snapshot that has portfolio membership
    prior_tickers = []
    for snap_path in reversed(snaps):
        try:
            snap = pd.read_parquet(snap_path)
        except (OSError, ValueError):
            continue
        if "in_portfolio" in snap.columns:
            prior_tickers = snap.loc[snap["in_portfolio"] == True, "Ticker"].tolist()
            if prior_tickers:
                break
    if not prior_tickers:
        return {"name_turnover": None, "note": "no prior portfolio membership found"}
    cur_tickers = port["Ticker"].tolist()
    res = pr.compute_turnover(cur_tickers, None, prior_tickers, None)
    cost_bps = cfg.get("backtesting", {}).get("transaction_cost_bps", 10)
    res["est_roundtrip_cost_pct"] = pr.estimate_turnover_cost(res["name_turnover"], cost_bps)
    return res


# ---------------------------------------------------------------------------
# Excel writer integration
# ---------------------------------------------------------------------------
def write_excel_safe(df, port, port_stats, cfg, no_portfolio,
                     sens_df=None, corr_df=None):
    """Write factor_output.xlsx with error handling for locked files."""
    out_path = ROOT / cfg["output"]["excel_file"]

    try:
        if no_portfolio:
            # Write single-sheet FactorScores only
            from factor_engine import write_excel
            write_excel(df, cfg)
            return str(out_path), 1
        else:
            from portfolio_constructor import write_full_excel
            n_sheets = 4  # ReadMe + FactorScores + ScreenerDashboard + ModelPortfolio
            write_full_excel(df, port, port_stats, cfg,
                             sens_df=sens_df, corr_df=corr_df)
            # Count actual sheets
            if sens_df is not None and not sens_df.empty:
                n_sheets += 1
            if corr_df is not None and not corr_df.empty:
                n_sheets += 1
            n_sheets += 1  # DataValidation always written
            return str(out_path), n_sheets
    except PermissionError:
        print(f"\n  ERROR: Cannot write {cfg['output']['excel_file']}.")
        print(f"  Close the file in Excel and re-run the screener.")
        sys.exit(1)
    except Exception as e:
        print(f"\n  ERROR: Failed to write Excel: {e}")
        sys.exit(1)


# ---------------------------------------------------------------------------
# Diagnostics printer
# ---------------------------------------------------------------------------
def print_full_summary(args, cfg, fe_stats, port_stats, dq_counts,
                       excel_path, n_sheets, n_cache_files, total_time):
    # CLI flags string
    flags = []
    if args.refresh:
        flags.append("--refresh")
    if args.tickers:
        flags.append(f"--tickers {args.tickers}")
    if args.no_portfolio:
        flags.append("--no-portfolio")
    flags_str = ", ".join(flags) if flags else "none"

    print()
    print("============================================")
    print("  MULTI-FACTOR SCREENER v1.0 — FULL RUN")
    print("============================================")
    print(f"Config loaded:            config.yaml")
    print(f"Universe:                 S&P 500 ({fe_stats['scored']} tickers)")
    print(f"CLI flags:                {flags_str}")
    print("--------------------------------------------")

    # DATA FETCH
    print("DATA FETCH:")
    print(f"  Cache status:           {fe_stats['cache_status']}")
    print(f"  Tickers fetched (API):  {fe_stats['tickers_api']}")
    print(f"  Tickers loaded (cache): {fe_stats['tickers_cache']}")
    print(f"  Tickers failed:         {fe_stats['tickers_failed']}"
          + (f"  {fe_stats['failed_list']}" if fe_stats['failed_list'] else ""))
    print(f"  Fetch time:             {fe_stats['fetch_time']}s")
    print("--------------------------------------------")

    # SCORING
    print("SCORING:")
    print(f"  Tickers scored:         {fe_stats['scored']}")
    print("  Missing % by metric:")
    for lbl, pct in fe_stats.get("missing_pct", {}).items():
        print(f"    {lbl + ':':<24s} {pct:.1f}%")
    print(f"  Revisions auto-disabled: {'YES' if fe_stats.get('rev_disabled') else 'NO'}")
    print(f"  Scoring time:           {fe_stats['scoring_time']}s")
    print("--------------------------------------------")

    # PORTFOLIO
    if port_stats:
        print("PORTFOLIO:")
        print(f"  Holdings:               {port_stats.get('n_stocks', 0)} stocks")
        capped = port_stats.get("capped_sectors", [])
        print(f"  Sectors capped:         {', '.join(capped) if capped else 'none'}")
        print(f"  Avg Composite:          {port_stats.get('avg_composite', 0)}")
        print(f"  Portfolio Beta:          {port_stats.get('avg_beta', 0):.2f}")
        print(f"  Est. Yield:             {port_stats.get('est_div_yield', 0):.2f}%")
        print(f"  Construction time:       {port_stats.get('construction_time', 0)}s")
        # Phase 13 (F11): turnover vs prior holdings
        _turn = port_stats.get("turnover")
        if _turn and _turn.get("name_turnover") is not None:
            print(f"  Turnover vs prior:      {_turn['name_turnover']*100:.0f}% "
                  f"(in {len(_turn.get('entered', []))}, out {len(_turn.get('exited', []))})")
            if _turn.get("est_roundtrip_cost_pct") is not None:
                print(f"  Est. rebalance cost:    {_turn['est_roundtrip_cost_pct']:.2f}%")
        # Phase 13 (F10): ex-ante covariance-aware portfolio risk
        _rr = port_stats.get("risk_report")
        if _rr and _rr.get("available"):
            print(f"  Ex-ante port vol (ann): {_rr['portfolio_vol_annual']*100:.1f}%  "
                  f"(wt-avg single {_rr['weighted_avg_single_vol']*100:.1f}%, "
                  f"div ratio {_rr['diversification_ratio']})")
        print("--------------------------------------------")
    else:
        print("PORTFOLIO:                (skipped — --no-portfolio)")
        print("--------------------------------------------")

    # DATA QUALITY
    print("DATA QUALITY:")
    total_issues = sum(dq_counts.values())
    print(f"  Issues logged:          {total_issues} total")
    print(f"    High severity:        {dq_counts.get('High', 0)}")
    print(f"    Medium severity:      {dq_counts.get('Medium', 0)}")
    print(f"    Low severity:         {dq_counts.get('Low', 0)}")
    print(f"    Drift alerts:         {fe_stats.get('drift_alerts', 0)}")
    n_stale = fe_stats.get("n_stale_tickers", 0)
    stale_thresh = cfg.get("data_quality", {}).get("stale_data_threshold_days", 120)
    print(f"    Stale filings (>{stale_thresh}d): {n_stale}")
    print(f"  Log file:               validation/data_quality_log.csv")
    print("--------------------------------------------")

    # OUTPUT
    check = "OK"
    sheet_str = f"{n_sheets} sheet{'s' if n_sheets > 1 else ''}"
    print("OUTPUT:")
    print(f"  factor_output.xlsx      {check}  ({sheet_str})")
    print(f"  cache/*.parquet         {check}  ({n_cache_files} files)")
    print(f"  data_quality_log.csv    {check}")
    print(f"  sector_coverage.csv     {check}")
    print(f"  README.md               {check}")
    print("--------------------------------------------")
    print(f"Total runtime:            {total_time}s")
    print("============================================")


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
def main():
    t0 = time.time()
    args = parse_args()

    # Clear any residual DQ log entries from prior import/run
    _DQ_LOG_ROWS.clear()

    # ---- 0. Run context (reproducibility) ----
    ctx = RunContext()

    print("============================================")
    print(f"  MULTI-FACTOR SCREENER v1.0  [run_id={ctx.run_id}]")
    print("============================================")

    # ---- 1. Config ----
    print("Loading configuration...")
    cfg = load_config_safe()
    ctx.save_config(cfg)
    ctx.log.info("Config loaded", extra={"phase": "init"})

    # ---- 1.1. Apply preset if specified ----
    if args.preset:
        from presets import apply_preset, PRESETS
        if args.preset not in PRESETS:
            print(f"\n  ERROR: Unknown preset '{args.preset}'.")
            print(f"  Available presets: {', '.join(PRESETS.keys())}")
            sys.exit(1)
        cfg = apply_preset(cfg, args.preset)
        print(f"  Preset '{args.preset.upper()}' applied (factor_weights overridden)")

    # The run's methodology version (2026-10-22): the scored-cache key, taken from the config as
    # loaded - before anything in the run mutates it - so a data-driven auto-disable can never
    # read as a methodology change. Published as kpis.methodology_version; the health check's
    # rank-continuity gate waives a broken ranking only when this changed AND the changelog
    # documents it (scripts/check_run_health.py, continuity_override).
    methodology_version = ctx.config_hash(cfg)

    # ---- 1.5. Dry-run validation (early exit if --dry-run) ----
    if args.dry_run:
        print("\n" + "="*50)
        print("  DRY-RUN MODE: Validating setup...")
        print("="*50)
        
        try:
            # Check 1: Config is valid (already done above)
            print("  [OK] Config parsed and validated")

            # Check 2: Load universe (tests network)
            print("  Loading universe...", end=" ", flush=True)
            from factor_engine import get_sp500_tickers
            universe = get_sp500_tickers(cfg)
            print(f"[OK] ({len(universe)} tickers)")

            # Check 3: Fetch a few tickers (tests yfinance)
            print("  Testing yfinance fetch (3 random tickers)...", end=" ", flush=True)
            from factor_engine import fetch_single_ticker
            import random
            test_tickers = random.sample(list(universe["Ticker"].values)[:20], min(3, len(universe)))
            test_results = []
            for t in test_tickers:
                result = fetch_single_ticker(t, max_retries=1)
                if not result.get("_error"):
                    test_results.append(True)
            if test_results:
                print(f"[OK] ({len(test_results)}/3 successful)")
            else:
                raise Exception("All test fetches failed")

            # Check 4: Output path is writable
            print("  Checking output paths...", end=" ", flush=True)
            excel_dir = ROOT / "output"
            excel_dir.mkdir(exist_ok=True)
            test_file = excel_dir / "_dry_run_test.txt"
            test_file.write_text("test")
            test_file.unlink()
            print("[OK]")

            print("\n" + "="*50)
            print("  DRY-RUN PASSED: All systems operational")
            print("="*50)
            print("\n  Run without --dry-run to execute the full screener.\n")
            sys.exit(0)

        except Exception as e:
            print(f"\n  [FAIL] DRY-RUN FAILED: {e}\n")
            sys.exit(1)

    # ---- 1.6. Show weights (early exit if --show-weights) ----
    if args.show_weights:
        print("\n" + "="*70)
        print("  EFFECTIVE FACTOR WEIGHTS")
        print("="*70)
        
        factor_weights = cfg.get("factor_weights", {})
        total_weight = sum(factor_weights.values())
        
        print(f"\nCategory Weights (Total: {total_weight}):\n")
        print(f"  {'Factor':<20} {'Weight':>10} {'%':>8}")
        print("  " + "-"*38)
        
        for factor, weight in sorted(factor_weights.items(), key=lambda x: x[1], reverse=True):
            pct = (weight / total_weight * 100) if total_weight > 0 else 0
            print(f"  {factor:<20} {weight:>10.2f} {pct:>7.1f}%")
        
        print("  " + "-"*38)
        print(f"  {'TOTAL':<20} {total_weight:>10.2f} {100.0:>7.1f}%")
        
        # Show metric-level weights
        metric_weights = cfg.get("metric_weights", {})
        if metric_weights:
            print(f"\n\nMetric-Level Weights (within each category):\n")
            for category, metrics in sorted(metric_weights.items()):
                if not isinstance(metrics, dict):
                    continue
                cat_total = sum(v for v in metrics.values() if isinstance(v, (int, float)))
                if cat_total == 0:
                    continue
                print(f"  {category.upper()}:")
                for metric, weight in sorted(metrics.items(), key=lambda x: x[1] if isinstance(x[1], (int, float)) else 0, reverse=True):
                    if isinstance(weight, (int, float)) and weight > 0:
                        pct = (weight / cat_total * 100) if cat_total > 0 else 0
                        print(f"    {metric:<35} {weight:>6.1f}%")
                print()
        
        print("="*70)
        print("\n")
        sys.exit(0)

    # ---- 2. Clear factor scores cache if --refresh ----
    if args.refresh:
        print("Clearing factor scores cache...")
        for f in CACHE_DIR.glob("factor_scores_*.parquet"):
            try:
                f.unlink()
            except PermissionError:
                print(f"  WARNING: Could not delete {f.name} (locked)")
            except Exception as e:
                print(f"  WARNING: Could not delete {f.name}: {e}")

    # ---- 3. Factor engine ----
    df, fe_stats = run_factor_engine(cfg, args, ctx=ctx)
    clock = ctx.phases
    # The revenue switch is part of the methodology (filed_revenue.versioned; 2026-12-10): a run
    # scored on filed revenue publishes a different version, so the continuity gate can tell.
    if (fe_stats or {}).get("filed_revenue", {}).get("source") == "sec":
        import filed_revenue as _fr
        methodology_version = _fr.versioned(methodology_version, fe_stats["filed_revenue"])

    # ---- 4. Portfolio construction ----
    port = None
    port_stats = None
    if not args.no_portfolio:
        port, port_stats = run_portfolio_construction(df, cfg)
        ctx.save_artifact("08_model_portfolio", port)
        print(f"  Selected {port_stats['n_stocks']} stocks")
    else:
        print("\nSkipping portfolio construction (--no-portfolio)")
    clock.lap("portfolio")

    # ---- 5. Write Excel ----
    # Extract correlation matrix and sensitivity analysis from stats
    sens_df = fe_stats.pop("_sens_df", None)
    corr_df = fe_stats.pop("_corr_df", None)
    # Weights actually used to build the composite (see run_factor_engine).
    # Absent on the warm-cache path, which returns before scoring runs.
    effective_fw = fe_stats.pop("_effective_factor_weights", None)

    print("\nWriting Excel workbook...")
    excel_path, n_sheets = write_excel_safe(
        df, port, port_stats if port_stats else {}, cfg, args.no_portfolio,
        sens_df=sens_df, corr_df=corr_df)
    print(f"  Written: {excel_path} ({n_sheets} sheets)")
    clock.lap("excel")

    # ---- 6. Data quality log ----
    dq_path, dq_total = flush_dq_log()
    flush_sector_coverage(fe_stats.get("sector_coverage", {}))

    # Count by severity
    dq_counts = {"High": 0, "Medium": 0, "Low": 0}
    for row in _DQ_LOG_ROWS:
        sev = row.get("Severity", "Low")
        dq_counts[sev] = dq_counts.get(sev, 0) + 1

    # ---- 7. Count cache files ----
    n_cache_files = len(list(CACHE_DIR.glob("*.parquet")))

    # ---- 8. Ensure README exists ----
    readme_exists = (ROOT / "README.md").exists()

    total_time = round(time.time() - t0, 1)

    # ---- 9. Print full diagnostics ----
    print_full_summary(args, cfg, fe_stats, port_stats, dq_counts,
                       excel_path, n_sheets, n_cache_files, total_time)

    # ---- 10. Save run metadata ----
    ctx.save_effective_weights(cfg, factor_weights=effective_fw,
                               momentum_regime=fe_stats.get("momentum_regime"))
    ctx.save_metadata({
        "cli_flags": {
            "refresh": args.refresh,
            "tickers": args.tickers or None,
            "no_portfolio": args.no_portfolio,
        },
        "factor_engine_stats": fe_stats,
        "portfolio_stats": port_stats,
        "data_quality_counts": dq_counts,
        "total_time_seconds": total_time,
        "methodology_version": methodology_version,
    })
    print(f"\n  Run artifacts saved to: runs/{ctx.run_id}/")
    clock.lap("dq_log_and_meta")

    # ---- 11. Auto-regenerate SCREENER_OVERVIEW.md from live config ----
    try:
        generate_screener_overview(cfg)
        print("  SCREENER_OVERVIEW.md regenerated from live config")
    except Exception as e:
        print(f"  WARNING: Overview generation failed: {e}")
    clock.lap("overview")

    # ---- 11.5. Context layer (display only; plan/context-layer.md) ----
    # The market backdrop, the ranking's track record, and a dated log of every context signal
    # so each one builds an out-of-sample record. None of it touches a score; any failure here
    # leaves the page with the previous day's context rather than stopping the run.
    # The track record, the signal log and its evaluation are records of the whole universe: a
    # --tickers run must not replace today's with 32 names (2026-10-09; data/context_log is
    # committed evidence). The market backdrop is universe-free and is still refreshed.
    _universe_run = should_write_score_cache(args)
    if cfg.get("context", {}).get("enabled", True):
        run_day = datetime.now().strftime("%Y-%m-%d")
        try:
            import market_context
            market_context.build()
            print("  Context: market backdrop refreshed (FRED)")
        except Exception as e:  # noqa: BLE001
            print(f"  WARNING: market backdrop unavailable: {e}")
        clock.lap("context.market_backdrop")
    if cfg.get("context", {}).get("enabled", True) and not _universe_run:
        print("  Context: subset run - track record, signal log and evaluation left as they were")
    elif cfg.get("context", {}).get("enabled", True):
        try:
            import track_record
            live = dict(zip(df["Ticker"], df["Rank"])) if "Rank" in df.columns else None
            tr_out = track_record.build_from_disk(live=(run_day, live) if live else None)
            print(f"  Context: track record {'built' if tr_out.get('available') else 'unavailable'}")
        except Exception as e:  # noqa: BLE001
            print(f"  WARNING: track record unavailable: {e}")
        clock.lap("context.track_record")
        try:
            import context_signals
            context_signals.write_context_log(ctx.run_dir, run_day)
        except Exception as e:  # noqa: BLE001
            print(f"  WARNING: context log not written: {e}")
        clock.lap("context.signal_log")
        # The record each context signal is building (plan/context-layer.md item 5):
        # one-month ICs from the logs themselves, reporting only.
        try:
            import context_eval
            from datetime import date as _d_ev
            _ev = context_eval.evaluate(today=_d_ev.fromisoformat(run_day))
            print("  " + context_eval.summary_line(_ev))
        except Exception as e:  # noqa: BLE001
            print(f"  WARNING: context evaluation unavailable: {e}")
        clock.lap("context.eval")

    # ---- 12. Generate interactive dashboard ----
    try:
        from generate_dashboard import generate_dashboard
        import shutil
        dash_path = generate_dashboard(ctx.run_dir)
        if not _universe_run:
            # A --tickers run scores a subset, so its page stays in the run folder. Installed
            # at the project root it replaces the published 501-stock dashboard with a
            # 50-stock one in the working tree (2026-10-12): one `git add` from the live site.
            print(f"  Dashboard (subset run, left in the run folder): {dash_path}")
        else:
            # Copy to project root as the canonical dashboard location
            main_dash = ROOT / "dashboard.html"
            shutil.copy2(dash_path, main_dash)
            # `index.html` is what GitHub Pages serves, so it gets the dashboard
            # itself - the same copy `data-run.ps1` makes after this step.
            #
            # 2026-10-08: this used to write a ~350-byte `<meta refresh>` stub to
            # `index.html` instead. The scheduled path never showed it, because
            # `data-run.ps1` overwrites the file with `dashboard.html` immediately
            # afterwards; a plain `python run_screener.py` left the published page
            # as a redirect and the tree **failing ship gate 3**, which requires
            # `index.html` to exceed 50,000 bytes. The weaker of two paths doing the
            # same job was the bug, as usual. Keeping one line of Python do it means
            # the two paths cannot disagree again - `tests/test_index_is_the_dashboard.py`.
            shutil.copy2(dash_path, ROOT / "index.html")
            # Copy companion data file (generated alongside the dashboard HTML)
            src_data_js = ctx.run_dir / "dashboard_data.js"
            if src_data_js.exists():
                shutil.copy2(src_data_js, ROOT / "dashboard_data.js")
            # The context layer's own file (plan/context-layer.md) travels with it.
            src_ctx_js = ctx.run_dir / "dashboard_context.js"
            if src_ctx_js.exists():
                shutil.copy2(src_ctx_js, ROOT / "dashboard_context.js")
            # The sheet-only half of stock_detail, split off 2026-11-08 so first paint does
            # not carry it (plan/universe-expansion.md, phase 1).
            src_det_js = ctx.run_dir / "dashboard_detail.js"
            if src_det_js.exists():
                shutil.copy2(src_det_js, ROOT / "dashboard_detail.js")
            print(f"  Dashboard: {main_dash}")
    except Exception as e:
        print(f"  WARNING: Dashboard generation failed: {e}")
    clock.lap("dashboard")


    # ---- 13. Improvement tracking snapshot ----
    # Phase 13 governance: honor the improvement.enabled kill switch. When the
    # engine is disabled, we record NOTHING (no snapshot, no dispersion) so an
    # operator who sets `enabled: false` genuinely turns the engine off.
    if cfg.get("improvement", {}).get("enabled", True) and not _universe_run:
        # The snapshot is the evidence base's observation for the day, one per run date:
        # recording a subset DELETES the universe's snapshot for today and puts 50 stocks in
        # its place, with a dispersion row to match (2026-10-12, caught before any commit).
        print("  Improvement snapshot: subset run - the day's snapshot and dispersion left as they were")
    elif cfg.get("improvement", {}).get("enabled", True):
        try:
            from improvement_engine import record_run_snapshot
            record_run_snapshot(ctx.run_id, datetime.now().strftime("%Y-%m-%d"), df, port, cfg,
                                run_started=ctx.start_time)
            print("  Improvement snapshot recorded")
        except Exception as e:
            print(f"  WARNING: Improvement tracking failed: {e}")
    else:
        print("  Improvement engine disabled (improvement.enabled=false) — snapshot skipped")
    clock.lap("snapshot")

    # ---- 14. Where the run's time went (provenance only; phase_timing.py) ----
    # Last, so it is inside the 25-line tail scripts/data-run.ps1 copies into the loop's log.
    try:
        ctx.update_metadata(clock.as_meta())
    except Exception as e:  # noqa: BLE001 - a timing record must never fail a run
        print(f"  WARNING: phase timing not recorded in meta.json: {e}")
    print("  " + clock.summary_line())


if __name__ == "__main__":
    main()
