"""The research engine: pre-registered experiments on backtest v2, judged as a sceptic would.

WHY THIS EXISTS - 2026-10-15, owner: build the screener's methodology the way automated research
loops are being built - many hypotheses from the literature, tested against each other - so the
result can be shown to other people and trusted. The danger of such a loop is documented: test
enough ideas on one history and some look excellent by chance (Harvey, Liu & Zhu 2016; McLean &
Pontiff 2016; the Factor Lab's own after-the-paper table). So the loop is built around four rules,
and they are what make a result from it worth showing:

1. **Pre-registration.** Every experiment - its hypothesis, its source, and its predicted outcome -
   is written in ``research/experiments/registry.yaml`` and committed *before* it is run. The git
   history is the proof that nothing was chosen after seeing results.
2. **A held-out period.** Ideas are compared on the discovery months (2020-01 .. 2023-06) and must
   hold on months they were never looked at (2023-07 .. 2026-08). The split is fixed here, in code.
3. **Every test counts.** ``research/experiments/ledger.jsonl`` records every run of every
   experiment. Significance is judged against the number of experiments ever registered
   (Bonferroni), and against Harvey, Liu & Zhu's t > 3 bar for a new factor.
4. **Paired with the baseline by month, on the stocks the two rankings share.** Each idea's monthly
   IC is compared with the current screener's IC in that same month, computed over the same
   companies; the interval is on the difference. Each configuration ranks only what it has enough
   weighted data to score (``backtest_v2.rank_month``), so a narrow screen covers a smaller set
   than the baseline - free-cash-flow yield alone ranks about 348 a month against the baseline's
   440 in 2020-2026, and 213 against 327 in 2012-2019
   (``research/measurements/2026-10-16-stocks-ranked-per-config.json``). Until method version 2
   (2026-10-17) each side was measured over its own set, so part of every difference was a
   difference in *who* was ranked rather than in the ranking. Now both sides are recomputed on the
   month's intersection and ``n_common`` records its size. The baseline's own row keeps the
   full-universe reading, because that is the figure the methodology page publishes.

What it is not: a way to set weights. Under CLAUDE.md rules 4 and 5 nothing it reports changes a
weight before 2027-02-11 - and its universe still lacks the stocks that left the index and every
analyst input (``backtest_v2_returns.CAVEATS``). A result here becomes a research question; a
research note and a changelog entry are still the only route to a weight.

Usage::

    python v2_experiments.py run [ID ...]     # run registered experiments (all if none named)
    python v2_experiments.py evaluate [ID ...] # run registered evaluations (a trading rule's record)
    python v2_experiments.py control [ID ...] # run registered controls (can the test see a signal?)
    python v2_experiments.py universe [ID ...] # run registered universe tests (who is in the months?)
    python v2_experiments.py report           # rewrite research/experiments/RESULTS.md

Reads ``cache/v2_metrics/<month>.parquet`` (written by ``backtest_v2.py``) and
``cache/v2_daily.parquet``. Never imported by production code.
"""
from __future__ import annotations

import contextlib
import copy
import functools
import hashlib
import io
import json
import math
import subprocess
import sys
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

import backtest_v2 as v2
import backtest_v2_returns as br

ROOT = Path(__file__).resolve().parent
EXP_DIR = ROOT / "research" / "experiments"
REGISTRY = EXP_DIR / "registry.yaml"
LEDGER = EXP_DIR / "ledger.jsonl"
RESULTS = EXP_DIR / "RESULTS.md"
SUMMARY = EXP_DIR / "summary.json"   # what the methodology page reads (it may not import this module)

DISCOVERY = ("2020-01-31", "2023-06-30")
HOLDOUT = ("2023-07-31", "2026-08-31")
HLZ_T = 3.0                       # Harvey, Liu & Zhu (2016): the bar for a new factor's t-statistic
KNOWN_MARK = "†"              # a dagger: this row's 2020-2026 outcome was on file before it was registered
# A third period, registered 2026-10-15 AFTER the first batch had been read on 2020-2026 and BEFORE
# a single month of it was built: the eight years before the sample, which nobody here has looked
# at. Testing a result on the history that precedes its sample is Linnainmaa & Roberts (2018), "The
# history of the cross-section of stock returns", RFS 31(7) - most anomalies they tested that way
# weakened or vanished. 96 months against the 38 held out, so it can see a difference about 0.6x
# the size. Its limit is worse survivorship: the further back, the more members have since left
# the index, and v2 only has the ones still in it (the census counts them per month).
PRESAMPLE = ("2012-01-31", "2019-12-31")
SAMPLE = (DISCOVERY[0], HOLDOUT[1])

# How a comparison is measured. Bumped when that changes, and written to every ledger row, because
# rows measured different ways do not compare with each other any more than rows built on different
# data do - ``report`` refuses to mix them, exactly as it refuses to mix data versions.
#   1  (2026-10-15) each configuration's IC over the stocks it could rank that month; the baseline's
#      over the stocks it could rank. Paired by month only.
#   2  (2026-10-17) both sides recomputed over the month's common stocks before anything is
#      compared (plan/research-engine.md queue item 8a). A narrow screen ranks fewer stocks than
#      the baseline - free-cash-flow yield 348 a month against 440 - so under version 1 part of
#      every difference was a difference in who was ranked. The baseline's own row is unpaired and
#      keeps its full-universe reading.
METHOD_VERSION = 2
MIN_STOCKS_A_MONTH = 50          # a month enters a comparison only with this many ranked stocks

# --------------------------------------------------------------------------- provenance (item 8b)
# Every file whose content can change a number this engine reports. A run records the SHA-256 of
# each one and refuses to start if any of them is edited but not committed, because a ledger row
# that cannot name the exact code that produced it is not a record of anything - and "I reran it
# and got something else" has to be answerable with a diff rather than a recollection.
# A path is on this list only if the result moves when it changes: the two backtest modules and
# this one compute the comparison, ``factor_engine`` and ``pit_record`` compute the metrics the
# months are made of, ``config.yaml`` is the baseline weighting every transform starts from, and
# the registry holds the transforms and predictions themselves.
# ``universe_history`` is on the list for the same reason ``pit_record`` is, though item 8b names
# only the latter: both run at build time rather than at run time, and both decide what a month
# contains - who was a member, and what their filings said.
# ``universe`` joined 2026-11-07, when ``compute_sector_percentiles`` started grouping by
# ``(Sector, size_band)`` and taking the band from it: that module now decides which stocks each
# metric is ranked against, so an edit there moves every number below it. It carried one constant
# string when it was added and would still have been invisible to this hash.
RESULT_PATHS = ("v2_experiments.py", "backtest_v2.py", "backtest_v2_returns.py", "factor_engine.py",
                "pit_record.py", "universe_history.py", "universe.py", "config.yaml",
                "research/experiments/registry.yaml")

# What the monthly records were built from, by content. The member list (``data_fingerprint``) says
# *who* was in each month; these say what their numbers were, which a rebuild can change without
# changing a single ticker.
DATA_SOURCES = {"v2_daily": "cache/v2_daily.parquet",       # the prices every return and momentum reads
                "v2_index": "cache/v2_index.parquet",       # the market return and risk-free rate
                "splits": "cache/splits.parquet",           # the split adjustment on every price history
                "sec_facts": "data/sec/pit/facts.parquet",  # the filings every fundamental comes from
                # each member's predecessor registrant's filings, for the years before a
                # holding-company reorganisation (2026-10-24; backtest_v2._load_facts)
                "sec_facts_predecessor": "data/sec/pit/facts_predecessor.parquet",
                # the listed line's share count for the two companies whose counts are tagged per
                # class, from their filings' own XBRL instances (2026-12-03; backtest_v2._load_facts)
                "sec_facts_class": "data/sec/pit/facts_class.parquet",
                # each stock-month's GICS sector of the time, the peer group it is ranked in
                # (2026-12-04; backtest_v2.PIT_SECTORS - committed, not a cache)
                "pit_sectors": "research/experiments/pit_sectors.json"}

# Of those five, the ones an **experiment** reads. Every row still records all five (see
# ``content_fingerprint``); only these decide whether a row is stale.
#
# Why the split, 2026-11-10. ``content_hash`` hashed all five, and the 02:00 data loop refreshes
# ``data/sec/pit/facts.parquet`` **weekly** (``sec_fundamentals.FACTS_MAX_AGE_DAYS = 7``). It did
# so at 02:16 that morning, so every one of the 32 newest ledger rows went stale and
# ``tests/test_ledger_is_level_with_the_code.py`` turned ``main`` red with no commit touching any
# file it names - blocking every session's merge until a ~27-minute rerun. Measured at that
# commit: ``month_files`` **identical** (21d6dd1cf5f34531), ``month_file_count`` identical at 176,
# ``base_run`` identical, ``v2_daily``/``v2_index``/``splits``/``sec_facts_predecessor``
# identical - ``sec_facts`` alone had moved (e86b780be015eb5d -> 1b21c3d2593fd1bb).
#
# The filings reach a row **only through the monthly records**, which ``month_files`` already
# hashes: ``backtest_v2._load_facts`` reads them at *build* time, and the only ``DATA_SOURCES``
# file read at *run* time is ``v2_daily`` (``v2_experiments`` lines 215 and 913,
# ``backtest_v2_returns`` line 129). So the months were not rebuilt, no number could have moved,
# and the remedy the failure prescribed - rerun - re-stamps the rows while reading byte-identical
# inputs. It cannot restore reproducibility from the overwritten cache either.
#
# This is ``provenance_note``'s rule one layer down, and the same argument it already won on
# 2026-10-18 for ``code_version`` against ``code_hash``: **flag on the thing that can change a
# number, not on the thing that merely moves.** A build input that moved while the months did not
# is recorded in ``content_parts`` and reported, never alarmed on. ``v2_index`` and ``splits`` sit
# on this side too, by the same test - they are read by ``backtest_v2.Inputs.load`` alone - and
# they are the files to move back here the moment an experiment starts reading one.
#
# `pit_sectors` (2026-12-04, 13:00) is read at run time too: every month's peer groups are set from
# it when the months are loaded (`load_months`), so a change to it changes a ranking without any
# month file moving.
SOURCES_READ_AT_RUN = ("v2_daily", "pit_sectors")

# The parts of the fingerprint a staleness verdict reads: the monthly records, how many there are,
# the live run whose static fields they borrow, and the sources read at run time.
DECIDING_PARTS = ("month_files", "month_file_count", "base_run", *SOURCES_READ_AT_RUN)

BUILD_RECORD = "cache/v2_metrics/_build.json"   # written by backtest_v2 when it builds the months


# --------------------------------------------------------------------------- configurations
def base_config() -> dict:
    return v2.v2_config(yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8")))


def apply_transform(cfg: dict, tr: dict) -> dict:
    """A registered experiment's change to the baseline configuration."""
    c = copy.deepcopy(cfg)
    fw, mw = c["factor_weights"], c["metric_weights"]
    kind = tr["kind"]
    if kind == "baseline":
        pass
    elif kind == "only_category":
        for k in fw:
            fw[k] = 1 if k == tr["category"] else 0
    elif kind == "drop_category":
        fw[tr["category"]] = 0
    elif kind == "equal_categories":
        for k in fw:
            if fw[k]:
                fw[k] = 1
    elif kind == "metrics":
        # a screen on named metrics only: {category: {metric: weight}}; everything else zero
        keep = tr["metrics"]
        for cat in fw:
            fw[cat] = sum(keep.get(cat, {}).values()) if cat in keep else 0
        for table in ("metric_weights", "bank_metric_weights"):
            for cat, metrics in (c.get(table) or {}).items():
                for m in metrics:
                    metrics[m] = keep.get(cat, {}).get(m, 0)
    elif kind == "factor_weights":
        for k, v in tr["weights"].items():
            fw[k] = v
    elif kind == "config":
        # a switch the screener already has (e.g. factor_neutralization, sector_relative_composite)
        for path, value in tr["set"].items():
            node = c
            keys = path.split(".")
            for k in keys[:-1]:
                node = node.setdefault(k, {})
            node[keys[-1]] = value
    elif kind == "whole_market":
        pass                                          # handled in ranking, not in the config
    else:
        raise ValueError(f"unknown transform {kind!r}")
    return c


def config_hash(cfg: dict, tr: dict) -> str:
    return hashlib.sha256(json.dumps([cfg, tr], sort_keys=True, default=str).encode()).hexdigest()[:12]


# --------------------------------------------------------------------------- data
def load_months(metrics_dir: Path | None = None,
                pit_sectors: bool = True) -> dict[str, tuple[pd.DataFrame, dict]]:
    """Every cached month's metrics - from ``cache/v2_metrics`` unless a universe test names the
    directory of another build - with ``Sector`` set to the month's own GICS sector
    (``backtest_v2.with_pit_sectors``, 2026-12-04). ``pit_sectors=False`` gives the months as cached,
    for a measurement of the difference itself, never for an experiment."""
    table = v2.load_pit_sectors() if pit_sectors else None
    out = {}
    for p in sorted((metrics_dir or v2.METRICS_DIR).glob("*.parquet")):
        try:
            if not pd.Timestamp(p.stem).is_month_end:
                continue                                # only month-ends are months
        except ValueError:
            continue
        df = pd.read_parquet(p)
        state = {"state": df["_month_state"].iloc[0] if "_month_state" in df and len(df) else "UNKNOWN"}
        df = df.drop(columns=["_month_state"], errors="ignore")
        if table is not None:
            df = v2.with_pit_sectors(df, p.stem, table)
        out[p.stem] = (df, state)
    return out


def data_fingerprint(months: dict) -> dict:
    """Which data an experiment ran on: a hash of every month's member list, and the count of
    stock-months. Two runs compare only when it matches - a rebuild of the monthly records (a
    fix to who is in them) is a new vintage, and the ledger says so."""
    h = hashlib.sha256()
    n = 0
    for m in sorted(months):
        tickers = sorted(map(str, months[m][0]["Ticker"]))
        n += len(tickers)
        h.update((m + ":" + ",".join(tickers) + ";").encode("utf-8"))
    return {"data_hash": h.hexdigest()[:12], "stock_months": n}


def forward_returns(months: list[str], extra_daily: Path | None = None) -> pd.DataFrame:
    """Next month's return per ticker. ``extra_daily`` joins the prices of members only another
    build carries (a universe test's departed members), read by the same function as everyone's."""
    daily = pd.read_parquet(ROOT / "cache" / "v2_daily.parquet")
    if extra_daily is not None:
        daily = pd.concat([daily, pd.read_parquet(extra_daily)[list(daily.columns)]], ignore_index=True)
    last = months[-1]
    nxt = (pd.Timestamp(last) + pd.offsets.MonthEnd(1)).strftime("%Y-%m-%d")
    return br.forward_returns(br.month_end_prices(daily, months + [nxt]))


# --------------------------------------------------------------------------- one experiment
def rank_all(months: dict, cfg: dict, whole_market: bool = False) -> pd.DataFrame:
    frames = []
    for m, (metrics, state) in months.items():
        df = metrics.copy()
        if whole_market:
            sectors = df["Sector"].copy()
            df["Sector"] = "All"
            r = v2.rank_month(df, cfg, state)
            r["Sector"] = r["Ticker"].map(dict(zip(metrics["Ticker"], sectors)))
        else:
            r = v2.rank_month(df, cfg, state)
        cats = [c for c in r.columns if c.endswith("_score")]
        out = r[["Ticker", "Composite", "Rank"] + cats].copy()
        out.insert(0, "month", m)
        frames.append(out)
    return pd.concat(frames, ignore_index=True)


def _with_returns(g: pd.DataFrame, fwd: pd.DataFrame, month: str) -> pd.DataFrame:
    """One month's ranking with next month's return attached; rows without either are dropped."""
    return g.assign(ret=fwd.loc[month].reindex(g["Ticker"].values).values).dropna(subset=["ret", "Composite"])


def _ic_and_spread(g: pd.DataFrame) -> dict:
    """One month's rank correlation with next month's return, and the top tenth's lead over the
    average of the same set of stocks."""
    dec = np.ceil(g["Composite"].rank(pct=True, method="first") * 10).clip(1, 10)
    top = g.loc[dec == 10, "ret"]
    return {"ic": float(g["Composite"].rank().corr(g["ret"].rank())),
            "top": float(top.mean()), "universe": float(g["ret"].mean()),
            "top_minus_universe": float(top.mean() - g["ret"].mean())}


def per_month(scores: pd.DataFrame, fwd: pd.DataFrame,
              baseline_scores: pd.DataFrame | None = None) -> pd.DataFrame:
    """IC, top-tenth-minus-universe and top-tenth volatility inputs, month by month.

    With ``baseline_scores`` (method version 2, 2026-10-17) each month is first cut to the tickers
    **both** rankings carry with a next-month return, and the baseline's IC and top-tenth spread are
    recomputed on that same intersection and returned beside the experiment's as ``base_ic`` /
    ``base_top_minus_universe``. ``summarise`` then differences two numbers measured over identical
    companies, so what is left is a difference in ranking. ``n_common`` is the intersection's size.

    Without it the frame is the configuration's own full reading - which is what the baseline's own
    published row is, and what every row was before 8a.
    """
    base_by_month = dict(tuple(baseline_scores.groupby("month"))) if baseline_scores is not None else {}
    rows = []
    for m, g in scores.groupby("month"):
        if m not in fwd.index:
            continue
        g = _with_returns(g, fwd, m)
        row: dict = {"month": m}
        if baseline_scores is not None:
            b = base_by_month.get(m)
            if b is None:
                continue
            b = _with_returns(b, fwd, m)
            common = set(g["Ticker"]) & set(b["Ticker"])
            if len(common) < MIN_STOCKS_A_MONTH:
                continue
            g = g[g["Ticker"].isin(common)]
            b = b[b["Ticker"].isin(common)]
            row["n_common"] = len(common)
            row.update({f"base_{k}": v for k, v in _ic_and_spread(b).items()})
        elif len(g) < MIN_STOCKS_A_MONTH:
            continue
        row["n"] = len(g)
        row.update(_ic_and_spread(g))
        rows.append(row)
    if not rows:
        # a configuration that could not clear MIN_STOCKS_A_MONTH in any month reports nothing;
        # ``set_index`` on an empty frame raises, which would read as a crash rather than a result
        return pd.DataFrame(columns=["month", "n", "ic", "top", "universe",
                                     "top_minus_universe"]).set_index("month")
    return pd.DataFrame(rows).set_index("month")


# --------------------------------------------------------------------------- Student's t, no scipy
# Until 2026-10-16 every p-value and critical value here used the normal approximation. At 38
# held-out months that understates the bar: the two-sided critical value for p < 0.05 / 27 is about
# 3.35 on 37 degrees of freedom against 3.11 on the normal curve. The t-distribution's tail is the
# regularized incomplete beta function, computed below with the continued fraction of Numerical
# Recipes (Press et al., 3rd ed., section 6.4); a test pins it against known quantiles.
def _betacf(a: float, b: float, x: float) -> float:
    """The continued fraction for the incomplete beta function (modified Lentz)."""
    tiny, eps = 1e-300, 3e-16
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 400):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _betai(a: float, b: float, x: float) -> float:
    """The regularized incomplete beta function I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbt = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    if x < (a + 1.0) / (a + b + 2.0):
        return math.exp(lbt) * _betacf(a, b, x) / a
    return 1.0 - math.exp(lbt) * _betacf(b, a, 1.0 - x) / b


def t_two_sided_p(t: float, df: float | None) -> float:
    """Two-sided p-value of a t-statistic on ``df`` degrees of freedom (the normal curve if None)."""
    if df is None or df <= 0 or math.isinf(df):
        return math.erfc(abs(t) / math.sqrt(2))
    return _betai(df / 2.0, 0.5, df / (df + t * t))


@functools.lru_cache(maxsize=4096)
def t_critical(alpha: float, df: float | None) -> float:
    """The two-sided critical value: the |t| at which ``t_two_sided_p`` equals ``alpha``.

    Cached: a pure function of its two arguments, called with the same handful of (alpha, df)
    pairs dozens of times per report, and each call is 200 bisection steps of the incomplete beta
    (2026-11-02: 26,400 continued fractions per research-page build, ~1 s)."""
    lo, hi = 0.0, 60.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if t_two_sided_p(mid, df) > alpha:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def p_value(st: dict) -> float:
    """The two-sided p of a recorded comparison, from its t and its month count on n - 1 degrees of
    freedom. Ledger rows written before 2026-10-16 store a normal-approximation p; this recomputes
    it from the same row so the report never reads the old figure. A dict with no month count (a
    unit test's hand-made row) keeps the p it carries."""
    if st.get("n") and st["n"] >= 2 and st.get("t") is not None:
        return t_two_sided_p(float(st["t"]), st["n"] - 1)
    return st.get("p", 1.0)


def pass_bar(n_tests: int, n: int | None) -> float:
    """The |t| a comparison over ``n`` months must reach to count: Bonferroni over ``n_tests`` on
    the t-distribution, and never below Harvey, Liu & Zhu's 3."""
    return max(t_critical(0.05 / max(n_tests, 1), (n - 1) if n and n > 1 else None), HLZ_T)


def _stats(x: pd.Series) -> dict:
    x = x.dropna()
    n = len(x)
    if n < 3:
        return {"n": n}
    m, sd = float(x.mean()), float(x.std(ddof=1))
    se = sd / math.sqrt(n)
    t = m / se if se > 0 else 0.0
    # two-sided p and the 95% interval on n - 1 degrees of freedom (Student's t, 2026-10-16; the
    # normal approximation before that date - rows written then carry it, and p_value recomputes)
    p = t_two_sided_p(t, n - 1)
    q = t_critical(0.05, n - 1)
    out = {"n": n, "mean": round(m, 5), "se": round(se, 5), "t": round(t, 2), "p": round(p, 4),
           "ci95": [round(m - q * se, 5), round(m + q * se, 5)]}
    out.update(_dependence(x.values.astype(float)))
    return out


NW_LAGS = 3   # Newey & West (1987) with a Bartlett kernel; 3 lags ~ 4 * (n/100)^(2/9) at n = 38-96


def _dependence(x: np.ndarray) -> dict:
    """Whether the month-to-month independence the plain t assumes holds (queue item 3,
    2026-10-15): the lag-1 autocorrelation, and the t-statistic with Newey-West standard errors.
    Where the two t's differ materially, the Newey-West one is the honest one."""
    n = len(x)
    if n < 10:
        return {}
    d = x - x.mean()
    g0 = float(d @ d) / n
    if g0 <= 0:
        return {"ac1": 0.0, "t_nw": 0.0}
    lrv = g0
    for k in range(1, NW_LAGS + 1):
        lrv += 2 * (1 - k / (NW_LAGS + 1)) * float(d[k:] @ d[:-k]) / n
    se_nw = math.sqrt(max(lrv, 1e-18) / n)
    return {"ac1": round(float(d[1:] @ d[:-1]) / n / g0, 3), "t_nw": round(float(x.mean()) / se_nw, 2)}


def summarise(pm: pd.DataFrame) -> dict:
    """Each period's statistics from one ``per_month`` frame.

    The frame carries its own baseline (``base_ic``, ``base_top_minus_universe``) when it was built
    paired, so the difference is always between two numbers measured over the same stocks in the
    same month. There is deliberately no way to pass a separate baseline frame: differencing one
    configuration's reading against another's, each over its own set of stocks, is what method
    version 1 did and what 8a replaced.
    """
    paired = "base_ic" in pm.columns
    out = {}
    for name, (a, b) in (("discovery", DISCOVERY), ("holdout", HOLDOUT), ("all", SAMPLE),
                         ("presample", PRESAMPLE)):
        sl = pm[(pm.index >= a) & (pm.index <= b)]
        if name == "presample" and sl["ic"].notna().sum() < 3:
            continue                                    # not built yet: no row, not an empty one
        r = {"ic": _stats(sl["ic"]), "top_minus_universe": _stats(sl["top_minus_universe"]),
             "top_vol": round(float(sl["top"].std(ddof=1)), 5) if len(sl) > 2 else None}
        if paired:
            r["ic_vs_baseline"] = _stats(sl["ic"] - sl["base_ic"])
            r["tmu_vs_baseline"] = _stats(sl["top_minus_universe"] - sl["base_top_minus_universe"])
            r["n_common"] = int(sl["n_common"].mean().round()) if len(sl) else 0
            # the baseline measured over the same stocks: the figure the difference is taken from,
            # which is not the baseline's own published row (that one is over its full universe)
            r["baseline_ic_on_common"] = _stats(sl["base_ic"]).get("mean")
        out[name] = r
    return out


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              cwd=ROOT).stdout.strip()
    except OSError:
        return "?"


def git_describe(root: Path = ROOT) -> str:
    """The code a row ran on, in one string: the newest tag, how far past it, the commit, and
    ``-dirty`` if a *result-affecting* file is uncommitted. ``git rev-parse`` alone cannot say the
    second thing, which is the one that matters for trusting a result.

    The suffix is computed from ``edited_result_files`` - the same ``RESULT_PATHS`` scope
    ``refuse_edited_tree`` uses - and deliberately **not** from ``git describe --dirty``, which
    reads the whole tree. That mattered immediately (2026-10-18): a run appends to the tracked
    ``ledger.jsonl`` and ``report`` rewrites ``RESULTS.md``, so by the time the second entry point
    starts the tree is dirty *because of the run itself*, and ``--dirty`` branded the evaluation row
    unreproducible on a rerun where nothing but the engine's own output had changed. There is no
    order of ``run`` and ``evaluate`` that escapes it, in one process or two.

    So the guard and the marker now mean the same thing, which is the only coherent reading: an
    engine *output* is a result and cannot change a number, while the files in ``RESULT_PATHS``
    can. A marker that fires in normal operation is a marker that gets ignored."""
    try:
        out = subprocess.run(["git", "describe", "--tags", "--always"],
                             capture_output=True, text=True, cwd=root).stdout.strip()
    except OSError:
        return "?"
    if not out:
        return "?"
    return out + "-dirty" if edited_result_files(root) else out


def _file_sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _hash_of(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:12]


def code_fingerprint(root: Path = ROOT) -> dict:
    """``git describe`` plus the SHA-256 of every result-affecting file. The hashes are what a later
    reader checks: a tag can be moved and a commit reused, a file's content cannot."""
    files = {}
    for rel in RESULT_PATHS:
        p = root / rel
        files[rel] = _file_sha256(p)[:16] if p.is_file() else "missing"
    return {"code_version": git_describe(root), "code_hash": _hash_of(files), "code_hashes": files}


def edited_result_files(root: Path = ROOT) -> list[str]:
    """Which result-affecting files are uncommitted, from ``git status --porcelain`` over exactly
    those paths. Scoped deliberately: an edit to a test, a plan or the log cannot change a number,
    and a guard that fires on those would be turned off within a week."""
    try:
        r = subprocess.run(["git", "status", "--porcelain", "--", *RESULT_PATHS],
                           capture_output=True, text=True, cwd=root)
    except OSError:
        return []                      # no git here: the run still records code_version "?"
    out = set()
    for line in r.stdout.splitlines():
        if line.strip():
            out.add(line[3:].strip().strip('"').split(" -> ")[-1])
    return sorted(out)


def refuse_edited_tree(root: Path = ROOT) -> None:
    """Refuse to run from an edited tree (plan/research-engine.md item 8b). Commit first - the
    commit is the pre-registration proof that rule 1 rests on, and a row whose code is "whatever
    was in the working copy that afternoon" cannot be rerun by anyone, including its author."""
    bad = edited_result_files(root)
    if bad:
        raise SystemExit(
            "the tree is edited - commit before running, so the ledger can name the exact code "
            f"that produced each row (plan/research-engine.md item 8b): {', '.join(bad)}")


def build_record(root: Path = ROOT) -> dict:
    """What ``backtest_v2.py`` recorded when it last built the months. Absent for months built
    before 8b, which is reported as ``unrecorded`` rather than guessed."""
    p = root / BUILD_RECORD
    if not p.is_file():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def content_fingerprint(root: Path = ROOT, metrics_dir: Path | None = None) -> dict:
    """The monthly records by *content*, not by who was in them. ``data_fingerprint`` hashes each
    month's member list, which a rebuild can leave identical while every number inside it moves -
    a fix to a metric, a re-fetch of the filings, a split correction. So this hashes each month's
    parquet, the price, index, split and filing files they were built from, and the live run whose
    static fields (sector, industry, share class) the records borrow.

    ``content_parts`` records **every** one of those, so a row names the exact filings and prices
    its months were built from. ``content_hash`` - the number a staleness verdict compares - is
    taken over ``DECIDING_PARTS`` only: the parts that can change a result rather than the parts
    that merely move. See ``SOURCES_READ_AT_RUN`` for the measurement behind that split and for
    the weekly red `main` it was costing."""
    parts, n = {}, 0
    h = hashlib.sha256()
    for p in sorted((metrics_dir or v2.METRICS_DIR).glob("*.parquet")):
        h.update((p.name + ":" + _file_sha256(p) + ";").encode("utf-8"))
        n += 1
    parts["month_files"] = h.hexdigest()[:16] if n else "none"
    parts["month_file_count"] = n
    for name, rel in DATA_SOURCES.items():
        p = root / rel
        parts[name] = _file_sha256(p)[:16] if p.is_file() else "missing"
    parts["base_run"] = build_record(root).get("base_run", "unrecorded")
    missing = [k for k in DECIDING_PARTS if k not in parts]
    if missing:                                   # a renamed source must not silently drop out
        raise SystemExit(f"content_fingerprint: DECIDING_PARTS names {missing}, which it does "
                         f"not compute - fix DECIDING_PARTS or DATA_SOURCES together")
    return {"content_hash": _hash_of({k: parts[k] for k in DECIDING_PARTS}),
            "content_parts": parts}


def load_registry() -> list[dict]:
    return yaml.safe_load(REGISTRY.read_text(encoding="utf-8"))["experiments"]


def load_controls() -> list[dict]:
    """The registered positive controls (``controls:``; plan/research-engine.md item 4(c)).

    Deliberately its own section. ``experiments:`` holds weighting transforms and everything
    downstream reads ``e["transform"]``, so an entry without one raises ``KeyError: 'transform'`` in
    ``report``, ``summary_for_page`` and the calibration tests - which is exactly why the 2026-10-23
    session refused three registrations written that way (NIGHTLY_LOG.md 2026-10-23). A control is
    also not an alternative: counting it in the multiple-testing denominator would make every real
    experiment's bar stricter because the engine checked itself."""
    return yaml.safe_load(REGISTRY.read_text(encoding="utf-8")).get("controls") or []


# --------------------------------------------------------------------------- outcome already known?
# Added 2026-10-16 after an audit found that the seven ``only-*`` experiments had their 2020-2026
# outcome computed and committed before they were registered: backtest v2's returns measurements
# (research/measurements/2026-10-15-backtest-v2-returns.json, 11:31, and -rebuild2.json, 16:55)
# publish each category score's IC, which is the IC of a composite that weights that category alone,
# and the registry commit came at 17:13. Registering an idea whose result is already on file is not a
# pre-registration of that result. The check below is deliberately simple: it knows which published
# statistic each kind of transform reproduces (``STATISTIC_KEYS``), looks for that key in every
# committed ``research/measurements/*.json``, and compares the file's first commit with the commit
# that added the experiment's id to the registry. ``run`` refuses a match unless the registry entry
# discloses it with ``outcome_known_at_registration`` (the periods already known), and the report
# marks every such row. The baseline is the reference every comparison is paired with, and its
# registered prediction quotes its earlier reading openly, so it is not checked.
MEASUREMENTS = ROOT / "research" / "measurements"


def statistic_keys(transform: dict) -> list[tuple[str, ...]]:
    """The key path, in a backtest-v2 returns measurement, of the statistic this transform's IC
    would reproduce. Only a single category on its own maps to one today (``category_ic.<cat>``)."""
    if transform.get("kind") == "only_category":
        return [("category_ic", transform["category"])]
    return []


def _git_times(*args: str) -> list[int]:
    out = subprocess.run(["git", *args], capture_output=True, text=True, cwd=ROOT)
    if out.returncode != 0:
        raise OSError(out.stderr.strip())
    return [int(x) for x in out.stdout.split()]


def registered_at(exp_id: str) -> int | None:
    """Unix time of the commit that first added ``id: <exp_id>`` to the registry (None if uncommitted)."""
    times = _git_times("log", "--format=%ct", "-S", f"id: {exp_id}", "--",
                       str(REGISTRY.relative_to(ROOT)).replace("\\", "/"))
    return min(times) if times else None


def outcome_known_before_registration(entry: dict) -> list[str]:
    """The committed measurements, older than ``entry``'s registration, that already carry the
    statistic its run would produce. Empty when nothing matches. If git cannot be read, warns and
    returns empty (a check that can only fail closed would jam the engine; the registry field and the
    report's marker are the durable record)."""
    keys = statistic_keys(entry.get("transform") or {})
    if not keys:
        return []
    try:
        reg_t = registered_at(entry["id"])
        hits = []
        for p in sorted(MEASUREMENTS.glob("*.json")):
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(data, dict) or str(data.get("arm", "")).startswith("DIAGNOSTIC"):
                continue                     # the look-ahead arm scores today's filings: another statistic
            for path in keys:
                node = data
                for k in path:
                    node = node.get(k) if isinstance(node, dict) else None
                if node is None:
                    continue
                first = _git_times("log", "--diff-filter=A", "--format=%ct", "--",
                                   str(p.relative_to(ROOT)).replace("\\", "/"))
                if first and (reg_t is None or min(first) < reg_t):
                    hits.append(f"{p.relative_to(ROOT).as_posix()} ({'.'.join(path)})")
        return hits
    except OSError as exc:
        print(f"WARN outcome check skipped for {entry['id']}: git unavailable ({exc})", file=sys.stderr)
        return []


def refuse_known_outcomes(entries: list[dict]) -> None:
    """``run``'s guard: an experiment whose outcome a committed measurement already published before
    it was registered runs only if its registry entry says so (``outcome_known_at_registration``)."""
    bad = {e["id"]: hits for e in entries
           if not e.get("outcome_known_at_registration") and (hits := outcome_known_before_registration(e))}
    if bad:
        raise SystemExit("outcome already on file before registration - disclose it with "
                         f"outcome_known_at_registration, or register a new idea instead: {bad}")


# The two transform kinds whose configuration is *meant* to equal the baseline's, with the reason
# each is not a vacuous arm. Anything else that leaves the configuration untouched is one.
CONFIG_IDENTICAL_BY_DESIGN = {
    "baseline": "it is the baseline",
    # `rank_all(..., whole_market=True)` scores every stock against the whole market instead of
    # its sector; the weighting is deliberately unchanged (apply_transform).
    "whole_market": "it changes the peer group in the ranking, not the weighting",
}


def measurable_shares(cfg: dict) -> dict[str, float]:
    """Each metric's share of the composite under ``cfg`` (moved from
    ``tests/test_registry_can_measure_what_it_registers.py`` 2026-12-04). A metric counts for
    nothing if its category carries no weight, and nothing if the category's weights sum to zero -
    which is how ``v2_config`` leaves Revisions."""
    fw = cfg["factor_weights"]
    total = sum(float(w) for w in fw.values())
    out: dict[str, float] = {}
    if total <= 0:
        return out
    for cat, metrics in (cfg.get("metric_weights") or {}).items():
        cat_w = float(fw.get(cat, 0.0))
        within = sum(float(w) for w in metrics.values())
        if cat_w <= 0 or within <= 0:
            continue
        for m, w in metrics.items():
            if float(w) > 0:
                out[m] = out.get(m, 0.0) + cat_w / total * float(w) / within
    return out


def unmeasurable_reason(transform: dict, base: dict) -> str | None:
    """Why the engine cannot measure an arm, or None. The three conditions of
    ``tests/test_registry_can_measure_what_it_registers.py``: the transform changes the baseline
    configuration (two kinds excepted by design); it weights no column the record leaves NaN
    (``backtest_v2.UNMEASURABLE_METRICS``); and something v2 measures still carries weight."""
    cfg = apply_transform(base, transform)
    if cfg == base and transform.get("kind") not in CONFIG_IDENTICAL_BY_DESIGN:
        return "leaves the baseline configuration unchanged (a difference of zero by construction)"
    shares = measurable_shares(cfg)
    on_nan = sorted(m for m in shares if m in v2.UNMEASURABLE_METRICS)
    if on_nan:
        return f"weights {on_nan}, whose columns the record leaves NaN"
    if not [m for m in shares if m not in v2.UNMEASURABLE_METRICS]:
        return "ranks on nothing v2 carries"
    return None


def refuse_unmeasurable(entries: list[dict], base: dict | None = None) -> None:
    """``run``'s guard (plan/research-engine.md item 6, queued 2026-11-05, folded in 2026-12-04):
    decline before ~45 minutes of compute rather than at the gates."""
    base = base_config() if base is None else base
    bad = {e["id"]: why for e in entries if (why := unmeasurable_reason(e["transform"], base))}
    if bad:
        raise SystemExit(f"the engine cannot measure these arms - do not run them: {bad}")


def run(ids: list[str] | None = None) -> list[dict]:
    reg = load_registry()
    by_id = {e["id"]: e for e in reg}
    if ids:
        unknown = [i for i in ids if i not in by_id]
        if unknown:
            raise SystemExit(f"not registered (register before running): {unknown}")
    refuse_known_outcomes([e for e in reg if not ids or e["id"] in ids])
    refuse_unmeasurable([e for e in reg if not ids or e["id"] in ids])
    refuse_edited_tree()
    months = load_months()
    if not months:
        raise SystemExit("no cached monthly metrics - run backtest_v2.py first")
    fwd = forward_returns(sorted(months))
    vintage = data_fingerprint(months) | content_fingerprint()
    code = code_fingerprint()
    cfg0 = base_config()
    base_scores = rank_all(months, cfg0)
    base_pm = per_month(base_scores, fwd)      # the baseline's own published row: its full universe
    results = []
    for e in reg:
        if ids and e["id"] not in ids:
            continue
        tr = e["transform"]
        cfg = apply_transform(cfg0, tr)
        pm = base_pm if tr["kind"] == "baseline" else per_month(
            rank_all(months, cfg, whole_market=(tr["kind"] == "whole_market")), fwd,
            baseline_scores=base_scores)
        res = {"id": e["id"], "run_at": datetime.now().isoformat(timespec="seconds"),
               "commit": git_commit(), "config_hash": config_hash(cfg, tr),
               # the baseline weighting this transform started from, separately from the transformed
               # one: ``config_hash`` differs between experiments by design, so only this can say
               # whether two rows were built on the same ``config.yaml`` (item 8b)
               "base_config_hash": config_hash(cfg0, {"kind": "baseline"}),
               "months": int(len(pm)),
               "method_version": METHOD_VERSION, **vintage, **code,
               "summary": summarise(pm),
               # the monthly series themselves (2026-10-15), so a later check reads them, not a rerun
               "ic_by_month": {m: round(float(v), 5) for m, v in pm["ic"].items() if pd.notna(v)},
               "tmu_by_month": {m: round(float(v), 6) for m, v in pm["top_minus_universe"].items() if pd.notna(v)}}
        if "n_common" in pm.columns:
            # what the comparison was measured over, month by month, and the baseline's own reading
            # on that same set - so the difference can be rebuilt from the row without a rerun (8a)
            res["n_common_by_month"] = {m: int(v) for m, v in pm["n_common"].items() if pd.notna(v)}
            res["base_ic_by_month"] = {m: round(float(v), 5) for m, v in pm["base_ic"].items() if pd.notna(v)}
        LEDGER.parent.mkdir(parents=True, exist_ok=True)
        with LEDGER.open("a", encoding="utf-8") as f:
            f.write(json.dumps(res) + "\n")
        results.append(res)
        s = res["summary"]
        print(f"{e['id']:28} IC disc {s['discovery']['ic'].get('mean')}  hold {s['holdout']['ic'].get('mean')}"
              + (f"  vs base hold t {s['holdout']['ic_vs_baseline'].get('t')}" if "ic_vs_baseline" in s['holdout'] else ""),
              flush=True)
    return results


# --------------------------------------------------------------------------- the report
def _z_two_sided(alpha: float) -> float:
    """The normal quantile for a two-sided test at ``alpha`` (bisection on erfc; no scipy)."""
    lo, hi = 0.0, 10.0
    for _ in range(100):
        mid = (lo + hi) / 2
        if math.erfc(mid / math.sqrt(2)) > alpha:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def detectable(se: float | None, n_tests: int, n: int | None = None) -> float | None:
    """The smallest true difference a comparison with standard error ``se`` over ``n`` months
    detects 80% of the time at the engine's bar (Bonferroni over ``n_tests`` and |t| >= 3).
    "Not distinguishable" means "smaller than this", never "equal" - plan/research-engine.md queue
    item 2 (2026-10-15). Given ``n``, both the bar and the 80%-power quantile are Student's t on
    n - 1 degrees of freedom (2026-10-16); without it, the normal curve."""
    if not se:
        return None
    df = (n - 1) if n and n > 1 else None
    power = t_critical(0.40, df) if df else 0.84          # the one-sided 80% quantile
    return round((pass_bar(n_tests, n) + power) * se, 4)


def method_note(methods: list[int]) -> str:
    """The report's line on how its rows were measured. A ledger holding more than one method
    version is flagged exactly as one holding more than one data version is: rows measured
    differently do not compare, and the remedy is a rerun, not a footnote (queue item 8a)."""
    if len(methods) == 1:
        return f"Method: every row was measured the same way (version {methods[0]})."
    return ("**Method: the rows below were measured in more than one way (version "
            + ", ".join(map(str, methods)) + ")** - how a comparison is computed changed, so rows of "
            "different method versions do not compare with each other any more than rows built on "
            "different data do. Rerun to bring them level.")


def comparable_provenance(row: dict, base: dict) -> bool:
    """Whether ``row`` was built on the same baseline weighting and the same record contents as the
    baseline row it would be differenced against (item 8b). A field absent from *both* rows is the
    pre-8b ledger and is left comparable - the fields it is missing did not exist, so claiming they
    disagree would be as false as claiming they agree. A field present on one row only *is* a
    disagreement: that row is known to have run on something the other cannot name."""
    return all(row.get(k, "unrecorded") == base.get(k, "unrecorded")
               for k in ("base_config_hash", "content_hash"))


def _build_inputs_moved(rows: list[dict]) -> list[str]:
    """Which recorded build inputs differ across ``rows`` without ``content_hash`` differing.

    These reach a row only through the monthly records, so they cannot have changed a number -
    see ``SOURCES_READ_AT_RUN``. Reported, never alarmed on."""
    seen: dict[str, set] = {}
    for r in rows:
        for k, v in (r.get("content_parts") or {}).items():
            if k not in DECIDING_PARTS:
                seen.setdefault(k, set()).add(v)
    return sorted(k for k, vals in seen.items() if len(vals) > 1)


def provenance_note(rows: list[dict]) -> str:
    """The report's line on the code and the baseline weighting its rows ran on (item 8b).

    Two things can differ between rows without the data version or the method version moving, and
    both change a number: the code, and ``config.yaml``'s own weights - which every transform
    starts from, so a change there moves the baseline *and* every row measured against it. Mixed
    values are flagged the way a mixed data version is, because the remedy is the same: rerun.

    **Which field decides that is the whole point.** The flag keys on ``code_hash`` - the content of
    every file in ``RESULT_PATHS`` - and never on ``code_version``, which is a human-readable
    locator. ``code_version`` moves whenever *any* commit lands, so committing a log entry or a plan
    between ``run`` and ``evaluate`` split it while the code was byte-identical, and the remedy the
    flag prescribes (rerun) would have reproduced the same numbers exactly. Measured on 2026-10-18:
    two locators, one ``code_hash``, 0 numeric differences across 29 ids. A differing locator with an
    identical hash is reported as information and not as an alarm - flag on the thing that can
    change a number, not on the thing that merely moves."""
    if not rows:
        return "Provenance: no runs in the ledger."
    versions = sorted({r.get("code_version", "unrecorded") for r in rows})
    hashes = sorted({r.get("code_hash", "unrecorded") for r in rows})
    configs = sorted({r.get("base_config_hash", "unrecorded") for r in rows})
    contents = sorted({r.get("content_hash", "unrecorded") for r in rows})
    out, locator = [], ""
    if len(hashes) == 1 and len(versions) == 1:
        out.append(f"every row ran on the same code (`{versions[0]}`)")
    elif len(hashes) == 1:
        out.append(f"every row ran on the same code (`{hashes[0]}`)")
        locator = (" The rows were run from more than one commit (`" + "`, `".join(versions)
                   + "`), but every file that can change a number was byte-identical across them:"
                     " the locator moved, the code did not.")
    else:
        out.append("**the rows ran on more than one version of the code (`" + "`, `".join(hashes)
                   + "`, from `" + "`, `".join(versions) + "`)** - rerun to bring them level")
    if len(configs) == 1:
        out.append(f"on the same baseline weighting (`{configs[0]}`)")
    else:
        out.append("**and on more than one baseline weighting (`" + "`, `".join(configs)
                   + "`)** - `config.yaml` changed, which moves the baseline every row is "
                     "differenced against, so these rows do not compare with each other")
    if len(contents) > 1:
        out.append("**and on monthly records whose contents differ (`" + "`, `".join(contents)
                   + "`)** - the member lists may match while the numbers inside them do not")
    elif _build_inputs_moved(rows):
        # the `locator` line's counterpart for the data (2026-11-10): a build input moved while
        # the months the experiments read did not, so no number can have changed. Information.
        locator += (" A source the months were *built* from differs between rows (`"
                    + "`, `".join(_build_inputs_moved(rows)) + "`) while the monthly records"
                    " themselves were byte-identical: the filings cache was refreshed, the"
                    " records were not rebuilt, and no number moved.")
    dirty = sorted({r.get("code_version", "") for r in rows if str(r.get("code_version", "")).endswith("-dirty")})
    lead = ("Provenance: " if len(hashes) == 1 and len(configs) == 1 and len(contents) == 1
            and not dirty else "**Provenance:** ")
    tail = ("" if not dirty else " **Rows marked `-dirty` ran from an edited tree and cannot be "
            "reproduced exactly; `run` has refused that since 2026-10-18.**")
    return lead + ", ".join(out) + "." + locator + tail


def _vs_cell(vs: dict, n_tests: int) -> str:
    if not vs:
        return "-"
    d = detectable(vs.get("se"), n_tests, vs.get("n"))
    return f"{vs.get('mean', 0):+.3f} ({vs.get('t')}" + (f"; sees {d:.3f})" if d is not None else ")")


def _presample_cells(s: dict, n_tests: int = 1) -> str:
    p = s.get("presample")
    if not p:
        return " | "
    vs = p.get("ic_vs_baseline", {})
    return (f"{p['ic'].get('mean', 0):+.3f} ({p['ic'].get('t')})"
            + " | " + _vs_cell(vs, n_tests))



def verdict(e: dict, res: dict, n_tests: int) -> str:
    """The pre-registered prediction against what happened, in words, judged on the held-out months."""
    if e.get("void"):
        return "VOID - " + e["void"]
    s = res["summary"]
    if "ic_vs_baseline" not in s["holdout"]:
        return "baseline"
    d, h = s["discovery"]["ic_vs_baseline"], s["holdout"]["ic_vs_baseline"]
    bonf = 0.05 / max(n_tests, 1)
    sig_d = p_value(d) < 0.05
    sig_h = p_value(h) < 0.05
    if sig_d and sig_h and np.sign(d.get("mean", 0)) == np.sign(h.get("mean", 0)):
        word = "better" if h["mean"] > 0 else "worse"
        strong = " and clears the multiple-testing bar" if p_value(h) < bonf and abs(h.get("t", 0)) >= HLZ_T else \
            ", but not the multiple-testing bar"
        return f"{word} than the baseline in both periods{strong}"
    if sig_d and not sig_h:
        return "looked different in discovery; did not hold out"
    if sig_h and not sig_d:
        return "different only in the held-out months - not confirmed"
    return "not distinguishable from the baseline"


def verdict_presample(e: dict, res: dict, n_tests: int) -> str:
    """The pre-registered rule for 2012-2019 (registry.yaml ``presample``), in words."""
    if e.get("void"):
        return "void"
    s = res["summary"]
    if "presample" not in s:
        return "not run on 2012-2019"
    if "ic_vs_baseline" not in s["presample"]:
        return "baseline"
    d, ref = s["presample"]["ic_vs_baseline"], s["all"]["ic_vs_baseline"]
    bonf = 0.05 / max(n_tests, 1)
    if p_value(d) < bonf and abs(d.get("t", 0)) >= HLZ_T:
        same = np.sign(d.get("mean", 0)) == np.sign(ref.get("mean", 0))
        word = "better" if d["mean"] > 0 else "worse"
        return (f"{word} in 2012-2019 beyond the multiple-testing bar, "
                + ("the same direction as 2020-2026" if same else "the opposite direction to 2020-2026"))
    if p_value(d) < 0.05:
        return "p < 0.05 in 2012-2019 only - about 1 in 20 would by chance"
    return "not distinguishable in 2012-2019"


# --------------------------------------------------------------------------- evaluations
# An *evaluation* asks a different question from an experiment: not "does this weighting rank
# better" but "what would this construction rule have done" - the trading bot's own rule, on the
# baseline's rankings. Registered the same way (``registry.yaml`` ``evaluations:``), kept in the same
# ledger, judged against a prediction written before the run. Added 2026-10-15
# (plan/research-engine.md queue item 4).
def load_evaluations() -> list[dict]:
    return yaml.safe_load(REGISTRY.read_text(encoding="utf-8")).get("evaluations") or []


def bot_month_inputs(months: dict, cfg: dict) -> dict:
    """Each month's ranking with what the bot reads: rank, sector and the two trap flags, set by
    the engine's own functions in the live run's order (composite, flags, rank)."""
    out = {}
    for m, (metrics, state) in months.items():
        r = v2.rank_month(metrics.copy(), cfg, state)
        with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
            warnings.simplefilter("ignore")
            r = v2.fe.apply_value_trap_flags(r, cfg)
            r = v2.fe.apply_growth_trap_flags(r, cfg)
        out[m] = r[["Ticker", "Rank", "Sector", "Value_Trap_Flag", "Growth_Trap_Flag"]].sort_values("Rank")
    return out


def stop_loss_inputs(months: list[str]) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """What a within-month stop reads: the month-end prices each stop is measured from, and per
    month the adjusted closes of every trading day after that month-end up to and including the
    next one.

    The prices are ``month_end_prices`` - the same frame ``forward_returns`` divides - and the paths
    come from the same ``daily_wide`` panel, so a month in which no stop triggers reproduces the
    unstopped simulation exactly rather than approximately. ``tests/test_v2_experiments.py``
    asserts that identity on the registered rule."""
    daily = pd.read_parquet(ROOT / "cache" / "v2_daily.parquet")
    nxt = (pd.Timestamp(months[-1]) + pd.offsets.MonthEnd(1)).strftime("%Y-%m-%d")
    prices = br.month_end_prices(daily, list(months) + [nxt])
    wide = br.daily_wide(daily)
    paths = {m: wide[(wide.index > pd.Timestamp(m)) & (wide.index <= pd.Timestamp(nm))]
             for m, nm in zip(months, list(months[1:]) + [nxt])}
    return prices, paths


def stop_return(ticker: str, p0: float, path: pd.DataFrame, stop: float) -> float | None:
    """The return a stop-loss sale realises, or ``None`` if the stop never triggers this month.

    Han, Zhou & Zhu (2016), SSRN 2407199, section III pp. 5-6: ``p0`` is the close at the end of the
    previous month, when the portfolio is formed, and the stop triggers the first time the price
    passes below ``(1 - L) * p0``. Two differences from the paper, both registered under this
    evaluation's ``construction_note`` and neither free to change here: the paper reads the day's
    *lowest* price where this reads the close (the daily panel carries no intraday range), and the
    paper waits a day and sells at a limit ``(1 - L/2)(1 - L) * p0`` where this sells at the
    triggering close. Proceeds are cash for the rest of the month; the paper earns T-bills on them.
    """
    if path is None or p0 is None or not np.isfinite(p0) or p0 <= 0:
        return None
    s = path.get(ticker)
    if s is None:
        return None
    hit = s[s <= p0 * (1 - stop)]
    if hit.empty:
        return None
    return float(hit.iloc[0]) / p0 - 1


def simulate_bot(inputs: dict, fwd: pd.DataFrame, rule: dict, start_equity: float = 100_000.0,
                 stop_prices: pd.DataFrame | None = None,
                 stop_paths: dict[str, pd.DataFrame] | None = None) -> pd.DataFrame:
    """The bot's ``plan_rebalance`` (screener-bot ``bot/strategy.py``, v1.1) applied once a month.

    Exits: a holding ranked worse than ``sell_rank``, or missing from the month's ranking, is sold.
    Entries: empty slots up to ``target_count`` are filled from the best-ranked names not held before
    the month's sells, skipping trap-flagged names and any that would put more than
    ``max_per_sector`` in one sector, each sized at the smaller of an equal share of equity after the
    cash reserve and an equal share of the cash available. No new buys while equity is
    ``drawdown_halt_pct`` below its peak. Every traded dollar costs ``cost_bps``. Positions drift with
    their returns between months; cash earns nothing.

    ``rule["stop_loss_pct"]``, when set, adds Han, Zhou & Zhu's (2016) sell stop: a holding whose
    close falls that far below its price at the start of the month is sold at that close and its
    slot stays in cash until the next rebalance (``stop_return``). It needs ``stop_prices`` and
    ``stop_paths`` from ``stop_loss_inputs``, and refuses to run without them rather than quietly
    simulating no stop at all.

    Differences from the live bot, all stated in the report: monthly, not weekly; a name missing from
    a month's ranking is sold at once (the bot waits a few runs); no order-size cap or minimum."""
    target, sell_rank = int(rule["target_count"]), int(rule["sell_rank"])
    cap, reserve = int(rule["max_per_sector"]), float(rule["cash_reserve_pct"]) / 100
    cost, halt = float(rule["cost_bps"]) / 10_000, float(rule["drawdown_halt_pct"]) / 100
    stop = float(rule.get("stop_loss_pct") or 0) / 100
    if stop and (stop_prices is None or stop_paths is None):
        raise ValueError("stop_loss_pct needs stop_prices and stop_paths (stop_loss_inputs)")
    pos: dict[str, float] = {}
    cash, peak = start_equity, start_equity
    rows = []
    for m in sorted(inputs):
        if m not in fwd.index:
            continue
        g = inputs[m]
        ranks = dict(zip(g["Ticker"], g["Rank"]))
        sector = dict(zip(g["Ticker"], g["Sector"]))
        equity = cash + sum(pos.values())
        peak = max(peak, equity)
        held_before = set(pos)
        traded = 0.0
        for t in sorted(pos):
            if t not in ranks or ranks[t] > sell_rank:
                v = pos.pop(t)
                cash += v * (1 - cost)
                traded += v
        halted = equity < peak * (1 - halt)
        bought = 0
        if not halted and target - len(pos) > 0:
            slots = target - len(pos)
            counts: dict = {}
            for t in pos:
                counts[sector.get(t)] = counts.get(sector.get(t), 0) + 1
            cands = []
            for t, s, vt, gt in zip(g["Ticker"], g["Sector"], g["Value_Trap_Flag"], g["Growth_Trap_Flag"]):
                if len(cands) == slots:
                    break
                if t in held_before or bool(vt) or bool(gt):
                    continue
                if cap and counts.get(s, 0) >= cap:
                    continue
                counts[s] = counts.get(s, 0) + 1
                cands.append(t)
            if cands:
                each = min(equity * (1 - reserve) / target, max(cash - equity * reserve, 0) / len(cands))
                if each > 0:
                    for t in cands:
                        pos[t] = each * (1 - cost)
                        cash -= each
                        traded += each
                    bought = len(cands)
        r = fwd.loc[m]
        stopped = 0
        for t in sorted(pos):
            s = None
            if stop:
                p0 = stop_prices.loc[m].get(t) if m in stop_prices.index else None
                s = stop_return(t, p0, stop_paths.get(m), stop)
            if s is None:
                x = r.get(t)
                pos[t] *= 1 + (float(x) if pd.notna(x) else 0.0)
            else:
                v = pos.pop(t) * (1 + s)
                cash += v * (1 - cost)
                traded += v
                stopped += 1
        after = cash + sum(pos.values())
        uni = r.reindex(g["Ticker"]).astype(float)
        rows.append({"month": m, "ret": after / equity - 1, "universe": float(uni.mean()),
                     "index": float(r.get("^SP500TR")) if pd.notna(r.get("^SP500TR")) else np.nan,
                     "turnover": traded / 2 / equity, "held": len(pos), "bought": bought,
                     "halted": bool(halted), "stopped": stopped})
    out = pd.DataFrame(rows).set_index("month")
    out["excess"] = out["ret"] - out["universe"]
    out["excess_index"] = out["ret"] - out["index"]
    return out


def _drawdown(rets: pd.Series) -> float | None:
    rets = rets.dropna()
    if len(rets) < 2:
        return None
    w = (1 + rets).cumprod()
    return round(float((w / w.cummax() - 1).min()), 4)


def summarise_evaluation(pm: pd.DataFrame) -> dict:
    out = {}
    for name, (a, b) in (("discovery", DISCOVERY), ("holdout", HOLDOUT), ("all", SAMPLE),
                         ("presample", PRESAMPLE)):
        sl = pm[(pm.index >= a) & (pm.index <= b)]
        if len(sl) < 3:
            continue
        out[name] = {"ret": _stats(sl["ret"]), "excess": _stats(sl["excess"]),
                     "excess_index": _stats(sl["excess_index"]),
                     "turnover_a_year": round(float(sl["turnover"].mean() * 12), 3),
                     "max_drawdown": _drawdown(sl["ret"]), "universe_max_drawdown": _drawdown(sl["universe"]),
                     # the two figures a stop-loss is supposed to move (Han, Zhou & Zhu 2016,
                     # Table I: the worst month is the paper's headline), recorded for every
                     # evaluation so the stopped and unstopped rules are read off one table
                     "worst_month": round(float(sl["ret"].min()), 4),
                     "universe_worst_month": round(float(sl["universe"].min()), 4),
                     "months_with_a_stop": int((sl["stopped"] > 0).sum()),
                     "positions_stopped": int(sl["stopped"].sum()),
                     "months_halted": int(sl["halted"].sum()), "mean_held": round(float(sl["held"].mean()), 1)}
    return out


def run_evaluations(ids: list[str] | None = None) -> list[dict]:
    evs = load_evaluations()
    if ids:
        unknown = [i for i in ids if i not in {e["id"] for e in evs}]
        if unknown:
            raise SystemExit(f"not registered (register before running): {unknown}")
    refuse_edited_tree()
    months = load_months()
    fwd = forward_returns(sorted(months))
    vintage = data_fingerprint(months) | content_fingerprint()
    code = code_fingerprint()
    cfg0 = base_config()
    inputs = bot_month_inputs(months, cfg0)
    stop_prices, stop_paths = (stop_loss_inputs(sorted(months))
                               if any(e["rule"].get("stop_loss_pct") for e in evs) else (None, None))
    results = []
    for e in evs:
        if ids and e["id"] not in ids:
            continue
        pm = simulate_bot(inputs, fwd, e["rule"], stop_prices=stop_prices, stop_paths=stop_paths)
        res = {"id": e["id"], "kind": "evaluation", "run_at": datetime.now().isoformat(timespec="seconds"),
               "commit": git_commit(), "months": int(len(pm)), "method_version": METHOD_VERSION,
               "base_config_hash": config_hash(cfg0, {"kind": "baseline"}),
               **vintage, **code, "summary": summarise_evaluation(pm),
               "by_month": {m: {k: (round(float(r[k]), 6) if pd.notna(r[k]) else None)
                                for k in ("ret", "universe", "index", "turnover")}
                                | {"stopped": int(r["stopped"])}
                            for m, r in pm.iterrows()}}
        with LEDGER.open("a", encoding="utf-8") as f:
            f.write(json.dumps(res) + "\n")
        results.append(res)
        for p, s in res["summary"].items():
            print(f"{e['id']} {p}: excess vs universe {s['excess'].get('mean')} (t {s['excess'].get('t')}), "
                  f"turnover {s['turnover_a_year']}/yr, max dd {s['max_drawdown']}, "
                  f"worst month {s['worst_month']}, stops {s['positions_stopped']}", flush=True)
    return results


def _evaluation_lines(latest: dict) -> list[str]:
    evs = load_evaluations()
    if not evs:
        return []
    lines = ["", "## Evaluations - what a construction rule would have done", "",
             "The baseline's rankings, run through a trading rule month by month. Excess is against the "
             "equal-weighted average of every stock ranked that month; *vs index* against the S&P 500 "
             "total-return index. Costs included; no taxes.", "",
             "| Evaluation | Period | Return a month | Excess vs universe (t) | vs index (t) | Turnover a year | Max drawdown (universe) | Worst month (universe) | Stops | Months halted |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for e in evs:
        r = latest.get(e["id"])
        if not r:
            lines.append(f"| {e['id']} | not run | | | | | | | | |")
            continue
        for p in ("discovery", "holdout", "presample"):
            s = r["summary"].get(p)
            if not s:
                continue
            lines.append(f"| {e['id']} | {p} | {s['ret'].get('mean', 0) * 100:+.2f}% | "
                         f"{s['excess'].get('mean', 0) * 100:+.2f}% ({s['excess'].get('t')}) | "
                         f"{s['excess_index'].get('mean', 0) * 100:+.2f}% ({s['excess_index'].get('t')}) | "
                         f"{s['turnover_a_year'] * 100:.0f}% | {s['max_drawdown']} ({s['universe_max_drawdown']}) | "
                         f"{s.get('worst_month')} ({s.get('universe_worst_month')}) | "
                         f"{s.get('positions_stopped', 0)} in {s.get('months_with_a_stop', 0)} mo | "
                         f"{s['months_halted']} |")
    for e in evs:
        lines += ["", f"**{e['id']}** - predicted: {e.get('prediction', '')} Differences from the live rule: "
                  f"{e.get('differences', '')}"]
        if e.get("construction_note"):
            lines += [f"How it is built here, against the paper it cites: {e['construction_note']}"]
    return lines


# --------------------------------------------------------------------------- controls (item 4(c))
# A *control* asks a third question, neither "does this weighting rank better" (an experiment) nor
# "what would this rule have done" (an evaluation): **can this design see a signal at all?** It holds
# the weighting fixed and changes the data - the look-ahead arm scores every month on the filings as
# they stand at the build date, which is backtest v1's design built on purpose and worth about +0.05
# of monthly IC (research/2026-10-15-pit-record-validation.md section 5c).
#
# Why it belongs in the ledger rather than in a measurement file. Twenty-nine experiments report "not
# distinguishable from the baseline", and a reader is entitled to ask whether that is a fact about the
# weightings or about the test. A null result cannot answer that for itself: it needs a case where the
# answer is known. Fed the look-ahead arm, the paired comparison must report a large positive
# difference - and if it does not, every null verdict in the ledger is uninterpretable until the cause
# is found. The public research page has asserted this since 2026-10-15 ("The test can see a signal
# when there is one") on the strength of a measurement that was never a ledger row and was built on
# monthly records since rebuilt twice; from here the sentence has a row that reruns with everything
# else, which is the only way it can stay true.
#
# Three things a control must never become: an alternative (its data does not exist at the moment a
# real decision would be made), a term in the multiple-testing denominator, or support for a weighting
# change. It is deliberately cheating, which is further from decision-grade than anything else here.
CONTROL_COLS = ("month", "Ticker", "Composite")


def control_scores(entry: dict, root: Path = ROOT) -> tuple[pd.DataFrame, dict]:
    """One control arm's pre-built monthly scores, plus the provenance of the file they came from.

    A control arm is built by a separate command (``built_by`` in the registry), not by a transform
    here, so the row has to name that file **by content**: ``content_hash`` covers the point-in-time
    monthly records - the *baseline* side of this pairing - and cannot see the arm's file at all. A
    control row that did not name its own scores by SHA-256 could be neither reproduced nor
    falsified, and it would go on reading as current after the arm was rebuilt.
    """
    p = root / entry["scores"]
    if not p.is_file():
        raise SystemExit(f"{entry['id']}: {entry['scores']} is not built - run: "
                         f"{entry.get('built_by', '?')}")
    df = pd.read_parquet(p)
    missing = [c for c in CONTROL_COLS if c not in df.columns]
    if missing:
        raise SystemExit(f"{entry['id']}: {entry['scores']} is missing {missing}")
    df = df.copy()
    df["month"] = df["month"].astype(str)
    lo, hi = (str(x) for x in entry["window"])
    df = df[(df["month"] >= lo) & (df["month"] <= hi)]
    if df.empty:
        raise SystemExit(f"{entry['id']}: no months inside the registered window {lo}..{hi}")
    return df, {"scores": entry["scores"], "scores_sha256": _file_sha256(p)[:16],
                "built_by": entry.get("built_by", ""), "window": [lo, hi],
                "months": int(df["month"].nunique()), "stock_months": int(len(df))}


def refuse_undisclosed_controls(entries: list[dict]) -> None:
    """A control's outcome is known by construction - that is what makes it a control - so a control
    that does not say so is a false pre-registration dressed as a real one. The field is the same one
    the seven ``only-*`` experiments use, and the report marks both kinds with the same dagger."""
    bad = [e["id"] for e in entries if not e.get("outcome_known_at_registration")]
    if bad:
        raise SystemExit("a control's outcome is known before it runs, so it must disclose it with "
                         f"outcome_known_at_registration: {bad}")


def run_controls(ids: list[str] | None = None) -> list[dict]:
    """Run the registered controls through the engine's own pairing - never a second implementation.

    The arm's pre-built monthly scores take the place of ``rank_all``'s output and go through the
    same ``per_month`` with the same ``baseline_scores``, so the difference is measured over the
    months and the stocks the two rankings share, exactly as every experiment's is.
    """
    reg = load_controls()
    by_id = {e["id"]: e for e in reg}
    if ids:
        unknown = [i for i in ids if i not in by_id]
        if unknown:
            raise SystemExit(f"not registered (register before running): {unknown}")
    todo = [e for e in reg if not ids or e["id"] in ids]
    if not todo:
        return []
    refuse_undisclosed_controls(todo)
    refuse_edited_tree()
    months = load_months()
    if not months:
        raise SystemExit("no cached monthly metrics - run backtest_v2.py first")
    fwd = forward_returns(sorted(months))
    vintage = data_fingerprint(months) | content_fingerprint()
    code = code_fingerprint()
    cfg0 = base_config()
    base_scores = rank_all(months, cfg0)
    results = []
    for e in todo:
        scores, prov = control_scores(e)
        pm = per_month(scores, fwd, baseline_scores=base_scores)
        res = {"id": e["id"], "kind": "control",
               "run_at": datetime.now().isoformat(timespec="seconds"),
               "commit": git_commit(),
               # the weighting is the baseline's, unchanged: what differs is the data, so the two
               # hashes below are deliberately the only thing this row shares with an experiment's
               "config_hash": config_hash(cfg0, {"kind": "control"}),
               "base_config_hash": config_hash(cfg0, {"kind": "baseline"}),
               "months": int(len(pm)), "method_version": METHOD_VERSION,
               **vintage, **code, "control_data": prov,
               "summary": summarise(pm),
               "ic_by_month": {m: round(float(v), 5) for m, v in pm["ic"].items() if pd.notna(v)},
               "tmu_by_month": {m: round(float(v), 6) for m, v in pm["top_minus_universe"].items()
                                if pd.notna(v)}}
        if "n_common" in pm.columns:
            res["n_common_by_month"] = {m: int(v) for m, v in pm["n_common"].items() if pd.notna(v)}
            res["base_ic_by_month"] = {m: round(float(v), 5) for m, v in pm["base_ic"].items()
                                       if pd.notna(v)}
        LEDGER.parent.mkdir(parents=True, exist_ok=True)
        with LEDGER.open("a", encoding="utf-8") as f:
            f.write(json.dumps(res) + "\n")
        results.append(res)
        vs = res["summary"].get("all", {}).get("ic_vs_baseline", {})
        print(f"{e['id']:28} vs baseline {vs.get('mean')} (t {vs.get('t')}) "
              f"over {res['months']} months", flush=True)
    return results


def control_verdict(e: dict, res: dict, n_tests: int) -> dict:
    """A control's pre-registered rule (``passes_if``) against what happened.

    Two separate questions, kept separate because they fail for different reasons and only one of
    them is about the engine:

    * **Did the design see it?** The same bar every experiment is judged against - p < 0.05/N and
      |t| >= the registered minimum, in the registered direction. This is what the control exists to
      establish, and a control that is not seen invalidates every null verdict in the ledger.
    * **Did it land inside the registered band?** A check on the *prediction*. A control that is seen
      but lands outside its band has still done its job; the band is reported, never used to decide
      whether the test works.
    """
    rule = e.get("passes_if") or {}
    period = rule.get("period", "all")
    st = (res.get("summary") or {}).get(period, {}).get("ic_vs_baseline", {})
    if not st:
        return {"ran": False, "sees": None, "period": period, "words": "not run"}
    mean, t = st.get("mean") or 0.0, st.get("t") or 0.0
    want = rule.get("direction", "positive")
    right_way = (mean > 0) if want == "positive" else (mean < 0)
    sees = bool(p_value(st) < 0.05 / max(n_tests, 1)
                and abs(t) >= float(rule.get("min_abs_t", HLZ_T)) and right_way)
    band = rule.get("band")
    in_band = None if not band else bool(float(band[0]) <= mean <= float(band[1]))
    words = ("the design sees it" if sees else
             "**the design did NOT see it** - until that is explained, every "
             "\"not distinguishable\" verdict above says nothing either way")
    if in_band is True:
        words += ", inside the band registered beforehand"
    elif in_band is False:
        words += f", outside the band registered beforehand ({float(band[0]):+.3f} to {float(band[1]):+.3f})"
    return {"ran": True, "sees": sees, "in_band": in_band, "mean": mean, "t": t, "n": st.get("n"),
            "detectable": detectable(st.get("se"), n_tests, st.get("n")), "period": period,
            "words": words}


def _control_lines(latest: dict, n_tests: int) -> list[str]:
    ctrls = load_controls()
    if not ctrls:
        return []
    lines = ["", "## Controls - can this test see a signal at all?", "",
             "A control holds the weighting fixed and changes the data, so its answer is known to be "
             "large before it runs. It is **not** an alternative anyone could choose - its data does "
             "not exist at the moment a real decision would be made - and it is **not** counted in "
             "the multiple-testing bar. It is the evidence that the verdicts above mean *there was "
             "nothing to find* rather than *this test cannot see anything*.", "",
             "| Control | Period | vs baseline (t; sees) | Months | The arm's own IC | The baseline, "
             "same stocks | Verdict |", "|---|---|---|---|---|---|---|"]
    for e in ctrls:
        r = latest.get(e["id"])
        if not r:
            lines.append(f"| {e['id']} | not run | | | | | |")
            continue
        v = control_verdict(e, r, n_tests)
        s = r["summary"].get(v.get("period", "all"), {})
        base_common = s.get("baseline_ic_on_common")
        lines.append(f"| {e['id']}{KNOWN_MARK} | {v.get('period')} | "
                     + _vs_cell(s.get("ic_vs_baseline", {}), n_tests)
                     + f" | {r.get('months')} | {s.get('ic', {}).get('mean', 0):+.3f} | "
                     + (f"{base_common:+.3f}" if base_common is not None else "-")
                     + f" | {v['words']} |")
    for e in ctrls:
        lines += ["", f"**{e['id']}** - built by `{e.get('built_by', '')}`. Predicted: "
                  f"{e.get('prediction', '')}", "",
                  f"What would count as a failure, written before the run: {e.get('fails_if', '')}", "",
                  f"What is new here and what was already on file: {e.get('differences', '')}"]
        r = latest.get(e["id"])
        d = (r or {}).get("control_data") or {}
        if d:
            lines += ["", f"Scores read from `{d.get('scores')}`, SHA-256 `{d.get('scores_sha256')}`, "
                      f"{d.get('months')} months and {d.get('stock_months'):,} stock-months. The "
                      "point-in-time records it is paired against are named by this row's own "
                      "`content_hash`; the arm's own file is named here, because `content_hash` is "
                      "the monthly records and cannot see it."]
    return lines


# --------------------------------------------------------------------------- universe tests (4(d))
# 2026-12-03. An experiment changes the weighting and a control changes the filings; a universe test
# changes WHO IS IN THE MONTHS and holds everything else fixed. The first one is the survivorship
# test of Size's 2012-2019 lead (``only-size-extended``): the registered ``only-size`` transform and
# the baseline, measured once on the months every other row reads and once on a build that also
# carries the departed members a free, identity-checked price series exists for.
#
# Everything a universe test may decide was fixed in ``registry.yaml`` before any of this code or any
# extended month existed - who is admitted, the statistic, the prediction and a ONE-SIDED reading.
# This section implements that registration and adds no choice to it. The two leads come from the
# engine's own ``rank_all`` and ``per_month`` (method version 2), exactly as an experiment's do, so
# the lead on the current months has to reproduce the ledger's own ``only-size`` row, and the row
# says whether it did.
#
# Like a control it is never an alternative, never a term in the multiple-testing denominator and
# never support for a weighting change. On this design it can only remove an explanation.
UNIVERSE_IGNORED_COLUMNS = ("_stmt_age_days",)   # measured from the wall clock at build time; display only


def load_universe_tests() -> list[dict]:
    """The registered universe tests (``universe_tests:``). Their own section for the reason
    controls have one: an entry here has no ``transform`` of its own."""
    return yaml.safe_load(REGISTRY.read_text(encoding="utf-8")).get("universe_tests") or []


def _dir_fingerprint(d: Path) -> dict:
    """A directory of monthly records by content - what ``content_fingerprint`` records for the
    current months, for another build's."""
    h, n = hashlib.sha256(), 0
    for p in sorted(d.glob("*.parquet")):
        h.update((p.name + ":" + _file_sha256(p) + ";").encode("utf-8"))
        n += 1
    return {"month_files": h.hexdigest()[:16] if n else "none", "month_file_count": n}


def universe_data(entry: dict, root: Path = ROOT) -> dict:
    """What the extended side of a universe test was built from, by content. ``content_hash`` is the
    current months and cannot see any of it, so the row names it here and the rerun tool compares
    it with the disk (``scripts/rerun_experiments.py``)."""
    ext = entry["extended_universe"]
    mdir = root / ext["metrics"]
    out = {"metrics": ext["metrics"], "built_by": ext.get("built_by", ""), **_dir_fingerprint(mdir)}
    rec = mdir / Path(BUILD_RECORD).name
    try:
        out["base_run"] = json.loads(rec.read_text(encoding="utf-8")).get("base_run", "unrecorded")
    except (OSError, ValueError):
        out["base_run"] = "unrecorded"
    out["inputs"] = {name: (_file_sha256(root / rel)[:16] if (root / rel).is_file() else "missing")
                     for name, rel in v2.EXTENDED_INPUTS.items()}
    return out


def only_rows_were_added(current: dict, extended: dict) -> dict:
    """Whether the extended months are the current months **plus rows**. Every member the current
    build carries should be in the extended build with identical metrics - the metrics are computed
    per stock, before any peer comparison - so a difference here is a difference in the two builds'
    inputs (a refreshed filings cache, another live run's sectors), and the change the test reports
    would carry it. Counted and published with the row, never repaired here."""
    out = {"months": 0, "current_rows": 0, "extended_rows": 0, "added_rows": 0,
           "current_rows_missing_from_extended": 0, "common_rows_differing": 0, "columns_differing": {}}
    for m in sorted(set(current) & set(extended)):
        a, b = current[m][0], extended[m][0]
        out["months"] += 1
        out["current_rows"] += len(a)
        out["extended_rows"] += len(b)
        b_by = b.set_index("Ticker")
        common = [t for t in a["Ticker"] if t in b_by.index]
        out["current_rows_missing_from_extended"] += len(a) - len(common)
        out["added_rows"] += len(b) - len(common)
        x, y = a.set_index("Ticker").loc[common], b_by.loc[common]
        bad = pd.Series(False, index=x.index)
        for col in x.columns:
            if col in UNIVERSE_IGNORED_COLUMNS or col not in y.columns:
                continue
            ne = ~((x[col] == y[col]) | (x[col].isna() & y[col].isna()))
            if ne.any():
                out["columns_differing"][col] = out["columns_differing"].get(col, 0) + int(ne.sum())
                bad |= ne
        out["common_rows_differing"] += int(bad.sum())
    return out


def run_universe_tests(ids: list[str] | None = None) -> list[dict]:
    """Run the registered universe tests, each lead through the engine's own pairing."""
    reg = load_universe_tests()
    by_id = {e["id"]: e for e in reg}
    if ids:
        unknown = [i for i in ids if i not in by_id]
        if unknown:
            raise SystemExit(f"not registered (register before running): {unknown}")
    todo = [e for e in reg if not ids or e["id"] in ids]
    if not todo:
        return []
    refuse_edited_tree()
    experiments = {e["id"]: e for e in load_registry()}
    current_all = load_months()
    if not current_all:
        raise SystemExit("no cached monthly metrics - run backtest_v2.py first")
    vintage = data_fingerprint(current_all) | content_fingerprint()
    code = code_fingerprint()
    cfg0 = base_config()
    results = []
    for e in todo:
        tr = experiments[e["experiment"]]["transform"]
        cfg = apply_transform(cfg0, tr)
        lo, hi = (str(x) for x in e["window"])
        ext_dir = ROOT / e["extended_universe"]["metrics"]
        arms = {"current": ({m: v for m, v in current_all.items() if lo <= m <= hi}, None),
                "extended": ({m: v for m, v in load_months(ext_dir).items() if lo <= m <= hi},
                             ROOT / v2.EXTENDED_DAILY)}
        if not arms["extended"][0]:
            raise SystemExit(f"{e['id']}: no months in {e['extended_universe']['metrics']} - run: "
                             f"{e['extended_universe'].get('built_by', '?')}")
        pms = {}
        for name, (months, extra) in arms.items():
            fwd = forward_returns(sorted(months), extra_daily=extra)
            pms[name] = per_month(rank_all(months, cfg, whole_market=(tr["kind"] == "whole_market")),
                                  fwd, baseline_scores=rank_all(months, cfg0))
        lead = {k: (pm["ic"] - pm["base_ic"]) for k, pm in pms.items()}
        both = lead["current"].index.intersection(lead["extended"].index)
        change = lead["extended"].loc[both] - lead["current"].loc[both]
        res = {"id": e["id"], "kind": "universe_test", "experiment": e["experiment"],
               "run_at": datetime.now().isoformat(timespec="seconds"), "commit": git_commit(),
               "config_hash": config_hash(cfg, tr),
               "base_config_hash": config_hash(cfg0, {"kind": "baseline"}),
               "months": int(len(both)), "window": [lo, hi], "method_version": METHOD_VERSION,
               **vintage, **code,
               "universe_data": universe_data(e),
               "only_rows_were_added": only_rows_were_added(arms["current"][0], arms["extended"][0]),
               "summary": {
                   "lead_current": _stats(lead["current"]), "lead_extended": _stats(lead["extended"]),
                   "change": _stats(change),
                   "ic_current": _stats(pms["current"]["ic"]), "ic_extended": _stats(pms["extended"]["ic"]),
                   "baseline_ic_current": _stats(pms["current"]["base_ic"]),
                   "baseline_ic_extended": _stats(pms["extended"]["base_ic"]),
                   "n_common_current": int(pms["current"]["n_common"].mean().round()),
                   "n_common_extended": int(pms["extended"]["n_common"].mean().round())},
               "lead_current_by_month": {m: round(float(v), 5) for m, v in lead["current"].items() if pd.notna(v)},
               "lead_extended_by_month": {m: round(float(v), 5) for m, v in lead["extended"].items() if pd.notna(v)},
               "n_common_extended_by_month": {m: int(v) for m, v in pms["extended"]["n_common"].items()}}
        LEDGER.parent.mkdir(parents=True, exist_ok=True)
        with LEDGER.open("a", encoding="utf-8") as f:
            f.write(json.dumps(res) + "\n")
        results.append(res)
        s = res["summary"]
        print(f"{e['id']:28} lead {s['lead_current'].get('mean')} -> {s['lead_extended'].get('mean')} "
              f"(change {s['change'].get('mean')}, t {s['change'].get('t')}) over {res['months']} months",
              flush=True)
    return results


def universe_verdict(e: dict, res: dict, latest: dict | None = None) -> dict:
    """The registered one-sided reading of a universe test, against what happened.

    Three outcomes and no fourth, as registered: the lead on the extended months is at or above
    the falsifying threshold; it is below the lower one, which is recorded as consistent and **not**
    as a confirmation; or it is between them. Whether the prediction held and whether the current
    side reproduced the ledger's own row are reported beside it and decide nothing."""
    s = res.get("summary") or {}
    L, rule = s.get("lead_extended", {}).get("mean"), e.get("reading") or {}
    if L is None:
        return {"ran": False, "words": "not run"}
    hi, lo = float(rule["falsified_at_or_above"]), float(rule["not_confirming_below"])
    if L >= hi:
        outcome = "falsified"
        words = (f"the survivorship explanation is **falsified**: the lead is {L:+.3f} with the departed "
                 f"members back, at or above the {hi:+.3f} written beforehand")
    elif L < lo:
        outcome = "consistent, not confirming"
        words = (f"**consistent with survivorship, not confirming**: the lead falls to {L:+.3f}, below "
                 f"{lo:+.3f}, and the acquired members are still omitted")
    else:
        outcome = "neither"
        words = f"**neither**: the lead is {L:+.3f}, between the two thresholds written beforehand"
    out = {"ran": True, "outcome": outcome, "words": words, "lead_extended": L,
           "lead_current": s.get("lead_current", {}).get("mean"), "change": s.get("change", {})}
    held = {}
    for key, got in (("lead_extended", L), ("change", (s.get("change") or {}).get("mean"))):
        band = (e.get("prediction_range") or {}).get(key)
        if band and got is not None:
            held[key] = {"predicted": [float(band[0]), float(band[1])], "got": float(got),
                         "held": bool(float(band[0]) <= float(got) <= float(band[1]))}
    if held:
        out["prediction"] = held
        out["prediction_held"] = all(h["held"] for h in held.values())
    row = (latest or {}).get(e["experiment"])
    if row:
        ledger = (((row.get("summary") or {}).get("presample") or {}).get("ic_vs_baseline") or {}).get("mean")
        if ledger is not None and out["lead_current"] is not None:
            out["reproduces_ledger"] = bool(abs(float(ledger) - float(out["lead_current"])) < 5e-5)
            out["ledger_lead"] = ledger
    return out


def _universe_lines(latest: dict) -> list[str]:
    tests = load_universe_tests()
    if not tests:
        return []
    lines = ["", "## Universe tests - how much of a reading is the members the engine cannot see?", "",
             "A universe test holds the weighting and the filings fixed and changes **who is in the "
             "months**. It is not an alternative, it is not counted in the multiple-testing bar, and "
             "its reading was fixed in `registry.yaml` before the months it reads were built. The "
             "*lead* is an experiment's monthly IC minus the baseline's, on the stocks both rank.", "",
             "| Test | Experiment | Months | Lead, current months | Lead, extended months | Change "
             "(t; 95% interval) | Stocks compared a month | Reading |", "|---|---|---|---|---|---|---|---|"]
    for e in tests:
        r = latest.get(e["id"])
        if not r:
            lines.append(f"| {e['id']} | {e['experiment']} | not run | | | | | |")
            continue
        v, s = universe_verdict(e, r, latest), r["summary"]
        ch, ci = s["change"], s["change"].get("ci95") or [0, 0]
        lines.append(f"| {e['id']} | {e['experiment']} | {r.get('months')} | "
                     f"{s['lead_current'].get('mean', 0):+.3f} (t {s['lead_current'].get('t', 0):.2f}) | "
                     f"{s['lead_extended'].get('mean', 0):+.3f} (t {s['lead_extended'].get('t', 0):.2f}) | "
                     f"{ch.get('mean', 0):+.4f} ({ch.get('t', 0):.2f}; {ci[0]:+.4f} to {ci[1]:+.4f}) | "
                     f"{s['n_common_current']} -> {s['n_common_extended']} | {v['words']} |")
    for e in tests:
        lines += ["", f"**{e['id']}** - {e.get('hypothesis', '')}", "",
                  f"Predicted, before the build: {e.get('prediction', '')}", "",
                  f"How it is read, fixed before the build: {(e.get('reading') or {}).get('words', '')}", "",
                  f"What it cannot see: {e.get('limits', '')}"]
        r = latest.get(e["id"])
        if not r:
            continue
        v, d, o = universe_verdict(e, r, latest), r.get("universe_data") or {}, r.get("only_rows_were_added") or {}
        if "prediction_held" in v:
            names = {"lead_extended": "the lead on the extended months", "change": "the change"}
            parts = "; ".join(f"{names[k]} is {h['got']:+.3f} where {h['predicted'][0]:+.3f} to "
                              f"{h['predicted'][1]:+.3f} was predicted" for k, h in v["prediction"].items())
            lines += ["", ("The prediction held: " if v["prediction_held"] else "**The prediction was wrong:** ")
                      + parts + ". The reading does not depend on the prediction and is unchanged by it."]
        lines += ["", f"Extended months read from `{d.get('metrics')}` ({d.get('month_file_count')} files, "
                  f"content `{d.get('month_files')}`), built by `{d.get('built_by')}` on the static fields of "
                  f"live run `{d.get('base_run')}`. Its inputs by content: "
                  + ", ".join(f"{k} `{h}`" for k, h in (d.get("inputs") or {}).items()) + "."]
        if "reproduces_ledger" in v:
            lines += ["", ("The lead on the current months reproduces the ledger's own "
                           f"`{e['experiment']}` row ({v['ledger_lead']:+.5f})." if v["reproduces_ledger"] else
                           f"**The lead on the current months ({v['lead_current']:+.5f}) does NOT reproduce "
                           f"the ledger's own `{e['experiment']}` row ({v['ledger_lead']:+.5f})** - the two "
                           "were not measured the same way, and the change above is not to be read until "
                           "that is explained.")]
        if o:
            clean = not o.get("common_rows_differing") and not o.get("current_rows_missing_from_extended")
            lines += ["", f"The extended months are the current months plus {o.get('added_rows'):,} rows "
                      f"({o.get('current_rows'):,} -> {o.get('extended_rows'):,} over {o.get('months')} months): "
                      + ("every row the current build carries is in the extended build with identical "
                         "metrics, so the two differ by the added members and by nothing else."
                         if clean else
                         f"**{o.get('common_rows_differing'):,} shared rows differ and "
                         f"{o.get('current_rows_missing_from_extended'):,} are missing** "
                         f"({', '.join(sorted(o.get('columns_differing') or {})[:8])}) - the two builds did "
                         "not share their inputs, and the change above carries that difference too.")]
    return lines


def summary_for_page(reg: list, latest: dict) -> dict:
    """The few numbers the public methodology page quotes, computed here once and published as
    ``summary.json`` (2026-10-15): the baseline's mean monthly IC in each era, how many alternatives
    were compared, and how many cleared the pre-registered bar (in both sample halves, or in
    2012-2019 in the 2020-2026 direction). The page reads the file; it never re-derives a verdict."""
    n = len([e for e in reg if e["transform"]["kind"] != "baseline"])
    base = latest.get("baseline")
    out = {"registered": n, "alternatives": 0, "better": 0, "worse": 0}
    if not base:
        return out
    s = base["summary"]
    out["data_hash"] = base.get("data_hash")
    out["baseline_ic"] = {p: s[p]["ic"].get("mean") for p in ("presample", "all") if p in s}
    out["months"] = {p: s[p]["ic"].get("n") for p in ("presample", "all") if p in s}
    # 2026-10-16: each headline IC with its 95% interval (Student's t on the ledger's own standard
    # error), the two eras pooled from the baseline's monthly series, and the smallest mean IC the
    # pooled record could detect 80% of the time at |t| >= 3 (one test: the baseline against zero)
    out["baseline_ic_ci95"] = {}
    for p in ("presample", "all"):
        st = s.get(p, {}).get("ic", {})
        if st.get("se") is not None and st.get("n", 0) >= 2:
            q = t_critical(0.05, st["n"] - 1)
            out["baseline_ic_ci95"][p] = [round(st["mean"] - q * st["se"], 4), round(st["mean"] + q * st["se"], 4)]
    series = pd.Series(base.get("ic_by_month") or {}, dtype=float)
    series = series[(series.index >= PRESAMPLE[0]) & (series.index <= SAMPLE[1])]
    if len(series) >= 3:
        pooled = _stats(series)
        q = t_critical(0.05, pooled["n"] - 1)
        out["baseline_ic"]["pooled"] = pooled["mean"]
        out["months"]["pooled"] = pooled["n"]
        out["baseline_ic_ci95"]["pooled"] = [round(pooled["mean"] - q * pooled["se"], 4),
                                             round(pooled["mean"] + q * pooled["se"], 4)]
        out["pooled_t"] = pooled["t"]
        out["pooled_detectable"] = detectable(pooled["se"], 1, pooled["n"])
    out["method_version"] = base.get("method_version", 1)
    for e in reg:
        r = latest.get(e["id"])
        # a row built on other data, measured another way, or built on another baseline weighting
        # or another version of the records' contents, does not compare with this baseline
        if not r or e["transform"]["kind"] == "baseline" or e.get("void") \
                or r.get("data_hash") != base.get("data_hash") \
                or r.get("method_version", 1) != base.get("method_version", 1) \
                or not comparable_provenance(r, base):
            continue
        out["alternatives"] += 1
        v, vp = verdict(e, r, n), verdict_presample(e, r, n)
        cleared = v.endswith("clears the multiple-testing bar") or vp.endswith("the same direction as 2020-2026")
        if cleared and (v.startswith("better") or vp.startswith("better")):
            out["better"] += 1
        elif cleared:
            out["worse"] += 1
    # the positive control (item 4(c)): the page's claim that this test can see a signal when there
    # is one, as a number from the ledger rather than as an assertion. ``None`` when no control has
    # been run on this baseline's data, method and provenance - the same comparability rule every
    # alternative above is held to, because a control measured on other records proves nothing about
    # these ones.
    out["control"] = None
    for e in load_controls():
        r = latest.get(e["id"])
        if not r or r.get("data_hash") != base.get("data_hash") \
                or r.get("method_version", 1) != base.get("method_version", 1) \
                or not comparable_provenance(r, base):
            continue
        v = control_verdict(e, r, n)
        st = r["summary"].get(v.get("period", "all"), {})
        out["control"] = {"id": e["id"], "sees": v.get("sees"), "period": v.get("period"),
                          "months": r.get("months"), "ic_vs_baseline": v.get("mean"),
                          "t": v.get("t"), "detectable": v.get("detectable"),
                          "in_band": v.get("in_band"),
                          "arm_ic": st.get("ic", {}).get("mean"),
                          "baseline_ic_on_common": st.get("baseline_ic_on_common")}
        break
    return out


def report() -> Path:
    reg = load_registry()
    latest = {}
    if LEDGER.exists():
        for line in LEDGER.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                latest[r["id"]] = r
    runs = sum(1 for _ in LEDGER.read_text(encoding="utf-8").splitlines()) if LEDGER.exists() else 0
    n = len([e for e in reg if e["transform"]["kind"] != "baseline"])
    vintages = sorted({r.get("data_hash", "before-fingerprint") for r in latest.values()})
    methods = sorted({r.get("method_version", 1) for r in latest.values()})
    lines = ["# Research engine results", "",
             "Generated by `python v2_experiments.py report` from `ledger.jsonl` - do not edit by hand.",
             "Every experiment was registered, with its prediction, in `registry.yaml` before it ran; the git",
             f"history shows when. For the rows marked {KNOWN_MARK}, the 2020-2026 outcome had already been "
             "computed and committed in an earlier measurement before registration, so only their 2012-2019 "
             "result is a blind test (`outcome_known_at_registration`).",
             "Judged on the held-out months (2023-07 .. 2026-08), paired by month with the current weighting "
             "and, since method version 2 (2026-10-17), on the stocks the two rankings share that month: "
             "each weighting ranks only what it has enough data to score, so a narrow screen covers fewer "
             "stocks than the baseline (`research/measurements/2026-10-16-stocks-ranked-per-config.json`), and "
             "both sides are recomputed on the intersection before the difference is taken. The baseline's own "
             "row is its full universe - that is the published reading, and it is not what the differences in "
             "the fifth column are measured against.",
             f"{n} experiments registered, {runs} runs in the ledger; the multiple-testing bar is p < 0.05 / {n} = "
             f"{0.05 / max(n, 1):.4f} and |t| >= {HLZ_T}, with p from Student's t on n - 1 degrees of freedom "
             f"(the bar is |t| >= {pass_bar(n, 38):.2f} over 38 held-out months and {pass_bar(n, 96):.2f} over 96).", "",
             "**Not decision-grade** (CLAUDE.md rule 5): " + " ".join(br.CAVEATS[:2]), "",
             "**2012-2019 carries heavier survivorship** - 58% of members present in 2012, 78% in 2019 "
             "(`cache/v2_census_presample.json`); read `research/2026-10-15-research-engine-first-batch.md` "
             "section 4 before any number in the last three columns.", "",
             ("Data: every row below ran on the same monthly records (" + vintages[0] + ")." if len(vintages) == 1
              else "**Data: the rows below ran on more than one version of the monthly records ("
                   + ", ".join(vintages) + ")** - each compares with the baseline of its own run, but "
                   "rows of different versions do not compare with each other. Rerun to bring them level."), "",
             method_note(methods), "",
             provenance_note(list(latest.values())), "",
             "*sees* is the smallest true IC difference that comparison would detect 80% of the time at the "
             "bar above. A row that is \"not distinguishable\" would usually have caught a difference that "
             "large; it says nothing about smaller ones.", "",
             "| Experiment | Predicted | IC, discovery | IC, held out | Held out vs baseline (t; sees) | Top tenth vs universe, held out | Verdict | IC, 2012-19 | 2012-19 vs baseline (t; sees) | 2012-19 verdict |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for e in reg:
        r = latest.get(e["id"])
        if not r:
            lines.append(f"| {e['id']} | {e.get('prediction', '')} | not run | | | | | | | |")
            continue
        s = r["summary"]
        vs = s["holdout"].get("ic_vs_baseline", {})
        lines.append(f"| {e['id']}{KNOWN_MARK if e.get('outcome_known_at_registration') else ''} | "
                     f"{e.get('prediction', '')} | {s['discovery']['ic'].get('mean', 0):+.3f} | "
                     f"{s['holdout']['ic'].get('mean', 0):+.3f} | "
                     + _vs_cell(vs, n)
                     + f" | {s['holdout']['top_minus_universe'].get('mean', 0) * 100:+.2f}% a month | {verdict(e, r, n)} | "
                     + _presample_cells(s, n) + f" | {verdict_presample(e, r, n)} |")
    lines += ["", "Each row's hypothesis and source are in `registry.yaml`.", ""]
    known = [e["id"] for e in reg if e.get("outcome_known_at_registration")]
    if known:
        lines += [f"{KNOWN_MARK} Outcome known at registration for {', '.join(known)}: periods "
                  + ", ".join(sorted({p for e in reg for p in (e.get("outcome_known_at_registration") or [])}))
                  + ". Only their 2012-2019 result was a blind test.", ""]
    notes = [e for e in reg if e.get("construction_note")]
    if notes:
        lines += ["**How some screens are built here** (`construction_note`):", ""]
        lines += [f"- **{e['id']}** - {e['construction_note']}" for e in notes] + [""]
    lines += _control_lines(latest, n)
    lines += _universe_lines(latest)
    lines += _evaluation_lines(latest)
    lines += [""]
    RESULTS.write_text("\n".join(lines), encoding="utf-8")
    page_summary = summary_for_page(reg, latest)
    SUMMARY.write_text(json.dumps(page_summary, indent=1) + "\n", encoding="utf-8")
    # the public research page (research.html), from the same numbers (2026-10-15)
    import research_page
    if "baseline" in latest and page_summary.get("baseline_ic", {}).get("presample") is not None:
        research_page.PAGE.write_text(
            research_page.build(reg, latest, page_summary, detectable, load_evaluations()), encoding="utf-8")
    return RESULTS


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] not in ("run", "evaluate", "control", "universe", "report"):
        print(__doc__)
        return 2
    if argv[0] == "run":
        run(argv[1:] or None)
    elif argv[0] == "evaluate":
        run_evaluations(argv[1:] or None)
    elif argv[0] == "control":
        run_controls(argv[1:] or None)
    elif argv[0] == "universe":
        run_universe_tests(argv[1:] or None)
    report()
    print(f"wrote {RESULTS.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
