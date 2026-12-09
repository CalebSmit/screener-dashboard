"""The deterministic per-stock summary - what it says, and what it may never say.

Owner directive 2026-08-10, priority 4 in ``CLAUDE.md``, specified in
``plan/dashboard-north-star.md``. Shipped 2026-09-08 as ``stock_summary.py``
plus a "Why it ranks here" block at the top of the stock drilldown, replacing
the browser-side "Screener AI" chat.

The whole point of the replacement is that the explanation is **reproducible**:
built at run time from the run's own numbers, baked into the payload, identical
for every reader. So the tests here are about two properties:

1. **Every figure is arithmetic on the payload**, not a paraphrase. If the
   composite is 74.7 and Valuation contributes 21.1, the sentence says exactly
   those numbers - a test recomputes them from the fixture.
2. **It explains, it never advises.** ``BANNED_TERMS`` is the machine-checkable
   form of the line in ``plan/dashboard-north-star.md``: "a summary explains why
   a stock ranks where it does; it never says whether to buy it." A public
   screener that emits "attractive entry point" is a liability for a student
   investment club, which is the audience this tool is being built for.

The chat-removal side is pinned in ``tests/test_ai_chat_removed.py``.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import stock_summary as ss  # noqa: E402

REPO = Path(__file__).resolve().parent.parent

CATEGORIES = ss.CATEGORIES

METRIC_META = {
    "ev_ebitda": {"label": "EV/EBITDA", "fmt": "ratio", "category": "valuation"},
    "fcf_yield": {"label": "FCF Yield", "fmt": "pct", "category": "valuation"},
    "earnings_yield": {"label": "Earnings Yield", "fmt": "pct", "category": "valuation"},
    "roic": {"label": "ROIC", "fmt": "pct", "category": "quality"},
    "piotroski_f_score": {"label": "Piotroski F-Score", "fmt": "int", "category": "quality"},
    "beta": {"label": "Beta", "fmt": "ratio", "category": "risk"},
    "volatility": {"label": "Volatility", "fmt": "pct", "category": "risk"},
}

METRIC_WEIGHTS = {
    "valuation": {"ev_ebitda": 25, "fcf_yield": 45, "earnings_yield": 20, "pb_ratio": 0},
    "quality": {"roic": 27, "piotroski_f_score": 15, "roe": 0},
    "growth": {},
    "momentum": {},
    "risk": {"volatility": 42.86, "beta": 28.57},
    "revisions": {},
    "size": {},
    "investment": {},
}


def _detail(**overrides) -> dict:
    """A complete, self-consistent stock detail record.

    Contributions are deliberately *not* round: they are what the pipeline
    actually writes (score x effective weight / 100), and the summary must
    quote them rather than recompute from the headline weights - the exact
    mistake the 2026-08-28 weight-transparency fix was about.
    """
    detail = {
        "company": "Alpha Inc",
        "sector": "Information Technology",
        "composite": 74.65,
        "rank": 1,
        "cat_scores": {
            "valuation": 95.76, "quality": 83.47, "growth": 49.53,
            "momentum": 97.50, "risk": 37.62, "revisions": 65.06,
            "size": 70.00, "investment": 46.67,
        },
        "contrib": {
            "valuation": 21.07, "quality": 18.36, "growth": 6.44,
            "momentum": 12.68, "risk": 3.76, "revisions": 6.51,
            "size": 3.50, "investment": 2.33,
        },
        "raw": {"ev_ebitda": 8.99, "fcf_yield": 0.081, "earnings_yield": 0.067,
                "roic": 0.244, "piotroski_f_score": 7.0,
                "beta": 0.70, "volatility": 0.31},
        "pct": {"ev_ebitda": 97.4, "fcf_yield": 91.2, "earnings_yield": 96.8,
                "roic": 88.0, "piotroski_f_score": 74.0,
                "beta": 17.3, "volatility": 44.0},
        "vt": False,
        "gt": False,
        "price": 22.05,
        "pt_mean": 25.14,
        "num_analysts": 20,
        "metric_count": 18,
        "metric_total": 18,
        "eps_mismatch": False,
        "flags": {"vt_severity": 0.0, "gt_severity": 0.0, "beneish_flag": False,
                  "channel_stuffing": False, "stale_data": False,
                  "stmt_age_days": 70},
        "peers": [
            {"ticker": "BBB", "composite": 57.4},
            {"ticker": "CCC", "composite": 51.1},
            {"ticker": "DDD", "composite": 44.0},
        ],
    }
    detail.update(overrides)
    return detail


def _build(detail=None, **kw):
    kw.setdefault("universe_size", 502)
    kw.setdefault("metric_meta", METRIC_META)
    kw.setdefault("metric_weights", METRIC_WEIGHTS)
    return ss.build_summary(detail if detail is not None else _detail(), **kw)


def _text(detail=None, **kw) -> str:
    return ss.summary_text(_build(detail, **kw))


def _kinds(summary) -> list:
    return [f["k"] for f in summary]


def _fact(summary, kind) -> str:
    for f in summary:
        if f["k"] == kind:
            return f["t"]
    raise AssertionError(f"no {kind!r} fact in {_kinds(summary)}")


# ---------------------------------------------------------------------------
# 1. It explains. It never advises.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("phrase", [
    "This looks like a great buy at these levels.",
    "The stock is undervalued versus peers.",
    "An attractive entry point for long-term holders.",
    "We think this is a compelling opportunity.",
    "Investors should avoid this name.",
])
def test_advice_detector_catches_recommendation_language(phrase):
    """The guard has to actually fire, or the clean-summary test proves nothing."""
    assert ss.advice_terms_in(phrase), phrase


@pytest.mark.parametrize("phrase", [
    "Ranks 1st of 502.",
    "Lowest category score: Risk at 38 out of 100 (3.8 points); 50 is the sector median.",
    "Inside Valuation: 97th sector percentile on EV/EBITDA (8.99).",
    "The score rests on 18 of 18 metrics.",
])
def test_advice_detector_does_not_fire_on_explanation(phrase):
    assert ss.advice_terms_in(phrase) == []


def test_generated_summary_contains_no_advice_language():
    assert ss.advice_terms_in(_text()) == []


def test_every_edge_case_summary_is_advice_free():
    """Every branch of every sentence builder, checked in one sweep."""
    variants = [
        _detail(),
        _detail(vt=True, flags={**_detail()["flags"], "vt_severity": 42.1}),
        _detail(gt=True, flags={**_detail()["flags"], "gt_severity": 12.0}),
        _detail(flags={**_detail()["flags"], "beneish_flag": True,
                       "channel_stuffing": True, "stale_data": True}),
        _detail(pt_mean=None),
        _detail(pt_mean=18.0),          # target below the price
        _detail(num_analysts=2),        # thin coverage
        _detail(peers=[]),
        _detail(metric_count=12),
        _detail(rank=502, composite=0.2),
    ]
    for detail in variants:
        for delta in (None, {"m1": {"dr": 34, "dc": 2.6}}, {"m1": {"new": True}},
                      {"prev": {"dr": -12, "dc": -1.1}}):
            text = _text(detail, history_delta=delta,
                         history_compare={"m1": {"date": "2026-08-10", "gap_days": 29},
                                          "prev": {"date": "2026-09-07", "gap_days": 1}})
            assert ss.advice_terms_in(text) == [], text


def test_banned_terms_cover_the_examples_in_the_north_star_plan():
    """``plan/dashboard-north-star.md`` names the bad phrasings explicitly."""
    for phrase in ["attractive entry point", "undervalued", "a strong buy"]:
        assert ss.advice_terms_in(phrase), phrase


# ---------------------------------------------------------------------------
# 2. Every figure is arithmetic on the payload
# ---------------------------------------------------------------------------

def test_rank_sentence_quotes_rank_universe_and_composite():
    fact = _fact(_build(), "rank")
    assert "1st of 502" in fact
    assert "74.7" in fact


def test_composite_is_not_described_as_a_percentile():
    """**Corrected 2026-10-07 (stage T0a).** This test used to assert the
    opposite - that the sentence called the composite a percentile and said it
    "scores above 75% of the universe" - and cited ``SCREENER_OVERVIEW.md`` as
    its authority. Both the sentence and that authority were wrong:
    ``Composite`` has been the cardinal weighted average since Phase 13 (F1)
    and the percentile is the separate ``Composite_Pct`` column, which the same
    page's Limitation 8 already said.

    This is how the false claim survived - a test pinned it, so correcting the
    sentence would have looked like a regression. A claim is only as good as
    the thing that checks it, which is why T0a also adds ``claims.py``.
    """
    fact = _fact(_build(), "rank")
    assert "is a percentile" not in fact
    assert "above 75% of the universe" not in fact
    assert "not a percentile" in fact


def test_rank_share_is_derived_from_the_rank_not_the_composite():
    """The share must be ``(N - rank) / (N - 1)``, so rank 1 of 502 is ahead of
    100% of the other 501 - not "above 75%", which is what the composite of
    74.65 produced before the fix.
    """
    fact = _fact(_build(), "rank")
    assert "ahead of 100% of the other 501 stocks" in fact

    # Mid-pack: rank 372 of 502 -> (502-372)/501 = 25.9% -> "26%".
    mid = _fact(_build(_detail(rank=372, composite=45.13)), "rank")
    assert "ahead of 26% of the other 501 stocks" in mid
    # The composite must not be re-used as the share.
    assert "45%" not in mid

    # Last place is ahead of nothing, and must still render.
    last = _fact(_build(_detail(rank=502, composite=12.0)), "rank")
    assert "ahead of 0% of the other 501 stocks" in last


@pytest.mark.parametrize("rank, n, want", [
    (1, 499, "100"),      # first is ahead of every other stock
    (2, 499, "99.8"),     # 497/498: whole percent would say 100, which reads as first
    (3, 499, "99.6"),     # the 2026-11-05 case on the live page (EXPE)
    (4, 499, "99"),       # 495/498 = 99.4: whole percent is already true
    (498, 499, "0.2"),    # one stock behind it: not "ahead of 0%"
    (499, 499, "0"),      # last is ahead of none
    (2, 5000, "99.9"),    # 4998/4999 = 99.98: one decimal still says 100.0, so cut toward the truth
    (4999, 5000, "0.1"),  # 1/4999 = 0.02: one decimal says 0.0, so lift it
])
def test_the_rank_share_never_prints_an_extreme_that_is_not_true(rank, n, want):
    fact = _fact(_build(_detail(rank=rank, composite=50.0), universe_size=n), "rank")
    assert f"ahead of {want}% of the other {n - 1} stocks" in fact


def test_category_count_in_the_rank_sentence_is_this_stocks_own_count():
    """Measured 2026-10-07: 500 of 502 stocks have eight scored categories, one
    has six and one has five (FDXF, PSKY - both sparse financials). A
    hard-coded "eight" would have been a *new* false claim for those two.

    Since 2026-12-09 (owner: fewer words) the sentence states no count of scored categories at
    all, so there is none to get wrong; the one count left is of the categories that could not
    be scored and count at 50, and it is this stock's own.
    """
    full = _fact(_build(), "rank")
    assert "category" not in full and "categories" not in full

    thin = _detail(cat_scores={"valuation": 50.0, "quality": 60.0,
                               "risk": 40.0, "size": 55.0, "investment": 45.0})
    # three with no score that still carry points: counted, and the count is this stock's own
    assert "The 3 categories it could not be scored on count at 50" in _fact(_build(thin), "rank")

    one = _detail()
    one["cat_scores"] = {**one["cat_scores"], "risk": None}
    one["contrib"] = {**one["contrib"], "risk": 5.0}
    assert ("The one category it could not be scored on counts at 50, the sector median."
            in _fact(_build(one), "rank"))
    two = _detail()
    two["cat_scores"] = {**two["cat_scores"], "risk": None, "momentum": None}
    two["contrib"] = {**two["contrib"], "risk": 5.0, "momentum": 6.5}
    assert ("The 2 categories it could not be scored on count at 50, the sector median."
            in _fact(_build(two), "rank"))


def test_rank_sentence_survives_a_one_stock_universe():
    """``(N - 1)`` is a denominator; a universe of one must not divide by zero."""
    fact = _fact(_build(universe_size=1), "rank")
    assert "Ranks 1st of 1" in fact
    assert "ahead of" not in fact


def test_drivers_are_the_two_largest_contributors_with_exact_points():
    fact = _fact(_build(), "drivers")
    # 21.07 (valuation) and 18.36 (quality) are the two largest contributions.
    assert "Valuation" in fact and "Quality" in fact
    assert "21.1 points" in fact and "18.4 points" in fact
    assert "39.4 of its 74.7 points" in fact   # 21.07 + 18.36
    assert "Momentum" not in fact              # 12.68, third


def test_weakest_is_the_lowest_category_score_not_the_lowest_contribution():
    """Risk scores 37.62 (lowest score) but Investment contributes 2.33 (lowest
    points). A reader asking "what is weak here" means the score."""
    fact = _fact(_build(), "weakest")
    assert "Risk" in fact
    assert "38 out of 100" in fact
    assert "3.8 points" in fact


def test_weakest_explains_what_a_category_score_of_50_means():
    assert "50 is the sector median" in _fact(_build(), "weakest")


# --- what a low score means where the instinct runs the wrong way (club readiness, 2026-10-19) ---

def _weakest_with(cat: str, score: float) -> str:
    detail = _detail()
    detail["cat_scores"] = {**detail["cat_scores"], cat: score}
    return _fact(_build(detail), "weakest")


def test_a_low_size_score_says_it_is_a_large_company():
    """"Its weakest scored category is Size at 2" read as a business weakness for every megacap
    (107 of 501 stocks on 2026-10-19). A high Size score is a smaller company."""
    fact = _weakest_with("size", 2.0)
    assert "Size at 2 out of 100" in fact
    assert "A higher Size score means a smaller company, so a score of 2 makes it one of the largest companies in its sector." in fact
    fact = _weakest_with("size", 30.0)
    assert "so a score of 30 makes it a larger company than most of its sector." in fact


def test_a_low_risk_or_investment_score_says_which_way_it_runs():
    risk = _fact(_build(), "weakest")            # the fixture's weakest is Risk at 37.62
    assert "A higher Risk score means a calmer price" in risk
    assert "so a score of 38 puts it on the more volatile side of its sector" in risk
    inv = _weakest_with("investment", 12.0)
    assert "A higher Investment score means slower growth in total assets, so a score of 12 means its total assets grew faster than most of its sector's." in inv


def test_no_gloss_where_the_score_reads_the_way_it_looks_or_is_not_low():
    assert "A higher" not in _weakest_with("momentum", 5.0)
    detail = _detail()
    detail["cat_scores"] = {c: 80.0 for c in CATEGORIES}
    detail["cat_scores"]["size"] = 55.0         # weakest, but above the median
    assert "A higher" not in _fact(_build(detail), "weakest")


def _weakest_alone(cat: str, score: float) -> str:
    """``cat`` at ``score`` and every other category at 80, so ``cat`` is the weakest
    whatever the probe value is. Needed for the 50 bar: at a probe of 50 the fixture's
    own Risk at 37.62 would be the weakest and would carry *its* gloss instead."""
    detail = _detail()
    detail["cat_scores"] = {c: 80.0 for c in CATEGORIES}
    detail["cat_scores"][cat] = score
    return _fact(_build(detail), "weakest")


def test_the_largest_company_bar_holds_at_ten_and_not_above_it():
    """Claim ``summary.weakest`` states the bar as a number - "at 10 or under, one of
    the largest". The checks above probe 2 and 30, so the bar could have sat anywhere
    between them: the claims mutation audit (2026-10-25, ``plan/claims-mutation-audit.md``
    row 40) moved ``LARGEST_SIZE_SCORE`` from 10 to 11 and **every registered check, and
    every test in this module, still passed**. A claim that names a number needs a test
    on both sides of that number.
    """
    at = _weakest_with("size", 10.0)
    assert "Size at 10 out of 100" in at
    assert "so a score of 10 makes it one of the largest companies in its sector." in at
    over = _weakest_with("size", 11.0)
    assert "Size at 11 out of 100" in over
    assert "so a score of 11 makes it a larger company than most of its sector." in over


def test_the_gloss_is_said_below_fifty_and_not_at_fifty():
    """Claim ``summary.weakest``: the gloss is said "where that score is below 50",
    the sector median. Audit row 41 relaxed ``n >= 50`` to ``n > 50`` - so the gloss
    would have been printed *at* the median, calling a sector-median company "larger
    than most of its sector" - and nothing in this module saw it."""
    assert "A higher Size score means" in _weakest_alone("size", 49.0)
    assert "A higher" not in _weakest_alone("size", 50.0)
    # The headline half of the sentence is unaffected either side of the bar.
    assert "Size at 50 out of 100" in _weakest_alone("size", 50.0)


def test_the_low_score_glosses_are_advice_free_and_plain():
    for cat, score in (("size", 2.0), ("size", 30.0), ("risk", 20.0), ("investment", 12.0)):
        fact = _weakest_with(cat, score)
        assert ss.advice_terms_in(fact) == [], fact
        assert "—" not in fact


def _published_detail():
    """Each stock as the open sheet has it - first paint merged with ``dashboard_detail.js``,
    which has carried `financials` since 2026-11-08 (`plan/universe-expansion.md` phase 1)."""
    import json
    p = REPO / "dashboard_data.js"
    if not p.exists():
        pytest.skip("no published payload")
    s = p.read_text(encoding="utf-8")
    sd = json.loads(s[s.index("=") + 1:].rstrip().rstrip(";"))["stock_detail"]
    from tests import examples
    for t, v in sd.items():
        v.update(examples._detail().get(t) or {})
    return sd


def test_a_low_score_in_an_inverted_category_says_what_it_means():
    """Claim ``summary.weakest``: each gloss is held to the published payload, built by the
    sentence builder from every stock's own record. Size and Investment are single-metric
    categories scored on the sector percentile of market value and asset growth."""
    import pandas as pd
    sd = _published_detail()
    rows = [dict(t=t, sector=v["sector"], mc=(v.get("financials") or {}).get("market_cap"),
                 ag=(v.get("raw") or {}).get("asset_growth"), vol=(v.get("raw") or {}).get("volatility"),
                 volp=(v.get("pct") or {}).get("volatility"),
                 fact=next((f["t"] for f in ss.build_summary(v, universe_size=len(sd), metric_meta={},
                                                               metric_weights={}) if f["k"] == "weakest"), ""))
            for t, v in sd.items()]
    df = pd.DataFrame(rows)
    df["mc_rank"] = df.groupby("sector")["mc"].rank(pct=True)
    df["ag_rank"] = df.groupby("sector")["ag"].rank(pct=True)
    largest = df[df.fact.str.contains("one of the largest companies in its sector", regex=False)]
    larger = df[df.fact.str.contains("a larger company than most of its sector", regex=False)]
    faster = df[df.fact.str.contains("its total assets grew faster than most", regex=False)]
    volatile = df[df.fact.str.contains("on the more volatile side of its sector", regex=False)]
    assert len(largest) > 20 and len(faster) > 20 and len(volatile) > 20, (len(largest), len(faster), len(volatile))
    assert largest.mc_rank.min() >= 0.85, largest.sort_values("mc_rank").head()
    assert larger.mc_rank.min() > 0.5, larger.sort_values("mc_rank").head()
    assert faster.ag_rank.min() > 0.5, faster.sort_values("ag_rank").head()
    # a higher volatility percentile is a calmer price: within a sector the percentile runs
    # against the raw value, and the stocks the sentence calls more volatile mostly are
    d = df.dropna(subset=["vol", "volp"]).copy()
    d["vol_rank"] = d.groupby("sector")["vol"].rank(pct=True)
    assert d["vol_rank"].corr(d["volp"], method="spearman") < -0.95
    assert d[d.t.isin(volatile.t)]["vol_rank"].median() > 0.6


def test_best_inputs_come_from_the_leading_category_only():
    """Momentum has no weighted metrics in the fixture; Valuation leads on
    contribution, so the inputs named must be Valuation metrics."""
    fact = _fact(_build(), "best_inputs")
    assert "Inside Valuation" in fact
    assert "EV/EBITDA (8.99)" in fact          # 97.4 pct, highest in valuation
    assert "Earnings Yield (6.7%)" in fact     # 96.8 pct, second
    assert "FCF Yield" not in fact             # 91.2 pct, third


def test_worst_input_is_the_lowest_percentile_weighted_metric_anywhere():
    fact = _fact(_build(), "worst_input")
    assert "Beta (0.70)" in fact               # 17.3 pct, lowest overall
    assert "17th sector percentile" in fact


def test_zero_weight_metrics_are_never_quoted():
    """``pb_ratio`` and ``roe`` carry 0% weight, so they do not move the score
    and naming them would mislead. They are absent from the fixture's `pct`
    map on purpose; adding them must not change the sentences."""
    with_zero = _detail()
    with_zero["pct"] = {**with_zero["pct"], "pb_ratio": 1.0, "roe": 0.5}
    with_zero["raw"] = {**with_zero["raw"], "pb_ratio": 12.0, "roe": 0.02}
    meta = {**METRIC_META,
            "pb_ratio": {"label": "P/B Ratio", "fmt": "ratio", "category": "valuation"},
            "roe": {"label": "ROE", "fmt": "pct", "category": "quality"}}
    text = _text(with_zero, metric_meta=meta)
    assert "P/B Ratio" not in text
    assert "ROE" not in text
    assert "Beta (0.70)" in text                # still the worst weighted input


def test_metric_percentiles_are_always_labelled_sector_relative():
    """They are sector-relative (``factor_engine.compute_sector_percentiles``).
    Calling them plain "percentiles" would publish a false claim about how the
    number was computed."""
    for kind in ("best_inputs", "worst_input"):
        assert "sector percentile" in _fact(_build(), kind)


def test_peer_sentence_places_it_in_the_market_cap_neighbourhood():
    fact = _fact(_build(), "peers")
    assert "3 closest Information Technology names" in fact
    assert "1st of 4" in fact                   # 74.65 beats 57.4, 51.1, 44.0
    # the best peer left the sentence 2026-12-09 (fewer words): the peer table lists every one
    assert fact == "Ranks 1st of 4 with the 3 closest Information Technology names by market cap."


def test_peer_sentence_counts_stocks_that_outrank_it():
    detail = _detail(composite=50.0)
    fact = _fact(_build(detail), "peers")
    assert "3rd of 4" in fact                   # 57.4 and 51.1 are above 50.0


def test_target_sentence_states_the_gap_and_the_analyst_count():
    fact = _fact(_build(), "target")
    assert "$22.05" in fact and "$25.14" in fact
    assert "14.0% above" in fact                # 25.14 / 22.05 - 1
    assert "20 analyst estimates" in fact


def test_target_below_the_price_is_stated_as_below():
    fact = _fact(_build(_detail(pt_mean=18.0)), "target")
    assert "18.4% below" in fact                # 18.00 / 22.05 - 1
    assert "above" not in fact


def test_thin_analyst_coverage_is_disclosed():
    assert "thin basis" in _fact(_build(_detail(num_analysts=2)), "target")
    assert "thin basis" not in _fact(_build(), "target")


def test_thin_basis_is_below_five_analysts_and_not_at_five():
    """Claim ``summary.target``: 'a thin basis' below THIN_ANALYST_COUNT (5).

    The test above uses 2 and 20 analysts, so moving the boundary - ``<`` to ``<=``,
    or the constant to 4 or 6 - left it passing (mutation audit 2026-10-20,
    ``plan/claims-mutation-audit.md``). Pin both sides of the stated boundary."""
    assert ss.THIN_ANALYST_COUNT == 5, "the register states 5; change claims.py with it"
    assert "thin basis" in _fact(_build(_detail(num_analysts=4)), "target")
    assert "thin basis" not in _fact(_build(_detail(num_analysts=5)), "target")
    assert "the mean of 5 analyst estimates." in _fact(_build(_detail(num_analysts=5)), "target")


def test_missing_price_target_says_so_rather_than_omitting_it():
    """Silence would read as "no gap"; the absence is itself a coverage fact."""
    fact = _fact(_build(_detail(pt_mean=None)), "target")
    assert "No mean analyst price target" in fact


# ---------------------------------------------------------------------------
# 3. Confidence and flags - the uncertainty the north star asks to be visible
# ---------------------------------------------------------------------------

def test_metric_coverage_is_stated():
    assert "rests on 18 of 18 metrics" in _fact(_build(), "confidence")


def test_withheld_categories_are_named_and_the_reweighting_explained():
    """A rejected price series takes out Momentum and Risk together - 23% of
    composite weight off one ``Ticker.history()`` call (changelog 2026-08-26).
    The reader has to be able to see that happened."""
    detail = _detail(metric_count=12)
    detail["cat_scores"] = {**detail["cat_scores"], "momentum": None, "risk": None}
    detail["contrib"] = {**detail["contrib"], "momentum": None, "risk": None}
    fact = _fact(_build(detail), "confidence")
    assert "Momentum and Risk could not be scored" in fact
    assert "reweighted" in fact


def test_withheld_categories_are_excluded_from_drivers_and_weakest():
    detail = _detail()
    detail["cat_scores"] = {**detail["cat_scores"], "risk": None}
    detail["contrib"] = {**detail["contrib"], "risk": None}
    summary = _build(detail)
    assert "Risk" not in _fact(summary, "weakest")
    assert "Investment" in _fact(summary, "weakest")   # 46.67, next lowest


def test_caveats_are_separate_sentences_not_one_run_on():
    """Comma-joining these produced an unreadable run-on for the stocks that
    need them most - FDXF on 2026-09-08: 12 of 18 metrics, three categories
    withheld and 282-day-old filings, all in one sentence."""
    detail = _detail(metric_count=12, eps_mismatch=True,
                     flags={**_detail()["flags"], "stale_data": True,
                            "stmt_age_days": 282})
    detail["cat_scores"] = {**detail["cat_scores"], "momentum": None,
                            "risk": None, "investment": None}
    detail["contrib"] = {**detail["contrib"], "momentum": None,
                         "risk": None, "investment": None}
    fact = _fact(_build(detail), "confidence")
    assert fact.count(". ") >= 3
    assert "282 days old" in fact
    assert "normalised EPS disagree" in fact


def test_staleness_is_said_of_the_statement_the_score_read_never_of_the_filings():
    """The flag ages the income statement's period end. On 2026-11-18 all 27 flagged stocks had
    a newer filing on record, 22 of them filed inside the 165-day bar - so "Its filings are
    flagged stale" was false of every company it was printed for
    (research/measurements/2026-11-18-stale-sentence-against-the-filings.py)."""
    flags = {**_detail()["flags"], "stale_data": True, "stmt_age_days": 322}
    plain = _fact(_build(_detail(flags=flags)), "confidence")
    assert "The income statement this score read is flagged stale (322 days old)." in plain
    assert "filings" not in plain

    # An unknown age drops the bracket, never prints "None" or "0".
    no_age = _fact(_build(_detail(flags={**flags, "stmt_age_days": None})), "confidence")
    assert "is flagged stale." in no_age and "days old" not in no_age

    # A stock that is not flagged says nothing about staleness at all.
    fresh = _fact(_build(_detail(flags={**flags, "stale_data": False,
                                        "annual_instead": "income statement"})), "confidence")
    assert "stale" not in fresh and "fiscal year" not in fresh


@pytest.mark.parametrize("replaced", ["income statement",
                                      "income statement and cash-flow statement"])
def test_a_stock_read_from_its_annual_statement_is_told_why_it_is_old(replaced):
    """26 of the 27 on 2026-11-18. The cause is the one Data Provenance's "Last fiscal year
    used" gives, under the same condition (`annual_instead` and no `q_rejected`)."""
    flags = {**_detail()["flags"], "stale_data": True, "stmt_age_days": 322,
             "annual_instead": replaced}
    fact = _fact(_build(_detail(flags=flags)), "confidence")
    assert (f"Its {replaced} figures are the last fiscal year's (322 days old): the data "
            "source's quarterly figures could not be summed to twelve months.") in fact
    assert "filings" not in fact and "flagged stale" not in fact


@pytest.mark.parametrize("flags_extra", [
    # The age is the income statement's: if only the cash-flow statement was replaced, the
    # income statement is old for some other reason and the fallback does not explain it.
    {"annual_instead": "cash-flow statement"},
    # A rejected quarterly statement has its own sentence on the panel ("Annual figures used").
    {"annual_instead": "income statement", "q_rejected": "quarterly revenue of -1.871bn"},
    {"annual_instead": None},
])
def test_the_fallback_is_named_only_where_it_is_the_cause_of_the_age(flags_extra):
    flags = {**_detail()["flags"], "stale_data": True, "stmt_age_days": 200, **flags_extra}
    fact = _fact(_build(_detail(flags=flags)), "confidence")
    assert "The income statement this score read is flagged stale (200 days old)." in fact
    assert "last fiscal year" not in fact


def test_trap_flags_are_reported_with_their_severity():
    fact = _fact(_build(_detail(vt=True, flags={**_detail()["flags"],
                                                "vt_severity": 42.1})), "flags")
    assert "value trap" in fact
    assert "severity 42/100" in fact            # matches the badge's X/100


def test_absence_of_flags_is_stated_explicitly():
    assert "no value-trap, growth-trap or accounting flag" in _fact(_build(), "flags")


def test_accounting_flags_are_surfaced():
    fact = _fact(_build(_detail(flags={**_detail()["flags"],
                                       "beneish_flag": True,
                                       "channel_stuffing": True})), "flags")
    assert "Beneish" in fact
    assert "channel-stuffing" in fact


# ---------------------------------------------------------------------------
# 4. The time dimension
# ---------------------------------------------------------------------------

COMPARE = {"m1": {"date": "2026-08-10", "gap_days": 29},
           "prev": {"date": "2026-09-07", "gap_days": 1}}


def test_change_prefers_the_one_month_baseline_over_the_previous_run():
    """Same reason the movers panel does: on 2026-08-25 every material one-day
    mover was a round-trip, while 169 of 193 one-month moves were real trends
    (``plan/dashboard-inventory.md``)."""
    fact = _fact(_build(history_delta={"m1": {"dr": 34, "dc": 2.6},
                                       "prev": {"dr": 1, "dc": 0.1}},
                        history_compare=COMPARE), "change")
    assert "Aug 10, 2026" in fact
    assert "moved up 34 places" in fact
    assert "2026-09-07" not in fact


def test_change_falls_back_to_the_previous_run_when_no_month_baseline():
    fact = _fact(_build(history_delta={"prev": {"dr": -12, "dc": -1.1}},
                        history_compare=COMPARE), "change")
    assert "Sep 7, 2026" in fact
    assert "moved down 12 places" in fact
    assert "composite down 1.1" in fact


def test_composite_move_is_stated_from_005_and_omitted_below():
    """Claim ``summary.change``: composite movement is stated when it is at least 0.05.

    No test exercised the threshold - the two above use 2.6 and 1.1 - so raising it
    tenfold to 0.5 passed the suite (mutation audit 2026-10-20). The rule's reason is
    that 0.05 is where a one-decimal figure stops reading "0.0": every move that prints
    as 0.1 or more is stated, and none that prints as 0.0 is."""
    def change(dc):
        return _fact(_build(history_delta={"m1": {"dr": 3, "dc": dc}},
                            history_compare=COMPARE), "change")

    assert "composite up 0.1" in change(0.06)
    assert "composite down 0.1" in change(-0.06)
    assert "composite up 0.4" in change(0.4)
    assert "composite" not in change(0.04)
    assert "composite" not in change(-0.04)
    assert "0.0" not in change(0.049)


def test_a_one_rank_move_is_singular():
    """"moved up 1 places" was on the public site for every one-rank mover -
    and a one-rank move is the *median* for a top-25 name (research
    2026-09-14 §6.1), so it was the commonest sentence on the holdings surface
    this fix shipped alongside."""
    up = _fact(_build(history_delta={"m1": {"dr": 1}}, history_compare=COMPARE),
               "change")
    down = _fact(_build(history_delta={"m1": {"dr": -1}}, history_compare=COMPARE),
                 "change")
    assert "moved up 1 place." in up or "moved up 1 place," in up
    assert "1 places" not in up and "1 places" not in down
    assert "moved down 1 place" in down


def test_a_held_rank_is_reported_as_held_not_omitted():
    fact = _fact(_build(history_delta={"m1": {"dr": 0, "dc": 0.0}},
                        history_compare=COMPARE), "change")
    assert "held its rank" in fact


def test_a_stock_new_to_the_universe_says_so():
    fact = _fact(_build(history_delta={"m1": {"new": True}},
                        history_compare=COMPARE), "change")
    assert "was not in the run of Aug 10, 2026" in fact


def test_no_history_means_no_change_sentence_not_a_guess():
    assert "change" not in _kinds(_build(history_delta=None))


# ---------------------------------------------------------------------------
# 4b. Why it moved, not just how far - added 2026-09-15
#
# `change` says how far a stock travelled. `change_driver` says which category
# carried it. The distinction is what the sell-discipline research turns on:
# Akepanidtaworn, Di Mascio, Imas & Schmidt (2023, JF 78(6)) find institutional
# sells trail a random-sell counterfactual by 80 bp/year because attention goes
# to the size of prior moves, while their earnings-day natural experiment
# (+150 bp/year) shows sells anchored to *information* do well. A screener that
# reports magnitude and not cause supplies only the first kind of input.
# See research/2026-09-14-sell-discipline-and-hold-bands.md.
# ---------------------------------------------------------------------------

DRIVER_DELTA = {"m1": {"dr": -14, "dc": -3.2,
                       "cat": {"growth": -4.1, "risk": -22.1, "size": 6.0}},
                "prev": {"dr": -1, "dc": -0.2, "cat": {"momentum": -2.0}}}


def test_change_driver_names_the_largest_absolute_category_move():
    fact = _fact(_build(history_delta=DRIVER_DELTA, history_compare=COMPARE),
                 "change_driver")
    assert "Risk" in fact
    assert "22.1 points" in fact
    # Not the largest *positive* move, and not the first one listed.
    assert "Size" not in fact and "Growth" not in fact


def test_change_driver_quotes_the_same_baseline_as_the_change_sentence():
    """Two sentences that picked a window independently could report a rank
    move against one run and explain it with category moves from another."""
    summary = _build(history_delta=DRIVER_DELTA, history_compare=COMPARE)
    change = _fact(summary, "change")
    driver = _fact(summary, "change_driver")
    assert "Aug 10, 2026" in change and "Aug 10, 2026" in driver
    assert "2026-09-07" not in driver


def test_change_driver_falls_back_with_the_change_sentence():
    summary = _build(history_delta={"prev": {"dr": -3, "cat": {"quality": -8.0}}},
                     history_compare=COMPARE)
    driver = _fact(summary, "change_driver")
    assert "Sep 7, 2026" in driver
    assert "Quality" in driver and "8.0 points" in driver


def test_change_driver_reports_the_direction_of_the_score_not_of_the_risk():
    """A high Risk *score* means low risk. "Risk down 22 points" reads as an
    improvement to anyone who has not read the methodology page, so the
    sentence talks about the score explicitly."""
    fact = _fact(_build(history_delta=DRIVER_DELTA, history_compare=COMPARE),
                 "change_driver")
    assert "that score down" in fact


def test_change_driver_states_what_that_category_now_contributes():
    """The point of the sentence is to connect the move to the composite: a
    22-point fall in a category worth 3.8 points is a different fact from the
    same fall in one worth 21."""
    fact = _fact(_build(history_delta=DRIVER_DELTA, history_compare=COMPARE),
                 "change_driver")
    assert "; it now contributes 3.8 of its 74.7 points." in fact and "Risk" in fact


def test_change_driver_omitted_when_no_category_moved():
    for delta in (None,
                  {"m1": {"dr": -14, "dc": -3.2}},          # no cat block
                  {"m1": {"dr": -14, "cat": {}}},           # empty cat block
                  {"m1": {"new": True}}):                   # new to the universe
        summary = _build(history_delta=delta, history_compare=COMPARE)
        assert "change_driver" not in _kinds(summary), delta


def test_change_driver_ignores_categories_the_payload_does_not_define():
    """`history.py` only ever writes the eight known categories, but a stray
    key must not be quoted at a reader as though it were a factor."""
    summary = _build(history_delta={"m1": {"dr": 2, "cat": {"nonsense": -99.0,
                                                            "quality": 5.0}}},
                     history_compare=COMPARE)
    fact = _fact(summary, "change_driver")
    assert "nonsense" not in fact
    assert "Quality" in fact


def test_change_driver_is_advice_free():
    fact = _fact(_build(history_delta=DRIVER_DELTA, history_compare=COMPARE),
                 "change_driver")
    assert ss.advice_terms_in(fact) == []


def test_change_driver_follows_the_change_sentence():
    """Order is the argument: how far, then why."""
    kinds = _kinds(_build(history_delta=DRIVER_DELTA, history_compare=COMPARE))
    assert kinds.index("change_driver") == kinds.index("change") + 1


# ---------------------------------------------------------------------------
# 5. Degradation - a thin stock still gets a valid, shorter summary
# ---------------------------------------------------------------------------

def test_an_almost_empty_detail_produces_a_summary_and_does_not_raise():
    summary = _build({"composite": 30.0, "rank": 400, "cat_scores": {},
                      "contrib": {}, "raw": {}, "pct": {}, "flags": {}})
    assert isinstance(summary, list)
    assert ss.advice_terms_in(ss.summary_text(summary)) == []
    assert "rank" in _kinds(summary)


def test_a_completely_empty_detail_does_not_raise():
    assert _build({}) is not None


@pytest.mark.parametrize("missing", ["composite", "rank", "peers", "price",
                                     "pt_mean", "metric_count", "flags", "pct"])
def test_dropping_any_single_field_never_raises(missing):
    detail = _detail()
    detail.pop(missing, None)
    text = _text(detail)
    assert ss.advice_terms_in(text) == []


def test_facts_that_cannot_be_stated_exactly_are_omitted_not_approximated():
    detail = _detail(peers=[])
    assert "peers" not in _kinds(_build(detail))


def test_every_fact_has_a_kind_and_non_empty_text():
    for fact in _build():
        assert fact["k"] and isinstance(fact["k"], str)
        assert fact["t"] and fact["t"].strip().endswith(".")


# ---------------------------------------------------------------------------
# 6. Formatting helpers
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n,expected", [
    (1, "1st"), (2, "2nd"), (3, "3rd"), (4, "4th"), (11, "11th"),
    (12, "12th"), (13, "13th"), (21, "21st"), (22, "22nd"), (23, "23rd"),
    (100, "100th"), (101, "101st"), (111, "111th"), (502, "502nd"),
])
def test_ordinals(n, expected):
    assert ss._ordinal(n) == expected


@pytest.mark.parametrize("p,expected", [
    (0.0, "the lowest"), (0.4, "the lowest"), (0.6, "the 1st"),
    (17.3, "the 17th"), (99.4, "the 99th"), (99.6, "the highest"),
    (100.0, "the highest"),
])
def test_percentile_phrasing_handles_both_extremes(p, expected):
    """A sector percentile really does reach 0 and 100, and "the 0th sector
    percentile" reads like a bug rather than "worst in its sector"."""
    assert ss._pctile_phrase(p) == expected


@pytest.mark.parametrize("value,fmt,expected", [
    (0.081, "pct", "8.1%"), (8.99, "ratio", "8.99"), (7.0, "int", "7"),
    (None, "pct", "n/a"), (-0.276, "pct", "-27.6%"),
])
def test_metric_formatting_matches_the_front_end(value, fmt, expected):
    """Mirrors ``fmtMetric`` in the emitted JS: the prose and the metric table
    below it must not disagree about the same number."""
    assert ss._fmt_metric(value, fmt) == expected


# ---- A stock scored on its own weight table (2026-11-06) ---------------------------------------
# The sentences read the generic table for every stock. For the 46 banks and insurers, whose
# Quality rests 75% on ROE, ROA and the equity ratio, JPM's "strongest inputs" were Piotroski at
# the 14th sector percentile and Accruals at the 2nd. The table is looked up from the engine's
# published profiles and the stock's own `wp`, as the drilldown's workings do.

_BANK_META = {**METRIC_META,
              "roe": {"label": "ROE", "fmt": "pct", "category": "quality"},
              "roa": {"label": "ROA", "fmt": "pct", "category": "quality"},
              "equity_ratio": {"label": "Equity Ratio", "fmt": "pct", "category": "quality"},
              "accruals": {"label": "Accruals", "fmt": "pct", "category": "quality", "dir": "lower"}}
_PROFILES = {"quality": {
    "generic": {"roic": 27, "piotroski_f_score": 15, "accruals": 5, "roe": 0, "roa": 0, "equity_ratio": 0},
    "bank": {"roic": 0, "piotroski_f_score": 15, "accruals": 10, "roe": 35, "roa": 25, "equity_ratio": 15}}}


def _bank(**overrides):
    d = _detail(
        contrib={"valuation": 5.0, "quality": 18.0, "growth": 3.0, "momentum": 4.0, "risk": 3.0,
                 "revisions": 2.0, "size": 1.0, "investment": 1.0},
        raw={"piotroski_f_score": 4.0, "accruals": 0.029, "roe": 0.17, "roa": 0.013,
             "equity_ratio": 0.08, "beta": 0.9, "volatility": 0.22},
        pct={"piotroski_f_score": 14.0, "accruals": 2.0, "roe": 91.0, "roa": 83.0,
             "equity_ratio": 40.0, "beta": 30.0, "volatility": 60.0},
        wp={"quality": "bank"})
    d.update(overrides)
    return d


def test_a_banks_strongest_inputs_come_from_the_bank_table():
    fact = _fact(_build(_bank(), metric_meta=_BANK_META, weight_profiles=_PROFILES), "best_inputs")
    assert "Inside Quality" in fact
    assert "ROE (17.0%)" in fact and "ROA (1.3%)" in fact, fact
    assert "Piotroski" not in fact and "Accruals" not in fact, fact


def test_a_banks_weakest_input_is_weighted_in_its_own_table():
    """Accruals carries weight for a bank too (10%), and at the 2nd percentile it is the floor."""
    fact = _fact(_build(_bank(), metric_meta=_BANK_META, weight_profiles=_PROFILES), "worst_input")
    assert "Accruals" in fact and "2nd sector percentile" in fact, fact


def test_without_a_wp_the_generic_table_stands():
    d = _bank(); d.pop("wp")
    fact = _fact(_build(d, metric_meta=_BANK_META, weight_profiles=_PROFILES), "best_inputs")
    assert "ROE" not in fact and "Piotroski" in fact, fact


def test_the_lookup_is_the_published_tables_and_nothing_else():
    got = ss.stock_metric_weights({"wp": {"quality": "bank", "valuation": "nonexistent"}},
                                  METRIC_WEIGHTS, _PROFILES)
    assert got["quality"] == _PROFILES["quality"]["bank"]
    assert got["valuation"] == METRIC_WEIGHTS["valuation"]       # no table published: generic stands
    assert ss.stock_metric_weights({}, METRIC_WEIGHTS, None) == METRIC_WEIGHTS


def test_every_published_bank_names_only_inputs_its_own_table_weights():
    """Over the published payload, rebuilt with the published profiles: a stock scored on another
    table never has a zero-weight metric of that table named as an input."""
    import json
    p = REPO / "dashboard_data.js"
    if not p.exists():
        pytest.skip("MISSING DATA: no published dashboard_data.js")
    s = p.read_text(encoding="utf-8")
    D = json.loads(s[s.index("{"):s.rindex("}") + 1])
    W = D.get("weights") or {}
    profiles = W.get("profiles")
    if not profiles:
        pytest.skip("MISSING DATA: the payload predates published weight profiles")
    meta = D.get("metric_meta") or {}
    checked = 0
    for t, d in D["stock_detail"].items():
        if not d.get("wp"):
            continue
        weights = ss.stock_metric_weights(d, W.get("metric_weights") or {}, profiles)
        zero = {m for c in weights for m, w in (weights[c] or {}).items() if not w}
        summary = ss.build_summary(d, universe_size=len(D["stock_detail"]), metric_meta=meta,
                                   metric_weights=W.get("metric_weights") or {}, weight_profiles=profiles)
        for kind in ("best_inputs", "worst_input"):
            txt = next((f["t"] for f in summary if f["k"] == kind), "")
            named = [m for m in zero if (meta.get(m) or {}).get("label") and (meta[m]["label"] + " (") in txt]
            assert not named, (t, kind, named, txt)
        checked += 1
    assert checked, "no stock in the payload is scored on a non-generic table"


def test_the_whole_account_stays_short():
    """Owner, 2026-12-09: "there is just way too many words everywhere." The eleven sentences of
    this module's own fixture came to 255 words before that day's rewrite and 184 after. A new
    clause has to take one off: the ceiling is the fixture's count, not a round number above it.
    A fixed fixture, so the verdict moves only with a commit."""
    full = _build(history_delta=DRIVER_DELTA, history_compare=COMPARE)
    words = sum(len(f["t"].split()) for f in full)
    assert len(full) == 11, _kinds(full)
    assert words <= 190, (words, [(f["k"], len(f["t"].split())) for f in full])
