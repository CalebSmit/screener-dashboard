"""Deterministic per-stock summaries.

Priority 4 / owner directive 2026-08-10, specified in
``plan/dashboard-north-star.md``: *replace the "Screener AI" chat with
generated per-stock summaries.*

The chat asked every visitor to paste their own Anthropic API key into
``localStorage`` and then called ``api.anthropic.com`` from the browser. For
the investment-club audience that meant a paid API account per student, a
lesson in pasting credentials into web pages, a per-question cost, and - the
part that actually mattered - **two students asking the same question got
different answers.** The tool's whole claim is auditability, so an
un-reproducible explainer works against it.

What replaces it is a template over fields the payload already carries. Every
sentence below is arithmetic on ``contrib``, ``cat_scores``, ``pct``, ``raw``,
``peers``, ``flags``, the analyst targets and the history spine. So a summary
is exact, identical for every viewer, free, instant, and cannot hallucinate.

Two rules govern the wording, and both are enforced by tests:

1. **A summary explains why a stock ranks where it does. It never says whether
   to buy it.** ``BANNED_TERMS`` is the machine-checkable form of the line in
   ``plan/dashboard-north-star.md``; ``advice_terms_in()`` finds any breach.
   "Ranks 1st, driven by valuation and momentum" is the good kind. "Attractive
   entry point" is the kind that would make this a liability for a student
   club rather than a teaching tool. **It bans the tool's words, not the
   index's names** - a check over *rendered* page text masks the data's own
   proper nouns first (``without_data_names()``), because "Best Buy" is a
   company and not a recommendation.
2. **Metric percentiles are sector-relative** (``factor_engine.compute_sector_percentiles``),
   so the text says "sector percentile" and never implies a universe ranking.
   The composite is **not** a percentile: it is the cardinal weighted blend of the
   category scores (Phase 13), and the text says so once, because a student needs
   told - until 2026-10-07 this note said the opposite and the page followed it.
3. **Metric percentiles are also direction-adjusted**, added 2026-09-11. The
   same function does ``100 - rank`` wherever ``METRIC_DIR`` is ``False``, so
   for 13 of the 37 published metrics the percentile runs *opposite* to the raw
   value quoted beside it. "the 97th sector percentile on EV/EBITDA (9.02)"
   reads as a contradiction, and the obvious repair - assuming the percentile
   tracks the number - is the wrong one. ``_label_and_value()`` appends
   "lower is better" for exactly those metrics. It describes the ranking rule,
   not an action, so it is not advice language.

Summaries are built here, at build time, and baked into the payload - not
computed in the browser - so what shipped is what a reader can diff.
"""

from __future__ import annotations

import math

import re
from collections.abc import Iterable
from datetime import date

CATEGORIES = [
    "valuation", "quality", "growth", "momentum",
    "risk", "revisions", "size", "investment",
]

CAT_LABELS = {
    "valuation": "Valuation", "quality": "Quality", "growth": "Growth",
    "momentum": "Momentum", "risk": "Risk", "revisions": "Revisions",
    "size": "Size", "investment": "Investment",
}

# Below this many analysts, the mean target is one or two opinions wide and the
# reader should be told. 5 is the threshold `check_run_health` already treats
# as thin coverage territory; nothing here depends on the exact number.
THIN_ANALYST_COUNT = 5

# How many metric percentiles must change availability between two runs before
# the change is worth telling a reader about. Arm at two, not one: measured over
# 12,044 ticker-transitions across 24 run-pairs, the median |rank change| is 6
# with no churn, **7** with one metric changed, and **21** with two or three
# (`research/2026-09-14-sell-discipline-and-hold-bands.md` §8.3). One lost
# metric is indistinguishable from ordinary run-to-run noise, and firing on it
# would mark 4.93% of transitions in order to say nothing; two or more triples
# the median move and marks 1.22%. A caveat that fires four times as often as it
# means anything trains a reader to ignore it - the same failure `CLAUDE.md`
# rule 7 names and the reason the bank-only "High severity" alarm was fixed.
MIN_INPUT_CHURN = 2

# Words that turn an explanation into a recommendation. Matched case-insensitively
# on word boundaries by `advice_terms_in()`. This list is deliberately blunt: a
# false positive costs one rephrased sentence, a false negative ships investment
# advice from a public site.
BANNED_TERMS = [
    "buy", "sell", "hold onto", "undervalued", "overvalued", "cheap",
    "expensive", "attractive", "unattractive", "bargain", "recommend",
    "recommendation", "outperform", "underperform", "should own",
    "worth owning", "avoid", "opportunity", "poised", "we think",
    "we like", "compelling", "must-own", "screaming", "no-brainer",
]

_BANNED_RE = re.compile(
    r"\b(" + "|".join(re.escape(t) for t in BANNED_TERMS) + r")\b",
    re.IGNORECASE,
)


def advice_terms_in(text: str) -> list[str]:
    """Return every banned recommendation term appearing in ``text``."""
    return [m.group(0) for m in _BANNED_RE.finditer(text or "")]


def without_data_names(text: str, names: Iterable[str]) -> str:
    """``text`` with the data's own proper nouns taken out, for an advice-language check.

    **The ban is on the tool's prose, not on the index's membership.** On 2026-11-10 the
    02:00 data loop discarded a complete, healthy run (HEALTH: PASS, Spearman 0.989, 499
    scored) because ``test_reporting_soon_is_a_calendar_not_a_leaderboard`` ran
    ``advice_terms_in`` over the whole rendered Reporting Soon panel, and **Best Buy Co.,
    Inc.** had just entered the fourteen-day window - its next report fell on 2026-11-24,
    exactly +14 days from that run date. The page was right: it printed the company's legal
    name. The check's premise - that no company reporting in the window has a banned word in
    its name - is a fact about the S&P 500 and the earnings calendar, and it went false with
    no commit touching anything. ``Best Buy`` is the only name in the universe that trips the
    ban (measured over the 499 rows of both the 2026-11-06 and 2026-11-10 payloads), which is
    why it took until the fourth of November's windows to fire.

    So a check over *rendered* text masks the names first. The blunt-list reasoning above -
    "a false positive costs one rephrased sentence" - is true of the tool's own sentences and
    false of a page that renders 499 companies' names: there a false positive costs a night of
    the evidence the whole project runs on.

    Each name is replaced by a space rather than removed, so neighbouring words cannot fuse
    into a new one, and the longest names go first so a shorter one cannot strand the rest of
    a longer. A genuine recommendation beside a masked name still matches: masking ``Best Buy
    Co., Inc.`` out of "Best Buy Co., Inc. is a buy" leaves "is a buy".
    """
    out = text or ""
    for name in sorted({str(n) for n in names if str(n).strip()}, key=len, reverse=True):
        out = re.sub(re.escape(name), " ", out, flags=re.IGNORECASE)
    return out


def without_verified_quotes(text: str, quotes: Iterable[str]) -> str:
    """``text`` with each exact verified filing quote taken out, for an advice-language check.

    The second opinion's cards print sentences copied word for word from SEC filings. A filing may
    say "sell" or "buy" about the company's own business; that is the company's text, checked to be
    in the filing, and not the tool's prose. Each quote is blanked to a space, longest first, the
    same way ``without_data_names`` blanks names, so the words either side cannot fuse and a
    recommendation written beside a quote still matches.
    """
    out = text or ""
    for q in sorted({str(q) for q in quotes if str(q).strip()}, key=len, reverse=True):
        out = out.replace(q, " ")
    return out


# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------

def _ordinal(n: int) -> str:
    """1 -> '1st', 2 -> '2nd', 11 -> '11th', 23 -> '23rd'."""
    n = int(n)
    if 10 <= (n % 100) <= 20:
        suffix = "th"
    else:
        suffix = {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def _pctile_phrase(p: float) -> str:
    """"the 97th", "the lowest", "the highest".

    A sector percentile is the midpoint rank, (rank - 0.5) / n x 100 (since 2026-10-09), so
    the best and worst in a sector read 50/n from the ends - near 100 and 0 but not on them; a
    value that rounds to 0 or 100 still reads as "the lowest" / "the highest" rather than as
    "the 0th", which looks like a bug.
    """
    n = round(p)
    if n <= 0:
        return "the lowest"
    if n >= 100:
        return "the highest"
    return f"the {_ordinal(n)}"


def _pctile_short(p: float) -> str:
    """``_pctile_phrase`` without its article: "97th", "lowest", "highest"."""
    return _pctile_phrase(p)[len("the "):]


def _fmt_metric(value, fmt: str) -> str:
    """Mirror of ``fmtMetric`` in the emitted JS, so prose and table agree."""
    if value is None:
        return "n/a"
    if fmt == "pct":
        return _pct_plain(value)
    if fmt == "bp":
        return f"{value * 10000:.0f} bp"
    if fmt == "int":
        return f"{round(value):.0f}"
    if fmt == "score":
        return f"{value:.0f}" if abs(value - round(value)) < 1e-9 else f"{value:.1f}"
    return f"{value:.2f}"


def _pct_plain(value: float, d: int = 1) -> str:
    """Mirror of ``pctNearZero``/``pctPlain`` in the emitted JS (2026-11-06).

    The page's rule for a percentage near zero: a value that is not zero takes one more decimal
    rather than printing as a zero, and one still zero at that precision prints unsigned. The JS
    formatters were brought under it on 2026-11-03; this prose mirror was not, and the 18:34 run
    on 2026-11-06 printed LNT's 12-1 month return as "(-0.0%)" in its summary sentence - gate 1
    red on the published payload (``tests/test_every_panel_reads_clean.py``)."""
    pct = value * 100
    dd = d
    if pct != 0 and float(f"{pct:.{d}f}") == 0:
        dd = d + 1
    if float(f"{pct:.{dd}f}") == 0:
        return f"{0:.{d}f}%"
    return f"{pct:.{dd}f}%"


def _fmt_money(value) -> str:
    if value is None:
        return "n/a"
    return f"${value:,.2f}"


def _num(value):
    """Coerce to float, or None for missing/non-numeric."""
    if value is None or isinstance(value, bool):
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return None if f != f else f  # NaN


def _join(items: list[str]) -> str:
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return ", ".join(items[:-1]) + f" and {items[-1]}"


# ---------------------------------------------------------------------------
# Sentence builders. Each returns a string or None; None means "no honest
# sentence can be made from the data present", and the fact is simply omitted
# rather than guessed at.
# ---------------------------------------------------------------------------

def _scored_categories(detail: dict) -> list[str]:
    cats = detail.get("cat_scores") or {}
    return [c for c in CATEGORIES if _num(cats.get(c)) is not None]


def _share_text(share: float, rank: int, n: int) -> str:
    """The share of the other stocks this one is ahead of, as printed.

    Whole percent, except where whole percent would state an extreme that is not true: the 3rd of
    499 is ahead of 99.6%, and "ahead of 100%" reads as first (it printed exactly that for the 2nd
    to the 3rd stock every run until 2026-11-05). So a share that is not 100 or 0 but rounds to one
    takes a decimal, and if a decimal still rounds to the extreme it is cut toward the true side.
    The page's near-zero rule for percentages (`pctNearZero`), applied at both ends.
    """
    whole = f"{share:.0f}"
    if (whole == "100" and rank > 1) or (whole == "0" and rank < n):
        one = f"{share:.1f}"
        if one == "100.0":
            one = f"{math.floor(share * 10) / 10:.1f}"
        elif one == "0.0":
            one = f"{math.ceil(share * 10) / 10:.1f}"
        return one
    return whole


def _sentence_rank(detail: dict, universe_size: int) -> str | None:
    """Rank, the share of the universe it beats, and what the composite is.

    The share is derived from the **rank**, never from the composite. Until
    2026-10-07 the second sentence read *"Its composite of 73.7 is a percentile:
    it scores above 74% of the universe"*, which is false for almost every
    stock: ``Composite`` has been the **cardinal** weighted average of the
    category scores since Phase 13 (F1) - ``compute_composite`` keeps magnitude
    as the ranking key - and the percentile is the separate ``Composite_Pct``
    column. Measured over all 502 baked summaries on 2026-10-06 and again on
    2026-10-07 (``research/measurements/2026-10-06-rank-sentence-claim.py``) the
    claimed share was wrong by a **median of 19.6 points**, by more than 10
    points for **74.9%** of stocks, and by **31.2** at worst - and it told the
    stock ranked **1st of 502** that it scored above 74% of the universe.

    Two things keep the replacement true for every stock rather than for most:

    * the share comes from ``(N - rank) / (N - 1)``, so it is exact arithmetic on
      two numbers printed in the same sentence; and
    * the count of category scores is the number this stock actually has, not a
      hard-coded eight. Measured 2026-10-07: 500 stocks have eight, one has six
      and one has five, so "its eight category scores" would itself have been a
      new false claim for two of them.

    It deliberately does **not** claim the composite *equals* the weighted
    average: a coverage discount is applied afterwards for stocks below 80%
    metric coverage (3 of 502 on the 2026-10-07 payload - FDXF, PSKY, L), and
    the payload does not yet carry the coverage figure that discount reads, so
    the exact chain cannot be shown here honestly. Principle 5 of
    ``plan/calculation-transparency.md``: say what cannot be shown rather than
    print an equation that does not reproduce. Stage T0b adds that step to the
    drilldown's composite line, where the numbers for it will exist.
    """
    rank = _num(detail.get("rank"))
    composite = _num(detail.get("composite"))
    if rank is None or composite is None or not universe_size:
        return None
    n = int(universe_size)
    sentence = f"Ranks {_ordinal(rank)} of {n}"
    if n > 1:
        # Ahead of this share of the *other* stocks: rank 1 beats all n-1 of
        # them, the last beats none. Both operands are on screen, so a reader
        # can check the division.
        share = (n - rank) / (n - 1) * 100
        sentence += f", ahead of {_share_text(share, rank, n)}% of the other {n - 1} stocks"
    # Shortened 2026-12-09 (owner: fewer words). The sentence no longer counts the stock's
    # category scores - "How it adds up" prints every one - so it cannot miscount them either
    # (the 2026-10-07 hazard). What it keeps is the caveat: since 2026-11-19 a category the
    # stock could not be scored on still counts, at the sector median
    # (factor_engine.MISSING_CATEGORY_SCORE) - the one with no score and a positive contribution.
    filled = _filled_categories(detail)
    gap = ""
    if filled:
        gap = (" The one category it could not be scored on counts at 50, the sector median."
               if len(filled) == 1 else
               f" The {len(filled)} categories it could not be scored on count at 50, "
               f"the sector median.")
    return f"{sentence}. Composite {composite:.1f} out of 100, not a percentile.{gap}"


def _filled_categories(detail: dict) -> list[str]:
    """The categories with no score that still count, at 50 (a positive contribution)."""
    contrib = detail.get("contrib") or {}
    scores = detail.get("cat_scores") or {}
    return [c for c in CATEGORIES
            if _num(scores.get(c)) is None and (_num(contrib.get(c)) or 0) > 0]


def _sentence_drivers(detail: dict) -> str | None:
    """The two categories supplying the most composite points."""
    composite = _num(detail.get("composite"))
    contrib = detail.get("contrib") or {}
    scores = detail.get("cat_scores") or {}
    live = [
        (c, _num(contrib.get(c)), _num(scores.get(c)))
        for c in _scored_categories(detail)
        if _num(contrib.get(c)) is not None
    ]
    if not live or composite is None:
        return None
    live.sort(key=lambda t: t[1], reverse=True)
    top = live[:2]
    parts = [
        f"{CAT_LABELS[c]} (score {s:.0f}, {k:.1f} points)"
        for c, k, s in top
    ]
    total = sum(k for _, k, _ in top)
    # "Top contributors", not "most of that composite": the two largest supplied under half
    # of it for the median stock (2026-12-09).
    return (
        f"Top contributors: {_join(parts)}, "
        f"{total:.1f} of its {composite:.1f} points."
    )


# What a low score means in the three categories where a reader's instinct runs the wrong way
# (club readiness, 2026-10-19; `plan/club-readiness.md`). "Its weakest scored category is Size at
# 2 out of 100" was the weakest-category sentence for 107 of 501 stocks on the 2026-10-19 run,
# and it reads as a weakness of the business for every megacap: a high Size score is a *smaller*
# company, so a 2 says the company is one of the largest in its sector. Risk and Investment run
# the same way ("Risk at 21" reads as low risk). The direction is the one the page's key states
# (`generate_dashboard.SCORE_KEY`, claim `dashboard.score_key`). Said only below 50, where the
# score is on the "more" side of the sector median; each clause is checked against the payload
# by `tests/test_stock_summary.py::test_a_low_score_in_an_inverted_category_says_what_it_means`.
LOW_SCORE_MEANS = {
    "size": "A higher Size score means a smaller company, so a score of {n} makes it {what}.",
    "risk": ("A higher Risk score means a calmer price, so a score of {n} puts it on the more "
             "volatile side of its sector on volatility, beta and drawdown together."),
    "investment": ("A higher Investment score means slower growth in total assets, so a score of "
                   "{n} means its total assets grew faster than most of its sector's."),
}
# A Size score at or below this is in roughly the largest tenth of its sector by market value
# (measured 2026-10-19: every stock scoring under 10 was at or above its sector's 90th percentile).
LARGEST_SIZE_SCORE = 10


def _low_score_means(cat: str, score: float) -> str | None:
    n = round(score)
    if cat not in LOW_SCORE_MEANS or n >= 50:
        return None
    what = ("one of the largest companies in its sector" if n <= LARGEST_SIZE_SCORE
            else "a larger company than most of its sector")
    return LOW_SCORE_MEANS[cat].format(n=n, what=what)


def _sentence_weakest(detail: dict) -> str | None:
    """The lowest-scoring category it actually has a score for, and - for Size, Risk and
    Investment, where a low score is easily misread - what that low score means."""
    contrib = detail.get("contrib") or {}
    scores = detail.get("cat_scores") or {}
    live = [(c, _num(scores.get(c)), _num(contrib.get(c)))
            for c in _scored_categories(detail)]
    if len(live) < 2:
        return None
    live.sort(key=lambda t: t[1])
    cat, score, points = live[0]
    tail = f" ({points:.1f} points)" if points is not None else ""
    means = _low_score_means(cat, score)
    return (
        f"Lowest category score: {CAT_LABELS[cat]} at {score:.0f} "
        f"out of 100{tail}; 50 is the sector median."
        + (f" {means}" if means else "")
    )


def _weighted_metrics(detail: dict, metric_weights: dict, category: str
                      ) -> list[tuple[str, float, float]]:
    """(metric, percentile, raw) for metrics that carry weight and have a value."""
    pct = detail.get("pct") or {}
    raw = detail.get("raw") or {}
    out = []
    for metric, weight in (metric_weights.get(category) or {}).items():
        if not _num(weight):
            continue
        p = _num(pct.get(metric))
        if p is None:
            continue
        out.append((metric, p, _num(raw.get(metric))))
    return out


def _label_and_value(metric: str, raw, metric_meta: dict) -> str:
    """"EV/EBITDA (6.95, lower is better)".

    The percentile quoted beside this value is direction-adjusted - see
    ``factor_engine.compute_sector_percentiles`` - so for the 13 of 37 published
    metrics where lower is better, the percentile runs *opposite* to the number
    printed here. "the 99th sector percentile on EV/EBITDA (6.95)" reads as a
    contradiction without the qualifier, and the obvious repair a reader makes
    is the wrong one.

    The qualifier is added only for inverted metrics, which is where the
    ambiguity lives; the drilldown's per-metric direction chip covers all 37.
    Prose here is ~101 KB gzipped across 502 stocks, so a phrase on every metric
    in every sentence is not free.

    "lower is better" states how the tool ranks, not what to do about it, so it
    is not advice language - ``BANNED_TERMS`` is unaffected.
    """
    meta = metric_meta.get(metric) or {}
    label = meta.get("label", metric)
    if raw is None:
        return label
    value = _fmt_metric(raw, meta.get("fmt", "ratio"))
    if meta.get("dir") == "lower":
        return f"{label} ({value}, lower is better)"
    return f"{label} ({value})"


def _sentence_best_inputs(detail: dict, metric_meta: dict,
                          metric_weights: dict) -> str | None:
    """Name the strongest inputs inside the strongest category."""
    contrib = detail.get("contrib") or {}
    live = [(c, _num(contrib.get(c))) for c in _scored_categories(detail)
            if _num(contrib.get(c)) is not None]
    if not live:
        return None
    lead = max(live, key=lambda t: t[1])[0]
    metrics = _weighted_metrics(detail, metric_weights, lead)
    if not metrics:
        return None
    metrics.sort(key=lambda t: t[1], reverse=True)
    best = metrics[:2]
    # "97th sector percentile on X and 91st on Y" - the qualifier is
    # stated once and carried, so the sentence does not read as boilerplate.
    parts = [
        _pctile_short(p)
        + (" sector percentile" if i == 0 else "")
        + f" on {_label_and_value(m, r, metric_meta)}"
        for i, (m, p, r) in enumerate(best)
    ]
    return f"Inside {CAT_LABELS[lead]}: {_join(parts)}."


def _sentence_worst_input(detail: dict, metric_meta: dict,
                          metric_weights: dict) -> str | None:
    """The single weakest weighted input anywhere in the score."""
    metrics: list[tuple[str, float, float]] = []
    for cat in _scored_categories(detail):
        metrics.extend(_weighted_metrics(detail, metric_weights, cat))
    if not metrics:
        return None
    metric, p, raw = min(metrics, key=lambda t: t[1])
    return (
        f"Lowest-ranked weighted input: "
        f"{_label_and_value(metric, raw, metric_meta)}, "
        f"{_pctile_short(p)} sector percentile."
    )


def _baseline_phrase(compare: dict | None, key: str, *, short: bool = False,
                     age: bool = True) -> str:
    """"the run of Aug 14, 2026 (32 days ago)", or a generic fallback.

    ``short`` drops "the run of" ("Aug 14, 2026 (32 days ago)"); ``age=False`` drops the
    days, for a sentence that follows one which has just given them.
    """
    base = (compare or {}).get(key) or {}
    date, gap = base.get("date"), base.get("gap_days")
    if not date:
        return "the last comparable run"
    when = _fmt_iso(date) if short else f"the run of {_fmt_iso(date)}"
    if gap and age:
        when += f" ({int(gap)} day{'s' if int(gap) != 1 else ''} ago)"
    return when


def _pick_comparison(delta: dict | None) -> tuple[str, dict] | None:
    """Which history baseline the change sentences report against.

    The ~1-month window is preferred over the previous run for the same reason
    the movers panel prefers it (``plan/dashboard-inventory.md``): measured on
    this repo's snapshots, every material one-day mover on 2026-08-25 was a
    round-trip, while 169 of 193 one-month moves were genuine trends.

    Both change sentences read the baseline from here rather than choosing one
    each. Two sentences that picked independently could report a rank move
    against one run and explain it with category moves from another, and the
    drilldown would read as self-contradictory with no way for a reader to tell
    which window each number came from.
    """
    if not delta:
        return None
    for key in ("m1", "prev"):
        entry = delta.get(key)
        if not entry:
            continue
        if entry.get("new"):
            return key, entry
        if _num(entry.get("dr")) is None:
            continue
        return key, entry
    return None


def _sentence_change(delta: dict | None, compare: dict | None) -> str | None:
    """Rank movement against the baseline chosen by ``_pick_comparison``."""
    picked = _pick_comparison(delta)
    if picked is None:
        return None
    key, entry = picked
    when = _baseline_phrase(compare, key)
    if entry.get("new"):
        return f"It was not in {when}, so no rank change is available."
    dr = _num(entry.get("dr"))
    dc = _num(entry.get("dc"))
    if dr is None:
        return None
    steps = int(abs(dr))
    places = "place" if steps == 1 else "places"
    move = f"moved up {steps} {places}" if dr > 0 else (
        f"moved down {steps} {places}" if dr < 0 else "held its rank")
    tail = ""
    if dc is not None and abs(dc) >= 0.05:
        direction = "up" if dc > 0 else "down"
        tail = f", composite {direction} {abs(dc):.1f}"
    return f"Since {_baseline_phrase(compare, key, short=True)}: {move}{tail}."


def _sentence_change_driver(detail: dict, delta: dict | None,
                            compare: dict | None) -> str | None:
    """Which category moved most since the baseline, and what it now contributes.

    ``_sentence_change`` says *how far* a stock moved. This says *why*, which is
    the distinction the sell-discipline research turns on: Akepanidtaworn, Di
    Mascio, Imas & Schmidt (2023, *Journal of Finance* 78(6)) find institutional
    sells trail a random-sell counterfactual by 80 bp/year because attention
    goes to prior-return extremes, while their earnings-day natural experiment
    (+150 bp/year) shows sells anchored to *information* do well. A screener
    that reports the size of a move and not its cause is supplying exactly the
    first kind of input. See ``research/2026-09-14-sell-discipline-and-hold-bands.md``.

    The category score is named explicitly ("its Risk score") rather than the
    category alone, because a high Risk *score* means low risk and "Risk down
    22 points" reads as an improvement to anyone who has not read the
    methodology page.
    """
    picked = _pick_comparison(delta)
    if picked is None:
        return None
    key, entry = picked
    if entry.get("new"):
        return None
    moves = [
        (cat, _num(value))
        for cat, value in (entry.get("cat") or {}).items()
        if cat in CAT_LABELS and _num(value)
    ]
    if not moves:
        return None
    # Ties break on the category order history.py wrote, which is fixed, so the
    # sentence is reproducible across builds of the same run.
    cat, move = max(moves, key=lambda t: abs(t[1]))
    label = CAT_LABELS[cat]
    direction = "up" if move > 0 else "down"
    sentence = (
        f"Largest category move since "
        f"{_baseline_phrase(compare, key, short=True, age=False)}: "
        f"{label}, that score {direction} {abs(move):.1f} points"
    )
    # Kept through the 2026-12-09 shortening: a 22-point fall in a category worth 3.8 points is
    # a different fact from the same fall in one worth 21.
    contrib = _num((detail.get("contrib") or {}).get(cat))
    composite = _num(detail.get("composite"))
    if contrib is not None and composite is not None:
        sentence += f"; it now contributes {contrib:.1f} of its {composite:.1f} points"
    return sentence + "."


def _sentence_input_churn(delta: dict | None, compare: dict | None) -> str | None:
    """Whether part of the move is the inputs changing rather than the company.

    ``_sentence_change`` says *how far* a stock moved and ``_sentence_change_driver``
    says *which category* moved. Neither can say whether the move is
    information. When a metric percentile flips between present and absent, its
    category renormalises over a different metric set, so the score moves as a
    matter of arithmetic - no company event required. That mechanism needs no
    significance test; only its size was ever in question, and it was measured:
    two or more changed inputs triples the median |rank change| from 6 to 21
    (``research/2026-09-14-sell-discipline-and-hold-bands.md`` §8.3, over 12,044
    ticker-transitions).

    **It is worded as a caveat on the move, never as a reason to act**, and that
    is the finding rather than a style preference. Churn of two or more leaves
    52.4% of names worse off against a 44.6% base rate - near-symmetric. It
    scatters ranks; it does not push them down. A surface that presented
    "measurement got noisier" as deterioration would be manufacturing exactly
    the kind of sell trigger Akepanidtaworn et al. (2023) find destroys value.

    Reports against the same baseline as the other two change sentences, via
    ``_pick_comparison`` - a caveat attached to a different window than the move
    it qualifies would be worse than no caveat.
    """
    picked = _pick_comparison(delta)
    if picked is None:
        return None
    key, entry = picked
    if entry.get("new"):
        return None
    churn = entry.get("ch")
    if not isinstance(churn, (list, tuple)) or len(churn) != 2:
        return None
    lost, gained = _num(churn[0]) or 0, _num(churn[1]) or 0
    total = int(lost) + int(gained)
    if total < MIN_INPUT_CHURN:
        return None

    when = _baseline_phrase(compare, key)
    lost, gained = int(lost), int(gained)
    if lost and gained:
        head = (f"{lost} of the metrics behind this score could be computed for "
                f"{when} and cannot be now, and {gained} went the other way")
    elif lost:
        head = (f"{lost} of the metrics behind this score could be computed for "
                f"{when} and cannot be now")
    else:
        head = (f"{gained} of the metrics behind this score could not be "
                f"computed for {when} and can be now")
    return (
        f"Caution on that comparison: {head}. The affected categories were "
        f"reweighted over a different metric set on the two runs, so part of "
        f"the move measures the change in inputs rather than a change in the "
        f"company."
    )


def _sentence_target(detail: dict) -> str | None:
    price = _num(detail.get("price"))
    target = _num(detail.get("pt_mean"))
    analysts = _num(detail.get("num_analysts"))
    if price is None or target is None or price <= 0:
        return "No mean analyst price target was available for this run."
    gap = (target / price - 1) * 100
    direction = "above" if gap >= 0 else "below"
    who = ""
    if analysts:
        who = f", the mean of {int(analysts)} analyst estimate"
        who += "s" if int(analysts) != 1 else ""
        if analysts < THIN_ANALYST_COUNT:
            who += ", a thin basis"
    return (
        f"Last price {_fmt_money(price)}; analyst target "
        f"{_fmt_money(target)}, {abs(gap):.1f}% {direction}{who}."
    )


def _sentence_peers(detail: dict) -> str | None:
    """Where it sits among the sector names closest to it by market cap."""
    peers = detail.get("peers") or []
    composite = _num(detail.get("composite"))
    sector = detail.get("sector") or "sector"
    scored = [(p.get("ticker"), _num(p.get("composite"))) for p in peers]
    scored = [(t, c) for t, c in scored if c is not None and t]
    if not scored or composite is None:
        return None
    better = sum(1 for _, c in scored if c > composite)
    group = len(scored) + 1
    # The best peer left the sentence 2026-12-09 (owner: fewer words); the sheet's peer table
    # lists every one with its composite.
    return (
        f"Ranks {_ordinal(better + 1)} of {group} with the {len(scored)} closest "
        f"{sector} names by market cap."
    )


def _sentence_flags(detail: dict) -> str | None:
    flags = detail.get("flags") or {}
    parts = []
    if detail.get("vt"):
        sev = _num(flags.get("vt_severity"))
        parts.append("a value trap" + (f" (severity {sev:.0f}/100)" if sev else ""))
    if detail.get("gt"):
        sev = _num(flags.get("gt_severity"))
        parts.append("a growth trap" + (f" (severity {sev:.0f}/100)" if sev else ""))
    if flags.get("beneish_flag"):
        parts.append("an earnings-manipulation risk on the Beneish M-score")
    if flags.get("channel_stuffing"):
        parts.append("a channel-stuffing risk (receivables growing faster than revenue)")
    if not parts:
        return "It carries no value-trap, growth-trap or accounting flag."
    return f"Flagged as {_join(parts)}."


def _sentence_earnings(detail: dict, run_date: str | None) -> str | None:
    """When the company next reports, and whether that date is confirmed.

    North-star gap 4, and the one selling behaviour the evidence positively
    endorses: in Akepanidtaworn, Di Mascio, Imas & Schmidt (2023, *Journal of
    Finance* 78(6)), sells executed on a holding's earnings-announcement day
    beat non-announcement-day sells by **more than +150 bp/year** and are the
    only sells in the sample that beat a random-sell counterfactual. The paper
    reads that as attention: the announcement is an exogenous, pre-scheduled
    shock that puts the position in front of the manager. A screener cannot
    supply attention, but it can supply the schedule.

    Three wording decisions, all with tests:

    * **The horizon is anchored to the run, not to the reader's clock.** The
      summary is baked into the payload at build time and must read identically
      for everyone (that property is why the chat was removed), so "36 days
      after this run" is the only phrasing that cannot silently go stale into a
      falsehood the way a bare "in 36 days" would over a weekend.
    * **An estimated date is labelled every time.** Measured across all 503
      tickers on 2026-09-29, 209 of the 492 forthcoming dates (42.5%) were
      provider estimates rather than company-announced schedules.
    * **A date *before* the run date is dropped, never relabelled.** It cannot be
      shown as "next" and there is no evidence for what it is. That guard is not
      hypothetical: 11 of 503 names that day carried a date already in the past,
      the provider not having scheduled the next one. A date **on** the run date
      is a different case and is kept, as "the day of this run": it genuinely is
      the next report, and by the paper above it is the one day on which a sell
      beats its counterfactual, so dropping it would withhold the schedule
      exactly where the evidence says the schedule matters most. These three
      lines read "at or before" until 2026-10-25, when the claims mutation audit
      found that no code had ever done that - see claim ``summary.earnings``.
    """
    earn = detail.get("earn") or {}
    day = earn.get("d")
    if not day or not run_date:
        return None
    try:
        anchor = date.fromisoformat(str(run_date)[:10])
        when = date.fromisoformat(str(day)[:10])
    except (TypeError, ValueError):
        return None
    days = (when - anchor).days
    if days < 0:
        return None

    end_raw = earn.get("end")
    end = None
    if end_raw:
        try:
            end = date.fromisoformat(str(end_raw)[:10])
        except (TypeError, ValueError):
            end = None
    if end and end > when:
        window = f"between {_fmt_day(when)} and {_fmt_day(end)}"
    else:
        window = f"on {_fmt_day(when)}"

    if days == 0:
        horizon = "the day of this run"
    elif days == 1:
        horizon = "the day after this run"
    else:
        horizon = f"{days} days after this run"

    # The caveat is not shortened (2026-12-09): "unconfirmed" alone does not say by whom.
    tail = (" (a provider estimate, not yet confirmed by the company)"
            if earn.get("est") else "")
    return f"Reports earnings {window}, {horizon}{tail}."


def _fmt_day(value: date) -> str:
    """``Nov 4, 2026`` - the format the rest of the page uses (2026-10-16; it read
    ``4 Nov 2026`` beside the page's ``Oct 16, 2026``). Spelled out rather than
    strftime('%-d'), which is not portable to Windows, where this runs."""
    return f"{value.strftime('%b')} {value.day}, {value.year}"


def _fmt_iso(value) -> str:
    """An ISO run date (``2026-09-16``) as ``Sep 16, 2026``; anything else unchanged."""
    try:
        return _fmt_day(date.fromisoformat(str(value)[:10]))
    except (TypeError, ValueError):
        return str(value)


def _sentence_confidence(detail: dict) -> str | None:
    """How much of the score is actually supported by data."""
    count = _num(detail.get("metric_count"))
    total = _num(detail.get("metric_total"))
    flags = detail.get("flags") or {}
    # Since 2026-11-19 a category with no score still counts, at 50 (row 0.8m); until
    # 2026-12-09 this sentence went on saying its weight had been shared out, on the same sheet
    # whose lead said it counted at 50 (5 stocks on the 2026-12-07 run).
    _filled = set(_filled_categories(detail))
    filled = [CAT_LABELS[c] for c in CATEGORIES if c in _filled]
    missing = [CAT_LABELS[c] for c in CATEGORIES
               if _num((detail.get("cat_scores") or {}).get(c)) is None and c not in _filled]
    # Each caveat is its own sentence. `_join` is wrong here: the category-list
    # caveat already contains commas and an "and", so comma-joining these
    # produced one unreadable run-on for the stocks that need the caveats most
    # (FDXF, 12 of 18 metrics with three categories withheld and stale filings).
    bits = []
    if count is not None and total:
        bits.append(f"The score rests on {int(count)} of {int(total)} metrics.")
    if filled:
        bits.append(
            f"{_join(filled)} could not be scored for this stock and "
            f"{'counts' if len(filled) == 1 else 'count'} at 50, the sector median."
        )
    if missing:
        bits.append(
            f"{_join(missing)} could not be scored for this stock, so the "
            f"remaining categories were reweighted to fill the gap."
        )
    if flags.get("stale_data"):
        # What is old is the statement the score READ, never "its filings" (2026-11-18). The
        # flag ages `_stmt_date_financials`, the income statement's period end. Since 2026-11-17
        # that is the fiscal year end whenever the fetch fell back to the annual statement, and
        # on the first run after it 27 of 27 flagged stocks had a newer filing on record - 22 of
        # them filed within the bar itself (Amazon: "filings ... stale (322 days old)", 10-Q
        # filed 19 days earlier). research/2026-11-18-synthesis-what-the-screener-knows-about-its-inputs.md
        age = _num(flags.get("stmt_age_days"))
        old = f" ({int(age)} days old)" if age else ""
        replaced = flags.get("annual_instead")
        if (isinstance(replaced, str) and "income statement" in replaced
                and not flags.get("q_rejected")):
            # The same condition and the same cause the Data Provenance panel's "Last fiscal
            # year used" states; the age is the income statement's, so the sentence is only
            # this one when the income statement is among the statements replaced.
            bits.append(f"Its {replaced} figures are the last fiscal year's{old}: the data "
                        "source's quarterly figures could not be summed to twelve months.")
        else:
            bits.append(f"The income statement this score read is flagged stale{old}.")
    if detail.get("eps_mismatch"):
        bits.append("Its reported and normalised EPS disagree, so earnings-based "
                    "metrics carry more uncertainty.")
    if not bits:
        return None
    return " ".join(bits)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def stock_metric_weights(detail: dict, metric_weights: dict, weight_profiles: dict | None) -> dict:
    """The metric weights this stock was scored with, per category (2026-11-06).

    A lookup, never a re-derivation (CLAUDE.md row 0.8): ``weight_profiles`` is the engine's own
    published tables (``weights.profiles``, from ``factor_engine.metric_weight_profiles``) and
    ``detail["wp"]`` names the table each category used where it is not the generic one - the
    same lookup the drilldown's workings make (``weightProfile`` in the page). Without it the
    sentences read the generic table for every stock: for the 46 banks and insurers, whose
    Quality rests 75% on ROE, ROA and the equity ratio, JPM's "strongest inputs" were Piotroski
    at the 14th sector percentile and Accruals at the 2nd."""
    out = dict(metric_weights or {})
    for cat, pid in (detail.get("wp") or {}).items():
        table = ((weight_profiles or {}).get(cat) or {}).get(pid)
        if table:
            out[cat] = table
    return out


def build_summary(detail: dict, *, universe_size: int, metric_meta: dict,
                  metric_weights: dict, history_delta: dict | None = None,
                  history_compare: dict | None = None,
                  run_date: str | None = None,
                  weight_profiles: dict | None = None) -> list[dict]:
    """Build the ordered fact list for one stock.

    Returns ``[{"k": kind, "t": sentence}, ...]``. ``kind`` lets the front end
    style a fact without parsing its text; the text is the whole payload.

    Every element is optional: a fact that cannot be stated exactly from the
    data present is dropped, never approximated. A stock with no history, no
    analyst coverage and one scored category still gets a valid - shorter -
    summary.
    """
    metric_weights = stock_metric_weights(detail, metric_weights, weight_profiles)
    facts: list[tuple[str, str | None]] = [
        ("rank", _sentence_rank(detail, universe_size)),
        ("drivers", _sentence_drivers(detail)),
        ("weakest", _sentence_weakest(detail)),
        ("best_inputs", _sentence_best_inputs(detail, metric_meta, metric_weights)),
        ("worst_input", _sentence_worst_input(detail, metric_meta, metric_weights)),
        ("change", _sentence_change(history_delta, history_compare)),
        ("change_driver", _sentence_change_driver(detail, history_delta,
                                                  history_compare)),
        # Immediately after the two sentences it qualifies, so a reader cannot
        # meet the move without meeting the caveat on it.
        ("input_churn", _sentence_input_churn(history_delta, history_compare)),
        ("target", _sentence_target(detail)),
        ("peers", _sentence_peers(detail)),
        ("flags", _sentence_flags(detail)),
        ("confidence", _sentence_confidence(detail)),
        # Last, and immediately after `confidence`, because it is the same kind
        # of statement: how far the score in front of you can be trusted to
        # stand. `confidence` says what the score rests on; this says when those
        # inputs are next replaced. Measured 2026-09-17 across the live payload,
        # the fundamentals categories move for essentially nobody between
        # filings (largest one-month Quality move: one stock in 500), so the
        # report date is when they move at all.
        ("earnings", _sentence_earnings(detail, run_date)),
    ]
    return [{"k": k, "t": t} for k, t in facts if t]


def summary_text(summary: list[dict]) -> str:
    """Flatten a summary back to one string - used by tests and the tear sheet."""
    return " ".join(f.get("t", "") for f in (summary or []))
