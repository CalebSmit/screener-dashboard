"""Investment-club readiness: can a first-year student open this on a phone and understand it?

WHY THIS EXISTS - 2026-10-19 (CLAUDE.md priority 7, ``plan/club-readiness.md``).

A walkthrough at 375px as a first-year finance student found the page explained itself to a
mouse and not to a thumb. The table's header tooltips said which way each score runs ("a high
Risk score means LOW risk") and what the trap-flag column was; a phone hides that header and a
touch screen never shows a tooltip. So a phone reader met "Risk 21", "Size 2" and a bare "Value"
chip with nothing on the page to say what they meant, and searching for a stock that has left the
index answered "Try a wider sector".

The fixes are display-only: a "What the columns mean" key above the ranking (also reached from
the Trap flags tile and the search palette), one line under the stock sheet's scores, the guide's
first statement, "trap" on the phone's flag chips, a named answer for a ticker this run did not
score, a gloss for "pp" in the Market backdrop, and a two-stock comparison that fits a phone.

The key says how flags are computed and which way each score runs, so it is held to the rule for
every such sentence (``claims.py``, ``dashboard.score_key`` and ``dashboard.trap_flag_key``): the
thresholds come from ``config.yaml``, the engine must flag what the key describes, and each
category's score must move with what its line says on the published payload.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import claims  # noqa: E402
import factor_engine  # noqa: E402
import generate_dashboard as gd  # noqa: E402
import stock_summary  # noqa: E402

PAGE = ROOT / "index.html"
PAYLOAD = ROOT / "dashboard_data.js"
from tests import examples  # noqa: E402 - the stock a browser test opens (2026-11-04)
from tests import phone as phone_taps  # noqa: E402 - what a phone reader taps first (2026-11-22)
EX = examples.stock("EXPE")  # a stock with every section of the sheet
# detail: the sheets opened here are read for the score row (.msr-note, the score cards: cat_scores,
# contrib) and the context glosses, all first paint; nothing read waits on dashboard_detail.js.
CATS = ["valuation", "quality", "growth", "momentum", "risk", "revisions", "size", "investment"]


@pytest.fixture(scope="module")
def html() -> str:
    return gd.generate_html(methodology_html="<p>m</p>", data_timestamp="t", data_version="v")


@pytest.fixture(scope="module")
def cfg() -> dict:
    return yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def payload() -> dict:
    """The payload as the open sheet sees it: first paint merged with ``dashboard_detail.js``.

    The sheet-only fields ship in a second file since 2026-11-08 and `financials` joined them
    the same day (`plan/universe-expansion.md` phase 1). The page merges that file into
    ``D.stock_detail``; a test asking what the sheet shows has to do the same, or
    ``v["financials"]`` is suddenly absent for every stock."""
    if not PAYLOAD.exists():
        pytest.skip("no published payload")
    s = PAYLOAD.read_text(encoding="utf-8")
    data = json.loads(s[s.index("=") + 1:].rstrip().rstrip(";"))
    from tests import examples
    for t, v in data["stock_detail"].items():
        v.update(examples._detail().get(t) or {})
    return data


def _text(fragment: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", fragment))


def _key(html: str) -> str:
    return html[html.index('id="score-key"'):html.index("</details>", html.index('id="score-key"'))]


# ---------------------------------------------------------------------------
# the key's markup
# ---------------------------------------------------------------------------

def test_the_key_sits_above_the_ranking_and_names_every_column(html):
    assert html.index('id="score-key"') < html.index('id="universe-table"')
    key = _text(_key(html))
    assert "Composite" in key and "Value trap" in key and "Growth trap" in key
    for cat, short, name, _ in gd.SCORE_KEY:
        assert name in key and short in key, cat
    assert [c for c, *_ in gd.SCORE_KEY] == CATS
    # the run-specific lines are filled from the payload, never typed in
    assert 'id="sk-median"' in html and 'id="sk-delta"' in html
    assert "k.median_composite" in html and "H.noise.material_threshold" in html


def test_three_ways_in_to_the_key(html):
    """The Trap flags tile, the guide and the search palette all open it."""
    assert "openScoreKey(\\'key-traps\\')" in html          # the tile's link, inside a JS string
    guide = html[html.index('<section class="guide"'):html.index("<!-- Top 5 Stocks -->")]
    assert "openScoreKey()" in guide
    assert "label: 'What the columns mean'" in gd._js_ux()
    assert "a.keys" in gd._js_ux()                          # "trap" finds it in the palette


def test_the_key_reads_the_trap_thresholds_from_config(cfg):
    key = _text(gd.score_key_html(cfg))
    v, g = cfg["value_trap_filters"], cfg["growth_trap_filters"]
    assert f"top {100 - v['valuation_percentile']}% of Valuation scores" in key
    assert f"bottom {v['quality_floor_percentile']}% on at least two of Quality, Momentum and Revisions" in key
    assert f"top {100 - g['growth_ceiling_percentile']}% of Growth scores" in key
    assert f"Quality or Revisions in the bottom {g['quality_floor_percentile']}%" in key
    # and it follows the config when the config moves
    moved = {"value_trap_filters": {**v, "valuation_percentile": 80},
             "growth_trap_filters": {**g, "growth_ceiling_percentile": 75}}
    key2 = _text(gd.score_key_html(moved))
    assert "top 20% of Valuation scores" in key2 and "top 25% of Growth scores" in key2


def test_the_engine_flags_what_the_key_describes(cfg):
    """Value trap: high Valuation AND weak on at least two of three. Growth trap: high Growth AND
    weak Quality or Revisions. Built so each stock tests one clause of the key's sentence."""
    n = 100
    base = {c + "_score": [50.0] * n for c in CATS}
    df = pd.DataFrame(base)
    # stock 0: top Valuation, bottom on Quality and Momentum -> value trap
    # stock 1: top Valuation, bottom on Quality only -> not a value trap
    # stock 2: bottom Valuation, bottom on all three -> not a value trap (it must be priced low)
    df.loc[0, ["valuation_score", "quality_score", "momentum_score"]] = [99, 1, 1]
    df.loc[1, ["valuation_score", "quality_score"]] = [98, 2]
    df.loc[2, ["valuation_score", "quality_score", "momentum_score", "revisions_score"]] = [1, 3, 3, 3]
    # stock 3: top Growth, bottom Revisions -> growth trap; stock 4: low Growth, weak both -> not
    df.loc[3, ["growth_score", "revisions_score"]] = [99, 1]
    df.loc[4, ["growth_score", "quality_score", "revisions_score"]] = [1, 2, 2]
    # spread the rest so the percentile cut-offs are well defined
    for c in ("valuation_score", "growth_score", "quality_score", "momentum_score", "revisions_score"):
        df.loc[5:, c] = [10 + (i * 7) % 80 for i in range(n - 5)]
    df = factor_engine.apply_value_trap_flags(df, cfg)
    df = factor_engine.apply_growth_trap_flags(df, cfg)
    assert df.loc[0, "Value_Trap_Flag"] and not df.loc[1, "Value_Trap_Flag"] and not df.loc[2, "Value_Trap_Flag"]
    assert df.loc[3, "Growth_Trap_Flag"] and not df.loc[4, "Growth_Trap_Flag"]


# ---------------------------------------------------------------------------
# the key's sentences against the published payload
# ---------------------------------------------------------------------------

# One weighted metric per category whose direction the key's line names, and the sign a higher
# category score must carry against it.
DIRECTION = {
    "valuation": ("fcf_yield", +1, "lower price"),
    "quality": ("roic", +1, "more profitable"),
    "growth": ("forward_eps_growth", +1, "faster growth"),
    "momentum": ("return_12_1", +1, "stronger price trend"),
    "risk": ("volatility", -1, "lower volatility"),
    "revisions": ("fy1_revision_3m", +1, "expectations are improving"),
    "size": ("market_cap", -1, "smaller company"),
    "investment": ("asset_growth", -1, "slower growth in total assets"),
}


def test_each_line_of_the_key_says_which_way_its_score_runs(payload):
    lines = {cat: text for cat, _, _, text in gd.SCORE_KEY}
    for cat, (metric, sign, words) in DIRECTION.items():
        assert words in lines[cat], (cat, lines[cat])
        rows = []
        for v in payload["stock_detail"].values():
            x = v["financials"].get("market_cap") if metric == "market_cap" else v["raw"].get(metric)
            rows.append((v["cat_scores"].get(cat), x))
        d = pd.DataFrame(rows, columns=["s", "x"]).dropna()
        rho = d["s"].corr(d["x"], method="spearman")
        assert len(d) > 300 and sign * rho > 0.5, (cat, metric, round(rho, 3), len(d))


def test_the_largest_company_in_each_sector_scores_near_zero_on_size(payload):
    by_sector: dict[str, list] = {}
    for t, v in payload["stock_detail"].items():
        mc, sz = v["financials"].get("market_cap"), v["cat_scores"].get("size")
        if mc and sz is not None:
            by_sector.setdefault(v["sector"], []).append((mc, t, sz))
    assert len(by_sector) >= 10
    for sector, rows in by_sector.items():
        mc, t, sz = max(rows)
        assert sz < 5, (sector, t, sz)


def test_a_flag_changes_neither_the_score_nor_the_rank(payload):
    """Every flagged stock sits exactly where its composite alone puts it.

    2026-12-03: this test refused the 02:00 run and a correct page was discarded. It used to say
    "flagged names keep their places" by requiring that **some flagged stock rank in the top 50**
    - true on most days, and a fact about the day's data rather than about the rule. That morning
    92 stocks carried a flag and the best-ranked of them was 56th (Adobe, 21st and flagged the day
    before, was no longer flagged), so the premise failed while the claim held: rank was still the
    composite order, for flagged and unflagged alike. The claim is now checked for what it says -
    a flagged stock's rank is the rank its composite gives - wherever in the table that is
    (CLAUDE.md, settled row "premise->red")."""
    rows = sorted(payload["table_data"], key=lambda r: r["Rank"])
    comps = [r["Composite"] for r in rows]
    assert all(a >= b for a, b in zip(comps, comps[1:])), "rank is not the composite order"
    flagged = [r for r in rows if r["Value_Trap_Flag"] or r["Growth_Trap_Flag"]]
    if not flagged:
        pytest.skip("MISSING DATA: no stock carries a trap flag in this run, so there is no flagged rank to check")
    for r in flagged:
        above = sum(c > r["Composite"] for c in comps)        # strictly better composites
        level = sum(c >= r["Composite"] for c in comps)       # ... and those tied with it
        assert above + 1 <= r["Rank"] <= level, \
            f"a flagged stock ranks {r['Rank']} where its composite alone puts it {above + 1}-{level}"
    js = gd.generate_html()
    top5 = js[js.index("function renderTop5()"):js.index("function renderTop5()") + 1500]
    assert "Value_Trap_Flag" in top5 and "Growth_Trap_Flag" in top5


def test_the_median_the_key_quotes_is_the_engines(payload):
    k = payload["kpis"]
    comps = sorted(r["Composite"] for r in payload["table_data"])
    assert isinstance(k["median_composite"], (int, float))
    assert abs(k["median_composite"] - pd.Series(comps).median()) < 0.06


def test_the_engine_gives_the_largest_company_in_a_sector_the_lowest_size_score(cfg):
    """Claims-mutation audit, 2026-10-26 (rows 78-79). Every registered check of
    ``dashboard.score_key`` read the committed payload or the page's copy, so turning the Size
    metric round - ``size_log_mcap = log(mc)``, or its direction ``True`` -> ``False`` - passed
    them all and would have published a key saying the opposite of the scores beside it. This
    runs the engine itself: twelve companies in one sector, metrics -> sector percentiles ->
    category scores, and the larger the company the lower its Size score, the largest near 0."""
    import copy
    from tests.test_metrics import _make_rec
    caps = [10e9 * (i + 1) for i in range(12)]
    raw = [_make_rec(Ticker=f"S{i:02d}", marketCap=mc, sector="Industrials") for i, mc in enumerate(caps)]
    df = factor_engine.compute_metrics(raw, pd.Series(dtype=float))
    df["Sector"] = "Industrials"
    df = factor_engine.compute_sector_percentiles(df)
    df = factor_engine.compute_category_scores(df, copy.deepcopy(cfg))
    size = df.set_index("Ticker")["size_score"]
    order = [f"S{i:02d}" for i in range(12)]          # smallest to largest
    assert list(size.loc[order]) == sorted(size, reverse=True), "Size does not fall as size rises"
    assert size.loc["S11"] < 5, f"the largest company scores {size.loc['S11']:.1f} on Size"


def test_the_median_composite_the_key_quotes_is_the_median_not_the_mean():
    """Claims-mutation audit, 2026-10-26 (row 80). The key's "the median this run is" reads
    ``kpis.median_composite``; the registered check compared that with the committed payload's
    own table, so ``.median()`` -> ``.mean()`` in the generator passed it. Four composites whose
    median (25) and mean (40) differ, through ``prepare_dashboard_data`` itself."""
    df = pd.DataFrame({"Ticker": ["A", "B", "C", "D"], "Company": ["A", "B", "C", "D"],
                       "Sector": ["Energy"] * 4, "Composite": [10.0, 20.0, 30.0, 100.0],
                       "Rank": [4, 3, 2, 1], "Value_Trap_Flag": [False] * 4,
                       "Growth_Trap_Flag": [False] * 4, "_current_price": [10.0] * 4})
    for cat in ("valuation", "quality", "growth", "momentum", "risk", "revisions", "size", "investment"):
        df[cat + "_score"] = 50.0
    out = json.loads(gd.prepare_dashboard_data({
        "df": df, "meta": {"run_date": "2026-10-26", "start_time": "2026-10-26T02:00:00"},
        "weights": {}, "sens_df": None, "corr_df": None, "cfg": {},
    }))
    assert out["kpis"]["median_composite"] == 25.0


def test_the_claims_are_registered():
    ids = {c.id for c in claims.CLAIMS}
    assert {"dashboard.score_key", "dashboard.trap_flag_key"} <= ids


# ---------------------------------------------------------------------------
# the copy
# ---------------------------------------------------------------------------

def _new_copy(html: str) -> dict[str, str]:
    js_table, js_ux, js_ctx = gd._js_table(), gd._js_ux(), gd._js_context()
    note = re.search(r"msr-note\">([^']+)</p>", html).group(1)
    # every sentence the not-in-run message can say (2026-11-06: a rename and a last rank joined it)
    body = js_table[js_table.index("function notInRunText"):]
    body = body[:body.index("\n    }\n")]
    gone = " ".join(re.findall(r"'([^']*(?:ranking covers|now trades as|last ranked|SEC registrant)[^']*)'", body))
    assert "The ranking covers" in gone and "now trades as" in gone and "last ranked" in gone, gone
    market = re.search(r"The macro backdrop for this run[^<]+", js_ctx).group(0)
    guide = html[html.index('<section class="guide"'):html.index("<!-- Top 5 Stocks -->")]
    return {"key": _text(_key(html)), "sheet note": _text(note), "not in run": gone,
            "market": market, "guide": _text(guide)}


def test_the_new_copy_carries_no_advice_language(html):
    for name, text in _new_copy(html).items():
        assert stock_summary.advice_terms_in(text) == [], (name, stock_summary.advice_terms_in(text))


def test_the_new_copy_is_plain_declarative(html):
    for name, text in _new_copy(html).items():
        assert "—" not in text and "&mdash;" not in text, name
        assert not re.search(r"\w, not (a|an|the)?\s?\w+", text), (name, text)


def test_the_tested_page_says_how_to_read_its_numbers():
    """research.html opens on a rank correlation of -0.003 with t-statistics and basis points
    below it; a first-year reader needs the scale. The page is generated, and
    tests/test_research_page.py holds the committed file to the generator."""
    page = (ROOT / "research.html").read_text(encoding="utf-8")
    terms = page[page.index('class="fine terms"'):]
    terms = _text(terms[:terms.index("</p>")])
    for phrase in ("A rank correlation runs from", "A t-statistic is", "A basis point is"):
        assert phrase in terms, phrase
    assert page.index('class="fine terms"') < page.index("How it was tested")
    assert stock_summary.advice_terms_in(terms) == []


def test_the_methodology_overview_names_no_developer_identifier():
    """The Overview is the first thing Methodology shows a student; until 2026-10-19 its second
    paragraph named the metric registry by its Python name (`METRIC_COLS`). Read from the
    generator, which the data loop publishes, never from the committed file (rule 10)."""
    import run_screener
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    doc = run_screener.build_screener_overview(cfg)
    overview = doc[doc.index("## Overview"):doc.index("\n## ", doc.index("## Overview") + 5)]
    assert "`" not in overview and "METRIC_COLS" not in overview
    assert "In all the screener computes" in overview


def test_the_run_note_sits_beside_the_rule_it_reads():
    js = gd.generate_html()
    fn = js[js.index("function methodologyRunNote()"):js.index("function goToMethod(")]
    assert "/^Momentum regime rule/" in fn and "rule.after(p)" in fn
    import run_screener
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    assert "\n**Momentum regime rule" in run_screener.build_screener_overview(cfg)


def _glosses() -> dict[str, str]:
    """The plain-English glosses added to the options, insider and market panels, as published."""
    js = gd._js_context()
    opt = re.findall(r"og\.push\('([^']+)'\)", js)
    plan = re.search(r'ctx-gloss">(A <b>Rule 10b5-1 plan</b>[^<]+(?:<[^>]+>[^<]*)*?)</p>', js).group(1)
    sahm = re.search(r"MK_GLOSS = \{jobs: '([^']+)'\}", js).group(1)
    return {"implied volatility": _text(opt[0]), "put skew": _text(opt[1]), "10b5-1": _text(plan),
            "sahm": _text(sahm)}


def test_the_context_terms_are_glossed_on_first_use():
    g = _glosses()
    assert "Implied volatility is the size of the yearly price swings that option prices assume" in g["implied volatility"]
    assert "realised is the swing the stock actually had over the past year" in g["implied volatility"]
    # the measure the page computes (context_signals: the OTM put nearest 95% of the price minus
    # the ATM call), said in words; and a reading of the sign that holds when it is negative
    assert "put that pays out only after a fall of roughly 5% or more, minus that of a call at today" in g["put skew"]
    assert "A higher figure means protection against a drop costs more." in g["put skew"]
    import context_signals
    assert context_signals.XZZ_PUT_TARGET == 0.95
    assert "schedule of trades an insider sets up in advance" in g["10b5-1"]
    # the Sahm gloss is market_context.sahm_indicator's arithmetic: the 3-month average minus its
    # lowest 3-month average over the prior 12 months, against the rule's 0.50pp
    assert "averaged over three months, has risen above its lowest three-month average of the past year" in g["sahm"]
    import market_context
    u = pd.Series([4.0] * 13 + [4.3, 4.6, 4.9])
    avg3 = u.rolling(3).mean()
    assert market_context.sahm_indicator(u) == round(avg3.iloc[-1] - avg3.iloc[-13:-1].min(), 2)
    assert "0.50 percentage points" in g["sahm"]


def test_the_glosses_carry_no_advice_and_read_plainly():
    for name, text in _glosses().items():
        assert stock_summary.advice_terms_in(text) == [], (name, stock_summary.advice_terms_in(text))
        assert "—" not in text and "&mdash;" not in text, name
        assert not re.search(r"\w, not (a|an|the)?\s?\w+", text), (name, text)


def test_the_score_cards_spell_out_points_of_the_most_possible():
    js = gd.generate_html()
    assert "' pts (' " not in js and " wt';" not in js
    assert "fmt(contrib,'score') + ' of ' + fmtWeight(weight).replace('%', '') + ' points'" in js


def test_the_market_backdrop_glosses_pp_and_fred():
    js = gd._js_context()
    assert "A pp is a percentage point" in js
    assert "St. Louis Fed" in js


# ---------------------------------------------------------------------------
# in a browser, on a phone
# ---------------------------------------------------------------------------

sync_api = None
try:  # pragma: no cover - environment dependent
    from playwright import sync_api  # type: ignore
except Exception:  # noqa: BLE001
    pass

needs_browser = pytest.mark.skipif(sync_api is None or not PAGE.exists() or not PAYLOAD.exists(),
                                   reason="playwright or the generated dashboard is not present")


@pytest.fixture(scope="module")
def browser():
    with sync_api.sync_playwright() as p:
        try:
            b = p.chromium.launch()
        except Exception as exc:  # noqa: BLE001
            pytest.skip(f"no usable chromium: {exc}")
        yield b
        b.close()


def _open(browser, phone=True, hash_=""):
    if phone:
        ctx = browser.new_context(viewport={"width": 375, "height": 812}, is_mobile=True, has_touch=True)
    else:
        ctx = browser.new_context(viewport={"width": 1440, "height": 900})
    page = ctx.new_page()
    errors: list[str] = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(PAGE.as_uri() + hash_, wait_until="load", timeout=60000)
    page.wait_for_function("document.querySelectorAll('#universe-tbody tr[data-t]').length > 0", timeout=30000)
    return ctx, page, errors


def _wait_for_text(page, selector, text, timeout=15000):
    """Wait until ``selector`` shows ``text``; on timeout fall through so the assertion that
    follows reports what was actually on the page."""
    try:
        page.wait_for_function("([s, t]) => { const el = document.querySelector(s); return !!el && el.innerText.includes(t); }",
                               arg=[selector, text], timeout=timeout)
    except Exception:  # noqa: BLE001 - the assertion below reports what was seen
        pass


def _no_sideways_scroll(page):
    return page.evaluate("document.documentElement.scrollWidth <= innerWidth")


@needs_browser
def test_a_phone_reader_reaches_the_flag_definitions_from_the_tile(browser):
    ctx, page, errors = _open(browser)
    try:
        page.tap("#kpi-row a.kpi-more")
        page.wait_for_function("document.getElementById('score-key').open")
        # Read the position where the smooth scroll *ends*, not at a fixed moment during it
        # (2026-11-06): a fixed 700 ms read a scroll still in flight once the leader cards grew a
        # line of words and the phone's scroll got ~400px longer - it landed at y=352 every time by
        # 1.2 s, and the test failed about one run in three. The same premise as settled row
        # paint->red: a test may not assume the page has stopped moving. Ten unchanged frames.
        page.evaluate("""() => new Promise(res => { let last = NaN, same = 0;
            const tick = () => { const y = scrollY; same = (y === last) ? same + 1 : 0; last = y;
                                 if (same >= 10) res(y); else requestAnimationFrame(tick); };
            requestAnimationFrame(tick); })""")
        box = page.locator("#key-traps").bounding_box()
        assert box and 0 <= box["y"] < 812, box
        delta = page.inner_text("#sk-delta")
        h = page.evaluate("({n: H.noise.material_threshold, d: H.compare[rankDeltaKey()].date})")
        assert f"Moves under {h['n']} places" in delta
        assert "50." in page.inner_text("#sk-median") or "median this run" in page.inner_text("#sk-median")
        assert _no_sideways_scroll(page)
        assert errors == []
    finally:
        ctx.close()


@needs_browser
@pytest.mark.skipif(not gd.HOLDINGS_ON_PAGE, reason="My Holdings is off the page (owner, 2027-01-01): \"you can get rid of the my holdings section\"")
def test_a_ticker_this_run_did_not_score_is_named(browser):
    ctx, page, errors = _open(browser)
    try:
        page.evaluate("openPalette()")
        page.keyboard.type("WBA")
        assert "WBA is not in this ranking." in page.inner_text("#pal-list")
        page.keyboard.press("Escape")
        page.fill("#filter-search", "WBA")
        page.wait_for_selector(".vt-empty")
        assert "WBA is not in this ranking." in page.inner_text(".vt-empty")
        # a name fragment that matches nothing keeps the ordinary message. The search box applies
        # its filter on a 150 ms debounce, so wait for the table to have re-filtered on this text
        # rather than a fixed 200 ms, which a loaded machine overran: the debounce had not fired
        # and the box still showed the WBA message (2026-10-27, research/2026-10-27-flaky-tests.md)
        page.fill("#filter-search", "zzzz corp")
        _wait_for_text(page, ".vt-empty", "No stocks match these filters.")
        assert "No stocks match these filters." in page.inner_text(".vt-empty")
        # a scored ticker hidden by another filter is not called missing
        page.fill("#filter-search", "AAPL")
        phone_taps.open_filters(page)  # the sector filter sits behind Filters on a phone (2026-11-22)
        page.select_option("#filter-sector", "Energy")
        page.wait_for_timeout(200)
        assert "No stocks match these filters." in page.inner_text(".vt-empty")
        # and the My holdings add box, where a student first types what they own
        page.evaluate("goToSection('sec-holdings')")
        page.wait_for_timeout(400)
        page.fill("#holdings-search-input", "WBA")
        page.wait_for_selector("#holdings-search-results .peer-search-empty", state="visible")
        assert "WBA is not in this ranking." in page.inner_text("#holdings-search-results")
        assert errors == []
    finally:
        ctx.close()


@needs_browser
def test_flag_chips_say_trap_where_the_header_is_hidden(browser):
    """Drawn with CSS on a phone only, so the row's text (and test_dashboard_browser's check that
    flags are the words Value / Growth) is unchanged."""
    shown = ("(() => { const f = document.querySelector('#universe-tbody .flag');"
             " const a = getComputedStyle(f, '::after').content;"
             " return f.textContent + (a === 'none' ? '' : a.replace(/\"/g, '')); })()")
    for phone in (True, False):
        ctx, page, _ = _open(browser, phone=phone)
        try:
            phone_taps.open_filters(page)  # behind Filters on a phone; does nothing on a wide screen
            page.select_option("#filter-vt", "vt")
            page.wait_for_timeout(200)
            chip = page.evaluate(shown)
            assert chip == ("Value trap" if phone else "Value"), chip
        finally:
            ctx.close()


@needs_browser
def test_the_sheet_says_which_way_the_scores_run(browser):
    ctx, page, errors = _open(browser, hash_="#stock=JPM")
    try:
        page.wait_for_selector("#stock-modal .msr-note", state="visible")
        note = page.inner_text("#stock-modal .msr-note")
        assert "a high Size score a smaller company" in note and "a high Risk score means a calmer price" in note
        assert _no_sideways_scroll(page)
        assert errors == []
    finally:
        ctx.close()


@needs_browser
def test_two_stocks_side_by_side_fit_a_phone(browser):
    ctx, page, errors = _open(browser)
    try:
        page.evaluate("l => { try { localStorage.setItem('screener_ux_compare', JSON.stringify(l)) } catch (e) {} }", [EX, "JPM"])
        page.reload(wait_until="load")
        page.wait_for_function("document.querySelectorAll('#universe-tbody tr[data-t]').length > 0", timeout=30000)
        page.evaluate("openCompare()")
        page.wait_for_selector(".cmp-scroll", state="visible")
        fits = page.evaluate("(() => { const s = document.querySelector('.cmp-scroll'); return s.scrollWidth <= s.clientWidth + 1; })()")
        assert fits
        assert errors == []
    finally:
        ctx.close()


@needs_browser
def test_a_phone_reader_deep_in_the_ranking_has_a_way_back(browser):
    """Below 760px the header scrolls away and below 400px it has no Methodology button. A Menu
    button appears once the header is gone and reaches the top, search, Methodology, the key and
    every section the header reaches."""
    ctx, page, errors = _open(browser)
    try:
        assert page.evaluate("document.getElementById('m-nav-btn').hidden")          # not at the top
        page.evaluate("document.getElementById('sec-universe').scrollIntoView(); window.scrollBy(0, 20000)")
        page.wait_for_function("!document.getElementById('m-nav-btn').hidden", timeout=5000)
        page.tap("#m-nav-btn")
        page.wait_for_selector("#m-nav", state="visible")
        items = page.locator("#m-nav button").all_inner_texts()
        header = page.evaluate("[...document.querySelectorAll('.header-nav a')].filter(a => a.style.display !== 'none').map(a => a.textContent)")
        assert items[:4] == ["Back to top", "Search stocks", "Methodology", "What the columns mean"], items
        assert set(header) <= set(items[4:]), (header, items)
        box = page.locator("#m-nav").bounding_box()
        assert box["x"] >= 0 and box["x"] + box["width"] <= 375 and box["y"] >= 0, box
        for b in page.locator("#m-nav button").all():
            assert b.bounding_box()["height"] >= 40
        assert _no_sideways_scroll(page)
        page.locator("#m-nav button", has_text="Methodology").tap()
        page.wait_for_function("document.getElementById('methodology-modal').style.display === 'flex'")
        assert page.evaluate("document.getElementById('m-nav').hidden")
        page.evaluate("closeMethodology()")
        page.tap("#m-nav-btn")
        page.locator("#m-nav button", has_text="Back to top").tap()
        page.wait_for_function("scrollY < 50", timeout=5000)
        page.wait_for_function("document.getElementById('m-nav-btn').hidden", timeout=5000)
        assert errors == []
    finally:
        ctx.close()


@needs_browser
def test_the_phone_menu_stays_out_of_the_sheet_and_the_tray(browser):
    ctx, page, errors = _open(browser)
    try:
        page.evaluate("l => { try { localStorage.setItem('screener_ux_compare', JSON.stringify(l)) } catch (e) {} }", [EX, "JPM"])
        page.reload(wait_until="load")
        page.wait_for_function("document.querySelectorAll('#universe-tbody tr[data-t]').length > 0", timeout=30000)
        page.evaluate("window.scrollTo(0, 20000)")
        page.wait_for_function("!document.getElementById('m-nav-btn').hidden", timeout=5000)
        fab, tray = page.locator("#m-nav-btn").bounding_box(), page.locator("#cmp-tray").bounding_box()
        assert fab["y"] + fab["height"] <= tray["y"], (fab, tray)                    # above the tray
        page.evaluate("openStockDetail('JPM')")
        page.wait_for_selector("#stock-modal .msr-note", state="visible")
        x, y = fab["x"] + fab["width"] / 2, fab["y"] + fab["height"] / 2
        assert page.evaluate(f"document.elementFromPoint({x}, {y}).id") != "m-nav-btn"  # the sheet covers it
        assert errors == []
    finally:
        ctx.close()


@needs_browser
def test_no_phone_menu_at_desktop_width(browser):
    ctx, page, errors = _open(browser, phone=False)
    try:
        page.evaluate("window.scrollTo(0, 20000)")
        page.wait_for_timeout(300)
        assert not page.locator("#m-nav-btn").is_visible()
        assert errors == []
    finally:
        ctx.close()


@needs_browser
def test_the_score_cards_read_as_points_of_the_most_possible(browser):
    for phone in (True, False):
        ctx, page, errors = _open(browser, phone=phone, hash_="#stock=JPM")
        try:
            page.wait_for_selector("#stock-modal .msr-note", state="visible")
            got = page.evaluate("[...document.querySelectorAll('#stock-modal .modal-score-card:not(.composite) .modal-score-sub')].map(e => [e.textContent, e.scrollWidth <= e.clientWidth + 1])")
            want = page.evaluate("(() => { const s = D.stock_detail.JPM, ew = effWeights(s); return ['valuation','quality','growth','momentum','risk','revisions','size','investment'].map(c => s.cat_scores[c] == null ? unscoredWhy(c, s).short : fmt(s.contrib[c], 'score') + ' of ' + fmtWeight(ew[c]).replace('%', '') + ' points'); })()")
            # an unscored tile says why (round three, 2026-10-27: it said "Not scored: no data")
            assert [t for t, _ in got] == want
            assert all(re.fullmatch(r"\d+(\.\d)? of \d+(\.\d)? points", t) for t, _ in got), got
            assert all(fits for _, fits in got), got
            assert errors == []
        finally:
            ctx.close()


@needs_browser
def test_methodology_opens_on_the_overview_and_the_run_note_follows_its_rule(browser):
    ctx, page, errors = _open(browser)
    try:
        page.evaluate("openMethodology()")
        page.wait_for_selector("#methodology-modal .method-run-note", state="attached")
        before = page.evaluate("document.querySelector('.method-run-note').previousElementSibling.textContent.trim()")
        assert before.startswith("Momentum regime rule"), before[:80]
        first_h2 = page.evaluate("document.querySelector('#methodology-modal .methodology-body h2').textContent")
        assert first_h2 == "Overview"
        assert page.evaluate("document.querySelector('#methodology-modal .methodology-body h2').compareDocumentPosition(document.querySelector('.method-run-note')) & Node.DOCUMENT_POSITION_FOLLOWING")
        assert _no_sideways_scroll(page)
        assert errors == []
    finally:
        ctx.close()


@needs_browser
def test_the_glosses_render_on_a_phone(browser):
    ctx, page, errors = _open(browser)
    try:
        page.wait_for_function("!!window.SCREENER_CONTEXT", timeout=30000)
        # a stock whose options and insider panels carry the terms (an options reading shows its
        # volatility and skew only with the price they were measured from - 2026-11-03 night)
        t = page.evaluate("Object.keys(D.stock_detail).find(k => { const c = (window.SCREENER_CONTEXT.ctx || {})[k] || {}; return (c.os === 'ok') && c.osp !== undefined && c.oi !== undefined && c.osk !== undefined && c.ins && c.ins.src === 'sec' && (c.ins.recent || []).some(r => r.plan); })")
        if not t:
            # None today (a payload built before the anchoring rule, or a quiet day): give a stock
            # with a planned insider sale an anchored reading by hand, so the glosses still render.
            t = page.evaluate("""() => { const t = Object.keys(D.stock_detail).find(k => { const c = D.stock_detail[k].ctx || {};
                    return c.ins && c.ins.src === 'sec' && (c.ins.recent || []).some(r => r.plan); });
                if (!t) return null;
                Object.assign(D.stock_detail[t].ctx, { os: 'ok', osp: 100, oi: 0.3, osk: 0.04, oskp: 0.33, oskc: 0.29,
                                                       oskps: 95, oskcs: 100, ox: '2026-12-18', od: 30 });
                return t; }""")
        if not t:
            pytest.skip("no stock this run carries a planned insider sale")
        page.evaluate(f"openStockDetail('{t}')")
        page.wait_for_selector("#stock-modal .ctx-gloss", state="attached", timeout=15000)
        text = " ".join(page.locator("#stock-modal .ctx-gloss").all_inner_texts())
        assert "Implied volatility is" in text and "Put skew is" in text and "Rule 10b5-1 plan is" in text
        page.evaluate("closeModal(); goToSection('sec-market')")
        page.wait_for_selector(".mk-gloss", state="attached", timeout=15000)
        # since 2026-12-09 the gloss sits with the research it explains, behind the reading's
        # "What the research says"; tap that heading and it has to be on screen, not just in the DOM
        page.evaluate("document.querySelector('.mk-gloss').closest('details').querySelector('summary').click()")
        page.wait_for_function("document.querySelector('.mk-gloss').getClientRects().length > 0", timeout=5000)
        assert "averaged over three months" in page.inner_text(".mk-gloss")
        assert _no_sideways_scroll(page)
        assert errors == []
    finally:
        ctx.close()
