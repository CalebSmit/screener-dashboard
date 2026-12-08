"""The public research page (``research.html``, 2026-10-15): what the research engine found.

Pinned: the committed page is exactly what ``research_page.build`` makes from the committed ledger
(it is generated - rule 10 - and a hand-edit or a stale page fails here); its headline numbers are
the engine's published summary; it gives no advice; its links resolve; nothing in production imports
the generator; and the dashboard sends readers to it and to the Factor Lab from the hero, the
footer, the search palette and the track record.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import research_page as rp  # noqa: E402
import v2_experiments as X  # noqa: E402
from stock_summary import advice_terms_in  # noqa: E402


def _latest() -> dict:
    latest = {}
    for line in X.LEDGER.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            latest[r["id"]] = r
    return latest


def _rebuilt() -> str:
    reg, latest = X.load_registry(), _latest()
    return rp.build(reg, latest, X.summary_for_page(reg, latest), X.detectable, X.load_evaluations())


def test_the_committed_page_is_what_the_generator_makes_from_the_ledger():
    assert rp.PAGE.read_text(encoding="utf-8") == _rebuilt(), \
        "research.html is stale or hand-edited: run `python v2_experiments.py report` and commit it"


def test_its_headline_numbers_are_the_engine_s_summary():
    page = rp.PAGE.read_text(encoding="utf-8")
    s = json.loads(X.SUMMARY.read_text(encoding="utf-8"))
    assert f">{rp.num(s['baseline_ic']['presample'])}</span> over 2012&ndash;2019" in page
    assert f">{rp.num(s['baseline_ic']['all'])}</span> over 2020&ndash;2026" in page
    assert f"of the {s['alternatives']} alternative weightings cleared the bar" in page
    assert page.count('class="dot-row"') == s["alternatives"]


def test_signs_and_zero_are_printed_honestly():
    assert rp.num(0.00003) == "0.000" and rp.num(-0.0028) == "&minus;0.003" and rp.num(0.028) == "+0.028"
    # 2026-10-29: this line read `== round(((3.0 + 0.84) * 0.12 / 0.05) ** 2)`, which is the
    # function's own expression copied - it passes whatever that expression becomes
    # (plan/claims-mutation-audit.md, row 59). The figure is a literal now: (3.84 x 0.12 / 0.05)^2
    # = 84.93 -> 85, against 36 with the power term dropped and 23 at the 5% level.
    assert rp.months_needed(0.05, 0.12, 3.0) == 85
    assert rp.months_needed(0.05, 0.12, 1.96) == 45


def test_the_page_gives_no_advice_and_says_so():
    page = rp.PAGE.read_text(encoding="utf-8")
    text = re.sub(r"<style.*?</style>", " ", page, flags=re.S)
    text = re.sub(r"<[^>]+>", " ", text)
    assert advice_terms_in(text) == []
    assert "It is not investment advice" in text
    assert "has not been shown to predict returns" in text


def test_its_links_resolve():
    page = rp.PAGE.read_text(encoding="utf-8")
    for href in re.findall(r'href="([^"#:]+\.html)"', page):
        assert (ROOT / href).exists(), href
    assert 'href="index.html"' in page and 'href="lab.html"' in page


def test_no_production_module_imports_the_generator():
    pat = re.compile(r"^\s*(import research_page|from research_page)\b", re.M)
    for p in ROOT.glob("*.py"):
        if p.name in ("research_page.py", "v2_experiments.py", "conftest.py"):
            continue
        assert not pat.search(p.read_text(encoding="utf-8", errors="replace")), p.name


def test_the_dashboard_sends_readers_to_the_evidence_and_the_lab():
    import generate_dashboard as g
    html = g.generate_html(methodology_html="", data_timestamp="2026-10-15 02:00 UTC", data_version="x")
    hero = html[html.index('class="hero-actions"'):]
    hero = hero[:hero.index("</div>")]
    assert 'href="research.html"' in hero and 'href="lab.html"' in hero
    footer = html[html.index('class="footer-links"'):]
    assert 'href="research.html"' in footer[:footer.index("</nav>")]
    assert "window.location.href = 'research.html'" in html                      # the search palette
    assert 'the ranking tested on 2012&ndash;2026 history</a>' in html           # the track record


# --------------------------------------------------------------------------- the 2026-10-16 audit
import copy  # noqa: E402

import pytest  # noqa: E402
import math  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def _page_text(page: str) -> str:
    text = re.sub(r"<style.*?</style>", " ", page, flags=re.S)
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", text))


def test_the_size_sentence_claims_no_more_than_the_coverage_data_can_show():
    """Item 1: coverage rises with the calendar almost exactly, so the across-era relation cannot tell
    survivorship from time. Recomputed here from the ledger and the committed coverage file, the page
    must print the within-era correlations and call survivorship a hypothesis it cannot separate."""
    page = rp.PAGE.read_text(encoding="utf-8")
    assert "disappears where coverage is fullest" not in page
    assert "follows a gap in the data rather than the market" not in page
    latest = _latest()
    cov = pd.Series({m: v["coverage"] for m, v in json.loads(rp.COVERAGE.read_text(encoding="utf-8"))["months"].items()})
    df = pd.DataFrame({"s": pd.Series(latest["only-size"]["ic_by_month"]),
                       "b": pd.Series(latest["baseline"]["ic_by_month"]), "c": cov}).dropna().sort_index()
    assert len(df) == 176
    r_time = np.corrcoef(df["c"], np.arange(len(df)))[0, 1]
    assert r_time > 0.99                                    # coverage is, for practical purposes, the calendar
    pre = df[df.index <= "2019-12-31"]
    r_s, r_b = pre["s"].corr(pre["c"]), pre["b"].corr(pre["c"])
    r_d = (pre["s"] - pre["b"]).corr(pre["c"])
    t_d = r_d * np.sqrt((len(pre) - 2) / (1 - r_d ** 2))
    assert f">{rp.num(r_s)}</span> and <span class=\"num\">{rp.num(r_b)}</span>" in page
    assert f">{r_time:.3f}</span>" in page
    text = _page_text(page)
    assert "Survivorship could explain it" in text and "cannot separate that explanation from the passage of time" in text
    if abs(t_d) < 2:
        assert "about as much as the current weighting's did" in text


def test_every_outcome_known_screen_is_marked_and_the_pre_registration_sentence_is_qualified():
    """Item 2: the seven screens whose 2020-2026 outcome was committed before registration carry a
    dagger wherever they are named, and step 1 says only their 2012-2019 test is blind."""
    page = rp.PAGE.read_text(encoding="utf-8")
    flagged = [e for e in X.load_registry() if e.get("outcome_known_at_registration")]
    assert len(flagged) == 7
    for e in flagged:
        assert page.count(rp.display_label(e)) >= 2, e["id"]          # the chart and the table
        assert rp.display_label(e).endswith(rp.KNOWN_MARK)
    step1 = page[page.index("before</em> it was run."):]
    step1 = step1[:step1.index("</li>")]
    assert "seven of them" in step1 and "only the 2012&ndash;2019 test is blind" in step1


def test_the_page_says_the_pairing_is_on_the_shared_stocks_and_states_the_universe_difference():
    """Method version 2 (2026-10-17, plan/research-engine.md 8a) reversed what this guards.

    Until then the pairing really was by month only, and this test rightly forbade "on the same
    stocks" and required the page to say so. Now both sides are recomputed on each month's
    intersection, so the page must say *that*, must still state how many stocks each side could
    rank (the universe difference has not gone away - it is what makes the intersection smaller),
    and must state the overlap the comparison was actually measured over, read from the ledger.
    """
    page = rp.PAGE.read_text(encoding="utf-8")
    per = json.loads(rp.PER_CONFIG.read_text(encoding="utf-8"))["configs"]
    assert "paired by month and measured on the stocks the two rankings share" in page
    assert "The pairing is by month:" not in page and "judged on fewer stocks" not in page
    assert f'ranked <span class="num">{per["baseline"]["sample"]["mean_stocks"]:.0f}</span> stocks a month' in page
    assert "pairing on the overlap" in page or "in the overlap" in page


def test_every_headline_figure_carries_its_interval_from_the_ledger():
    """Item 4: each era's IC with its 95% interval from the ledger's own standard error (Student's t),
    and the pooled 176-month estimate with its interval and what it could detect."""
    page = rp.PAGE.read_text(encoding="utf-8")
    base = _latest()["baseline"]
    for era, lab in (("presample", "2012&ndash;2019"), ("all", "2020&ndash;2026")):
        st = base["summary"][era]["ic"]
        q = X.t_critical(0.05, st["n"] - 1)
        lo, hi = round(st["mean"] - q * st["se"], 4), round(st["mean"] + q * st["se"], 4)
        assert (f'>{rp.num(st["mean"])}</span> over {lab} (95% interval '
                f'<span class="num">{rp.num(lo)} to {rp.num(hi)}</span>)') in page
    series = pd.Series(base["ic_by_month"])
    m, se = round(series.mean(), 5), round(series.std(ddof=1) / np.sqrt(len(series)), 5)
    q = X.t_critical(0.05, len(series) - 1)
    assert f'Pooled over all <span class="num">{len(series)}</span> months it was <span class="num">{rp.num(m)}</span>' in page
    assert f'<span class="num">{rp.num(round(m - q * se, 4))} to {rp.num(round(m + q * se, 4))}</span>' in page
    assert f'<span class="num">{X.detectable(se, 1, len(series)):.3f}</span> at a t-statistic of 3' in page
    # The formatter, which is the half of this the loop above cannot cover: a true minus sign, a
    # leading + on a positive, three decimals. NOT a literal interval - both lines here used to
    # pin the 2026-10-20 audit's own figures ("&minus;0.023 to +0.017" and "&minus;0.027 to
    # +0.027"), and on 2026-10-24 a legitimate data fix moved the record those intervals are
    # computed from, so both went red while the page was perfectly correct. The derived loop above
    # is the stricter check anyway: it reads the ledger and fails if the page disagrees with it at
    # *any* data version, where a literal can only say whether the data is the data it was written
    # against. A tripwire that fires when nothing is wrong is one that gets ignored (the same
    # lesson as the 2026-10-18 dirty-marker bug, plan/research-engine.md).
    assert rp.num(-0.0229) == "&minus;0.023"
    assert rp.num(0.0173) == "+0.017"
    assert rp.num(0.0) == "0.000"


def test_the_band_and_the_pass_bar_are_named_separately_and_a_t_of_3_5_is_never_called_indistinguishable():
    """Item 4: the band is the 80%-power detectable difference; the pass bar is drawn on its own,
    and a row beyond the bar is described as beyond it."""
    page = rp.PAGE.read_text(encoding="utf-8")
    assert "cannot be told apart from zero" not in page
    assert "smallest difference the test could reliably detect" in page and "pass bar" in page
    assert page.count('class="tick"') == 2 * page.count('class="dot-row"')
    reg, latest = X.load_registry(), copy.deepcopy(_latest())
    target = "drop-growth"
    latest[target]["summary"]["presample"]["ic_vs_baseline"].update({"mean": 0.035, "se": 0.01, "t": 3.5, "n": 96})
    built = rp.build(reg, latest, X.summary_for_page(reg, latest), X.detectable, X.load_evaluations())
    aria = re.search(r'aria-label="Without Growth: [^"]*"', built).group(0)
    assert "beyond the pass bar" in aria and "inside" not in aria
    assert "cannot be told apart" not in built


def test_the_trading_rule_sentence_follows_each_period_s_sign_and_t():
    """Item 5: the comparison is the average scored stock (survivors), labelled as such, with
    intervals; the sentence is generated, so it cannot say "in every period" for a gap that is
    distinguishable in one period only."""
    page = rp.PAGE.read_text(encoding="utf-8")
    assert "Against the equal-weighted S&amp;P&nbsp;500" not in page and "in every period" not in page
    assert "Against the average scored stock" in page and "members still listed today" in page
    b = _latest()["bot-rule-v1.1"]["summary"]
    for k, lab in (("presample", "2012&ndash;2019"), ("discovery", "2020 &ndash; mid-2023"), ("holdout", "mid-2023 &ndash; 2026")):
        st = b[k]["excess"]
        word = "below" if st["mean"] < 0 else "above"
        verdict = "larger than chance readily produces" if X.p_value(st) < 0.05 else "within the noise"
        assert re.search(rf"In {re.escape(lab)} it returned <span class=\"num\">[0-9.]+%</span> a month {word} "
                         rf"that average \(t&nbsp;{re.escape(rp.num(st['t'], 2))}\), a gap {verdict}\.", page), k
    flipped = copy.deepcopy(b)
    flipped["discovery"]["excess"].update({"t": -0.5, "mean": -0.001})
    assert "2020 &ndash; mid-2023 it returned" in rp.bot_sentence(flipped, [("discovery", "2020 &ndash; mid-2023")], X.p_value)
    assert "within the noise" in rp.bot_sentence(flipped, [("discovery", "2020 &ndash; mid-2023")], X.p_value)


def test_the_trading_rules_monthly_figure_is_the_ledgers_own_number():
    """Closes `bot-monthly-excess-figure` (claims-mutation audit, opened 2026-10-29).

    The test above matches the percentage as ``[0-9.]+%``, so the sign, the words and the
    t-statistic were pinned and the published figure itself was a wildcard: it could print any
    number at all, in any of the three periods, and nothing on this page or anywhere in the suite
    would have failed. Here each period's figure is derived from the ledger row independently -
    ``abs(mean) x 100`` to two decimals, the magnitude, with the direction carried by the word -
    and the whole span, markup included, must appear.

    It reads the *generated* page, not the committed one (the 2026-10-29 structural fix): a
    check against the committed file is green until someone regenerates, which is a drift
    tripwire wearing a value check's name.
    """
    page = _rebuilt()
    b = _latest()["bot-rule-v1.1"]["summary"]
    seen = 0
    for k, lab in (("presample", "2012&ndash;2019"), ("discovery", "2020 &ndash; mid-2023"),
                   ("holdout", "mid-2023 &ndash; 2026")):
        mean = b[k]["excess"]["mean"]
        want = f'In {lab} it returned <span class="num">{abs(mean) * 100:.2f}%</span> a month'
        assert want in page, f"{k}: expected {want!r}"
        # The magnitude is printed and the direction is the word, so a sign flip must not be
        # able to leave the figure looking right.
        assert f'>{abs(mean) * 100:.2f}%</span> a month {"below" if mean < 0 else "above"}' in page
        seen += 1
    assert seen == 3, "all three periods must be stated"


def test_the_survivorship_coverage_percentages_are_the_two_years_means():
    """Closes `bot-coverage-by-year` (opened 2026-10-29). The sentence under the trading-rule
    table is this page's caveat about survivorship - the two percentages are the point of it, and
    `test_the_trading_rule_sentence...` pinned only the words 'members still listed today'.

    The generated page, for the same reason as the test above."""
    import pytest
    page = _rebuilt()
    if not rp.COVERAGE.exists():
        pytest.skip(f"MISSING DATA: {rp.COVERAGE.name}")
    mc = (json.loads(rp.COVERAGE.read_text(encoding="utf-8")) or {}).get("months") or {}
    if not mc:
        pytest.skip("MISSING DATA: the coverage-by-month measurement has no months")
    ys = sorted({m[:4] for m in mc})
    first, last = (float(np.mean([v["coverage"] for m, v in mc.items() if m.startswith(y)])) * 100
                   for y in (ys[0], ys[-1]))
    assert (f'Those are the members still listed today: <span class="num">{first:.0f}%</span> of '
            f"each month's members in {ys[0]}, rising to "
            f'<span class="num">{last:.0f}%</span> in {ys[-1]}') in page
    assert first < last, "the sentence says 'rising to' - it must be generated, not written down"


def test_the_stop_loss_arm_is_shown_beside_the_rule_with_a_verdict_that_can_say_it_failed():
    """OWNER_FOCUS 2026-10-22: one pre-registered stop, reported beside the unstopped rule.

    The verdict sentence is generated from the two summaries, so it is checked by feeding it
    numbers - a stop that cut both figures everywhere, one that cut neither, and one that cut them
    in some periods only. A sentence that could only ever say "the prediction held" would be
    checking plumbing, not the claim."""
    page = rp.PAGE.read_text(encoding="utf-8")
    sev = next(e for e in X.load_evaluations() if e["rule"].get("stop_loss_pct"))
    latest = _latest()
    assert sev["id"] in latest, "the registered stop arm has no ledger row - rerun the evaluations"
    import html as _html
    assert "The same rule with a 10% stop-loss" in page
    assert "never searched over" in page            # one level, stated on the page itself
    assert "SSRN&nbsp;2407199" in page
    # The page states the construction in its own words, because the registered text uses the word
    # BANNED_TERMS forbids and its prediction carries a phrase this page's own tripwire forbids -
    # and a registered prediction may never be edited once it has run. So: not quoted verbatim,
    # all four differences still stated, and the registered text pointed at by path.
    assert _html.escape(sev["construction_note"]) not in page
    assert _html.escape(sev["prediction"]) not in page
    for difference in ("lowest price", "intraday range", "triggering close",
                       "Treasury-bill interest", "long-short momentum sort"):
        assert difference in page, difference
    assert "research/experiments/registry.yaml" in page
    assert "research/2026-10-22-stop-loss-on-the-bots-rule.md" in page
    assert "in all three periods" in page           # what was predicted, in page words
    assert f"{int(sev['rule']['stop_loss_pct'])}% or more below its price at the start" in page
    assert f"a further {int(sev['rule']['stop_loss_pct']) // 2}% down" in page

    periods = [("presample", "2012&ndash;2019"), ("discovery", "2020 &ndash; mid-2023"),
               ("holdout", "mid-2023 &ndash; 2026")]
    base = {k: {"worst_month": -0.10, "max_drawdown": -0.20, "turnover_a_year": 1.0,
                "positions_stopped": 0} for k, _ in periods}
    better = {k: dict(v, worst_month=-0.05, max_drawdown=-0.10, turnover_a_year=2.0,
                      positions_stopped=10) for k, v in base.items()}
    worse = {k: dict(v, worst_month=-0.20, max_drawdown=-0.30, turnover_a_year=2.0,
                     positions_stopped=10) for k, v in base.items()}
    mixed = dict(worse, discovery=better["discovery"])
    assert "The prediction held" in rp.stop_verdict(base, better, periods)
    assert "prediction failed" in rp.stop_verdict(base, worse, periods)
    half = rp.stop_verdict(base, mixed, periods)
    assert "half failed" in half and "2020 &ndash; mid-2023" in half
    # one of the two figures better and the other worse is not "it worked"
    one = {k: dict(v, worst_month=-0.05, max_drawdown=-0.30) for k, v in base.items()}
    assert "prediction failed" in rp.stop_verdict(base, one, periods)
    assert "2.0x" in rp.stop_verdict(base, better, periods)

    # a period the arm spent mostly halted in cash is named and judged neither way (2026-12-04:
    # the sentence read a book in cash as "the stop cut the deepest fall" and "turnover rose, to 0.0x")
    in_cash = dict(base["holdout"], worst_month=0.0, max_drawdown=0.0, turnover_a_year=0.0, positions_stopped=0,
                   months_halted=38, ret={"n": 38})
    halted = rp.stop_verdict(base, dict(worse, holdout=in_cash), periods)
    assert "not a test of the stop" in halted and "mid-2023 &ndash; 2026" in halted
    assert "38</span> of <span class=\"num\">38</span> months" in halted
    assert "prediction failed" in halted and "half failed" not in halted
    assert "0.0x" not in halted
    mixed_turn = rp.stop_verdict(base, dict(better, holdout=dict(better["holdout"], turnover_a_year=0.5)), periods)
    assert "rose as predicted" not in mixed_turn and "did not rise in every period" in mixed_turn

    # and the page says whichever of those the measured rows actually support
    b, s = latest["bot-rule-v1.1"]["summary"], latest[sev["id"]]["summary"]
    assert rp.stop_verdict(b, s, periods) in page


def test_within_sector_screens_are_labelled_so_on_the_page_with_their_note():
    """Item 6: single-metric screens and Size on its own are within-sector versions of market-wide
    papers; the page labels them and carries the note."""
    page = rp.PAGE.read_text(encoding="utf-8")
    import html as _html
    for e in X.load_registry():
        if e.get("construction_note"):
            assert rp.display_label(e).startswith(_html.escape(rp.label(e["id"]) + rp.WITHIN_SECTOR)), e["id"]
            assert rp.display_label(e) in page, e["id"]
            assert _html.escape(e["construction_note"]) in page, e["id"]
    for name in ("12-1 month return alone (within sector)", "Size alone (within sector)",
                 "Low volatility alone (within sector)", "Nearness to the 52-week high (within sector)"):
        assert name in page


# --------------------------------------------------------------------------- reading it (2026-10-27)
def test_the_contents_list_names_every_section_in_order_and_nothing_else():
    """Thirteen thousand pixels on a phone, and until 2026-10-27 its fifth section could be reached
    only by scrolling past the first four. The list is read off the generator's own sections."""
    page = _rebuilt()
    sections = re.findall(r'<section id="([a-z-]+)">\s*<h2>(.*?)</h2>', page)
    start = page.index('<nav class="toc"')
    toc = page[start:page.index("</nav>", start)]
    assert re.findall(r'<a href="#([a-z-]+)">(.*?)</a>', toc) == sections
    assert len(sections) >= 5 and page.count("<section") == len(sections)    # every section is addressable
    assert page.index('class="fine terms"') < start < page.index('id="how-tested"')
    foot = page[page.index('<nav class="next-nav"'):]
    assert 'href="#top"' in foot and 'href="lab.html"' in foot and 'href="index.html"' in foot
    assert 'id="top"' in page


def test_on_a_phone_its_controls_are_44_px_and_on_paper_it_is_ink():
    import pytest
    sync_api = pytest.importorskip("playwright.sync_api", reason="playwright not installed")
    with sync_api.sync_playwright() as pw:
        try:
            browser = pw.chromium.launch()
        except Exception as exc:  # noqa: BLE001
            pytest.skip(f"no usable chromium: {exc}")
        try:
            page = browser.new_page(viewport={"width": 375, "height": 812})
            errors: list[str] = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.goto(rp.PAGE.as_uri(), wait_until="load", timeout=60000)
            page.wait_for_selector(".toc a", timeout=8000)
            # 2026-11-22: on a phone six sections fold to their headings (tests/test_research_phone.py).
            # Open them first, so a control inside one is measured as the reader who opened it meets
            # it; the fold headings and the answer's own toggle are held to the same 44 px.
            page.wait_for_function("document.querySelectorAll('main > section.fold').length > 0", timeout=8000)
            page.evaluate("document.querySelectorAll('.sec-t[aria-expanded=false]').forEach(b => b.click())")
            assert page.evaluate("document.querySelectorAll('main > section.shut').length") == 0
            short = page.evaluate("""[...document.querySelectorAll('.bar nav a, .toc a, details summary, .next-nav a, .sec-t, .ans-t')]
                .map(e => [e.textContent.trim().slice(0, 30), e.getBoundingClientRect().height]).filter(x => x[1] < 43.5)""")
            assert short == []
            assert page.evaluate("document.documentElement.scrollWidth <= document.documentElement.clientWidth")
            page.click(".toc a[href='#limits']")                        # a contents link lands on its section
            page.wait_for_function("location.hash === '#limits'", timeout=8000)
            page.wait_for_function("Math.abs(document.getElementById('limits').getBoundingClientRect().top) < 200", timeout=8000)
            page.emulate_media(media="print")
            assert page.evaluate("getComputedStyle(document.body).backgroundColor") == "rgb(255, 255, 255)"
            assert page.evaluate("getComputedStyle(document.querySelector('h1')).color") == "rgb(17, 17, 17)"
            for sel in (".bar", ".toc", ".next-nav"):
                assert page.evaluate(f"getComputedStyle(document.querySelector({sel!r})).display") == "none", sel
            assert errors == []
        finally:
            browser.close()


# --------------------------------------------------------------------------- round two (2026-10-27)
def test_the_plain_answer_is_given_only_while_every_interval_includes_zero():
    """Claim ``research.plain_answer``: the student's-words line under the headline says no edge has
    been shown, so it may appear only while every interval (each era and pooled) includes zero - and
    must go, with "Not measurably.", the day one does not."""
    reg, latest = X.load_registry(), _latest()
    summary = X.summary_for_page(reg, latest)
    ci = summary["baseline_ic_ci95"]
    every_zero = all(lo <= 0 <= hi for lo, hi in ci.values())
    page = rp.build(reg, latest, summary, X.detectable, X.load_evaluations())
    assert ("In plain terms:" in page) == every_zero == ("<strong>Not measurably.</strong>" in page)
    if every_zero:                                    # the line sits under the headline, before the statistics
        assert page.index("<strong>Not measurably.</strong>") < page.index("In plain terms:") \
            < page.index("The ranking's average monthly rank correlation")
    moved = copy.deepcopy(summary)
    moved["baseline_ic_ci95"]["pooled"] = [0.004, 0.03]
    built = rp.build(reg, latest, moved, X.detectable, X.load_evaluations())
    assert "In plain terms:" not in built and "No edge has been shown" not in built
    assert "<strong>Not reliably.</strong>" in built
    assert rp.plain_answer(True) and rp.plain_answer(False) == ""
    assert advice_terms_in(re.sub(r"<[^>]+>", " ", rp.plain_answer(True))) == []


def test_the_check_on_the_headline_chart_says_what_it_is():
    """'Fed today's filings / lead over the real ranking' meant nothing until two cards later; the
    row names a ranking that cheats, and the caption gives the scale's ends and its zero."""
    page = _rebuilt()
    fig = page[page.index('<figure class="fp"'):page.index("</figure>")]
    if "fp-c" in fig:
        assert "A ranking that cheats" in fig and "today&rsquo;s filings for every past month" in fig
        assert "Fed today&rsquo;s filings" not in fig
    assert "runs from &minus;1 to +1" in fig and "no relation" in fig


def test_one_banner_one_main_one_footer_and_links_in_sentences_are_underlined():
    """axe (round two): no main landmark, every word outside a landmark, and links told from their
    sentence by colour alone (1.12:1 against the foot's grey)."""
    page = _rebuilt()
    body = page[page.index("<body>"):]
    assert body.count("<main") == 1 and body.count('<header class="bar"') == 1 and body.count("<footer") == 1
    assert body.index('<header class="bar"') < body.index("<main") < body.index('id="how-tested"') \
        < body.index("</main>") < body.index('<footer class="foot"')
    assert body.count("<header") == 1                 # the banner is the only one
    import pytest
    sync_api = pytest.importorskip("playwright.sync_api", reason="playwright not installed")
    with sync_api.sync_playwright() as pw:
        try:
            browser = pw.chromium.launch()
        except Exception as exc:  # noqa: BLE001
            pytest.skip(f"no usable chromium: {exc}")
        try:
            page = browser.new_page(viewport={"width": 1280, "height": 900})
            page.goto(rp.PAGE.as_uri(), wait_until="load", timeout=60000)
            page.wait_for_selector("main", timeout=8000)
            bare = page.evaluate("""[...document.querySelectorAll('p a, li a, .foot > a')]
                .filter(a => !a.closest('.toc, .next-nav'))
                .filter(a => !getComputedStyle(a).textDecorationLine.includes('underline')).map(a => a.textContent)""")
            assert bare == []
            assert page.evaluate("document.querySelectorAll('p a, .foot > a').length") >= 3
            outside = page.evaluate("""[...document.querySelectorAll('h1, h2, p, .answer')]
                .filter(e => !e.closest('main, header, footer, nav')).map(e => e.tagName + ' ' + e.textContent.slice(0, 40))""")
            assert outside == []
        finally:
            browser.close()


# ------------------------------------------- the 2026-10-28 mutation audit (rows 92-94, 98, 99)
# `research.plain_answer`'s only check recomputed the rule from the code and then asked the page to
# agree with it (`every_zero = all(lo <= 0 <= hi ...)`), so four mutations of the claim's own
# arithmetic went through it green: the boundary `<=` -> `<`, the intervals' confidence level
# 5% -> 10% in either of the two places that builds them, and the record the pooled estimate
# covers. The quantiles below are written as literals on purpose - reading them back out of
# `v2_experiments` is what made the old check blind (plan/claims-mutation-audit.md, row 59's rule).
def _synthetic_baseline() -> dict:
    """A baseline ledger row with hand-chosen statistics, so the intervals the page prints can be
    checked against figures written here rather than against the engine's recomputation of them.
    Its monthly series covers the record exactly - 176 month-ends, 2012-01 to 2026-08 - with one
    month either side of it that no interval may include."""
    idx = list(pd.date_range("2012-01-31", "2026-08-31", freq="ME").strftime("%Y-%m-%d"))
    months = {m: (0.01 if i % 2 else -0.01) for i, m in enumerate(idx)}
    months["2011-12-31"] = months["2026-09-30"] = 0.5          # outside the record on either side
    return {"id": "baseline", "months": len(idx), "data_hash": "synthetic", "method_version": 2,
            "ic_by_month": months,
            "summary": {"presample": {"ic": {"mean": 0.0, "se": 0.01, "n": 38}},
                        "all": {"ic": {"mean": 0.002, "se": 0.005, "n": 80}}}}


def test_the_intervals_behind_the_plain_answer_are_95_percent_over_the_whole_record():
    """Claim ``research.plain_answer`` says "every 95% interval on the ranking's monthly rank
    correlation (each era and pooled)". Two-sided 5% Student's t: 2.0262 on 37 df, 1.9905 on 79,
    1.9736 on 175 (the first is pinned against the textbook in
    ``test_the_t_distribution_matches_known_quantiles``)."""
    summary = X.summary_for_page(X.load_registry(), {"baseline": _synthetic_baseline()})
    ci = summary["baseline_ic_ci95"]
    assert ci["presample"] == [-0.0203, 0.0203]              # 0.0 +- 2.0262 x 0.01
    assert ci["all"] == [-0.008, 0.012]                      # 0.002 +- 1.9905 x 0.005
    # the pooled estimate is the whole record and nothing outside it: either 0.5 month on its own
    # would move the mean to 0.0028 and carry the interval clear of zero
    assert summary["months"]["pooled"] == 176
    assert summary["baseline_ic"]["pooled"] == 0.0
    assert ci["pooled"] == [-0.0015, 0.0015]                 # 0.0 +- 1.9736 x 0.00075593
    # and the figure beside them: the smallest mean this record could detect 80% of the time at
    # |t| >= 3 is (3 + 0.8434) x 0.00075593, not 3 x it
    assert summary["pooled_detectable"] == 0.0029


def test_an_interval_that_only_just_includes_zero_still_includes_it():
    """Row 92: the rule is ``lo <= 0 <= hi``. An endpoint landing exactly on zero - which rounding
    the published interval to four decimals makes a real possibility - still includes zero, so the
    plain answer and "Not measurably." both stand; a lower bound a ten-thousandth above zero ends
    both."""
    reg, latest = X.load_registry(), _latest()
    base = X.summary_for_page(reg, latest)
    middling = {"all": [-0.01, 0.01], "pooled": [-0.02, 0.01]}
    for era, expected in (([-0.02, 0.0], True),           # upper bound exactly on zero
                          ([0.0, 0.02], True),            # lower bound exactly on zero
                          ([0.0001, 0.02], False)):       # the first interval that excludes it
        summary = copy.deepcopy(base)
        summary["baseline_ic_ci95"] = {"presample": era, **middling}
        page = rp.build(reg, latest, summary, X.detectable, X.load_evaluations())
        assert ("In plain terms:" in page) is expected, era
        assert ("<strong>Not measurably.</strong>" in page) is expected, era
        assert ("<strong>Not reliably.</strong>" in page) is (not expected), era
        assert ("Every interval includes zero." in page) is expected, era


def test_every_t_statistic_carries_a_real_minus_as_the_means_beside_it_do():
    """Round three, 2026-10-27: the t-statistics printed a hyphen ("t -0.67") beside means printed with
    a real minus ("&minus;0.09%"), so two signs on one row differed in shape and width."""
    page = _rebuilt()
    body = re.sub(r"<style.*?</style>", " ", page, flags=re.S)
    # the generator's own t-statistics (prose quoted from the registry is the registry's, untouched here)
    assert not re.search(r'\(t&nbsp;-\d|t <span class="num">-\d|<span class="t">t -\d|aria-label="[^"]*, t -\d', body)
    assert not re.search(r'<span class="t">\((?:t )?-\d', body)
    assert re.search(r"\(t(?:&nbsp;| )&minus;\d", body)                     # and the negative ones are there to check


# ---------------------------------------- "How long would it take to prove an edge?" (2026-10-29)
# The three sentences in that section each say how a number is computed and none of them was in
# `claims.py`, so they sat outside the publish gate's derivation and outside the mutation audit
# (plan/claims-mutation-audit.md, next-list item 3). They are registered now as
# `research.ic_swing`, `research.months_to_prove` and `research.detectable_difference`, and these
# are their checks. Every expected figure below is a literal: reading it back out of
# `research_page` or `v2_experiments` is what made the audit's row 59 class of check blind.

SWING = re.compile(r"swings by about <span class=\"num\">([\d.]+)</span>")
MDE = re.compile(r"reliably see was about <span class=\"num\">([\d.]+)</span> over 2012&ndash;2019 "
                 r"and <span class=\"num\">([\d.]+)</span> over the held-out months")
STAT = re.compile(r'<div class="stat"><div class="v">(\d+)</div><div class="k">([^<]+)</div>')


def _row_ids(reg: list, latest: dict) -> list[str]:
    """The alternatives `build` keeps, in id order - the rows whose standard errors decide the
    two "smallest difference" figures."""
    return sorted(e["id"] for e in reg
                  if e["id"] != "baseline" and not e.get("void") and latest.get(e["id"])
                  and "ic_vs_baseline" in latest[e["id"]]["summary"].get("presample", {}))


def _spread(ids: list[str], plateau: float, below: tuple, above: tuple, mean_middle: float) -> dict:
    """A standard error per row, chosen so the *median* of them is a figure written here.

    A plateau wide enough to cover the middle index whatever the row count, two rows below it and
    two above - so the median is ``plateau`` while the mean, the smallest and the largest are all
    something else. The row sitting in the middle of the **mean** ordering (the order ``build``
    sorts the rows into) gets its own value, so a pick that takes the middle row without
    re-sorting by standard error reads a different number.
    """
    se = {i: plateau for i in ids}
    se[ids[0]], se[ids[1]] = below
    se[ids[-2]], se[ids[-1]] = above
    se[ids[len(ids) // 2]] = mean_middle
    return se


P_SE, P_N = 0.004, 38           # 2012-2019: the median alternative's standard error and months
H_SE, H_N = 0.006, 41           # the held-out months: a different figure and a different count


def _mde_fixture(latest: dict, reg: list, baseline_ic: dict | None = None) -> dict:
    """Every alternative's comparison statistics replaced with hand-chosen ones. Everything else
    on the page - the registry, the control, the bot rule, the coverage - is the real thing, so
    this exercises the generator the data loop runs and not a reduced copy of it."""
    lat = copy.deepcopy(latest)
    ids = _row_ids(reg, latest)
    p_se = _spread(ids, P_SE, (0.001, 0.002), (0.050, 0.100), 0.030)
    h_se = _spread(ids, H_SE, (0.0005, 0.0008), (0.060, 0.120), 0.040)
    for k, i in enumerate(ids):
        s = lat[i]["summary"]
        for period, mean, se, n in (("presample", round(0.05 - 0.001 * k, 5), p_se[i], P_N),
                                    ("holdout", round(-0.05 + 0.001 * k, 5), h_se[i], H_N)):
            s[period]["ic_vs_baseline"] = {
                "n": n, "mean": mean, "se": se, "t": round(mean / se, 2), "p": 0.5,
                "ci95": [round(mean - 2 * se, 5), round(mean + 2 * se, 5)]}
    if baseline_ic:
        lat["baseline"]["summary"].update({p: {"ic": st} for p, st in baseline_ic.items()})
    return lat


def test_the_smallest_difference_the_test_could_see_is_the_median_alternatives_own_error():
    """Claim ``research.detectable_difference``. The pair of figures is the engine's
    ``detectable`` applied to the **median** alternative's standard error *in each period*, over
    that period's own month count, with the multiple-testing correction taken over the registered
    count the page was handed.

    Checked by watching what the generator asks for: the injected ``detectable`` returns a value
    that encodes both arguments, so a figure built from the mean, the smallest or the largest
    standard error, from the wrong period, or over the wrong number of months prints differently.
    """
    reg, latest = X.load_registry(), _latest()
    summary = X.summary_for_page(reg, latest)
    seen = []

    def spy(se, n_tests, n=None):
        seen.append((se, n_tests, n))
        return round(se * 100 + ((n or 0) - P_N) * 0.001, 6)

    page = rp.build(reg, _mde_fixture(latest, reg), summary, spy, X.load_evaluations())
    # 0.004 x 100 + 0 = 0.400; 0.006 x 100 + 3 x 0.001 = 0.603. Swapping the periods' standard
    # errors gives 0.600/0.403 and swapping their month counts 0.403/0.600; the mean standard
    # error (0.0062/0.0076) gives 0.620/0.763, the smallest 0.100/0.050 and the largest
    # 10.000/12.003; the middle row of the mean ordering gives 3.000/4.003.
    assert MDE.search(page).groups() == ("0.400", "0.603")
    assert (P_SE, summary["registered"], P_N) in seen            # the Bonferroni count is the
    assert (H_SE, summary["registered"], H_N) in seen            # registered one the page was given


def test_the_smallest_difference_the_test_could_see_is_the_engines_own_bar():
    """The same claim's arithmetic, against figures written here rather than recomputed.

    At 29 registered comparisons the bar is Bonferroni-corrected Student's t and the power term
    is the one-sided 80% quantile on the same degrees of freedom: (3.37935 + 0.85144) x 0.004 =
    0.01692 over 38 months, and (3.35978 + 0.85070) x 0.006 = 0.02526 over 41. Printed to three
    decimals that is 0.017 and 0.025 - against 0.014/0.020 if the power term were dropped and
    0.012/0.018 with no correction for the number of comparisons.
    """
    reg, latest = X.load_registry(), _latest()
    summary = copy.deepcopy(X.summary_for_page(reg, latest))
    summary["registered"] = 29                   # a literal, so the ledger growing cannot move it
    page = rp.build(reg, _mde_fixture(latest, reg), summary, X.detectable, X.load_evaluations())
    assert MDE.search(page).groups() == ("0.017", "0.025")


BAR_RULE = re.compile(r"t-statistic of at least <span class=\"num\">([\d.]+)</span> over "
                      r"2012&ndash;2019's (\d+) months and <span class=\"num\">([\d.]+)</span> over "
                      r"the (\d+) held-out months")
BAR_CHART = re.compile(r"a t-statistic of <span class=\"num\">([\d.]+)</span> over these (\d+) months")


def test_the_pass_bar_is_the_engines_bar_for_each_eras_own_months():
    """Claim ``research.pass_bar`` (audit rows `pass-bar-printed`, `pass-bar-under-chart`). The
    page prints the bar twice - in the method's fourth rule for both eras, and under the chart for
    2012-2019 - and both must be ``X.pass_bar`` over the registered count and that era's own month
    count, written here rather than recomputed. At 29 comparisons: 3.37935 over 38 months and
    3.35978 over 41 (Bonferroni on Student's t, above Harvey, Liu & Zhu's 3). Swapping the eras
    prints 3.36/3.38; the normal curve instead of t prints 3.19 for both; a bar over the 41 months
    in the caption prints 3.36 there."""
    reg, latest = X.load_registry(), _latest()
    summary = copy.deepcopy(X.summary_for_page(reg, latest))
    summary["registered"] = 29
    page = rp.build(reg, _mde_fixture(latest, reg), summary, X.detectable, X.load_evaluations())
    assert BAR_RULE.search(page).groups() == ("3.38", str(P_N), "3.36", str(H_N))
    assert BAR_CHART.search(page).groups() == ("3.38", str(P_N))


def test_the_pass_bar_never_prints_below_three():
    """The rule's own words: "and a t-statistic of at least 3". With five comparisons Bonferroni
    alone would ask about 2.7 over 38 months; the page must print the floor, 3.00, both times."""
    reg, latest = X.load_registry(), _latest()
    summary = copy.deepcopy(X.summary_for_page(reg, latest))
    summary["registered"] = 5
    page = rp.build(reg, _mde_fixture(latest, reg), summary, X.detectable, X.load_evaluations())
    assert BAR_RULE.search(page).groups() == ("3.00", str(P_N), "3.00", str(H_N))
    assert BAR_CHART.search(page).groups() == ("3.00", str(P_N))


def test_the_two_printings_of_the_bar_agree_on_the_real_ledger():
    """The same figure printed twice, on the ledger as it stands: the caption's bar and months are
    the rule's 2012-2019 pair, and that pair is the engine's bar for those months."""
    reg, latest = X.load_registry(), _latest()
    summary = X.summary_for_page(reg, latest)
    page = rp.build(reg, latest, summary, X.detectable, X.load_evaluations())
    rule, chart = BAR_RULE.search(page).groups(), BAR_CHART.search(page).groups()
    assert chart == rule[:2]
    assert rule[0] == f"{X.pass_bar(summary['registered'], int(rule[1])):.2f}"
    assert rule[2] == f"{X.pass_bar(summary['registered'], int(rule[3])):.2f}"


SIZE_LINE = re.compile(r"shows the largest 2012&ndash;2019 difference, <span class=\"num\">([^<]+)</span> "
                       r"\(t&nbsp;([^)]+)\), (short of|beyond) the pass bar")


def _size_on_top(latest: dict, mean: float, t: float) -> dict:
    """The real ledger with the Size screen's 2012-2019 reading replaced, put on top of the chart.
    Its standard error is left as it is, so the median row - and with it the pass bar - stays put."""
    lat = copy.deepcopy(latest)
    st = lat["only-size"]["summary"]["presample"]["ic_vs_baseline"]
    st.update({"mean": mean, "t": t})
    return lat


def test_the_size_sentence_is_the_top_rows_own_reading_and_its_word_turns_at_the_bar():
    """Claim ``research.size_sentence`` (audit row `size-row-mean-t-and-bar-word`). The sentence
    under the chart prints the top row's own 2012-2019 mean and t, and says "beyond" the pass bar
    once |t| reaches the bar printed in the method - "short of" below it - on both signs. Probed
    at the bar itself and a thousandth either side, the `_pbo_words` shape (rows 139-140)."""
    reg, latest = X.load_registry(), _latest()
    summary = X.summary_for_page(reg, latest)
    page0 = rp.build(reg, latest, summary, X.detectable, X.load_evaluations())
    months = int(BAR_RULE.search(page0).group(2))
    bar = X.pass_bar(summary["registered"], months)
    for t, word in ((bar, "beyond"), (bar - 0.001, "short of"), (bar + 0.001, "beyond"),
                    (-bar, "beyond"), (-(bar - 0.001), "short of")):
        page = rp.build(reg, _size_on_top(latest, 0.0912, t), summary, X.detectable,
                        X.load_evaluations())
        assert BAR_RULE.search(page).group(1) == f"{bar:.2f}"       # the bar did not move
        assert SIZE_LINE.search(page).groups() == (rp.num(0.0912), rp.num(t, 2), word), t


def _coverage_fixture():
    """Three years of months. Each year's mean differs, at whole-percent precision, from its first
    month, its last month and its median; a 2011 year and a June 2012 month with no IC reading sit
    in the coverage file - so a figure from the wrong month, the wrong year or the wrong set of
    months prints differently."""
    cov, size, base = {}, {}, {}
    for y, (usual, odd) in ((2011, (0.10, 0.10)), (2012, (0.50, 0.62)), (2013, (0.70, 0.70)),
                            (2014, (0.90, 0.78))):
        for mo in range(1, 13):
            m = f"{y}-{mo:02d}-28"
            cov[m] = {"coverage": odd if mo == 12 else usual}
            if (y, mo) == (2012, 6):
                cov[m] = {"coverage": 0.20}          # no reading this month: never counted
            elif y > 2011:
                size[m], base[m] = 0.01 * mo, 0.005 * ((mo * 7) % 12)
    latest = {"only-size": {"ic_by_month": size}, "baseline": {"ic_by_month": base}}
    return latest, {"months": cov}


def test_the_coverage_percentages_are_the_first_and_last_years_means():
    """Claim ``research.size_sentence`` (audit row `size-coverage-percentages`): "from X% in its
    first year to Y% in its last" is each year's **mean** monthly coverage over the months the
    test has a reading for. 2012: ten read months at 50% and one at 62% -> 51%; 2014: eleven at 90%
    and one at 78% -> 89%. The first month would print 50%/90%, the last 62%/78%, the median
    50%/90%, counting June 2012's unread 20% would print 48%, and counting 2011, which has no
    readings at all, would start the sentence in 2011 at 10%."""
    latest, coverage = _coverage_fixture()
    rel = rp.size_coverage_relation(latest, coverage)
    assert (rel["first_year"], f"{rel['first_cov'] * 100:.0f}") == ("2012", "51")
    assert (rel["last_year"], f"{rel['last_cov'] * 100:.0f}") == ("2014", "89")
    row = {"label": "Size", "p": {"mean": 0.02, "t": 1.0}}
    para = rp.size_paragraph(row, rel, 3.0)
    assert ('from <span class="num">51%</span> in 2012 to <span class="num">89%</span> in 2014'
            in para)


def test_the_page_prints_the_coverage_relation_of_the_committed_files():
    """And on the real page: the two percentages are the relation computed from the committed
    coverage file and ledger, recomputed here as yearly means of the months both carry."""
    page = rp.PAGE.read_text(encoding="utf-8")
    latest = _latest()
    cov = json.loads(rp.COVERAGE.read_text(encoding="utf-8"))["months"]
    ms = sorted(m for m in cov if m in latest["only-size"]["ic_by_month"]
                and m in latest["baseline"]["ic_by_month"])
    years = sorted({m[:4] for m in ms})
    mean = lambda y: np.mean([cov[m]["coverage"] for m in ms if m.startswith(y)])  # noqa: E731
    want = (f'from <span class="num">{mean(years[0]) * 100:.0f}%</span> in {years[0]} to '
            f'<span class="num">{mean(years[-1]) * 100:.0f}%</span> in {years[-1]}')
    if "shows the largest 2012&ndash;2019 difference" not in page:
        pytest.skip("the Size screen is not the top row on the committed page, so it prints no sentence")
    assert want in page


CHART_ROW = re.compile(
    r'<div class="track" role="img" aria-label="[^"]*: ([^,"]+), t ([^,"]+), (inside|beyond) the pass bar">'
    r'(.*?)</div><div class="dot-val num">(\S+) <span class="t">t ([^<]+)</span>')
SPAN = re.compile(r'<span class="(see|tick|ci|dot)" style="left:([\d.]+)%(?:;width:([\d.]+)%)?"></span>')
AXIS = re.compile(r'<div class="axis"><div></div><div class="ticks">((?:<span>[^<]*</span>)+)</div>')


def _f(s: str) -> float:
    return float(s.replace("−", "-").replace("&minus;", "-"))


def _chart(page: str):
    """The axis labels as numbers, and per row: (printed mean, printed t, word, {kind: [(left, width)]})."""
    labels = [_f(x) for x in re.findall(r"<span>([^<]*)</span>", AXIS.search(page).group(1))]
    rows = []
    for m in CHART_ROW.finditer(page):
        spans: dict = {}
        for kind, left, width in SPAN.findall(m.group(4)):
            spans.setdefault(kind, []).append((float(left), float(width) if width else None))
        rows.append((_f(m.group(5)), _f(m.group(6)), m.group(3), spans, (_f(m.group(1)), _f(m.group(2)))))
    return labels, rows


def test_the_chart_puts_every_mark_where_its_printed_numbers_and_the_axis_say():
    """Claim ``research.chart_geometry`` (audit row `chart-axis-and-geometry`). Read off the page
    alone - never from `_pos` or `LIM` - every row's marks must sit where the axis it is drawn on
    says its own printed numbers belong:

    * the axis reads -L, -L/2, 0, +L/2, +L left to right, evenly spaced, so a value v belongs at
      (v + L) / 2L of the track;
    * the dot is at its printed mean on that scale (to the printing's 0.0005), on the side of zero
      its sign says;
    * the two pass-bar ticks, the detectable band and the 95% interval are symmetric - the ticks
      and band about zero, the interval about the dot - and the interval contains the dot;
    * the word in the row's label ("inside" / "beyond" the pass bar) is what the picture shows:
      the dot between the ticks, or outside them;
    * the label's figures are the row's printed figures, and nothing is drawn off the track.

    A sign error in `_pos` mirrors every dot with every printed number still right - the reason
    this row was opened."""
    reg, latest = X.load_registry(), _latest()
    summary = X.summary_for_page(reg, latest)
    _check_chart(rp.build(reg, latest, summary, X.detectable, X.load_evaluations()), summary)


def test_the_word_and_the_picture_agree_between_the_two_bars():
    """The real ledger has no row whose |t| falls between the 95% line (about 1.99) and the pass
    bar (about 3.2), so a word judged against the wrong one of the two would pass on it. The Size
    row is put there and past the bar, with its mean set to t x its own standard error so its
    picture is consistent: at t 2.5 it must read "inside" and sit between the ticks; at 3.6,
    "beyond" and outside them."""
    reg, latest = X.load_registry(), _latest()
    summary = X.summary_for_page(reg, latest)
    se = latest["only-size"]["summary"]["presample"]["ic_vs_baseline"]["se"]
    for t, word in ((2.5, "inside"), (3.6, "beyond")):
        page = rp.build(reg, _size_on_top(latest, round(t * se, 6), t), summary, X.detectable,
                        X.load_evaluations())
        rows = _check_chart(page, summary)
        assert any(r[2] == word and abs(r[1] - round(t, 1)) < 1e-9 for r in rows), (t, word)


def _check_chart(page: str, summary: dict):
    labels, rows = _chart(page)
    assert len(labels) == 5 and labels[2] == 0
    L = labels[-1]
    assert L > 0 and labels == [-L, -L / 2, 0, L / 2, L]
    assert len(rows) >= 20, "the chart's rows stopped matching - fix the reader, do not trim it"
    months = int(BAR_RULE.search(page).group(2))
    where = lambda v: max(0.0, min(100.0, (v + L) / (2 * L) * 100))  # noqa: E731
    slack = 0.0005 / (2 * L) * 100 + 0.01                             # printing to 3dp, layout to 2dp
    for mean, t, word, sp, aria in rows:
        assert aria == (mean, round(t, 1)) or aria == (mean, t), (aria, mean, t)
        (dot, _), = sp["dot"]
        assert abs(dot - where(mean)) <= slack, (mean, dot)
        if mean > 0.0005:
            assert dot > 50, mean
        if mean < -0.0005:
            assert dot < 50, mean
        (t1, _), (t2, _) = sorted(sp["tick"])
        assert abs(t1 + t2 - 100) <= 0.02 and t1 <= 50 <= t2
        (see_l, see_w), = sp["see"]
        assert abs(see_l + see_w / 2 - 50) <= 0.02
        (ci_l, ci_w), = sp["ci"]
        assert ci_l - 0.01 <= dot <= ci_l + ci_w + 0.01
        if 0 < ci_l and ci_l + ci_w < 100:
            assert abs(ci_l + ci_w / 2 - dot) <= 0.02, (mean, ci_l, ci_w, dot)
        outside = abs(dot - 50) >= abs(t2 - 50)
        if abs(abs(dot - 50) - abs(t2 - 50)) > slack:                # not on the tick itself
            assert outside == (word == "beyond"), (mean, t, word, dot, t1, t2)
        # the interval is the 95% one on Student's t and the ticks the pass bar, both x the same
        # standard error, so their half-widths stand in the ratio of the two critical values
        if 0 < ci_l and ci_l + ci_w < 100 and t2 - 50 > 1:
            ratio = (ci_w / 2) / (t2 - 50)
            want = X.t_critical(0.05, months - 1) / X.pass_bar(summary["registered"], months)
            assert abs(ratio / want - 1) < 0.02, (mean, ratio, want)
        for kind, marks in sp.items():
            for left, width in marks:
                assert 0 <= left <= 100 and (width is None or left + width <= 100.001), kind
    return rows


def test_a_mark_past_the_axis_is_drawn_at_its_end_not_off_the_track():
    """A difference wider than the axis - the Size row moved to +0.0912 against an axis that ends
    at the page's own last label - is drawn at the track's right end, not past it."""
    reg, latest = X.load_registry(), _latest()
    page = rp.build(reg, _size_on_top(latest, 0.0912, 4.0), X.summary_for_page(reg, latest),
                    X.detectable, X.load_evaluations())
    labels, rows = _chart(page)
    assert labels[-1] < 0.0912
    top = next(r for r in rows if r[0] == 0.091 or r[0] == 0.0912)
    (dot, _), = top[3]["dot"]
    assert dot == 100.0
    (ci_l, ci_w), = top[3]["ci"]
    assert ci_l + ci_w <= 100.001


BASELINE_IC = {
    # se x sqrt(n) per period, each rounding to a different two-decimal figure, so the sentence
    # names which record it is taken over: 2020-2026 is the one the claim states.
    "all": {"n": 100, "mean": -0.0003, "se": 0.01, "t": -0.03, "p": 0.98},         # -> 0.10
    "presample": {"n": 36, "mean": -0.00188, "se": 0.02, "t": -0.09, "p": 0.93},   # -> 0.12
    "holdout": {"n": 25, "mean": 0.00417, "se": 0.03, "t": 0.14, "p": 0.89},       # -> 0.15
    "discovery": {"n": 49, "mean": -0.00434, "se": 0.04, "t": -0.11, "p": 0.91},   # -> 0.28
}


def test_the_monthly_swing_is_the_standard_deviation_of_the_2020_2026_record():
    """Claim ``research.ic_swing``: "the ranking's monthly correlation swings by about X from one
    month to the next" is the **standard deviation** of the baseline's monthly rank correlation
    over 2020-2026, recovered from the ledger row's own standard error as se x sqrt(n).

    0.01 x sqrt(100) = 0.10. The other three periods in the fixture print 0.12, 0.15 and 0.28, so
    the figure names its record; se / sqrt(n) would print 0.00 and se x n 1.00.
    """
    reg, latest = X.load_registry(), _latest()
    lat = _mde_fixture(latest, reg, baseline_ic=BASELINE_IC)
    page = rp.build(reg, lat, X.summary_for_page(reg, latest), X.detectable, X.load_evaluations())
    assert SWING.search(page).group(1) == "0.10"
    # the fixture really does discriminate: four periods, four printed figures
    assert len({f"{st['se'] * math.sqrt(st['n']):.2f}" for st in BASELINE_IC.values()}) == 4


def test_the_months_to_prove_an_edge_are_that_swing_at_eighty_percent_power():
    """Claim ``research.months_to_prove``: each count is ((z + 0.84) x the monthly swing / the
    correlation being shown)^2, at 80% power, with z = 1.96 for "the usual 5% level" and 3 for a
    t-statistic of 3 - and each stat is paired with the figures its own label names.

    At a swing of 0.10: (2.80 x 0.10 / 0.05)^2 = 31.36 -> 31, (3.84 x 0.10 / 0.05)^2 = 58.98 ->
    59, (3.84 x 0.10 / 0.03)^2 = 163.84 -> 164. Dropping the power term gives 15/36/100; reading
    the swing off 2012-2019 instead gives 45/85/236; the two z values swapped would swap the
    first two.
    """
    reg, latest = X.load_registry(), _latest()
    lat = _mde_fixture(latest, reg, baseline_ic=BASELINE_IC)
    page = rp.build(reg, lat, X.summary_for_page(reg, latest), X.detectable, X.load_evaluations())
    assert STAT.findall(page) == [
        ("31", "months of record to show a monthly correlation of 0.05 at the usual 5% level"),
        ("59", "months for the same with a t-statistic of 3"),
        ("164", "months to show 0.03 with a t-statistic of 3"),
    ]


# --------------------------------------------------------------- the overlap (2026-10-29, 13:00)
# Claim ``research.pairing_overlap``. Found by the sweep in
# ``tests/test_claims_register.py`` section 5 and named before that in
# ``plan/claims-mutation-audit.md``: the paragraph states four figures and
# ``test_the_page_says_the_pairing_is_on_the_shared_stocks_and_states_the_universe_difference``
# pinned one of them (the baseline's stocks a month) plus the words around the rest.

NARROW_ID = "fcf-yield-only"


def _overlap_fixture(tmp_path, monkeypatch, *, baseline=440.0, narrow=400.0, decoy=430.0,
                     common=None, outside=None):
    """A controlled ``PER_CONFIG`` and ledger for the universe paragraph.

    ``decoy`` is a second alternative ranked *wider* than ``narrow``, so a page that
    took the first, the last or the widest alternative would name the wrong screen.
    ``outside`` is an overlap figure dated outside ``X.SAMPLE``; it must not move the
    mean, which is the "wrong record" mutation rows 89-105 found twice.
    """
    reg, latest = X.load_registry(), copy.deepcopy(_latest())
    assert NARROW_ID in latest and "equal-categories" in latest, "fixture ids left the ledger"
    per = {"configs": {
        "baseline": {"sample": {"months": 80, "mean_stocks": baseline}},
        NARROW_ID: {"sample": {"months": 80, "mean_stocks": narrow}},
        "equal-categories": {"sample": {"months": 80, "mean_stocks": decoy}},
    }}
    path = tmp_path / "per_config.json"
    path.write_text(json.dumps(per), encoding="utf-8")
    monkeypatch.setattr(rp, "PER_CONFIG", path)
    months = {"2020-01-31": common[0], "2020-02-29": common[1]} if common else {}
    if outside is not None:
        months["2019-12-31"] = outside            # before X.SAMPLE[0]
        months["2026-09-30"] = outside            # after X.SAMPLE[1]
    latest[NARROW_ID]["n_common_by_month"] = months
    page = rp.build(reg, latest, X.summary_for_page(reg, _latest()), X.detectable,
                    X.load_evaluations())
    return page[page.index("A weighting can only rank what it has enough data to score"):][:1200]


def test_the_universe_paragraph_names_the_narrowest_screen_and_both_its_own_figures(tmp_path, monkeypatch):
    """The two counts the sentence states: what the current weighting can rank, and what the
    *narrowest* alternative can. 440 and 400 against a decoy at 430 - so picking the widest
    alternative, or the first in the file, prints 430 and names Equal weight on every category.
    """
    para = _overlap_fixture(tmp_path, monkeypatch, common=[300.0, 300.0])
    assert 'ranked <span class="num">440</span> stocks a month on average' in para
    assert 'alternative, Free-cash-flow yield alone (within sector), <span class="num">400</span>.' in para
    assert "430" not in para and "Equal weight on every category" not in para


def test_the_overlap_is_the_mean_of_the_screens_own_monthly_counts_inside_the_record(tmp_path, monkeypatch):
    """"The two had N companies a month in the overlap" is the mean of that screen's
    ``n_common_by_month`` over ``X.SAMPLE`` - not its month count, not the screen's own universe,
    and not the baseline's.

    290 and 310 give 300. The two months dated outside the record carry 999 each: including them
    would print 650, and taking the maximum 999. 400 (the screen's universe) and 440 (the
    baseline's) are both present in the paragraph for other reasons, so this assertion pins the
    *overlap* position specifically.
    """
    para = _overlap_fixture(tmp_path, monkeypatch, common=[290.0, 310.0], outside=999.0)
    assert 'The two had <span class="num">300</span> companies a month in the overlap' in para
    assert "999" not in para and "650" not in para


def test_a_near_subset_says_which_side_the_pairing_holds_and_what_it_gives_up(tmp_path, monkeypatch):
    """The other branch, and the point of it: when the overlap is essentially the screen's own
    universe, the sentence says pairing holds the *baseline* to the smaller set, and states the
    stocks only the baseline can score - the baseline's universe minus the overlap.

    Overlap 396 of the screen's 400: 440 - 396 = 44. The screen's own 400 - 396 = 4 is the
    other subtraction available and prints as "4 a month are unique to it", so a swap of the
    two is visible. The narrower-screen clause must not claim fewer than one when four are.
    """
    para = _overlap_fixture(tmp_path, monkeypatch, common=[396.0, 396.0])
    assert '(<span class="num">4</span> a month are unique to it)' in para
    assert ('so pairing on the overlap holds the current weighting to that smaller set instead of '
            'crediting it with the <span class="num">44</span> only it can score.') in para
    assert "companies a month in the overlap" not in para
    assert "fewer than one a month is unique to it" not in para


def test_the_near_subset_branch_turns_at_ninety_nine_percent_of_the_screens_universe(tmp_path, monkeypatch):
    """The threshold itself, at and either side of it - the state that separates ``>=`` from ``>``.

    0.99 x 400 = 396. At 396 exactly the page takes the near-subset branch; at 395.9 it reports
    the overlap instead. Both branches are reachable, which is what makes the sentence a statement
    about the data rather than a fixed piece of prose.
    """
    at = _overlap_fixture(tmp_path, monkeypatch, common=[396.0, 396.0])
    assert "pairing on the overlap holds" in at and "in the overlap, and that" not in at
    below = _overlap_fixture(tmp_path, monkeypatch, common=[395.8, 396.0])
    assert "in the overlap, and that" in below and "pairing on the overlap holds" not in below
    above = _overlap_fixture(tmp_path, monkeypatch, common=[400.0, 400.0])
    assert "fewer than one a month is unique to it" in above


def test_the_paragraph_says_nothing_when_the_screens_months_are_missing(tmp_path, monkeypatch):
    """A row with no ``n_common_by_month`` must leave the overlap sentence out rather than print a
    mean of nothing - the universe counts still stand, because they come from the committed
    measurement and not from the ledger."""
    para = _overlap_fixture(tmp_path, monkeypatch, common=None)
    assert 'ranked <span class="num">440</span> stocks a month' in para
    assert "in the overlap" not in para and "unique to it" not in para


def test_the_share_preview_counts_the_alternatives_the_page_counts():
    """The meta and og descriptions said "26 pre-registered alternatives" (hardcoded) while the page's
    first paragraph said 27 from the ledger (2026-11-06). Both now read summary['alternatives']."""
    import re
    page = (ROOT / "research.html").read_text(encoding="utf-8")
    metas = re.findall(r'<meta (?:name="description"|property="og:description") content="[^"]*?(\d+) pre-registered alternatives', page)
    body = re.search(r"tests the screener's weighting, and (\d+) alternatives", page)
    assert len(metas) == 2 and body, (metas, body)
    assert set(metas) == {body.group(1)}, (metas, body.group(1))


def _verdict(lead_extended, change, lead_current=0.03043):
    e = next(u for u in X.load_universe_tests() if u["id"] == "only-size-extended")
    row = {"summary": {"lead_current": {"mean": lead_current}, "lead_extended": {"mean": lead_extended},
                       "change": {"mean": change}}}
    return X.universe_verdict(e, row)


def test_the_survivorship_test_is_reported_in_its_registered_one_sided_words():
    """Claim ``research.size_sentence``: once the registered universe test has a ledger row, the Size
    paragraph prints both leads from that row and the reading fixed before the rebuild - a fall is
    "consistent with survivorship and does not confirm it", never a confirmation - and says whether
    the registered prediction held. With no row it still says the rebuild is to come."""
    assert "queued" in rp.universe_sentence(None)
    fell = rp.universe_sentence(_verdict(0.00327, -0.02716), 5653)
    assert f'from <span class="num">{rp.num(0.03043)}</span> to <span class="num">{rp.num(0.00327)}</span>' in fell
    assert "consistent with survivorship and does not confirm it" in fell and "was wrong." in fell
    assert '<span class="num">5,653</span> company-months' in fell
    for bad in ("confirms", "confirmed", "proves", "is explained by"):
        assert bad not in fell.replace("does not confirm it", "")
    stayed = rp.universe_sentence(_verdict(0.025, -0.005))
    assert "rules survivorship out as the explanation" in stayed and "was wrong." in stayed
    between = rp.universe_sentence(_verdict(0.018, -0.012))
    assert "settles nothing" in between and "held." in between
    for s in (fell, stayed, between):
        assert "cannot be put back from free data" in s and "queued" not in s


def test_a_rerun_on_rebuilt_months_is_reported_beside_the_first_result_not_in_place_of_it(tmp_path):
    """research/2026-12-08-registrant-before-the-cik-column.md section 5: the survivorship test's result
    of 2026-12-03 keeps its reading, and a re-run after a rebuild is reported beside it. The page shows
    the latest row; when the first row's figures differ at the printed precision it states them, with
    both dates, and whether the reading is the same. Nothing is added when they agree."""
    first, now = _verdict(0.00327, -0.02716), _verdict(0.00448, -0.02677, lead_current=0.03126)
    said = rp.first_run_sentence(now, (first, "2026-12-03T23:17:23", "2026-12-08T14:30:00"))
    assert ('first run, on 2026-12-03, the two figures were <span class="num">+0.030</span> and '
            '<span class="num">+0.003</span>') in said.replace(rp.num(0.03043), "+0.030").replace(rp.num(0.00327), "+0.003")
    assert "most recently on 2026-12-08" in said and said.endswith("the reading is the same.")
    assert rp.first_run_sentence(now, (now, "2026-12-03", "2026-12-08")) == ""      # nothing moved
    assert rp.first_run_sentence(now, None) == ""
    other = rp.first_run_sentence(now, (_verdict(0.025, -0.005), "2026-12-03", "2026-12-08"))
    assert 'the reading then was "falsified"' in other
    assert said in rp.universe_sentence(now, 5653, None, (first, "2026-12-03T23:17:23", "2026-12-08T14:30:00"))
    # the ledger's earliest row of the test, not its latest
    led = tmp_path / "ledger.jsonl"
    led.write_text("\n".join(json.dumps(r) for r in (
        {"id": "x", "run_at": "1"}, {"id": "t", "run_at": "2"}, {"id": "t", "run_at": "3"})), encoding="utf-8")
    assert rp.first_run("t", led)["run_at"] == "2" and rp.first_run("nope", led) is None


def test_the_committed_page_prints_the_ledgers_own_survivorship_reading():
    latest = _latest()
    row = latest.get("only-size-extended")
    if not row:
        pytest.skip("MISSING DATA: the registered universe test has no ledger row yet")
    e = next(u for u in X.load_universe_tests() if u["id"] == "only-size-extended")
    added = row["only_rows_were_added"]["added_rows"]
    first = rp.first_run(e["id"])
    said = rp.universe_sentence(X.universe_verdict(e, row, latest), added, rp.second_read(e["id"], added),
                                (X.universe_verdict(e, first), first["run_at"], row["run_at"]))
    page = rp.PAGE.read_text(encoding="utf-8")
    reg = X.load_registry()
    built = rp.build(reg, latest, X.summary_for_page(reg, latest), X.detectable, X.load_evaluations())
    top_is_size = "shows the largest 2012&ndash;2019 difference" in built and "Survivorship could explain it" in built
    if top_is_size:
        assert said in page and "that rebuild is queued" not in page


def test_the_second_reading_of_the_rows_put_back_is_stated_beside_the_result():
    """Claim ``research.size_sentence`` (2026-12-04): a second reader found some of the company-months
    the survivorship test put back flawed. The page says how many, of which kind, and that the test
    was not run again without them - from the committed measurement, and only when that measurement
    is of this test and of this many rows."""
    r = json.loads(rp.SECOND_READ.read_text(encoding="utf-8"))
    kinds = [k for k, _ in rp.SECOND_READ_FLAWS]
    assert r["flawed_rows"] == sum(r[k]["rows"] for k in kinds) > 0
    for k in kinds:
        assert r[k]["rows"] == sum(s["rows"] for s in r[k]["symbols"].values())
    assert r["rerun_without_them"] is False
    said = rp.second_read_sentence(r)
    assert f'found <span class="num">{r["flawed_rows"]:,}</span> of them flawed' in said
    for k, words in rp.SECOND_READ_FLAWS:
        if r[k]["rows"]:      # a kind the build no longer has is left out (see the test below)
            assert f'<span class="num">{r[k]["rows"]:,}</span> {words}' in said
    assert "was not run again without them" in said and "fixed before the result" in said
    # nothing to say: no reading, or a reading that found nothing
    assert rp.second_read_sentence(None) == "" and rp.second_read_sentence({**r, "flawed_rows": 0}) == ""
    # a kind with no rows is left out, not printed as zero
    one = {**r, "priced_on_another_share_class": {"rows": 0, "symbols": {}}}
    assert "another share class" not in rp.second_read_sentence(one)
    # a reading of another test, or of another build's row count, is not printed against this one
    assert rp.second_read(r["experiment"], r["added_rows"]) == r
    assert rp.second_read("some-other-test", r["added_rows"]) is None
    assert rp.second_read(r["experiment"], r["added_rows"] + 1) is None
    v = _verdict(0.00327, -0.02716)
    with_it = rp.universe_sentence(v, r["added_rows"], r)
    assert said in with_it and with_it.index(said) < with_it.index("cannot be put back from free data")
    assert said not in rp.universe_sentence(v, r["added_rows"])


def test_duplicates_an_earlier_reading_counted_are_accounted_for_not_dropped(tmp_path):
    """2026-12-08: the registrant rule stopped the current months scoring CB and JCI on ACE's and
    Tyco's filings, so the 56 put-back rows the 2026-12-04 reading called duplicates are not any more.
    The page says so from the two committed readings, rather than letting the count fall silently."""
    earlier = {DUP: {"rows": 56, "symbols": {"ACE": {"as": "CB", "rows": 28}, "TYC": {"as": "JCI", "rows": 28}}}}
    (tmp_path / "e.json").write_text(json.dumps(earlier), encoding="utf-8")
    now = {"as_of": "2026-12-08", "earlier_reading": "e.json", DUP: {"rows": 0, "symbols": {}}}
    said = rp.resolved_duplicates_sentence(now, tmp_path)
    assert '<span class="num">56</span> rows of ACE and TYC as duplicates of CB and JCI' in said
    assert "stopped being duplicates on 2026-12-08" in said
    assert rp.resolved_duplicates_sentence({**now, DUP: earlier[DUP]}, tmp_path) == ""   # nothing changed
    assert rp.resolved_duplicates_sentence({DUP: {"rows": 0, "symbols": {}}}, tmp_path) == ""  # no earlier one
    # the committed reading: whatever the earlier one counted and this one does not is stated on the page
    r = json.loads(rp.SECOND_READ.read_text(encoding="utf-8"))
    e = json.loads((rp.SECOND_READ.parent / r["earlier_reading"]).read_text(encoding="utf-8"))
    gone = sum(d["rows"] for s, d in e[DUP]["symbols"].items() if s not in r[DUP]["symbols"])
    assert (f'<span class="num">{gone:,}</span> rows' in rp.second_read_sentence(r)) == bool(gone)


DUP = "already_present_under_a_later_symbol"


def test_the_second_reading_is_of_the_ledgers_own_row():
    """The measurement counts the rows it looked at; the page prints it only against a ledger row of
    the same count. If a rebuild changes the count, this fails and the reading is redone."""
    latest = _latest()
    row = latest.get("only-size-extended")
    if not row:
        pytest.skip("MISSING DATA: the registered universe test has no ledger row yet")
    r = json.loads(rp.SECOND_READ.read_text(encoding="utf-8"))
    assert r["experiment"] == "only-size-extended"
    assert r["added_rows"] == row["only_rows_were_added"]["added_rows"]
    assert rp.second_read_sentence(r) in rp.PAGE.read_text(encoding="utf-8")

