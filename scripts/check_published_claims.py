#!/usr/bin/env python3
"""Check the claims in the artifacts the data loop is about to publish.

Why this exists
---------------
The 2026-10-02 retrospective compared the two runners against each other, as
``prompts/retrospective.md`` section 1 instructs, and found that **ship gate 1
has no counterpart on the path that publishes most often.**

``nightly-screener.ps1`` runs the full suite before it will merge anything.
``data-run.ps1`` runs **no tests at all**, and it publishes to the live GitHub
Pages site five mornings a week - including ``SCREENER_OVERVIEW.md``, the public
methodology page, which ``run_screener.py`` step 11 regenerates on every full
run.

That is not hypothetical. On **2026-09-28** the 02:00 data run (``2e08f62``)
regenerated the overview, reverted the four corrections the 2026-09-25 session
had shipped, and pushed them to the public site - including a fetch-failure rate
the same session had measured at 0 of 9,036 and the page put at "10-25% of
tickers". Measured by this retrospective at that exact commit:
``pytest tests/test_overview_claims.py`` reports **12 failed, 2 passed in
0.36s**. The evidence to refuse that publish was already in the repository; the
loop doing the publishing simply never asked.

It also left the tree red, so the next code session's gate 1 failed at baseline
and the 09-28 session spent its research day on repair instead.

What is in scope
----------------
A test module belongs in this gate when both hold:

1. It asserts a property of a file in ``data-run.ps1``'s ``$DataArtifacts``
   that is **regenerated on every full run** (``PUBLISHED_ARTIFACTS`` below),
   either by reading the artifact or by asserting against the generator that
   writes it (rule 10: assert against the generator, not the committed file).
2. It needs no network, no git sandbox, no PowerShell and no concurrency, so it
   cannot flake inside an unattended loop.

Deliberately **not** the whole suite, which takes 124s against this subset's
~90s and, more importantly, would mean one unrelated red test stops *both*
loops. A red ``main`` already blocks the code loop from merging; it must not
also stop the data loop accumulating evidence. The subset is scoped to failures
that mean *this publish* is unsafe.

Membership is derived, not listed - 2026-10-16
----------------------------------------------
The 2026-10-16 retrospective found the gate had the same defect it was built to
fix, one level up. ``claims.py`` registers every sentence the site makes about
how a number is computed together with ``checked_by`` - the tests that make it
true. **Fifteen of those modules, holding 64 claim checks, were not in this
gate**, so the loop that publishes the page five mornings a week did not run the
evidence this project had already written down for it. All eight ``context.*``
claims were in that set: the context payload was split into its own file on
2026-10-08 and nothing guarding published artifacts was widened for it.

A hand-kept list of modules goes stale the moment someone registers a claim. So
``module_paths()`` is now the union of:

* ``MODULES`` - curated entries, each carrying a stated reason. Several are
  named by a claim too; the ones that are not (deleted surfaces, the overview
  generator, the weighting disclosure) are why this list still exists;
* ``claim_check_modules()`` - **every** module ``claims.py`` names in a
  ``checked_by``, derived at run time.

A registered claim whose check this gate never runs is now impossible by
construction. The browser modules are in the derived set on purpose: they are
the data loop's missing counterpart to ``scripts/rehearse_publish.py``, which
only the code loop has, and they check the page *as regenerated* rather than as
committed. They skip loudly where Playwright or Chromium is absent, so they
cannot jam the loop.

Exit codes - the runner distinguishes all three:
    0  every claim holds; safe to publish
    1  a claim fails; the artifacts about to be published are wrong
    3  pytest could not be run at all (not a verdict - the runner warns and
       continues, mirroring the ``node --check`` fallback added 2026-09-18, so a
       machine without pytest cannot jam an unattended loop)

Usage:
    python scripts/check_published_claims.py
    python scripts/check_published_claims.py --list
"""

from __future__ import annotations

import argparse
import importlib.util
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# The generated artifacts this gate speaks for. Kept in step with
# data-run.ps1's $DataArtifacts, narrowed to the ones a run rewrites.
#
# dashboard_context.js was missing here from the 2026-10-08 split until
# 2026-10-16: the context layer became a second published payload file and
# neither this scope nor either runner's parse check was widened for it.
PUBLISHED_ARTIFACTS = (
    "SCREENER_OVERVIEW.md",
    "index.html",
    "dashboard.html",
    "dashboard_data.js",
    "dashboard_context.js",
    # The third payload file, 2026-11-08: the sheet-only company prose, split off so first
    # paint does not carry it. Added here in the same commit that created it, which is the
    # lesson of the eight days dashboard_context.js was published unguarded.
    "dashboard_detail.js",
    # One detail shard per bucket since 2026-12-24 (plan/universe-expansion.md phase 1, step 3),
    # named here by the pattern data-run.ps1 stages, in the same commit that created them.
    "dashboard_detail_*.js",
    # The second opinion's payload, 2026-12-31: named in the commit that created the file.
    "dashboard_second_opinion.js",
    "README.md",
)

# The modules, with why each one is here. tests/test_published_claims_gate.py
# pins this list and fails if a module asserting on SCREENER_OVERVIEW.md is
# added to tests/ without being added here - that is the exact class of the
# 2026-09-28 regression.
MODULES: tuple[tuple[str, str], ...] = (
    ("tests/test_claims_register.py",
     "every computational claim on the site is registered, checked, and not "
     "one of the false statements fixed on 2026-10-07"),
    ("tests/test_calculation_reproducibility.py",
     "every published category score and composite rebuilds from the published "
     "weights - the page's arithmetic adds up"),
    ("tests/test_metric_lineage.py",
     "every metric equation shown on the page rebuilds from the inputs shown beside it"),
    ("tests/test_overview_claims.py",
     "the published overview and index.html state the configured weights"),
    ("tests/test_overview_is_generated.py",
     "the committed overview equals the generator's output"),
    ("tests/test_weighting_disclosure.py",
     "the page names the portfolio weighting scheme config actually sets"),
    ("tests/test_weight_transparency.py",
     "published per-category contributions sum to the composite"),
    ("tests/test_size_tilt_is_documented_truthfully.py",
     "the size tilt is described as what the code does"),
    ("tests/test_risk_category_independence.py",
     "the risk category's documented construction matches the code"),
    # Added 2026-10-13. All four assert on the methodology page's text *through the
    # generator* rather than through the committed file, which is the better way
    # (rule 10) and was the one the gate's membership tripwire could not see. 83
    # tests, 12.9s measured.
    ("tests/test_filing_check_in_the_drilldown.py",
     "the methodology page and the drilldown say what is checked against the SEC filings, and what is not"),
    ("tests/test_growth_category.py",
     "the Growth section's claims hold for the run being published - that the "
     "ranking taken whole is close to growth-neutral, which is why the weight "
     "was kept on 2026-10-13"),
    ("tests/test_large_company_evidence.py",
     "the large-company value and momentum figures on the page match the lab's data"),
    # Added 2026-10-26: the Revisions category's independence budget, measured on the run
    # being published. Here rather than left to the code loop because the figure it holds is
    # a property of the scored table a data run rewrites every morning.
    ("tests/test_revisions_momentum_budget.py",
     "the run being published has not spent more of the Revisions category's independence "
     "against Momentum than the SS8.4 bar allows"),
    ("tests/test_momentum_panic_rule.py",
     "the page describes the momentum regime rule the engine actually applies"),
    # Added 2026-10-30 (retrospective). The first artifact in $DataArtifacts that is not page
    # text: this module's last test is a tripwire on the *real* committed evidence files this
    # loop appends to every weekday - improvement/dispersion_history.csv, improvement/snapshots/
    # and factor_vol_history.csv. Membership here is derived from claims.py, and claims.py
    # registers published *sentences*, so an evidence file carries no claim and nothing could
    # bring it in. Two reasons it has to be a gate rather than a report: factor_vol_history.csv
    # is read by factor_engine.adjust_momentum_weight, so a duplicated row changes the *next*
    # run's momentum weight - a methodology change with no changelog entry, which rule 3 forbids;
    # and check_run_health discards a run whose dispersion is 20% below the trailing median of
    # dispersion_history.csv, so a double-counted day moves this gate stack's own bar. Both files
    # are written during the run (run_screener.py step calling record_run_snapshot, and
    # factor_engine) and so are on disk before any gate here. 11 tests, 1.5s, offline.
    ("tests/test_one_observation_per_run_date.py",
     "the evidence files this run appended to still hold one row and one snapshot per run "
     "date - the one that feeds the next run's momentum weight included"),
    # Added 2026-10-15: the point-in-time limitation quotes the measured look-ahead from its JSON.
    ("tests/test_pit_record.py",
     "the page's look-ahead figure is the 2026-10-15 measurement, and the rebuild sets no weight"),
    # Added 2026-10-15 (night): the page quotes what the research engine found, from its summary.
    ("tests/test_v2_experiments.py",
     "the page's statement of the research engine's result matches the engine's published summary"),
    # Added 2026-10-16: the page is typeset in one pass; this keeps em dashes and hyphen-dashes off it.
    ("tests/test_overview_typesetting.py",
     "the methodology page publishes one dash and a true minus, with code left alone"),
    ("tests/test_factor_lab.py",
     "the page's 'Rerun the research' paragraph matches the experiments that exist, "
     "and the lab's scorecard carries the screener's own weights"),
    # Added 2026-10-16: the Piotroski paragraph is built from the weight tables, and every
    # published table is one some stock is scored with.
    ("tests/test_piotroski_conditional.py",
     "the page states the Piotroski split the engine applies, and publishes no weight table "
     "that applies to no stock"),
    ("tests/test_engine_lists_are_derived.py",
     "the page's Metric Coverage figure is the engine's per-stock coverage averaged"),
    ("tests/test_stock_summary.py",
     "no baked summary carries advice language"),
    ("tests/test_dashboard_surfaces.py",
     "deleted surfaces and payload keys stay deleted"),
    # Added 2026-10-19: the Track record panel's sentences against track_record.build - entry
    # timing read from each run's own prices, turnover and break-even cost by hand arithmetic,
    # the coin-toss and standard-error figures, and the nine corrected sentences.
    ("tests/test_track_record_claims.py",
     "the Track record panel says what track_record.build computes, and no more"),
    # Added 2026-10-19: the methodology page's computational sentences against the code - ROIC's
    # invested capital rebuilt from the published inputs, the cache window, the coverage bars,
    # the alerts, the weight tables, the percentile and trap rules, and the workbook's sheets.
    # Added 2026-10-22 (screener-bot ROADMAP 1.9): the trading bot reads dashboard_data.js as
    # Pages serves it and refuses to trade when a field it needs is missing - so a run that drops
    # one does not break this site, it silently stops the bot. The loop that publishes the payload
    # five mornings a week now checks the contract before it does.
    ("tests/test_bot_payload_contract.py",
     "every field the trading bot reads from dashboard_data.js is still published, in the "
     "shape it reads"),
    ("tests/test_input_gates.py",
     "the payload carries each price's NYSE session and the run's methodology version, which the "
     "health check's 2026-10-22 gates read, and those gates refuse what they were built to refuse"),
    # signals.json is written by this very run, after these gates, and is the only ranking the
    # bot may trade (2026-10-24). The page keeps being published by both loops; this file is
    # what says a gate stack accepted it, so the loop that writes it checks it first.
    ("tests/test_tradable_signals.py",
     "signals.json is written only after every gate and only by this loop, carries the top 40 "
     "by rank, and the code loop never stages it"),
    ("tests/test_run_fingerprint.py",
     "the payload names the run, the commit and the raw fetch it was computed from, and never "
     "borrows a neighbouring run's identity"),
    ("tests/test_run_archive.py",
     "the published run's raw fetch is kept outside the pruned tree and verified against the "
     "hash the payload publishes"),
    ("tests/test_methodology_claims_audit.py",
     "every formula, threshold, window and rule the methodology page states is the one the code "
     "applies (research/2026-10-19-methodology-claims-audit.md)"),
    # Added 2026-10-27 (round 2 docs pass): the page now opens on a summary, how to use it and
    # what it cannot do, then a glossary - and its one-line verdict on history is read from the
    # research engine's summary. test_overview_reading_order is in through its claims as well.
    ("tests/test_overview_reading_order.py",
     "the methodology page opens on its summary and limits, every list renders as a list, its "
     "pointers land on the right limitation, and its summary and glossary say what the engine does"),
    ("tests/test_readme_front_door.py",
     "the README's weights, metric counts, flags, sheets and history sentence are the code's"),
)

PYTEST_MISSING = 3

# A claim's check belongs in this gate unless it breaks scope rule 2 above -
# network, a git sandbox, PowerShell or concurrency. Empty today: all fifteen
# modules added on 2026-10-16 were measured running offline (392 tests, 48s;
# the two browser modules a further 26 tests in 26s, skipping loudly where
# Chromium is absent). It exists so that a future claim whose check genuinely
# cannot run unattended has a named, printed place to go rather than being
# dropped from the register's reach silently. Keep the reason specific.
EXCLUDED: dict[str, str] = {}

# Exit code for "only presentation checks failed": the numbers, the payload contract and every
# sentence's arithmetic passed, and what failed is how the page lays out. data-run.ps1 publishes
# on it with a WARN and an ATTENTION line in the brief (owner decision, 2026-11-19).
PRESENTATION_ONLY = 6

# Checks of layout - phone fit, overflow, tap-target size, first-paint budgets - whose failure
# says the page *looks* wrong, never that a number on it is wrong. Named and printed every run,
# like EXCLUDED; the reason is the owner's 2026-11-19 decision on the fresh-eyes review
# (research/2026-11-19-fresh-eyes-review.md finding 3): from 2026-11-02 to 11-19 this gate refused
# 9 runs and at most 2 were a wrong number or sentence, while four weekdays never published - and
# a refused run costs a day of evidence and leaves the trading bot's input a day stale. They still
# run, still fail loudly, and still go red in gate 1 for the code loop; they no longer discard data.
# Add a test here only if its failure cannot mean a wrong number, rank or sentence.
PRESENTATION: dict[str, str] = {
    "tests/test_page_fourth_pass.py::test_phone_side_by_side_fits_three_and_four_stocks":
        "refused 2026-11-12: compare columns on a phone",
    "tests/test_page_fourth_pass.py::test_phone_weighting_select_shows_its_whole_label": "phone fit",
    "tests/test_page_fourth_pass.py::test_every_column_fits_and_the_spacers_span_only_shown_columns": "column fit",
    "tests/test_page_fourth_pass.py::test_phone_flag_never_shares_the_name_s_line_and_both_flags_fit": "phone fit",
    "tests/test_page_fourth_pass.py::test_phone_menu_steps_aside_while_scrolling_down_and_returns_on_the_way_up": "menu motion",
    "tests/test_club_readiness.py::test_two_stocks_side_by_side_fit_a_phone": "phone fit",
    "tests/test_club_readiness.py::test_the_phone_menu_stays_out_of_the_sheet_and_the_tray": "phone layering",
    "tests/test_dashboard_browser.py::test_first_paint_is_not_dominated_by_the_rankings_table": "paint budget",
    "tests/test_dashboard_browser.py::test_phone_has_no_horizontal_page_scroll": "phone overflow",
    "tests/test_dashboard_browser.py::test_phone_kpis_have_no_orphan_card": "phone grid",
    "tests/test_dashboard_browser.py::test_phone_table_rows_are_cards_of_a_fixed_height": "phone row height",
    "tests/test_dashboard_browser.py::test_sort_to_paint_is_fast": "speed budget",
    "tests/test_dashboard_navigation.py::test_phone_compare_and_sheet_do_not_scroll_the_page_sideways": "phone overflow",
    "tests/test_factor_lab.py::test_on_a_phone_no_table_slides_sideways": "phone overflow",
    "tests/test_lab_reading_and_access.py::test_on_a_phone_every_control_is_at_least_44_px_tall": "tap targets",
    "tests/test_lab_reading_and_access.py::test_on_a_phone_an_equation_wraps_instead_of_scrolling_sideways": "phone overflow",
    "tests/test_lab_reading_and_access.py::test_on_a_phone_the_overview_scans_as_a_list_with_every_experiment_on_it":
        "refused 2026-11-06: the lab overview's phone height budget",
    "tests/test_lab_reading_and_access.py::test_the_height_the_card_bound_reads_waits_for_the_page_and_sees_a_taller_card": "phone height",
    "tests/test_lab_reading_and_access.py::test_on_a_phone_the_hero_figures_sit_beside_their_labels": "phone layout",
    "tests/test_lab_reading_and_access.py::test_on_a_phone_the_153_factors_chart_is_a_row_per_theme_and_no_label_runs_into_another": "label overlap",
    "tests/test_research_page.py::test_on_a_phone_its_controls_are_44_px_and_on_paper_it_is_ink": "tap targets, print",
    "tests/test_special_item_note.py::test_a_long_filing_tag_can_wrap": "wrapping",
}


# Skips that say a whole layer did not run. 38 browser modules (~886 tests) skip loudly when
# Playwright or Chromium is missing, and pytest still exits 0 - so a lost browser would pass this
# gate on half its checks with nothing in the brief (2026-11-19 review, finding 8). Not a verdict:
# the node/pytest fallback precedent; an ATTENTION line the brief carries. Normal runs skip 1.
SKIP_ATTENTION = 10


def _warn_on_skips(line: str) -> int:
    m = re.search(r"(\d+) skipped", line or "")
    n = int(m.group(1)) if m else 0
    if n > SKIP_ATTENTION:
        print(f"ATTENTION - {n} published-claim checks were SKIPPED (the line is {SKIP_ATTENTION}); "
              f"usually Playwright or Chromium is missing, so the page's browser checks did not run")
    return n


def failed_nodeids(lines: list[str]) -> list[str]:
    """The test ids pytest reported FAILED or ERROR, parameters stripped."""
    out = []
    for ln in lines:
        if ln.startswith(("FAILED ", "ERROR ")):
            node = ln.split(" ", 1)[1].split(" - ", 1)[0].strip()
            out.append(node.split("[", 1)[0])
    return out


def presentation_only(lines: list[str]) -> bool:
    """True when pytest reported failures and every one is a named PRESENTATION check."""
    ids = failed_nodeids(lines)
    return bool(ids) and all(i in PRESENTATION for i in ids)


def claim_check_modules() -> tuple[str, ...]:
    """Every test module ``claims.py`` names as the check for a published claim.

    Derived rather than listed, because a hand-kept list goes stale the moment a
    claim is registered - which is exactly what happened between 2026-10-02 and
    2026-10-16 (see the module docstring). Raises if the register cannot be
    read; ``run()`` turns that into a refusal, never into a pass.
    """
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import claims  # noqa: PLC0415 - imported here so --list works without it on PATH

    mods: set[str] = set()
    for claim in claims.CLAIMS:
        for ref in claim.checked_by or ():
            mod = ref.split("::")[0]
            if mod.startswith("tests/") and mod not in EXCLUDED:
                mods.add(mod)
    return tuple(sorted(mods))


def module_paths() -> list[str]:
    """The curated list plus every module the claims register points at."""
    seen = []
    for mod in [m for m, _ in MODULES] + list(claim_check_modules()):
        if mod not in seen and mod not in EXCLUDED:
            seen.append(mod)
    return seen


def missing_modules() -> list[str]:
    return [m for m in module_paths() if not (ROOT / m).exists()]


# Parallel since 2026-10-26, where pytest-xdist is importable (2:45 serially for ~1,445 tests
# at 02:00 against this script's own 600 s timeout). Same modules, same flags, same exit codes;
# only `-n auto` is added. Without xdist the command is byte for byte the serial one this gate
# always ran, and pytest exit 3/4 from a parallel run (xdist could not run the modules - not a
# verdict) reruns it serially. scripts/run_tests.py applies the same rule to gate 1.
XDIST_WORKERS = "auto"
XDIST_NOT_A_VERDICT = (3, 4)


def xdist_available() -> bool:
    try:
        return importlib.util.find_spec("xdist") is not None
    except (ImportError, ValueError):
        return False


def pytest_command(parallel: bool) -> list[str]:
    cmd = [sys.executable, "-m", "pytest", *module_paths(),
           "-q", "--no-header", "-p", "no:cacheprovider"]
    return cmd + ["-n", XDIST_WORKERS] if parallel else cmd


# pytest's own result line: "1781 passed, 3 skipped in 120.53s (0:02:00)". stderr is appended
# after stdout, so the last line printed is not necessarily pytest's - on 2026-10-29 the gate
# logged "PASS (ConnectionAbortedError: [WinError 10053] ...)", a browser test's teardown noise,
# on a run whose checks had all passed (pytest exit 0). The verdict was always the exit code;
# this is only what the log says about it.
RESULT_LINE = re.compile(r"\b\d+ (passed|failed|errors?|skipped|xfailed|xpassed|deselected)\b.* in [\d.]+s")


def result_line(stdout: str, stderr: str = "") -> str:
    """The line in which pytest reports its count, or the last line printed if it gave none."""
    for ln in reversed((stdout or "").splitlines()):
        if RESULT_LINE.search(ln):
            return ln.strip().strip("=").strip()
    tail = [ln for ln in ((stdout or "") + (stderr or "")).splitlines() if ln.strip()]
    return tail[-1] if tail else "no output"


# Where a failed run's whole pytest output goes (2026-12-25 retrospective). The gate printed only
# the FAILED lines, so on 2026-12-19 and 2026-12-24 a test_page_shell failure inside this gate -
# once holding back a branch - was written up as "an unreproduced flake, cause unknown": the
# traceback that said why had been thrown away. gitignored; never part of the verdict.
TRANSCRIPT_DIR = ROOT / "logs" / "published-claims"


def save_transcript(out: str) -> str | None:
    """Write the full output of a failed run; return its path, or None if it could not be written."""
    try:
        TRANSCRIPT_DIR.mkdir(parents=True, exist_ok=True)
        path = TRANSCRIPT_DIR / f"fail-{time.strftime('%Y%m%d_%H%M%S')}.txt"
        path.write_text(out, encoding="utf-8")
        return str(path)
    except OSError:
        return None


def run(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Verify the claims in the artifacts about to be published.")
    ap.add_argument("--list", action="store_true", help="print the modules and exit")
    args = ap.parse_args(argv)

    # A register that cannot be read is not "nothing to check": every claim's
    # evidence would silently leave the gate. Refuse, loudly.
    try:
        derived = claim_check_modules()
    except Exception as exc:  # noqa: BLE001 - any failure here means refuse
        print(f"PUBLISHED CLAIMS: cannot read the claims register ({exc!r}) - "
              "refusing to publish rather than checking a shrunken gate.")
        return 1

    if args.list:
        curated = {m for m, _ in MODULES}
        for mod, why in MODULES:
            print(f"{mod}\t{why}")
        for mod in derived:
            if mod not in curated:
                print(f"{mod}\tnamed by claims.py as the check for a published claim")
        for mod, why in sorted(EXCLUDED.items()):
            print(f"{mod}\tEXCLUDED: {why}")
        return 0

    if EXCLUDED:
        # No silent caps: say what is not being checked, every run.
        for mod, why in sorted(EXCLUDED.items()):
            print(f"PUBLISHED CLAIMS: not checking {mod} - {why}")

    absent = missing_modules()
    if absent:
        # A renamed or deleted module must not silently shrink the gate.
        print("PUBLISHED CLAIMS: cannot run - these modules are missing: "
              + ", ".join(absent))
        print("Update scripts/check_published_claims.py MODULES, or restore them.")
        return 1

    parallel = xdist_available()
    try:
        proc = subprocess.run(pytest_command(parallel), cwd=ROOT, capture_output=True,
                              text=True, timeout=600)
        if parallel and proc.returncode in XDIST_NOT_A_VERDICT:
            # xdist itself could not run the modules - not a verdict on any claim. The serial
            # command this gate ran before 2026-10-26 decides instead; a plugin problem must
            # never be what refuses (or passes) a publish.
            print(f"PUBLISHED CLAIMS: the parallel run did not run the checks (pytest exit "
                  f"{proc.returncode}) - rerunning serially.")
            parallel = False
            proc = subprocess.run(pytest_command(False), cwd=ROOT, capture_output=True,
                                  text=True, timeout=600)
    except FileNotFoundError:
        print("PUBLISHED CLAIMS: pytest is not available - claims NOT checked.")
        return PYTEST_MISSING
    except subprocess.TimeoutExpired as exc:
        # A run that started and never finished is not "pytest unavailable". Before 2026-11-19 it
        # fell into the branch below and returned PYTEST_MISSING, which data-run.ps1 reads as
        # "WARN and publish" - so a page that hung a browser test (a script that never settles,
        # say) would have been published with `published_claims=warn` in signals.json. The modules
        # run in ~160 s against a 600 s limit, so a timeout is a symptom, and the 18:00 retry is
        # there for a transient one. research/2026-11-19-fresh-eyes-review.md, finding 6.
        print(f"PUBLISHED CLAIMS: the checks did not finish within {exc.timeout:.0f}s - "
              f"refusing rather than publishing an unchecked page.")
        return 1
    except subprocess.SubprocessError as exc:
        print(f"PUBLISHED CLAIMS: could not run pytest ({exc}) - claims NOT checked.")
        return PYTEST_MISSING

    out = (proc.stdout or "") + (proc.stderr or "")
    tail = [ln for ln in out.splitlines() if ln.strip()]

    # pytest exits 4 on usage error and 5 when it collected nothing. Neither is
    # a verdict on the artifacts, and treating them as "safe to publish" is how
    # a gate quietly stops gating.
    if proc.returncode in (4, 5):
        print(f"PUBLISHED CLAIMS: pytest collected nothing or was misinvoked "
              f"(exit {proc.returncode}) - claims NOT checked.")
        for ln in tail[-5:]:
            print(f"    {ln}")
        return 1

    mode = f"parallel, -n {XDIST_WORKERS}" if parallel else "serial"
    if proc.returncode == 0:
        print(f"PUBLISHED CLAIMS: PASS ({result_line(proc.stdout, proc.stderr)}) [{mode}]")
        _warn_on_skips(result_line(proc.stdout, proc.stderr))
        return 0

    if proc.returncode == 1 and presentation_only(tail):
        print(f"PUBLISHED CLAIMS: PRESENTATION ONLY ({result_line(proc.stdout, proc.stderr)}) "
              f"[{mode}] - every number and sentence check passed; these layout checks failed:")
        for ln in [ln for ln in tail if ln.startswith(("FAILED", "ERROR"))][-12:]:
            print(f"    {ln}")
        _say_transcript(out)
        return PRESENTATION_ONLY

    print(f"PUBLISHED CLAIMS: FAIL (pytest exit {proc.returncode}) [{mode}]")
    for ln in [ln for ln in tail if ln.startswith("FAILED") or ln.startswith("ERROR")][-12:]:
        print(f"    {ln}")
    if tail:
        print(f"    {result_line(proc.stdout, proc.stderr)}")
    _say_transcript(out)
    return 1


def _say_transcript(out: str) -> None:
    path = save_transcript(out)
    print(f"    full output (tracebacks): {path}" if path
          else "    full output could not be saved (the verdict above stands)")


if __name__ == "__main__":
    sys.exit(run())
