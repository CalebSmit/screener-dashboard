"""The data loop checks the claims in what it is about to publish.

WHY THIS FILE EXISTS - 2026-10-02 retrospective.

`prompts/retrospective.md` section 1 says to compare the two runners against
each other, because "where one is stricter than the other about the same
artifact, the weaker one is usually the bug, and it is usually the one that
publishes more often". Ship gate 1 - the full test suite - is the clearest case
left: `nightly-screener.ps1` runs it before it will merge anything, and
`data-run.ps1` ran **no tests at all** while publishing to the live GitHub Pages
site five mornings a week.

The failure is documented, not hypothetical. On 2026-09-28 the 02:00 data run
(`2e08f62`) regenerated the public methodology page, reverted the four
corrections the 2026-09-25 session had shipped, and published them - including a
fetch-failure rate that session had measured at 0 of 9,036 and the page put at
"10-25% of tickers". Measured at that exact commit by this retrospective:

    pytest tests/test_overview_claims.py   ->  12 failed, 2 passed in 0.36s

The evidence to refuse that publish was already committed. The loop doing the
publishing never asked for it.

Three properties these tests exist to keep, all of them deliberate:

* **Narrow, not the whole suite.** The subset is ~15s against the suite's 124s,
  and more importantly a red `main` already stops the code loop from merging. It
  must not also stop the data loop accumulating evidence, so the gate is scoped
  to failures that mean *this publish* is unsafe.
* **A failure discards the run**, exactly like every gate above it in
  `data-run.ps1`. The live site keeps the last good version. Warning and
  publishing anyway would reproduce 2026-09-28 with a log line attached.
* **A missing pytest warns and continues** (exit 3), the `node --check` fallback
  precedent from 2026-09-18. A gate that can only fail closed jams an unattended
  loop, and a jammed loop costs days of evidence.
"""

import importlib.util
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
DATA_RUNNER = ROOT / "scripts" / "data-run.ps1"
CODE_RUNNER = ROOT / "scripts" / "nightly-screener.ps1"
GATE = ROOT / "scripts" / "check_published_claims.py"


def _load_gate():
    spec = importlib.util.spec_from_file_location("check_published_claims", GATE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


gate = _load_gate()


def _source(path):
    return path.read_text(encoding="utf-8-sig")


def _code(path):
    """Script source with comments stripped, so assertions cannot match prose."""
    text = _source(path)
    text = re.sub(r"<#.*?#>", "", text, flags=re.S)
    return re.sub(r"(?m)#.*$", "", text)


class _Proc:
    def __init__(self, returncode, stdout="", stderr=""):
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


# ---------------------------------------------------------------------------
# The module list. A gate that quietly shrinks is worse than no gate.
# ---------------------------------------------------------------------------


def test_every_listed_module_exists():
    assert gate.missing_modules() == [], (
        "scripts/check_published_claims.py names test modules that are not there"
    )


def test_every_module_carries_a_reason():
    for mod, why in gate.MODULES:
        assert why.strip(), f"{mod} is in the gate with no stated reason"


def test_the_listed_modules_collect():
    """Catches a renamed test class or a module that no longer imports."""
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", *gate.module_paths(),
         "--collect-only", "-q", "--no-header", "-p", "no:cacheprovider"],
        cwd=ROOT, capture_output=True, text=True, timeout=300,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "test" in proc.stdout


def test_a_missing_module_fails_the_gate_rather_than_passing_it(monkeypatch, capsys):
    monkeypatch.setattr(gate, "MODULES", (("tests/test_does_not_exist.py", "x"),))
    assert gate.run([]) == 1
    assert "missing" in capsys.readouterr().out.lower()


def test_list_prints_every_module(capsys):
    assert gate.run(["--list"]) == 0
    out = capsys.readouterr().out
    for mod, _ in gate.MODULES:
        assert mod in out


# ---------------------------------------------------------------------------
# Membership tripwire. The 2026-09-28 regression was specifically a false claim
# in SCREENER_OVERVIEW.md, so a test asserting on that file must be in the gate.
#
# Widened 2026-10-13. The detector looked only for the committed file's name,
# but rule 10's own lesson is that the *better* way to assert on the methodology
# page is to call the generator - a test reading the committed artifact passes on
# a hand-edit and says nothing about what the next run publishes. So the better
# way was exactly the way this tripwire could not see, and
# tests/test_growth_category.py had been asserting on generated page text since
# 2026-10-12 without the publish gate running it. Both routes now count.
# ---------------------------------------------------------------------------

# These modules name the file or the generator in their own docstrings or
# machinery; they are about the gate and the artifact, not a claim in the
# document. Stated rather than quiet.
_TRIPWIRE_EXEMPT = {"tests/test_published_claims_gate.py"}

# Either route to the published methodology page's text.
_OVERVIEW_ROUTES = ("SCREENER_OVERVIEW.md", "build_screener_overview")


def test_every_test_asserting_on_the_overview_is_in_the_gate():
    listed = set(gate.module_paths())
    offenders = []
    for path in sorted((ROOT / "tests").glob("test_*.py")):
        rel = f"tests/{path.name}"
        if rel in listed or rel in _TRIPWIRE_EXEMPT:
            continue
        body = path.read_text(encoding="utf-8", errors="replace")
        if any(route in body for route in _OVERVIEW_ROUTES):
            offenders.append(rel)
    assert offenders == [], (
        "these modules assert on the published methodology page but the data loop "
        "does not run them before publishing it: " + ", ".join(offenders)
    )


def test_the_tripwire_catches_a_test_that_reads_the_page_through_the_generator():
    """The hole found on 2026-10-13: asserting on generated page text is the right way to do it
    (rule 10) and was the way the detector missed. Pinned so it cannot narrow again."""
    assert "build_screener_overview" in _OVERVIEW_ROUTES
    assert "SCREENER_OVERVIEW.md" in _OVERVIEW_ROUTES


def _data_artifacts_block():
    code = _code(DATA_RUNNER)
    start = code.find("$DataArtifacts")
    assert start != -1
    return code[start : code.find(")", start)]


def test_the_gate_speaks_for_artifacts_the_data_loop_actually_publishes():
    block = _data_artifacts_block()
    for artifact in gate.PUBLISHED_ARTIFACTS:
        assert artifact in block, (
            f"{artifact} is in the gate's scope but data-run.ps1 does not stage it"
        )


def test_every_page_or_payload_the_data_loop_stages_is_in_the_gates_scope():
    """The converse direction, and the one that was missing.

    The test above only checked that everything *claimed* is published. Nothing
    checked that everything *published* is claimed for - so when the context
    layer was split into dashboard_context.js on 2026-10-08 and added to
    $DataArtifacts, PUBLISHED_ARTIFACTS stayed as it was and no test could see
    the difference. Found by the 2026-10-16 retrospective.

    The rule is mechanical: a page, payload or document in $DataArtifacts is a
    thing the public reads, so this gate must speak for it.

    **The exclusion below used to assert coverage that did not exist** - corrected
    2026-10-30 by the retrospective. It read "evidence and data files (.xlsx, .csv,
    .json, improvement/, validation/, data/) are a different kind of artifact and
    are guarded by check_run_health.py", which is not true of three of them:
    check_run_health judges fetch evidence, coverage, dispersion, a vanished
    weighted metric and the 2026-10-22 input gates, and nothing in it looks at
    whether improvement/dispersion_history.csv, improvement/snapshots/ or
    factor_vol_history.csv still hold one row per run date. A comment claiming a
    check exists is exactly what this project calls an unchecked claim, and this
    one hid the gap for a file that feeds the *next* run's momentum weight. So
    the exclusion is narrower now: an evidence file is out of PUBLISHED_ARTIFACTS
    (which is about text the public reads) but a module that speaks for one is in
    the gate - see test_the_appended_evidence_files_have_a_tripwire_in_this_gate.
    """
    block = _data_artifacts_block()
    staged = re.findall(r"'([^']+)'", block)
    public = [s for s in staged if s.endswith((".html", ".js", ".md"))]
    assert public, "could not read $DataArtifacts - the detector has gone blind"
    missing = [s for s in public if s not in gate.PUBLISHED_ARTIFACTS]
    assert missing == [], (
        "data-run.ps1 publishes these to the live site, but the published-claims "
        "gate does not list them in PUBLISHED_ARTIFACTS: " + ", ".join(missing)
    )


def test_the_appended_evidence_files_have_a_tripwire_in_this_gate():
    """The other half of the 2026-10-30 finding: the gate runs the one check on the
    evidence files this loop appends to.

    `improvement/dispersion_history.csv`, `improvement/snapshots/` and
    `factor_vol_history.csv` are all in $DataArtifacts and all appended to by every
    full run. `tests/test_one_observation_per_run_date.py` holds the only tripwire on
    the real committed copies of them, and it sat outside this gate because membership
    is derived from `claims.py` and `claims.py` registers published *sentences* - an
    evidence file carries no sentence, so nothing could pull it in.

    Why gating rather than reporting: `factor_vol_history.csv` is read by
    `factor_engine.adjust_momentum_weight`, so a duplicated row changes the next run's
    momentum weight (rule 3: no methodology change without a changelog entry), and a
    double-counted day in `dispersion_history.csv` moves `check_run_health`'s own
    trailing-median bar.
    """
    mods = dict(gate.MODULES)
    assert "tests/test_one_observation_per_run_date.py" in mods

    staged = re.findall(r"'([^']+)'", _data_artifacts_block())
    for a in ("factor_vol_history.csv", "improvement"):
        assert a in staged, f"{a} is no longer staged - re-check what this tripwire is for"

    # and the tripwire itself must still read the real files, not a fixture
    src = (ROOT / "tests" / "test_one_observation_per_run_date.py").read_text(encoding="utf-8")
    assert "def test_the_committed_evidence_base_has_one_row_and_one_file_per_date" in src
    assert 'ROOT / "improvement" / "snapshots"' in src and '"factor_vol_history.csv"' in src


# ---------------------------------------------------------------------------
# Derived membership, 2026-10-16. A hand-kept list of modules goes stale the
# moment a claim is registered: fifteen modules holding 64 of claims.py's own
# checks sat outside this gate, all eight context.* claims among them. The gate
# now derives membership from the register, so that cannot recur.
# ---------------------------------------------------------------------------


def test_every_claims_register_check_is_in_the_gate():
    import claims

    named = set()
    for claim in claims.CLAIMS:
        for ref in claim.checked_by or ():
            mod = ref.split("::")[0]
            if mod.startswith("tests/"):
                named.add(mod)

    listed = set(gate.module_paths())
    missing = sorted(named - listed - set(gate.EXCLUDED))
    assert missing == [], (
        "claims.py names these as the checks that make a published claim true, "
        "but the loop that publishes it does not run them: " + ", ".join(missing)
    )


def test_membership_is_derived_not_transcribed():
    """A test that only compared two lists would pass on a transcription, and go
    stale again at the next claim. Membership must come from the register."""
    derived = set(gate.claim_check_modules())
    curated = {m for m, _ in gate.MODULES}
    assert derived - curated, (
        "claim_check_modules() adds nothing beyond MODULES - either the register "
        "shrank or the derivation stopped working"
    )
    assert derived <= set(gate.module_paths())


def test_an_excluded_module_is_named_with_a_reason_and_printed(monkeypatch, capsys):
    """No silent caps: a check this gate does not run must say so every run."""
    monkeypatch.setattr(gate, "EXCLUDED", {"tests/test_context_layer.py": "needs the network"})
    assert "tests/test_context_layer.py" not in gate.module_paths()
    gate.run(["--list"])
    assert "EXCLUDED: needs the network" in capsys.readouterr().out


def test_a_broken_claims_register_refuses_rather_than_shrinking(monkeypatch, capsys):
    def boom():
        raise RuntimeError("register unreadable")

    monkeypatch.setattr(gate, "claim_check_modules", boom)
    assert gate.run([]) == 1
    assert "claims register" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# Exit-code contract. The runner branches on all three, so each one is pinned.
# ---------------------------------------------------------------------------


def test_passing_tests_report_safe_to_publish(monkeypatch, capsys):
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: _Proc(0, "237 passed in 9.3s\n"))
    assert gate.run([]) == 0
    assert "PASS" in capsys.readouterr().out


def test_the_pass_line_reports_pytests_count_not_the_last_thing_printed(monkeypatch, capsys):
    """2026-10-29: the data loop logged "PASS (ConnectionAbortedError: ...)" because stderr noise
    from a browser test followed pytest's result line. The log must carry the count."""
    noise = "ConnectionAbortedError: [WinError 10053] An established connection was aborted\n"
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: _Proc(
        0, "....\n1781 passed, 3 skipped, 352 warnings in 120.53s (0:02:00)\n", noise))
    assert gate.run([]) == 0
    out = capsys.readouterr().out
    assert "PASS (1781 passed, 3 skipped, 352 warnings in 120.53s (0:02:00))" in out
    assert "ConnectionAborted" not in out


@pytest.mark.parametrize("stdout, expected", [
    ("==== 12 failed, 900 passed in 30.1s ====\n", "12 failed, 900 passed in 30.1s"),
    ("1 passed in 0.01s\n", "1 passed in 0.01s"),
    ("no result line here\n", "no result line here"),
    ("", "no output"),
], ids=["full-summary", "quiet", "no-count-falls-back", "empty"])
def test_result_line(stdout, expected):
    assert gate.result_line(stdout) == expected


def test_failing_tests_refuse_the_publish(monkeypatch, capsys):
    monkeypatch.setattr(
        subprocess, "run",
        lambda *a, **k: _Proc(1, "FAILED tests/test_overview_claims.py::x\n1 failed\n"),
    )
    assert gate.run([]) == 1
    out = capsys.readouterr().out
    assert "FAIL" in out and "test_overview_claims" in out


def test_a_missing_pytest_is_not_a_verdict(monkeypatch, capsys):
    """Exit 3, so the runner warns and keeps publishing. See the docstring."""
    def boom(*a, **k):
        raise FileNotFoundError("pytest")
    monkeypatch.setattr(subprocess, "run", boom)
    assert gate.run([]) == gate.PYTEST_MISSING == 3
    assert "NOT checked" in capsys.readouterr().out


def test_a_timed_out_run_refuses_rather_than_warns(monkeypatch, capsys):
    """A hung check is not a missing pytest: exit 1 (discard), never 3 (warn and publish).

    2026-11-19: `TimeoutExpired` is a `SubprocessError`, and that branch returned PYTEST_MISSING.
    """
    def hang(*a, **k):
        raise subprocess.TimeoutExpired(cmd="pytest", timeout=600)
    monkeypatch.setattr(subprocess, "run", hang)
    assert gate.run([]) == 1
    assert "did not finish" in capsys.readouterr().out


@pytest.mark.parametrize("rc", [4, 5], ids=["usage-error", "collected-nothing"])
def test_pytest_not_actually_running_the_tests_is_not_a_pass(monkeypatch, rc, capsys):
    """Exit 5 means zero tests ran. Reading that as 'safe' is how a gate dies."""
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: _Proc(rc, "no tests ran\n"))
    assert gate.run([]) == 1
    assert "NOT checked" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# The wiring in data-run.ps1. These are the assertions that fail against the
# pre-change runner.
# ---------------------------------------------------------------------------


def test_the_data_runner_invokes_the_gate():
    assert "scripts/check_published_claims.py" in _code(DATA_RUNNER), (
        "data-run.ps1 publishes the methodology page without checking its claims"
    )


def test_the_gate_runs_after_regeneration_and_before_the_commit():
    """Ordering is the point: regenerate, check, then publish. Never otherwise."""
    code = _code(DATA_RUNNER)
    regen_at = code.find("'generate_dashboard.py'")
    gate_at = code.find("'scripts/check_published_claims.py'")
    commit_at = code.find("'commit', '-m'")
    push_at = code.find("'push', 'origin', \"${dataCommit}:refs/heads/main\"")  # the data commit only (2026-10-22)
    assert -1 not in (regen_at, gate_at, commit_at, push_at)
    assert regen_at < gate_at < commit_at < push_at


def test_a_failed_claim_discards_the_run():
    code = _code(DATA_RUNNER)
    idx = code.find("'scripts/check_published_claims.py'")
    assert idx != -1
    window = code[idx : idx + 1200]
    assert "Stop-Run" in window, (
        "a contradicted claim must stop the data run, not be logged past"
    )
    # Since 2026-10-28 every discard goes through Undo-RunArtifacts, which restores the tracked
    # artifacts and removes the files the run created (tests/test_interrupted_session_recovery.py).
    assert "Undo-RunArtifacts" in window, (
        "the regenerated artifacts must be discarded so the live site keeps the "
        "last good version"
    )
    helper = code[code.index("function Undo-RunArtifacts"):]
    assert "'checkout', '--', '.'" in helper[:helper.index("}")]


def test_an_unavailable_pytest_does_not_jam_the_loop():
    code = _code(DATA_RUNNER)
    idx = code.find("'scripts/check_published_claims.py'")
    window = code[idx : idx + 1200]
    assert re.search(r"ExitCode\s*-eq\s*3", window), (
        "data-run.ps1 must treat exit 3 (pytest unavailable) as a warning, not a "
        "failure - a gate that can only fail closed jams an unattended loop"
    )
    warn_at = window.find("ExitCode -eq 3")
    stop_at = window.find("Stop-Run")
    assert warn_at < stop_at, "the exit-3 branch must come before the failure branch"


def test_a_skipped_check_is_reported_not_silent():
    source = _source(DATA_RUNNER)
    assert re.search(r"NOT verified[^\"']*\"\s*'WARN'", source), (
        "silent degradation reads identically to coverage; say it in the log"
    )


# ---------------------------------------------------------------------------
# The other asymmetry found the same way: the code loop checked that the payload
# is the payload, and the daily publish path did not.
# ---------------------------------------------------------------------------


# Both payload files. dashboard_context.js was published unguarded from the
# 2026-10-08 split until 2026-10-16: no size floor, no parse, no header check, on
# either runner. Parametrised so a third payload file cannot repeat it.
PAYLOAD_HEADERS = (
    ("dashboard_data.js", r"^window\.SCREENER_DATA="),
    ("dashboard_context.js", r"^window\.SCREENER_CONTEXT="),
)


@pytest.mark.parametrize("runner", [DATA_RUNNER, CODE_RUNNER], ids=["data", "code"])
@pytest.mark.parametrize("payload,header", PAYLOAD_HEADERS, ids=[p for p, _ in PAYLOAD_HEADERS])
def test_both_runners_check_the_payload_is_the_payload(runner, payload, header):
    """A correctly sized, validly parsing file that is not the payload is a
    blank dashboard. node --check cannot see that."""
    code = _code(runner)
    assert header in code, (
        f"{runner.name} does not verify {payload}'s opening assignment"
    )
    assert payload in code, f"{runner.name} never names {payload}"


def test_the_data_runner_refuses_a_payload_with_the_wrong_header():
    code = _code(DATA_RUNNER)
    idx = code.find(r"^window\.SCREENER_DATA=")
    assert idx != -1
    window = code[idx:]
    assert "Stop-Run" in window[:2000]


def test_the_header_check_runs_before_the_commit():
    code = _code(DATA_RUNNER)
    commit_at = code.find("'commit', '-m'")
    assert commit_at != -1
    for payload, header in PAYLOAD_HEADERS:
        header_at = code.find(header)
        assert header_at != -1, f"{payload}'s header check is absent"
        assert header_at < commit_at, (
            f"{payload}'s header is checked after the commit - too late to refuse"
        )


# ---------------------------------------------------------------------------
# The documented gate and the implemented gate must agree - the failure shape
# that let the 2026-09-18 hole survive two retrospectives.
# ---------------------------------------------------------------------------


def test_claude_md_records_that_the_data_loop_checks_published_claims():
    text = (ROOT / "CLAUDE.md").read_text(encoding="utf-8")
    assert "check_published_claims" in text, (
        "CLAUDE.md must describe this gate, or the next session will not know it "
        "exists and may 'simplify' it away"
    )


# ---------------------------------------------------------------------------
# Presentation-only failures publish with a warning (owner decision, 2026-11-19)
# ---------------------------------------------------------------------------

def test_a_failure_confined_to_named_layout_checks_is_presentation_only(monkeypatch, capsys):
    one = next(iter(gate.PRESENTATION))
    out = (f"F.\nFAILED {one}[4] - AssertionError: 2px wider than the phone\n"
           "1 failed, 1 passed in 3.0s\n")
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: _Proc(1, out))
    assert gate.run([]) == gate.PRESENTATION_ONLY == 6
    assert "PRESENTATION ONLY" in capsys.readouterr().out


def test_any_other_failure_alongside_a_layout_one_still_refuses(monkeypatch):
    one = next(iter(gate.PRESENTATION))
    out = (f"FAILED {one} - AssertionError: x\n"
           "FAILED tests/test_calculation_reproducibility.py::test_x - AssertionError: y\n"
           "2 failed in 3.0s\n")
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: _Proc(1, out))
    assert gate.run([]) == 1


def test_an_error_in_a_layout_test_with_no_failure_lines_still_refuses(monkeypatch):
    """No FAILED line to classify is never 'presentation only'."""
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: _Proc(1, "1 failed in 3.0s\n"))
    assert gate.run([]) == 1


@pytest.fixture(autouse=True)
def _transcripts_in_tmp(monkeypatch, tmp_path):
    """No test here writes a failure transcript into the real logs/ folder."""
    monkeypatch.setattr(gate, "TRANSCRIPT_DIR", tmp_path / "published-claims")


def test_a_failed_run_keeps_its_tracebacks(monkeypatch, capsys, tmp_path):
    """2026-12-25 retrospective: twice a failure in this gate was logged as 'cause unknown',
    because only the FAILED lines were printed. The whole output is kept now, for both verdicts
    that are not a pass, and its path is printed where the run log and gate 5's transcript see it."""
    tb = "E       AssertionError: asked twice, because the page had not settled"
    one = next(iter(gate.PRESENTATION))
    for out, verdict in (
        (f"{tb}\nFAILED tests/test_page_shell.py::test_x - AssertionError\n1 failed in 3.0s\n", 1),
        (f"{tb}\nFAILED {one} - AssertionError\n1 failed in 3.0s\n", gate.PRESENTATION_ONLY),
    ):
        monkeypatch.setattr(subprocess, "run", lambda *a, _o=out, **k: _Proc(1, _o))
        assert gate.run([]) == verdict
        printed = capsys.readouterr().out
        path = printed.split("full output (tracebacks): ")[1].splitlines()[0]
        assert tb in Path(path).read_text(encoding="utf-8")
        assert Path(path).parent == gate.TRANSCRIPT_DIR


def test_a_transcript_that_cannot_be_written_never_changes_the_verdict(monkeypatch, capsys):
    monkeypatch.setattr(gate, "save_transcript", lambda out: None)
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: _Proc(
        1, "FAILED tests/test_page_shell.py::test_x - AssertionError\n1 failed in 3.0s\n"))
    assert gate.run([]) == 1
    assert "could not be saved" in capsys.readouterr().out


def test_a_pass_writes_no_transcript(monkeypatch):
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: _Proc(0, "237 passed in 9.3s\n"))
    assert gate.run([]) == 0
    assert not gate.TRANSCRIPT_DIR.exists()


def test_every_presentation_entry_names_a_real_test_in_the_gate():
    """A stale name would quietly stop matching; a name outside the gate would match nothing."""
    import re
    mods = set(gate.module_paths())
    for node, why in gate.PRESENTATION.items():
        mod, _, fn = node.partition("::")
        assert mod in mods, f"{node}: module not in the publish gate"
        src = (ROOT / mod).read_text(encoding="utf-8")
        assert re.search(rf"^def {re.escape(fn)}\(", src, re.M), f"{node}: no such test"
        assert why.strip(), f"{node}: give the reason"


def test_no_check_of_a_number_or_sentence_is_presentation():
    """The split's whole premise: only layout. A reproducibility, claims, advice or payload
    module may never appear in PRESENTATION."""
    never = ("calculation_reproducibility", "claims_register", "bot_payload_contract",
             "stock_summary", "metric_lineage", "overview_claims", "one_observation",
             "tradable_signals", "advice_ban", "missing_category")
    for node in gate.PRESENTATION:
        assert not any(n in node for n in never), node


def test_the_data_loop_publishes_on_exit_6_with_an_attention_line():
    ps = (ROOT / "scripts" / "data-run.ps1").read_text(encoding="utf-8-sig")
    i = ps.index("$claims.ExitCode -eq 6")
    block = ps[i:ps.index("elseif ($claims.ExitCode -ne 0)", i)]
    assert "ATTENTION - PAGE LAYOUT" in block and "Stop-Run" not in block


def test_a_pass_with_many_skips_says_so(monkeypatch, capsys):
    """2026-11-19: losing Chromium skips ~886 browser checks and pytest still exits 0."""
    monkeypatch.setattr(subprocess, "run",
                        lambda *a, **k: _Proc(0, "1500 passed, 886 skipped in 90.0s\n"))
    assert gate.run([]) == 0
    assert "ATTENTION - 886 published-claim checks were SKIPPED" in capsys.readouterr().out


def test_an_ordinary_pass_says_nothing_about_skips(monkeypatch, capsys):
    monkeypatch.setattr(subprocess, "run",
                        lambda *a, **k: _Proc(0, "2390 passed, 1 skipped in 160.0s\n"))
    assert gate.run([]) == 0
    assert "SKIPPED" not in capsys.readouterr().out
