"""The model client, on a fake executable: the real CLI is never run (BUILD-SPEC.md 6)."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from second_opinion import llm, paths, prompting, settings

FAKE = Path(__file__).parent / "fixtures" / "second_opinion" / "fake_claude.py"
SCHEMA = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"],
          "additionalProperties": False}
SYSTEM = paths.PROMPTS_DIR / "lens_system.txt"
BASE_ENV = {k: v for k, v in os.environ.items()
            if k.upper() in ("PATH", "SYSTEMROOT", "TEMP", "TMP", "USERPROFILE", "HOME", "COMSPEC",
                             "PATHEXT", "WINDIR", "SYSTEMDRIVE")}


@pytest.fixture(autouse=True)
def _no_pins(monkeypatch):
    """The fake executable reports fixture model ids; each test that checks a pin sets its own."""
    monkeypatch.setattr(settings, "PINNED_MODELS", {})


def test_pins_are_ids_of_the_stage_family_and_only_for_stages_already_observed(monkeypatch):
    monkeypatch.undo()
    assert set(settings.PINNED_MODELS) == set(settings.MODEL_ALIASES)          # all observed by milestone 4
    for stage, model_id in settings.PINNED_MODELS.items():
        assert llm.family_ok(settings.MODEL_ALIASES[stage], [model_id]), stage
        assert model_id != settings.MODEL_ALIASES[stage]             # an exact id, never the alias
    assert {"news", "lens", "support"} <= set(settings.PINNED_MODELS)
    assert len({settings.PINNED_MODELS[s] for s in ("news", "lens", "support")}) == 1
    assert settings.PINNED_MODELS["prior"] == settings.PINNED_MODELS["judge"]
    assert llm.base_stage("judge.2") == "judge" and llm.base_stage("lens.risks_red_flags") == "lens"
    assert settings.PINNED_MODELS.get(llm.base_stage("judge_sonnet.1")) is None    # the measured alternative is not a stage


def client(tmp_path, mode="ok", **env):
    parent = dict(BASE_ENV, FAKE_CLAUDE_MODE=mode, **{k: str(v) for k, v in env.items()})
    return llm.ClaudeCodeClient([sys.executable, str(FAKE)], run_dir=tmp_path / "run",
                                usage_marker=tmp_path / "logs" / ".usage-limited", parent_env=parent)


def call(c, stage="lens", alias="haiku", text="hello", timeout=60, **kw):
    try:
        return c.call(stage=stage, model_alias=alias, effort=settings.EFFORT[stage],
                      system_prompt_path=SYSTEM, schema=SCHEMA, user_text=text, timeout_s=timeout,
                      ticker="NFP", **kw)
    finally:
        c.close()


def test_argv_is_exact():
    assert set(settings.EFFORT) == set(settings.MODEL_ALIASES)        # one entry per stage
    for stage, alias in settings.MODEL_ALIASES.items():
        argv = llm.build_argv(["claude.exe"], schema=SCHEMA, system_prompt_path=SYSTEM,
                              effort=settings.EFFORT[stage], model_alias=alias)
        assert argv == ["claude.exe", "-p", "--output-format", "json",
                        "--json-schema", json.dumps(SCHEMA, separators=(",", ":")),
                        "--tools", "", "--disallowedTools", "mcp__*",
                        "--system-prompt-file", str(SYSTEM), "--no-session-persistence",
                        "--strict-mcp-config", "--effort", settings.EFFORT[stage], "--model", alias]
        assert settings.MAX_TURNS is None
        for never in ("--bare", "--resume", "--fallback-model", "--max-turns"):
            assert never not in argv
    stream = llm.build_argv(["x"], schema=SCHEMA, system_prompt_path=SYSTEM, effort="low",
                            model_alias="haiku", stream=True)
    assert stream[1:5] == ["-p", "--output-format", "stream-json", "--verbose"]
    assert "--fallback-model" not in stream and "--bare" not in stream


def test_env_drops_api_key_and_sets_no_claude_md(tmp_path):
    c = client(tmp_path, "echo_env", ANTHROPIC_API_KEY="k", ANTHROPIC_AUTH_TOKEN="t",
               CLAUDE_CODE_MAX_RETRIES="99", CLAUDE_CODE_RETRY_WATCHDOG="1",
               CLAUDE_CODE_RETRY_WATCHDOG_MAX_WAIT_MS="5")
    r = call(c)
    assert r.ok
    seen = r.structured
    for gone in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "CLAUDE_CODE_MAX_RETRIES"):
        assert gone not in seen["env"]
    assert seen["watchdog"] == []
    assert seen["env"]["CLAUDE_CODE_DISABLE_CLAUDE_MDS"] == "1"
    assert seen["env"]["PYTHONUTF8"] == "1"


def test_env_drops_effort_and_alias_redirects(tmp_path):
    c = client(tmp_path, "echo_env", CLAUDE_CODE_EFFORT_LEVEL="max", ANTHROPIC_DEFAULT_OPUS_MODEL="a",
               ANTHROPIC_DEFAULT_SONNET_MODEL="b", ANTHROPIC_DEFAULT_HAIKU_MODEL="c")
    seen = call(c).structured
    for gone in ("CLAUDE_CODE_EFFORT_LEVEL", "ANTHROPIC_DEFAULT_OPUS_MODEL",
                 "ANTHROPIC_DEFAULT_SONNET_MODEL", "ANTHROPIC_DEFAULT_HAIKU_MODEL"):
        assert gone not in seen["env"]


def test_child_env_disables_refusal_fallback_and_artifacts(tmp_path):
    seen = call(client(tmp_path, "echo_env")).structured
    assert seen["env"]["CLAUDE_CODE_DISABLE_REFUSAL_FALLBACK"] == "1"
    assert seen["env"]["CLAUDE_CODE_DISABLE_ARTIFACT"] == "1"


def test_child_env_disables_model_fallback(tmp_path):
    seen = call(client(tmp_path, "echo_env", ANTHROPIC_API_KEY="k", CLAUDE_CODE_RETRY_WATCHDOG="1")).structured
    assert seen["env"]["CLAUDE_CODE_DISABLE_MODEL_ACCESS_FALLBACK"] == "1"
    assert "ANTHROPIC_API_KEY" not in seen["env"] and seen["watchdog"] == []


def test_init_event_must_list_no_tools_or_servers(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "INIT_TOOLS_ALLOWED", ("StructuredOutput",))
    assert call(client(tmp_path / "a", "init_event", FAKE_INIT_TOOLS="[]"), stream=True).ok
    r = call(client(tmp_path / "b", "init_event", FAKE_INIT_TOOLS='["StructuredOutput"]'), stream=True)
    assert r.ok and r.raw["init_tools"] == ["StructuredOutput"] and r.raw["init_mcp_servers"] == []
    for extra in ({"FAKE_INIT_TOOLS": '["Bash"]'}, {"FAKE_INIT_SERVERS": '[{"name": "artifacts", "status": "connected"}]'},
                  {"FAKE_INIT_TOOLS": '["StructuredOutput", "mcp__x__y"]'}):
        r = call(client(tmp_path / str(len(str(extra))), "init_event", **extra), stream=True)
        assert not r.ok and r.failure == "init_not_empty" and r.structured is None
    # a stream with no init event at all is not a pass
    assert llm.init_ok(None) is False


def test_cli_version_below_minimum_stops(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "CLI_MIN_VERSION", "2.1.285")
    c = client(tmp_path, "ok", FAKE_CLAUDE_VERSION="2.1.284 (Claude Code)")
    with pytest.raises(llm.CliProblem) as e:
        c.start()
    assert e.value.failure == "cli_too_old"
    r = call(c)
    assert not r.ok and r.failure == "cli_too_old" and r.structured is None
    assert llm.version_ok("2.1.285 (Claude Code)", "2.1.285") and llm.version_ok("2.2.0", "2.1.285")
    assert not llm.version_ok("2.1.99", "2.1.285") and not llm.version_ok("no version here", "2.1.285")
    assert call(client(tmp_path / "ok", "ok", FAKE_CLAUDE_VERSION="2.1.285 (Claude Code)")).ok


def test_wrong_model_family_fails(tmp_path):
    r = call(client(tmp_path, "wrong_model"))
    assert not r.ok and r.failure == "model_family_mismatch" and r.structured is None
    assert r.model_observed == "claude-sonnet-fake-1" and r.raw["model_family_ok"] is False


def test_model_mismatch_same_family_is_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "PINNED_MODELS", {"lens": "claude-haiku-fixture-7"})
    c = client(tmp_path / "a", "ok", FAKE_CLAUDE_MODEL="claude-haiku-fixture-6")
    r = call(c)
    assert not r.ok and r.failure == "model_mismatch" and r.structured is None
    assert c.model_mismatches == 1 and r.raw["model_pin_ok"] is False
    assert call(client(tmp_path / "b", "ok", FAKE_CLAUDE_MODEL="claude-haiku-fixture-7")).ok
    # a helper beside the pinned id passes only when its family is allowed
    helper = {"FAKE_CLAUDE_MODEL": "claude-opus-fixture-1", "FAKE_CLAUDE_HELPER_MODEL": "claude-haiku-small-1"}
    monkeypatch.setattr(settings, "PINNED_MODELS", {"judge": "claude-opus-fixture-1"})
    r = call(client(tmp_path / "c", "ok", **helper), stage="judge", alias="opus")
    assert r.failure == "model_family_mismatch"
    monkeypatch.setattr(settings, "ALLOWED_HELPER_FAMILIES", ("haiku",))
    r = call(client(tmp_path / "d", "ok", **helper), stage="judge", alias="opus")
    assert r.ok and r.model_observed == "claude-opus-fixture-1+claude-haiku-small-1"


def test_version_line_and_cost_by_model_logged(tmp_path):
    lines = []
    c = client(tmp_path, "ok")
    c.log = lines.append
    r = call(c)
    assert c.version_line == "9.9.9 (Claude Code)"
    assert any("9.9.9 (Claude Code)" in x for x in lines) and any("effort" in x for x in lines)
    log = json.loads(Path(r.raw["log_path"]).read_text(encoding="utf-8"))
    assert log["effort"] == settings.EFFORT["lens"]
    assert log["cost_usd_by_model"] == {"claude-haiku-fake-1": 0.0123} == r.raw["cost_usd_by_model"]
    assert log["total_cost_usd"] == 0.0124 and c.cost_usd_by_model == {"claude-haiku-fake-1": 0.0123}
    assert Path(r.raw["log_path"]).parts[-3:] == ("calls", "NFP", "01_lens.json")


def test_workdir_is_empty_temp_outside_repo(tmp_path):
    c = client(tmp_path, "echo_env")
    c.start()
    wd = c.workdir
    assert wd.is_dir() and paths.REPO_ROOT.resolve() not in wd.resolve().parents
    seen = c.call(stage="lens", model_alias="haiku", effort="low", system_prompt_path=SYSTEM,
                  schema=SCHEMA, user_text="x", timeout_s=60).structured
    assert Path(seen["cwd"]).resolve() == wd.resolve() and seen["cwd_contents"] == []
    (wd / "CLAUDE.md").write_text("x", encoding="utf-8")
    with pytest.raises(RuntimeError):
        c.call(stage="lens", model_alias="haiku", effort="low", system_prompt_path=SYSTEM,
               schema=SCHEMA, user_text="x", timeout_s=60)
    c.close()
    assert not wd.exists()


def test_input_goes_on_stdin_utf8(tmp_path):
    text = "It\u2019s a test \u2014 with a curly quote and an em dash"
    seen = call(client(tmp_path, "echo_env"), text=text).structured
    assert seen["stdin"] == text and text not in " ".join(seen["argv"])


def test_input_over_10mb_is_refused_before_call(tmp_path):
    c = client(tmp_path, "ok")
    r = call(c, text="x" * (10 * 1024 * 1024 + 1))
    assert not r.ok and r.failure == "input_too_large" and r.raw["exit_code"] is None
    assert c.version_line is None                       # the executable was never started


def test_no_login_is_a_failure_even_with_subtype_success(tmp_path):
    with pytest.raises(llm.AuthProblem):
        call(client(tmp_path, "no_login"))
    r = call(client(tmp_path / "b", "is_error"))
    assert not r.ok and r.failure == "is_error" and r.raw["subtype"] == "success"


def test_usage_limit_writes_marker_and_raises(tmp_path):
    marker = tmp_path / "logs" / ".usage-limited"
    with pytest.raises(llm.UsageLimitReached):
        call(client(tmp_path, "usage_limit"))
    assert marker.is_file()
    assert json.loads((tmp_path / "run" / "calls" / "NFP" / "01_lens.json").read_text("utf-8"))["failure"] == "usage_limit"


def test_auth_text_raises_auth_problem(tmp_path):
    with pytest.raises(llm.AuthProblem):
        call(client(tmp_path, "auth_text"))
    assert not (tmp_path / "logs" / ".usage-limited").exists()


def _alive(pid: int) -> bool:
    if os.name == "nt":
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout
        return str(pid) in out
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def test_timeout_kills_the_tree(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "CALL_TIMEOUT_S", 2)
    pidfile = tmp_path / "pid.txt"
    r = call(client(tmp_path, "sleep", FAKE_CLAUDE_PIDFILE=pidfile), timeout=settings.CALL_TIMEOUT_S)
    assert not r.ok and r.failure == "timeout" and r.raw["timed_out"] is True
    assert r.seconds < 20
    assert not _alive(int(pidfile.read_text(encoding="utf-8")))


def test_non_json_and_missing_structured_output_fail(tmp_path):
    assert call(client(tmp_path / "a", "non_json")).failure == "non_json"
    assert call(client(tmp_path / "b", "no_structured")).failure == "no_structured_output"
    assert call(client(tmp_path / "c", "exit_nonzero")).failure == "exit_nonzero"


def test_one_turn_is_not_a_failure(tmp_path):
    r = call(client(tmp_path, "ok"))
    assert r.ok and r.raw["num_turns"] == 1 and r.structured == {"ok": True}


def test_terminal_reasons_are_pinned(tmp_path, monkeypatch):
    assert settings.NORMAL_TERMINAL_REASONS == {None, "completed"}   # absent, or the live success value
    assert "api_error" not in settings.NORMAL_TERMINAL_REASONS  # the trial's failure value
    r = call(client(tmp_path / "a", "ok", FAKE_CLAUDE_TERMINAL_REASON="api_error"))
    assert r.failure == "abnormal_terminal_reason"
    monkeypatch.setattr(settings, "NORMAL_TERMINAL_REASONS", {None, "fixture_done"})
    assert call(client(tmp_path / "b", "ok", FAKE_CLAUDE_TERMINAL_REASON="fixture_done")).ok


def test_cmd_shim_is_refused(tmp_path):
    shim = tmp_path / "npm" / "claude.cmd"
    shim.parent.mkdir()
    shim.write_text("@echo off", encoding="utf-8")
    which = lambda name: str(shim) if name == "claude" else None          # noqa: E731
    with pytest.raises(llm.CliProblem) as e:
        llm.resolve_exe({}, home=tmp_path / "home", which=which)
    assert e.value.failure == "cli_missing"
    with pytest.raises(llm.CliProblem):
        llm.resolve_exe({}, home=tmp_path / "home", which=lambda name: None)
    native = shim.parent.joinpath(*llm._NPM_NATIVE)                       # the shim's own native binary
    native.parent.mkdir(parents=True)
    native.write_bytes(b"")
    assert llm.resolve_exe({}, home=tmp_path / "home", which=which) == str(native)
    own = tmp_path / "home" / ".local" / "bin" / "claude.exe"
    own.parent.mkdir(parents=True)
    own.write_bytes(b"")
    assert llm.resolve_exe({}, home=tmp_path / "home", which=which) == str(own)
    assert llm.resolve_exe({"claude_exe": str(native)}, home=tmp_path / "home", which=which) == str(native)


def test_call_log_never_contains_environment(tmp_path):
    secret = "s3cr3t-value-that-must-not-be-logged"
    c = client(tmp_path, "ok", ANTHROPIC_API_KEY=secret, SO_TEST_SECRET=secret)
    r = call(c)
    for path in (tmp_path / "run").rglob("*.json"):
        text = path.read_text(encoding="utf-8")
        assert secret not in text and "SO_TEST_SECRET" not in text and "ANTHROPIC_API_KEY" not in text
    assert secret not in json.dumps(r.raw)
    assert json.dumps(SCHEMA, separators=(",", ":")) not in r.raw["argv_redacted"]


def test_a_filing_number_in_the_answer_is_not_a_sign_in_or_limit_problem():
    """A structured answer quoting "401(k)" or "$429 million" must not stop a night."""
    j = {"is_error": False, "result": "The 401(k) plan cost $429 million; rate limit on the credit line",
         "structured_output": {"ok": True}, "modelUsage": {"claude-haiku-x": {}}}
    assert llm.decide(j, exit_code=0, stderr_tail="", stage="lens", model_alias="haiku") is None
    j2 = dict(j, is_error=True)
    del j2["structured_output"]
    assert llm.decide(j2, exit_code=1, stderr_tail="", stage="lens", model_alias="haiku") == "usage_limit"


def test_fake_client_answers_by_stage_ticker_attempt():
    fake = llm.FakeClient({("lens", "NFP", 1): {"a": 1}, ("lens", "NFP", 2): llm.UsageLimitReached("lens")})
    r = fake.call(stage="lens", model_alias="haiku", effort="low", system_prompt_path=SYSTEM,
                  schema=SCHEMA, user_text="u", timeout_s=1, ticker="NFP")
    assert r.ok and r.structured == {"a": 1} and fake.calls[0]["user_text"] == "u"
    with pytest.raises(llm.UsageLimitReached):
        fake.call(stage="lens", model_alias="haiku", effort="low", system_prompt_path=SYSTEM,
                  schema=SCHEMA, user_text="u", timeout_s=1, ticker="NFP", attempt=2)


def test_schema_argument_is_what_prompting_serialises():
    data = prompting.schema("lens")
    argv = llm.build_argv(["x"], schema=data, system_prompt_path=SYSTEM, effort="low", model_alias="haiku")
    assert argv[argv.index("--json-schema") + 1] == prompting.schema_arg(data)
