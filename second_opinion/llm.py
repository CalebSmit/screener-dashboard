"""Model calls through the Claude Code CLI (plan/second-opinion/BUILD-SPEC.md section 6).

One call is one ``claude -p`` process: no API key, no tools, no MCP server, no session kept, the
input on stdin, the answer through ``--json-schema``. Every test uses ``FakeClient`` or the fake
executable in ``tests/fixtures/second_opinion/fake_claude.py``; only the command line builds a
``ClaudeCodeClient`` on the real CLI. Nothing here logs an environment variable.
"""

import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol

from . import atomic, paths, settings

FAMILIES = ("haiku", "sonnet", "opus")
MAX_INPUT_BYTES = 10 * 1024 * 1024
USAGE_RE = re.compile(r"429|rate.?limit|usage limit|session limit|weekly limit|hit your .{0,20}limit", re.I)
AUTH_RE = re.compile(r"Failed to authenticate|not logged in|Login expired|OAuth token has expired"
                     r"|Invalid API key|401", re.I)
DROP = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "CLAUDE_CODE_MAX_RETRIES",
        "CLAUDE_CODE_EFFORT_LEVEL",            # it outranks --effort, so it would override EFFORT unseen
        "ANTHROPIC_DEFAULT_OPUS_MODEL", "ANTHROPIC_DEFAULT_SONNET_MODEL",
        "ANTHROPIC_DEFAULT_HAIKU_MODEL")       # alias redirects: set, they point an alias elsewhere
DROP_PREFIX = "CLAUDE_CODE_RETRY_WATCHDOG"     # an unattended wait through a usage limit, never wanted
SET = {"CLAUDE_CODE_DISABLE_CLAUDE_MDS": "1",
       "CLAUDE_CODE_DISABLE_MODEL_ACCESS_FALLBACK": "1",   # fail, never switch models
       "CLAUDE_CODE_DISABLE_REFUSAL_FALLBACK": "1",
       "CLAUDE_CODE_DISABLE_ARTIFACT": "1",
       "PYTHONUTF8": "1"}
FAILURES = ("timeout", "exit_nonzero", "non_json", "is_error", "abnormal_terminal_reason",
            "no_structured_output", "usage_limit", "auth", "cli_missing", "input_too_large",
            "model_family_mismatch", "model_mismatch", "cli_too_old", "init_not_empty")
_NPM_NATIVE = ("node_modules", "@anthropic-ai", "claude-code", "bin", "claude.exe")


class UsageLimitReached(Exception):
    """The plan's usage limit was hit: the marker is written and the night stops (exit code 5)."""


class AuthProblem(Exception):
    """Claude Code is not signed in on this PC: the night stops (exit code 3)."""


class CliProblem(Exception):
    """The CLI cannot be used at all; ``failure`` is ``cli_missing`` or ``cli_too_old``."""

    def __init__(self, failure: str, detail: str = ""):
        super().__init__(f"{failure}: {detail}" if detail else failure)
        self.failure = failure


@dataclass
class CallResult:
    ok: bool                              # True only if every check in ``decide`` passed
    structured: dict | None
    failure: str | None                   # one of FAILURES
    model_observed: str | None            # the single key of modelUsage, or "+"-joined keys
    usage: dict = field(default_factory=dict)
    cost_usd: float | None = None
    seconds: float = 0.0
    raw: dict = field(default_factory=dict)   # the call-log record (BUILD-SPEC.md 3.4)


class LLMClient(Protocol):
    def call(self, *, stage: str, model_alias: str, effort: str, system_prompt_path: Path,
             schema: dict, user_text: str, timeout_s: int, ticker: str = "",
             attempt: int = 1) -> CallResult: ...


class FakeClient:
    """``responses[(stage, ticker, attempt)]`` is a structured dict, a ``CallResult`` or an
    ``Exception`` to raise. Every call is kept in ``calls``."""

    def __init__(self, responses: dict):
        self.responses = dict(responses)
        self.calls: list[dict] = []

    def call(self, *, stage, model_alias, effort, system_prompt_path, schema, user_text,
             timeout_s, ticker="", attempt=1) -> CallResult:
        self.calls.append({"stage": stage, "ticker": ticker, "attempt": attempt,
                           "model_alias": model_alias, "effort": effort,
                           "system_prompt_path": str(system_prompt_path), "schema": schema,
                           "user_text": user_text, "timeout_s": timeout_s})
        answer = self.responses[(stage, ticker, attempt)]
        if isinstance(answer, Exception):
            raise answer
        if isinstance(answer, CallResult):
            return answer
        return CallResult(ok=True, structured=answer, failure=None,
                          model_observed=f"fake-{model_alias}")


# --- the command line and its environment -------------------------------------------------------

def build_argv(prefix, *, schema: dict, system_prompt_path, effort: str, model_alias: str,
               stream: bool = False) -> list[str]:
    """The exact flags of BUILD-SPEC.md 6.2, in that order. Never ``--fallback-model``,
    ``--bare`` or ``--resume``. ``stream`` is the milestone-3 init check's output format."""
    out = ["--output-format", "stream-json", "--verbose"] if stream else ["--output-format", "json"]
    argv = list(prefix) + ["-p", *out,
                           "--json-schema", json.dumps(schema, separators=(",", ":")),
                           "--tools", "",
                           "--disallowedTools", "mcp__*",
                           "--system-prompt-file", str(system_prompt_path),
                           "--no-session-persistence",
                           "--strict-mcp-config",
                           "--effort", effort,
                           "--model", model_alias]
    if settings.MAX_TURNS:
        argv += ["--max-turns", str(settings.MAX_TURNS)]
    return argv


def child_env(parent=None) -> dict:
    parent = os.environ if parent is None else parent
    env = {k: v for k, v in parent.items()
           if k.upper() not in DROP and not k.upper().startswith(DROP_PREFIX)}
    env.update(SET)
    return env


def kill_tree(pid: int) -> None:
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True)
    else:
        try:
            os.killpg(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def resolve_exe(local=None, *, home=None, which=shutil.which) -> str:
    """The native executable, in the order of 6.2. A ``.cmd`` or ``.bat`` shim is refused: the
    schema argument would pass through ``cmd.exe`` quoting. An npm shim's own native executable,
    beside it, is used in its place when it exists."""
    local = _local_settings() if local is None else local
    home = Path(home) if home else Path.home()
    candidates = [local.get("claude_exe"), home / ".local" / "bin" / "claude.exe"]
    found = None
    for c in candidates:
        if c and Path(c).is_file():
            found = str(c)
            break
    found = found or which("claude.exe") or which("claude")
    if not found:
        raise CliProblem("cli_missing", "no claude executable found")
    if found.lower().endswith((".cmd", ".bat")):
        native = Path(found).parent.joinpath(*_NPM_NATIVE)
        if not native.is_file():
            raise CliProblem("cli_missing", "only a .cmd or .bat shim was found")
        found = str(native)
    return found


def _local_settings() -> dict:
    try:
        return json.loads(paths.SETTINGS_LOCAL.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def version_tuple(line) -> tuple | None:
    m = re.search(r"(\d+)\.(\d+)\.(\d+)", line or "")
    return tuple(int(x) for x in m.groups()) if m else None


def version_ok(line, minimum) -> bool:
    """False when the version line is below ``minimum`` or cannot be read at all."""
    if not minimum:
        return True
    have = version_tuple(line)
    return have is not None and have >= version_tuple(minimum)


# --- deciding whether a call succeeded (6.3) ----------------------------------------------------

def model_usage_keys(j) -> list[str]:
    mu = j.get("modelUsage") if isinstance(j, dict) else None
    return list(mu) if isinstance(mu, dict) else []


def _family(alias: str) -> str:
    return next((f for f in FAMILIES if f in alias.lower()), alias.lower())


def keys_main(keys, alias: str) -> list[str]:
    """The keys left after dropping the helper models ``ALLOWED_HELPER_FAMILIES`` allows. A key
    of the alias's own family is never a helper."""
    fam = _family(alias)
    helpers = [h.lower() for h in settings.ALLOWED_HELPER_FAMILIES]
    return [k for k in keys if fam in k.lower() or not any(h in k.lower() for h in helpers)]


def family_ok(alias: str, keys) -> bool:
    main = keys_main(keys, alias)
    return bool(main) and all(_family(alias) in k.lower() for k in main)


def base_stage(stage: str) -> str:
    """``judge.2`` and ``lens.risks_red_flags`` are calls of the stages ``judge`` and ``lens``:
    the part after the first dot only names the call (its log file, a test's canned answer)."""
    return stage.split(".", 1)[0]


def decide(j, *, exit_code, stderr_tail: str, stage: str, model_alias: str) -> str | None:
    """The failure name, or None when the call may be used. Never reads ``subtype``; one turn is
    normal. The usage and sign-in patterns are read from the CLI's own error text only: the
    ``result`` of a call that produced a structured answer is the model's writing, where a filing's
    "401(k)" or "$429 million" would otherwise stop a night."""
    answered = isinstance(j.get("structured_output"), dict) and j.get("is_error") is not True
    blob = stderr_tail if answered else str(j.get("result", "")) + "\n" + stderr_tail
    if USAGE_RE.search(blob) or j.get("api_error_status") == 429:
        return "usage_limit"
    if AUTH_RE.search(blob) or j.get("api_error_status") == 401:
        return "auth"
    if j.get("is_error") is True:
        return "is_error"                  # a no-login call says is_error with subtype "success"
    if j.get("terminal_reason") not in settings.NORMAL_TERMINAL_REASONS:
        return "abnormal_terminal_reason"
    if exit_code != 0:
        return "exit_nonzero"
    if not isinstance(j.get("structured_output"), dict):
        return "no_structured_output"
    keys = model_usage_keys(j)
    if not family_ok(model_alias, keys):
        return "model_family_mismatch"
    pin = settings.PINNED_MODELS.get(base_stage(stage))
    if pin and set(keys_main(keys, model_alias)) != {pin}:
        return "model_mismatch"
    return None


def parse_stream(text: str):
    """``(first system/init event, last result event)`` of a ``stream-json`` output."""
    init = result = None
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            ev = json.loads(line)
        except ValueError:
            continue
        if not isinstance(ev, dict):
            continue
        if init is None and ev.get("type") == "system" and ev.get("subtype") == "init":
            init = ev
        if ev.get("type") == "result":
            result = ev
    return init, result


def init_lists(event) -> tuple[list, list]:
    """The init event's tool names and MCP-server names."""
    tools = [t if isinstance(t, str) else str((t or {}).get("name")) for t in (event.get("tools") or [])]
    servers = [s if isinstance(s, str) else str((s or {}).get("name"))
               for s in (event.get("mcp_servers") or [])]
    return tools, servers


def init_ok(event) -> bool:
    """No MCP server, and no tool outside ``settings.INIT_TOOLS_ALLOWED``."""
    if not isinstance(event, dict):
        return False
    tools, servers = init_lists(event)
    return not servers and set(tools) <= set(settings.INIT_TOOLS_ALLOWED)


def _sha(data) -> str:
    return hashlib.sha256(data if isinstance(data, bytes) else data.encode("utf-8")).hexdigest()


# --- the real client ----------------------------------------------------------------------------

class ClaudeCodeClient:
    """One per run. ``argv_prefix`` replaces the executable (tests pass the fake); ``run_dir``
    receives one call-log record per call; ``usage_marker`` is where a usage limit is recorded."""

    def __init__(self, argv_prefix=None, *, run_dir=None, usage_marker=None, parent_env=None,
                 log=None):
        self.argv_prefix = list(argv_prefix) if argv_prefix else None
        self.run_dir = Path(run_dir) if run_dir else None
        self.usage_marker = Path(usage_marker) if usage_marker else paths.USAGE_MARKER
        self.parent_env = parent_env
        self.log = log or (lambda *_: None)
        self.workdir: Path | None = None
        self.exe: str | None = None
        self.version_line: str | None = None
        self.calls = 0
        self.failed_calls = 0
        self.model_mismatches = 0
        self.cost_usd_by_model: dict[str, float] = {}
        self._counters: dict[str, int] = {}
        self._lock = threading.Lock()
        self._problem: CliProblem | None = None

    # lifecycle
    def start(self) -> "ClaudeCodeClient":
        if self.workdir is not None:
            return self
        if self._problem:
            raise self._problem
        try:
            if self.argv_prefix is None:
                self.exe = resolve_exe()
                self.argv_prefix = [self.exe]
            else:
                self.exe = self.exe or " ".join(self.argv_prefix)
            self.version_line = self._version()
            if not version_ok(self.version_line, settings.CLI_MIN_VERSION):
                raise CliProblem("cli_too_old", f"needs {settings.CLI_MIN_VERSION} or later")
        except CliProblem as e:
            self._problem = e
            raise
        self.workdir = Path(tempfile.mkdtemp(prefix="so-claude-"))
        self.log(f"claude executable: {self.exe}")
        self.log(f"claude version: {self.version_line}")
        self.log(f"effort by stage: {settings.EFFORT}")
        return self

    def close(self) -> None:
        if self.workdir is not None:
            shutil.rmtree(self.workdir, ignore_errors=True)
            self.workdir = None

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.close()

    def _version(self) -> str:
        """The first line of ``claude --version``: a call that uses no quota."""
        try:
            done = subprocess.run(self.argv_prefix + ["--version"], capture_output=True, timeout=60,
                                  env=child_env(self.parent_env),
                                  creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except (OSError, subprocess.TimeoutExpired) as e:
            raise CliProblem("cli_missing", type(e).__name__) from e
        text = done.stdout.decode("utf-8", errors="replace").strip()
        return text.splitlines()[0].strip() if text else ""

    def _check_workdir(self) -> None:
        wd = self.workdir.resolve()
        repo = paths.REPO_ROOT.resolve()
        if wd == repo or repo in wd.parents:
            raise RuntimeError("the model's working folder must be outside the repository")
        if any(wd.iterdir()):
            raise RuntimeError("the model's working folder must be empty before a call")

    # one call
    def call(self, *, stage, model_alias, effort, system_prompt_path, schema, user_text,
             timeout_s, ticker="", attempt=1, stream=False) -> CallResult:
        system_prompt_path = Path(system_prompt_path)
        data = user_text.encode("utf-8")
        record = {"stage": stage, "attempt": attempt, "model_alias": model_alias, "effort": effort,
                  "model_observed": None, "model_family_ok": None,
                  "model_pinned": settings.PINNED_MODELS.get(base_stage(stage)), "model_pin_ok": None,
                  "system_prompt_sha256": None, "schema_sha256": _sha(json.dumps(schema, separators=(",", ":"))),
                  "input_sha256": _sha(data), "input_chars": len(user_text), "argv_redacted": None,
                  "started_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                  "seconds": 0.0, "exit_code": None, "timed_out": False, "is_error": None,
                  "subtype": None, "terminal_reason": None, "api_error_status": None,
                  "num_turns": None, "usage": {}, "model_usage": {}, "total_cost_usd": None,
                  "cost_usd_by_model": {}, "stdout_head": "", "stderr_tail": "",
                  "structured_output": None, "validation_error": None, "words_hits": [],
                  "init_tools": None, "init_mcp_servers": None}
        if len(data) > MAX_INPUT_BYTES:
            return self._finish(record, "input_too_large", None, ticker)       # never call
        try:
            self.start()
        except CliProblem as e:
            return self._finish(record, e.failure, None, ticker)
        self._check_workdir()
        record["system_prompt_sha256"] = _sha(system_prompt_path.read_bytes())
        argv = build_argv(self.argv_prefix, schema=schema, system_prompt_path=system_prompt_path,
                          effort=effort, model_alias=model_alias, stream=stream)
        at = argv.index("--json-schema") + 1
        record["argv_redacted"] = argv[:at] + [f"<schema sha256 {record['schema_sha256'][:12]}>"] + argv[at + 1:]
        nt = os.name == "nt"
        flags = (subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP) if nt else 0
        started = time.monotonic()
        try:
            proc = subprocess.Popen(argv, cwd=self.workdir, env=child_env(self.parent_env),
                                    stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                    stderr=subprocess.PIPE, creationflags=flags,
                                    start_new_session=not nt)
        except OSError:
            return self._finish(record, "cli_missing", None, ticker)
        try:
            out, err = proc.communicate(input=data, timeout=timeout_s)
        except subprocess.TimeoutExpired:
            kill_tree(proc.pid)
            proc.communicate()
            record["timed_out"] = True
            record["seconds"] = round(time.monotonic() - started, 2)
            return self._finish(record, "timeout", None, ticker)
        record["seconds"] = round(time.monotonic() - started, 2)
        record["exit_code"] = proc.returncode
        text = out.decode("utf-8", errors="replace")
        stderr_tail = err.decode("utf-8", errors="replace")[-2000:]
        record["stdout_head"], record["stderr_tail"] = text[:4000], stderr_tail

        init = None
        if stream:
            init, j = parse_stream(text)
            if init is not None:
                record["init_tools"], record["init_mcp_servers"] = init_lists(init)
        else:
            try:
                j = json.loads(text)
            except ValueError:
                j = None
        if not isinstance(j, dict):
            blob = text + "\n" + stderr_tail
            failure = ("usage_limit" if USAGE_RE.search(blob) else
                       "auth" if AUTH_RE.search(blob) else "non_json")
            return self._finish(record, failure, None, ticker)

        keys = model_usage_keys(j)
        mu = j.get("modelUsage") if isinstance(j.get("modelUsage"), dict) else {}
        record.update({
            "is_error": j.get("is_error"), "subtype": j.get("subtype"),
            "terminal_reason": j.get("terminal_reason"), "api_error_status": j.get("api_error_status"),
            "num_turns": j.get("num_turns"), "usage": j.get("usage") or {}, "model_usage": mu,
            "total_cost_usd": j.get("total_cost_usd"),
            "cost_usd_by_model": {k: v.get("costUSD") for k, v in mu.items() if isinstance(v, dict)},
            "model_observed": "+".join(keys) if keys else None,
            "model_family_ok": family_ok(model_alias, keys) if keys else None,
        })
        pin = record["model_pinned"]
        if pin and keys:
            record["model_pin_ok"] = set(keys_main(keys, model_alias)) == {pin}
        failure = decide(j, exit_code=proc.returncode, stderr_tail=stderr_tail, stage=stage,
                         model_alias=model_alias)
        if failure is None and stream and not init_ok(init):
            failure = "init_not_empty"
        structured = j.get("structured_output") if failure is None else None
        return self._finish(record, failure, structured, ticker)

    def _finish(self, record, failure, structured, ticker) -> CallResult:
        record["failure"] = failure
        record["structured_output"] = structured
        with self._lock:                      # two calls may finish at once (settings.CONCURRENCY)
            self._count(record, failure, ticker)
        return self._result(record, failure, structured)

    def _count(self, record, failure, ticker) -> None:
        self.calls += 1
        for k, v in (record.get("cost_usd_by_model") or {}).items():
            if isinstance(v, (int, float)):
                self.cost_usd_by_model[k] = round(self.cost_usd_by_model.get(k, 0.0) + v, 6)
        if failure:
            self.failed_calls += 1
            if failure == "model_mismatch":
                self.model_mismatches += 1
        self._write_log(record, ticker)

    def _result(self, record, failure, structured) -> CallResult:
        if failure == "usage_limit":
            atomic.write_text_atomic(self.usage_marker, record["started_at_utc"] + " second opinion\n")
            raise UsageLimitReached(record["stage"])
        if failure == "auth":
            raise AuthProblem(record["stage"])
        return CallResult(ok=failure is None, structured=structured, failure=failure,
                          model_observed=record["model_observed"], usage=record["usage"],
                          cost_usd=record["total_cost_usd"], seconds=record["seconds"], raw=record)

    def _write_log(self, record, ticker) -> None:
        if self.run_dir is None:
            return
        name = ticker or "_"
        n = self._counters[name] = self._counters.get(name, 0) + 1
        path = self.run_dir / "calls" / name / f"{n:02d}_{record['stage']}.json"
        atomic.write_json_atomic(path, record)
        record["log_path"] = str(path)
