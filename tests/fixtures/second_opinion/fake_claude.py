"""A stand-in for the Claude Code CLI, for subprocess tests (BUILD-SPEC.md 6.6).

It reads argv and stdin and behaves according to env ``FAKE_CLAUDE_MODE``. It never touches the
network. ``--version`` prints ``FAKE_CLAUDE_VERSION`` (default ``9.9.9 (Claude Code)``).
"""

import json
import os
import sys
import time

WATCHED = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "CLAUDE_CODE_MAX_RETRIES",
           "CLAUDE_CODE_EFFORT_LEVEL", "ANTHROPIC_DEFAULT_OPUS_MODEL",
           "ANTHROPIC_DEFAULT_SONNET_MODEL", "ANTHROPIC_DEFAULT_HAIKU_MODEL",
           "CLAUDE_CODE_DISABLE_CLAUDE_MDS", "CLAUDE_CODE_DISABLE_MODEL_ACCESS_FALLBACK",
           "CLAUDE_CODE_DISABLE_REFUSAL_FALLBACK", "CLAUDE_CODE_DISABLE_ARTIFACT", "PYTHONUTF8")


def result(structured=None, model=None, **extra):
    model = model or os.environ.get("FAKE_CLAUDE_MODEL", "claude-haiku-fake-1")
    usage = {model: {"inputTokens": 10, "outputTokens": 5, "costUSD": 0.0123}}
    helper = os.environ.get("FAKE_CLAUDE_HELPER_MODEL")
    if helper:
        usage[helper] = {"inputTokens": 1, "outputTokens": 1, "costUSD": 0.0001}
    out = {"type": "result", "subtype": "success", "is_error": False, "num_turns": 1,
           "result": "", "total_cost_usd": 0.0124, "usage": {"input_tokens": 10, "output_tokens": 5},
           "modelUsage": usage}
    if "FAKE_CLAUDE_TERMINAL_REASON" in os.environ:
        out["terminal_reason"] = os.environ["FAKE_CLAUDE_TERMINAL_REASON"]
    if structured is not None:
        out["structured_output"] = structured
    out.update(extra)
    return out


def canned():
    path = os.environ.get("FAKE_CLAUDE_CANNED")
    if path:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    return {"ok": True}


def emit(obj):
    sys.stdout.buffer.write((json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8"))
    sys.stdout.buffer.flush()


def main():
    argv = sys.argv[1:]
    if "--version" in argv:
        print(os.environ.get("FAKE_CLAUDE_VERSION", "9.9.9 (Claude Code)"))
        return 0
    mode = os.environ.get("FAKE_CLAUDE_MODE", "ok")
    pidfile = os.environ.get("FAKE_CLAUDE_PIDFILE")
    if pidfile:
        with open(pidfile, "w", encoding="utf-8") as fh:
            fh.write(str(os.getpid()))
    stdin = sys.stdin.buffer.read().decode("utf-8")
    if mode == "ok":
        emit(result(canned()))
    elif mode == "no_login":
        emit({"type": "result", "subtype": "success", "is_error": True, "num_turns": 1,
              "terminal_reason": "api_error", "result": "Not logged in"})
        return 1
    elif mode == "is_error":
        emit({"type": "result", "subtype": "success", "is_error": True, "num_turns": 1,
              "terminal_reason": "api_error", "result": "Something else went wrong"})
        return 1
    elif mode == "usage_limit":
        emit({"type": "result", "subtype": "success", "is_error": True, "num_turns": 1,
              "api_error_status": 429, "result": "You've hit your weekly limit"})
        return 1
    elif mode == "auth_text":
        sys.stderr.write("Failed to authenticate. OAuth token has expired.\n")
        return 3
    elif mode == "sleep":
        time.sleep(30)
    elif mode == "non_json":
        print("this is not json")
    elif mode == "no_structured":
        emit(result(None))
    elif mode == "exit_nonzero":
        emit(result(canned()))
        return 2
    elif mode == "echo_env":
        emit(result({"env": {k: os.environ.get(k) for k in WATCHED if k in os.environ},
                     "watchdog": sorted(k for k in os.environ if k.startswith("CLAUDE_CODE_RETRY_WATCHDOG")),
                     "env_names": sorted(os.environ), "cwd": os.getcwd(),
                     "cwd_contents": sorted(os.listdir(".")), "argv": argv, "stdin": stdin}))
    elif mode == "init_event":
        tools = json.loads(os.environ.get("FAKE_INIT_TOOLS", "[]"))
        servers = json.loads(os.environ.get("FAKE_INIT_SERVERS", "[]"))
        emit({"type": "system", "subtype": "init", "tools": tools, "mcp_servers": servers})
        emit({"type": "assistant", "message": {"content": []}})
        emit(result(canned()))
    elif mode == "wrong_model":
        emit(result(canned(), model="claude-sonnet-fake-1"))
    else:
        sys.stderr.write(f"unknown FAKE_CLAUDE_MODE {mode}\n")
        return 9
    return 0


if __name__ == "__main__":
    sys.exit(main())
