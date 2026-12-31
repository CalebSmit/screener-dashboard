"""Every path the second opinion uses (plan/second-opinion/BUILD-SPEC.md section 3.1).

``REPO_ROOT`` is the checkout this package sits in. ``SHARED_ROOT`` is where the screener's own
caches are read from (``data/sec/``, ``data/insider/``, ``data/universe_history/``, the root
``dashboard_data.js``): the environment variable ``SO_SHARED_ROOT`` when set, else ``REPO_ROOT``.
A worktree sets it to the main checkout for live commands. Tests never need it, and
``tests/conftest.py`` points ``LATEST``, ``LOG_DIR`` and ``FEED_DIR`` away from the real files.
"""

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SHARED_ROOT = Path(os.environ.get("SO_SHARED_ROOT") or REPO_ROOT)

DATA_DIR = REPO_ROOT / "data" / "second_opinion"          # gitignored; never committed
LATEST = DATA_DIR / "latest.json"
SETTINGS_LOCAL = DATA_DIR / "settings.local.json"
STATUS_DIR = DATA_DIR / "status"
CACHE_DIR = DATA_DIR / "cache"
EVENTS_DIR = DATA_DIR / "events"            # official records: events.jsonl, state.json, raw/ (10.5)
EVENT_ENTITIES = Path(__file__).resolve().parent / "event_entities.yaml"   # tracked, written by hand
VINTAGES_DIR = DATA_DIR / "vintages"
RUNS_DIR = DATA_DIR / "runs"
EVAL_DIR = DATA_DIR / "eval"
MEASUREMENTS_DIR = DATA_DIR / "measurements"
FEED_DIR = DATA_DIR / "investor_feed"                     # private and one-way (invariant I10)

LOG_DIR = REPO_ROOT / "data" / "second_opinion_log"       # tracked daily log, written by the 02:00 run

USAGE_MARKER = SHARED_ROOT / "logs" / ".usage-limited"   # the runners read its mtime; gitignored
LOCK = SHARED_ROOT / "logs" / ".second-opinion.lock"     # one night at a time (7.1); gitignored

PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"
SCHEMAS_DIR = Path(__file__).resolve().parent / "schemas"
