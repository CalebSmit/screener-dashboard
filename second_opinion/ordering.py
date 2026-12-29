"""The seeded order each judge, plain-judge and prior run sees (BUILD-SPEC.md 9.7). Pure.

Order is not meaning: code shows the five dimensions in a per-run order and, in alternate runs,
lists the score anchors from +2 down. Python reads the answer by key, so the order never reaches
the combine. The scheme is frozen with prompt version ``v1``.
"""

import random
from hashlib import sha256

from .models import DIMENSIONS as DIMS


def judge_order(ticker, vintage, prompt_version, stage, run) -> dict:
    h = int(sha256(f"{ticker}|{vintage}|{prompt_version}|{stage}|{run}".encode()).hexdigest(), 16)
    rng = random.Random(h)
    dims = list(DIMS)
    rng.shuffle(dims)
    return {"dims": dims, "anchors": "down" if (h >> 8) % 2 else "up"}


DEFAULT_ORDER = {"dims": list(DIMS), "anchors": "up"}
