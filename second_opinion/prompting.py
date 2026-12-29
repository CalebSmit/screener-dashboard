"""Renders model input from ``prompts/*.txt`` and ``schemas/*.json`` (PROMPTS.md).

Slots are ``{{NAME}}`` and are filled with ``str.replace``, never ``str.format``: they sit next
to JSON braces. Nothing here calls a model, reads the clock or touches the network.
"""

import copy
import hashlib
import json
import re

from . import paths
from .models import DIMENSIONS, LENSES, STAGE_SCHEMAS

_SLOT = re.compile(r"\{\{([A-Z_]+)\}\}")
SECTOR_KEYS = ("utilities", "real_estate", "energy", "insurers", "banks", "financials_other")
SYSTEM_PROMPTS = {"news": "news_system.txt", "lens": "lens_system.txt", "bull": "bull_system.txt",
                  "bear": "bear_system.txt", "support": "support_system.txt",
                  "judge": "judge_system.txt", "plain_judge": "plain_judge_system.txt",
                  "prior": "prior_system.txt"}


def prompt_path(name: str):
    return paths.PROMPTS_DIR / name


def load(name: str) -> str:
    """A prompt file's text without its final newline."""
    return prompt_path(name).read_text(encoding="utf-8").rstrip("\n")


def fill(template: str, slots: dict) -> str:
    """Fill every ``{{NAME}}`` slot once; a missing or unused slot is an error, not a blank."""
    wanted = set(_SLOT.findall(template))
    if wanted != set(slots):
        raise KeyError(f"slots differ: missing {sorted(wanted - set(slots))}, "
                       f"unused {sorted(set(slots) - wanted)}")
    return _SLOT.sub(lambda m: str(slots[m.group(1)]), template)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# --- schemas ------------------------------------------------------------------------------------

def schema(stage: str, dims=None) -> dict:
    """The stage's schema; with ``dims``, its dimension ``properties`` follow that order
    (BUILD-SPEC.md 9.7). ``required`` is left as the file has it."""
    data = json.loads((paths.SCHEMAS_DIR / STAGE_SCHEMAS[stage]).read_text(encoding="utf-8"))
    return schema_in_order(data, dims) if dims else data


def schema_in_order(data: dict, dims) -> dict:
    if sorted(dims) != sorted(DIMENSIONS):
        raise ValueError("an order must name each of the five dimensions once")
    out = copy.deepcopy(data)
    props = out["properties"]
    rest = [k for k in props if k not in DIMENSIONS]
    out["properties"] = {k: props[k] for k in list(dims) + rest}
    return out


def schema_arg(data: dict) -> str:
    """Exactly what goes after ``--json-schema``; key order is kept, which is the point."""
    return json.dumps(data, separators=(",", ":"))


# --- rubric and sector notes --------------------------------------------------------------------

def render_rubric(order=None) -> str:
    """The head, then one block per dimension in ``order["dims"]``, blank lines between; with
    ``anchors == "down"`` each block's five anchor lines run +2 to -2 under its header line."""
    dims = list(order["dims"]) if order else list(DIMENSIONS)
    down = bool(order) and order.get("anchors") == "down"
    if sorted(dims) != sorted(DIMENSIONS):
        raise ValueError("an order must name each of the five dimensions once")
    blocks = [load("rubric_head.txt")]
    for dim in dims:
        lines = load(f"rubric_{dim}.txt").split("\n")
        head, anchors = lines[0], lines[1:]
        if len(anchors) != 5:
            raise ValueError(f"rubric_{dim}.txt must hold a header and five anchor lines")
        blocks.append("\n".join([head] + (anchors[::-1] if down else anchors)))
    return "\n\n".join(blocks)


def sector_key(sector, sic) -> str | None:
    """At most one sector note (PROMPTS.md 8)."""
    simple = {"Utilities": "utilities", "Real Estate": "real_estate", "Energy": "energy"}
    if sector in simple:
        return simple[sector]
    if sector != "Financials":
        return None
    try:
        code = int(sic)
    except (TypeError, ValueError):
        return "financials_other"
    if 6311 <= code <= 6411:
        return "insurers"
    if 6020 <= code <= 6036 or 6111 <= code <= 6199 or code == 6712:
        return "banks"
    return "financials_other"


def sector_notes(sector, sic) -> str:
    """The wrapped note, or an empty string when the sector has none."""
    key = sector_key(sector, sic)
    if key is None:
        return ""
    return f'<sector_notes sector="{sector}">\n{load(f"sector_{key}.txt")}\n</sector_notes>'


# --- user messages ------------------------------------------------------------------------------

def lens_user(pack_text: str, notes: str, lens: str) -> str:
    if lens not in LENSES:
        raise ValueError(f"unknown lens {lens!r}")
    return fill(load("lens_user.txt"), {"PACK": pack_text, "SECTOR_NOTES": notes, "LENS_NAME": lens,
                                        "LENS_BLOCK": load(f"lens_{lens}.txt")})


def prior_user(*, company, sector, form, filed, period, order=None) -> str:
    """No ticker, no sector notes, no evidence: the name-only read (PROMPTS.md 11)."""
    return fill(load("prior_user.txt"), {"COMPANY": company, "SECTOR": sector, "FORM": form,
                                         "FILED": filed, "PERIOD": period,
                                         "RUBRIC": render_rubric(order)})


# --- retry blocks (appended by code to the user message) ----------------------------------------

def retry_previous_attempt(problem_lines) -> str:
    return fill(load("retry_previous_attempt.txt"), {"PROBLEMS": "\n".join(problem_lines)})


def retry_wording(hits) -> str:
    """``hits``: ``(field path, word)`` pairs; each line carries the word's hint."""
    from . import words
    lines = [f'{path}: "{word}" -> {words.hint_for(word)}' for path, word in hits]
    return fill(load("retry_wording.txt"), {"HITS": "\n".join(lines)})


def retry_number(field_paths) -> str:
    return fill(load("retry_number.txt"), {"FIELDS": "\n".join(field_paths)})
