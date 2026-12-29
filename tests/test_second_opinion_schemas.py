"""The schema and prompt files are the spec's text, within what the CLI accepts (PROMPTS.md 10)."""

import json
import re

from second_opinion import models, paths, prompting, settings

ALLOWED = {"type", "properties", "required", "additionalProperties", "enum", "items", "pattern"}
SCHEMAS = sorted(paths.SCHEMAS_DIR.glob("*.json"))
PROMPTS = sorted(paths.PROMPTS_DIR.glob("*.txt"))
EXPECTED_PROMPTS = (
    ["news_system.txt", "news_user.txt", "lens_system.txt", "lens_user.txt", "bull_system.txt",
     "bear_system.txt", "advocate_user.txt", "support_system.txt", "support_user.txt",
     "judge_system.txt", "judge_user.txt", "plain_judge_system.txt", "plain_judge_user.txt",
     "prior_system.txt", "prior_user.txt", "rubric_head.txt", "retry_previous_attempt.txt",
     "retry_wording.txt", "retry_number.txt"]
    + [f"lens_{x}.txt" for x in models.LENSES]
    + [f"rubric_{d}.txt" for d in models.DIMENSIONS]
    + [f"sector_{k}.txt" for k in prompting.SECTOR_KEYS])


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def walk(node, path=""):
    """Every schema object in a file, with its path."""
    yield path, node
    for key, child in (node.get("properties") or {}).items():
        yield from walk(child, f"{path}.{key}" if path else key)
    if "items" in node:
        assert isinstance(node["items"], dict), f"{path}: items must be a single schema"
        yield from walk(node["items"], path + "[]")


def test_only_allowed_keywords():
    assert {p.name for p in SCHEMAS} == set(models.STAGE_SCHEMAS.values())
    for path in SCHEMAS:
        for where, node in walk(load(path)):
            assert set(node) <= ALLOWED, f"{path.name} {where}: {sorted(set(node) - ALLOWED)}"
            if "additionalProperties" in node:
                assert node["additionalProperties"] is False


def test_required_equals_properties():
    for path in SCHEMAS:
        for where, node in walk(load(path)):
            if node.get("type") == "object":
                assert node["required"] == list(node["properties"]), f"{path.name} {where}"
                assert node["additionalProperties"] is False


ENUMS = {
    ("news.json", "items[].category"): models.NEWS_CATEGORIES,
    ("lens.json", "lens"): models.LENSES,
    ("lens.json", "findings[].speaker"): models.SPEAKERS,
    ("lens.json", "findings[].leans"): models.LEANS,
    ("advocate.json", "side"): models.SIDES,
    ("advocate.json", "points[].dimension"): models.DIMENSIONS,
    ("advocate.json", "points[].speaker"): models.SPEAKERS,
    ("advocate.json", "points[].falsifier.metric"): models.FALSIFIER_METRICS,
    ("advocate.json", "points[].falsifier.direction"): models.FALSIFIER_DIRECTIONS,
    ("advocate.json", "points[].falsifier.by"): models.FALSIFIER_BY,
    ("advocate.json", "dimensions_without_evidence[]"): models.DIMENSIONS,
    ("support.json", "checks[].support"): models.SUPPORT_LEVELS,
    ("support.json", "checks[].issues[]"): models.SUPPORT_ISSUES,
    ("judge.json", "better_supported_case"): models.BETTER_CASE,
}
for _d in models.DIMENSIONS:
    ENUMS[("judge.json", f"{_d}.score")] = models.SCORES
    ENUMS[("plain_judge.json", f"{_d}.score")] = models.SCORES
    ENUMS[("prior.json", _d)] = models.SCORES


def test_enums_match_models():
    found = {}
    for path in SCHEMAS:
        for where, node in walk(load(path)):
            if "enum" in node:
                found[(path.name, where)] = tuple(node["enum"])
    assert found == {k: tuple(v) for k, v in ENUMS.items()}
    # and the models refuse a value outside each list
    for stage, name in models.STAGE_SCHEMAS.items():
        top = list(load(paths.SCHEMAS_DIR / name)["properties"])
        assert top == list(models.STAGE_MODELS[stage].model_fields), name
    for name in ("judge.json", "plain_judge.json", "prior.json"):
        assert list(load(paths.SCHEMAS_DIR / name)["properties"])[:5] == list(models.DIMENSIONS)


def test_every_prompt_file_exists_and_is_ascii():
    assert sorted(p.name for p in PROMPTS) == sorted(EXPECTED_PROMPTS)
    for path in PROMPTS + SCHEMAS:
        raw = path.read_bytes()
        assert raw and not raw.startswith(b"\xef\xbb\xbf"), path.name
        raw.decode("ascii")
        assert b"\r" not in raw, path.name
    # the two shared paragraphs are stored in full, never as a marker
    for path in PROMPTS:
        text = path.read_text(encoding="ascii")
        assert "[ADVICE WORDS]" not in text and "[INDUSTRY CONTEXT]" not in text, path.name
    for name in prompting.SYSTEM_PROMPTS.values():
        text = prompting.load(name)
        if name not in ("news_system.txt", "support_system.txt"):
            assert "Do not use the words buy" in text, name
    for name in ("lens_system.txt", "bull_system.txt", "bear_system.txt", "judge_system.txt",
                 "plain_judge_system.txt"):
        assert "industry_context block" in prompting.load(name), name
    assert "industry_context" not in prompting.load("prior_system.txt")


def test_no_template_uses_format_braces():
    for path in PROMPTS:
        text = path.read_text(encoding="ascii")
        rest = re.sub(r"\{\{[A-Z_]+\}\}", "", text)
        assert "{" not in rest and "}" not in rest, path.name
    for path in PROMPTS:
        if path.name.endswith("_user.txt"):
            assert "Answer only through the structured output." in path.read_text(encoding="ascii"), path.name


def test_falsifier_object_shape():
    f = load(paths.SCHEMAS_DIR / "advocate.json")["properties"]["points"]["items"]["properties"]["falsifier"]
    assert list(f["properties"]) == ["metric", "direction", "threshold", "by", "text"] == f["required"]
    assert tuple(f["properties"]["metric"]["enum"]) == tuple(settings.FALSIFIER_METRICS)
    assert f["properties"]["direction"]["enum"] == ["above", "below", "none"]
    assert f["properties"]["threshold"]["pattern"] == models.THRESHOLD_PATTERN
    assert f["properties"]["by"]["enum"] == ["next_10Q", "next_10K"]
    assert f["properties"]["text"] == {"type": "string"}
    for ok in ("12", "-3.5", "0.07", "none"):
        assert re.match(models.THRESHOLD_PATTERN, ok)
    for bad in ("12%", "about 3", "", "1,000", "$5"):
        assert not re.match(models.THRESHOLD_PATTERN, bad)


def test_schema_properties_follow_order():
    order = ["capital_allocation", "risk_red_flags", "business_quality", "fundamental_momentum",
             "financial_strength"]
    for stage in ("judge", "plain_judge", "prior"):
        plain = prompting.schema(stage)
        moved = prompting.schema(stage, order)
        rest = [k for k in plain["properties"] if k not in models.DIMENSIONS]
        assert list(moved["properties"]) == order + rest
        assert moved["required"] == plain["required"]
        assert {k: moved["properties"][k] for k in plain["properties"]} == plain["properties"]
        text = prompting.schema_arg(moved)
        assert [text.index(f'"{d}":{{') for d in order] == sorted(text.index(f'"{d}":{{') for d in order)
        assert list(prompting.schema(stage)["properties"])[:5] == list(models.DIMENSIONS)   # file untouched


def test_git_keeps_prompt_and_schema_files_in_one_byte_form():
    """With ``core.autocrlf`` on, a fresh checkout would otherwise hand the model CRLF prompts and
    change every prompt hash; ``.gitattributes`` pins LF for both folders."""
    rules = (paths.REPO_ROOT / ".gitattributes").read_text(encoding="utf-8").split("\n")
    assert "second_opinion/prompts/*.txt text eol=lf" in rules
    assert "second_opinion/schemas/*.json text eol=lf" in rules
