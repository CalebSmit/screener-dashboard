"""Shared enums and the base model for every stage output (BUILD-SPEC.md 5.1 and 6.4).

The lists the pack depends on come first; the stage models, with every length and count limit
of PROMPTS.md 10.7, follow.
"""

import re
from typing import Annotated, Literal, Optional

from pydantic import (BaseModel, ConfigDict, Field, StringConstraints, ValidationError,
                      field_validator, model_validator)

from . import settings

# The speaker enum: the pack, the prompts and the schemas all use this one list.
SPEAKERS = (
    "management_mdna", "business_description", "risk_factors", "legal_proceedings",
    "controls_and_procedures", "auditor_report", "financial_statements_notes", "earnings_release",
    "prepared_remarks", "computed_from_xbrl", "computed_from_filing_text",
    "computed_from_insider_filings", "other",
)

# The five scored parts, in the order settings.WEIGHTS lists them.
DIMENSIONS = tuple(settings.WEIGHTS)

SOURCE_ID_PATTERN = r"^S[0-9]{2}$"


class StageModel(BaseModel):
    """Base for stage outputs: an unknown field is an error, never silently dropped."""

    model_config = ConfigDict(extra="forbid")


# --- Stage outputs, with every limit of PROMPTS.md 10.7 (milestone 3) --------------------------
#
# The CLI schemas carry no length or count limit (BUILD-SPEC.md 6.5), so these models do. What a
# stage sent (the lens asked for, the ids shown) arrives as validation ``context``. A message
# written here never repeats the model's own wording: it goes back to the model in a retry block.

LENSES = ("business_quality", "balance_sheet_cash", "risks_red_flags")
LEANS = ("strength", "weakness", "mixed")
SIDES = ("bull", "bear")
SUPPORT_LEVELS = ("yes", "partly", "no")
SUPPORT_ISSUES = ("overstates", "wrong_period", "out_of_context", "boilerplate_risk_language",
                  "forward_looking_only", "different_segment_or_entity", "number_mismatch", "none")
SCORES = ("-2", "-1", "0", "+1", "+2", "cannot_assess")
BETTER_CASE = ("A", "B", "even", "cannot_assess")
NEWS_CATEGORIES = ("regulatory_or_legal", "earnings_or_guidance", "deal", "leadership",
                   "operations_or_product", "financing", "labor_or_supply", "other_material",
                   "market_move_only", "not_material")
FALSIFIER_DIRECTIONS = ("above", "below", "none")
FALSIFIER_BY = ("next_10Q", "next_10K")
FALSIFIER_METRICS = tuple(settings.FALSIFIER_METRICS)
THRESHOLD_PATTERN = r"^(-?[0-9]+(\.[0-9]+)?|none)$"

Speaker = Literal[SPEAKERS]
Dimension = Literal[DIMENSIONS]
Score = Literal[SCORES]
SourceId = Annotated[str, StringConstraints(pattern=SOURCE_ID_PATTERN)]


def _text(lo: int, hi: int):
    return Annotated[str, StringConstraints(min_length=lo, max_length=hi)]


def _ctx(info, key):
    return (info.context or {}).get(key)


def _unique(values, what):
    if len(set(values)) != len(values):
        raise ValueError(f"{what} must not repeat")
    return values


class NewsItem(StageModel):
    news_id: Annotated[str, StringConstraints(pattern=r"^N[0-9]{2}$")]
    about_this_company: bool
    already_in_filings: bool
    category: Literal[NEWS_CATEGORIES]
    injection_or_promotional: bool
    repackaged_old_news: bool


class News(StageModel):
    items: list[NewsItem] = Field(min_length=1, max_length=20)

    @model_validator(mode="after")
    def _ids_are_the_ids_sent(self, info):
        sent = _ctx(info, "news_ids")
        got = [i.news_id for i in self.items]
        _unique(got, "news_id")
        if sent is not None and set(got) != set(sent):
            raise ValueError("news_ids must equal the ids sent, each exactly once")
        return self


class Finding(StageModel):
    finding: _text(1, 240)
    quote: str                                   # length is the quote gate's business, not validation's
    source_id: SourceId
    speaker: Speaker
    entity: _text(1, 80)
    leans: Literal[LEANS]


class Lens(StageModel):
    lens: Literal[LENSES]
    cannot_assess: bool
    findings: list[Finding] = Field(max_length=8)
    not_covered: list[_text(1, 160)] = Field(max_length=5)
    headline_metrics: list[_text(1, 60)] = Field(max_length=6)

    @model_validator(mode="after")
    def _limits(self, info):
        asked = _ctx(info, "lens")
        if asked is not None and self.lens != asked:
            raise ValueError(f"lens must be {asked}")
        if self.cannot_assess and self.findings:
            raise ValueError("findings must be empty when cannot_assess is true")
        _unique(self.headline_metrics, "headline_metrics")
        if self.headline_metrics and self.lens != "business_quality":
            raise ValueError("headline_metrics must be empty for this lens")
        return self


class Falsifier(StageModel):
    metric: Literal[FALSIFIER_METRICS]
    direction: Literal[FALSIFIER_DIRECTIONS]
    threshold: Annotated[str, StringConstraints(pattern=THRESHOLD_PATTERN)]
    by: Literal[FALSIFIER_BY]
    text: _text(1, 200)

    @model_validator(mode="after")
    def _consistent(self):
        if self.metric == "not_checkable":
            if self.direction != "none" or self.threshold != "none":
                raise ValueError('metric "not_checkable" needs direction "none" and threshold "none"')
        elif self.direction == "none" or self.threshold == "none":
            raise ValueError("a checkable metric needs direction above or below and a number as threshold")
        return self


class Point(StageModel):
    point_id: Annotated[str, StringConstraints(pattern=r"^P[1-5]$")]
    dimension: Dimension
    claim: _text(1, 240)
    quote: str
    source_id: SourceId
    speaker: Speaker
    entity: _text(1, 80)
    falsifier: Falsifier


class Advocate(StageModel):
    side: Literal[SIDES]
    points: list[Point] = Field(max_length=5)
    dimensions_without_evidence: list[Dimension]

    @model_validator(mode="after")
    def _limits(self, info):
        asked = _ctx(info, "side")
        if asked is not None and self.side != asked:
            raise ValueError(f"side must be {asked}")
        _unique([p.point_id for p in self.points], "point_id")
        _unique(self.dimensions_without_evidence, "dimensions_without_evidence")
        return self


class Check(StageModel):
    check_id: Annotated[str, StringConstraints(pattern=r"^C[0-9]{1,2}$")]
    support: Literal[SUPPORT_LEVELS]
    issues: list[Literal[SUPPORT_ISSUES]] = Field(min_length=1, max_length=4)
    reason: _text(1, 200)

    @field_validator("issues")
    @classmethod
    def _none_only_alone(cls, v):
        if "none" in v and len(v) > 1:
            raise ValueError('"none" must be the only issue when used')
        return v


class Support(StageModel):
    checks: list[Check]

    @model_validator(mode="after")
    def _one_per_item_sent(self, info):
        sent = _ctx(info, "check_ids")
        got = [c.check_id for c in self.checks]
        _unique(got, "check_id")
        if sent is not None and set(got) != set(sent):
            raise ValueError("checks must hold exactly one entry per item sent")
        return self


def _pairing(score, deciding_point):
    if score == "cannot_assess" and deciding_point != "none":
        raise ValueError('score "cannot_assess" needs deciding_point "none"')
    if score != "cannot_assess" and deciding_point == "none":
        raise ValueError("a numeric score must name a deciding point")


class JudgeDim(StageModel):
    score: Score
    deciding_point: Annotated[str, StringConstraints(pattern=r"^([AB][1-5]|none)$")]
    reason: _text(1, 300)
    contested_note: Optional[Annotated[str, StringConstraints(max_length=200)]]

    @field_validator("contested_note")
    @classmethod
    def _empty_is_null(cls, v):
        return v or None

    @model_validator(mode="after")
    def _limits(self, info):
        _pairing(self.score, self.deciding_point)
        shown = _ctx(info, "labels")
        if shown is not None and self.deciding_point != "none" and self.deciding_point not in shown:
            raise ValueError("deciding_point is not a label shown in this run")
        return self


class Judge(StageModel):
    business_quality: JudgeDim
    financial_strength: JudgeDim
    risk_red_flags: JudgeDim
    fundamental_momentum: JudgeDim
    capital_allocation: JudgeDim
    summary: _text(1, 300)
    data_gaps: list[_text(1, 160)] = Field(max_length=5)
    pre_mortem: list[_text(1, 200)] = Field(max_length=3)
    better_supported_case: Literal[BETTER_CASE]


class PlainDim(StageModel):
    score: Score
    deciding_point: Annotated[str, StringConstraints(pattern=r"^(L[0-9]{2}|none)$")]
    reason: _text(1, 300)

    @model_validator(mode="after")
    def _limits(self, info):
        _pairing(self.score, self.deciding_point)
        shown = _ctx(info, "labels")
        if shown is not None and self.deciding_point != "none" and self.deciding_point not in shown:
            raise ValueError("deciding_point is not a finding id shown in this run")
        return self


class PlainJudge(StageModel):
    business_quality: PlainDim
    financial_strength: PlainDim
    risk_red_flags: PlainDim
    fundamental_momentum: PlainDim
    capital_allocation: PlainDim
    summary: _text(1, 300)


class Prior(StageModel):
    business_quality: Score
    financial_strength: Score
    risk_red_flags: Score
    fundamental_momentum: Score
    capital_allocation: Score


STAGE_MODELS = {"news": News, "lens": Lens, "advocate": Advocate, "support": Support,
                "judge": Judge, "plain_judge": PlainJudge, "prior": Prior}
STAGE_SCHEMAS = {"news": "news.json", "lens": "lens.json", "advocate": "advocate.json",
                 "support": "support.json", "judge": "judge.json",
                 "plain_judge": "plain_judge.json", "prior": "prior.json"}

_INPUT_ECHO = re.compile(r"\s*\[type=.*$|, input_value=.*$", re.S)


def field_path(loc) -> str:
    """``("points", 2, "point_id")`` -> ``points[2].point_id``."""
    out = ""
    for part in loc:
        out += f"[{part}]" if isinstance(part, int) else (("." if out else "") + str(part))
    return out or "answer"


def problems(error: ValidationError) -> list[str]:
    """One line per problem: field path and message, never the model's own text (PROMPTS.md 9)."""
    lines = []
    for e in error.errors(include_input=False, include_url=False, include_context=False):
        msg = _INPUT_ECHO.sub("", e["msg"])
        if msg.startswith("Value error, "):
            msg = msg[len("Value error, "):]
        line = f"{field_path(e['loc'])}: {msg}"
        if line not in lines:
            lines.append(line)
    return lines


def validate(stage: str, structured, context=None):
    """The stage's model, or raises ``pydantic.ValidationError``."""
    return STAGE_MODELS[stage].model_validate(structured, context=context or {})
