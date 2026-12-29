"""Shared enums and the base model for every stage output (BUILD-SPEC.md 5.1 and 6.4).

Milestone 1 holds the lists the pack already depends on. The stage models, with every length
and count limit of PROMPTS.md 10.7, arrive with the prompts and schemas in milestone 3.
"""

from pydantic import BaseModel, ConfigDict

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
