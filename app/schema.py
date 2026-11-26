"""
The 10 fields the AI extracts from every customer email, and their allowed values.

Every field is optional: if the email does not contain it, the AI must return
null instead of guessing. Missing fields are reported, never invented.
"""
from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field, field_validator


class IssueCategory(str, Enum):
    MECHANICAL_FAILURE = "mechanical_failure"   # breakdown, will not start, broken part
    LEAK = "leak"                               # oil or fluid leak
    NOISE_VIBRATION = "noise_vibration"         # abnormal noise, vibration, overheating
    PERFORMANCE = "performance"                 # low pressure/flow, slow cycles, settings
    SPARE_PARTS = "spare_parts"                 # quote or order of parts
    INSTALLATION = "installation"               # commissioning, start-up, installation visit
    DOCUMENTATION = "documentation"             # manuals, certificates, drawings
    OTHER = "other"                             # anything else or unclear


class ProductionImpact(str, Enum):
    STOPPED = "stopped"      # production or line is down
    DEGRADED = "degraded"    # still running, but slower / reduced capacity / quality issues
    NONE = "none"            # no impact on production stated


class Extraction(BaseModel):
    """What the AI reads from the email. Nothing here is a decision."""
    customer_company: str | None = Field(None, description="Customer company name")
    contact_name: str | None = Field(None, description="Person who wrote or should be contacted")
    contact_phone: str | None = Field(None, description="Phone number exactly as written")
    product_model: str | None = Field(None, description="Product model code exactly as written, e.g. HPU-220")
    serial_number: str | None = Field(None, description="Serial number exactly as written, e.g. VH-2503-01842")
    issue_category: IssueCategory | None = Field(None, description="One of the allowed categories")
    issue_summary: str | None = Field(None, description="One-sentence summary in English, max 25 words")
    production_impact: ProductionImpact | None = Field(None, description="stopped, degraded or none")
    site_location: str | None = Field(None, description="Where the equipment is installed")
    order_reference: str | None = Field(None, description="Purchase or sales order reference exactly as written")
    language: str | None = Field(None, description="ISO 639-1 code of the email language, e.g. en, es")

    @field_validator("*", mode="before")
    @classmethod
    def empty_to_none(cls, v):
        # "none" is a valid production_impact value, so it is not treated as empty
        if isinstance(v, str) and v.strip().lower() in ("", "null", "n/a", "unknown", "not found", "not stated"):
            return None
        return v


# The 10 business fields, in the order they are shown and exported.
FIELDS: list[tuple[str, str]] = [
    ("customer_company", "Customer company"),
    ("contact_name", "Contact name"),
    ("contact_phone", "Contact phone"),
    ("product_model", "Product model"),
    ("serial_number", "Serial number"),
    ("issue_category", "Issue category"),
    ("issue_summary", "Issue summary"),
    ("production_impact", "Production impact"),
    ("site_location", "Site location"),
    ("order_reference", "Order reference"),
]

# Identifiers must be copied from the email, never inferred. The verification
# step drops any of these values that does not literally appear in the text.
IDENTIFIER_FIELDS = ("contact_phone", "product_model", "serial_number", "order_reference")


def json_schema() -> dict:
    """JSON schema sent to providers that support structured output (e.g. Ollama)."""
    return Extraction.model_json_schema()
