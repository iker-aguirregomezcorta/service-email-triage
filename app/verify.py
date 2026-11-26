"""
Guardrail between the AI and the rules: the AI reads, the code verifies.

Identifiers (phone, product model, serial number, order reference) are the
values a model is most likely to "fill in" when they are missing. They are
also the ones that drive decisions (warranty, routing). So each one must
literally appear in the email; otherwise it is dropped and reported.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .schema import FIELDS, IDENTIFIER_FIELDS, Extraction


def _compact(text: str) -> str:
    """Uppercase letters and digits only: 'VH-2503-01842' == 'vh 2503 01842'."""
    return re.sub(r"[^0-9A-Z]", "", (text or "").upper())


def _digits(text: str) -> str:
    return re.sub(r"\D", "", text or "")


def appears_in(value: str, text: str, kind: str) -> bool:
    if kind == "contact_phone":
        d = _digits(value)
        # +44 113 496 0571 must match "0113 496 0571" or "+44 113 4960571": compare the last 9 digits
        return len(d) >= 6 and d[-9:] in _digits(text)
    return bool(_compact(value)) and _compact(value) in _compact(text)


@dataclass
class FieldStatus:
    value: str | None
    status: str            # "found" | "missing" | "unverified"
    note: str = ""


@dataclass
class Verified:
    fields: dict[str, FieldStatus] = field(default_factory=dict)
    language: str | None = None

    def value(self, key: str):
        f = self.fields.get(key)
        return f.value if f and f.status == "found" else None

    @property
    def missing(self) -> list[str]:
        return [k for k, f in self.fields.items() if f.status != "found"]

    @property
    def unverified(self) -> list[str]:
        return [k for k, f in self.fields.items() if f.status == "unverified"]


def verify(extraction: Extraction, email_text: str) -> Verified:
    out = Verified(language=(extraction.language or "en").lower()[:2])
    for key, _label in FIELDS:
        raw = getattr(extraction, key)
        value = raw.value if hasattr(raw, "value") else raw
        if value is None:
            out.fields[key] = FieldStatus(None, "missing", "Not found in the email")
        elif key in IDENTIFIER_FIELDS and not appears_in(str(value), email_text, key):
            out.fields[key] = FieldStatus(
                None, "unverified",
                f"The AI returned «{value}», but it does not appear in the email. Discarded.")
        else:
            out.fields[key] = FieldStatus(str(value).strip(), "found")
    return out
