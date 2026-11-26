"""Reading customer emails from .eml files or pasted text."""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from datetime import datetime
from email import policy
from email.parser import BytesParser
from email.utils import parseaddr, parsedate_to_datetime
from pathlib import Path


@dataclass
class IncomingEmail:
    sender_name: str
    sender_email: str
    subject: str
    received: datetime
    body: str
    message_id: str
    source: str = ""

    @property
    def fingerprint(self) -> str:
        """Stable id used to avoid processing the same email twice."""
        if self.message_id:
            return self.message_id
        return "sha256:" + body_hash(self.body)[:16]


def normalise_body(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def body_hash(text: str) -> str:
    return hashlib.sha256(normalise_body(text).encode("utf-8")).hexdigest()


def from_eml_bytes(data: bytes, source: str = "") -> IncomingEmail:
    msg = BytesParser(policy=policy.default).parsebytes(data)
    name, addr = parseaddr(str(msg.get("From", "")))
    try:
        received = parsedate_to_datetime(str(msg.get("Date"))) if msg.get("Date") else datetime.now().astimezone()
    except (TypeError, ValueError):
        received = datetime.now().astimezone()
    part = msg.get_body(preferencelist=("plain", "html"))
    body = part.get_content() if part is not None else ""
    if part is not None and part.get_content_type() == "text/html":
        body = re.sub(r"<[^>]+>", " ", body)
    return IncomingEmail(
        sender_name=name, sender_email=addr, subject=str(msg.get("Subject", "")),
        received=received, body=body.strip(), message_id=str(msg.get("Message-ID", "") or "").strip(),
        source=source,
    )


def from_eml_file(path: str | Path) -> IncomingEmail:
    path = Path(path)
    return from_eml_bytes(path.read_bytes(), source=path.name)


def from_text(body: str, sender: str = "", subject: str = "") -> IncomingEmail:
    name, addr = parseaddr(sender)
    return IncomingEmail(
        sender_name=name, sender_email=addr, subject=subject,
        received=datetime.now().astimezone().replace(microsecond=0),
        body=body.strip(), message_id="", source="pasted text",
    )
