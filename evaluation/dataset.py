"""The 250 labelled evaluation emails (data/eval/emails.jsonl), as IncomingEmail objects."""
from __future__ import annotations

import json
from datetime import datetime
from email.utils import parseaddr
from pathlib import Path

from app.emails import IncomingEmail

ROOT = Path(__file__).resolve().parent.parent
EMAILS = ROOT / "data" / "eval" / "emails.jsonl"


def load(split: str | None = None) -> list[dict]:
    rows = [json.loads(line) for line in EMAILS.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [r for r in rows if split is None or r["split"] == split]


def to_email(r: dict) -> IncomingEmail:
    name, addr = parseaddr(r["from"])
    return IncomingEmail(sender_name=name, sender_email=addr, subject=r["subject"],
                         received=datetime.fromisoformat(r["received"]), body=r["body"],
                         message_id=f"<{r['id']}@eval.example>", source=r["id"])


def text(r: dict) -> str:
    """What the classifier and the retriever read: subject and body."""
    return f"{r['subject']}\n{r['body']}"
