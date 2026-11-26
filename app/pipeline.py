"""
The whole flow for one email:

  1. read      the AI provider extracts the 10 fields          (providers.py)
  2. verify    identifiers must appear in the email            (verify.py)
     check     our own classifier gives a second opinion       (classifier.py, optional)
  3. decide    warranty, priority, team, missing info           (rules.py + erp.py)
     review    cost threshold + mandatory rules (config/*.csv)  (review_policy.py)
     assist    manual sections for the technician, with page   (manuals.py)
  4. output    Excel log, SQL ticket store, draft reply, JSON   (reply.py + outputs.py)

The AI only reads. The classifier and the manual search only inform people.
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

from . import classifier as clf
from . import outputs
from .emails import IncomingEmail
from .erp import ERP
from .manuals import ManualSearch
from .providers import build_provider
from .reply import build_reply
from .review_policy import Policy
from .rules import RESPONSE_HOURS, TECHNICAL, decide
from .schema import FIELDS
from .verify import verify


def base_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).parent
    return Path(__file__).resolve().parent.parent


BASE = base_dir()


def load_config() -> dict:
    path = BASE / "config.json"
    cfg = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    cfg.setdefault("ai", {"provider": "demo"})
    cfg.setdefault("output_dir", "output")
    return cfg


@dataclass
class Paths:
    out: Path

    @property
    def log(self) -> Path: return self.out / "tickets.xlsx"
    @property
    def replies(self) -> Path: return self.out / "replies"
    @property
    def tickets(self) -> Path: return self.out / "tickets"
    @property
    def db(self) -> Path: return self.out / "service.db"


def paths(cfg: dict) -> Paths:
    out = Path(cfg.get("output_dir", "output"))
    return Paths(out if out.is_absolute() else BASE / out)


class Triage:
    def __init__(self, cfg: dict | None = None, provider=None, today: date | None = None):
        self.cfg = cfg or load_config()
        self.provider = provider or build_provider(self.cfg, BASE)
        self.erp = ERP(BASE / "data" / "erp.sql")
        self.p = paths(self.cfg)
        self.today = today
        ml = self.cfg.get("ml", {})
        self.classifier = clf.load() if ml.get("second_opinion", True) else None
        self._manuals = None
        self.use_manuals = ml.get("manual_search", True)
        self.policy = Policy.load(BASE / "config")

    @property
    def manuals(self) -> ManualSearch:
        if self._manuals is None:
            self._manuals = ManualSearch(BASE / "data" / "manuals")
        return self._manuals

    def second_opinion(self, email_text: str, v, contract: str) -> dict | None:
        """Our classifier reads the same email. It never overrides the AI: it decides whether a person
        must check, with the cost rule in review_policy.py (expected cost of automating > one review)."""
        if self.classifier is None:
            return None
        p = self.classifier.predict(email_text)
        p_cat, p_imp = self.classifier.distribution(email_text)
        ai_cat, ai_imp = v.value("issue_category") or "other", v.value("production_impact") or "none"
        cost = self.policy.expected_cost(ai_cat, ai_imp, contract, p_cat, p_imp)
        out = {**p.as_dict(), "category_agrees": p.category == ai_cat, "impact_agrees": p.impact == ai_imp,
               "expected_cost": round(cost, 2), "cost_review": self.policy.cost_review,
               "why_category": self.classifier.explain(email_text, "category"),
               "why_impact": self.classifier.explain(email_text, "impact"), "review_reasons": []}
        if self.policy.needs_review(cost):
            out["review_reasons"].append(
                f"Second opinion: expected cost of an unchecked mistake is {cost:.1f} reviews (limit "
                f"{self.policy.cost_review:g}). Our classifier reads {p.category.replace('_', ' ')} "
                f"({p.category_confidence:.0%}) with impact {p.impact} ({p.impact_confidence:.0%}); "
                f"the AI read {ai_cat.replace('_', ' ')} with impact {ai_imp}")
        return out

    def process(self, email: IncomingEmail) -> dict:
        """Returns the ticket as a dict. Raises ProviderError if the AI cannot read the email."""
        outputs.check_writable(self.p.log)

        done = outputs.existing(self.p.log)
        if email.fingerprint in done:
            t = outputs.read_json(self.p.tickets, done[email.fingerprint]) or {"ticket_id": done[email.fingerprint]}
            return {**t, "duplicate": True}

        extraction = self.provider.extract(email)                                   # 1. read
        v = verify(extraction, f"{email.subject}\n{email.body}")                   # 2. verify
        d = decide(v, self.erp, email.received, self.today)                         # 3. decide
        opinion = self.second_opinion(f"{email.subject}\n{email.body}", v, d.service_contract)  # check
        if opinion:
            d.review_reasons.extend(opinion["review_reasons"])
        reasons, force_p1 = self.policy.mandatory(                                  #    review
            f"{email.subject}\n{email.body}",
            d.sale.customer_company if d.sale else v.value("customer_company"),
            d.sale.serial_number if d.sale else None, d.warranty_until,
            self.today or date.today(), self.p.db)
        d.review_reasons.extend(reasons)
        if force_p1 and d.priority > 1:
            d.priority, d.priority_reason = 1, d.priority_reason + "; raised to P1 by safety words"
            d.response_due = email.received + timedelta(hours=RESPONSE_HOURS[1])
            if v.value("contact_phone") is None and "contact_phone" not in d.missing_required:
                d.missing_required.append("contact_phone")
        matches = []
        if self.use_manuals and v.value("issue_category") in TECHNICAL:              #    assist
            model = d.sale.product_model if d.sale else self.erp.catalog_model(v.value("product_model"))
            matches = self.manuals.search(f"{email.subject}\n{email.body}", model)

        ticket_id = outputs.next_ticket_id(self.p.log, email.received.year)
        r_subject, r_body = build_reply(ticket_id, email.subject, v, d)

        ticket = {
            "ticket_id": ticket_id,
            "received": email.received.strftime("%Y-%m-%d %H:%M"),
            "from": f"{email.sender_name} <{email.sender_email}>" if email.sender_name else email.sender_email,
            "subject": email.subject,
            "source": email.source,
            "ai_provider": self.provider.name,
            "language": v.language,
            "fields": {k: {"label": label, "value": v.fields[k].value, "status": v.fields[k].status,
                           "note": v.fields[k].note} for k, label in FIELDS},
            "missing_fields": [dict(FIELDS)[k] for k in v.missing],
            "missing_required": d.missing_required,
            "warranty_status": d.warranty_status,
            "warranty_until": d.warranty_until.isoformat() if d.warranty_until else None,
            "service_contract": d.service_contract,
            "erp_match": ({"serial_number": d.sale.serial_number, "product_model": d.sale.product_model,
                           "customer_company": d.sale.customer_company, "sale_date": d.sale.sale_date.isoformat(),
                           "site_location": d.sale.site_location} if d.sale else None),
            "priority": d.priority,
            "priority_reason": d.priority_reason,
            "team": d.team,
            "response_due": d.response_due.strftime("%Y-%m-%d %H:%M"),
            "needs_review": d.needs_review,
            "review_reasons": d.review_reasons,
            "second_opinion": opinion,
            "manual_matches": matches,
            "reply": {"subject": r_subject, "body": r_body},
            "fingerprint": email.fingerprint,
            "duplicate": False,
        }

        outputs.append_log(self.p.log, ticket)                                      # 4. output
        outputs.write_db(self.p.db, ticket)
        ticket["reply_file"] = outputs.write_reply(self.p.replies, ticket).name
        outputs.write_json(self.p.tickets, ticket)
        return ticket
