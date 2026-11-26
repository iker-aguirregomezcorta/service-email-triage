"""
When does a person have to look at a ticket? Two kinds of rule, both editable in config/*.csv.

1. Cost rule (the threshold). Our classifier gives calibrated probabilities for the category
   and the production impact. For every alternative reading we work out what the AI's ticket
   would have got wrong (priority too low, too high, wrong team) and what that costs, measured
   in "reviews" (1 = one person checking one ticket). If the expected cost of automating is
   higher than the cost of a review, the ticket goes to a person:

       review  if  sum_alt p(alt) * cost(AI decision, alt decision)  >  cost_review

   With a single kind of error this is Chow's reject rule (Chow 1970): automate only if the
   confidence is at least 1 - cost_review / cost_error. Costs are business parameters, not
   values tuned on the test set, so the rule cannot overfit the evaluation.

2. Mandatory rules. Some tickets always go to a person, whatever the models say:
   priority customers, safety words (also forces P1), warranty close to its end date,
   a unit failing repeatedly, and text that looks like an attack or cannot be read.
   Each rule writes its reason on the ticket.
"""
from __future__ import annotations

import csv
import re
import sqlite3
import unicodedata
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

from .rules import TEAM, priority_for, same_company


def fold(s: str) -> str:
    return unicodedata.normalize("NFKD", s.lower()).encode("ascii", "ignore").decode()


def _rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as f:
        return [{k.strip(): (v or "").strip() for k, v in r.items()} for r in csv.DictReader(f)]


@dataclass
class Policy:
    cost_review: float = 1
    cost_under_priority: float = 20
    cost_over_priority: float = 3
    cost_wrong_team: float = 10
    warranty_edge_days: int = 30
    repeat_failures: int = 3
    repeat_window_days: int = 90
    priority_customers: list[dict] = field(default_factory=list)
    safety: list[tuple[re.Pattern, str, str]] = field(default_factory=list)
    suspicious: list[tuple[re.Pattern, str]] = field(default_factory=list)

    @classmethod
    def load(cls, folder: Path) -> "Policy":
        p = cls()
        for r in _rows(folder / "review_policy.csv"):
            if hasattr(p, r["parameter"]):
                kind = type(getattr(p, r["parameter"]))
                setattr(p, r["parameter"], kind(float(r["value"])))
        p.priority_customers = _rows(folder / "priority_customers.csv")
        for r in _rows(folder / "safety_keywords.csv"):
            tail = r"\w*" if r.get("match") == "prefix" else r"\b"
            p.safety.append((re.compile(r"\b" + re.escape(fold(r["keyword"])) + tail), r["keyword"], r["reason"]))
        p.suspicious = [(re.compile(r["pattern"], re.I), r["reason"]) for r in _rows(folder / "suspicious_patterns.csv")]
        return p

    def with_costs(self, **costs) -> "Policy":
        return Policy(**{**self.__dict__, **costs})

    # ------------------------------------------------------------------ cost rule
    def error_cost(self, decided: tuple[int, str], right: tuple[int, str]) -> float:
        (p1, t1), (p2, t2) = decided, right
        c = self.cost_under_priority if p1 > p2 else self.cost_over_priority if p1 < p2 else 0
        return c + (self.cost_wrong_team if t1 != t2 else 0)

    def expected_cost(self, ai_category: str, ai_impact: str | None, contract: str,
                      p_category: dict[str, float], p_impact: dict[str, float]) -> float:
        """Expected cost of sending the AI's ticket without review, under the classifier's beliefs.

        p(category, impact) = p(category) * p(impact): the two heads are treated as independent.
        """
        decided = (priority_for(ai_category, ai_impact, contract)[0], TEAM.get(ai_category, "Customer Service"))
        total = 0.0
        for c, pc in p_category.items():
            for i, pi in p_impact.items():
                right = (priority_for(c, i, contract)[0], TEAM.get(c, "Customer Service"))
                total += pc * pi * self.error_cost(decided, right)
        return total

    def needs_review(self, expected: float) -> bool:
        return expected > self.cost_review

    # ------------------------------------------------------------- mandatory rules
    def mandatory(self, text: str, customer: str | None, serial: str | None, warranty_until: date | None,
                  today: date, history_db: Path | None = None) -> tuple[list[str], bool]:
        """Returns (review reasons, force P1)."""
        reasons, force_p1 = [], False
        t = fold(text)

        if customer:
            for r in self.priority_customers:
                if same_company(customer, r["customer_company"]) and fold(r["customer_company"])[:4] == fold(customer)[:4]:
                    reasons.append(f"Priority customer: {r['customer_company']} ({r['reason']})")
                    break

        found = {}
        for rx, _kw, why in self.safety:
            m = rx.search(t)
            if m and why not in found:
                found[why] = m.group()
        if found:
            force_p1 = True
            reasons.append("Safety words in the email (" + "; ".join(f"{w}: '{k}'" for w, k in found.items())
                           + "): set to P1, a person must call the customer")

        for rx, why in self.suspicious:
            if rx.search(text):
                reasons.append(f"Suspicious text: {why}. The AI's reading must not be trusted as is")
                break
        words = re.findall(r"[^\W\d_]{2,}", text)
        letters = sum(ch.isalpha() for ch in text)
        if len(words) < 6 or letters < 0.5 * max(len(text.strip()), 1):
            reasons.append("The email is too short or mostly not text: it cannot be read reliably")

        if warranty_until:
            days = (warranty_until - today).days
            if 0 <= days < self.warranty_edge_days:
                reasons.append(f"Warranty ends in {days} days: confirm the failure date before promising anything")
            elif -self.warranty_edge_days < days < 0:
                reasons.append(f"Warranty ended {-days} days ago: confirm the failure date before refusing")

        if serial and history_db and history_db.exists():
            since = (today - timedelta(days=self.repeat_window_days)).isoformat()
            try:
                with sqlite3.connect(history_db) as db:
                    n = db.execute("SELECT COUNT(*) FROM tickets WHERE serial_number = ? AND received >= ?",
                                   (serial, since)).fetchone()[0]
            except sqlite3.Error:
                n = 0
            if n + 1 >= self.repeat_failures:
                reasons.append(f"Repeat failure: ticket number {n + 1} for {serial} in {self.repeat_window_days} days")
        return reasons, force_p1
