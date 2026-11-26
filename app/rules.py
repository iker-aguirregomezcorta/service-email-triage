"""
Deterministic business rules. This is where every decision is made.

Given the verified fields and the ERP, the rules decide:
  - warranty status        (from the sale date in the ERP, never from the email)
  - service contract       (from the ERP)
  - priority P1-P4         (production impact, category and contract)
  - team                   (from the category)
  - first-response due time (from the priority)
  - which information is still missing to act on the request
  - whether a person must review the ticket, and why

Same input, same output, every time; and every decision has a written reason.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timedelta

from .erp import ERP, Sale, norm
from .schema import IssueCategory as C
from .schema import ProductionImpact as I
from .verify import Verified

TECHNICAL = {C.MECHANICAL_FAILURE.value, C.LEAK.value, C.NOISE_VIBRATION.value, C.PERFORMANCE.value}

TEAM = {
    C.MECHANICAL_FAILURE.value: "Field Service",
    C.LEAK.value: "Field Service",
    C.NOISE_VIBRATION.value: "Field Service",
    C.PERFORMANCE.value: "Application Engineering",
    C.SPARE_PARTS.value: "Parts Desk",
    C.INSTALLATION.value: "Commissioning",
    C.DOCUMENTATION.value: "Customer Service",
    C.OTHER.value: "Customer Service",
}

RESPONSE_HOURS = {1: 4, 2: 8, 3: 24, 4: 72}

# What each kind of request needs before the team can act on it.
REQUIRED = {
    "technical": ["serial_number", "production_impact", "site_location"],
    C.SPARE_PARTS.value: ["product_model", "order_reference"],
    C.INSTALLATION.value: ["order_reference", "site_location"],
    C.DOCUMENTATION.value: ["product_model"],   # a serial number also identifies the product
    C.OTHER.value: ["product_model", "serial_number", "production_impact"],
}


def add_months(d: date, months: int) -> date:
    y, m = divmod(d.month - 1 + months, 12)
    y, m = d.year + y, m + 1
    days = [31, 29 if y % 4 == 0 and (y % 100 != 0 or y % 400 == 0) else 28,
            31, 30, 31, 30, 31, 31, 30, 31, 30, 31][m - 1]
    return date(y, m, min(d.day, days))


def same_company(a: str | None, b: str | None) -> bool:
    """'Brennan Packaging' matches 'Brennan Packaging Ltd'; different companies do not."""
    if not a or not b:
        return True                       # nothing to compare
    a_, b_ = norm(a), norm(b)
    return a_ in b_ or b_ in a_ or norm(a.split()[0]) == norm(b.split()[0])


def priority_for(category: str, impact: str | None, contract: str) -> tuple[int, str]:
    """P1-P4 from the request type, the production impact and the service contract."""
    if category == C.DOCUMENTATION.value:
        priority, reason = 4, "Documentation request"
    elif category == C.SPARE_PARTS.value:
        priority, reason = (1, "Spare parts with production stopped") if impact == I.STOPPED.value \
            else (3, "Spare parts request")
    elif category == C.INSTALLATION.value:
        priority, reason = 3, "Installation / commissioning request"
    elif impact == I.STOPPED.value:
        priority, reason = 1, "Production stopped"
    elif impact == I.DEGRADED.value:
        priority, reason = 2, "Production degraded"
    elif impact == I.NONE.value:
        priority, reason = 3, "No impact on production"
    else:
        priority, reason = 3, "Production impact not stated"
    if contract == "Premium" and priority > 1:
        priority -= 1
        reason += "; raised one level by Premium contract"
    return priority, reason


@dataclass
class Decision:
    warranty_status: str                  # in_warranty | expired | unknown | serial_not_found | erp_mismatch
    warranty_until: date | None
    service_contract: str
    priority: int
    priority_reason: str
    team: str
    response_due: datetime
    missing_required: list[str] = field(default_factory=list)
    review_reasons: list[str] = field(default_factory=list)
    sale: Sale | None = None

    @property
    def needs_review(self) -> bool:
        return bool(self.review_reasons)


def decide(v: Verified, erp: ERP, received: datetime, today: date | None = None) -> Decision:
    today = today or date.today()
    category = v.value("issue_category") or C.OTHER.value
    impact = v.value("production_impact")
    serial = v.value("serial_number")
    customer = v.value("customer_company")
    review: list[str] = []

    # --- ERP lookup and warranty (facts come from the ERP, not from the email)
    sale = erp.find_sale(serial)
    if serial and sale is None:
        status, until = "serial_not_found", None
        review.append(f"Serial number {serial} is not in the ERP (typo?)")
    elif sale is None:
        status, until = "unknown", None
    else:
        until = add_months(sale.sale_date, sale.warranty_months)
        status = "in_warranty" if today <= until else "expired"
        if not same_company(customer, sale.customer_company):
            review.append(f"Serial {sale.serial_number} is registered to {sale.customer_company}, "
                          f"not to {customer}")
        model = erp.catalog_model(v.value("product_model"))
        if model and model != sale.product_model:
            review.append(f"Serial {sale.serial_number} is a {sale.product_model}, the email says {model}")
        if review:
            status = "erp_mismatch"       # do not tell the customer anything about warranty until checked

    contract = sale.service_contract if sale else erp.find_contract(customer)

    # --- priority
    priority, reason = priority_for(category, impact, contract)

    # --- missing information needed to act
    needed = REQUIRED["technical"] if category in TECHNICAL else REQUIRED.get(category, [])
    missing = [k for k in needed if v.value(k) is None]
    if category == C.DOCUMENTATION.value and serial:
        missing = [k for k in missing if k != "product_model"]
    if category in TECHNICAL and sale is not None:
        missing = [k for k in missing if k != "site_location"]   # the ERP knows the site
    if priority == 1 and v.value("contact_phone") is None:
        missing.append("contact_phone")

    # --- other reasons for a human to look at it
    if v.value("issue_category") in (None, C.OTHER.value):
        review.append("The AI could not classify the request")
    for k in v.unverified:
        review.append(f"{k.replace('_', ' ').capitalize()} returned by the AI was not in the email")

    return Decision(
        warranty_status=status, warranty_until=until, service_contract=contract,
        priority=priority, priority_reason=reason, team=TEAM.get(category, "Customer Service"),
        response_due=received + timedelta(hours=RESPONSE_HOURS[priority]),
        missing_required=missing, review_reasons=review, sale=sale,
    )
