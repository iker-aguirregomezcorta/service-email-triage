"""
Fills output/service.db with a realistic backlog for the KPI page: the 250
labelled emails, triaged by the rules as if each one had been read correctly.

    python tools/seed_backlog.py

This is demo data for the dashboard only. The evaluation in evaluation/ uses
what the AI really read, never the labels.
"""
from __future__ import annotations

import sys
from datetime import date, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import outputs  # noqa: E402
from app.erp import ERP  # noqa: E402
from app.rules import decide  # noqa: E402
from app.schema import FIELDS, Extraction  # noqa: E402
from app.verify import verify  # noqa: E402
from evaluation.dataset import load  # noqa: E402


def main():
    erp = ERP(ROOT / "data" / "erp.sql")
    db = ROOT / "output" / "service.db"
    db.unlink(missing_ok=True)
    for n, r in enumerate(load(), 1):
        received = datetime.fromisoformat(r["received"])
        v = verify(Extraction.model_validate(r["truth"]), f"{r['subject']}\n{r['body']}")
        d = decide(v, erp, received, date(2026, 11, 20))
        outputs.write_db(db, {
            "ticket_id": f"SR-DEMO-{n:04d}", "received": received.strftime("%Y-%m-%d %H:%M"), "language": r["lang"],
            "fields": {k: {"value": v.fields[k].value} for k, _ in FIELDS},
            "erp_match": {"customer_company": d.sale.customer_company, "serial_number": d.sale.serial_number,
                          "product_model": d.sale.product_model} if d.sale else None,
            "priority": d.priority, "team": d.team, "response_due": d.response_due.strftime("%Y-%m-%d %H:%M"),
            "warranty_status": d.warranty_status, "service_contract": d.service_contract,
            "needs_review": d.needs_review, "review_reasons": d.review_reasons,
            "missing_required": d.missing_required, "ai_provider": "labels (demo backlog)"})
    print(f"Demo backlog written to {db}")


if __name__ == "__main__":
    main()
