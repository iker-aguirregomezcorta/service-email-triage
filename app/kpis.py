"""
Service KPIs, in plain SQL.

The ticket store (output/service.db, written by every triage) is attached to the
ERP database, so a query can join tickets with the units sold and the service
contracts. Each KPI is returned with its SQL, so the web page shows both.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

from .erp import connect

KPIS: list[tuple[str, str, str]] = [
    ("backlog", "Open tickets by priority and team", """
SELECT 'P' || priority AS priority, team, COUNT(*) AS tickets
FROM t.tickets
GROUP BY priority, team
ORDER BY priority, tickets DESC"""),
    ("review", "Tickets a person must check, and why", """
SELECT CASE
         WHEN review_reasons LIKE '%not in the ERP%'     THEN 'Serial not in the ERP'
         WHEN review_reasons LIKE '%registered to%'      THEN 'Serial of another customer'
         WHEN review_reasons LIKE '%the email says%'     THEN 'Serial and model do not match'
         WHEN review_reasons LIKE '%Second opinion%'     THEN 'Classifier disagrees with the AI'
         WHEN review_reasons LIKE '%was not in the email%' THEN 'AI value discarded'
         WHEN review_reasons LIKE '%could not classify%' THEN 'Unclassified request'
         ELSE 'Other' END AS reason,
       COUNT(*) AS tickets,
       ROUND(100.0 * COUNT(*) / (SELECT COUNT(*) FROM t.tickets), 1) AS pct_of_all
FROM t.tickets
WHERE needs_review = 1
GROUP BY reason
ORDER BY tickets DESC"""),
    ("warranty", "Technical tickets by warranty status (cost exposure)", """
SELECT warranty_status, COUNT(*) AS tickets,
       SUM(service_contract = 'Premium') AS premium_customers
FROM t.tickets
WHERE issue_category IN ('mechanical_failure', 'leak', 'noise_vibration', 'performance')
GROUP BY warranty_status
ORDER BY tickets DESC"""),
    ("products", "Incidents per 100 units sold, by product", """
SELECT p.product_model, p.family,
       COUNT(DISTINCT u.serial_number) AS units_sold,
       COUNT(tk.ticket_id) AS technical_tickets,
       ROUND(100.0 * COUNT(tk.ticket_id) / COUNT(DISTINCT u.serial_number), 1) AS per_100_units
FROM products p
JOIN units u ON u.product_model = p.product_model
LEFT JOIN t.tickets tk ON tk.serial_number = u.serial_number
     AND tk.issue_category IN ('mechanical_failure', 'leak', 'noise_vibration', 'performance')
GROUP BY p.product_model, p.family
ORDER BY per_100_units DESC"""),
    ("customers", "Customers with the most tickets", """
SELECT tk.customer_company, COALESCE(sc.level, 'unknown') AS contract,
       COUNT(*) AS tickets, SUM(tk.priority = 1) AS p1
FROM t.tickets tk
LEFT JOIN customers c ON c.company = tk.customer_company
LEFT JOIN service_contracts sc ON sc.customer_id = c.customer_id
WHERE tk.customer_company IS NOT NULL
GROUP BY tk.customer_company, contract
ORDER BY tickets DESC, p1 DESC
LIMIT 8"""),
    ("language", "Tickets by email language", """
SELECT language, COUNT(*) AS tickets,
       ROUND(AVG(needs_review) * 100, 1) AS pct_review
FROM t.tickets
GROUP BY language
ORDER BY tickets DESC"""),
]


def run(erp_sql: Path, tickets_db: Path) -> list[dict]:
    if not tickets_db.exists():
        return []
    conn = connect(erp_sql)
    conn.execute("ATTACH DATABASE ? AS t", (str(tickets_db),))
    out = []
    for key, title, sql in KPIS:
        try:
            cur = conn.execute(sql)
            out.append({"key": key, "title": title, "sql": sql.strip(),
                        "columns": [c[0] for c in cur.description], "rows": cur.fetchall()})
        except sqlite3.Error as e:
            out.append({"key": key, "title": title, "sql": sql.strip(), "error": str(e), "columns": [], "rows": []})
    conn.close()
    return out
