"""
The ERP, simulated with a SQLite database built from data/erp.sql (fictional data).

Tables: customers, service_contracts, products, units (one row per unit sold).
In a real deployment this module would run the same queries against the ERP.
"""
from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass
from datetime import date
from pathlib import Path


def norm(text: str | None) -> str:
    return re.sub(r"[^0-9A-Z]", "", (text or "").upper())


@dataclass
class Sale:
    serial_number: str
    product_model: str
    customer_company: str
    sale_date: date
    warranty_months: int
    service_contract: str     # None | Standard | Premium
    site_location: str


SALE_SQL = """
SELECT u.serial_number, u.product_model, c.company, u.sale_date, u.warranty_months,
       COALESCE(sc.level, 'None') AS service_contract, u.site_location
FROM units u
JOIN customers c ON c.customer_id = u.customer_id
LEFT JOIN service_contracts sc ON sc.customer_id = u.customer_id
"""


def connect(sql_file: Path) -> sqlite3.Connection:
    """Loads the ERP extract into an in-memory database."""
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    conn.create_function("norm", 1, norm, deterministic=True)
    conn.executescript(Path(sql_file).read_text(encoding="utf-8"))
    return conn


class ERP:
    def __init__(self, sql_file: Path):
        self.conn = connect(sql_file)

    def _sale(self, row) -> Sale | None:
        if row is None:
            return None
        s, m, co, d, w, contract, site = row
        return Sale(s, m, co, date.fromisoformat(d), int(w), contract, site)

    def find_sale(self, serial: str | None) -> Sale | None:
        """'vh 2503 01842' finds VH-2503-01842: the comparison ignores spaces, dashes and case."""
        if not serial:
            return None
        row = self.conn.execute(SALE_SQL + " WHERE norm(u.serial_number) = ?", (norm(serial),)).fetchone()
        return self._sale(row)

    def catalog_model(self, model: str | None) -> str | None:
        """Returns the catalog spelling of a model ('hpu 220' -> 'HPU-220'), or None if unknown."""
        if not model:
            return None
        row = self.conn.execute("SELECT product_model FROM products WHERE norm(product_model) = ?",
                                (norm(model),)).fetchone()
        return row[0] if row else None

    def find_contract(self, customer: str | None) -> str:
        """Service contract of the customer (used when there is no serial number)."""
        key = norm(customer)
        if not key:
            return "None"
        for company, level in self.conn.execute(
                "SELECT c.company, COALESCE(sc.level, 'None') FROM customers c "
                "LEFT JOIN service_contracts sc ON sc.customer_id = c.customer_id"):
            n = norm(company)
            if n and (n in key or key in n):
                return level
        return "None"

    def family(self, model: str | None) -> str | None:
        row = self.conn.execute("SELECT family FROM products WHERE norm(product_model) = ?",
                                (norm(model),)).fetchone() if model else None
        return row[0] if row else None
