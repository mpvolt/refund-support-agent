from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from pathlib import Path
from typing import Any


class CRMStore:
    def __init__(self, data_path: Path):
        self.customers = json.loads(data_path.read_text())
        self._customers = {customer["id"]: customer for customer in self.customers}
        self._orders = {
            order["id"]: (customer, order)
            for customer in self.customers
            for order in customer["orders"]
        }
        self._transient_failures: set[str] = set()
        self._lock = threading.Lock()

    def list_customers(self) -> list[dict[str, Any]]:
        return self.customers

    def get_customer(self, customer_id: str) -> dict[str, Any] | None:
        return self._customers.get(customer_id.upper())

    def get_order(self, order_id: str, retry_attempt: int = 0) -> tuple[dict, dict] | None:
        key = order_id.upper()
        result = self._orders.get(key)
        if not result:
            return None
        order = result[1]
        if (
            order.get("simulate_transient_failure")
            and key not in self._transient_failures
            and retry_attempt == 0
        ):
            self._transient_failures.add(key)
            raise TimeoutError("CRM gateway timed out after 800 ms")
        return result

    def reset_demo_failures(self) -> None:
        self._transient_failures.clear()

    def issue_refund(self, order_id: str) -> dict[str, Any]:
        with self._lock:
            result = self._orders.get(order_id.upper())
            if not result:
                raise ValueError("Order not found")
            order = result[1]
            if order["status"] in {"refunded", "chargeback", "cancelled"}:
                raise ValueError(f"Order status '{order['status']}' prevents a refund")
            order["status"] = "refunded"
            return {
                "refund_id": f"RF-{uuid.uuid4().hex[:8].upper()}",
                "amount": order["amount"],
                "destination": order["payment_method"],
                "status": "submitted",
            }


class TraceStore:
    def __init__(self, db_path: Path):
        self.db_path = db_path
        self.lock = threading.Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS traces (
                    id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    customer_id TEXT,
                    order_id TEXT,
                    outcome TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    payload TEXT NOT NULL
                )
                """
            )

    def save(self, trace: dict[str, Any]) -> None:
        with self.lock, self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO traces
                (id, created_at, customer_id, order_id, outcome, summary, payload)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    trace["id"],
                    trace["created_at"],
                    trace.get("customer_id"),
                    trace.get("order_id"),
                    trace["outcome"],
                    trace["summary"],
                    json.dumps(trace),
                ),
            )

    def list(self, limit: int = 30) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT payload FROM traces ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [json.loads(row["payload"]) for row in rows]
