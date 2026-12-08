"""SQLite persistence for demo customers, orders, returns, and escalations."""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import closing
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

DATABASE_PATH = Path(__file__).with_name("cartcare.sqlite3")
RETURN_WINDOW_DAYS = 7


def connect(db_path: str | Path = DATABASE_PATH) -> sqlite3.Connection:
    connection = sqlite3.connect(str(db_path), timeout=10)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def initialize_database(db_path: str | Path = DATABASE_PATH) -> None:
    with closing(connect(db_path)) as connection, connection:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS customers (
                id INTEGER PRIMARY KEY,
                username TEXT NOT NULL UNIQUE COLLATE NOCASE,
                password_salt BLOB NOT NULL,
                password_hash BLOB NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS orders (
                customer_id INTEGER NOT NULL,
                order_id TEXT NOT NULL,
                status TEXT NOT NULL,
                delivery_date TEXT,
                eta TEXT,
                PRIMARY KEY (customer_id, order_id),
                FOREIGN KEY (customer_id) REFERENCES customers(id) ON DELETE CASCADE
            );
            CREATE TABLE IF NOT EXISTS order_items (
                id TEXT PRIMARY KEY,
                customer_id INTEGER NOT NULL,
                order_id TEXT NOT NULL,
                name TEXT NOT NULL,
                variant TEXT NOT NULL,
                FOREIGN KEY (customer_id, order_id)
                    REFERENCES orders(customer_id, order_id) ON DELETE CASCADE
            );
            CREATE TABLE IF NOT EXISTS return_requests (
                id TEXT PRIMARY KEY,
                customer_id INTEGER NOT NULL,
                order_id TEXT NOT NULL,
                item_id TEXT NOT NULL,
                reason TEXT NOT NULL,
                status TEXT NOT NULL,
                policy_id TEXT NOT NULL,
                policy_text TEXT NOT NULL,
                idempotency_key TEXT NOT NULL,
                created_at TEXT NOT NULL,
                UNIQUE (customer_id, idempotency_key),
                FOREIGN KEY (customer_id, order_id)
                    REFERENCES orders(customer_id, order_id),
                FOREIGN KEY (item_id) REFERENCES order_items(id)
            );
            CREATE TABLE IF NOT EXISTS escalations (
                id TEXT PRIMARY KEY,
                customer_id INTEGER NOT NULL,
                idempotency_key TEXT NOT NULL,
                context_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                UNIQUE (customer_id, idempotency_key),
                FOREIGN KEY (customer_id) REFERENCES customers(id) ON DELETE CASCADE
            );
            """
        )


def create_customer(
    username: str,
    password_salt: bytes,
    password_hash: bytes,
    db_path: str | Path = DATABASE_PATH,
) -> int:
    today = date.today()
    now = datetime.now(timezone.utc).isoformat()
    demo_orders = (
        ("1842", "delivered", (today - timedelta(days=1)).isoformat(), [
            ("item-1842-shirt", "Everyday T-shirt", "Size M"),
        ]),
        ("1843", "delivered", (today - timedelta(days=1)).isoformat(), [
            ("item-1843-shirt", "Everyday T-shirt", "Size M"),
            ("item-1843-shoes", "Canvas Shoes", "Size 8"),
        ]),
        ("1844", "delivered", (today - timedelta(days=10)).isoformat(), [
            ("item-1844-earbuds", "Wireless Earbuds", "Black"),
        ]),
    )
    with closing(connect(db_path)) as connection, connection:
        cursor = connection.execute(
            "INSERT INTO customers (username, password_salt, password_hash, created_at) "
            "VALUES (?, ?, ?, ?)",
            (username, password_salt, password_hash, now),
        )
        customer_id = int(cursor.lastrowid)
        for order_id, status, delivery_date, items in demo_orders:
            connection.execute(
                "INSERT INTO orders (customer_id, order_id, status, delivery_date) "
                "VALUES (?, ?, ?, ?)",
                (customer_id, order_id, status, delivery_date),
            )
            connection.executemany(
                "INSERT INTO order_items (id, customer_id, order_id, name, variant) "
                "VALUES (?, ?, ?, ?, ?)",
                [
                    (f"{customer_id}-{item_id}", customer_id, order_id, name, variant)
                    for item_id, name, variant in items
                ],
            )
    return customer_id


def get_customer_by_username(
    username: str,
    db_path: str | Path = DATABASE_PATH,
) -> sqlite3.Row | None:
    with closing(connect(db_path)) as connection, connection:
        return connection.execute(
            "SELECT id, username, password_salt, password_hash "
            "FROM customers WHERE username = ?",
            (username,),
        ).fetchone()


def get_order_for_customer(
    customer_id: int,
    order_id: str,
    db_path: str | Path = DATABASE_PATH,
) -> dict[str, Any] | None:
    with closing(connect(db_path)) as connection, connection:
        order = connection.execute(
            "SELECT order_id, status, delivery_date, eta FROM orders "
            "WHERE customer_id = ? AND order_id = ?",
            (customer_id, order_id),
        ).fetchone()
        if order is None:
            return None
        items = connection.execute(
            "SELECT id, name, variant FROM order_items "
            "WHERE customer_id = ? AND order_id = ? ORDER BY id",
            (customer_id, order_id),
        ).fetchall()
    return {
        "order_id": order["order_id"],
        "status": order["status"],
        "delivery_date": order["delivery_date"],
        "eta": order["eta"],
        "items": [dict(item) for item in items],
    }


def create_return_request(
    customer_id: int,
    order_id: str,
    item_id: str,
    reason: str,
    policy_id: str,
    policy_text: str,
    idempotency_key: str,
    confirmed: bool,
    db_path: str | Path = DATABASE_PATH,
) -> tuple[str, bool]:
    if not confirmed:
        raise ValueError("Customer confirmation is required before creating a return.")
    if not idempotency_key:
        raise ValueError("An idempotency key is required.")

    with closing(connect(db_path)) as connection, connection:
        connection.execute("BEGIN IMMEDIATE")
        existing = connection.execute(
            "SELECT id FROM return_requests WHERE customer_id = ? AND idempotency_key = ?",
            (customer_id, idempotency_key),
        ).fetchone()
        if existing:
            return str(existing["id"]), False
        existing_open_request = connection.execute(
            "SELECT id FROM return_requests "
            "WHERE customer_id = ? AND order_id = ? AND item_id = ? AND status = 'requested'",
            (customer_id, order_id, item_id),
        ).fetchone()
        if existing_open_request:
            return str(existing_open_request["id"]), False

        order = connection.execute(
            "SELECT delivery_date FROM orders WHERE customer_id = ? AND order_id = ?",
            (customer_id, order_id),
        ).fetchone()
        item = connection.execute(
            "SELECT id FROM order_items "
            "WHERE customer_id = ? AND order_id = ? AND id = ?",
            (customer_id, order_id, item_id),
        ).fetchone()
        if order is None or item is None:
            raise ValueError("Order or item could not be verified for this customer.")
        if not order["delivery_date"]:
            raise ValueError("A delivered order is required before creating a return.")
        days_since_delivery = (date.today() - date.fromisoformat(order["delivery_date"])).days
        if days_since_delivery < 0 or days_since_delivery > RETURN_WINDOW_DAYS:
            raise ValueError("The order is outside the return window.")

        request_id = "RET-" + uuid.uuid4().hex[:12].upper()
        connection.execute(
            "INSERT INTO return_requests "
            "(id, customer_id, order_id, item_id, reason, status, policy_id, policy_text, "
            "idempotency_key, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                request_id,
                customer_id,
                order_id,
                item_id,
                reason,
                "requested",
                policy_id,
                policy_text,
                idempotency_key,
                datetime.now(timezone.utc).isoformat(),
            ),
        )
    return request_id, True


def create_escalation(
    customer_id: int,
    context: dict[str, Any],
    idempotency_key: str,
    db_path: str | Path = DATABASE_PATH,
) -> tuple[str, bool]:
    if not idempotency_key:
        raise ValueError("An idempotency key is required.")
    with closing(connect(db_path)) as connection, connection:
        connection.execute("BEGIN IMMEDIATE")
        existing = connection.execute(
            "SELECT id FROM escalations WHERE customer_id = ? AND idempotency_key = ?",
            (customer_id, idempotency_key),
        ).fetchone()
        if existing:
            return str(existing["id"]), False
        escalation_id = "ESC-" + uuid.uuid4().hex[:12].upper()
        connection.execute(
            "INSERT INTO escalations "
            "(id, customer_id, idempotency_key, context_json, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (
                escalation_id,
                customer_id,
                idempotency_key,
                json.dumps(context, ensure_ascii=False),
                datetime.now(timezone.utc).isoformat(),
            ),
        )
    return escalation_id, True


def get_return_request(
    customer_id: int,
    request_id: str,
    db_path: str | Path = DATABASE_PATH,
) -> dict[str, Any] | None:
    with closing(connect(db_path)) as connection, connection:
        row = connection.execute(
            "SELECT id, order_id, item_id, reason, status, policy_id, policy_text, created_at "
            "FROM return_requests WHERE customer_id = ? AND id = ?",
            (customer_id, request_id),
        ).fetchone()
    return dict(row) if row else None


def get_escalation_context(
    customer_id: int,
    escalation_id: str,
    db_path: str | Path = DATABASE_PATH,
) -> dict[str, Any] | None:
    with closing(connect(db_path)) as connection, connection:
        row = connection.execute(
            "SELECT context_json FROM escalations WHERE customer_id = ? AND id = ?",
            (customer_id, escalation_id),
        ).fetchone()
    return json.loads(row["context_json"]) if row else None
