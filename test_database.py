from contextlib import closing
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from auth import AuthenticationError, authenticate_customer, register_customer
from agent import run_agent
from database import create_return_request, get_order_for_customer, initialize_database


class CustomerDatabaseTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "cartcare-test.sqlite3"
        initialize_database(self.db_path)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_password_auth_and_customer_order_isolation(self):
        first_id, _ = register_customer("customer-one", "correct-horse-battery", self.db_path)
        second_id, _ = register_customer("customer-two", "another-secure-password", self.db_path)
        with closing(sqlite3.connect(self.db_path)) as connection, connection:
            connection.execute(
                "INSERT INTO orders (customer_id, order_id, status, delivery_date) "
                "VALUES (?, ?, ?, ?)",
                (first_id, "9001", "delivered", "2026-12-06"),
            )

        self.assertEqual(authenticate_customer("CUSTOMER-ONE", "correct-horse-battery", self.db_path)[0], first_id)
        self.assertIsNone(authenticate_customer("customer-one", "wrong-password", self.db_path))
        self.assertIsNotNone(get_order_for_customer(first_id, "1842", self.db_path))
        self.assertIsNotNone(get_order_for_customer(first_id, "9001", self.db_path))
        self.assertIsNone(get_order_for_customer(second_id, "9001", self.db_path))
        with patch(
            "agent.get_order_for_customer",
            side_effect=lambda owner_id, order_id: get_order_for_customer(
                owner_id,
                order_id,
                self.db_path,
            ),
        ):
            result = run_agent("Where is order #9001?", "mock", customer_id=second_id)
        self.assertIn("couldn't find order #9001", result.answer)

    def test_signup_rejects_short_password_and_duplicate_username(self):
        with self.assertRaises(AuthenticationError):
            register_customer("customer-one", "short", self.db_path)
        register_customer("customer-one", "correct-horse-battery", self.db_path)
        with self.assertRaises(AuthenticationError):
            register_customer("CUSTOMER-ONE", "another-secure-password", self.db_path)

    def test_return_requires_confirmation_and_is_idempotent(self):
        customer_id, _ = register_customer(
            "customer-one",
            "correct-horse-battery",
            self.db_path,
        )
        order = get_order_for_customer(customer_id, "1842", self.db_path)
        item_id = order["items"][0]["id"]
        arguments = {
            "customer_id": customer_id,
            "order_id": "1842",
            "item_id": item_id,
            "reason": "wrong_size",
            "policy_id": "RET-01",
            "policy_text": "Standard returns are allowed within 7 days of delivery.",
            "idempotency_key": "draft-1",
        }
        with self.assertRaises(ValueError):
            create_return_request(**arguments, confirmed=False, db_path=self.db_path)

        first_id, created = create_return_request(
            **arguments,
            confirmed=True,
            db_path=self.db_path,
        )
        retry_id, created_on_retry = create_return_request(
            **arguments,
            confirmed=True,
            db_path=self.db_path,
        )
        new_draft_arguments = {**arguments, "idempotency_key": "draft-retried"}
        repeated_id, created_for_new_draft = create_return_request(
            **new_draft_arguments,
            confirmed=True,
            db_path=self.db_path,
        )
        self.assertTrue(created)
        self.assertFalse(created_on_retry)
        self.assertFalse(created_for_new_draft)
        self.assertEqual(first_id, retry_id)
        self.assertEqual(first_id, repeated_id)

    def test_expired_return_is_rejected_by_storage_layer(self):
        customer_id, _ = register_customer(
            "customer-one",
            "correct-horse-battery",
            self.db_path,
        )
        order = get_order_for_customer(customer_id, "1844", self.db_path)
        with self.assertRaisesRegex(ValueError, "outside the return window"):
            create_return_request(
                customer_id=customer_id,
                order_id="1844",
                item_id=order["items"][0]["id"],
                reason="wrong_size",
                policy_id="RET-01",
                policy_text="Standard returns are allowed within 7 days of delivery.",
                idempotency_key="expired-draft",
                confirmed=True,
                db_path=self.db_path,
            )


if __name__ == "__main__":
    unittest.main()
