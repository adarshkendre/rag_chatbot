from contextlib import closing
import sqlite3
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from auth import register_customer
from database import (
    get_escalation_context,
    initialize_database,
)
from return_workflow import (
    _groq_json,
    confirm_return,
    looks_like_return_request,
    process_return_message,
)


class ReturnWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "returns.sqlite3"
        initialize_database(self.db_path)
        self.customer_id, _ = register_customer(
            "return-customer",
            "correct-horse-battery",
            self.db_path,
        )

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_eligible_return_waits_for_confirmation_then_creates_once(self):
        result = process_return_message(
            self.customer_id,
            "Order #1842 kal deliver hua, but mujhe wrong size mila. Return ho sakta hai?",
            db_path=self.db_path,
        )
        self.assertEqual(result.state, "awaiting_confirmation")
        self.assertTrue(result.eligibility["eligible"])
        self.assertEqual(result.policy_clause["id"], "RET-01")
        self.assertIsNotNone(result.pending_return)

        action = confirm_return(self.customer_id, result.pending_return, True, self.db_path)
        retry = confirm_return(self.customer_id, result.pending_return, True, self.db_path)
        self.assertTrue(action["created"])
        self.assertFalse(retry["created"])
        self.assertEqual(action["id"], retry["id"])

    def test_multiple_items_require_clarification_then_allow_correction(self):
        first = process_return_message(
            self.customer_id,
            "Order #1843 was delivered yesterday and the size is wrong.",
            db_path=self.db_path,
        )
        self.assertEqual(first.state, "need_item")
        self.assertEqual(len(first.clarification_items), 2)

        corrected = process_return_message(
            self.customer_id,
            "Everyday T-shirt",
            conversation_context="Order #1843 wrong size return",
            db_path=self.db_path,
        )
        self.assertEqual(corrected.state, "awaiting_confirmation")
        self.assertEqual(corrected.pending_return["item_name"], "Everyday T-shirt")

    def test_expired_return_escalates_with_policy_and_decision_context(self):
        result = process_return_message(
            self.customer_id,
            "Order #1844 arrived yesterday but I need to return the earbuds.",
            db_path=self.db_path,
        )
        self.assertEqual(result.state, "escalated")
        self.assertFalse(result.action["return_created"])
        self.assertEqual(result.policy_clause["id"], "RET-01")

        context = get_escalation_context(
            self.customer_id,
            result.action["id"],
            self.db_path,
        )
        self.assertEqual(context["order"]["order_id"], "1844")
        self.assertEqual(context["policy_clause"]["id"], "RET-01")
        self.assertIn("outside", context["escalation_reason"])
        self.assertIn("no return request", context["action_taken"])

    def test_exception_is_persisted_even_if_live_explanation_fails(self):
        with patch(
            "return_workflow._interpret",
            return_value={
                "order_id": "1844",
                "item_name": "Wireless Earbuds",
                "reason": "other",
            },
        ), patch(
            "return_workflow._explain",
            side_effect=RuntimeError("provider unavailable"),
        ):
            result = process_return_message(
                self.customer_id,
                "Please return order #1844.",
                mode="live",
                db_path=self.db_path,
            )
        self.assertEqual(result.state, "escalated")
        self.assertIn("provider unavailable", result.answer)
        self.assertIsNotNone(
            get_escalation_context(
                self.customer_id,
                result.action["id"],
                self.db_path,
            )
        )

    def test_customer_cannot_start_return_for_another_accounts_order(self):
        other_customer, _ = register_customer(
            "other-customer",
            "another-secure-password",
            self.db_path,
        )
        with closing(sqlite3.connect(self.db_path)) as connection, connection:
            connection.execute(
                "INSERT INTO orders (customer_id, order_id, status, delivery_date) "
                "VALUES (?, ?, ?, ?)",
                (self.customer_id, "7777", "delivered", "2026-12-06"),
            )
        result = process_return_message(
            other_customer,
            "Return order #7777 because of wrong size",
            db_path=self.db_path,
        )
        self.assertEqual(result.state, "not_found")

    def test_return_policy_question_is_not_misrouted_as_a_return_request(self):
        self.assertFalse(looks_like_return_request("What is the return policy?"))
        self.assertFalse(looks_like_return_request("How many days after delivery can I return it?"))
        self.assertTrue(looks_like_return_request("Can I return order #1842?"))

    def test_structured_groq_calls_use_json_mode_without_tools(self):
        response = types.SimpleNamespace(
            choices=[
                types.SimpleNamespace(
                    message=types.SimpleNamespace(content='{"order_id":"1842"}')
                )
            ]
        )
        completions = types.SimpleNamespace(create=Mock(return_value=response))
        client = types.SimpleNamespace(
            chat=types.SimpleNamespace(completions=completions)
        )
        fake_openai = types.ModuleType("openai")
        fake_openai.OpenAI = Mock(return_value=client)
        fake_openai.OpenAIError = RuntimeError
        fake_dotenv = types.ModuleType("dotenv")
        fake_dotenv.load_dotenv = Mock()
        with patch.dict(
            "os.environ",
            {"GROQ_API_KEY": "test-key", "GROQ_MODEL": "test-model"},
            clear=True,
        ):
            with patch.dict(
                sys.modules,
                {"openai": fake_openai, "dotenv": fake_dotenv},
            ):
                payload = _groq_json("classify", "order #1842", "test-model")

        self.assertEqual(payload["order_id"], "1842")
        request = completions.create.call_args.kwargs
        self.assertEqual(request["response_format"], {"type": "json_object"})
        self.assertNotIn("tools", request)
        self.assertNotIn("tool_choice", request)


if __name__ == "__main__":
    unittest.main()
