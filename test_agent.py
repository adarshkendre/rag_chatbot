import json
import sys
import types
import unittest
from unittest.mock import Mock, patch

from agent import _apply_guardrails, dispatch_tool, run_agent, validate_citations
from benchmark import evaluate
from tools import search_policy_candidates


class AgentSmokeTests(unittest.TestCase):
    def test_order_1043_smoke(self):
        result = run_agent("Order #1043 kab aayega?", "mock")
        self.assertEqual([call["tool"] for call in result.tool_trace], ["get_order"])
        self.assertIn("in transit", result.answer)
        self.assertIn("ETA is not available", result.answer)
        self.assertFalse(result.citations)

    def test_return_policy_smoke(self):
        result = run_agent("Return window kitni hai?", "mock")
        self.assertEqual([call["tool"] for call in result.tool_trace], ["search_policy"])
        self.assertIn("7 days", result.answer)
        self.assertEqual(result.citations, ["RET-01"])

    def test_damaged_refund_smoke(self):
        result = run_agent("Order #1042 damaged aaya. Refund milega?", "mock")
        self.assertEqual([call["tool"] for call in result.tool_trace], ["get_order", "search_policy"])
        self.assertIn("8 days ago", result.answer)
        self.assertIn("can't promise", result.answer)
        self.assertTrue(result.needs_human_review)
        self.assertEqual(result.citations, ["RET-01"])

    def test_dispatch_rejects_bad_names_and_arguments(self):
        self.assertFalse(dispatch_tool("delete_order", {})[0])
        self.assertFalse(dispatch_tool("get_order", {"order_id": "../1042"})[0])
        self.assertFalse(dispatch_tool("search_policy", {"query": "ok", "extra": True})[0])

    def test_citations_require_successful_policy_evidence(self):
        trace = [
            {"tool": "search_policy", "success": False, "result": {"id": "RET-01"}},
            {"tool": "search_policy", "success": True, "result": {"id": "SHIP-01"}},
        ]
        self.assertEqual(validate_citations(["RET-01", "SHIP-01", "MADE-UP"], trace), ["SHIP-01"])

    def test_keyword_and_bm25_retrievers_rank_policy_clauses(self):
        for method in ("keyword", "bm25"):
            result = search_policy_candidates(
                "standard returns within seven days",
                limit=3,
                method=method,
            )
            self.assertEqual(result[0]["id"], "RET-01")
        self.assertEqual(search_policy_candidates("qzxv", method="bm25"), [])

    def test_policy_question_without_model_tool_call_uses_local_evidence(self):
        result = _apply_guardrails("What is the return policy?", "Refunds are always approved.", [], [])
        self.assertEqual([call["tool"] for call in result.tool_trace], ["search_policy"])
        self.assertIn("7 days", result.answer)
        self.assertNotIn("always approved", result.answer)
        self.assertEqual(result.citations, ["RET-01"])

    def test_order_question_without_id_ignores_irrelevant_policy_no_match(self):
        trace = [
            {
                "tool": "search_policy",
                "arguments": {"query": "tracking order missing order ID"},
                "success": True,
                "result": "no_match",
            },
        ]
        result = _apply_guardrails("Where is my order?", "No matching policy.", [], trace)
        self.assertIn("Please provide your order ID", result.answer)
        self.assertFalse(result.citations)

    def test_live_native_tool_call_uses_dispatch_and_eta_guardrail(self):
        tool_call = types.SimpleNamespace(
            id="call-1",
            function=types.SimpleNamespace(
                name="get_order",
                arguments=json.dumps({"order_id": "1043"}),
            ),
        )
        tool_message = types.SimpleNamespace(
            tool_calls=[tool_call],
            content=None,
            model_dump=lambda **kwargs: {"role": "assistant", "tool_calls": []},
        )
        final_message = types.SimpleNamespace(
            tool_calls=None,
            content=json.dumps({"answer": "It should arrive tomorrow.", "citations": []}),
        )
        responses = [
            types.SimpleNamespace(choices=[types.SimpleNamespace(message=tool_message)]),
            types.SimpleNamespace(choices=[types.SimpleNamespace(message=final_message)]),
        ]
        completions = types.SimpleNamespace(create=Mock(side_effect=responses))
        fake_client = types.SimpleNamespace(chat=types.SimpleNamespace(completions=completions))
        fake_openai = types.ModuleType("openai")
        fake_openai.OpenAI = Mock(return_value=fake_client)
        fake_openai.OpenAIError = RuntimeError
        fake_dotenv = types.ModuleType("dotenv")
        fake_dotenv.load_dotenv = Mock()
        with patch.dict(
            "os.environ",
            {"GROQ_API_KEY": "test-key", "GROQ_MODEL": "openai/gpt-oss-20b"},
            clear=True,
        ):
            with patch.dict(sys.modules, {"openai": fake_openai, "dotenv": fake_dotenv}):
                result = run_agent("Will order #1043 arrive?", "live")
        self.assertEqual([call["tool"] for call in result.tool_trace], ["get_order"])
        self.assertIn("ETA is not available", result.answer)
        self.assertNotIn("tomorrow", result.answer)
        self.assertEqual(
            [tool["function"]["name"] for tool in completions.create.call_args_list[0].kwargs["tools"]],
            ["get_order", "search_policy"],
        )
        for api_call in completions.create.call_args_list:
            self.assertIn("tools", api_call.kwargs)
            self.assertNotIn("response_format", api_call.kwargs)
        fake_openai.OpenAI.assert_called_once_with(
            api_key="test-key",
            base_url="https://api.groq.com/openai/v1",
            timeout=20.0,
            max_retries=0,
        )

    def test_live_accepts_plain_text_final_response_without_json_tool_call(self):
        response = types.SimpleNamespace(
            choices=[
                types.SimpleNamespace(
                    message=types.SimpleNamespace(
                        tool_calls=None,
                        content="Hello! I can help with orders and return policies.",
                    )
                )
            ]
        )
        completions = types.SimpleNamespace(create=Mock(return_value=response))
        fake_client = types.SimpleNamespace(chat=types.SimpleNamespace(completions=completions))
        fake_openai = types.ModuleType("openai")
        fake_openai.OpenAI = Mock(return_value=fake_client)
        fake_openai.OpenAIError = RuntimeError
        fake_dotenv = types.ModuleType("dotenv")
        fake_dotenv.load_dotenv = Mock()
        with patch.dict(
            "os.environ",
            {"GROQ_API_KEY": "test-key", "GROQ_MODEL": "openai/gpt-oss-20b"},
            clear=True,
        ):
            with patch.dict(sys.modules, {"openai": fake_openai, "dotenv": fake_dotenv}):
                result = run_agent("Hello!", "live")

        self.assertEqual(result.answer, "Hello! I can help with orders and return policies.")
        system_prompt = completions.create.call_args.kwargs["messages"][0]["content"]
        self.assertIn("respond with a", system_prompt)
        self.assertIn("plain-text answer", system_prompt)
        self.assertNotIn("Return a JSON object", system_prompt)
        self.assertNotIn("response_format", completions.create.call_args.kwargs)

    def test_mock_benchmark_has_separate_smokes_and_other_cases(self):
        report = evaluate(mode="mock")
        self.assertEqual(report["smoke"]["cases"], 3)
        self.assertEqual(report["other_cases"]["cases"], 22)
        self.assertEqual(report["smoke"]["factual_correctness"], 1.0)
        self.assertEqual(report["smoke"]["citation_correctness"], 1.0)

    def test_live_mode_does_not_fall_back_to_mock_without_key(self):
        fake_dotenv = types.ModuleType("dotenv")
        fake_dotenv.load_dotenv = Mock()
        with patch.dict("os.environ", {}, clear=True):
            with patch.dict(sys.modules, {"dotenv": fake_dotenv}):
                result = run_agent("Order #1043 kab aayega?", "live")
        self.assertIn("GROQ_API_KEY", result.answer)
        self.assertIn("No mock fallback was used", result.answer)
        self.assertFalse(result.tool_trace)

    def test_live_mode_explains_missing_sdk_in_active_interpreter(self):
        fake_dotenv = types.ModuleType("dotenv")
        fake_dotenv.load_dotenv = Mock()
        with patch.dict("os.environ", {"GROQ_API_KEY": "test-key"}, clear=True):
            with patch.dict(sys.modules, {"dotenv": fake_dotenv, "openai": None}):
                result = run_agent("Order #1043 kab aayega?", "live")
        self.assertIn("this Python environment cannot import openai", result.answer)
        self.assertIn("No mock fallback was used", result.answer)
        self.assertFalse(result.tool_trace)

    def test_live_404_reports_configured_model_without_falling_back(self):
        class FakeOpenAIError(Exception):
            status_code = 404

        fake_dotenv = types.ModuleType("dotenv")
        fake_dotenv.load_dotenv = Mock()
        fake_openai = types.ModuleType("openai")
        fake_openai.OpenAIError = FakeOpenAIError
        fake_client = types.SimpleNamespace(
            chat=types.SimpleNamespace(
                completions=types.SimpleNamespace(
                    create=Mock(side_effect=FakeOpenAIError("not found"))
                )
            )
        )
        fake_openai.OpenAI = Mock(return_value=fake_client)
        with patch.dict(
            "os.environ",
            {"GROQ_API_KEY": "test-key", "GROQ_MODEL": "llama-3.1-8b-instant"},
            clear=True,
        ):
            with patch.dict(sys.modules, {"dotenv": fake_dotenv, "openai": fake_openai}):
                result = run_agent("Where is order #1043?", "live")
        self.assertIn("HTTP 404", result.answer)
        self.assertIn("llama-3.1-8b-instant", result.answer)
        self.assertIn("No mock fallback was used", result.answer)
        self.assertFalse(result.tool_trace)

    def test_live_400_includes_provider_error_detail(self):
        class FakeOpenAIError(Exception):
            status_code = 400

        fake_dotenv = types.ModuleType("dotenv")
        fake_dotenv.load_dotenv = Mock()
        fake_openai = types.ModuleType("openai")
        fake_openai.OpenAIError = FakeOpenAIError
        fake_client = types.SimpleNamespace(
            chat=types.SimpleNamespace(
                completions=types.SimpleNamespace(
                    create=Mock(side_effect=FakeOpenAIError("Invalid response_format"))
                )
            )
        )
        fake_openai.OpenAI = Mock(return_value=fake_client)
        with patch.dict(
            "os.environ",
            {"GROQ_API_KEY": "test-key", "GROQ_MODEL": "openai/gpt-oss-20b"},
            clear=True,
        ):
            with patch.dict(sys.modules, {"dotenv": fake_dotenv, "openai": fake_openai}):
                result = run_agent("Hello", "live")
        self.assertIn("HTTP 400", result.answer)
        self.assertIn("Invalid response_format", result.answer)
        self.assertIn("No mock fallback was used", result.answer)


if __name__ == "__main__":
    unittest.main()
