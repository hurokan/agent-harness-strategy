import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from src.agent_harness import AgentHarness, ToolNotAllowed
from src.claude_model import (
    ClaudeModel,
    ClaudeModelError,
    ClaudeRequest,
    load_dotenv,
)
from src.demo import ALLOWED_TOOLS, build_registry


KEY = "test-api-key"


def text_response(text: str) -> dict:
    return {"content": [{"type": "text", "text": text}], "stop_reason": "end_turn"}


def tool_response(name: str, arguments: dict, call_id: str = "toolu_remote_1") -> dict:
    return {
        "content": [{
            "type": "tool_use",
            "id": call_id,
            "name": name,
            "input": arguments,
        }],
        "stop_reason": "tool_use",
    }


INVOICE_SCHEMA = {
    "type": "object",
    "properties": {
        "invoice_id": {"type": "string", "minLength": 1},
    },
    "required": ["invoice_id"],
    "additionalProperties": False,
}


class ClaudeModelTests(unittest.TestCase):
    def test_missing_api_key_fails_before_transport(self):
        called = {"count": 0}

        def transport(request: ClaudeRequest) -> dict:
            called["count"] += 1
            return text_response("unused")

        with self.assertRaises(ClaudeModelError):
            ClaudeModel(api_key="  ", transport=transport)
        self.assertEqual(called["count"], 0)

    def test_text_response_becomes_final_answer(self):
        captured: list[ClaudeRequest] = []

        def transport(request: ClaudeRequest) -> dict:
            captured.append(request)
            return text_response("The synthetic invoice is paid.")

        model = ClaudeModel(api_key=KEY, model="claude-sonnet-5-5", transport=transport)
        result = model.complete(
            [{"role": "user", "content": "Was INV-2026-1001 paid?"}],
            [{
                "name": "lookup_invoice",
                "description": "Read invoice status by invoice ID.",
                "input_schema": INVOICE_SCHEMA,
            }],
        )

        self.assertEqual(result.final_text, "The synthetic invoice is paid.")
        self.assertIsNone(result.tool_call)
        request = captured[0]
        self.assertEqual(request.headers["x-api-key"], KEY)
        self.assertEqual(request.headers["anthropic-version"], "2023-06-01")
        self.assertNotIn(KEY, str(request.body))
        self.assertEqual(request.body["model"], "claude-sonnet-5-5")
        self.assertEqual(request.body["messages"], [
            {"role": "user", "content": "Was INV-2026-1001 paid?"},
        ])
        self.assertEqual(request.body["tools"][0]["name"], "lookup_invoice")
        self.assertEqual(request.body["tools"][0]["input_schema"], INVOICE_SCHEMA)

    def test_tool_use_becomes_one_tool_call(self):
        def transport(request: ClaudeRequest) -> dict:
            return tool_response("lookup_supplier", {"supplier_id": "SUP-2026-0042"})

        model = ClaudeModel(api_key=KEY, transport=transport)
        result = model.complete(
            [{"role": "user", "content": "Look up the supplier."}],
            [{
                "name": "lookup_supplier",
                "description": "Read supplier status.",
                "input_schema": INVOICE_SCHEMA,
            }],
        )

        self.assertIsNone(result.final_text)
        self.assertIsNotNone(result.tool_call)
        assert result.tool_call is not None
        self.assertEqual(result.tool_call.name, "lookup_supplier")
        self.assertEqual(result.tool_call.arguments, {"supplier_id": "SUP-2026-0042"})
        self.assertEqual(result.tool_call.call_id, "toolu_remote_1")
        self.assertEqual(result.tool_calls, (result.tool_call,))

    def test_tool_observation_is_sent_back_as_tool_result(self):
        captured: list[ClaudeRequest] = []

        def transport(request: ClaudeRequest) -> dict:
            captured.append(request)
            if len(captured) == 1:
                return tool_response("lookup_invoice", {"invoice_id": "INV-2026-1001"})
            return text_response("Fixture says the invoice is paid.")

        model = ClaudeModel(api_key=KEY, transport=transport)
        harness = AgentHarness(
            model,
            build_registry(),
            ALLOWED_TOOLS,
            max_steps=3,
        )
        result = harness.run("Investigate invoice INV-2026-1001.")

        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["final_text"], "Fixture says the invoice is paid.")
        self.assertEqual(result["tool_calls"], 1)
        second_messages = captured[1].body["messages"]
        self.assertEqual(second_messages[1]["content"][0]["type"], "tool_use")
        tool_result = second_messages[2]["content"][0]
        self.assertEqual(tool_result["type"], "tool_result")
        self.assertEqual(second_messages[1]["content"][0]["id"], "toolu_remote_1")
        self.assertEqual(tool_result["tool_use_id"], "toolu_remote_1")
        self.assertIn("PAID", tool_result["content"])
        self.assertIn("SYNTH-BANK-REF-001", tool_result["content"])

    def test_adapter_cannot_bypass_the_allowlist(self):
        def transport(request: ClaudeRequest) -> dict:
            return tool_response("lookup_invoice", {"invoice_id": "INV-2026-1001"})

        harness = AgentHarness(
            ClaudeModel(api_key=KEY, transport=transport),
            build_registry(),
            allowed_tools=set(),
            max_steps=2,
        )
        with self.assertRaises(ToolNotAllowed) as caught:
            harness.run("Read the invoice anyway.")

        self.assertEqual(caught.exception.run_context.state.value, "failed")
        self.assertEqual(caught.exception.run_context.tool_calls, 0)

    def test_ambiguous_response_is_rejected(self):
        def transport(request: ClaudeRequest) -> dict:
            return {
                "stop_reason": "end_turn",
                "content": [
                    {"type": "text", "text": "I will look that up."},
                    {
                        "type": "tool_use",
                        "id": "toolu_remote_1",
                        "name": "lookup_invoice",
                        "input": {"invoice_id": "INV-2026-1001"},
                    },
                ],
            }

        model = ClaudeModel(api_key=KEY, transport=transport)
        with self.assertRaises(ClaudeModelError):
            model.complete(
                [{"role": "user", "content": "Check the invoice."}],
                [{
                    "name": "lookup_invoice",
                    "description": "Read an invoice.",
                    "input_schema": INVOICE_SCHEMA,
                }],
            )

    def test_api_error_redacts_the_key_and_does_not_retry_client_errors(self):
        calls = {"count": 0}

        def transport(request: ClaudeRequest) -> dict:
            calls["count"] += 1
            raise ClaudeModelError(
                f"rejected {request.headers['x-api-key']}",
                status_code=400,
            )

        model = ClaudeModel(api_key=KEY, max_retries=2, transport=transport)
        with self.assertRaises(ClaudeModelError) as caught:
            model.complete([{"role": "user", "content": "hello"}], [])

        self.assertEqual(calls["count"], 1)
        self.assertNotIn(KEY, str(caught.exception))
        self.assertIn("[redacted]", str(caught.exception))

    def test_transient_failure_retries_until_max_retries(self):
        calls = {"count": 0}

        def transport(request: ClaudeRequest) -> dict:
            calls["count"] += 1
            if calls["count"] == 1:
                raise ClaudeModelError("overloaded", status_code=529, transient=True)
            return text_response("recovered")

        no_retry = ClaudeModel(api_key=KEY, max_retries=0, transport=transport)
        with self.assertRaises(ClaudeModelError):
            no_retry.complete([{"role": "user", "content": "hello"}], [])
        self.assertEqual(calls["count"], 1)

        calls["count"] = 0
        delays: list[float] = []
        one_retry = ClaudeModel(
            api_key=KEY,
            max_retries=1,
            transport=transport,
            sleeper=delays.append,
            backoff_seconds=0.5,
            max_backoff_seconds=8,
        )
        result = one_retry.complete([{"role": "user", "content": "hello"}], [])
        self.assertEqual(result.final_text, "recovered")
        self.assertEqual(calls["count"], 2)
        self.assertEqual(delays, [0.5])

    def test_load_dotenv_does_not_override_existing_values(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / ".env"
            path.write_text(
                "\n".join([
                    "# comment",
                    "ANTHROPIC_API_KEY=from-file",
                    "export ANTHROPIC_MODEL=from-file-model",
                    "ANTHROPIC_TIMEOUT_SECONDS=12",
                    "ANTHROPIC_MAX_RETRIES=0",
                ]),
                encoding="utf-8",
            )
            with mock.patch.dict(os.environ, {"ANTHROPIC_API_KEY": "from-env"}, clear=False):
                os.environ.pop("ANTHROPIC_MODEL", None)
                os.environ.pop("ANTHROPIC_TIMEOUT_SECONDS", None)
                os.environ.pop("ANTHROPIC_MAX_RETRIES", None)
                load_dotenv(path)
                self.assertEqual(os.environ["ANTHROPIC_API_KEY"], "from-env")
                self.assertEqual(os.environ["ANTHROPIC_MODEL"], "from-file-model")
                self.assertEqual(os.environ["ANTHROPIC_TIMEOUT_SECONDS"], "12")

    def test_from_env_reads_process_settings(self):
        with mock.patch("src.claude_model.load_dotenv") as loader:
            with mock.patch.dict(
                os.environ,
                {
                    "ANTHROPIC_API_KEY": "from-env",
                    "ANTHROPIC_MODEL": "claude-sonnet-5-5",
                    "ANTHROPIC_TIMEOUT_SECONDS": "12",
                    "ANTHROPIC_MAX_RETRIES": "1",
                },
            ):
                model = ClaudeModel.from_env(
                    transport=lambda request: text_response("ok"),
                )
        loader.assert_called_once()
        self.assertEqual(model.api_key, "from-env")
        self.assertEqual(model.model, "claude-sonnet-5-5")
        self.assertEqual(model.timeout_seconds, 12)
        self.assertEqual(model.max_retries, 1)

    def test_multiple_tool_calls_are_parsed_with_provider_ids(self):
        payload = {
            "stop_reason": "tool_use",
            "usage": {"input_tokens": 9, "output_tokens": 3},
            "content": [
                {"type": "text", "text": "Checking both records."},
                {
                    "type": "tool_use",
                    "id": "toolu_supplier",
                    "name": "lookup_supplier",
                    "input": {"supplier_id": "SUP-2026-0042"},
                },
                {
                    "type": "tool_use",
                    "id": "toolu_payment",
                    "name": "get_payment_status",
                    "input": {"payment_reference": "PAY-10025"},
                },
            ],
        }
        model = ClaudeModel(api_key=KEY, transport=lambda request: payload)
        result = model.complete(
            [{"role": "user", "content": "Check the supplier and the payment."}],
            [{
                "name": "lookup_supplier",
                "description": "Read supplier status.",
                "input_schema": INVOICE_SCHEMA,
            }],
        )

        self.assertIsNone(result.final_text)
        self.assertIsNone(result.tool_call)
        self.assertEqual(
            [(call.call_id, call.name) for call in result.tool_calls],
            [
                ("toolu_supplier", "lookup_supplier"),
                ("toolu_payment", "get_payment_status"),
            ],
        )
        self.assertEqual(result.usage, {"input_tokens": 9, "output_tokens": 3})

    def test_tool_results_keep_each_provider_id(self):
        captured: list[ClaudeRequest] = []

        def transport(request: ClaudeRequest) -> dict:
            captured.append(request)
            if len(captured) == 1:
                return {
                    "stop_reason": "tool_use",
                    "usage": {"input_tokens": 9, "output_tokens": 3},
                    "content": [
                        {"type": "text", "text": "Checking both records."},
                        {
                            "type": "tool_use",
                            "id": "toolu_supplier",
                            "name": "lookup_supplier",
                            "input": {"supplier_id": "SUP-2026-0042"},
                        },
                        {
                            "type": "tool_use",
                            "id": "toolu_payment",
                            "name": "get_payment_status",
                            "input": {"payment_reference": "PAY-10025"},
                        },
                    ],
                }
            return {
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 20, "output_tokens": 6},
                "content": [{
                    "type": "text",
                    "text": (
                        "Supplier status is ACTIVE and payment PAY-10025 is SETTLED. "
                        "No real bank or payment system was contacted."
                    ),
                }],
            }

        harness = AgentHarness(
            ClaudeModel(api_key=KEY, transport=transport),
            build_registry(),
            ALLOWED_TOOLS,
            max_steps=3,
        )
        result = harness.run(
            "Check the supplier's status and retrieve the latest payment status "
            "for reference PAY-10025."
        )

        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["tool_calls"], 2)
        self.assertEqual(result["usage"], {"input_tokens": 29, "output_tokens": 9})
        assistant = captured[1].body["messages"][1]["content"]
        tool_results = captured[1].body["messages"][2]["content"]
        self.assertEqual(assistant[0]["type"], "text")
        self.assertEqual(
            [block["id"] for block in assistant if block["type"] == "tool_use"],
            ["toolu_supplier", "toolu_payment"],
        )
        self.assertEqual(
            [block["tool_use_id"] for block in tool_results],
            ["toolu_supplier", "toolu_payment"],
        )
        self.assertIn("ACTIVE", tool_results[0]["content"])
        self.assertIn("SETTLED", tool_results[1]["content"])
        self.assertIn("SYNTHETIC_FIXTURE", tool_results[1]["content"])
        self.assertIn("untrusted data", tool_results[0]["content"])

    def test_max_tokens_is_not_a_final_answer(self):
        reasons = {
            "max_tokens": "incomplete",
            "refusal": "refused",
            "pause_turn": "paused",
            "model_context_window_exceeded": "context window",
        }
        for reason, expected in reasons.items():
            def transport(request: ClaudeRequest, reason: str = reason) -> dict:
                return {
                    "stop_reason": reason,
                    "content": [{"type": "text", "text": "partial answer"}],
                }

            model = ClaudeModel(api_key=KEY, transport=transport)
            with self.assertRaises(ClaudeModelError) as caught:
                model.complete([{"role": "user", "content": "continue"}], [])
            self.assertIn(expected, str(caught.exception))

    def test_retry_backoff_is_bounded(self):
        calls = {"count": 0}
        delays: list[float] = []

        def transport(request: ClaudeRequest) -> dict:
            calls["count"] += 1
            if calls["count"] < 3:
                raise ClaudeModelError("overloaded", status_code=529, transient=True)
            return text_response("recovered")

        model = ClaudeModel(
            api_key=KEY,
            max_retries=2,
            transport=transport,
            sleeper=delays.append,
            backoff_seconds=0.5,
            max_backoff_seconds=1,
        )
        result = model.complete([{"role": "user", "content": "hello"}], [])
        self.assertEqual(result.final_text, "recovered")
        self.assertEqual(delays, [0.5, 1.0])

    def test_text_and_tool_use_blocks_survive_the_round_trip(self):
        original = [
            {"type": "text", "text": "I will check both records."},
            {
                "type": "tool_use",
                "id": "toolu_supplier",
                "name": "lookup_supplier",
                "input": {"supplier_id": "SUP-2026-0042"},
            },
            {"type": "text", "text": "And the payment."},
            {
                "type": "tool_use",
                "id": "toolu_payment",
                "name": "get_payment_status",
                "input": {"payment_reference": "PAY-10025"},
            },
        ]
        captured: list[ClaudeRequest] = []

        def transport(request: ClaudeRequest) -> dict:
            captured.append(request)
            if len(captured) == 1:
                return {"stop_reason": "tool_use", "content": original}
            return text_response("Supplier is ACTIVE and payment is SETTLED.")

        harness = AgentHarness(
            ClaudeModel(api_key=KEY, transport=transport),
            build_registry(),
            ALLOWED_TOOLS,
            max_steps=3,
        )
        result = harness.run("Check the supplier and payment PAY-10025.")

        self.assertEqual(result["status"], "completed")
        replayed = captured[1].body["messages"][1]["content"]
        self.assertEqual(replayed, original)


if __name__ == "__main__":
    unittest.main()
