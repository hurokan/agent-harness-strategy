import json
import unittest

from langchain_core.tools import StructuredTool

from src.agent_harness import AgentHarness, ModelResult, ToolCall, ToolRegistry
from src.integrations.langchain_model import (
    ANALYSIS_PROMPT,
    EvidenceAnalysis,
    HarnessChatModel,
    harness_read_tool,
    parse_evidence_analysis,
    render_analysis_prompt,
)
from src.services import invoice_service


class ScriptedModel:
    def __init__(self, text: str) -> None:
        self.text = text
        self.messages = None
        self.tool_lists = []

    def complete(self, messages, available_tools):
        self.messages = messages
        self.tool_lists.append(available_tools)
        return ModelResult(final_text=self.text, usage={"input_tokens": 3, "output_tokens": 1})


class LangChainIntegrationTests(unittest.TestCase):
    def test_prompt_template_carries_bank_status_and_evidence(self):
        rendered = render_analysis_prompt(
            tenant_id="acme",
            invoice_id="INV-2026-1045",
            bank_status="REJECTED",
            evidence={"bank_reference": "SYNTH-BANK-REF-1045"},
        )
        self.assertIn("BANK_STATUS=REJECTED", rendered)
        self.assertIn("INV-2026-1045", rendered)
        self.assertIn("SYNTH-BANK-REF-1045", rendered)
        self.assertIn("SYSTEM:", rendered)
        self.assertIn("HUMAN:", rendered)

    def test_chat_model_delegates_to_the_harness_model_and_does_not_run_tools(self):
        scripted = ScriptedModel('{"payment_status":"NOT_CONFIRMED","summary":"fixture","evidence_ids":[]}')
        chain = ANALYSIS_PROMPT | HarnessChatModel(harness_model=scripted)
        message = chain.invoke({
            "tenant_id": "acme",
            "invoice_id": "INV-2026-1045",
            "bank_status": "REJECTED",
            "evidence": "{}",
        })
        self.assertIn("NOT_CONFIRMED", message.content)
        self.assertEqual(scripted.tool_lists, [[]])
        self.assertTrue(any(item["role"] == "user" for item in scripted.messages))

    def test_structured_output_accepts_a_claim_and_rejects_a_malformed_one(self):
        parsed = parse_evidence_analysis(
            "note\n" + json.dumps({
                "payment_status": "NOT_CONFIRMED",
                "summary": "Bank rejected the transfer.",
                "evidence_ids": ["SYNTH-BANK-REF-1045"],
            })
        )
        self.assertIsInstance(parsed, EvidenceAnalysis)
        self.assertEqual(parsed.payment_status, "NOT_CONFIRMED")
        with self.assertRaises(ValueError):
            parse_evidence_analysis("no json here")
        with self.assertRaises(Exception):
            parse_evidence_analysis('{"payment_status":"PAID","summary":"x"}')

    def test_langchain_tool_schema_still_goes_through_the_harness_allowlist(self):
        executed = []

        def read_invoice(tenant_id: str, invoice_id: str) -> dict:
            executed.append((tenant_id, invoice_id))
            return invoice_service().lookup(tenant_id, invoice_id)

        langchain_tool = StructuredTool.from_function(
            read_invoice,
            name="lookup_invoice",
            description="Read a synthetic invoice. Does not contact a bank.",
        )
        harness_tool = harness_read_tool(
            name=langchain_tool.name,
            description=langchain_tool.description,
            handler=read_invoice,
        )
        self.assertEqual(harness_tool.name, "lookup_invoice")

        registry = ToolRegistry()
        registry.register(harness_tool)
        blocked = AgentHarness(
            ScriptedToolModel(),
            registry,
            allowed_tools=set(),
            max_steps=2,
        )
        with self.assertRaises(Exception) as caught:
            blocked.run("Look up the invoice.")
        self.assertIn("not allowlisted", str(caught.exception))
        self.assertEqual(executed, [])

        allowed = AgentHarness(
            ScriptedToolThenAnswer(),
            registry,
            allowed_tools={"lookup_invoice"},
            max_steps=3,
        )
        result = allowed.run("Look up the invoice.")
        self.assertEqual(result["status"], "completed")
        self.assertEqual(executed, [("acme", "INV-2026-1045")])


class ScriptedToolModel:
    def complete(self, messages, available_tools):
        return ModelResult(tool_call=ToolCall(
            "lookup_invoice",
            {"tenant_id": "acme", "invoice_id": "INV-2026-1045"},
        ))


class ScriptedToolThenAnswer:
    def __init__(self) -> None:
        self.turn = 0

    def complete(self, messages, available_tools):
        self.turn += 1
        if self.turn == 1:
            return ModelResult(tool_call=ToolCall(
                "lookup_invoice",
                {"tenant_id": "acme", "invoice_id": "INV-2026-1045"},
                "call-1",
            ))
        return ModelResult(final_text="Synthetic invoice was read through the harness.")
