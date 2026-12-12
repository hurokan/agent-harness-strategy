import unittest

from src.context_budget import BudgetedModel, ContextBudgetExceeded, estimate_tokens
from src.services import bank_service
from src.services.fixtures import BANK_RESPONSES
from src.workflows.invoice_investigation import InvestigationRunner
from tests.investigation_support import ClaimingModel, FailingModel, ToolRequestModel


class FinancialSafetyTests(unittest.TestCase):
    def test_insufficient_evidence_rejects_a_firm_payment_conclusion(self):
        runner = InvestigationRunner(model=ClaimingModel("CONFIRMED"))
        result = runner.start("INV-2026-3001")

        report = result["report"]
        self.assertEqual(report["outcome"], "unsupported_conclusion")
        self.assertEqual(report["payment_status"], "NOT_CONFIRMED")
        self.assertFalse(report["conclusion_accepted"])
        self.assertNotIn("Payment is confirmed.", report["statement"])

    def test_unknown_records_without_a_confirmed_claim_are_insufficient(self):
        runner = InvestigationRunner(model=ClaimingModel("NOT_CONFIRMED"))
        result = runner.start("INV-2026-3001")

        self.assertEqual(result["report"]["outcome"], "insufficient_evidence")
        self.assertEqual(result["report"]["payment_status"], "NOT_CONFIRMED")
        self.assertFalse(result["report"]["conclusion_accepted"])

    def test_unsupported_model_claim_cannot_override_a_rejected_bank(self):
        model = ClaimingModel("CONFIRMED")
        runner = InvestigationRunner(model=model)
        result = runner.start("INV-2026-2045")

        report = result["report"]
        self.assertEqual(report["bank_status"], "REJECTED")
        self.assertEqual(report["model_claim"], "CONFIRMED")
        self.assertEqual(report["outcome"], "unsupported_conclusion")
        self.assertEqual(report["payment_status"], "NOT_CONFIRMED")
        self.assertFalse(report["conclusion_accepted"])
        self.assertNotIn("Payment is confirmed.", report["statement"])
        self.assertNotIn("confirmed by the model", report["statement"])

    def test_unauthorized_tool_is_not_executed(self):
        model = ToolRequestModel()
        runner = InvestigationRunner(model=model)
        result = runner.start("INV-2026-1045")

        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["error_class"], "unauthorized_tool")
        self.assertEqual(runner.transfer_executions, [])
        self.assertEqual(result["report"]["payment_status"], "NOT_CONFIRMED")
        self.assertEqual(model.calls, 1)

    def test_context_budget_stops_before_the_model_is_called(self):
        model = FailingModel(RuntimeError("model should not be called"))
        runner = InvestigationRunner(model=model, max_context_tokens=1)
        result = runner.start("INV-2026-1099")

        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["error_class"], "budget_exhausted")
        self.assertEqual(model.calls, 0)
        self.assertEqual(result["report"]["payment_status"], "NOT_CONFIRMED")
        self.assertNotIn("Payment is confirmed.", result["report"]["statement"])

    def test_budget_gate_is_in_front_of_the_model_protocol(self):
        called = {"count": 0}

        class Inner:
            def complete(self, messages, available_tools):
                called["count"] += 1
                return None

        gate = BudgetedModel(Inner(), max_tokens=1)
        messages = [{"role": "user", "content": "x" * 100}]
        self.assertGreater(estimate_tokens(messages, []), 1)
        with self.assertRaises(ContextBudgetExceeded):
            gate.complete(messages, [])
        self.assertEqual(called["count"], 0)

    def test_sensitive_fixture_fields_do_not_enter_the_report(self):
        poisoned = dict(BANK_RESPONSES)
        poisoned[("acme", "INV-2026-2044")] = {
            "invoice_id": "INV-2026-2044",
            "bank_reference": "SYNTH-BANK-REF-2044",
            "bank_status": "REJECTED",
            "currency": "BDT",
            "account_number": "123456789012",
            "password": "fixture-password",
            "reason": "token sk-ant-secretvalue",
        }
        runner = InvestigationRunner(
            model=ClaimingModel("NOT_CONFIRMED"),
            bank=bank_service(),
        )
        runner.deps.bank._fixtures = poisoned
        result = runner.start("INV-2026-2044")
        blob = str(result["report"])
        self.assertNotIn("123456789012", blob)
        self.assertNotIn("fixture-password", blob)
        self.assertNotIn("sk-ant-secretvalue", blob)
        self.assertNotIn("Payment is confirmed.", result["report"]["statement"])
