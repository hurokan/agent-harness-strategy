import unittest

from src.services import financing_service, invoice_service
from src.services.ledger import TransientServiceError
from src.workflows.invoice_investigation import EvidenceMirrorModel, InvestigationRunner
from tests.investigation_support import ClaimingModel, FailingModel


REQUEST = (
    "Investigate why invoice INV-2026-1045 has not been paid. "
    "Check financing status, repayment records and bank response."
)


class LangGraphWorkflowTests(unittest.TestCase):
    def test_valid_invoice_investigation(self):
        runner = InvestigationRunner()
        result = runner.start("INV-2026-1045", request_text=REQUEST)

        self.assertEqual(result["status"], "completed")
        self.assertFalse(result["duplicate"])
        self.assertEqual(result["phases"], [
            "validate_invoice",
            "fetch_financing",
            "fetch_repayment",
            "fetch_bank_status",
            "analyze_evidence",
            "validate_conclusion",
            "generate_report",
        ])
        report = result["report"]
        self.assertEqual(report["invoice_id"], "INV-2026-1045")
        self.assertEqual(report["payment_status"], "NOT_CONFIRMED")
        self.assertEqual(report["bank_status"], "REJECTED")
        self.assertEqual(report["outcome"], "bank_rejected")
        self.assertTrue(report["conclusion_accepted"])
        self.assertIn("SYNTH-BANK-REF-1045", report["evidence_ids"])
        self.assertIn("FIN-1045", report["evidence_ids"])
        self.assertTrue(report["statement"].startswith("Payment is not confirmed."))
        self.assertNotIn("Payment is confirmed.", report["statement"])
        self.assertIn("No live bank", report["statement"])

    def test_invalid_invoice_is_rejected_before_financial_reads(self):
        invoices = invoice_service()
        financing = financing_service()
        runner = InvestigationRunner(invoices=invoices, financing=financing)
        result = runner.start("INV-DOES-NOT-EXIST")

        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["outcome"], "invalid_invoice")
        self.assertEqual(result["report"]["payment_status"], "NOT_CONFIRMED")
        self.assertNotIn("fetch_financing", result["phases"])
        self.assertEqual(financing.calls, [])
        self.assertEqual(len(invoices.calls), 1)

    def test_missing_financing_stops_the_investigation(self):
        financing = financing_service()
        runner = InvestigationRunner(financing=financing)
        result = runner.start("INV-2026-2001")

        self.assertEqual(result["outcome"], "missing_financing")
        self.assertEqual(result["report"]["payment_status"], "NOT_CONFIRMED")
        self.assertNotIn("fetch_repayment", result["phases"])
        self.assertNotIn("analyze_evidence", result["phases"])
        self.assertEqual(financing.calls, [("acme", "INV-2026-2001")])

    def test_missing_repayment_stops_the_investigation(self):
        runner = InvestigationRunner()
        result = runner.start("INV-2026-2002")

        self.assertEqual(result["outcome"], "missing_repayment")
        self.assertEqual(result["report"]["payment_status"], "NOT_CONFIRMED")
        self.assertIn("fetch_financing", result["phases"])
        self.assertNotIn("fetch_bank_status", result["phases"])
        self.assertNotIn("analyze_evidence", result["phases"])

    def test_bank_pending_interrupts_for_human_review(self):
        runner = InvestigationRunner()
        result = runner.start("INV-2026-2003")

        self.assertEqual(result["status"], "interrupted")
        self.assertIsNone(result["report"])
        self.assertEqual(result["interrupt"]["reason"], "bank_status_pending")
        self.assertEqual(result["interrupt"]["bank_status"], "PENDING")
        self.assertNotIn("generate_report", result["phases"])
        self.assertEqual(runner.deps.bank.calls, [("acme", "INV-2026-2003")])

    def test_bank_rejected_cannot_be_reported_as_confirmed(self):
        runner = InvestigationRunner(model=ClaimingModel("NOT_CONFIRMED"))
        result = runner.start("INV-2026-2044")

        self.assertEqual(result["report"]["bank_status"], "REJECTED")
        self.assertEqual(result["report"]["payment_status"], "NOT_CONFIRMED")
        self.assertEqual(result["outcome"], "bank_rejected")
        self.assertNotIn("Payment is confirmed.", result["report"]["statement"])

    def test_model_api_failure_does_not_confirm_payment(self):
        model = FailingModel(RuntimeError("model API unavailable"))
        runner = InvestigationRunner(model=model)
        result = runner.start("INV-2026-1045")

        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["error_class"], "model_failure")
        self.assertEqual(result["report"]["payment_status"], "NOT_CONFIRMED")
        self.assertNotIn("Payment is confirmed.", result["report"]["statement"])
        self.assertEqual(model.calls, 1)

    def test_model_timeout_is_not_retried(self):
        model = FailingModel(TimeoutError("model timed out"))
        runner = InvestigationRunner(model=model)
        result = runner.start("INV-2026-1099")

        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["error_class"], "timeout")
        self.assertEqual(result["report"]["payment_status"], "NOT_CONFIRMED")
        self.assertEqual(model.calls, 1)

    def test_transient_read_is_retried_then_succeeds(self):
        attempts = {"count": 0}

        def fail_once(tenant_id, invoice_id):
            attempts["count"] += 1
            if attempts["count"] == 1:
                raise TransientServiceError("temporary fixture outage")

        financing = financing_service(before_read=fail_once)
        runner = InvestigationRunner(financing=financing, read_attempts=2)
        result = runner.start("INV-2026-1045")

        self.assertEqual(result["status"], "completed")
        self.assertEqual(attempts["count"], 2)
        self.assertEqual(len(financing.calls), 2)
        self.assertEqual(result["report"]["payment_status"], "NOT_CONFIRMED")

    def test_exhausted_read_retries_do_not_confirm_payment(self):
        def always_fail(tenant_id, invoice_id):
            raise TransientServiceError("still unavailable")

        financing = financing_service(before_read=always_fail)
        runner = InvestigationRunner(financing=financing, read_attempts=2)
        result = runner.start("INV-2026-1045")

        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["error_class"], "service_failure")
        self.assertEqual(result["report"]["payment_status"], "NOT_CONFIRMED")
        self.assertEqual(len(financing.calls), 2)
        self.assertNotIn("Payment is confirmed.", result["report"]["statement"])

    def test_checkpoint_resume_after_human_review(self):
        runner = InvestigationRunner(model=EvidenceMirrorModel())
        paused = runner.start("INV-2026-2003", idempotency_key="review-2003")
        self.assertEqual(paused["status"], "interrupted")
        bank_calls = list(runner.deps.bank.calls)

        resumed = runner.resume(
            "INV-2026-2003",
            {"reviewer": "ops", "note": "wait for clearing", "confirm_payment": True},
            idempotency_key="review-2003",
        )

        self.assertEqual(resumed["status"], "completed")
        self.assertEqual(resumed["execution_id"], paused["execution_id"])
        self.assertEqual(runner.deps.bank.calls, bank_calls)
        self.assertEqual(len(bank_calls), 1)
        self.assertEqual(resumed["report"]["payment_status"], "NOT_CONFIRMED")
        self.assertEqual(resumed["report"]["bank_status"], "PENDING")
        self.assertEqual(resumed["report"]["human_review"]["reviewer"], "ops")
        self.assertNotIn("confirm_payment", resumed["report"]["human_review"])
        self.assertNotIn("Payment is confirmed.", resumed["report"]["statement"])
        self.assertIn("human_review", resumed["phases"])

    def test_duplicate_start_reuses_the_checkpoint_and_does_not_reread(self):
        runner = InvestigationRunner()
        first = runner.start("INV-2026-1045", idempotency_key="same-request")
        calls = (
            list(runner.deps.invoices.calls),
            list(runner.deps.financing.calls),
            list(runner.deps.repayments.calls),
            list(runner.deps.bank.calls),
        )
        second = runner.start("INV-2026-1045", idempotency_key="same-request")

        self.assertEqual(second["execution_id"], first["execution_id"])
        self.assertTrue(second["duplicate"])
        self.assertEqual(second["report"], first["report"])
        self.assertEqual(list(runner.deps.invoices.calls), calls[0])
        self.assertEqual(list(runner.deps.financing.calls), calls[1])
        self.assertEqual(list(runner.deps.repayments.calls), calls[2])
        self.assertEqual(list(runner.deps.bank.calls), calls[3])

    def test_duplicate_interrupt_does_not_repeat_the_bank_read(self):
        runner = InvestigationRunner()
        first = runner.start("INV-2026-2003", idempotency_key="pending-once")
        second = runner.start("INV-2026-2003", idempotency_key="pending-once")

        self.assertEqual(first["status"], "interrupted")
        self.assertTrue(second["duplicate"])
        self.assertEqual(second["execution_id"], first["execution_id"])
        self.assertEqual(runner.deps.bank.calls, [("acme", "INV-2026-2003")])

    def test_confirmed_payment_requires_the_bank_fixture(self):
        runner = InvestigationRunner(model=EvidenceMirrorModel())
        result = runner.start("INV-2026-1099")

        self.assertEqual(result["report"]["bank_status"], "CONFIRMED")
        self.assertEqual(result["report"]["payment_status"], "CONFIRMED")
        self.assertIn("Payment is confirmed.", result["report"]["statement"])
        self.assertIn("synthetic bank fixture", result["report"]["statement"])
        self.assertTrue(result["report"]["conclusion_accepted"])
