import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

from src.workflows.invoice_investigation import EvidenceMirrorModel, InvestigationRunner


class ConcurrentModel(EvidenceMirrorModel):
    def __init__(self, barrier: Barrier) -> None:
        self.barrier = barrier

    def complete(self, messages, available_tools):
        self.barrier.wait(timeout=5)
        return super().complete(messages, available_tools)


class ConcurrencyTests(unittest.TestCase):
    def test_concurrent_investigations_keep_separate_results(self):
        barrier = Barrier(2)
        runner = InvestigationRunner(model=ConcurrentModel(barrier))

        def run(invoice_id, key):
            return runner.start(invoice_id, idempotency_key=key)

        with ThreadPoolExecutor(max_workers=2) as executor:
            rejected = executor.submit(run, "INV-2026-1045", "concurrent-rejected")
            confirmed = executor.submit(run, "INV-2026-1099", "concurrent-confirmed")
            rejected_result = rejected.result(timeout=5)
            confirmed_result = confirmed.result(timeout=5)

        self.assertNotEqual(
            rejected_result["execution_id"],
            confirmed_result["execution_id"],
        )
        self.assertEqual(rejected_result["report"]["payment_status"], "NOT_CONFIRMED")
        self.assertEqual(rejected_result["report"]["bank_status"], "REJECTED")
        self.assertEqual(confirmed_result["report"]["payment_status"], "CONFIRMED")
        self.assertEqual(confirmed_result["report"]["invoice_id"], "INV-2026-1099")
        self.assertEqual(rejected_result["report"]["invoice_id"], "INV-2026-1045")

    def test_tenant_fixtures_do_not_leak_across_investigations(self):
        runner = InvestigationRunner()
        acme = runner.start("INV-2026-1045", tenant_id="acme", idempotency_key="acme-1045")
        other = runner.start(
            "INV-2026-1045",
            tenant_id="northwind",
            idempotency_key="northwind-1045",
        )

        self.assertEqual(acme["report"]["payment_status"], "NOT_CONFIRMED")
        self.assertEqual(acme["report"]["bank_status"], "REJECTED")
        self.assertEqual(other["outcome"], "missing_financing")
        self.assertEqual(other["report"]["payment_status"], "NOT_CONFIRMED")
        self.assertNotEqual(acme["execution_id"], other["execution_id"])
        self.assertNotIn(("northwind", "INV-2026-1045"), [
            call for call in runner.deps.bank.calls
        ])
