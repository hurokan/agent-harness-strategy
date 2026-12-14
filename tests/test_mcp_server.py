import unittest

from src.demo import ALLOWED_TOOLS
from src.mcp_integration.scf_service import (
    LEDGER_CURRENCY,
    SAMPLE_INVOICES,
    InvoiceRecord,
    ScfBusinessService,
    ScfDataError,
    SupplierIdentifierError,
    default_service,
)


class SupplierInvoiceTests(unittest.TestCase):
    def setUp(self):
        self.service = ScfBusinessService()

    def test_supplier_invoice_filtering(self):
        report = self.service.get_supplier_invoices("SUP-1001")
        self.assertEqual(report["supplier_id"], "SUP-1001")
        self.assertEqual(report["total_invoices"], 2)
        self.assertEqual(
            [invoice["invoice_id"] for invoice in report["invoices"]],
            ["INV-001", "INV-002"],
        )
        self.assertEqual(report["invoices"][0]["amount"], 250000)
        self.assertEqual(report["invoices"][1]["status"], "PAID")

    def test_overdue_exposure_for_supplier_with_one_overdue_invoice(self):
        report = self.service.get_overdue_exposure("SUP-1001")
        self.assertEqual(report["overdue_invoice_count"], 1)
        self.assertEqual(report["overdue_amount"], 250000)
        self.assertEqual(report["currency"], "BDT")
        self.assertEqual(
            [invoice["invoice_id"] for invoice in report["invoices"]],
            ["INV-001"],
        )
        self.assertEqual(report["invoices"][0]["days_overdue"], 15)

    def test_overdue_exposure_uses_only_overdue_status(self):
        report = self.service.get_overdue_exposure("SUP-1002")
        self.assertEqual(report["overdue_invoice_count"], 1)
        self.assertEqual(report["overdue_amount"], 300000)
        self.assertEqual(report["invoices"][0]["invoice_id"], "INV-003")

    def test_unknown_supplier_returns_an_empty_scoped_result(self):
        invoices = self.service.get_supplier_invoices("SUP-9999")
        exposure = self.service.get_overdue_exposure("SUP-9999")
        self.assertEqual(invoices["total_invoices"], 0)
        self.assertEqual(invoices["invoices"], [])
        self.assertEqual(invoices["supplier_id"], "SUP-9999")
        self.assertEqual(exposure["overdue_invoice_count"], 0)
        self.assertEqual(exposure["overdue_amount"], 0)
        self.assertEqual(exposure["currency"], LEDGER_CURRENCY)
        self.assertEqual(exposure["invoices"], [])
        self.assertNotIn("INV-001", str(invoices))
        self.assertNotIn("INV-003", str(exposure))

    def test_invalid_supplier_identifier(self):
        for value in ("", "   ", "A" * 65, "SUP 1001", "-SUP", 1001, None):
            with self.subTest(value=value):
                with self.assertRaises(SupplierIdentifierError):
                    self.service.get_supplier_invoices(value)
                with self.assertRaises(SupplierIdentifierError):
                    self.service.get_overdue_exposure(value)

    def test_supplier_data_isolation(self):
        first = self.service.get_supplier_invoices("SUP-1001")
        other = self.service.get_supplier_invoices("SUP-1002")
        self.assertEqual(
            {invoice["supplier_id"] for invoice in first["invoices"]},
            {"SUP-1001"},
        )
        self.assertEqual(
            {invoice["supplier_id"] for invoice in other["invoices"]},
            {"SUP-1002"},
        )
        self.assertNotIn("INV-003", [invoice["invoice_id"] for invoice in first["invoices"]])
        self.assertNotIn("INV-001", [invoice["invoice_id"] for invoice in other["invoices"]])

    def test_returned_records_are_copies(self):
        report = self.service.get_supplier_invoices("SUP-1001")
        report["invoices"][0]["amount"] = 1
        report["invoices"].append({"invoice_id": "INV-LEAK"})
        again = self.service.get_supplier_invoices("SUP-1001")
        self.assertEqual(again["invoices"][0]["amount"], 250000)
        self.assertEqual(again["total_invoices"], 2)

    def test_caller_cannot_change_the_stored_book_after_construction(self):
        records = list(SAMPLE_INVOICES)
        service = ScfBusinessService(records)
        records.clear()
        records.append(
            InvoiceRecord(
                invoice_id="INV-999",
                supplier_id="SUP-1001",
                amount=1,
                currency="BDT",
                status="OVERDUE",
                days_overdue=1,
            )
        )
        report = service.get_supplier_invoices("SUP-1001")
        self.assertEqual(report["total_invoices"], 2)

    def test_mixed_overdue_currencies_are_not_summed(self):
        service = ScfBusinessService(
            (
                InvoiceRecord("INV-A", "SUP-9", 10, "BDT", "OVERDUE", 1),
                InvoiceRecord("INV-B", "SUP-9", 20, "USD", "OVERDUE", 2),
            )
        )
        with self.assertRaises(ScfDataError):
            service.get_overdue_exposure("SUP-9")

    def test_service_has_no_payment_or_mutation_api(self):
        public = {name for name in dir(self.service) if not name.startswith("_")}
        self.assertEqual(
            public,
            {"get_overdue_exposure", "get_supplier_invoices"},
        )

    def test_mcp_tool_names_stay_off_the_harness_allowlist(self):
        advertised = {"get_supplier_invoices", "get_overdue_exposure"}
        self.assertTrue(advertised.isdisjoint(ALLOWED_TOOLS))
        self.assertEqual(default_service.get_overdue_exposure("SUP-1001")["overdue_amount"], 250000)


class McpServerProtocolTests(unittest.IsolatedAsyncioTestCase):
    async def test_tool_discovery_and_structured_calls(self):
        from mcp import Client

        from src.mcp_integration.scf_mcp_server import mcp

        async with Client(mcp, mode="legacy") as client:
            listed = await client.list_tools()
            by_name = {tool.name: tool for tool in listed.tools}
            self.assertEqual(
                set(by_name),
                {"get_supplier_invoices", "get_overdue_exposure"},
            )
            for name in by_name:
                schema = by_name[name].input_schema
                self.assertEqual(schema["type"], "object")
                self.assertIn("supplier_id", schema["required"])
                property_schema = schema["properties"]["supplier_id"]
                self.assertEqual(property_schema["type"], "string")
                self.assertEqual(property_schema["minLength"], 1)
                self.assertEqual(property_schema["maxLength"], 64)
                self.assertIn("read-only", by_name[name].description.lower())
                self.assertTrue(by_name[name].annotations.read_only_hint)

            invoices = await client.call_tool(
                "get_supplier_invoices",
                {"supplier_id": "SUP-1001"},
            )
            exposure = await client.call_tool(
                "get_overdue_exposure",
                {"supplier_id": "SUP-1001"},
            )

        self.assertFalse(invoices.is_error)
        self.assertEqual(
            invoices.structured_content,
            {
                "supplier_id": "SUP-1001",
                "total_invoices": 2,
                "invoices": [
                    {
                        "invoice_id": "INV-001",
                        "supplier_id": "SUP-1001",
                        "amount": 250000,
                        "currency": "BDT",
                        "status": "OVERDUE",
                        "days_overdue": 15,
                    },
                    {
                        "invoice_id": "INV-002",
                        "supplier_id": "SUP-1001",
                        "amount": 150000,
                        "currency": "BDT",
                        "status": "PAID",
                        "days_overdue": 0,
                    },
                ],
            },
        )
        self.assertFalse(exposure.is_error)
        self.assertEqual(exposure.structured_content["overdue_invoice_count"], 1)
        self.assertEqual(exposure.structured_content["overdue_amount"], 250000)
        self.assertEqual(exposure.structured_content["currency"], "BDT")
        self.assertEqual(
            [invoice["invoice_id"] for invoice in exposure.structured_content["invoices"]],
            ["INV-001"],
        )
        self.assertNotIn("INV-003", str(exposure.structured_content))

    async def test_unknown_tool_and_invalid_arguments_are_rejected(self):
        from mcp import Client

        from src.mcp_integration.scf_mcp_server import mcp

        async with Client(mcp, mode="legacy") as client:
            unknown = await client.call_tool("execute_payment", {"supplier_id": "SUP-1001"})
            empty = await client.call_tool("get_overdue_exposure", {"supplier_id": ""})
            missing = await client.call_tool("get_supplier_invoices", {})
            oversized = await client.call_tool(
                "get_overdue_exposure",
                {"supplier_id": "A" * 65},
            )
            still_works = await client.call_tool(
                "get_overdue_exposure",
                {"supplier_id": "SUP-4040"},
            )

        for result in (unknown, empty, missing, oversized):
            self.assertTrue(result.is_error)
            self.assertIsNone(result.structured_content)
            self.assertTrue(tool_text(result))

        self.assertIn("Unknown tool", tool_text(unknown))
        self.assertFalse(still_works.is_error)
        self.assertEqual(still_works.structured_content["overdue_invoice_count"], 0)
        self.assertEqual(still_works.structured_content["invoices"], [])


def tool_text(result) -> str:
    from mcp.types import TextContent

    return "\n".join(
        block.text for block in result.content if isinstance(block, TextContent)
    )


if __name__ == "__main__":
    unittest.main()
