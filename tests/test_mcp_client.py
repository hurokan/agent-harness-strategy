import unittest

from mcp import Client

from src.mcp_integration.mcp_client_demo import (
    McpConnectionError,
    McpToolExecutionError,
    call_overdue_exposure,
    list_tool_catalog,
    open_client,
    run_overdue_demo,
    stdio_server_parameters,
    tool_result_text,
)
from src.mcp_integration.scf_mcp_server import mcp


class McpClientTests(unittest.IsolatedAsyncioTestCase):
    async def test_client_discovers_schema_before_calling(self):
        report = await run_overdue_demo()
        self.assertEqual(report["server_name"], "SCF Business Server")
        self.assertTrue(report["protocol_version"])
        names = [tool["name"] for tool in report["tools"]]
        self.assertEqual(set(names), {"get_supplier_invoices", "get_overdue_exposure"})
        exposure = next(tool for tool in report["tools"] if tool["name"] == "get_overdue_exposure")
        self.assertIn("supplier_id", exposure["input_schema"]["properties"])
        self.assertIn("supplier_id", exposure["input_schema"]["required"])
        self.assertNotIn("execute_payment", names)
        body = report["structured_content"]
        self.assertEqual(body["supplier_id"], "SUP-1001")
        self.assertEqual(body["overdue_invoice_count"], 1)
        self.assertEqual(body["overdue_amount"], 250000)
        self.assertEqual(body["currency"], "BDT")
        self.assertEqual(body["invoices"][0]["invoice_id"], "INV-001")

    async def test_discovered_schema_is_the_schema_used_for_the_call(self):
        async with open_client() as client:
            before = await list_tool_catalog(client)
            result = await call_overdue_exposure(client, "SUP-1001")
            after = await list_tool_catalog(client)
        self.assertEqual(before, after)
        self.assertFalse(result.is_error)
        self.assertEqual(result.structured_content["overdue_amount"], 250000)
        schema = next(tool["input_schema"] for tool in before if tool["name"] == "get_overdue_exposure")
        self.assertEqual(set(schema["properties"]), {"supplier_id"})

    async def test_unknown_tool_rejection_through_the_client_session(self):
        async with open_client() as client:
            result = await client.call_tool("execute_payment", {})
        self.assertTrue(result.is_error)
        self.assertIsNone(result.structured_content)
        self.assertIn("Unknown tool", tool_result_text(result))

    async def test_invalid_tool_arguments_through_the_client_session(self):
        async with open_client() as client:
            result = await client.call_tool(
                "get_supplier_invoices",
                {"supplier_id": ""},
            )
        self.assertTrue(result.is_error)
        self.assertIsNone(result.structured_content)
        self.assertTrue(tool_result_text(result))

    async def test_tool_execution_error_is_not_reported_as_success(self):
        with self.assertRaises(McpToolExecutionError):
            await run_overdue_demo(supplier_id="")

    async def test_stdio_client_reaches_the_server_process(self):
        report = await run_overdue_demo(
            stdio_server_parameters(),
            read_timeout_seconds=20,
        )
        self.assertEqual(report["server_name"], "SCF Business Server")
        self.assertEqual(report["structured_content"]["overdue_amount"], 250000)
        self.assertEqual(len(report["tools"]), 2)

    async def test_connection_failure_is_raised(self):
        from mcp import StdioServerParameters

        broken = StdioServerParameters(
            command=__import__("sys").executable,
            args=["-c", "raise SystemExit(3)"],
        )
        with self.assertRaises(McpConnectionError):
            await run_overdue_demo(broken, read_timeout_seconds=5)

    async def test_legacy_in_process_client_uses_the_server_object(self):
        async with Client(mcp, mode="legacy") as client:
            listed = await client.list_tools()
        self.assertEqual(
            {tool.name for tool in listed.tools},
            {"get_supplier_invoices", "get_overdue_exposure"},
        )


if __name__ == "__main__":
    unittest.main()
