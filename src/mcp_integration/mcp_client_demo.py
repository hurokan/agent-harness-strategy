"""MCP client for the SCF Business Server.

The default target is the server object in this process, opened with
``Client(..., mode="legacy")``. On MCP Python SDK 2.3.0 that mode drives
``InMemoryTransport`` and ``JSONRPCDispatcher``, so list and call travel as
JSON-RPC. The SDK's default in-process mode does not: it uses a direct
dispatcher and skips JSON-RPC framing. This client therefore pins ``legacy``
for an in-process ``MCPServer``.

That connection is an integration-testing transport. It is not a socket to an
independently deployed server. Pass a URL or ``StdioServerParameters`` to
``open_client`` when the server is a separate process.

Discovered tools are reported, not trusted. Nothing in this module registers
them on the agent harness allowlist. A tool name still has to be chosen and
permitted by harness policy before a model may call it.
"""

from __future__ import annotations

import json
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

from mcp import Client, MCPError, StdioServerParameters
from mcp.server import MCPServer
from mcp.types import TextContent

from src.mcp_integration.scf_mcp_server import SERVER_NAME, mcp


class McpIntegrationError(Exception):
    """The client refused to continue because discovery did not match the call."""


class McpConnectionError(Exception):
    """The MCP session could not be established or stayed open."""


class McpToolExecutionError(Exception):
    """The server accepted the protocol request and reported a tool failure."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def stdio_server_parameters() -> StdioServerParameters:
    """Launch this project's stdio server with the current interpreter."""
    return StdioServerParameters(
        command=sys.executable,
        args=["-m", "src.mcp_integration.scf_mcp_server"],
        cwd=str(project_root()),
    )


@asynccontextmanager
async def open_client(
    target: Any | None = None,
    *,
    read_timeout_seconds: float | None = None,
) -> AsyncIterator[Client]:
    """Connect to an MCP server.

    An omitted target uses the in-process SCF server over the legacy JSON-RPC
    transport described in the module docstring. Connection failures propagate
    to the caller.
    """
    server = mcp if target is None else target
    kwargs: dict[str, Any] = {}
    if isinstance(server, MCPServer):
        kwargs["mode"] = "legacy"
    if read_timeout_seconds is not None:
        kwargs["read_timeout_seconds"] = read_timeout_seconds
    async with Client(server, **kwargs) as client:
        yield client


async def list_tool_catalog(client: Client) -> list[dict[str, Any]]:
    """Return tool name, description, and input schema from ``tools/list``.

    The schemas are copied from the server response. This function does not
    substitute a locally stored schema.
    """
    listed = await client.list_tools()
    catalog: list[dict[str, Any]] = []
    for tool in listed.tools:
        catalog.append(
            {
                "name": tool.name,
                "description": tool.description,
                "input_schema": tool.input_schema,
            }
        )
    return catalog


def _exception_leaves(exc: BaseException) -> list[BaseException]:
    """Flatten ExceptionGroup trees raised by the in-memory transport."""
    if isinstance(exc, BaseExceptionGroup):
        leaves: list[BaseException] = []
        for inner in exc.exceptions:
            leaves.extend(_exception_leaves(inner))
        return leaves
    return [exc]


def tool_result_text(result: Any) -> str:
    parts: list[str] = []
    for block in result.content:
        if isinstance(block, TextContent):
            parts.append(block.text)
    return "\n".join(parts)


async def call_overdue_exposure(client: Client, supplier_id: str) -> Any:
    """Call ``get_overdue_exposure`` after reading its discovered schema.

    The argument name is taken from the schema the server just advertised.
    If that schema does not require ``supplier_id``, the client does not guess
    another payload.
    """
    catalog = await list_tool_catalog(client)
    discovered = next(
        (tool for tool in catalog if tool["name"] == "get_overdue_exposure"),
        None,
    )
    if discovered is None:
        raise McpIntegrationError(
            "The server did not advertise get_overdue_exposure"
        )
    required = discovered["input_schema"].get("required", [])
    if "supplier_id" not in required:
        raise McpIntegrationError(
            "Refusing to call get_overdue_exposure: the discovered input schema "
            "does not require supplier_id"
        )
    return await client.call_tool(
        "get_overdue_exposure",
        {"supplier_id": supplier_id},
    )


async def run_overdue_demo(
    target: Any | None = None,
    supplier_id: str = "SUP-1001",
    *,
    read_timeout_seconds: float | None = None,
) -> dict[str, Any]:
    """Discover tools and retrieve overdue exposure for one supplier.

    Tool failures stay ``McpToolExecutionError``. Transport and protocol
    failures become ``McpConnectionError``.
    """
    try:
        async with open_client(target, read_timeout_seconds=read_timeout_seconds) as client:
            info = client.server_info
            catalog = await list_tool_catalog(client)
            result = await call_overdue_exposure(client, supplier_id)
            if result.is_error:
                raise McpToolExecutionError(tool_result_text(result) or "Tool call failed")
            return {
                "server_name": None if info is None else info.name,
                "protocol_version": client.protocol_version,
                "tools": catalog,
                "structured_content": result.structured_content,
            }
    except Exception as exc:
        for leaf in _exception_leaves(exc):
            if isinstance(leaf, (McpToolExecutionError, McpIntegrationError)):
                raise leaf from exc
        if isinstance(exc, (MCPError, OSError, ExceptionGroup)):
            raise McpConnectionError("MCP server connection failed") from exc
        raise


def format_demo_report(report: dict[str, Any]) -> str:
    lines = [
        f"Server: {report['server_name']}",
        f"Protocol: {report['protocol_version']}",
        "Transport note: in-process legacy JSON-RPC unless a stdio or URL target was passed.",
        "Discovered tools:",
    ]
    for tool in report["tools"]:
        lines.append(f"  name: {tool['name']}")
        lines.append(f"  description: {tool['description']}")
        lines.append(
            "  input_schema: "
            + json.dumps(tool["input_schema"], indent=2, sort_keys=True)
        )
    lines.append("get_overdue_exposure SUP-1001:")
    lines.append(
        json.dumps(report["structured_content"], indent=2, sort_keys=True)
    )
    return "\n".join(lines)


async def demonstrate() -> int:
    """Print discovery and the SUP-1001 overdue exposure. Return a process status."""
    print(f"Connecting to {SERVER_NAME}")
    print(
        "In-process Client(mode='legacy') speaks JSON-RPC to the server object. "
        "It does not connect to a separately deployed MCP server."
    )
    try:
        report = await run_overdue_demo()
    except McpConnectionError as exc:
        print(f"Connection error: {exc}")
        cause = exc.__cause__
        if cause is not None:
            print(f"Cause: {type(cause).__name__}: {cause}")
        return 1
    except McpToolExecutionError as exc:
        print(f"Tool execution error: {exc}")
        return 1
    except McpIntegrationError as exc:
        print(f"Discovery error: {exc}")
        return 1
    print(format_demo_report(report))
    return 0


def main() -> None:
    import anyio

    raise SystemExit(anyio.run(demonstrate))


if __name__ == "__main__":
    main()
