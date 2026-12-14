"""Supply-chain finance MCP server and client.

Import ``scf_mcp_server`` or ``mcp_client_demo`` directly. This package does
not import them on load: ``python -m src.mcp_integration.scf_mcp_server``
must be able to execute the server module itself, and importing the business
service must not open an MCP session.

These modules sit beside the agent harness. They do not register tools on
``ToolRegistry`` and they do not enlarge the harness allowlist. A later
adapter may call the client only after policy has allowed the tool name.
"""
