from src.agent_harness import AgentHarness, ModelResult, Tool, ToolCall, ToolRegistry


# Synthetic data only. This is not connected to a real bank or payment system.
INVOICES = {
    "INV-2026-1001": {
        "invoice_id": "INV-2026-1001",
        "amount": 125000,
        "currency": "BDT",
        "payment_status": "PAID",
        "bank_reference": "SYNTH-BANK-REF-001",
    }
}


def lookup_invoice(invoice_id: str) -> dict:
    """Read-only lookup against the synthetic invoice fixture."""
    return INVOICES.get(invoice_id, {"found": False, "invoice_id": invoice_id})


SUPPLIERS = {
    "SUP-2026-0042": {
        "supplier_id": "SUP-2026-0042",
        "name": "Synthetic Mills Co.",
        "status": "ACTIVE",
        "country": "BD",
    }
}


def lookup_supplier(supplier_id: str) -> dict:
    """Read-only lookup against the synthetic supplier fixture."""
    return SUPPLIERS.get(supplier_id, {"found": False, "supplier_id": supplier_id})


ALLOWED_TOOLS = {"lookup_invoice", "lookup_supplier"}


class DemoModel:
    """Deterministic stand-in for a real LLM. No API key or network needed."""

    def __init__(
        self,
        tool_name: str = "lookup_invoice",
        arguments: dict | None = None,
    ) -> None:
        self.turn = 0
        self.tool_name = tool_name
        self.arguments = (
            {"invoice_id": "INV-2026-1001"} if arguments is None else arguments
        )

    def complete(self, messages, available_tools):
        self.turn += 1

        if self.turn == 1:
            return ModelResult(
                tool_call=ToolCall(
                    name=self.tool_name,
                    arguments=self.arguments,
                )
            )

        observation = next(
            message["content"]
            for message in reversed(messages)
            if message["role"] == "tool"
        )
        if self.tool_name == "lookup_supplier":
            final_text = (
                "Supplier lookup result: the synthetic supplier record reports "
                f"the following authoritative fixture data: {observation}. "
                "This demo has not contacted an external supplier system."
            )
        else:
            final_text = (
                "Investigation result: the synthetic invoice record reports "
                f"the following authoritative fixture data: {observation}. "
                "This demo has not contacted a bank or initiated a payment."
            )
        return ModelResult(final_text=final_text)


def build_registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(
        Tool(
            name="lookup_invoice",
            description="Read invoice status by invoice ID.",
            handler=lookup_invoice,
            required_arguments={"invoice_id"},
            risk="read",
        )
    )
    registry.register(
        Tool(
            name="lookup_supplier",
            description="Read supplier status by supplier ID.",
            handler=lookup_supplier,
            required_arguments={"supplier_id"},
            risk="read",
        )
    )
    return registry


def run_demo(model: DemoModel, user_request: str) -> dict:
    harness = AgentHarness(
        model=model,
        registry=build_registry(),
        allowed_tools=ALLOWED_TOOLS,
        max_steps=3,
    )
    return harness.run(user_request)


def print_result(title: str, result: dict) -> None:
    print(title)
    print("STATUS:", result["status"])
    print("RUN ID:", result["run_id"])
    print("STEPS:", result["steps"])
    print("ANSWER:", result["final_text"])
    print("TRACE:")
    for event in result["trace"]:
        print(" ", event)
    print()


def main() -> None:
    invoice_result = run_demo(
        DemoModel(),
        "Investigate whether invoice INV-2026-1001 has already been paid.",
    )
    print_result("INVOICE LOOKUP", invoice_result)

    supplier_result = run_demo(
        DemoModel(
            tool_name="lookup_supplier",
            arguments={"supplier_id": "SUP-2026-0042"},
        ),
        "Look up supplier SUP-2026-0042.",
    )
    print_result("SUPPLIER LOOKUP", supplier_result)


if __name__ == "__main__":
    main()
