import os
from pathlib import Path

from src.agent_harness import AgentHarness, Model, ModelResult, Tool, ToolCall, ToolRegistry
from src.claude_model import FINTECH_SYSTEM_PROMPT, ClaudeModel, load_dotenv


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


PAYMENTS = {
    "PAY-10025": {
        "payment_reference": "PAY-10025",
        "status": "SETTLED",
        "amount": 125000,
        "currency": "BDT",
        "source": "SYNTHETIC_FIXTURE",
    }
}


def get_payment_status(payment_reference: str) -> dict:
    """Read-only lookup against synthetic payment data."""
    return PAYMENTS.get(
        payment_reference,
        {
            "found": False,
            "payment_reference": payment_reference,
        },
    )


ALLOWED_TOOLS = {"lookup_invoice", "lookup_supplier", "get_payment_status"}


def _id_schema(argument_name: str) -> dict:
    return {
        "type": "object",
        "properties": {
            argument_name: {"type": "string", "minLength": 1},
        },
        "required": [argument_name],
        "additionalProperties": False,
    }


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
            input_schema=_id_schema("invoice_id"),
        )
    )
    registry.register(
        Tool(
            name="lookup_supplier",
            description="Read supplier status by supplier ID.",
            handler=lookup_supplier,
            required_arguments={"supplier_id"},
            risk="read",
            input_schema=_id_schema("supplier_id"),
        )
    )
    registry.register(
        Tool(
            name="get_payment_status",
            description="Read synthetic payment status by payment reference.",
            handler=get_payment_status,
            required_arguments={"payment_reference"},
            risk="read",
            input_schema=_id_schema("payment_reference"),
        )
    )
    return registry


def run_demo(model: Model, user_request: str, max_steps: int = 3) -> dict:
    harness = AgentHarness(
        model=model,
        registry=build_registry(),
        allowed_tools=ALLOWED_TOOLS,
        max_steps=max_steps,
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


PAYMENT_CASE_REQUEST = (
    "Check the supplier's status and retrieve the latest payment status "
    "for reference PAY-10025."
)


class ScriptedModel:
    """Offline stand-in that replays prepared ModelResult values."""

    def __init__(self, results: list[ModelResult]) -> None:
        self._results = list(results)

    def complete(self, messages, available_tools) -> ModelResult:
        if not self._results:
            return ModelResult(final_text="done")
        return self._results.pop(0)


def payment_case_model() -> ScriptedModel:
    return ScriptedModel([
        ModelResult(tool_calls=(
            ToolCall(
                "lookup_supplier",
                {"supplier_id": "SUP-2026-0042"},
                "supplier-call",
            ),
            ToolCall(
                "get_payment_status",
                {"payment_reference": "PAY-10025"},
                "payment-call",
            ),
        )),
        ModelResult(
            final_text=(
                "Supplier SUP-2026-0042 status is ACTIVE. "
                "Payment PAY-10025 status is SETTLED. "
                "This demo has not contacted a real bank or payment system."
            )
        ),
    ])


def main() -> None:
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    mode = os.environ.get("HARNESS_MODEL", "mock").strip().lower() or "mock"
    invoice_request = (
        "Investigate whether invoice INV-2026-1001 has already been paid."
    )
    supplier_request = "Look up supplier SUP-2026-0042."

    if mode == "claude":
        # Same harness, allowlist, and synthetic tools. Only the model changes.
        model = ClaudeModel.from_env(system=FINTECH_SYSTEM_PROMPT)
        print_result(
            "SUPPLIER AND PAYMENT",
            run_demo(model, PAYMENT_CASE_REQUEST, max_steps=4),
        )
        return
    if mode != "mock":
        raise SystemExit("HARNESS_MODEL must be 'mock' or 'claude'")

    print_result("INVOICE LOOKUP", run_demo(DemoModel(), invoice_request))
    print_result(
        "SUPPLIER LOOKUP",
        run_demo(
            DemoModel(
                tool_name="lookup_supplier",
                arguments={"supplier_id": "SUP-2026-0042"},
            ),
            supplier_request,
        ),
    )
    print_result(
        "SUPPLIER AND PAYMENT",
        run_demo(payment_case_model(), PAYMENT_CASE_REQUEST),
    )


if __name__ == "__main__":
    main()
