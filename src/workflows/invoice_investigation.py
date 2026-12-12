"""LangGraph orchestration for one invoice investigation.

The graph chooses the next investigation step. AgentHarness still authorizes
every model-proposed tool. Fixture services own financial facts.
"""

from __future__ import annotations

import threading
import time
import uuid
from typing import Any

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from src.observability.langfuse_client import LocalTraceStore, Observer, build_observer
from src.services import (
    bank_service,
    financing_service,
    invoice_service,
    repayment_service,
)
from src.services.ledger import FixtureLedger
from src.services.redaction import redact
from src.workflows.nodes import WorkflowDeps, build_nodes
from src.workflows.state import InvestigationState


_GRAPH_NODES = (
    "validate_invoice",
    "fetch_financing",
    "fetch_repayment",
    "fetch_bank_status",
    "human_review",
    "analyze_evidence",
    "validate_conclusion",
    "generate_report",
)


class EvidenceMirrorModel:
    """Offline model. It echoes the bank status already printed in the prompt."""

    def complete(self, messages, available_tools):
        from src.agent_harness import ModelResult

        text = ""
        if messages:
            text = str(messages[-1].get("content", ""))
        bank_status = "UNKNOWN"
        marker = "BANK_STATUS="
        if marker in text:
            bank_status = text.split(marker, 1)[1].split()[0].strip(".,;:")
        payment = "CONFIRMED" if bank_status == "CONFIRMED" else "NOT_CONFIRMED"
        import json
        return ModelResult(
            final_text=json.dumps({
                "payment_status": payment,
                "summary": "The claim follows the synthetic bank status in the prompt.",
                "evidence_ids": ["invoice", "financing", "repayment", "bank"],
            }),
            usage={"input_tokens": 11, "output_tokens": 5},
        )


class InvestigationRunner:
    """Run, resume, and deduplicate investigations on one in-memory checkpointer."""

    def __init__(
        self,
        *,
        model: Any | None = None,
        observer: Observer | None = None,
        invoices: FixtureLedger | None = None,
        financing: FixtureLedger | None = None,
        repayments: FixtureLedger | None = None,
        bank: FixtureLedger | None = None,
        max_context_tokens: int | None = None,
        read_attempts: int = 2,
        checkpointer: InMemorySaver | None = None,
    ) -> None:
        self.transfer_executions: list[str] = []
        self.deps = WorkflowDeps(
            invoices=invoices or invoice_service(),
            financing=financing or financing_service(),
            repayments=repayments or repayment_service(),
            bank=bank or bank_service(),
            model=model or EvidenceMirrorModel(),
            observer=observer or LocalTraceStore(),
            max_context_tokens=max_context_tokens,
            read_attempts=read_attempts,
            transfer_executions=self.transfer_executions,
        )
        self.checkpointer = checkpointer or InMemorySaver()
        self.graph = compile_investigation(self.deps, self.checkpointer)
        self._locks_guard = threading.Lock()
        self._locks: dict[str, threading.Lock] = {}

    @classmethod
    def from_env(cls, **kwargs: Any) -> InvestigationRunner:
        """Read optional Langfuse settings. Existing process variables win."""
        from pathlib import Path

        from src.claude_model import load_dotenv

        load_dotenv(Path(__file__).resolve().parents[2] / ".env")
        observer = kwargs.pop("observer", None) or build_observer()
        return cls(observer=observer, **kwargs)

    def start(
        self,
        invoice_id: str,
        *,
        tenant_id: str = "acme",
        idempotency_key: str | None = None,
        request_text: str = "",
    ) -> dict[str, Any]:
        key = idempotency_key or f"{tenant_id}:{invoice_id}"
        thread_id = f"{tenant_id}:{key}"
        with self._lock(thread_id):
            config = _config(thread_id)
            snapshot = self.graph.get_state(config)
            if snapshot.created_at is not None:
                return _view(snapshot, duplicate=True, thread_id=thread_id)
            execution_id = str(uuid.uuid4())
            initial: InvestigationState = {
                "tenant_id": tenant_id,
                "invoice_id": invoice_id,
                "request_text": request_text,
                "execution_id": execution_id,
                "idempotency_key": key,
                "started_at": time.perf_counter(),
                "phases": [],
                "usage": {},
            }
            self.graph.invoke(initial, config)
            snapshot = self.graph.get_state(config)
            return _view(snapshot, duplicate=False, thread_id=thread_id)

    def resume(
        self,
        invoice_id: str,
        decision: dict[str, Any],
        *,
        tenant_id: str = "acme",
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        key = idempotency_key or f"{tenant_id}:{invoice_id}"
        thread_id = f"{tenant_id}:{key}"
        with self._lock(thread_id):
            config = _config(thread_id)
            snapshot = self.graph.get_state(config)
            if snapshot.created_at is None:
                raise LookupError(f"No investigation checkpoint for {thread_id}")
            if not snapshot.interrupts:
                return _view(snapshot, duplicate=True, thread_id=thread_id)
            self.graph.invoke(Command(resume=redact(decision)), config)
            snapshot = self.graph.get_state(config)
            return _view(snapshot, duplicate=False, thread_id=thread_id)

    def _lock(self, thread_id: str) -> threading.Lock:
        with self._locks_guard:
            if thread_id not in self._locks:
                self._locks[thread_id] = threading.Lock()
            return self._locks[thread_id]


def compile_investigation(deps: WorkflowDeps, checkpointer: InMemorySaver):
    nodes = build_nodes(deps)
    graph = StateGraph(InvestigationState)
    for name in _GRAPH_NODES:
        graph.add_node(name, nodes[name])
    graph.add_edge(START, "validate_invoice")
    _route(graph, "validate_invoice", ["fetch_financing", "generate_report"])
    _route(graph, "fetch_financing", ["fetch_repayment", "generate_report"])
    _route(graph, "fetch_repayment", ["fetch_bank_status", "generate_report"])
    _route(graph, "fetch_bank_status", [
        "human_review",
        "analyze_evidence",
        "generate_report",
    ])
    graph.add_edge("human_review", "analyze_evidence")
    _route(graph, "analyze_evidence", ["validate_conclusion", "generate_report"])
    graph.add_edge("validate_conclusion", "generate_report")
    graph.add_edge("generate_report", END)
    return graph.compile(checkpointer=checkpointer)


def _route(graph: StateGraph, source: str, destinations: list[str]) -> None:
    graph.add_conditional_edges(
        source,
        lambda state: state.get("next_node", "generate_report"),
        destinations,
    )


def _config(thread_id: str) -> dict[str, Any]:
    return {"configurable": {"thread_id": thread_id}}


def _view(snapshot, *, duplicate: bool, thread_id: str) -> dict[str, Any]:
    values = snapshot.values or {}
    interrupted = bool(snapshot.interrupts)
    error_class = values.get("error_class")
    if interrupted:
        status = "interrupted"
    elif error_class in {
        "model_failure",
        "unauthorized_tool",
        "budget_exhausted",
        "timeout",
        "service_failure",
    }:
        status = "failed"
    else:
        status = "completed"
    interrupt_value = None
    if snapshot.interrupts:
        interrupt_value = redact(snapshot.interrupts[0].value)
    return {
        "execution_id": values.get("execution_id"),
        "status": status,
        "outcome": (values.get("report") or {}).get("outcome") or values.get("route"),
        "report": values.get("report"),
        "interrupt": interrupt_value,
        "error_class": error_class,
        "phases": list(values.get("phases") or []),
        "duplicate": duplicate,
        "thread_id": thread_id,
    }

