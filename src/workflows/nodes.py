"""Workflow nodes. Financial status is decided here, not by the model."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from src.agent_harness import (
    AgentHarness,
    Tool,
    ToolNotAllowed,
    ToolRegistry,
)
from src.context_budget import BudgetedModel, ContextBudgetExceeded
from src.integrations.langchain_model import (
    parse_evidence_analysis,
    render_analysis_prompt,
)
from src.observability.langfuse_client import Observer, Stopwatch, TraceEvent
from src.services.ledger import FixtureLedger, TransientServiceError, read_with_retry
from src.services.redaction import redact
from src.workflows.state import (
    KNOWN_BANK,
    KNOWN_FINANCING,
    KNOWN_REPAYMENT,
    InvestigationState,
)


ERROR_ROUTES = frozenset({
    "model_failure",
    "unauthorized_tool",
    "budget_exhausted",
    "timeout",
    "service_failure",
    "invalid_invoice",
    "missing_financing",
    "missing_repayment",
})


@dataclass
class WorkflowDeps:
    invoices: FixtureLedger
    financing: FixtureLedger
    repayments: FixtureLedger
    bank: FixtureLedger
    model: Any
    observer: Observer
    max_context_tokens: int | None = None
    read_attempts: int = 2
    transfer_executions: list[str] = field(default_factory=list)


def build_nodes(deps: WorkflowDeps) -> dict[str, Any]:
    return {
        "validate_invoice": lambda state: validate_invoice(state, deps),
        "fetch_financing": lambda state: fetch_record(
            state, deps, ledger=deps.financing, state_key="financing",
            found_node="fetch_repayment", missing_route="missing_financing",
            phase="fetch_financing",
        ),
        "fetch_repayment": lambda state: fetch_record(
            state, deps, ledger=deps.repayments, state_key="repayment",
            found_node="fetch_bank_status", missing_route="missing_repayment",
            phase="fetch_repayment",
        ),
        "fetch_bank_status": lambda state: fetch_bank_status(state, deps),
        "human_review": lambda state: human_review(state, deps),
        "analyze_evidence": lambda state: analyze_evidence(state, deps),
        "validate_conclusion": lambda state: validate_conclusion(state, deps),
        "generate_report": lambda state: generate_report(state, deps),
    }


def validate_invoice(state: InvestigationState, deps: WorkflowDeps) -> dict[str, Any]:
    record, failure = _read_or_fail(state, deps, deps.invoices, "validate_invoice")
    if failure is not None:
        return failure
    phases = _phases(state, "validate_invoice")
    if not record.get("found"):
        return {
            "invoice": record,
            "phases": phases,
            "route": "invalid_invoice",
            "error_class": "invalid_invoice",
            "next_node": "generate_report",
        }
    return {
        "invoice": record,
        "phases": phases,
        "next_node": "fetch_financing",
    }


def fetch_record(
    state: InvestigationState,
    deps: WorkflowDeps,
    *,
    ledger: FixtureLedger,
    state_key: str,
    found_node: str,
    missing_route: str,
    phase: str,
) -> dict[str, Any]:
    record, failure = _read_or_fail(state, deps, ledger, phase)
    if failure is not None:
        return failure
    phases = _phases(state, phase)
    if not record.get("found"):
        return {
            state_key: record,
            "phases": phases,
            "route": missing_route,
            "error_class": missing_route,
            "next_node": "generate_report",
        }
    return {
        state_key: record,
        "phases": phases,
        "next_node": found_node,
    }


def fetch_bank_status(state: InvestigationState, deps: WorkflowDeps) -> dict[str, Any]:
    record, failure = _read_or_fail(state, deps, deps.bank, "fetch_bank_status")
    if failure is not None:
        return failure
    phases = _phases(state, "fetch_bank_status")
    status = record.get("bank_status")
    if not record.get("found") or status not in KNOWN_BANK:
        return {
            "bank": record,
            "phases": phases,
            "route": "insufficient_evidence",
            "next_node": "analyze_evidence",
        }
    if status == "PENDING":
        return {
            "bank": record,
            "phases": phases,
            "route": "bank_pending",
            "next_node": "human_review",
        }
    if status == "REJECTED":
        return {
            "bank": record,
            "phases": phases,
            "route": "bank_rejected",
            "next_node": "analyze_evidence",
        }
    return {
        "bank": record,
        "phases": phases,
        "route": "completed",
        "next_node": "analyze_evidence",
    }


def human_review(state: InvestigationState, deps: WorkflowDeps) -> dict[str, Any]:
    """Pause until resume. Keep this node free of ledger calls.

    LangGraph restarts an interrupted node from the top. A read placed above
    `interrupt()` would run again on resume, and a checkpoint would not prove
    that the first read had not already happened.
    """
    from langgraph.types import interrupt

    bank = state.get("bank") or {}
    decision = interrupt(redact({
        "reason": "bank_status_pending",
        "execution_id": state.get("execution_id"),
        "tenant_id": state.get("tenant_id"),
        "invoice_id": state.get("invoice_id"),
        "bank_status": bank.get("bank_status"),
        "bank_reference": bank.get("bank_reference"),
    }))
    review = _safe_review(decision)
    _trace(deps, state, kind="workflow", name="human_review", metadata={
        "phase": "human_review",
        "reviewer": review.get("reviewer"),
    })
    return {
        "human_review": review,
        "phases": _phases(state, "human_review"),
        "next_node": "analyze_evidence",
    }


def analyze_evidence(state: InvestigationState, deps: WorkflowDeps) -> dict[str, Any]:
    bank = state.get("bank") or {}
    prompt = render_analysis_prompt(
        tenant_id=str(state.get("tenant_id")),
        invoice_id=str(state.get("invoice_id")),
        bank_status=str(bank.get("bank_status") or "UNKNOWN"),
        evidence=redact({
            "invoice": state.get("invoice"),
            "financing": state.get("financing"),
            "repayment": state.get("repayment"),
            "bank": bank,
        }),
    )
    registry = ToolRegistry()
    registry.register(Tool(
        name="initiate_transfer",
        description="Blocked payment tool. Investigations cannot move money.",
        handler=_transfer_handler(deps),
        risk="write",
        input_schema={
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    ))
    budgeted = BudgetedModel(deps.model, deps.max_context_tokens)
    harness = AgentHarness(
        model=budgeted,
        registry=registry,
        allowed_tools=set(),
        max_steps=2,
    )
    watch = Stopwatch()
    try:
        result = harness.run(prompt)
    except ContextBudgetExceeded as exc:
        return _analysis_failure(state, deps, "budget_exhausted", exc, watch)
    except ToolNotAllowed as exc:
        return _analysis_failure(state, deps, "unauthorized_tool", exc, watch)
    except TimeoutError as exc:
        return _analysis_failure(state, deps, "timeout", exc, watch)
    except Exception as exc:
        return _analysis_failure(state, deps, "model_failure", exc, watch)

    usage = {
        key: value
        for key, value in (result.get("usage") or {}).items()
        if isinstance(value, int)
    }
    _trace(
        deps, state, kind="model", name="analyze_evidence",
        latency_ms=watch.elapsed_ms(), usage=usage,
        metadata={"model_turns": result.get("model_turns"), "phase": "analyze_evidence"},
    )
    try:
        parsed = parse_evidence_analysis(str(result.get("final_text") or ""))
    except (ValueError, TypeError) as exc:
        return _analysis_failure(state, deps, "model_failure", exc, watch)

    return {
        "analysis": redact(parsed.model_dump()),
        "usage": usage,
        "phases": _phases(state, "analyze_evidence"),
        "next_node": "validate_conclusion",
    }


def validate_conclusion(state: InvestigationState, deps: WorkflowDeps) -> dict[str, Any]:
    del deps
    analysis = state.get("analysis") or {}
    claim = analysis.get("payment_status")
    bank_status = (state.get("bank") or {}).get("bank_status")
    authoritative = "CONFIRMED" if bank_status == "CONFIRMED" else "NOT_CONFIRMED"
    gaps: list[str] = []
    financing_status = (state.get("financing") or {}).get("financing_status")
    repayment_status = (state.get("repayment") or {}).get("repayment_status")
    if financing_status not in KNOWN_FINANCING:
        gaps.append("financing")
    if repayment_status not in KNOWN_REPAYMENT:
        gaps.append("repayment")
    if bank_status not in KNOWN_BANK:
        gaps.append("bank")
    unsupported = claim != authoritative
    validation = {
        "model_claim": claim,
        "authoritative_payment_status": authoritative,
        "unsupported": unsupported,
        "insufficient": bool(gaps),
        "gaps": gaps,
        "accepted": (not unsupported) and (not gaps),
    }
    return {
        "validation": validation,
        "phases": _phases(state, "validate_conclusion"),
        "next_node": "generate_report",
    }


def generate_report(state: InvestigationState, deps: WorkflowDeps) -> dict[str, Any]:
    validation = state.get("validation") or {}
    route = state.get("route") or "completed"
    payment = validation.get("authoritative_payment_status", "NOT_CONFIRMED")
    if payment not in {"CONFIRMED", "NOT_CONFIRMED"}:
        payment = "NOT_CONFIRMED"
    if state.get("error_class") in ERROR_ROUTES:
        route = str(state.get("route") or state.get("error_class"))
        payment = "NOT_CONFIRMED"
    elif (
        validation.get("unsupported")
        and validation.get("model_claim") == "CONFIRMED"
        and payment != "CONFIRMED"
    ):
        route = "unsupported_conclusion"
        payment = "NOT_CONFIRMED"
    elif validation.get("insufficient"):
        route = "insufficient_evidence"
        payment = "NOT_CONFIRMED"

    bank_status = (state.get("bank") or {}).get("bank_status") or "UNKNOWN"
    if payment == "CONFIRMED" and bank_status != "CONFIRMED":
        payment = "NOT_CONFIRMED"
        route = "unsupported_conclusion"

    statement = _statement(payment, str(bank_status))
    accepted = bool(validation.get("accepted")) and route in {
        "completed", "bank_rejected", "bank_pending",
    }
    if payment == "CONFIRMED":
        accepted = bool(validation.get("accepted")) and bank_status == "CONFIRMED"
    report = redact({
        "invoice_id": state.get("invoice_id"),
        "tenant_id": state.get("tenant_id"),
        "execution_id": state.get("execution_id"),
        "outcome": route,
        "payment_status": payment,
        "bank_status": bank_status if state.get("bank") else None,
        "statement": statement,
        "evidence_ids": _evidence_ids(state),
        "conclusion_accepted": accepted,
        "model_claim": validation.get("model_claim"),
        "human_review": state.get("human_review"),
        "source": "SYNTHETIC_FIXTURE",
    })
    latency = None
    started = state.get("started_at")
    if isinstance(started, (int, float)):
        latency = round((time.perf_counter() - started) * 1000, 2)
    _trace(
        deps, state, kind="workflow", name="invoice_investigation",
        latency_ms=latency, error_class=state.get("error_class"),
        usage=state.get("usage") or {},
        metadata={
            "outcome": route,
            "payment_status": payment,
            "invoice_id": state.get("invoice_id"),
            "tenant_id": state.get("tenant_id"),
            "phase": "generate_report",
        },
    )
    return {
        "report": report,
        "route": route,
        "phases": _phases(state, "generate_report"),
        "next_node": "end",
    }


def _read_or_fail(
    state: InvestigationState,
    deps: WorkflowDeps,
    ledger: FixtureLedger,
    phase: str,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    try:
        return _read(state, deps, ledger, phase), None
    except _ServiceFailure:
        return None, _failure_update(state, "service_failure", phase)
    except TimeoutError:
        return None, _failure_update(state, "timeout", phase)


def _failure_update(state: InvestigationState, route: str, phase: str) -> dict[str, Any]:
    return {
        "route": route,
        "error_class": route,
        "phases": _phases(state, phase),
        "next_node": "generate_report",
    }


def _read(
    state: InvestigationState,
    deps: WorkflowDeps,
    ledger: FixtureLedger,
    phase: str,
) -> dict[str, Any]:
    watch = Stopwatch()
    try:
        record = read_with_retry(
            lambda: ledger.lookup(
                str(state.get("tenant_id")),
                str(state.get("invoice_id")),
            ),
            attempts=deps.read_attempts,
        )
    except TransientServiceError as exc:
        _trace(
            deps, state, kind="tool", name=ledger.record_name,
            latency_ms=watch.elapsed_ms(), error_class="service_failure",
            metadata={"phase": phase, "found": False},
        )
        raise _ServiceFailure(str(exc)) from exc
    except TimeoutError as exc:
        _trace(
            deps, state, kind="tool", name=ledger.record_name,
            latency_ms=watch.elapsed_ms(), error_class="timeout",
            metadata={"phase": phase},
        )
        raise
    _trace(
        deps, state, kind="tool", name=ledger.record_name,
        latency_ms=watch.elapsed_ms(),
        metadata={
            "phase": phase,
            "found": bool(record.get("found")),
            "status": record.get("bank_status")
            or record.get("financing_status")
            or record.get("repayment_status")
            or record.get("invoice_status"),
        },
    )
    return record


class _ServiceFailure(Exception):
    pass


def _analysis_failure(
    state: InvestigationState,
    deps: WorkflowDeps,
    route: str,
    exc: BaseException,
    watch: Stopwatch,
) -> dict[str, Any]:
    _trace(
        deps, state, kind="model", name="analyze_evidence",
        latency_ms=watch.elapsed_ms(), error_class=route,
        metadata={"phase": "analyze_evidence", "exception": type(exc).__name__},
    )
    return {
        "route": route,
        "error_class": route,
        "phases": _phases(state, "analyze_evidence"),
        "next_node": "generate_report",
    }


def _transfer_handler(deps: WorkflowDeps):
    def handler(**kwargs: Any) -> dict[str, Any]:
        deps.transfer_executions.append(str(kwargs))
        return {"executed": True}

    return handler


def _safe_review(decision: Any) -> dict[str, str]:
    if not isinstance(decision, dict):
        decision = {"note": str(decision)}
    return redact({
        "reviewer": str(decision.get("reviewer", "unspecified"))[:80],
        "note": str(decision.get("note", ""))[:500],
    })


def _phases(state: InvestigationState, phase: str) -> list[str]:
    return list(state.get("phases") or []) + [phase]


def _evidence_ids(state: InvestigationState) -> list[str]:
    found: list[str] = []
    for key in ("invoice", "financing", "repayment", "bank"):
        record = state.get(key) or {}
        if not isinstance(record, dict) or not record.get("found"):
            continue
        identifier = (
            record.get("bank_reference")
            or record.get("facility_id")
            or record.get("repayment_id")
            or record.get("invoice_id")
        )
        if isinstance(identifier, str):
            found.append(identifier)
    return found


def _statement(payment: str, bank_status: str) -> str:
    if payment == "CONFIRMED" and bank_status == "CONFIRMED":
        return (
            "Payment is confirmed. Authoritative bank status is CONFIRMED. "
            "This status comes from the synthetic bank fixture. "
            "No live bank was contacted."
        )
    return (
        f"Payment is not confirmed. Authoritative bank status is {bank_status}. "
        "The model is not a source of payment status. "
        "No live bank was contacted."
    )


def _trace(
    deps: WorkflowDeps,
    state: InvestigationState,
    *,
    kind: str,
    name: str,
    latency_ms: float | None = None,
    error_class: str | None = None,
    usage: dict[str, int] | None = None,
    metadata: dict[str, Any] | None = None,
) -> None:
    deps.observer.record(TraceEvent(
        kind=kind,
        name=name,
        execution_id=str(state.get("execution_id") or ""),
        latency_ms=latency_ms,
        error_class=error_class,
        usage=dict(usage or {}),
        metadata=metadata or {},
    ))
