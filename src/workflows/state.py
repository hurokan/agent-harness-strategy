"""Typed state for one invoice investigation. Values must stay checkpoint-serializable."""

from __future__ import annotations

from typing import Any, TypedDict


class InvestigationState(TypedDict, total=False):
    tenant_id: str
    invoice_id: str
    request_text: str
    execution_id: str
    idempotency_key: str
    started_at: float
    phases: list[str]
    next_node: str
    route: str
    error_class: str | None
    invoice: dict[str, Any] | None
    financing: dict[str, Any] | None
    repayment: dict[str, Any] | None
    bank: dict[str, Any] | None
    analysis: dict[str, Any] | None
    validation: dict[str, Any] | None
    human_review: dict[str, Any] | None
    report: dict[str, Any] | None
    usage: dict[str, int]


KNOWN_FINANCING = frozenset({"DISBURSED", "SETTLED"})
KNOWN_REPAYMENT = frozenset({"SCHEDULED", "SETTLED", "RETURNED", "FAILED"})
KNOWN_BANK = frozenset({"CONFIRMED", "PENDING", "REJECTED"})
