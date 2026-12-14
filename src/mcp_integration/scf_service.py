"""Read-only supply-chain finance lookups over a synthetic invoice book.

This module is the business service. It does not speak MCP, open a database,
or move money. Callers receive copies of records. The stored book cannot be
updated through this API.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Sequence


MAX_SUPPLIER_ID_LENGTH = 64
LEDGER_CURRENCY = "BDT"
SUPPLIER_ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$"
_SUPPLIER_ID_RE = re.compile(SUPPLIER_ID_PATTERN)


class SupplierIdentifierError(ValueError):
    """The caller sent a supplier id this service will not look up."""


class ScfDataError(RuntimeError):
    """The synthetic book cannot answer the question without mixing currencies."""


@dataclass(frozen=True)
class InvoiceRecord:
    invoice_id: str
    supplier_id: str
    amount: int
    currency: str
    status: str
    days_overdue: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "invoice_id": self.invoice_id,
            "supplier_id": self.supplier_id,
            "amount": self.amount,
            "currency": self.currency,
            "status": self.status,
            "days_overdue": self.days_overdue,
        }


def validate_supplier_id(supplier_id: object) -> str:
    """Accept a single supplier token. Reject empty and oversized values."""
    if not isinstance(supplier_id, str):
        raise SupplierIdentifierError("supplier_id must be a string")
    if supplier_id.strip() == "":
        raise SupplierIdentifierError("supplier_id must not be empty")
    if len(supplier_id) > MAX_SUPPLIER_ID_LENGTH:
        raise SupplierIdentifierError(
            f"supplier_id must be at most {MAX_SUPPLIER_ID_LENGTH} characters"
        )
    if _SUPPLIER_ID_RE.fullmatch(supplier_id) is None:
        raise SupplierIdentifierError(
            "supplier_id may contain only letters, digits, hyphens, and underscores, "
            "and must start with a letter or digit"
        )
    return supplier_id


SAMPLE_INVOICES: tuple[InvoiceRecord, ...] = (
    InvoiceRecord(
        invoice_id="INV-001",
        supplier_id="SUP-1001",
        amount=250000,
        currency="BDT",
        status="OVERDUE",
        days_overdue=15,
    ),
    InvoiceRecord(
        invoice_id="INV-002",
        supplier_id="SUP-1001",
        amount=150000,
        currency="BDT",
        status="PAID",
        days_overdue=0,
    ),
    InvoiceRecord(
        invoice_id="INV-003",
        supplier_id="SUP-1002",
        amount=300000,
        currency="BDT",
        status="OVERDUE",
        days_overdue=30,
    ),
)


class ScfBusinessService:
    """Supplier-scoped reads against an immutable in-memory invoice book.

    An unknown supplier is an empty result for that id. It is not an error
    and it does not reveal any other supplier's invoices. Overdue exposure
    counts records whose status is OVERDUE. A paid invoice is excluded even
    if its stored days_overdue value were non-zero.
    """

    def __init__(self, invoices: Sequence[InvoiceRecord] | None = None) -> None:
        source = SAMPLE_INVOICES if invoices is None else invoices
        copied = tuple(source)
        for record in copied:
            if not isinstance(record, InvoiceRecord):
                raise TypeError("invoices must contain InvoiceRecord values")
            if isinstance(record.amount, bool) or not isinstance(record.amount, int):
                raise ScfDataError("invoice amount must be an integer number of minor units")
            if record.amount < 0:
                raise ScfDataError("invoice amount must not be negative")
        self._invoices = copied

    def get_supplier_invoices(self, supplier_id: str) -> dict[str, Any]:
        supplier_id = validate_supplier_id(supplier_id)
        matched = self._for_supplier(supplier_id)
        return {
            "supplier_id": supplier_id,
            "total_invoices": len(matched),
            "invoices": [record.as_dict() for record in matched],
        }

    def get_overdue_exposure(self, supplier_id: str) -> dict[str, Any]:
        supplier_id = validate_supplier_id(supplier_id)
        overdue = tuple(
            record
            for record in self._for_supplier(supplier_id)
            if record.status == "OVERDUE"
        )
        return {
            "supplier_id": supplier_id,
            "overdue_invoice_count": len(overdue),
            "overdue_amount": _total_amount(overdue),
            "currency": _exposure_currency(overdue),
            "invoices": [record.as_dict() for record in overdue],
        }

    def _for_supplier(self, supplier_id: str) -> tuple[InvoiceRecord, ...]:
        return tuple(
            record for record in self._invoices if record.supplier_id == supplier_id
        )


def _total_amount(records: tuple[InvoiceRecord, ...]) -> int:
    currencies = {record.currency for record in records}
    if len(currencies) > 1:
        raise ScfDataError(
            "Cannot total overdue exposure because the supplier's overdue invoices "
            "use more than one currency"
        )
    return sum(record.amount for record in records)


def _exposure_currency(records: tuple[InvoiceRecord, ...]) -> str:
    currencies = {record.currency for record in records}
    if not currencies:
        return LEDGER_CURRENCY
    if len(currencies) > 1:
        raise ScfDataError(
            "Cannot total overdue exposure because the supplier's overdue invoices "
            "use more than one currency"
        )
    return next(iter(currencies))


default_service = ScfBusinessService()
