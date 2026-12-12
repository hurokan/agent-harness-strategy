"""Deterministic local financial reads for the invoice investigation workflow."""

from src.services.fixtures import (
    BANK_RESPONSES,
    FINANCING,
    INVOICES,
    REPAYMENTS,
    TENANT,
)
from src.services.ledger import FixtureLedger, TransientServiceError, read_with_retry


def invoice_service(**kwargs) -> FixtureLedger:
    return FixtureLedger(INVOICES, record_name="invoice", **kwargs)


def financing_service(**kwargs) -> FixtureLedger:
    return FixtureLedger(FINANCING, record_name="financing", **kwargs)


def repayment_service(**kwargs) -> FixtureLedger:
    return FixtureLedger(REPAYMENTS, record_name="repayment", **kwargs)


def bank_service(**kwargs) -> FixtureLedger:
    return FixtureLedger(BANK_RESPONSES, record_name="bank", **kwargs)
