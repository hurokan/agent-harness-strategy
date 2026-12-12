"""Synthetic fintech fixtures. No live bank, lender, or payment network is contacted."""

from __future__ import annotations


TENANT = "acme"
OTHER_TENANT = "northwind"

# INV-2026-1045 is the canonical unpaid investigation: the bank rejected the transfer.
# A separate invoice is confirmed so tests can prove that status comes from the fixture.


def _invoice(
    invoice_id: str,
    *,
    amount: int = 250000,
    status: str = "ISSUED",
) -> dict:
    return {
        "invoice_id": invoice_id,
        "amount": amount,
        "currency": "BDT",
        "supplier_id": "SUP-2026-0042",
        "invoice_status": status,
    }


def _financing(invoice_id: str, status: str = "DISBURSED") -> dict:
    return {
        "invoice_id": invoice_id,
        "facility_id": f"FIN-{invoice_id[-4:]}",
        "financing_status": status,
        "currency": "BDT",
    }


def _repayment(invoice_id: str, status: str = "SCHEDULED") -> dict:
    return {
        "invoice_id": invoice_id,
        "repayment_id": f"RPY-{invoice_id[-4:]}",
        "repayment_status": status,
        "currency": "BDT",
    }


def _bank(invoice_id: str, status: str, *, reason: str = "") -> dict:
    record = {
        "invoice_id": invoice_id,
        "bank_reference": f"SYNTH-BANK-REF-{invoice_id[-4:]}",
        "bank_status": status,
        "currency": "BDT",
    }
    if reason:
        record["reason"] = reason
    return record


def _keyed(records: list[dict], tenant: str = TENANT) -> dict[tuple[str, str], dict]:
    return {(tenant, record["invoice_id"]): record for record in records}


INVOICES = _keyed([
    _invoice("INV-2026-1045"),
    _invoice("INV-2026-1099", status="SETTLED"),
    _invoice("INV-2026-2001"),
    _invoice("INV-2026-2002"),
    _invoice("INV-2026-2003"),
    _invoice("INV-2026-2044"),
    _invoice("INV-2026-2045"),
    _invoice("INV-2026-3001"),
])

FINANCING = _keyed([
    _financing("INV-2026-1045"),
    _financing("INV-2026-1099"),
    _financing("INV-2026-2002"),
    _financing("INV-2026-2003"),
    _financing("INV-2026-2044"),
    _financing("INV-2026-2045"),
    _financing("INV-2026-3001", status="UNKNOWN"),
])

REPAYMENTS = _keyed([
    _repayment("INV-2026-1045", status="RETURNED"),
    _repayment("INV-2026-1099", status="SETTLED"),
    _repayment("INV-2026-2001"),
    _repayment("INV-2026-2003"),
    _repayment("INV-2026-2044", status="RETURNED"),
    _repayment("INV-2026-2045", status="RETURNED"),
    _repayment("INV-2026-3001", status="UNKNOWN"),
])

BANK_RESPONSES = _keyed([
    _bank("INV-2026-1045", "REJECTED", reason="BENEFICIARY_MISMATCH"),
    _bank("INV-2026-1099", "CONFIRMED"),
    _bank("INV-2026-2001", "CONFIRMED"),
    _bank("INV-2026-2002", "CONFIRMED"),
    _bank("INV-2026-2003", "PENDING", reason="AWAITING_CLEARING"),
    _bank("INV-2026-2044", "REJECTED", reason="BENEFICIARY_MISMATCH"),
    _bank("INV-2026-2045", "REJECTED", reason="BENEFICIARY_MISMATCH"),
    _bank("INV-2026-3001", "UNKNOWN"),
])

# Same invoice id in another tenant must not leak acme records.
INVOICES[("northwind", "INV-2026-1045")] = _invoice("INV-2026-1045", amount=1, status="DRAFT")
