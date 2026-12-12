"""Offline invoice investigation. No API key, Langfuse account, or bank connection."""

from src.workflows.invoice_investigation import InvestigationRunner


REQUEST = (
    "Investigate why invoice INV-2026-1045 has not been paid. "
    "Check financing status, repayment records and bank response. "
    "Generate an evidence-based investigation report."
)


def main() -> None:
    runner = InvestigationRunner.from_env()
    result = runner.start("INV-2026-1045", request_text=REQUEST)
    report = result["report"]
    print("INVOICE INVESTIGATION")
    print("STATUS:", result["status"])
    print("EXECUTION:", result["execution_id"])
    print("OUTCOME:", report["outcome"])
    print("PAYMENT:", report["payment_status"])
    print("BANK:", report["bank_status"])
    print("STATEMENT:", report["statement"])
    print("EVIDENCE:", ", ".join(report["evidence_ids"]))
    print("TRACE BACKEND:", runner.deps.observer.backend)


if __name__ == "__main__":
    main()
