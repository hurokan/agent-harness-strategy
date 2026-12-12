"""Read-only synthetic lookups. Call counts are recorded for idempotency tests."""

from __future__ import annotations

import threading
from typing import Callable

from src.services.redaction import redact


class TransientServiceError(Exception):
    """A read failed before a result existed. Safe to retry."""


class FixtureLedger:
    """Tenant-scoped fixture reader.

    A completed workflow checkpoint is not evidence that this read did not
    already happen. Callers retry only TransientServiceError, and they do not
    infer "no side effect" from a missing or partial checkpoint.
    """

    def __init__(
        self,
        fixtures: dict[tuple[str, str], dict],
        *,
        record_name: str,
        before_read: Callable[[str, str], None] | None = None,
    ) -> None:
        self._fixtures = fixtures
        self.record_name = record_name
        self._before_read = before_read
        self.calls: list[tuple[str, str]] = []
        self._lock = threading.Lock()

    def lookup(self, tenant_id: str, invoice_id: str) -> dict:
        with self._lock:
            self.calls.append((tenant_id, invoice_id))
        if self._before_read is not None:
            self._before_read(tenant_id, invoice_id)
        record = self._fixtures.get((tenant_id, invoice_id))
        if record is None:
            return {
                "found": False,
                "record": self.record_name,
                "invoice_id": invoice_id,
                "tenant_id": tenant_id,
                "source": "SYNTHETIC_FIXTURE",
            }
        body = redact(dict(record))
        body["found"] = True
        body["record"] = self.record_name
        body["tenant_id"] = tenant_id
        body["source"] = "SYNTHETIC_FIXTURE"
        return body


def read_with_retry(operation, *, attempts: int = 2):
    """Retry an idempotent read. Timeouts and other errors are not retried."""
    if attempts < 1:
        raise ValueError("attempts must be at least 1")
    last_error: TransientServiceError | None = None
    for attempt in range(attempts):
        try:
            return operation()
        except TransientServiceError as exc:
            last_error = exc
            if attempt == attempts - 1:
                raise
    raise TransientServiceError("read failed") if last_error is None else last_error
