"""Redact secrets and account identifiers before they reach logs or traces."""

from __future__ import annotations

import re
from typing import Any


SENSITIVE_KEYS = frozenset({
    "account_number",
    "bank_account",
    "iban",
    "password",
    "api_key",
    "secret",
    "authorization",
    "x-api-key",
    "anthropic_api_key",
    "langfuse_secret_key",
    "langfuse_public_key",
})

_SECRET_TEXT = re.compile(
    r"(sk-ant-[A-Za-z0-9_\-]+|sk-lf-[A-Za-z0-9_\-]+|pk-lf-[A-Za-z0-9_\-]+)",
)


def redact(value: Any) -> Any:
    """Return a copy safe to log. Mapping keys and known secret strings are removed."""
    if isinstance(value, dict):
        cleaned: dict[Any, Any] = {}
        for key, item in value.items():
            if isinstance(key, str) and key.lower() in SENSITIVE_KEYS:
                cleaned[key] = "[redacted]"
            else:
                cleaned[key] = redact(item)
        return cleaned
    if isinstance(value, list):
        return [redact(item) for item in value]
    if isinstance(value, tuple):
        return tuple(redact(item) for item in value)
    if isinstance(value, str):
        return _SECRET_TEXT.sub("[redacted]", value)
    return value
