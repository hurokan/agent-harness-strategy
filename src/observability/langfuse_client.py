"""Workflow tracing. Missing Langfuse credentials stay on a local recorder."""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

from src.services.redaction import redact


logger = logging.getLogger("agent_harness.investigation")


@dataclass
class TraceEvent:
    kind: str
    name: str
    execution_id: str
    latency_ms: float | None = None
    error_class: str | None = None
    usage: dict[str, int] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


class Observer(Protocol):
    def record(self, event: TraceEvent) -> None:
        ...


class LocalTraceStore:
    """In-process trace used when Langfuse is not configured. No network calls."""

    def __init__(self) -> None:
        self.events: list[TraceEvent] = []
        self.backend = "local"

    def record(self, event: TraceEvent) -> None:
        safe = TraceEvent(
            kind=event.kind,
            name=event.name,
            execution_id=event.execution_id,
            latency_ms=event.latency_ms,
            error_class=event.error_class,
            usage=dict(event.usage),
            metadata=redact(event.metadata),
        )
        self.events.append(safe)
        logger.info("investigation_trace %s", json.dumps(_event_dict(safe), sort_keys=True))


class LangfuseTraceStore:
    """Send redacted spans when Langfuse credentials are present.

    Import and client construction happen only after the credentials check.
    Export errors are recorded locally and do not fail the investigation.
    """

    def __init__(self, *, public_key: str, secret_key: str, host: str) -> None:
        from langfuse import Langfuse

        self.backend = "langfuse"
        self._local = LocalTraceStore()
        self._client = Langfuse(
            public_key=public_key,
            secret_key=secret_key,
            host=host or None,
        )

    def record(self, event: TraceEvent) -> None:
        self._local.record(event)
        try:
            observation = self._client.start_observation(
                name=event.name,
                as_type=_observation_type(event.kind),
                metadata=redact({
                    "execution_id": event.execution_id,
                    "error_class": event.error_class,
                    **event.metadata,
                }),
            )
            if event.usage:
                observation.update(usage_details=dict(event.usage))
            if event.error_class:
                observation.update(level="ERROR", status_message=event.error_class)
            observation.end()
        except Exception as exc:
            self._local.record(TraceEvent(
                kind="error",
                name="langfuse_export",
                execution_id=event.execution_id,
                error_class=type(exc).__name__,
                metadata={"export": "failed"},
            ))

    @property
    def events(self) -> list[TraceEvent]:
        return self._local.events


def build_observer(environ: dict[str, str] | None = None) -> LocalTraceStore | LangfuseTraceStore:
    """Use Langfuse only when both keys are set. Otherwise stay local."""
    env = os.environ if environ is None else environ
    public_key = env.get("LANGFUSE_PUBLIC_KEY", "").strip()
    secret_key = env.get("LANGFUSE_SECRET_KEY", "").strip()
    host = env.get("LANGFUSE_HOST", "").strip()
    if not public_key or not secret_key:
        return LocalTraceStore()
    try:
        return LangfuseTraceStore(
            public_key=public_key,
            secret_key=secret_key,
            host=host,
        )
    except Exception:
        logger.warning("Langfuse client could not be created; using local traces")
        return LocalTraceStore()


class Stopwatch:
    def __init__(self) -> None:
        self._started = time.perf_counter()

    def elapsed_ms(self) -> float:
        return round((time.perf_counter() - self._started) * 1000, 2)


def _observation_type(kind: str) -> str:
    if kind == "model":
        return "generation"
    if kind == "tool":
        return "tool"
    return "span"


def _event_dict(event: TraceEvent) -> dict[str, Any]:
    return redact({
        "kind": event.kind,
        "name": event.name,
        "execution_id": event.execution_id,
        "latency_ms": event.latency_ms,
        "error_class": event.error_class,
        "usage": event.usage,
        "metadata": event.metadata,
    })
