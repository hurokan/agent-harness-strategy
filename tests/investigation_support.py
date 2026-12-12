"""Shared offline models for Day 5 investigation tests."""

from __future__ import annotations

import json

from src.agent_harness import ModelResult, ToolCall


class ClaimingModel:
    """Returns a fixed payment claim. The workflow must not trust it."""

    def __init__(self, payment_status: str = "CONFIRMED") -> None:
        self.payment_status = payment_status
        self.calls = 0

    def complete(self, messages, available_tools):
        self.calls += 1
        return ModelResult(
            final_text=json.dumps({
                "payment_status": self.payment_status,
                "summary": "Payment is confirmed by the model narrative.",
                "evidence_ids": ["bank"],
            }),
            usage={"input_tokens": 4, "output_tokens": 2},
        )


class FailingModel:
    def __init__(self, exc: Exception) -> None:
        self.exc = exc
        self.calls = 0

    def complete(self, messages, available_tools):
        self.calls += 1
        raise self.exc


class ToolRequestModel:
    def __init__(self) -> None:
        self.calls = 0

    def complete(self, messages, available_tools):
        self.calls += 1
        return ModelResult(tool_call=ToolCall("initiate_transfer", {}))
