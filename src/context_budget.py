"""Token-budget gate in front of a harness Model. The harness itself is unchanged."""

from __future__ import annotations

import json
from typing import Any

from src.agent_harness import Model


class ContextBudgetExceeded(Exception):
    """The estimated prompt is larger than the configured budget."""

    def __init__(self, estimated_tokens: int, max_tokens: int) -> None:
        super().__init__(
            f"Context budget exceeded: estimated {estimated_tokens} tokens, "
            f"budget {max_tokens}"
        )
        self.estimated_tokens = estimated_tokens
        self.max_tokens = max_tokens


def estimate_tokens(messages: list[dict[str, Any]], available_tools: list[dict[str, Any]]) -> int:
    """Deterministic stand-in for a tokenizer. Four characters count as one token."""
    payload = json.dumps(
        {"messages": messages, "tools": available_tools},
        default=str,
        sort_keys=True,
    )
    return max(1, (len(payload) + 3) // 4)


class BudgetedModel:
    """Refuse model.complete when the estimated prompt exceeds max_tokens.

    max_tokens None disables the gate. The inner model is not called after a refusal.
    """

    def __init__(self, inner: Model, max_tokens: int | None) -> None:
        if max_tokens is not None and max_tokens < 1:
            raise ValueError("max_tokens must be at least 1")
        self.inner = inner
        self.max_tokens = max_tokens
        self.calls = 0

    def complete(
        self,
        messages: list[dict[str, Any]],
        available_tools: list[dict[str, Any]],
    ):
        estimated = estimate_tokens(messages, available_tools)
        if self.max_tokens is not None and estimated > self.max_tokens:
            raise ContextBudgetExceeded(estimated, self.max_tokens)
        self.calls += 1
        return self.inner.complete(messages, available_tools)
