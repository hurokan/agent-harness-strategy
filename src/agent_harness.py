from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class ModelResult:
    """Exactly one of tool_call or final_text should be populated."""
    tool_call: ToolCall | None = None
    final_text: str | None = None


class Model(Protocol):
    def complete(
        self,
        messages: list[dict[str, Any]],
        available_tools: list[dict[str, str]],
    ) -> ModelResult:
        ...


@dataclass
class Tool:
    name: str
    description: str
    handler: Callable[..., Any]
    required_arguments: set[str] = field(default_factory=set)
    risk: str = "read"


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"Tool already registered: {tool.name}")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool:
        try:
            return self._tools[name]
        except KeyError as exc:
            raise KeyError(f"Unknown tool: {name}") from exc

    def descriptions(self, allowed_names: set[str]) -> list[dict[str, str]]:
        return [
            {"name": tool.name, "description": tool.description}
            for name, tool in self._tools.items()
            if name in allowed_names
        ]


class HarnessError(Exception):
    pass


class MaxStepsExceeded(HarnessError):
    pass


class ToolNotAllowed(HarnessError):
    pass


class ToolArgumentsInvalid(HarnessError):
    pass


class AgentHarness:
    def __init__(
        self,
        model: Model,
        registry: ToolRegistry,
        allowed_tools: set[str],
        max_steps: int = 5,
    ) -> None:
        if max_steps < 1:
            raise ValueError("max_steps must be at least 1")
        self.model = model
        self.registry = registry
        self.allowed_tools = set(allowed_tools)
        self.max_steps = max_steps

    def run(self, user_request: str) -> dict[str, Any]:
        run_id = str(uuid.uuid4())
        messages: list[dict[str, Any]] = [
            {"role": "user", "content": user_request}
        ]
        trace: list[dict[str, Any]] = []
        started = time.time()

        for step in range(1, self.max_steps + 1):
            result = self.model.complete(
                messages,
                self.registry.descriptions(self.allowed_tools),
            )

            if result.final_text is not None:
                trace.append({
                    "step": step,
                    "event": "completed",
                })
                return {
                    "run_id": run_id,
                    "status": "completed",
                    "final_text": result.final_text,
                    "steps": step,
                    "duration_ms": round((time.time() - started) * 1000, 2),
                    "trace": trace,
                }

            if result.tool_call is None:
                raise HarnessError(
                    "Model returned neither a tool call nor a final answer"
                )

            call = result.tool_call
            trace.append({
                "step": step,
                "event": "tool_requested",
                "tool": call.name,
            })

            # Authorization is enforced by the application, not by model text.
            if call.name not in self.allowed_tools:
                raise ToolNotAllowed(f"Tool is not allowlisted: {call.name}")

            tool = self.registry.get(call.name)

            if not isinstance(call.arguments, dict):
                raise ToolArgumentsInvalid("Tool arguments must be an object")

            missing = tool.required_arguments - set(call.arguments)
            if missing:
                raise ToolArgumentsInvalid(
                    f"Missing required arguments for {call.name}: "
                    f"{sorted(missing)}"
                )

            # Day 1 deliberately permits only read-only tools.
            if tool.risk != "read":
                raise ToolNotAllowed(
                    f"Day 1 harness blocks non-read tool: {call.name}"
                )

            observation = tool.handler(**call.arguments)

            trace.append({
                "step": step,
                "event": "tool_completed",
                "tool": call.name,
            })

            messages.append({
                "role": "assistant",
                "tool_call": {
                    "name": call.name,
                    "arguments": call.arguments,
                },
            })
            messages.append({
                "role": "tool",
                "name": call.name,
                "content": json.dumps(observation, default=str),
            })

        raise MaxStepsExceeded(
            f"Agent exceeded its maximum of {self.max_steps} steps"
        )
