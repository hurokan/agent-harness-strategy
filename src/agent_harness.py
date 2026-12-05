from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Protocol


class RunState(str, Enum):
    CREATED = "created"
    RUNNING = "running"
    WAITING_FOR_MODEL = "waiting_for_model"
    TOOL_REQUESTED = "tool_requested"
    TOOL_RUNNING = "tool_running"
    TOOL_SUCCEEDED = "tool_succeeded"
    TOOL_FAILED = "tool_failed"
    COMPLETED = "completed"
    FAILED = "failed"
    LIMIT_REACHED = "limit_reached"


TERMINAL_STATES = frozenset({
    RunState.COMPLETED,
    RunState.FAILED,
    RunState.LIMIT_REACHED,
})

# Legal edges only. run() never skips authorization by jumping ahead.
ALLOWED_TRANSITIONS: dict[RunState, frozenset[RunState]] = {
    RunState.CREATED: frozenset({RunState.RUNNING}),
    RunState.RUNNING: frozenset({
        RunState.WAITING_FOR_MODEL,
        RunState.FAILED,
    }),
    RunState.WAITING_FOR_MODEL: frozenset({
        RunState.TOOL_REQUESTED,
        RunState.COMPLETED,
        RunState.FAILED,
    }),
    RunState.TOOL_REQUESTED: frozenset({
        RunState.TOOL_RUNNING,
        RunState.FAILED,
    }),
    RunState.TOOL_RUNNING: frozenset({
        RunState.TOOL_SUCCEEDED,
        RunState.TOOL_FAILED,
    }),
    RunState.TOOL_SUCCEEDED: frozenset({
        RunState.WAITING_FOR_MODEL,
        RunState.LIMIT_REACHED,
    }),
    RunState.TOOL_FAILED: frozenset({RunState.FAILED}),
    RunState.COMPLETED: frozenset(),
    RunState.FAILED: frozenset(),
    RunState.LIMIT_REACHED: frozenset(),
}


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


class InvalidTransition(HarnessError):
    pass


@dataclass
class RunContext:
    """Execution lifecycle for a single harness run, separate from the harness."""

    run_id: str
    state: RunState = RunState.CREATED
    state_history: list[dict[str, str]] = field(default_factory=list)
    model_turns: int = 0
    tool_calls: int = 0

    def transition(self, next_state: RunState) -> None:
        """Move to next_state when the edge is legal, and record it.

        1. Check the current state.
        2. Validate the requested next state.
        3. Reject invalid transitions.
        4. Update the current state.
        5. Record the transition in state_history.
        """
        current = self.state

        if not isinstance(next_state, RunState):
            raise InvalidTransition(
                f"Invalid transition target from {current.value}: {next_state!r}"
            )

        if current in TERMINAL_STATES:
            raise InvalidTransition(
                f"Terminal state {current.value} cannot transition to "
                f"{next_state.value}"
            )

        if next_state not in ALLOWED_TRANSITIONS[current]:
            raise InvalidTransition(
                f"Invalid transition: {current.value} -> {next_state.value}"
            )

        self.state = next_state
        self.state_history.append({
            "from": current.value,
            "to": next_state.value,
        })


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
        ctx = RunContext(run_id=str(uuid.uuid4()))
        ctx.transition(RunState.RUNNING)

        messages: list[dict[str, Any]] = [
            {"role": "user", "content": user_request}
        ]
        trace: list[dict[str, Any]] = []
        started = time.time()

        for step in range(1, self.max_steps + 1):
            ctx.transition(RunState.WAITING_FOR_MODEL)
            ctx.model_turns += 1
            try:
                result = self.model.complete(
                    messages,
                    self.registry.descriptions(self.allowed_tools),
                )
                has_final = result.final_text is not None
                has_tool = result.tool_call is not None
            except Exception as exc:
                self._mark_failed(ctx, exc)
                raise

            if has_final and has_tool:
                raise self._mark_failed(
                    ctx,
                    HarnessError(
                        "Model returned both a tool call and a final answer"
                    ),
                )

            if has_final:
                trace.append({
                    "step": step,
                    "event": "completed",
                })
                ctx.transition(RunState.COMPLETED)
                return self._result(
                    ctx,
                    final_text=result.final_text,
                    steps=step,
                    started=started,
                    trace=trace,
                )

            if not has_tool:
                raise self._mark_failed(
                    ctx,
                    HarnessError(
                        "Model returned neither a tool call nor a final answer"
                    ),
                )

            call = result.tool_call
            assert call is not None
            ctx.transition(RunState.TOOL_REQUESTED)
            trace.append({
                "step": step,
                "event": "tool_requested",
                "tool": call.name,
            })

            try:
                tool = self._authorized_tool(call)
            except Exception as exc:
                # Policy rejected the request. The handler did not run.
                self._mark_failed(ctx, exc)
                raise

            ctx.transition(RunState.TOOL_RUNNING)
            ctx.tool_calls += 1
            try:
                observation = tool.handler(**call.arguments)
            except Exception as exc:
                ctx.transition(RunState.TOOL_FAILED)
                self._mark_failed(ctx, exc)
                raise

            ctx.transition(RunState.TOOL_SUCCEEDED)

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

        ctx.transition(RunState.LIMIT_REACHED)
        exceeded = MaxStepsExceeded(
            f"Agent exceeded its maximum of {self.max_steps} steps"
        )
        setattr(exceeded, "run_context", ctx)
        raise exceeded

    def _mark_failed(self, ctx: RunContext, exc: BaseException) -> BaseException:
        """Move this run to failed and attach its context to exc. Does not raise."""
        ctx.transition(RunState.FAILED)
        setattr(exc, "run_context", ctx)
        return exc

    def _authorized_tool(self, call: ToolCall) -> Tool:
        """Allowlist, schema, and read-only checks. The model cannot skip these."""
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

        return tool

    def _result(
        self,
        ctx: RunContext,
        *,
        final_text: str,
        steps: int,
        started: float,
        trace: list[dict[str, Any]],
    ) -> dict[str, Any]:
        return {
            "run_id": ctx.run_id,
            "status": "completed",
            "state": ctx.state.value,
            "final_text": final_text,
            "steps": steps,
            "model_turns": ctx.model_turns,
            "tool_calls": ctx.tool_calls,
            "duration_ms": round((time.time() - started) * 1000, 2),
            "trace": trace,
            "state_history": list(ctx.state_history),
        }
