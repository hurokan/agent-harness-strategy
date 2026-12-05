# Agent Harness Engineering — Day 2

A minimal, local-first Python agent harness. Day 1 established the control plane. Day 2 adds an explicit execution lifecycle and isolates each run.

Day 1 still provides:
- an explicit model interface
- a bounded execution loop
- a tool registry
- an allowlist / policy boundary
- structured tool arguments and results
- a small execution trace
- deterministic tests using a mock model

Day 2 adds:
- explicit run states and allowed state transitions
- a per-execution `RunContext`, so runs do not share mutable execution state
- tracking for model turns, tool calls, execution duration, and state history
- protection against invalid transitions and further transitions out of a terminal state
- handling for model API exceptions and tool execution exceptions
- rejection of ambiguous model responses (both a tool call and a final answer)
- enforcement of the model-turn limit
- lifecycle, authorization, failure, and concurrency tests
- preserved supplier lookup regression coverage

This is a teaching implementation, not a production financial system. It uses synthetic invoice data and performs no external network or financial operations.

## Requirements
- Python 3.10+
- No third-party packages

## Run on Windows (PowerShell)
```powershell
py -3 --version
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
py -3 -m src.demo
py -3 -m unittest discover -s tests -v
```

If PowerShell blocks activation, run:
```powershell
.\.venv\Scripts\python.exe -m src.demo
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Run with Podman
From this folder, with the Podman machine running:
```powershell
podman build -t agent-harness-day1 -f Containerfile .
podman run --rm agent-harness-day1
podman run --rm agent-harness-day1 python -m unittest discover -s tests -v
```

Or with compose:
```powershell
podman compose up --build demo
podman compose --profile test run --rm tests
podman compose down
```

## Execution lifecycle

Each call to `AgentHarness.run()` creates its own `RunContext`. The context holds `run_id`, the current state, `state_history`, `model_turns`, and `tool_calls`. It is not stored on the harness, so concurrent runs of the same instance do not overwrite each other. A failed run attaches that context to the exception it raises.

`transition()` accepts only a legal next state, updates the current state, and appends `{from, to}` to `state_history`. `completed`, `failed`, and `limit_reached` are terminal.

| From | To |
| --- | --- |
| `created` | `running` |
| `running` | `waiting_for_model`, `failed` |
| `waiting_for_model` | `tool_requested`, `completed`, `failed` |
| `tool_requested` | `tool_running`, `failed` |
| `tool_running` | `tool_succeeded`, `tool_failed` |
| `tool_succeeded` | `waiting_for_model`, `limit_reached` |
| `tool_failed` | `failed` |

Authorization and argument rejection stop at `tool_requested` → `failed`. The handler does not run. A handler exception is the path that records `tool_running` → `tool_failed` → `failed`.

A model response must contain exactly one of `tool_call` or `final_text`. Both, or neither, ends the run in `failed`. A model API exception does the same, and the original error is re-raised. Exhausting `max_steps` after a successful tool ends in `limit_reached` and raises `MaxStepsExceeded`.

## Expected demo
The mock model requests `lookup_invoice` and `lookup_supplier`. For each request, the harness checks that the tool is allowed, executes the read-only tool, returns its result to the model, and receives a final answer.

No API key is required. The mock model is deliberate: the exercise is the harness control plane, not a paid model call.

## Tests
`python -m unittest discover -s tests -v`

18 passed, including:
- one and two successful tool calls
- model-turn limit reached
- unauthorized tool request, distinct from a handler exception
- ambiguous model response and model API failure
- invalid transitions and terminal states
- concurrent runs on one harness
- Day 1 supplier lookup (`lookup_supplier` / `SUP-2026-0042`)

## Important boundaries
- The model proposes a tool call; the harness validates and executes it.
- The tool allowlist is enforced by application code.
- `max_steps` bounds model turns.
- Tool results are serialized and returned to the model as observations.
- The demo uses synthetic data only.
- This project does not implement authentication, tenant isolation, durable state,
  production-grade schema validation, or real financial integrations.

## Day 1 questions
1. Why is the model not allowed to execute Python or SQL directly?
2. Why does the harness own the tool allowlist?
3. What happens if the model keeps requesting tools?
4. Why must the invoice service remain authoritative?
5. What must change before a write-capable banking tool can be added?

## Day 2 questions
1. Why must each run own its `RunContext` instead of storing it on the harness?
2. Why is an unauthorized tool request not a `tool_failed` transition?
3. What makes a model response ambiguous, and why must the harness reject it before any tool runs?
4. Which states are terminal, and why can they not transition again?
