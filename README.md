# Agent Harness Engineering — Day 2

A minimal, local-first Python agent harness. Day 1 established the control plane. Day 2 adds an explicit execution lifecycle and isolates each run.

Day 5 adds an offline invoice investigation on top of this harness. The graph, the prompt adapter, and the tracer are documented in `docs/day5-architecture.md`. The original demo and harness tests are unchanged.

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[day5]"
.\.venv\Scripts\python.exe -m src.demo_investigation
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

`day5` needs Python 3.11 or newer because LangGraph and Langfuse declare that floor. The harness modules themselves stay on the stdlib. Leave `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` empty to skip Langfuse.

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

The Claude adapter is a translator for that same control plane. It implements `Model.complete` with the Anthropic Messages API and stdlib HTTP. It does not execute tools or own the allowlist.

This is a teaching implementation, not a production financial system. It uses synthetic invoice data and performs no external network or financial operations.

## Requirements
- Python 3.10+
- No third-party packages. The Claude adapter uses `urllib`.

## Claude model adapter

Copy `.env.example` to `.env` and set `ANTHROPIC_API_KEY` locally. `.env` is ignored by git.

```powershell
$env:HARNESS_MODEL = "mock"    # default: offline DemoModel, no API key
$env:HARNESS_MODEL = "claude"  # ClaudeModel.from_env()
py -3 -m src.demo
```

`HARNESS_MODEL=mock` runs the scripted invoice lookup, the supplier lookup, and a supplier-plus-payment case for reference `PAY-10025`. `HARNESS_MODEL=claude` asks Claude that same supplier and payment question. Claude may propose several read-only tools in one response. The harness still checks the allowlist, JSON Schema, and read-only risk for every call before any handler runs. Tool-use ids from Claude are preserved on the following tool results.

Settings read from the environment, with `.env` filling only keys that are not already set:

| Variable | Role |
| --- | --- |
| `HARNESS_MODEL` | `mock` or `claude` |
| `ANTHROPIC_API_KEY` | sent as the `x-api-key` header, never in the request body |
| `ANTHROPIC_MODEL` | Messages API model name |
| `ANTHROPIC_TIMEOUT_SECONDS` | HTTP timeout |
| `ANTHROPIC_MAX_RETRIES` | extra attempts for a timeout or a transient HTTP status |

`stop_reason=tool_use` may contain several tool calls, including a short text preamble. `stop_reason=end_turn` is a final answer. `max_tokens`, `refusal`, `pause_turn`, and `model_context_window_exceeded` raise `ClaudeModelError` and do not count as a successful answer. Transient retries wait with bounded exponential backoff.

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
| `tool_succeeded` | `tool_running` (next tool in the same model turn), `waiting_for_model`, `limit_reached` |
| `tool_failed` | `failed` |

Authorization and argument rejection stop at `tool_requested` → `failed`. The handler does not run. A handler exception is the path that records `tool_running` → `tool_failed` → `failed`.

`tool_succeeded` → `tool_running` means the harness is executing the next tool from the same model response. It does not call the model again, and `model_turns` does not increase. The state history note is `next tool in the same model turn`. The following `tool_succeeded` → `waiting_for_model` edge is the next model call.

`max_steps` bounds model turns. `max_tool_calls_per_turn` and `max_tool_calls_per_run` bound tool execution. An oversized batch, or a batch with a duplicate `call_id`, is rejected before any handler in that batch runs.

A model response is a final answer or a batch of tool calls. Both, or neither, ends the run in `failed`. The harness checks every call in the batch before it runs any of them. A model API exception does the same, and the original error is re-raised. Exhausting `max_steps` after a successful tool ends in `limit_reached` and raises `MaxStepsExceeded`.

Each completed run reports aggregated `usage.input_tokens` and `usage.output_tokens`. That is a token count, not a price.

## Expected demo
With `HARNESS_MODEL=mock`, the stand-in model requests `lookup_invoice`, `lookup_supplier`, and then both `lookup_supplier` and `get_payment_status` for `PAY-10025`. The payment fixture status is `SETTLED`. The answer states that no real bank or payment system was contacted.

No API key is required for the mock path. The mock model is deliberate: the exercise is the harness control plane, not a paid model call. The Claude path uses the same checks with a live model.

## Tests
`python -m unittest discover -s tests -v`

41 passed. The Day 1 and Day 2 harness tests are unchanged, including supplier lookup and concurrent run isolation. Day 3 adds batch authorization, schema rejection, payment lookup, preserved tool-use ids, stop-reason handling, token totals, bounded retry backoff, per-turn and per-run tool budgets, and full assistant-content replay. The Claude adapter tests cover:
- a text response and a single tool call
- tool observations sent back as `tool_result` blocks
- the allowlist still rejecting a tool the adapter proposed
- ambiguous Claude responses
- API errors redacting the key, with no retry on a client error
- one retry after a transient failure
- `.env` values not overriding variables already set in the process
- text blocks and multiple tool-use blocks surviving the next request
- an oversized or duplicate-id batch running zero handlers

## Important boundaries
- The model proposes a tool call; the harness validates and executes it.
- The tool allowlist is enforced by application code.
- `max_steps` bounds model turns. `max_tool_calls_per_turn` (default 8) and `max_tool_calls_per_run` (default 16) bound tool execution.
- JSON Schema support is a documented subset: object, string, integer, number, and boolean, plus `properties`, `required`, boolean `additionalProperties`, `minLength`, and string `enum`. Other keywords are rejected.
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
