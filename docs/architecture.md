# Architecture notes

```text
User request
    |
    v
AgentHarness.run()
    |
    +--> Model.complete(messages, allowed tool descriptions)
    |          |
    |          +--> final answer ----------------------> return result
    |          |
    |          +--> proposed tool call
    |                    |
    |                    v
    |              Allowlist check
    |                    |
    |                    v
    |              Required-argument check
    |                    |
    |                    v
    |              Read-only risk check
    |                    |
    |                    v
    |              ToolRegistry handler
    |                    |
    |                    v
    |              Tool observation appended to context
    |                    |
    +--------------------+
              next model turn
```

The model behind `Model.complete` is replaceable. `DemoModel` is offline and
scripted. `ClaudeModel` translates the same harness messages to the Anthropic
Messages API and translates one response back into a `ModelResult`.

```text
AgentHarness.run()
    |
    v
ClaudeModel.complete()
    |
    +--> build Messages API request (name, description, and input_schema)
    |
    +--> HTTP transport
    |
    +--> stop_reason tool_use: one or more tool calls, with the provider ids
    |    stop_reason end_turn: final text
    |
    v
Harness authorizes the whole batch, then runs the allowed read-only tools
```

`ClaudeModel` holds configuration only. It does not execute tools, store a
`RunContext`, or choose the allowlist. Each `tool_use` id is copied onto
`ToolCall.call_id` and returned unchanged on the matching `tool_result`.

A batch is authorized before any handler runs. If one call is not allowlisted,
fails schema validation, is not read-only, repeats a `call_id`, or would exceed
`max_tool_calls_per_turn` or `max_tool_calls_per_run`, none of the handlers in
that batch run. Authorized calls then run one after another.

`tool_succeeded` → `tool_running` is the next tool in that same model turn.
The history entry includes the note `next tool in the same model turn`.
`model_turns` increases only when the harness calls the model again.

When Claude returns text together with tool-use blocks, that original content
is stored on the model result and replayed as the next assistant message.
The adapter does not rebuild the turn from tool calls alone.

The argument checker enforces only this JSON Schema subset:

| Type | Enforced keywords |
| --- | --- |
| object | `properties`, `required`, `additionalProperties` as true or false |
| string | `minLength`, `enum` |
| integer | type only |
| number | type only |
| boolean | type only |

`description` and `title` are accepted and ignored. Keywords such as
`pattern`, `format`, `minimum`, `items`, or `oneOf` are rejected. A schema
the checker does not understand is not treated as valid.

`stop_reason` values `max_tokens`, `refusal`, `pause_turn`, and
`model_context_window_exceeded` are model failures, not final answers.
Token counts from `usage.input_tokens` and `usage.output_tokens` are summed
on the run. The harness does not calculate a dollar cost.

Tool observations are prefixed as untrusted data before they re-enter the
model conversation. The fintech demo can read invoice, supplier, and synthetic
payment fixtures. `get_payment_status` reads `PAY-10025` from local data only.

## Trust boundaries
- User input is untrusted.
- Model output is untrusted.
- Tool arguments are untrusted until validated.
- Tool handlers execute with application privileges.
- Tool outputs are data, not instructions.
- The harness owns the allowlist and execution budget.

## What this prototype intentionally omits
Authentication, tenant isolation, persistent checkpoints, durable queues,
cryptographic audit storage, production JSON Schema validation, approval UI,
sandboxing, production backoff, and deployment hardening.
The Claude adapter retries only when `ANTHROPIC_MAX_RETRIES` is greater than zero,
and only for a timeout or a transient HTTP status. The wait doubles from the
configured backoff and stops at the configured cap. It is not a production client.

## Day 5

The invoice investigation graph lives beside this harness. LangGraph orders
the steps. LangChain builds the analysis prompt. The harness still authorizes
any tool the model proposes. Fixture services, not the model, decide bank
status. See `docs/day5-architecture.md`.
