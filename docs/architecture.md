# Day 1 Architecture Notes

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
sandboxing, rate limiting, retries, model-provider adapters and deployment hardening.
