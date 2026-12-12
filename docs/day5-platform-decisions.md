# Day 5 platform decisions

## Build, buy, and reuse

| Piece | Decision | Why |
| --- | --- | --- |
| Agent harness, allowlist, lifecycle, Claude HTTP adapter | Reuse | Already tested. Day 5 does not fork a second tool runner. |
| Invoice, financing, repayment, and bank reads | Build | Local fixtures. No bank, lender, or payment API. |
| Workflow graph, interrupt, in-memory checkpoint | Buy (library) | LangGraph 1.3.3 already implements conditional edges, `interrupt`, and `InMemorySaver`. |
| Prompt template, structured parse, chat-model adapter | Buy (library) | `langchain-core` 1.9.4 supplies those primitives without the full `langchain` meta-package. |
| Traces | Buy, with a local fallback | Langfuse SDK 5.3.0 is the current OpenTelemetry client. Missing keys stay on an in-process recorder. |
| Tokenizer, auth, durable queue, real core banking | Not built | Out of scope for a local assessment increment. |

## Dependencies

Installed and verified on Python 3.15.2 in `.venv`. A dry-run also resolved Windows wheels for `ormsgpack` 1.13.1, so the older note that LangGraph could not be built on Python 3.15 did not apply to these wheels.

| Package | Pin | Reason |
| --- | --- | --- |
| `langgraph` | `>=1.3.3,<1.4` | Graph runtime, `interrupt`, and `InMemorySaver`. Requires Python `>=3.11`. |
| `langchain-core` | `>=1.4.7,<2` | Required by that LangGraph release. Provides `ChatPromptTemplate` and `BaseChatModel`. |
| `langfuse` | `>=5.3,<6` | Current SDK. `start_observation` records spans, generations, and tool observations. Requires Python `>=3.11`. |

These three pull in Pydantic, OpenTelemetry, `langgraph-checkpoint`, and their own HTTP clients. The harness still uses `urllib` for Claude. Day 5 tests do not need those HTTP clients to succeed.

`langgraph-checkpoint-sqlite` was not added. The approved checkpoint is in-memory, which is enough to demonstrate pause and resume in one process and does not add a database.

The core project stays free of required third-party packages. Day 5 libraries are the optional extra `day5` in `pyproject.toml`.

## What was not changed

- `AgentHarness.run` behavior, limits, and state machine
- `ClaudeModel` request translation and retry policy
- Existing Day 1–3 tests
- Synthetic invoice, supplier, and payment tools in `src/demo.py`

## Verification

Command:

```text
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Result: 73 tests, all passed (41 existing, 32 Day 5). No paid API calls.
