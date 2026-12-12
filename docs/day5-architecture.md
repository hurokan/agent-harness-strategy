# Day 5 architecture — invoice investigation

Day 5 adds one workflow. LangChain prepares the analysis request, LangGraph orders the investigation steps, and Langfuse (or a local stand-in) records the run. The custom harness still authorizes every tool the model proposes.

`src/agent_harness.py` and `src/claude_model.py` are unchanged.

## Execution flow

```text
InvestigationRunner.start
        |
        v
LangGraph (InMemorySaver, thread id = tenant + idempotency key)
        |
        +--> validate_invoice -------- invalid --------------+
        +--> fetch_financing -------- missing financing -----+
        +--> fetch_repayment -------- missing repayment -----+
        +--> fetch_bank_status                                |
        |         |                                           |
        |         +--> PENDING --> human_review (interrupt)   |
        |         |         resume continues                  |
        |         v                                           |
        +--> analyze_evidence                                 |
        |         |                                           |
        |         ChatPromptTemplate                          |
        |         BudgetedModel                               |
        |         AgentHarness (allowlist, read-only, limits) |
        |         EvidenceAnalysis JSON parse                 |
        |         |                                           |
        +--> validate_conclusion                              |
        |         bank fixture decides CONFIRMED or not       |
        |         model claim is compared, not trusted        |
        +--> generate_report <--------------------------------+
        |
        v
END
```

`INV-2026-1045` is the unpaid case: financing was disbursed, the repayment was returned, and the synthetic bank status is `REJECTED`. The report says payment is not confirmed.

`INV-2026-1099` is the only fixture whose bank status is `CONFIRMED`. The report may say payment is confirmed only for that bank status.

`INV-2026-2003` stops on `PENDING` until `resume` supplies a review note. A reviewer cannot flip the payment to confirmed.

## Who owns what

| Concern | Owner |
| --- | --- |
| Run lifecycle, tool allowlist, JSON Schema subset, read-only rule, model-turn and tool-call limits | `AgentHarness` |
| Claude HTTP translation | `ClaudeModel` |
| Prompt template, structured analysis parse, chat-model adapter, shared read schema | LangChain modules under `src/integrations` |
| Step order, conditional routes, interrupt, checkpoint, duplicate thread id | LangGraph `InvestigationRunner` |
| Invoice, financing, repayment, and bank facts | Fixture ledgers |
| Whether payment is confirmed | `validate_conclusion` and `generate_report` |
| Context-size refusal | `BudgetedModel` in front of the model |
| Traces, latency, token totals, redaction | `src/observability` |

LangGraph does not call a bank and does not execute `initiate_transfer`. That tool is registered so a model can propose it, and the harness rejects it because it is not allowlisted and it is not a read.

Fetches are direct ledger reads. They are not chosen by the model. A model tool call during analysis still has to pass the harness.

## Checkpoint and side effects

The checkpointer is `InMemorySaver`. It lives in the runner process. A second `start` with the same tenant and idempotency key returns the stored result and does not read the fixtures again.

A checkpoint is not proof that a read never happened. The pending-bank test records the bank read before the interrupt, then resume leaves that call count at one. The human-review node has no ledger call before `interrupt()`, because LangGraph runs the interrupted node from the top when the run resumes.

Reads retry only `TransientServiceError`, at most twice. Timeouts and model errors are not retried by the graph. `ClaudeModel` still applies its own HTTP retry when that adapter is used. The Day 5 tests use an offline model, so they do not call Anthropic.

## Tracing

`InvestigationRunner` records to a local trace store. `InvestigationRunner.from_env` loads `.env` without overriding variables already set in the process, then uses Langfuse only when both `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` are non-empty. Export failures are stored locally and do not change the financial report.

Account numbers, passwords, API keys, and `sk-ant-` / `sk-lf-` / `pk-lf-` tokens are redacted before a trace or log line is written. Ledger reads redact those fields before they enter workflow state.

## Local run

From the repository root, with the Day 5 virtual environment:

```powershell
.\.venv\Scripts\python.exe -m src.demo_investigation
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The original demo is unchanged:

```powershell
.\.venv\Scripts\python.exe -m src.demo
```

Day 1–3 tests do not import LangChain, LangGraph, or Langfuse. The Day 5 tests do. Python 3.11 or newer is required for those libraries. This repository's core package still declares Python 3.10 or newer because the harness itself is stdlib-only.

## Environment

| Variable | Role |
| --- | --- |
| `LANGFUSE_PUBLIC_KEY` | Optional. Both this and the secret are required before any Langfuse client is created. |
| `LANGFUSE_SECRET_KEY` | Optional. Never written into traces. |
| `LANGFUSE_HOST` | Optional Langfuse base URL. |

No variable is required for the offline investigation.

## Known limitations

- Checkpoints disappear when the process exits. There is no SQLite or shared database.
- The idempotency lock is in-process. Two processes can investigate the same key.
- The token budget is a character estimate (`len / 4`), not a model tokenizer, and it is not inside `AgentHarness.run`.
- Tenant separation is a fixture key. There is no authentication.
- The confirmed-payment sentence is allowed only when the synthetic bank status is `CONFIRMED`. That is a fixture rule, not a live payment guarantee.
- Langfuse is covered with a fake client. This workspace did not send traces to a Langfuse server.
- The container image installs the Day 5 libraries at build time. A live image build was not run in this session.
- Passing unit tests does not make this a production payment system.
