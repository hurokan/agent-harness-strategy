# Agent Harness Engineering — Day 1

A minimal, local-first Python agent harness demonstrating:
- an explicit model interface
- a bounded execution loop
- a tool registry
- an allowlist / policy boundary
- structured tool arguments and results
- a small execution trace
- deterministic tests using a mock model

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
From this folder (`agent-harness-day1`), with the Podman machine running:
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

## Expected demo
The mock model requests `lookup_invoice` and `lookup_supplier`. For each request, the harness checks that the tool is allowed,
executes the read-only tool, returns its result to the model, and receives a final answer.

No API key is required. The mock model is deliberate: Day 1 is about understanding
the harness control plane, not paying for model calls.

## Important boundaries
- The model proposes a tool call; the harness validates and executes it.
- The tool allowlist is enforced by application code.
- `max_steps` bounds the execution loop.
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
