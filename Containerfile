# Container image for the agent harness and the Day 5 investigation workflow.
FROM docker.io/library/python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

RUN useradd --create-home --uid 1000 app \
    && pip install --no-cache-dir \
        "langchain-core>=1.4.7,<2" \
        "langgraph>=1.3.3,<1.4" \
        "langfuse>=5.3,<6"

COPY --chown=app:app pyproject.toml README.md ./
COPY --chown=app:app src ./src
COPY --chown=app:app tests ./tests
COPY --chown=app:app docs ./docs
USER app

# Default: run the demo. Override the command to run the tests:
#   podman run --rm agent-harness-day1 python -m unittest discover -s tests -v
CMD ["python", "-m", "src.demo"]
