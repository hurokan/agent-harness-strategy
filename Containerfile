# Container image for the Day 1 agent harness (stdlib only, no pip installs needed).
FROM docker.io/library/python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Run as a non-root user.
RUN useradd --create-home --uid 1000 app
COPY --chown=app:app pyproject.toml README.md ./
COPY --chown=app:app src ./src
COPY --chown=app:app tests ./tests
USER app

# Default: run the demo. Override the command to run the tests:
#   podman run --rm agent-harness-day1 python -m unittest discover -s tests -v
CMD ["python", "-m", "src.demo"]
