import json
import logging
import os
import unittest
from unittest import mock

from src.observability.langfuse_client import (
    LocalTraceStore,
    TraceEvent,
    build_observer,
)
from src.services.redaction import redact
from src.workflows.invoice_investigation import InvestigationRunner


SECRET_ACCOUNT = "123456789012"
SECRET_KEY = "sk-ant-secretvalue"
FIXTURE_PASSWORD = "fixture-password"


class LangfuseTests(unittest.TestCase):
    def test_missing_credentials_use_the_local_observer(self):
        with mock.patch("langfuse.Langfuse", side_effect=AssertionError("network")):
            observer = build_observer({})
            runner = InvestigationRunner(observer=observer)
            result = runner.start("INV-2026-1045", idempotency_key="local-trace")

        self.assertIsInstance(observer, LocalTraceStore)
        self.assertEqual(observer.backend, "local")
        self.assertEqual(result["status"], "completed")
        workflow = [event for event in observer.events if event.name == "invoice_investigation"]
        self.assertTrue(workflow)
        self.assertEqual(workflow[-1].execution_id, result["execution_id"])
        self.assertIsNotNone(workflow[-1].latency_ms)
        self.assertEqual(
            workflow[-1].usage,
            {"input_tokens": 11, "output_tokens": 5},
        )
        model_events = [event for event in observer.events if event.kind == "model"]
        tool_events = [event for event in observer.events if event.kind == "tool"]
        self.assertTrue(model_events)
        self.assertGreaterEqual(len(tool_events), 4)

    def test_configured_export_receives_redacted_metadata(self):
        observations = []

        class FakeObservation:
            def update(self, **kwargs):
                observations.append(("update", kwargs))

            def end(self):
                observations.append(("end", {}))

        class FakeClient:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

            def start_observation(self, **kwargs):
                observations.append(("start", kwargs))
                return FakeObservation()

        with mock.patch("langfuse.Langfuse", FakeClient):
            observer = build_observer({
                "LANGFUSE_PUBLIC_KEY": "pk-lf-test",
                "LANGFUSE_SECRET_KEY": "sk-lf-test",
                "LANGFUSE_HOST": "http://localhost:3000",
            })
            observer.record(TraceEvent(
                kind="tool",
                name="bank",
                execution_id="exec-1",
                latency_ms=1.5,
                usage={"input_tokens": 2, "output_tokens": 1},
                metadata={
                    "account_number": SECRET_ACCOUNT,
                    "password": FIXTURE_PASSWORD,
                    "reason": f"token {SECRET_KEY}",
                    "status": "REJECTED",
                },
            ))

        self.assertEqual(observer.backend, "langfuse")
        blob = json.dumps(observations)
        self.assertNotIn(SECRET_ACCOUNT, blob)
        self.assertNotIn(FIXTURE_PASSWORD, blob)
        self.assertNotIn(SECRET_KEY, blob)
        self.assertNotIn("sk-lf-test", blob)
        self.assertIn("REJECTED", blob)
        self.assertIn("[redacted]", blob)

    def test_export_errors_do_not_fail_the_investigation_trace(self):
        class FakeClient:
            def __init__(self, **kwargs):
                pass

            def start_observation(self, **kwargs):
                raise RuntimeError("export down")

        with mock.patch("langfuse.Langfuse", FakeClient):
            observer = build_observer({
                "LANGFUSE_PUBLIC_KEY": "pk-lf-test",
                "LANGFUSE_SECRET_KEY": "sk-lf-test",
            })
            observer.record(TraceEvent(
                kind="workflow",
                name="invoice_investigation",
                execution_id="exec-2",
            ))

        self.assertEqual(observer.events[0].name, "invoice_investigation")
        self.assertEqual(observer.events[1].name, "langfuse_export")
        self.assertEqual(observer.events[1].error_class, "RuntimeError")

    def test_logs_and_traces_exclude_sensitive_values(self):
        observer = LocalTraceStore()
        with self.assertLogs("agent_harness.investigation", level=logging.INFO) as captured:
            observer.record(TraceEvent(
                kind="tool",
                name="bank",
                execution_id="exec-3",
                metadata={
                    "account_number": SECRET_ACCOUNT,
                    "api_key": SECRET_KEY,
                    "password": FIXTURE_PASSWORD,
                    "bank_status": "REJECTED",
                },
            ))
        blob = "\n".join(captured.output)
        self.assertNotIn(SECRET_ACCOUNT, blob)
        self.assertNotIn(SECRET_KEY, blob)
        self.assertNotIn(FIXTURE_PASSWORD, blob)
        self.assertIn("REJECTED", blob)
        self.assertEqual(redact({"account_number": SECRET_ACCOUNT})["account_number"], "[redacted]")

    def test_from_env_without_keys_does_not_construct_langfuse(self):
        with mock.patch.dict(
            os.environ,
            {"LANGFUSE_PUBLIC_KEY": "", "LANGFUSE_SECRET_KEY": ""},
            clear=False,
        ):
            with mock.patch("langfuse.Langfuse", side_effect=AssertionError("network")):
                runner = InvestigationRunner.from_env()
        self.assertEqual(runner.deps.observer.backend, "local")
