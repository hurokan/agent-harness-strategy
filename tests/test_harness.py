import unittest

from src.agent_harness import (
    AgentHarness,
    MaxStepsExceeded,
    ModelResult,
    Tool,
    ToolArgumentsInvalid,
    ToolCall,
    ToolNotAllowed,
    ToolRegistry,
)


class SequenceModel:
    def __init__(self, results):
        self.results = list(results)

    def complete(self, messages, available_tools):
        if not self.results:
            return ModelResult(final_text="done")
        return self.results.pop(0)


def build_registry():
    registry = ToolRegistry()
    registry.register(
        Tool(
            name="read_record",
            description="Read a synthetic record.",
            handler=lambda record_id: {"record_id": record_id, "status": "OK"},
            required_arguments={"record_id"},
            risk="read",
        )
    )
    registry.register(
        Tool(
            name="write_record",
            description="Write a record (blocked on Day 1).",
            handler=lambda record_id: {"written": record_id},
            required_arguments={"record_id"},
            risk="write",
        )
    )
    return registry


class HarnessTests(unittest.TestCase):
    def test_read_tool_then_final_answer(self):
        model = SequenceModel([
            ModelResult(tool_call=ToolCall("read_record", {"record_id": "R-1"})),
            ModelResult(final_text="Record checked."),
        ])
        harness = AgentHarness(model, build_registry(), {"read_record"}, max_steps=3)
        result = harness.run("Check record R-1")
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["final_text"], "Record checked.")
        self.assertEqual(result["steps"], 2)

    def test_disallowed_tool_is_rejected(self):
        model = SequenceModel([
            ModelResult(tool_call=ToolCall("write_record", {"record_id": "R-1"}))
        ])
        harness = AgentHarness(model, build_registry(), {"read_record"}, max_steps=3)
        with self.assertRaises(ToolNotAllowed):
            harness.run("Write record R-1")

    def test_missing_required_argument_is_rejected(self):
        model = SequenceModel([
            ModelResult(tool_call=ToolCall("read_record", {}))
        ])
        harness = AgentHarness(model, build_registry(), {"read_record"}, max_steps=3)
        with self.assertRaises(ToolArgumentsInvalid):
            harness.run("Read a record")

    def test_non_read_tool_is_blocked_even_if_allowlisted(self):
        model = SequenceModel([
            ModelResult(tool_call=ToolCall("write_record", {"record_id": "R-1"}))
        ])
        harness = AgentHarness(model, build_registry(), {"write_record"}, max_steps=3)
        with self.assertRaises(ToolNotAllowed):
            harness.run("Write record R-1")

    def test_max_steps_is_enforced(self):
        repeated_calls = [
            ModelResult(tool_call=ToolCall("read_record", {"record_id": "R-1"}))
            for _ in range(2)
        ]
        model = SequenceModel(repeated_calls)
        harness = AgentHarness(model, build_registry(), {"read_record"}, max_steps=2)
        with self.assertRaises(MaxStepsExceeded):
            harness.run("Keep reading")

    def test_tool_registry_rejects_duplicate_names(self):
        registry = build_registry()
        with self.assertRaises(ValueError):
            registry.register(
                Tool("read_record", "duplicate", lambda: None)
            )

    def test_lookup_supplier_succeeds_when_registered_and_allowed(self):
        from src.demo import ALLOWED_TOOLS, build_registry

        class CaptureModel:
            def __init__(self):
                self.turn = 0
                self.observation = None

            def complete(self, messages, available_tools):
                self.turn += 1
                if self.turn == 1:
                    return ModelResult(
                        tool_call=ToolCall(
                            "lookup_supplier",
                            {"supplier_id": "SUP-2026-0042"},
                        )
                    )
                self.observation = next(
                    message["content"]
                    for message in reversed(messages)
                    if message["role"] == "tool"
                )
                return ModelResult(final_text="Supplier found.")

        model = CaptureModel()
        harness = AgentHarness(model, build_registry(), ALLOWED_TOOLS, max_steps=3)
        result = harness.run("Look up supplier SUP-2026-0042")

        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["final_text"], "Supplier found.")
        self.assertIn("Synthetic Mills Co.", model.observation)
        self.assertIn("ACTIVE", model.observation)
        self.assertEqual(
            [event["event"] for event in result["trace"]],
            ["tool_requested", "tool_completed", "completed"],
        )

    def test_unregistered_or_unauthorized_tool_cannot_execute(self):
        executed = {"count": 0}

        def spy(**kwargs):
            executed["count"] += 1
            return {"executed": True}

        registry = ToolRegistry()
        registry.register(
            Tool(
                name="forbidden_tool",
                description="Must not run when it is not allowlisted.",
                handler=spy,
                risk="read",
            )
        )

        unauthorized = AgentHarness(
            SequenceModel([
                ModelResult(tool_call=ToolCall("forbidden_tool", {}))
            ]),
            registry,
            allowed_tools=set(),
            max_steps=3,
        )
        with self.assertRaises(ToolNotAllowed):
            unauthorized.run("Run a tool that is not allowlisted")
        self.assertEqual(executed["count"], 0)

        unregistered = AgentHarness(
            SequenceModel([
                ModelResult(tool_call=ToolCall("missing_tool", {}))
            ]),
            registry,
            allowed_tools={"missing_tool"},
            max_steps=3,
        )
        with self.assertRaises(KeyError):
            unregistered.run("Run a tool that was never registered")
        self.assertEqual(executed["count"], 0)


if __name__ == "__main__":
    unittest.main()
