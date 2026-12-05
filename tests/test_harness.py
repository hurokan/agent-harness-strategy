import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

from src.agent_harness import (
    SUPPORTED_JSON_SCHEMA_KEYWORDS,
    AgentHarness,
    HarnessError,
    InvalidTransition,
    MaxStepsExceeded,
    ModelResult,
    RunContext,
    RunState,
    Tool,
    ToolArgumentsInvalid,
    ToolCall,
    ToolCallLimitExceeded,
    ToolNotAllowed,
    ToolRegistry,
    assert_supported_schema,
    validate_json_schema,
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


def _edges(history):
    return [(entry["from"], entry["to"]) for entry in history]


class RunLifecycleTests(unittest.TestCase):
    def test_one_successful_tool_call(self):
        model = SequenceModel([
            ModelResult(tool_call=ToolCall("read_record", {"record_id": "R-1"})),
            ModelResult(final_text="Record checked."),
        ])
        harness = AgentHarness(model, build_registry(), {"read_record"}, max_steps=3)
        result = harness.run("Check record R-1")

        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["state"], RunState.COMPLETED.value)
        self.assertEqual(result["tool_calls"], 1)
        self.assertEqual(result["model_turns"], 2)
        self.assertNotIn("run_context", vars(harness))
        self.assertEqual(
            _edges(result["state_history"]),
            [
                ("created", "running"),
                ("running", "waiting_for_model"),
                ("waiting_for_model", "tool_requested"),
                ("tool_requested", "tool_running"),
                ("tool_running", "tool_succeeded"),
                ("tool_succeeded", "waiting_for_model"),
                ("waiting_for_model", "completed"),
            ],
        )

    def test_two_successful_tool_calls(self):
        model = SequenceModel([
            ModelResult(tool_call=ToolCall("read_record", {"record_id": "R-1"})),
            ModelResult(tool_call=ToolCall("read_record", {"record_id": "R-2"})),
            ModelResult(final_text="Both records checked."),
        ])
        harness = AgentHarness(model, build_registry(), {"read_record"}, max_steps=4)
        result = harness.run("Check two records")

        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["final_text"], "Both records checked.")
        self.assertEqual(result["tool_calls"], 2)
        self.assertEqual(result["model_turns"], 3)
        self.assertEqual(result["steps"], 3)
        self.assertEqual(
            _edges(result["state_history"]).count(
                ("tool_running", "tool_succeeded")
            ),
            2,
        )
        self.assertEqual(_edges(result["state_history"])[-1], (
            "waiting_for_model",
            "completed",
        ))

    def test_model_turn_limit_reached(self):
        model = SequenceModel([
            ModelResult(tool_call=ToolCall("read_record", {"record_id": "R-1"}))
            for _ in range(2)
        ])
        harness = AgentHarness(model, build_registry(), {"read_record"}, max_steps=2)
        with self.assertRaises(MaxStepsExceeded) as caught:
            harness.run("Keep reading")

        ctx = caught.exception.run_context
        self.assertEqual(ctx.state, RunState.LIMIT_REACHED)
        self.assertEqual(ctx.model_turns, 2)
        self.assertEqual(ctx.tool_calls, 2)
        self.assertEqual(_edges(ctx.state_history)[-1], (
            "tool_succeeded",
            "limit_reached",
        ))

    def test_unauthorized_tool_request(self):
        executed = {"count": 0}

        def spy(**kwargs):
            executed["count"] += 1
            return {"executed": True}

        registry = ToolRegistry()
        registry.register(
            Tool(
                name="write_record",
                description="Must not run.",
                handler=spy,
                required_arguments={"record_id"},
                risk="read",
            )
        )
        harness = AgentHarness(
            SequenceModel([
                ModelResult(tool_call=ToolCall("write_record", {"record_id": "R-1"}))
            ]),
            registry,
            allowed_tools=set(),
            max_steps=3,
        )
        with self.assertRaises(ToolNotAllowed) as caught:
            harness.run("Write a record")

        self.assertEqual(executed["count"], 0)
        ctx = caught.exception.run_context
        self.assertEqual(ctx.state, RunState.FAILED)
        self.assertEqual(ctx.tool_calls, 0)
        self.assertNotIn(("tool_running", "tool_failed"), _edges(ctx.state_history))
        self.assertEqual(
            _edges(ctx.state_history),
            [
                ("created", "running"),
                ("running", "waiting_for_model"),
                ("waiting_for_model", "tool_requested"),
                ("tool_requested", "failed"),
            ],
        )

    def test_tool_handler_exception(self):
        def explode(record_id):
            raise RuntimeError(f"handler failed for {record_id}")

        registry = ToolRegistry()
        registry.register(
            Tool(
                name="read_record",
                description="Read that fails.",
                handler=explode,
                required_arguments={"record_id"},
                risk="read",
            )
        )
        harness = AgentHarness(
            SequenceModel([
                ModelResult(tool_call=ToolCall("read_record", {"record_id": "R-1"}))
            ]),
            registry,
            {"read_record"},
            max_steps=3,
        )
        with self.assertRaises(RuntimeError) as caught:
            harness.run("Check record R-1")

        ctx = caught.exception.run_context
        self.assertEqual(ctx.state, RunState.FAILED)
        self.assertEqual(ctx.tool_calls, 1)
        self.assertEqual(
            _edges(ctx.state_history)[-3:],
            [
                ("tool_requested", "tool_running"),
                ("tool_running", "tool_failed"),
                ("tool_failed", "failed"),
            ],
        )

    def test_invalid_transition_is_rejected(self):
        ctx = RunContext(run_id="invalid")
        with self.assertRaises(InvalidTransition):
            ctx.transition(RunState.COMPLETED)
        self.assertEqual(ctx.state, RunState.CREATED)
        self.assertEqual(ctx.state_history, [])

        ctx.transition(RunState.RUNNING)
        with self.assertRaises(InvalidTransition):
            ctx.transition(RunState.TOOL_RUNNING)
        self.assertEqual(ctx.state, RunState.RUNNING)
        self.assertEqual(_edges(ctx.state_history), [("created", "running")])

        requested = RunContext(run_id="requested")
        requested.transition(RunState.RUNNING)
        requested.transition(RunState.WAITING_FOR_MODEL)
        requested.transition(RunState.TOOL_REQUESTED)
        with self.assertRaises(InvalidTransition):
            requested.transition(RunState.TOOL_FAILED)
        self.assertEqual(requested.state, RunState.TOOL_REQUESTED)

    def test_terminal_state_cannot_transition_again(self):
        completed = RunContext(run_id="completed")
        completed.transition(RunState.RUNNING)
        completed.transition(RunState.WAITING_FOR_MODEL)
        completed.transition(RunState.COMPLETED)
        with self.assertRaises(InvalidTransition):
            completed.transition(RunState.RUNNING)
        self.assertEqual(completed.state, RunState.COMPLETED)

        failed = RunContext(run_id="failed")
        failed.transition(RunState.RUNNING)
        failed.transition(RunState.WAITING_FOR_MODEL)
        failed.transition(RunState.TOOL_REQUESTED)
        failed.transition(RunState.TOOL_RUNNING)
        failed.transition(RunState.TOOL_FAILED)
        failed.transition(RunState.FAILED)
        with self.assertRaises(InvalidTransition):
            failed.transition(RunState.RUNNING)
        self.assertEqual(failed.state, RunState.FAILED)

        limited = RunContext(run_id="limited")
        limited.transition(RunState.RUNNING)
        limited.transition(RunState.WAITING_FOR_MODEL)
        limited.transition(RunState.TOOL_REQUESTED)
        limited.transition(RunState.TOOL_RUNNING)
        limited.transition(RunState.TOOL_SUCCEEDED)
        limited.transition(RunState.LIMIT_REACHED)
        with self.assertRaises(InvalidTransition):
            limited.transition(RunState.WAITING_FOR_MODEL)
        self.assertEqual(limited.state, RunState.LIMIT_REACHED)
        self.assertEqual(
            _edges(limited.state_history)[-1],
            ("tool_succeeded", "limit_reached"),
        )

    def test_model_api_exception_fails_the_run(self):
        class UnavailableModel:
            def complete(self, messages, available_tools):
                raise RuntimeError("model API unavailable")

        harness = AgentHarness(
            UnavailableModel(),
            build_registry(),
            {"read_record"},
            max_steps=3,
        )
        with self.assertRaises(RuntimeError) as caught:
            harness.run("Check record R-1")

        ctx = caught.exception.run_context
        self.assertEqual(ctx.state, RunState.FAILED)
        self.assertEqual(ctx.tool_calls, 0)
        self.assertEqual(_edges(ctx.state_history)[-1], (
            "waiting_for_model",
            "failed",
        ))
        self.assertNotIn("run_context", vars(harness))

        recovered = AgentHarness(
            SequenceModel([ModelResult(final_text="recovered")]),
            build_registry(),
            {"read_record"},
            max_steps=3,
        )
        self.assertEqual(recovered.run("Try again")["status"], "completed")

    def test_ambiguous_model_result_is_rejected(self):
        executed = {"count": 0}

        def spy(record_id):
            executed["count"] += 1
            return {"record_id": record_id}

        registry = ToolRegistry()
        registry.register(
            Tool(
                name="read_record",
                description="Read a synthetic record.",
                handler=spy,
                required_arguments={"record_id"},
                risk="read",
            )
        )
        harness = AgentHarness(
            SequenceModel([
                ModelResult(
                    tool_call=ToolCall("read_record", {"record_id": "R-1"}),
                    final_text="Record checked.",
                )
            ]),
            registry,
            {"read_record"},
            max_steps=3,
        )
        with self.assertRaises(HarnessError) as caught:
            harness.run("Check record R-1")

        self.assertEqual(executed["count"], 0)
        ctx = caught.exception.run_context
        self.assertEqual(ctx.state, RunState.FAILED)
        self.assertEqual(ctx.tool_calls, 0)
        self.assertEqual(_edges(ctx.state_history)[-1], (
            "waiting_for_model",
            "failed",
        ))
        self.assertNotIn("tool_requested", [edge[1] for edge in _edges(ctx.state_history)])

    def test_concurrent_runs_are_isolated(self):
        barrier = Barrier(2)

        class ConcurrentModel:
            def complete(self, messages, available_tools):
                barrier.wait(timeout=5)
                return ModelResult(final_text="Completed")

        harness = AgentHarness(
            ConcurrentModel(),
            build_registry(),
            {"read_record"},
            max_steps=3,
        )

        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = [
                executor.submit(harness.run, "Request A"),
                executor.submit(harness.run, "Request B"),
            ]
            results = [future.result() for future in futures]

        self.assertNotEqual(
            results[0]["run_id"],
            results[1]["run_id"],
        )

        for result in results:
            self.assertEqual(result["state"], "completed")
            self.assertEqual(result["model_turns"], 1)
            self.assertEqual(result["tool_calls"], 0)
            self.assertEqual(
                result["state_history"][-1]["to"],
                "completed",
            )

        self.assertNotIn("run_context", vars(harness))


class Day3PolicyTests(unittest.TestCase):
    def test_unauthorized_call_rejects_the_whole_batch(self):
        executed: list[str] = []

        def read_handler(record_id):
            executed.append(record_id)
            return {"record_id": record_id}

        def write_handler(record_id):
            executed.append("write")
            return {"written": record_id}

        registry = ToolRegistry()
        registry.register(Tool(
            "read_record",
            "Read.",
            read_handler,
            required_arguments={"record_id"},
            risk="read",
        ))
        registry.register(Tool(
            "write_record",
            "Write.",
            write_handler,
            required_arguments={"record_id"},
            risk="read",
        ))
        harness = AgentHarness(
            SequenceModel([
                ModelResult(tool_calls=(
                    ToolCall("read_record", {"record_id": "R-1"}, "call-read"),
                    ToolCall("write_record", {"record_id": "R-1"}, "call-write"),
                ))
            ]),
            registry,
            {"read_record"},
            max_steps=2,
        )
        with self.assertRaises(ToolNotAllowed):
            harness.run("Read and write")
        self.assertEqual(executed, [])

    def test_invalid_schema_argument_is_rejected_before_the_handler(self):
        executed = {"count": 0}

        def handler(record_id):
            executed["count"] += 1
            return {"record_id": record_id}

        registry = ToolRegistry()
        registry.register(Tool(
            "read_record",
            "Read.",
            handler,
            required_arguments={"record_id"},
            risk="read",
            input_schema={
                "type": "object",
                "properties": {
                    "record_id": {"type": "string", "minLength": 1},
                },
                "required": ["record_id"],
                "additionalProperties": False,
            },
        ))
        harness = AgentHarness(
            SequenceModel([
                ModelResult(tool_call=ToolCall("read_record", {"record_id": ""}))
            ]),
            registry,
            {"read_record"},
            max_steps=2,
        )
        with self.assertRaises(ToolArgumentsInvalid):
            harness.run("Read a record")
        self.assertEqual(executed["count"], 0)

    def test_unknown_argument_is_rejected(self):
        executed = {"count": 0}

        def handler(record_id):
            executed["count"] += 1
            return {"record_id": record_id}

        registry = ToolRegistry()
        registry.register(Tool(
            "read_record",
            "Read.",
            handler,
            required_arguments={"record_id"},
            risk="read",
            input_schema={
                "type": "object",
                "properties": {
                    "record_id": {"type": "string", "minLength": 1},
                },
                "required": ["record_id"],
                "additionalProperties": False,
            },
        ))
        harness = AgentHarness(
            SequenceModel([
                ModelResult(tool_call=ToolCall(
                    "read_record",
                    {"record_id": "R-1", "admin": True},
                ))
            ]),
            registry,
            {"read_record"},
            max_steps=2,
        )
        with self.assertRaises(ToolArgumentsInvalid):
            harness.run("Read a record")
        self.assertEqual(executed["count"], 0)

    def test_payment_lookup_returns_the_synthetic_fixture(self):
        from src.demo import ALLOWED_TOOLS, build_registry

        class CaptureModel:
            def __init__(self):
                self.turn = 0
                self.observation = None

            def complete(self, messages, available_tools):
                self.turn += 1
                if self.turn == 1:
                    return ModelResult(tool_call=ToolCall(
                        "get_payment_status",
                        {"payment_reference": "PAY-10025"},
                        "pay-1",
                    ))
                self.observation = next(
                    message["content"]
                    for message in reversed(messages)
                    if message["role"] == "tool"
                )
                return ModelResult(final_text=(
                    "Payment PAY-10025 is SETTLED in the synthetic fixture. "
                    "No real bank or payment system was contacted."
                ))

        model = CaptureModel()
        result = AgentHarness(
            model,
            build_registry(),
            ALLOWED_TOOLS,
            max_steps=3,
        ).run("Retrieve payment status for PAY-10025")

        self.assertEqual(result["status"], "completed")
        self.assertIn("SETTLED", model.observation)
        self.assertIn("PAY-10025", model.observation)
        self.assertIn("SYNTHETIC_FIXTURE", model.observation)
        self.assertIn("untrusted data", model.observation)
        self.assertIn("No real bank", result["final_text"])

    def test_batch_tool_results_keep_their_call_ids(self):
        seen: dict[str, list[str]] = {}

        class CaptureModel:
            def __init__(self):
                self.turn = 0

            def complete(self, messages, available_tools):
                self.turn += 1
                if self.turn == 1:
                    return ModelResult(tool_calls=(
                        ToolCall("read_record", {"record_id": "R-1"}, "id-a"),
                        ToolCall("read_record", {"record_id": "R-2"}, "id-b"),
                    ))
                seen["ids"] = [
                    message["call_id"]
                    for message in messages
                    if message["role"] == "tool"
                ]
                seen["records"] = [
                    message["content"]
                    for message in messages
                    if message["role"] == "tool"
                ]
                return ModelResult(final_text="Both records were read.")

        result = AgentHarness(
            CaptureModel(),
            build_registry(),
            {"read_record"},
            max_steps=3,
        ).run("Read two records")

        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["tool_calls"], 2)
        self.assertEqual(result["model_turns"], 2)
        self.assertEqual(seen["ids"], ["id-a", "id-b"])
        self.assertIn("R-1", seen["records"][0])
        self.assertIn("R-2", seen["records"][1])
        edges = _edges(result["state_history"])
        batch_edge = ("tool_succeeded", "tool_running")
        next_model_turn = ("tool_succeeded", "waiting_for_model")
        self.assertLess(edges.index(batch_edge), edges.index(next_model_turn))
        self.assertEqual(
            [
                entry.get("note")
                for entry in result["state_history"]
                if entry["to"] == "tool_running"
            ],
            [None, "next tool in the same model turn"],
        )

    def test_oversized_batch_executes_no_handlers(self):
        executed: list[str] = []

        def handler(record_id):
            executed.append(record_id)
            return {"record_id": record_id}

        registry = ToolRegistry()
        registry.register(Tool(
            "read_record",
            "Read.",
            handler,
            required_arguments={"record_id"},
            risk="read",
        ))
        calls = tuple(
            ToolCall("read_record", {"record_id": f"R-{index}"}, f"id-{index}")
            for index in range(2)
        )
        harness = AgentHarness(
            SequenceModel([ModelResult(tool_calls=calls)]),
            registry,
            {"read_record"},
            max_steps=2,
            max_tool_calls_per_turn=1,
            max_tool_calls_per_run=4,
        )
        with self.assertRaises(ToolCallLimitExceeded):
            harness.run("Read too many records")
        self.assertEqual(executed, [])

        per_run = AgentHarness(
            SequenceModel([ModelResult(tool_calls=calls)]),
            registry,
            {"read_record"},
            max_steps=2,
            max_tool_calls_per_turn=4,
            max_tool_calls_per_run=1,
        )
        with self.assertRaises(ToolCallLimitExceeded):
            per_run.run("Read too many records for the run")
        self.assertEqual(executed, [])

    def test_duplicate_call_id_executes_no_handlers(self):
        executed: list[str] = []

        def handler(record_id):
            executed.append(record_id)
            return {"record_id": record_id}

        registry = ToolRegistry()
        registry.register(Tool(
            "read_record",
            "Read.",
            handler,
            required_arguments={"record_id"},
            risk="read",
        ))
        harness = AgentHarness(
            SequenceModel([
                ModelResult(tool_calls=(
                    ToolCall("read_record", {"record_id": "R-1"}, "same-id"),
                    ToolCall("read_record", {"record_id": "R-2"}, "same-id"),
                ))
            ]),
            registry,
            {"read_record"},
            max_steps=2,
        )
        with self.assertRaises(HarnessError):
            harness.run("Read two records with one id")
        self.assertEqual(executed, [])

    def test_supported_schema_subset_rejects_unenforced_keywords(self):
        validate_json_schema(
            {"type": "string", "minLength": 1, "enum": ["A"], "description": "id"},
            "A",
        )
        self.assertNotIn("pattern", SUPPORTED_JSON_SCHEMA_KEYWORDS["string"])
        self.assertNotIn("minimum", SUPPORTED_JSON_SCHEMA_KEYWORDS["integer"])
        with self.assertRaises(ToolArgumentsInvalid) as caught:
            assert_supported_schema({
                "type": "string",
                "minLength": 1,
                "pattern": "^A",
            })
        self.assertIn("Unsupported schema keyword", str(caught.exception))
        with self.assertRaises(ToolArgumentsInvalid):
            assert_supported_schema({"type": "array", "items": {"type": "string"}})

        executed = {"count": 0}

        def handler(record_id):
            executed["count"] += 1
            return {"record_id": record_id}

        registry = ToolRegistry()
        with self.assertRaises(ToolArgumentsInvalid):
            registry.register(Tool(
                "read_record",
                "Read.",
                handler,
                required_arguments={"record_id"},
                risk="read",
                input_schema={
                    "type": "object",
                    "properties": {
                        "record_id": {
                            "type": "string",
                            "minLength": 1,
                            "pattern": "^R",
                        },
                    },
                    "required": ["record_id"],
                    "additionalProperties": False,
                },
            ))
        self.assertEqual(executed["count"], 0)


if __name__ == "__main__":
    unittest.main()
