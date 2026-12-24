import asyncio
import json
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from research_orchestrator.files import write_json
from research_orchestrator.planning import approve, build
from research_orchestrator.providers import ProviderError, Router
from research_orchestrator.research_schema import mock_payload
from research_orchestrator.smoke import probe
from research_orchestrator.store import Store
from research_orchestrator.workflow import Workflow, status

from test_reliability import data


class ModelReliabilityTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.store = Store(root / "state")
        self.reference = root / "reference.md"
        self.reference.write_text("Assess the held-out split before making a claim.")
        self.dataset = root / "data.json"
        write_json(self.dataset, data(three_splits=False))
        self.seen = []
        self.counts = {}
        self.failures = {}
        self.delays = {}
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                context = json.loads(request["messages"][1]["content"])
                owner.seen.append((request, context))
                role = context["role"]
                count = owner.counts.get(role, 0)
                owner.counts[role] = count + 1
                fail = owner.failures.get(role, [])
                if role in owner.delays:
                    time.sleep(owner.delays[role])
                if count < len(fail):
                    content = fail[count]
                else:
                    content = json.dumps(mock_payload(role, context))
                payload = json.dumps({
                    "choices": [{"message": {"content": content}}],
                    "usage": {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10},
                }).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *args):
                pass

        try:
            server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        except PermissionError:
            self.skipTest("loopback sockets are disabled in this shell")
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(thread.join, 2)
        self.addCleanup(server.shutdown)
        self.config = {
            "adapter": "vllm", "base_url": f"http://127.0.0.1:{server.server_port}/v1",
            "endpoint_kind": "test_server", "timeout": 2, "format_retries": 1,
            "max_prompt_tokens": 2048, "max_tokens": 128,
        }

    def plan(self, project, **budget):
        return asyncio.run(build(
            self.store, project.id, Router(), sources=[self.reference], budget=budget,
            local_options={"provider": self.config, "dataset": self.dataset},
        ))

    def test_planner_recovers_json_and_schema_failures_with_feedback(self):
        self.config["format_retries"] = 2
        self.failures["planner"] = ["{", '{"question":"missing fields"}']
        project = self.store.create_project("Planner repair", "local_llm")
        plan = self.plan(project)
        self.assertEqual(plan.document["planning_policy"]["approved_local_calls_per_plan"], 6)
        calls = [c for c in status(self.store, project.id)["model_calls"] if c["role"] == "planner"]
        self.assertEqual([c["error_kind"] for c in calls], ["json_parse", "schema_validation", None])
        self.assertTrue(all(c["input_tokens"] == 7 and c["output_tokens"] == 3 for c in calls))
        requests = [(r, c) for r, c in self.seen if c["role"] == "planner"]
        self.assertEqual([c.get("format_feedback", {}).get("kind") for _, c in requests],
                         [None, "json_parse", "schema_validation"])
        self.assertTrue(all(r["truncate_prompt_tokens"] == 2048 and r["max_tokens"] == 128 for r, _ in requests))

    def test_planning_retry_exhaustion_has_no_plan(self):
        self.failures["planner"] = ["{", "{}", "{}"]
        project = self.store.create_project("Planner error", "local_llm")
        with self.assertRaises(ProviderError) as failure:
            self.plan(project)
        self.assertEqual(failure.exception.category, "schema_validation")
        self.assertEqual(self.counts["planner"], 2)
        self.assertEqual(self.store.load(project.id).plan_version, 0)
        self.assertEqual(self.store.load(project.id).state, "INCONCLUSIVE")

    def test_evaluator_retry_exhaustion_keeps_measurements_and_role_usage(self):
        self.failures["evaluator"] = ["{", "{", "{"]
        project = self.store.create_project("Evaluator error", "local_llm")
        self.plan(project, retry_limit=4)
        approve(self.store, project.id, 1)
        result = asyncio.run(Workflow(self.store).run(project.id))
        self.assertEqual(result["state"], "PARTIAL")
        self.assertEqual(result["reason"], "evaluation_unavailable")
        usage = status(self.store, project.id)
        self.assertEqual(self.counts["evaluator"], 2)
        self.assertEqual(usage["model_role_usage"]["evaluator"]["failures"], 2)
        self.assertEqual(usage["model_role_usage"]["evaluator"]["input_tokens"], 14)
        self.assertTrue(any(row["name"] == "metrics.json" for row in usage["artifacts"]))
        feedback = [c.get("format_feedback") for _, c in self.seen if c["role"] == "evaluator"][-1]
        self.assertEqual(feedback["kind"], "json_parse")

    def test_runtime_format_repair_succeeds(self):
        self.failures["evaluator"] = ['{"action": "missing other fields"}']
        project = self.store.create_project("Evaluator repair", "local_llm")
        self.plan(project)
        approve(self.store, project.id, 1)
        result = asyncio.run(Workflow(self.store).run(project.id))
        self.assertEqual(result["state"], "COMPLETED")
        evaluator = status(self.store, project.id)["model_role_usage"]["evaluator"]
        self.assertEqual(evaluator["failures"], 1)
        self.assertEqual(evaluator["calls"], 3)

    def test_cumulative_token_reservation_blocks_second_model_call(self):
        project = self.store.create_project("Token budget", "local_llm")
        self.plan(project, input_tokens=2048, output_tokens=128)
        approve(self.store, project.id, 1)
        result = asyncio.run(Workflow(self.store).run(project.id))
        self.assertEqual(result["state"], "PARTIAL")
        self.assertEqual(result["reason"], "token_budget_exhausted")
        self.assertEqual(self.counts["coder"], 1)
        self.assertNotIn("reviewer", self.counts)

    def test_runtime_call_and_time_limits_block_format_retry(self):
        for limits, delays in (
            ({"calls": 1}, {}), ({"seconds": 0.45, "task_timeout": 0.35}, {"coder": 0.2})
        ):
            self.failures = {"coder": ["{", "{", "{"]}
            self.delays = delays
            self.counts = {}
            project = self.store.create_project("Call budget", "local_llm")
            self.plan(project, **limits)
            approve(self.store, project.id, 1)
            result = asyncio.run(Workflow(self.store).run(project.id))
            self.assertEqual(result["state"], "PARTIAL")
            self.assertEqual(result["reason"], "budget_exhausted")
            self.assertEqual(self.counts["coder"], 1)

    def test_smoke_checks_only_one_structured_mock_http_response(self):
        result = asyncio.run(probe(self.config))
        self.assertEqual(result["endpoint_kind"], "test_server")
        self.assertTrue(result["structured_output_valid"])
        self.assertEqual(self.counts, {"researcher": 1})

