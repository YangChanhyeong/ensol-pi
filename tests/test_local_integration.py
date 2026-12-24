import asyncio
import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from research_orchestrator.files import write_json
from research_orchestrator.planning import approve, build
from research_orchestrator.providers import Router
from research_orchestrator.report import render
from research_orchestrator.research_schema import mock_payload
from research_orchestrator.store import ResearchError, Store
from research_orchestrator.workflow import Workflow, status
from test_dynamic import classification, regression


class LocalHTTPIntegration(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.store = Store(self.root / "projects_data")
        self.ref = self.root / "paper.md"
        self.ref.write_text("Check the holdout and compare against a fitted baseline.")
        self.requests = []
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                context = json.loads(req["messages"][1]["content"])
                owner.requests.append(context)
                role = context["role"]
                reply = mock_payload(role, context)
                if role == "planner" and "insufficient" in context["topic"]:
                    reply["hypotheses"][0]["minimum_comparisons"] = 2
                if role == "evaluator":
                    if context["round"] > 1:
                        reply = {"action": "conclude", "rationale": "Complete.", "experiment": None}
                    elif "insufficient" in context["topic"]:
                        reply = {"action": "conclude", "rationale": "Only one comparison is available.",
                                 "experiment": None}
                    elif "unsafe" in context["topic"] or context["comparisons"][0]["improvement"] < 0:
                        settings = context["comparisons"][0]["settings"]
                        reply = {
                            "action": "ablation", "rationale": "Remove one feature after worse accuracy.",
                            "experiment": {"parent": "candidate", "strategy": settings["strategy"],
                                           "hypothesis_ids": ["h1"],
                                           "features": [20] if "unsafe" in context["topic"] else [0]},
                        }
                response = {"choices": [{"message": {"content": json.dumps(reply)}}],
                            "usage": {"prompt_tokens": 20, "completion_tokens": 9, "total_tokens": 29}}
                raw = json.dumps(response).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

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
        self.config = {"adapter": "vllm", "base_url": f"http://127.0.0.1:{server.server_port}/v1",
                       "timeout": 2, "enable_thinking": False, "endpoint_kind": "test_server"}

    def execute(self, topic, dataset):
        project = self.store.create_project(topic, "local_llm")
        data = self.root / "data.json"
        write_json(data, dataset)
        plan = asyncio.run(build(self.store, project.id, Router(), sources=[self.ref],
                                 local_options={"provider": self.config, "dataset": data}))
        approve(self.store, project.id, 1)
        result = asyncio.run(Workflow(self.store).run(project.id))
        return project, plan, result

    def test_results_drive_validation_ablation_and_insufficient_conclusion(self):
        improved, v1, positive = self.execute("Regression improves", regression())
        degraded, v2, negative = self.execute("Classification degrades", classification())
        insufficient, _, weak = self.execute("Regression insufficient", regression())
        self.assertNotEqual(v1.document["question"], v2.document["question"])
        self.assertNotEqual(v1.document["evaluation"]["metrics"], v2.document["evaluation"]["metrics"])
        self.assertEqual(positive["research_verdict"], "supported")
        self.assertEqual(negative["research_verdict"], "refuted")
        self.assertEqual(weak["reason"], "insufficient_verified_evidence")
        self.assertIn("Mock HTTP", render(self.store, improved.id).read_text())
        for project, tag in ((improved, "validate"), (degraded, "ablation")):
            snapshot = status(self.store, project.id)
            self.assertTrue(any(item["id"] == f"exp-r2-{tag}" for item in snapshot["tasks"]))
            for entry in snapshot["provider_usage"]:
                self.assertEqual(entry["tokens"]["total_tokens"], 29)
            self.assertGreater(len(snapshot["provider_usage"]), 2)
            self.assertTrue(all(not item["is_mock"] for item in snapshot["attempts"]))
        self.assertTrue(any(item["id"] == "report-notes" for item in status(self.store, insufficient.id)["tasks"]))
        self.assertTrue(any(
            item["role"] == "evaluator" and item.get("comparisons")
            and item.get("approved_plan") and item.get("sources") and "remaining" in item
            for item in self.requests
        ))
        self.assertTrue(all("train" not in item.get("dataset", {}) for item in self.requests))
        revised = asyncio.run(build(self.store, improved.id, Router(), budget={"calls": 32}, regenerate=True))
        self.assertEqual(revised.document["resources"], v1.document["resources"])
        self.assertTrue(self.requests[-1]["results"])
        self.assertTrue(self.requests[-1]["decisions"])
        self.assertIn("hypotheses", self.requests[-1]["previous_plan"])
        self.assertEqual(self.requests[-1]["previous_approved_plan"]["version"], 1)

    def test_out_of_scope_ablation_needs_new_approval(self):
        project, _, result = self.execute("Classification unsafe suggestion", classification())
        self.assertEqual(result["state"], "AWAITING_APPROVAL")
        self.assertEqual(result["reason"], "followup_outside_approval")
        self.assertFalse(any(item["id"].startswith("exp-r2") for item in status(self.store, project.id)["tasks"]))
        with self.assertRaises(ResearchError):
            asyncio.run(Workflow(self.store).run(project.id))

