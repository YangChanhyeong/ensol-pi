import asyncio
import json
import os
import resource
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))

from mock_policy import BenchmarkMock
from run import CASES, aggregate, validate_suite
from scoring import failure_categories, successful_tools
from research_orchestrator.models import Task
from research_orchestrator.store import ResearchError


class BenchmarkScoringTest(unittest.TestCase):
    def test_empty_denominators_and_missing_tokens_are_explicit(self):
        summary = aggregate([{
            "success": False, "completed": False, "code_modification_eligible": False,
            "approval": None, "planning_seconds": 0.4, "execution_seconds": None,
            "usage": {"reported_input_tokens": None, "reported_output_tokens": None,
                      "input_tokens_missing_calls": 2, "output_tokens_missing_calls": 2, "calls": 2},
        }])
        self.assertIsNone(summary["reported_input_tokens"])
        self.assertIsNone(summary["error_recovery_rate"]["rate"])
        self.assertEqual(summary["task_success_rate"]["rate"], 0)
        self.assertEqual(summary["human_intervention_count"], 0)

    def test_background_tool_success_requires_a_completed_job(self):
        attempted, successful = successful_tools({
            "tasks": [{"id": "job", "state": "FAILED"}],
            "harness_tools": [{"observation": {"ok":True, "result":{"background":True,"id":"job"}}}],
        })
        self.assertEqual(len(attempted), 1)
        self.assertFalse(successful)

    def test_failure_categories_can_distinguish_model_format_and_budget(self):
        result = failure_categories({
            "attempts": [], "reason": "agent_step_limit",
            "model_calls": [{"error_kind":"schema_validation"}], "harness_tools": [],
        }, {}, "execution")
        self.assertEqual(result, ["budget_exceeded", "tool_selection_json"])

    def test_approval_rejects_the_wrong_digest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "suite.json").write_text(json.dumps({"format":1,"cases":[{"id":"repair"}]}))
            with self.assertRaisesRegex(ResearchError, "review"):
                validate_suite(root, "not-reviewed")


class BenchmarkIntegrationTest(unittest.TestCase):
    def setUp(self):
        image = os.environ.get("BENCHMARK_TEST_DOCKER_IMAGE")
        self.backend = ("--backend", "docker", "--docker-image", image) if image else ()
        if not image:
            isolated = shutil.which("bwrap")
            if not isolated:
                self.skipTest("Bubblewrap is unavailable")
            def process_limit():
                resource.setrlimit(resource.RLIMIT_NPROC, (128, 128))
            check = subprocess.run([isolated, "--unshare-all", "--ro-bind", "/usr", "/usr",
                                    "--ro-bind", "/lib", "/lib", "--ro-bind-try", "/lib64", "/lib64",
                                    "--", "/usr/bin/true"], capture_output=True, text=True, timeout=10,
                                   preexec_fn=process_limit)
            if check.returncode:
                self.skipTest(check.stderr.strip() or "namespace probe failed")
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)

    def invoke(self, *args, result_code=0):
        if args[0] == "prepare":
            args = (*args, *self.backend)
        response = subprocess.run(
            [sys.executable, "benchmarks/run.py", *map(str,args)], cwd=ROOT,
            capture_output=True, text=True, timeout=100,
            env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
        )
        self.assertEqual(response.returncode, result_code, response.stderr + response.stdout)
        return json.loads(response.stdout) if response.stdout else None

    def test_five_cases_run_in_independent_harness_projects(self):
        root = self.root / "mock"
        draft = self.invoke("prepare", root)
        self.assertEqual(draft["planned"], 5)
        self.invoke("run", root, "--approve", "wrong", result_code=2)
        self.assertFalse((root / "run-started").exists())
        summary = self.invoke("run", root, "--approve", draft["suite_digest"])
        self.assertEqual(summary["task_success_rate"], {"passed":5,"total":5,"rate":1})
        self.assertEqual(summary["error_recovery_rate"]["passed"], 1)
        self.assertEqual(summary["code_modification_success_rate"]["passed"], 2)
        self.assertEqual(summary["human_intervention_count"], 1)
        data = json.loads((root / "results.json").read_text())
        self.assertEqual({row["id"] for row in data["cases"]}, set(CASES))
        self.assertEqual(len({row["project_id"] for row in data["cases"]}), 5)
        self.assertTrue(all((root / row["db_path"]).exists() for row in data["cases"]))
        self.assertEqual(data["provider_type"], "mock")

    def test_vllm_config_through_mock_http_stays_distinct(self):
        model = BenchmarkMock("explore")

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                context = json.loads(request["messages"][1]["content"])
                role = context["role"]
                payload = asyncio.run(model.run(Task("t", "t", role), "attempt", context)).payload
                encoded = json.dumps({"choices": [{"message": {"content": json.dumps(payload)}}],
                                      "usage": {"prompt_tokens": 5, "completion_tokens": 4}}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

            def log_message(self, *args):
                pass

        try:
            server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        except PermissionError:
            self.skipTest("loopback unavailable")
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(thread.join, 2)
        self.addCleanup(server.shutdown)
        cfg = self.root / "provider.json"
        cfg.write_text(json.dumps({"adapter":"vllm", "base_url":f"http://127.0.0.1:{server.server_port}/v1",
                                   "endpoint_kind":"test_server", "timeout":2}))
        root = self.root / "http"
        draft = self.invoke("prepare", root, "--case", "explore", "--mode", "vllm", "--provider-config", cfg)
        summary = self.invoke("run", root, "--approve", draft["suite_digest"])
        self.assertGreater(summary["reported_input_tokens"], 0)
        self.assertEqual(json.loads((root / "results.json").read_text())["provider_type"], "mock_http")

    def test_failed_case_retains_a_budget_diagnosis_and_evidence(self):
        limits = self.root / "limits.json"
        limits.write_text('{"repair":{"steps":1}}')
        root = self.root / "limited"
        draft = self.invoke("prepare", root, "--case", "repair", "--budgets", limits)
        self.invoke("run", root, "--approve", draft["suite_digest"], result_code=1)
        result = json.loads((root / "results.json").read_text())["cases"][0]
        self.assertIn("budget_exceeded", result["failures"])
        self.assertFalse(result["success"])
        self.assertTrue((root / result["status_path"]).is_file())
        self.assertTrue((root / result["research_report"]).is_file())

