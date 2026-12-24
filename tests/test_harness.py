import asyncio
import json
import os
import shutil
import subprocess
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from research_orchestrator import harness_sandbox
from research_orchestrator.files import decode, write_json
from research_orchestrator.harness_loop import experiments, findings
from research_orchestrator.harness_planning import build
from research_orchestrator.harness_protocol import mock
from research_orchestrator.harness_runner import parse_predictions
from research_orchestrator.harness_tools import ToolRegistry
from research_orchestrator.local_planning import router_for
from research_orchestrator.planning import approve
from research_orchestrator.providers import MockProvider, Router
from research_orchestrator.report import render
from research_orchestrator.store import ResearchError, Store
from research_orchestrator.workflow import Workflow, status, stop


SAMPLE = Path(__file__).resolve().parents[1] / "examples" / "harness-lab"


class HarnessBase(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.store = Store(self.root / "storage")
        self.source = self.root / "source"
        shutil.copytree(SAMPLE / "project", self.source)
        self.dataset = self.root / "dataset.json"
        shutil.copyfile(SAMPLE.parent / "regression_dataset.json", self.dataset)
        self.config = decode((SAMPLE / "registration.json").read_bytes())
        self.config.update(source=str(self.source), dataset=str(self.dataset))
        self.path = self.root / "config.json"
        self.project = self.store.create_project("A held-out experiment", "harness")

    def plan(self):
        write_json(self.path, self.config)
        return asyncio.run(build(self.store, self.project.id, self.path, []))

    def git(self, *args):
        return subprocess.check_output(["git", "-C", self.source, *args], text=True).strip()


class HarnessPolicyTest(HarnessBase):
    def test_registered_prediction_formats_and_csv_column(self):
        self.assertEqual(parse_predictions(b"[0,1]", {"format": "json_array"}), [0, 1])
        self.assertEqual(parse_predictions(b"score\n0\n1\n", {"format": "csv", "column": "score"}), [0, 1])
        with self.assertRaisesRegex(ResearchError, "approved column"):
            parse_predictions(b"score\n1\n", {"format": "csv", "column": "prediction"})

    def test_validation_and_final_disagreement_is_not_reproduced(self):
        plan = self.plan()
        base = {"experiment_id": "baseline", "code_sha": plan.document["harness"]["baseline_sha"],
                "hypothesis_ids": [], "metrics": {"mae": 5}, "task": "base", "attempt": "base"}
        candidate = {**base, "experiment_id": "candidate", "hypothesis_ids": ["h1"],
                     "metrics": {"mae": 1}, "task": "candidate", "attempt": "candidate"}
        def records(store, plan, *, partition):
            return [base, candidate if partition == "validation" else {**candidate, "metrics": {"mae": 8}}]
        with patch("research_orchestrator.harness_loop.experiments", side_effect=records):
            verdict = findings(self.store, plan)[0]
        self.assertEqual(verdict["validation_verdict"], "supported")
        self.assertEqual(verdict["final_test_verdict"], "refuted")
        self.assertEqual(verdict["generalization_status"], "not_reproduced")

    def test_registry_rejects_unapproved_paths_commands_and_sandboxes(self):
        plan = self.plan()
        registry = ToolRegistry(self.store, plan)
        for name, args in (
            ("read_file", {"path": "../dataset.json"}), ("read_file", {"path": ".git/config"}),
            ("run_test", {"id": "unregistered"}), ("run_experiment", {"id": "baseline"}),
            ("read_metrics", {"id": "h-final-1"}),
            ("run_test", {"id": "unit", "argv": ["bash"]}),
        ):
            result = registry.dispatch(1, "never", name, args)
            self.assertFalse(result["ok"])
        self.config["sandbox"]["backend"] = "host"
        with self.assertRaisesRegex(ResearchError, "isolated"):
            self.plan()

    def test_approval_rejects_input_mutation_and_unapproved_execution(self):
        plan = self.plan()
        with self.assertRaisesRegex(ResearchError, "approve"):
            asyncio.run(Workflow(self.store).run(self.project.id))
        root = self.store.project_path(self.project.id)
        dataset = root / plan.document["resources"]["dataset"]["path"]
        dataset.write_text("{}")
        with self.assertRaisesRegex(ResearchError, "dataset changed"):
            approve(self.store, self.project.id, 1)

    def test_docker_profile_pins_isolation_and_explicit_devices(self):
        if shutil.which("docker") is None:
            self.skipTest("Docker CLI unavailable")
        argv = harness_sandbox.command(
            {"backend": "docker", "image": "sha256:" + "a"*64, "memory_mb": 256, "cpus": 1,
             "gpu_mode": "device"}, "b"*32, ["python3", "/code/train.py"],
            self.source, self.root / "input", self.root / "output", ("1",),
        )
        for flag in ("--network", "none", "--read-only", "--cap-drop", "--security-opt", "--pull", "never"):
            self.assertIn(flag, argv)
        self.assertIn('"device=1"', argv)
        self.assertIn(f"type=bind,src={self.source},dst=/code,readonly", argv)


class HarnessIntegration(HarnessBase):
    def setUp(self):
        super().setUp()
        probe = self.root / "probe"
        code, inputs, output = (probe / item for item in ("code", "input", "output"))
        for directory in (code, inputs, output):
            directory.mkdir(parents=True)
        (inputs / "marker").write_text("unchanged")
        if not shutil.which("bwrap"):
            self.skipTest("Bubblewrap is unavailable")
        namespace = os.readlink("/proc/self/ns/net")
        probe_command = (
            "import os; from pathlib import Path; "
            f"assert os.readlink('/proc/self/ns/net') != {namespace!r}; "
            "assert not Path('/etc/passwd').exists();\n"
            "try:\n Path('/input/marker').write_text('changed')\n"
            "except OSError:\n pass\n"
            "else:\n raise RuntimeError('input mount is writable')\n"
            "Path('/output/result').write_text('isolated')\nprint('isolated')"
        )
        argv = harness_sandbox.command(
            self.config["sandbox"], "a"*32,
            ["python3", "-I", "-c", probe_command],
            code, inputs, output, (),
        )
        result = subprocess.run(argv, capture_output=True, text=True, timeout=10, env=harness_sandbox.ENV)
        if result.returncode and "Operation not permitted" in result.stderr:
            self.skipTest("this shell cannot start an isolated namespace")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("isolated", result.stdout)
        self.assertEqual((inputs / "marker").read_text(), "unchanged")
        self.assertEqual((output / "result").read_text(), "isolated")

    def test_actual_mock_http_git_patch_recovery_and_holdout(self):
        self.git("init", "-q")
        self.git("add", ".")
        self.git("-c", "user.name=Research", "-c", "user.email=fixture@example.invalid", "commit", "-qm", "fixture")
        original_head = self.git("rev-parse", "HEAD")
        path = self.source / "train.py"
        path.write_text(path.read_text() + "\n# local uncommitted note\n")
        original = path.read_bytes()
        original_data = self.dataset.read_bytes()
        seen = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                context = json.loads(request["messages"][1]["content"])
                seen.append(context)
                result = mock(context["role"], context)
                body = json.dumps({"choices": [{"message": {"content": json.dumps(result)}}],
                                   "usage": {"prompt_tokens": 11, "completion_tokens": 7}}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        try:
            server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        except PermissionError:
            self.skipTest("loopback sockets are unavailable")
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(thread.join, 2)
        self.addCleanup(server.shutdown)
        self.config["provider"] = {"adapter": "vllm", "base_url": f"http://127.0.0.1:{server.server_port}/v1",
                                   "endpoint_kind": "test_server", "timeout": 2}
        self.config["sandbox"].update(gpu_mode="mock", gpu_ids=["0"])
        self.config["commands"]["fit"]["gpus"] = 1
        plan = self.plan()
        approve(self.store, plan.project_id, plan.version)
        done = asyncio.run(Workflow(self.store).run(plan.project_id))
        self.assertEqual(done["state"], "COMPLETED", done)
        result = findings(self.store, plan)[0]
        self.assertEqual(result["generalization_status"], "supported_on_test")
        snapshot = status(self.store, plan.project_id)
        tools = snapshot["harness_tools"]
        self.assertTrue(any(row["tool"] == "apply_patch" and row["observation"]["ok"] for row in tools))
        self.assertTrue(any(row["tool"] == "run_experiment" and
                            "broken_prediction" in row["observation"]["result"].get("stderr", "") for row in tools))
        self.assertTrue(any(row["tool"] == "run_test" and row["observation"]["ok"] for row in tools))
        validation = {row["experiment_id"]: row for row in experiments(self.store, plan)}
        self.assertEqual(validation["baseline"]["metrics"]["mae"], 7)
        self.assertEqual(validation["candidate"]["metrics"]["mae"], 0)
        self.assertEqual(validation["candidate"]["device_mode"], "mock")
        self.assertIn("ablation", validation)
        self.assertTrue(all("final_test" not in item for item in seen if item["role"] == "evaluator"))
        self.assertTrue(any(item["role"] == "reporter" and item["final_test"] for item in seen))
        # No bibliography: post1 must not ask a model to invent literature IDs.
        self.assertEqual(seen[0]["role"], "planner")
        self.assertEqual(seen[0]["findings"]["sources"], [])
        self.assertNotIn("researcher", {item["role"] for item in seen})
        supplied = decode(original_data)
        artifacts = self.store.project_path(plan.project_id) / "experiments"
        for features in artifacts.glob("*/attempts/*/input/features.json"):
            config = decode((features.parent.parent / "config.yaml").read_bytes())
            self.assertEqual(decode(features.read_bytes()),
                             [row["x"] for row in supplied[config["partition"]]])
        self.assertEqual(path.read_bytes(), original)
        self.assertEqual(self.dataset.read_bytes(), original_data)
        self.assertEqual(self.git("rev-parse", "HEAD"), original_head)
        self.assertEqual(self.git("worktree", "list").count("\n"), 0)
        self.assertTrue(any(row["name"] == "checkpoint.bin" for row in snapshot["artifacts"]))
        self.assertTrue(snapshot["model_role_usage"]["coder"]["input_tokens"])
        report = render(self.store, plan.project_id).read_text()
        self.assertIn("Mock HTTP", report)
        self.assertIn("supported_on_test", report)

    def test_stop_and_resume_with_preserved_history(self):
        path = self.source / "train.py"
        text = path.read_text().replace("    train, features, config =", "    import time\n    time.sleep(0.7)\n    train, features, config =")
        path.write_text(text)
        plan = self.plan()
        approve(self.store, plan.project_id, plan.version)

        async def execute():
            engine = Workflow(self.store)
            active = asyncio.create_task(engine.run(plan.project_id))
            for _ in range(150):
                attempts = status(self.store, plan.project_id)["attempts"]
                if attempts and attempts[0]["pid"]:
                    break
                await asyncio.sleep(.02)
            self.assertFalse(active.done())
            stop(self.store, plan.project_id)
            stopped = await active
            self.assertEqual(stopped["state"], "PAUSED", stopped)
            record = status(self.store, plan.project_id)["attempts"][0]
            self.assertEqual(record["reason"], "paused")
            final = await engine.run(plan.project_id, resume=True)
            self.assertEqual(final["state"], "COMPLETED", final)

        asyncio.run(execute())
        baseline = [job for job in status(self.store, plan.project_id)["attempts"] if job["task_id"] == "h-baseline"]
        self.assertEqual([job["state"] for job in baseline], ["CANCELLED", "COMPLETED"])

    def test_step_budget_pauses_before_code_change(self):
        self.config["budget"]["steps"] = 2
        plan = self.plan()
        approve(self.store, plan.project_id, plan.version)
        result = asyncio.run(Workflow(self.store).run(plan.project_id))
        self.assertEqual(result["state"], "PARTIAL", result)
        self.assertEqual(result["reason"], "agent_step_limit")
        snapshot = status(self.store, plan.project_id)
        self.assertEqual(len(snapshot["harness_tools"]), 2)
        self.assertTrue(all(row["tool"] != "apply_patch" for row in snapshot["harness_tools"]))

    def test_times_out_in_isolation_without_local_fallback(self):
        path = self.source / "train.py"
        path.write_text(path.read_text().replace(
            "    train, features, config =", "    import time\n    time.sleep(2)\n    train, features, config ="
        ))
        self.config["commands"]["fit"]["timeout"] = 0.4
        plan = self.plan()
        approve(self.store, plan.project_id, plan.version)
        ended = asyncio.run(Workflow(self.store).run(plan.project_id))
        self.assertEqual(ended["reason"], "baseline_failed")
        attempts = status(self.store, plan.project_id)["attempts"]
        self.assertEqual([(item["reason"], item["provider_id"]) for item in attempts],
                         [("timeout", "isolated_bubblewrap")])

    def test_agent_can_stop_a_background_isolated_job(self):
        source = self.source / "train.py"
        source.write_text(source.read_text().replace(
            '    train, features, config =', '    import time\n    time.sleep(0.8)\n    train, features, config ='
        ))
        self.config["budget"]["concurrency"] = 2
        plan = self.plan()
        approve(self.store, plan.project_id, plan.version)

        class Background(MockProvider):
            async def run(self, task, attempt_id, context):
                result = await super().run(task, attempt_id, context)
                if task.role == "coder":
                    result.payload.clear()
                    step = context["cycle_step"]
                    if step == 1:
                        result.payload.update(kind="tool", tool="run_experiment",
                                              arguments={"id": "candidate", "background": True})
                    elif step == 2:
                        await asyncio.sleep(0.2)
                        result.payload.update(kind="tool", tool="get_process_status", arguments={"id": "h-job-1"})
                    elif step == 3:
                        result.payload.update(kind="tool", tool="stop_process", arguments={"id": "h-job-1"})
                    else:
                        result.payload.update(kind="done", note="Background experiment was stopped.")
                return result

        base = router_for(plan.document["resources"]["provider"])
        router = Router(base.roles, {"mock": Background()})
        result = asyncio.run(Workflow(self.store, router).run(plan.project_id))
        self.assertEqual(result["state"], "PARTIAL", result)
        snapshot = status(self.store, plan.project_id)
        stopped = next(row for row in snapshot["attempts"] if row["task_id"] == "h-job-1")
        self.assertEqual(stopped["reason"], "tool_stop")
        observation = next(row["observation"]["result"] for row in snapshot["harness_tools"]
                           if row["tool"] == "get_process_status")
        self.assertEqual(observation["state"], "RUNNING")

