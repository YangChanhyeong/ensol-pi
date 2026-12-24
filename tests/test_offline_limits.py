import asyncio
import json
import resource
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from research_orchestrator.harness_config import validate
from research_orchestrator.harness_planning import build
from research_orchestrator.harness_runner import HarnessRunner
from research_orchestrator.harness_supervisor import apply_limits
from research_orchestrator.store import ResearchError, Store


SAMPLE = Path(__file__).resolve().parents[1] / "examples" / "harness-lab"


class OfflineLimitsTest(unittest.TestCase):
    def setUp(self):
        self.config = json.loads((SAMPLE / "registration.json").read_text())

    def test_bubblewrap_nproc_is_a_bounded_integer(self):
        self.assertEqual(validate(self.config)["sandbox"]["nproc"], 1024)
        for nproc in (32, 4096):
            self.config["sandbox"]["nproc"] = nproc
            self.assertEqual(validate(self.config)["sandbox"]["nproc"], nproc)
        for invalid in (31, 4097, True, 512.0, "512", None):
            self.config["sandbox"]["nproc"] = invalid
            with self.subTest(nproc=invalid), self.assertRaises(ResearchError):
                validate(self.config)

    def test_docker_keeps_its_own_process_limit(self):
        self.config["sandbox"].update(backend="docker", image="sha256:" + "a" * 64)
        self.assertNotIn("nproc", validate(self.config)["sandbox"])
        self.config["sandbox"]["nproc"] = 1024
        with self.assertRaisesRegex(ResearchError, "bubblewrap"):
            validate(self.config)

    def test_stage_preserves_explicit_and_legacy_limits(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            store = Store(root / "state")
            project = store.create_project("Offline limit", "harness")
            self.config.update(source=str(SAMPLE / "project"), dataset=str(SAMPLE.parent / "regression_dataset.json"))
            self.config["sandbox"]["nproc"] = 1700
            registration = root / "registration.json"
            registration.write_text(json.dumps(self.config))
            plan = asyncio.run(build(store, project.id, registration, []))
            task = SimpleNamespace(id="test", gpu_count=0, settings={
                "partition": "validation", "command": "unit", "experiment_id": None,
                "parameters": {}, "code_sha": plan.document["harness"]["baseline_sha"],
            })
            runner = HarnessRunner(SimpleNamespace(plan=plan, store=store))
            work = SimpleNamespace(id="attempt", task=task, gpus=())
            with patch("research_orchestrator.harness_sandbox.command", return_value=["bwrap"]):
                runner.stage(work, root)
                self.assertEqual(json.loads((root / "launch.json").read_text())["nproc"], 1700)
                del plan.document["harness"]["sandbox"]["nproc"]
                legacy = root / "legacy"
                legacy.mkdir()
                runner.stage(work, legacy)
                self.assertEqual(json.loads((legacy / "launch.json").read_text())["nproc"], 128)

    def test_child_never_raises_an_inherited_nproc_limit(self):
        unlimited = resource.RLIM_INFINITY
        for inherited, request, expected in (
            ((unlimited, unlimited), {}, 1024),
            ((2048, 4096), {"nproc": 1536}, 1536),
            ((500, unlimited), {"nproc": 1024}, 500),
            ((64, 64), {}, 64),
        ):
            with self.subTest(inherited=inherited), patch.object(resource, "getrlimit", return_value=inherited), \
                    patch.object(resource, "setrlimit") as set_limit:
                apply_limits({"memory_mb": 256, "cpu_seconds": 3, **request})
                set_limit.assert_any_call(resource.RLIMIT_NPROC, (expected, expected))
                set_limit.assert_any_call(resource.RLIMIT_AS, (256 << 20, 256 << 20))
                set_limit.assert_any_call(resource.RLIMIT_CPU, (3, 4))
