import asyncio
import fcntl
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from research_orchestrator import dag
from research_orchestrator.evaluation import classify
from research_orchestrator.planning import approve, build, plan_path
from research_orchestrator.providers import Router
from research_orchestrator.runner import attempt_path
from research_orchestrator.scheduler import Scheduler
from research_orchestrator.store import ResearchError, Store
from research_orchestrator.workflow import Workflow, controller, status, stop


class RecoveryTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.store = Store(self.root)
        self.project = self.store.create_project("CPU 복구 검증", "cpu_fixture")
        self.plan = asyncio.run(build(self.store, self.project.id, Router()))
        approve(self.store, self.project.id, 1)
        self.store.transition(self.project.id, "RUNNING")
        self.engine = Workflow(self.store)
        self.scheduler = Scheduler(self.store, self.plan)
        self.baseline = self.engine.initial_tasks(self.plan)[0]
        dag.register(self.store, self.plan, [self.baseline])
        dag.ready(self.store, self.plan)

    def test_crash_after_worker_spawn_adopts_receipt_without_relaunch(self):
        script = """
import asyncio
import os
import sys
from pathlib import Path
from research_orchestrator.planning import read_plan
from research_orchestrator.runner import LocalRunner
from research_orchestrator.scheduler import Scheduler
from research_orchestrator.store import Store
from research_orchestrator.workflow import Workflow, controller

async def main():
    store = Store(Path(sys.argv[1]))
    with controller(store):
        plan = read_plan(store, sys.argv[2])
        scheduler = Scheduler(store, plan)
        work = scheduler.reserve(Workflow(store).initial_tasks(plan)[0])
        scheduler.start(work, "local_cpu", False)
        await LocalRunner(store, plan, scheduler).run(work)
        os._exit(17)

asyncio.run(main())
"""
        result = subprocess.run(
            [sys.executable, "-c", script, str(self.root), self.project.id],
            env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")},
            capture_output=True, text=True, timeout=15,
        )
        self.assertEqual(result.returncode, 17, result.stderr)
        original = status(self.store, self.project.id)["attempts"][0]
        self.assertIsNone(original["pid"])
        decision = asyncio.run(self.engine.run(self.project.id, resume=True))
        self.assertEqual(decision["state"], "COMPLETED")
        attempts = [row for row in status(self.store, self.project.id)["attempts"]
                    if row["task_id"] == "baseline"]
        self.assertEqual([row["id"] for row in attempts], [original["id"]])
        self.assertEqual(attempts[0]["state"], "COMPLETED")
        self.assertIsNotNone(attempts[0]["pid"])

    def test_cancel_reconciles_guard_before_becoming_terminal(self):
        work = self.scheduler.reserve(self.baseline)
        self.scheduler.start(work, "local_cpu", False)
        path = attempt_path(self.store, self.plan, work)
        path.mkdir(parents=True)
        with (path / "worker.lock").open("wb") as guard:
            fcntl.flock(guard, fcntl.LOCK_EX)
            stop(self.store, self.project.id, cancel=True)
            result = asyncio.run(self.engine.settle_stop(self.project.id))
            self.assertEqual(result["reason"], "interrupted_unconfirmed")
            self.assertIsNone(status(self.store, self.project.id)["attempts"][0]["ended_at"])
        result = asyncio.run(self.engine.settle_stop(self.project.id))
        self.assertEqual(result["state"], "CANCELLED")
        self.assertIsNotNone(status(self.store, self.project.id)["attempts"][0]["ended_at"])

    def test_mutated_plan_does_not_strand_existing_attempt(self):
        work = self.scheduler.reserve(self.baseline)
        self.scheduler.start(work, "local_cpu", False)
        plan_path(self.store, self.project.id, 1).write_text("{}")
        with self.assertRaises(ResearchError):
            asyncio.run(self.engine.run(self.project.id, resume=True))
        snapshot = status(self.store, self.project.id)
        self.assertEqual(snapshot["state"], "AWAITING_APPROVAL")
        self.assertIsNotNone(snapshot["attempts"][0]["ended_at"])
        self.assertEqual(len(snapshot["attempts"]), 1)

    def test_second_controller_cannot_acquire_workspace(self):
        with controller(self.store), self.assertRaises(ResearchError):
            asyncio.run(self.engine.run(self.project.id))

    def test_predeclared_falsification_at_exact_threshold(self):
        self.assertEqual(classify([0], minimum=1, threshold=0), "refuted")
        self.assertEqual(classify([1, 0], minimum=2, threshold=0, allow_partial=True),
                         "partially_supported")

