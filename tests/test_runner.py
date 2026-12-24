import asyncio
import fcntl
import os
import signal
import sys
import tempfile
import unittest
from pathlib import Path

from research_orchestrator import dag
from research_orchestrator.artifacts import collect, read_metrics
from research_orchestrator.files import write_json
from research_orchestrator.models import Task
from research_orchestrator.planning import approve, build
from research_orchestrator.providers import Router
from research_orchestrator.runner import LocalRunner, Receipt, attempt_path, identity_at, worker_active
from research_orchestrator.scheduler import Scheduler
from research_orchestrator.store import ResearchError, Store


class RunnerTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.store = Store(Path(tmp.name))
        self.project = self.store.create_project("오차 비교", "cpu_fixture")
        self.plan = asyncio.run(build(self.store, self.project.id, Router()))
        approve(self.store, self.project.id, 1)
        self.store.transition(self.project.id, "RUNNING")
        self.scheduler = Scheduler(self.store, self.plan)
        self.runner = LocalRunner(self.store, self.plan, self.scheduler)

    def test_cpu_fixture_measures_in_separate_process(self):
        async def scenario():
            for name, expected in (("baseline", 3.0), ("candidate", 0.0)):
                task = Task(name, name, "executor", expected=("metrics.json",))
                dag.register(self.store, self.plan, [task])
                dag.ready(self.store, self.plan)
                work = self.scheduler.reserve(task)
                self.scheduler.start(work, "local_cpu", False)
                handle = await self.runner.run(work)
                await handle.process.wait()
                receipt = self.runner.receipt(handle.path, work)
                self.assertIsInstance(receipt, Receipt)
                self.assertEqual(receipt.exit_code, 0)
                self.assertNotEqual(receipt.pid, os.getpid())
                items = collect(handle.path, task.expected, "cpu_fixture")
                self.assertEqual(read_metrics((handle.path / "metrics.json").read_bytes(),
                                              "cpu_fixture")["mae"], expected)
                self.scheduler.finish(work, ok=True, artifacts=items)
        asyncio.run(scenario())

    def test_attempt_directory_rejects_symlink_escape(self):
        task = Task("baseline", "baseline", "executor")
        dag.register(self.store, self.plan, [task])
        dag.ready(self.store, self.plan)
        work = self.scheduler.reserve(task)
        outside = self.store.root / "outside"
        outside.mkdir()
        base = self.store.project_path(self.project.id) / "experiments"
        (base / "v001-baseline").symlink_to(outside, target_is_directory=True)
        with self.assertRaises(ResearchError):
            attempt_path(self.store, self.plan, work)

    def test_cancel_verifies_identity_and_waits_for_guard_release(self):
        async def scenario():
            task = Task("baseline", "baseline", "executor")
            dag.register(self.store, self.plan, [task])
            dag.ready(self.store, self.plan)
            work = self.scheduler.reserve(task)
            path = attempt_path(self.store, self.plan, work)
            path.mkdir(parents=True)
            with (path / "worker.lock").open("wb") as guard:
                fcntl.flock(guard, fcntl.LOCK_EX)
                process = await asyncio.create_subprocess_exec(
                    sys.executable, "-c", "import time; time.sleep(30)", pass_fds=(guard.fileno(),)
                )
            try:
                os.kill(process.pid, signal.SIGSTOP)
                handle = {"attempt_id": work.id, "pid": process.pid, "process_start": "old-boot:1"}
                write_json(path / "handle.json", handle)
                self.assertFalse(await self.runner.cancel(path, work))
                self.assertTrue(worker_active(path))
                handle["process_start"] = identity_at(process.pid)
                write_json(path / "handle.json", handle)
                self.assertTrue(await self.runner.cancel(path, work))
                self.assertEqual(await process.wait(), -signal.SIGKILL)
                self.assertFalse(worker_active(path))
            finally:
                if process.returncode is None:
                    process.kill()
                    await process.wait()
        asyncio.run(scenario())

