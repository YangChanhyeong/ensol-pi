import asyncio
import fcntl
import os
import tempfile
import unittest
from pathlib import Path

from research_orchestrator import dag
from research_orchestrator.models import Task
from research_orchestrator.planning import approve, build
from research_orchestrator.providers import MockProvider, Router
from research_orchestrator.runner import attempt_path
from research_orchestrator.scheduler import Scheduler
from research_orchestrator.store import ResearchError, Store
from research_orchestrator.workflow import Workflow, status


class WorkflowTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.store = Store(Path(tmp.name))

    def project(self, mode="mock", router=None, **options):
        project = self.store.create_project("선형 모델 비교", mode)
        router = router or Router()
        plan = asyncio.run(build(self.store, project.id, router, **options))
        return project, plan, Workflow(self.store, router)

    def test_approval_required_and_followup_uses_a_second_round(self):
        project, plan, engine = self.project()
        with self.assertRaises(ResearchError):
            asyncio.run(engine.run(project.id))
        self.assertEqual(status(self.store, project.id)["attempts"], [])
        approve(self.store, project.id, 1)
        decision = asyncio.run(engine.run(project.id))
        self.assertEqual(decision["reason"], "simulation_finished")
        self.assertIsNone(decision["research_verdict"])
        tasks = status(self.store, project.id)["tasks"]
        self.assertTrue(any(t["round_id"] == 2 and t["state"] == "COMPLETED" for t in tasks))

    def test_cpu_mode_is_measured_but_makes_no_research_claim(self):
        project, plan, engine = self.project("cpu_fixture")
        approve(self.store, project.id, 1)
        decision = asyncio.run(engine.run(project.id))
        self.assertEqual(decision["reason"], "fixture_finished")
        self.assertIsNone(decision["research_verdict"])
        self.assertEqual(decision["comparison"]["improvement"], 3.0)

    def test_budget_exhausted_blocks_required_measurements(self):
        project, plan, engine = self.project(budget={"experiments": 1})
        approve(self.store, project.id, 1)
        decision = asyncio.run(engine.run(project.id))
        self.assertEqual(decision["reason"], "budget_exhausted")
        self.assertEqual(self.store.load(project.id).state, "INCONCLUSIVE")

    def test_unconfirmed_launch_cannot_be_duplicated(self):
        project, plan, engine = self.project("cpu_fixture")
        approve(self.store, project.id, 1)
        self.store.transition(project.id, "RUNNING")
        baseline = engine.initial_tasks(plan)[0]
        dag.register(self.store, plan, [baseline])
        dag.ready(self.store, plan)
        scheduler = Scheduler(self.store, plan)
        work = scheduler.reserve(baseline)
        scheduler.start(work, "local_cpu", False)
        directory = attempt_path(self.store, plan, work)
        directory.mkdir(parents=True)
        with (directory / "worker.lock").open("wb") as live:
            fcntl.flock(live, fcntl.LOCK_EX)
            result = asyncio.run(engine.run(project.id, resume=True))
            self.assertEqual(result["reason"], "interrupted_unconfirmed")
            self.assertEqual(len(status(self.store, project.id)["attempts"]), 1)
            self.assertEqual(status(self.store, project.id)["attempts"][0]["state"], "INTERRUPTED")
        result = asyncio.run(engine.run(project.id, resume=True))
        self.assertEqual(result["reason"], "fixture_finished")
        self.assertEqual(sum(row["task_id"] == "baseline" for row in status(self.store, project.id)["attempts"]), 2)

    def test_timeout_and_retry_limit(self):
        class SlowMock(MockProvider):
            async def run(self, task, attempt_id, context):
                if task.is_experiment:
                    await asyncio.sleep(1)
                return await super().run(task, attempt_id, context)

        project, _, engine = self.project(
            router=Router(providers={"mock": SlowMock()}),
            budget={"task_timeout": 0.1},
        )
        approve(self.store, project.id, 1)
        result = asyncio.run(engine.run(project.id))
        self.assertEqual(result["reason"], "task_failed")
        attempts = status(self.store, project.id)["attempts"]
        self.assertEqual([item["reason"] for item in attempts if item["task_id"] == "baseline"],
                         ["timeout", "timeout"])

