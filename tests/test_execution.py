import asyncio
import subprocess
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from research_orchestrator import dag
from research_orchestrator.models import Task
from research_orchestrator.planning import approve, build
from research_orchestrator.providers import Router
from research_orchestrator.scheduler import Scheduler, Reservation
from research_orchestrator.store import ResearchError, Store
from research_orchestrator.worktree import prepare


class ExecutionTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.store = Store(self.root / "data")
        self.project = self.store.create_project("예측 모델 비교")
        self.plan = asyncio.run(build(
            self.store, self.project.id, Router(),
            budget={"concurrency": 2, "experiments": 1},
        ))
        self.approval = approve(self.store, self.project.id, 1)
        self.store.transition(self.project.id, "RUNNING")
        self.scheduler = Scheduler(self.store, self.plan)

    def test_dag_rejects_bad_input_atomically(self):
        for tasks in (
            [Task("a", "baseline", "executor", ("b",)), Task("b", "candidate", "executor", ("a",))],
            [Task("a", "baseline", "executor", ("missing",))],
            [Task("a", "baseline", "executor"), Task("a", "baseline", "executor")],
        ):
            with self.assertRaises(ResearchError):
                dag.register(self.store, self.plan, tasks)
        self.assertEqual(dag.rows(self.store, self.plan), [])

    def test_dag_dependency_and_error_propagation(self):
        baseline = Task("baseline", "baseline", "executor")
        candidate = Task("candidate", "candidate", "executor", ("baseline",))
        dag.register(self.store, self.plan, [baseline, candidate])
        self.assertEqual(dag.ready(self.store, self.plan), [baseline])
        work = self.scheduler.reserve(baseline)
        self.scheduler.finish(work, ok=False, reason="failure", retry=False)
        self.assertEqual(dag.ready(self.store, self.plan), [])
        self.assertEqual({r["id"]: r["state"] for r in dag.rows(self.store, self.plan)},
                         {"baseline": "FAILED", "candidate": "CANCELLED"})

    def test_two_claimants_one_experiment_slot(self):
        tasks = [Task("a", "baseline", "executor"), Task("b", "candidate", "executor")]
        dag.register(self.store, self.plan, tasks)
        dag.ready(self.store, self.plan)
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(self.scheduler.reserve, tasks))
        self.assertEqual(sum(isinstance(x, Reservation) for x in results), 1)
        self.assertEqual(self.scheduler.total()["experiments"], 1)

    def test_call_and_time_limits_block_reservations(self):
        for limits in ({"calls": 0}, {"seconds": 4.0}):
            project = self.store.create_project("limits")
            plan = asyncio.run(build(self.store, project.id, Router(), budget=limits))
            approve(self.store, project.id, 1)
            self.store.transition(project.id, "RUNNING")
            task = Task("baseline", "baseline", "executor")
            dag.register(self.store, plan, [task])
            dag.ready(self.store, plan)
            scheduler = Scheduler(self.store, plan)
            self.assertEqual(scheduler.reserve(task).reason, "budget_exhausted")
            self.assertEqual(scheduler.total(), {"experiments": 0, "calls": 0, "seconds": 0})

    def test_reapproval_keeps_cumulative_usage(self):
        first = Task("baseline", "baseline", "executor")
        dag.register(self.store, self.plan, [first])
        dag.ready(self.store, self.plan)
        work = self.scheduler.reserve(first)
        self.scheduler.start(work, "mock", True)
        self.scheduler.finish(work, ok=True, elapsed=0.01)
        self.store.transition(self.project.id, "ANALYZING")
        self.store.transition(self.project.id, "INCONCLUSIVE")
        next_plan = asyncio.run(build(
            self.store, self.project.id, Router(), budget={"experiments": 1}
        ))
        approve(self.store, self.project.id, 2)
        self.store.transition(self.project.id, "RUNNING")
        dag.register(self.store, next_plan, [first])
        dag.ready(self.store, next_plan)
        self.assertEqual(Scheduler(self.store, next_plan).reserve(first).reason, "budget_exhausted")

    def test_parallel_capacity_and_virtual_gpu_leases(self):
        tasks = [Task("a", "review", "reviewer", gpu_count=1),
                 Task("b", "review", "reviewer", gpu_count=1),
                 Task("c", "review", "reviewer")]
        dag.register(self.store, self.plan, tasks)
        dag.ready(self.store, self.plan)
        scheduler = Scheduler(self.store, self.plan, virtual_gpus=("test-gpu-0",))
        first = scheduler.reserve(tasks[0])
        self.assertEqual(first.gpus, ("test-gpu-0",))
        self.assertEqual(scheduler.reserve(tasks[1]).reason, "resource_busy")
        third = scheduler.reserve(tasks[2])
        self.assertEqual(third.gpus, ())
        scheduler.finish(first, ok=False, reason="unverified_exit", confirmed=False)
        self.assertEqual(scheduler.reserve(tasks[1]).reason, "concurrency_busy")
        scheduler.finish(first, ok=True, elapsed=0.01)
        self.assertIsInstance(scheduler.reserve(tasks[1]), Reservation)

    def test_worktree_is_detached_and_source_is_unchanged(self):
        source = self.root / "source"
        source.mkdir()
        subprocess.run(["git", "init", "-q", str(source)], check=True)
        (source / "data.txt").write_text("original")
        subprocess.run(["git", "-C", str(source), "add", "data.txt"], check=True)
        subprocess.run(
            ["git", "-C", str(source), "-c", "user.name=Fixture",
             "-c", "user.email=fixture@example.invalid", "commit", "-qm", "fixture"], check=True
        )
        commit = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
        project = self.store.project_path(self.project.id)
        first = prepare(source, project, "exp-one", commit)
        second = prepare(source, project, "exp-two", commit)
        (first / "data.txt").write_text("changed")
        self.assertEqual((second / "data.txt").read_text(), "original")
        self.assertEqual((source / "data.txt").read_text(), "original")
        self.assertEqual(subprocess.check_output(
            ["git", "-C", str(first), "branch", "--show-current"], text=True
        ).strip(), "")

