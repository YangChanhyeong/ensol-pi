import asyncio
import tempfile
import unittest
from pathlib import Path

from research_orchestrator.files import write_json
from research_orchestrator.planning import approve, build
from research_orchestrator.providers import Router
from research_orchestrator.report import render
from research_orchestrator.store import ResearchError, Store
from research_orchestrator.workflow import Workflow, status


def regression():
    return {
        "kind": "regression",
        "train": [{"x": [x], "y": x * 2} for x in (0, 1, 2)],
        "test": [{"x": [x], "y": x * 2} for x in (3, 4)],
    }


def classification():
    return {
        "kind": "classification",
        "train": [{"x": [0, 0], "y": 0}, {"x": [10, 0], "y": 1}, {"x": [11, 0], "y": 1}],
        "test": [{"x": [0, 0], "y": 1}],
    }


class DynamicTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.store = Store(self.root / "state")
        self.ref = self.root / "paper.md"
        self.ref.write_text("Holdout comparisons require a fixed preprocessing and split.")
        self.dataset = self.root / "data.json"
        write_json(self.dataset, regression())

    def plan(self, project, **kwargs):
        return asyncio.run(build(self.store, project.id, Router(), **kwargs))

    def test_mock_and_cpu_pipeline_in_dynamic_mode(self):
        project = self.store.create_project("Regression estimation", "local_llm")
        plan = self.plan(project, sources=[self.ref],
                         local_options={"provider": {"adapter": "mock"}, "dataset": self.dataset})
        self.assertFalse(plan.document["missing"])
        with self.assertRaisesRegex(ResearchError, "approve"):
            asyncio.run(Workflow(self.store).run(project.id))
        self.assertFalse(status(self.store, project.id)["attempts"])
        approve(self.store, project.id, 1)
        decision = asyncio.run(Workflow(self.store).run(project.id))
        self.assertEqual(decision["research_verdict"], "supported")
        tasks = status(self.store, project.id)["tasks"]
        self.assertTrue(any(row["id"] == "exp-r2-validate" and row["state"] == "COMPLETED" for row in tasks))
        report = render(self.store, project.id).read_text()
        self.assertIn("metrics.json", report)
        self.assertIn("supported", report)

    def test_missing_inputs_are_blocked(self):
        project = self.store.create_project("Needs literature", "local_llm")
        plan = self.plan(project, local_options={"provider": {"adapter": "mock_alt"}, "dataset": self.dataset})
        self.assertTrue(plan.document["missing"])
        self.assertEqual(self.store.load(project.id).state, "INCONCLUSIVE")
        with self.assertRaises(ResearchError):
            approve(self.store, project.id, 1)

    def test_replan_keeps_settings_and_requires_new_approval(self):
        project = self.store.create_project("Replan", "local_llm")
        original = self.plan(project, sources=[self.ref], budget={"experiments": 6, "calls": 24}, followup=False,
                             local_options={"provider": {"adapter": "mock_alt"}, "dataset": self.dataset})
        approve(self.store, project.id, 1)
        revised = self.plan(project, budget={"calls": 30})
        self.assertEqual(original.document["resources"], revised.document["resources"])
        self.assertEqual(original.document["references"], revised.document["references"])
        self.assertEqual(revised.document["budget"]["experiments"], 6)
        self.assertEqual(revised.document["budget"]["calls"], 30)
        for key in ("hypotheses", "question", "experiment_matrix", "evaluation"):
            self.assertEqual(revised.document[key], original.document[key])
        with self.store.connection() as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM planning_usage").fetchone()[0], 2)
        self.assertFalse(revised.document["followup"])
        with self.assertRaises(ResearchError):
            asyncio.run(Workflow(self.store).run(project.id))

    def test_experiment_budget_blocks_followup(self):
        project = self.store.create_project("No remaining experiment budget", "local_llm")
        self.plan(project, sources=[self.ref], budget={"experiments": 2},
                  local_options={"provider": {"adapter": "mock"}, "dataset": self.dataset})
        approve(self.store, project.id, 1)
        decision = asyncio.run(Workflow(self.store).run(project.id))
        self.assertEqual(decision["state"], "COMPLETED")
        self.assertEqual(decision["note"], "budget_exhausted")
        self.assertFalse(any(row["id"].startswith("exp-r2") for row in status(self.store, project.id)["tasks"]))

