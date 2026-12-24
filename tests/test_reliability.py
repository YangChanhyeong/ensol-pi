import asyncio
import sqlite3
import tempfile
import unittest
from importlib.resources import files
from pathlib import Path
from unittest.mock import patch

from research_orchestrator.files import decode, write_json
from research_orchestrator.local_planning import router_for
from research_orchestrator.planning import approve, build
from research_orchestrator.providers import MockProvider, ProviderError, Router
from research_orchestrator.provider_usage import SCHEMA as V2_SCHEMA
from research_orchestrator.research_schema import mock_payload, validate_plan
from research_orchestrator.report import render
from research_orchestrator.store import ResearchError, Store
from research_orchestrator.workflow import Workflow, status


def data(three_splits=True):
    rows = {
        "kind": "regression",
        "train": [{"x": [i, 9-i], "y": 2*i} for i in (0, 1, 2, 3)],
        "test": [{"x": [4, -20], "y": 8}, {"x": [5, -40], "y": 10}],
    }
    if three_splits:
        rows["validation"] = [{"x": [4, 8], "y": 8}, {"x": [5, 9], "y": 10}]
    return rows


class DistinctHypotheses(MockProvider):
    def __init__(self, followup=None):
        super().__init__()
        self.followup = followup
        self.contexts = []

    async def run(self, task, attempt_id, context):
        self.contexts.append((task.role, context))
        result = await super().run(task, attempt_id, context)
        if task.role == "planner":
            hypothesis = result.payload["hypotheses"][0]
            experiment = result.payload["experiments"][-1]
            result.payload["hypotheses"].append({
                **hypothesis, "id": "weak", "statement": "The second feature improves the metric.",
                "candidate_experiment_ids": ["weak_candidate"],
            })
            result.payload["experiments"].append({
                **experiment, "id": "weak_candidate", "features": [1],
            })
        if task.role == "evaluator":
            result.payload.update(action="conclude", rationale="Comparison is recorded.", experiment=None)
            if self.followup and context["round"] == 1:
                result.payload.update(action="validate", experiment={
                    "parent": "candidate", "strategy": "linear_ols", "features": [0],
                    "hypothesis_ids": [self.followup],
                })
        return result


class ReliabilityTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.store = Store(self.root / "state")
        self.ref = self.root / "source.md"
        self.ref.write_text("Single-feature behavior is assessed on held-out examples.")
        self.dataset = self.root / "set.json"

    def plan(self, three=True, **kwargs):
        write_json(self.dataset, data(three))
        project = self.store.create_project("Independent hypotheses", "local_llm")
        return project, asyncio.run(build(
            self.store, project.id, Router(), sources=[self.ref],
            local_options={"provider": {"adapter": "mock"}, "dataset": self.dataset}, **kwargs,
        ))

    def test_mock_research_with_validation_and_final_test(self):
        project, plan = self.plan(budget={"experiments": 6})
        self.assertEqual(plan.document["hypotheses"][0]["baseline_experiment_id"], "baseline")
        self.assertEqual(plan.document["hypotheses"][0]["candidate_experiment_ids"], ["candidate"])
        approve(self.store, project.id, 1)
        result = asyncio.run(Workflow(self.store).run(project.id))
        self.assertEqual(result["state"], "COMPLETED")
        attempts = status(self.store, project.id)["attempts"]
        self.assertEqual(sum(row["experiments"] for row in attempts), 5)
        proj_dir = self.store.project_path(project.id)
        for artifact in status(self.store, project.id)["artifacts"]:
            if artifact["name"] != "metrics.json":
                continue
            parent = (proj_dir / artifact["path"]).parent
            sample = decode((parent / "dataset.json").read_bytes())
            source = data()
            self.assertNotIn("test", sample)
            self.assertEqual(sample["evaluation"], source[
                "test" if "-final-" in artifact["path"] else "validation"
            ])
        markdown = render(self.store, project.id).read_text()
        self.assertIn("Validation", markdown)
        self.assertIn("Final test", markdown)

    def test_reporter_only_resume(self):
        project, plan = self.plan(budget={"experiments": 6})
        approve(self.store, project.id, 1)

        class FlakyReporter(MockProvider):
            failed = False

            async def run(self, task, attempt_id, context):
                if task.role == "reporter" and not self.failed:
                    self.failed = True
                    raise ProviderError("reporter transport unavailable")
                return await super().run(task, attempt_id, context)

        router = Router(router_for(plan.document["resources"]["provider"]).roles,
                        {"mock": FlakyReporter()})
        engine = Workflow(self.store, router)
        partial = asyncio.run(engine.run(project.id))
        self.assertEqual(partial["state"], "PARTIAL")
        self.assertEqual(partial["reason"], "reporter_failed")
        self.assertEqual(partial["hypotheses"][0]["verdict"], "supported")
        self.assertTrue(partial["final_test"])
        before = status(self.store, project.id)["attempts"]
        done = asyncio.run(engine.run(project.id, resume=True))
        self.assertEqual(done["state"], "COMPLETED")
        extra = status(self.store, project.id)["attempts"][len(before):]
        self.assertEqual([item["task_id"] for item in extra], ["report-notes"])
        self.assertEqual(done["final_test"], partial["final_test"])

    def test_same_metric_has_independent_hypothesis_evidence(self):
        provider = DistinctHypotheses(followup="h1")
        roles = router_for({"adapter": "mock"}).roles
        router = Router(roles, {"mock": provider})
        with patch("research_orchestrator.local_planning.router_for", return_value=router):
            project, _ = self.plan(budget={"experiments": 8})
            approve(self.store, project.id, 1)
            done = asyncio.run(Workflow(self.store, router).run(project.id))
        items = {row["id"]: row for row in done["hypotheses"]}
        self.assertEqual(done["state"], "COMPLETED")
        self.assertEqual(items["h1"]["verdict"], "supported")
        self.assertEqual(items["weak"]["verdict"], "refuted")
        self.assertEqual([row["experiment"] for row in items["h1"]["evidence"]], ["candidate"])
        self.assertEqual([row["experiment"] for row in items["weak"]["evidence"]], ["weak_candidate"])
        second = next(context for role, context in provider.contexts
                      if role == "evaluator" and context["round"] == 2)
        followed = next(row for row in second["results"] if row["parent"] == "candidate")
        self.assertEqual(followed["hypothesis_ids"], ["h1"])
        self.assertNotIn("final_test_results", second)
        self.assertTrue(all(row["partition"] == "validation" for row in second["results"]))
        report = next(context for role, context in provider.contexts if role == "reporter")
        self.assertTrue(report["final_test_results"])
        self.assertTrue(all(row["partition"] == "test" for row in report["final_test_results"]))
        self.assertIn(r"weak\_candidate", render(self.store, project.id).read_text())

    def test_unapproved_hypothesis_expansion_is_refused(self):
        provider = DistinctHypotheses(followup="weak")
        router = Router(router_for({"adapter": "mock"}).roles, {"mock": provider})
        with patch("research_orchestrator.local_planning.router_for", return_value=router):
            project, _ = self.plan()
            approve(self.store, project.id, 1)
            result = asyncio.run(Workflow(self.store, router).run(project.id))
        self.assertEqual(result["state"], "AWAITING_APPROVAL")
        self.assertEqual(result["reason"], "hypothesis_mapping_outside_approval")
        self.assertFalse(any(row["round_id"] > 1 for row in status(self.store, project.id)["tasks"]))

    def test_invalid_baseline_and_candidate_ids_fail_schema(self):
        context = {"schema_revision": 2, "topic": "Task", "dataset": {"id": "fixture", "kind": "regression", "width": 1}}
        for key, invalid in (("baseline_experiment_id", "candidate"), ("candidate_experiment_ids", ["unknown"])):
            plan = mock_payload("planner", context)
            plan["hypotheses"][0][key] = invalid
            with self.assertRaisesRegex(ProviderError, "experiment ID"):
                validate_plan(plan, context)

    def test_final_test_respects_experiment_budget(self):
        project, _ = self.plan(budget={"experiments": 2})
        approve(self.store, project.id, 1)
        result = asyncio.run(Workflow(self.store).run(project.id))
        self.assertEqual(result["state"], "PARTIAL")
        self.assertEqual(result["reason"], "final_evaluation_budget_exhausted")
        self.assertFalse(result["final_test"])
        self.assertEqual(sum(row["experiments"] for row in status(self.store, project.id)["attempts"]), 2)

    def test_reporter_manual_resume_cannot_exceed_approved_retry_count(self):
        project, plan = self.plan(three=False, budget={"retry_limit": 0})
        approve(self.store, project.id, 1)

        class UnavailableReporter(MockProvider):
            async def run(self, task, attempt_id, context):
                if task.role == "reporter":
                    raise ProviderError("Reporter is unavailable")
                return await super().run(task, attempt_id, context)

        router = Router(router_for(plan.document["resources"]["provider"]).roles,
                        {"mock": UnavailableReporter()})
        engine = Workflow(self.store, router)
        result = asyncio.run(engine.run(project.id))
        self.assertEqual(result["reason"], "reporter_failed")
        before = status(self.store, project.id)
        with self.assertRaisesRegex(ResearchError, "retry limit"):
            asyncio.run(engine.run(project.id, resume=True))
        self.assertEqual(status(self.store, project.id)["attempts"], before["attempts"])

    def test_sqlite_migrates_legacy_schema_without_rewriting_project_state(self):
        schema = files("research_orchestrator").joinpath("schema.sql").read_text()
        for version in (1, 2):
            root = self.root / f"legacy-{version}"
            path = root / "storage" / "state.db"
            path.parent.mkdir(parents=True)
            project_id = f"{version:032x}"
            with sqlite3.connect(path) as db:
                db.executescript(schema)
                if version == 2:
                    db.execute(V2_SCHEMA)
                    db.execute("PRAGMA user_version=2")
                db.execute("""INSERT INTO projects(id,topic,mode,state,created_at)
                              VALUES(?,?,'mock','NEW','2026-01-01')""", (project_id, "preserve"))
            migrated = Store(root)
            self.assertEqual(migrated.load(project_id).topic, "preserve")
            with migrated.connection() as db:
                self.assertEqual(db.execute("PRAGMA user_version").fetchone()[0], 4)
                self.assertEqual(db.execute("SELECT COUNT(*) FROM model_calls").fetchone()[0], 0)

