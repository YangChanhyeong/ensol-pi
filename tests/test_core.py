import asyncio
import math
import tempfile
import unittest
from pathlib import Path

from research_orchestrator.artifacts import ArtifactError, collect, recheck
from research_orchestrator.models import Task, TaskResult
from research_orchestrator.providers import MockProvider, ProviderError, Router
from research_orchestrator.store import ResearchError, Store


class CoreTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.store = Store(self.root)
        self.project = self.store.create_project("예측 오차 비교")
        self.task = Task("baseline", "baseline", "executor", expected=("metrics.json",))

    def test_restart_replays_events(self):
        with self.assertRaises(ResearchError):
            self.store.transition(self.project.id, "RUNNING")
        self.store.transition(self.project.id, "PLANNING")
        reopened = Store(self.root)
        self.assertEqual(reopened.load(self.project.id).state, "PLANNING")
        self.assertEqual(reopened.replay(self.project.id), "PLANNING")

    def test_blank_topic_is_rejected(self):
        with self.assertRaises(ResearchError):
            self.store.create_project("  ")

    def test_attempt_artifacts_are_verified(self):
        first = self.root / "a1"
        first.mkdir()
        (first / "metrics.json").write_text('{"mae": 3, "origin": "mock"}')
        self.assertTrue(recheck(collect(first, self.task.expected, "mock")[0], first))
        second = self.root / "a2"
        second.mkdir()
        with self.assertRaises(ArtifactError):
            collect(second, self.task.expected, "mock")
        (second / "metrics.json").write_text('{"mae": NaN, "origin": "mock"}')
        with self.assertRaises(ArtifactError):
            collect(second, self.task.expected, "mock")
        item = collect(first, self.task.expected, "mock")[0]
        (first / "metrics.json").write_text('{"mae": 2, "origin": "mock"}')
        self.assertFalse(recheck(item, first))

    def test_artifact_cannot_be_a_symlink(self):
        outside = self.root / "metrics.json"
        outside.write_text('{"mae": 3, "origin": "mock"}')
        attempt = self.root / "attempt"
        attempt.mkdir()
        (attempt / "metrics.json").symlink_to(outside)
        with self.assertRaises(ArtifactError):
            collect(attempt, self.task.expected, "mock")

    def test_provider_swap_and_bad_output(self):
        first = asyncio.run(Router().dispatch(self.task, "a1", {}))
        second = asyncio.run(Router({"executor": "mock_alt"}).dispatch(self.task, "a2", {}))
        self.assertNotEqual(first.provider_id, second.provider_id)
        self.assertEqual(first.payload, second.payload)

        class LyingProvider(MockProvider):
            async def run(self, task, attempt_id, context):
                return TaskResult("other", attempt_id, self.id, {})

        router = Router(providers={"mock": LyingProvider()})
        with self.assertRaises(ProviderError):
            asyncio.run(router.dispatch(self.task, "a1", {}))

