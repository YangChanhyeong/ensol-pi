import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class CLITest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "data"
        self.cmd = [sys.executable, "-m", "research_orchestrator", "--root", str(self.root)]
        self.env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")}

    def cli(self, *args, error=False):
        process = subprocess.run([*self.cmd, *args], capture_output=True, text=True,
                                 env=self.env, timeout=15)
        if error:
            self.assertEqual(process.returncode, 2, process.stdout + process.stderr)
            return process.stderr
        self.assertEqual(process.returncode, 0, process.stdout + process.stderr)
        return json.loads(process.stdout)

    def test_both_modes_and_report_verification(self):
        projects = {}
        for mode in ("mock", "cpu_fixture"):
            pid = self.cli("init", "--topic", "선형 예측기의 오차", "--mode", mode)["id"]
            plan = self.cli("plan", pid, "--no-followup", "--concurrency", "2", "--planner", "mock_alt")
            self.assertIn("approve", self.cli("run", pid, error=True))
            self.cli("approve", pid, "--plan-version", "1", "--plan-hash", plan["digest"])
            result = self.cli("run", pid)
            self.assertEqual(result["state"], "COMPLETED")
            self.assertIsNone(result["research_verdict"])
            report = Path(self.cli("report", pid)["path"])
            markdown = report.read_text()
            self.assertIn("모의" if mode == "mock" else "CPU Fixture", markdown.splitlines()[0])
            for link in re.findall(r"\]\((\.\./[^)]+)\)", markdown):
                self.assertTrue(report.parent.joinpath(link).is_file(), link)
            snapshot = self.cli("status", pid)
            measurements = [row for row in snapshot["artifacts"] if row["name"] == "metrics.json"]
            projects[mode] = {row["attempt_id"] for row in measurements}
            self.assertEqual({row["origin"] for row in measurements}, {mode})
            (report.parent.parent / measurements[0]["path"]).write_text('{"mae": 99}')
            self.cli("report", pid)
            self.assertIn("산출물 검증 실패", report.read_text())
            self.assertNotIn("99", [line for line in report.read_text().splitlines() if line.startswith("|")])
            self.assertEqual(self.cli("status", pid)["attempts"], snapshot["attempts"])
        self.assertTrue(projects["mock"].isdisjoint(projects["cpu_fixture"]))

    def test_paused_resume_and_cancel_from_cli(self):
        pid = self.cli("init", "--topic", "중단 테스트")["id"]
        self.cli("plan", pid, "--no-followup")
        self.cli("approve", pid, "--plan-version", "1")
        self.assertEqual(self.cli("stop", pid)["state"], "PAUSED")
        self.assertIn("resume", self.cli("run", pid, error=True))
        self.assertEqual(self.cli("resume", pid)["state"], "COMPLETED")
        other = self.cli("init", "--topic", "취소 테스트")["id"]
        self.assertEqual(self.cli("stop", other, "--cancel")["state"], "CANCELLED")
        self.cli("resume", other, error=True)

    def test_insufficient_sources_produce_report(self):
        pid = self.cli("init", "--topic", "자료 부족")["id"]
        plan = self.cli("plan", pid, "--require-evidence", "--reference-url", "https://example.invalid/a")
        self.assertTrue(plan["document"]["missing"])
        self.cli("approve", pid, "--plan-version", "1", error=True)
        path = self.cli("report", pid)["path"]
        self.assertIn("미확인", Path(path).read_text())

