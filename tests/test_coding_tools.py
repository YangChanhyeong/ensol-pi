import hashlib
import tempfile
import unittest
from pathlib import Path

from research_orchestrator.coding_tools import CodingTools, ToolRequest
from research_orchestrator.store import ResearchError


class CodingToolsTest(unittest.TestCase):
    def test_scoped_preview_and_intents(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = b"VALUE = 1\n"
            (root / "example.py").write_bytes(data)
            (root / "metrics.json").write_text('{"accuracy": 1}')
            (root / "outside").symlink_to("/etc/passwd")
            tools = CodingTools(root, permitted_paths=("example.py", "metrics.json"),
                                tests=("unit",), experiments=("baseline",))
            for request in (
                ToolRequest("read_file", {"path": "../outside"}),
                ToolRequest("read_file", {"path": "outside"}),
                ToolRequest("run_test", {"id": "unit", "argv": ["sh"]}),
            ):
                with self.assertRaises(ResearchError):
                    tools.handle(request)
            patch = tools.handle(ToolRequest("apply_patch", {
                "path": "example.py", "sha256": hashlib.sha256(data).hexdigest(),
                "old": "VALUE = 1", "new": "VALUE = 2",
            }))
            self.assertEqual(patch["disposition"], "review_only")
            self.assertIn("+VALUE = 2", patch["diff"])
            self.assertEqual((root / "example.py").read_bytes(), data)
            self.assertEqual(tools.handle(ToolRequest("run_test", {"id": "unit"}))["disposition"],
                             "controller_required")
            self.assertEqual(tools.handle(ToolRequest("read_metrics", {"path": "metrics.json"}))["metrics"],
                             {"accuracy": 1})
            self.assertEqual(tools.handle(ToolRequest("search_code", {"query": "VALUE"}))["matches"][0]["line"], 1)
            self.assertEqual(tools.handle(ToolRequest("list_files", {}))["files"], ["example.py", "metrics.json"])
            self.assertEqual(tools.handle(ToolRequest("get_gpu_status", {}))["registered"], ())
            self.assertEqual(tools.handle(ToolRequest("run_experiment", {"id": "baseline"}))["id"], "baseline")

