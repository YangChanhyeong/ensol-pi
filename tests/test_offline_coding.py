import json
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from research_orchestrator import coding
from research_orchestrator.store import ResearchError


ROOT = Path(__file__).resolve().parents[1]


class CodingTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.home = Path(temp.name).resolve()
        self.target = self.home / "project"
        self.target.mkdir()
        (self.target / "model.py").write_text("def f(x): return x - 1")
        (self.target / "secret.py").write_text("not_for_the_model = True")
        (self.target / "test.py").write_text(
            "from pathlib import Path\n"
            "assert not Path('/code/secret.py').exists()\n"
            "assert not Path('/etc/passwd').exists()\n"
            "from model import f\nassert f(2) == 3\n"
        )

    def test_file_allowlist(self):
        (self.target / "link.py").symlink_to(self.target / "secret.py")
        (self.target / ".hidden.py").touch()
        (self.target / "data.pt").touch()
        self.assertEqual(set(coding.list_sources(self.target)), {"model.py", "secret.py", "test.py"})
        for path in ("link.py", ".hidden.py", "../foo.py", "data.pt", "/tmp/a.py"):
            with self.subTest(path=path), self.assertRaises(ResearchError):
                coding.snapshot(self.target, {path})

    def test_permissions_and_revision(self):
        source = {"model.py": "x = 1\nx = 1\ny = 2\n"}
        session = coding.Session(source, [], None, 1024)
        read = {"action": "read", "path": "model.py"}
        change = {"action": "replace", "path": "model.py", "old": "y = 2", "new": "y = 3"}
        for action in (change, {"action": "check"}, {"action": "shell"}, dict(read, path="test.py")):
            with self.assertRaises(ValueError):
                session.act(action)
        session = coding.Session(source, ["model.py"], None, 1024)
        with self.assertRaisesRegex(ValueError, "Read"):
            session.act(change)
        session.act(read)
        with self.assertRaisesRegex(ValueError, "exactly once"):
            session.act(dict(change, old="x = 1"))
        session.act(change)
        with self.assertRaisesRegex(ValueError, "Read"):
            session.act(dict(change, old="y = 3", new="y = 5"))
        with self.assertRaisesRegex(ValueError, "check"):
            session.act({"action": "done", "summary": "premature"})
        self.assertIn("y = 2", source["model.py"])

    def launch(self, actions, *argv):
        contexts = []
        replies = iter(actions)

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                contexts.append(json.loads(req["messages"][-1]["content"]))
                action = next(replies, {"action": "done", "summary": "unexpected request"})
                payload = json.dumps({"choices": [{"message": {"content": json.dumps(action)}}]}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *args):
                pass

        server = HTTPServer(("127.0.0.1", 0), Handler)
        worker = threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True)
        worker.start()
        self.addCleanup(server.server_close)
        self.addCleanup(worker.join, 1)
        self.addCleanup(server.shutdown)
        config = self.home / "mock.json"
        config.write_text(json.dumps({"base_url": f"http://127.0.0.1:{server.server_port}/v1",
                                      "endpoint_kind": "test_server"}))
        result = subprocess.run(
            [sys.executable, "-I", "-S", "-B", str(ROOT / "kit.py"), *argv,
             "--root", str(self.target), "--provider-config", str(config), "--out", str(self.home / "out"),
             "--task", "inspect", "--steps", str(len(actions))],
            cwd=self.home, capture_output=True, text=True, timeout=40,
        )
        self.assertNotIn("not_for_the_model", json.dumps(contexts))
        self.assertNotIn("secret.py", contexts[0]["files"])
        return result, next((self.home / "out").iterdir()), contexts

    def test_read_only_loop(self):
        result, folder, contexts = self.launch([
            {"action": "search", "query": "def f"}, {"action": "read", "path": "model.py"},
            {"action": "done", "summary": "model.py:1 에서 1을 뺍니다."},
        ], "review", "--read", "model.py")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("model.py:1", (folder / "summary.md").read_text())
        self.assertFalse((folder / "changes.patch").exists())
        self.assertEqual(contexts[1]["recent"][0]["result"]["matches"][0][1], 1)

    def test_budget_failure_produces_no_patch(self):
        result, folder, _ = self.launch([{"action": "done", "summary": "no work"}],
                                        "edit", "--edit", "model.py")
        self.assertEqual(result.returncode, 1)
        self.assertEqual(json.loads((folder / "session.json").read_text())["state"], "FAILED")
        self.assertFalse((folder / "changes.patch").exists())

    @unittest.skipUnless(shutil.which("bwrap") and shutil.which("git"), "requires Bubblewrap and Git")
    def test_patch_after_failed_test_and_repair(self):
        result, folder, contexts = self.launch([
            {"action": "read", "path": "model.py"},
            {"action": "replace", "path": "model.py", "old": "x - 1", "new": "x + 2"},
            {"action": "check"}, {"action": "done", "summary": "premature"},
            {"action": "read", "path": "model.py"},
            {"action": "replace", "path": "model.py", "old": "x + 2", "new": "x + 1"},
            {"action": "check"}, {"action": "done", "summary": "fixed"},
        ], "edit", "--edit", "model.py", "--test", "test.py")
        self.assertEqual(result.returncode, 0, (result.stderr, contexts[-1]))
        self.assertIn("AssertionError", contexts[3]["recent"][-1]["result"]["log"])
        self.assertTrue(contexts[-1]["checked"])
        self.assertEqual((self.target / "model.py").read_text(), "def f(x): return x - 1")
        patch = folder / "changes.patch"
        subprocess.run(["git", "apply", "--check", str(patch)], cwd=self.target, check=True)
        self.assertIn("+def f(x): return x + 1", patch.read_text())
