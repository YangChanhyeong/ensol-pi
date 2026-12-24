import asyncio
import json
import socket
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from research_orchestrator.models import Task
from research_orchestrator.providers import ProviderError, Router
from research_orchestrator.vllm import VLLMConfig, VLLMProvider


class HTTPTest(unittest.TestCase):
    def setUp(self):
        self.received = []
        self.delay = 0
        self.reply = {"choices": [{"message": {"content": json.dumps({
            "question": "What is measurable?", "hypothesis": "A reduces error."
        }), "reasoning_content": "hidden"}}], "usage": {"prompt_tokens": 42, "completion_tokens": 10}}
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                owner.received.append((self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
                data = json.dumps(owner.reply).encode()
                if owner.delay:
                    time.sleep(owner.delay)
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                try:
                    self.wfile.write(data)
                except BrokenPipeError:
                    pass

            def log_message(self, *args):
                pass

        try:
            self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        except PermissionError:
            self.skipTest("loopback sockets are disabled in this shell")
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.thread.join, 2)
        self.addCleanup(self.server.shutdown)
        self.config = VLLMConfig(base_url=f"http://127.0.0.1:{self.server.server_port}/v1")

    def test_http_provider_preserves_validated_envelope_and_usage(self):
        provider = VLLMProvider(self.config)
        router = Router({"planner": "vllm"}, providers={"vllm": provider})
        result = asyncio.run(router.dispatch(Task("plan", "planning", "planner"), "1", {"topic": "A"}))
        self.assertFalse(result.is_mock)
        self.assertEqual(result.token_usage["total_tokens"], 52)
        path, request = self.received[0]
        self.assertEqual(path, "/v1/chat/completions")
        self.assertEqual(request["model"], "Qwen3.8-27B")
        self.assertIsInstance(request["messages"][0]["content"], str)

    def test_invalid_json_in_content(self):
        self.reply["choices"][0]["message"]["content"] = "{broken"
        with self.assertRaisesRegex(ProviderError, "JSON"):
            asyncio.run(VLLMProvider(self.config).run(Task("p", "planning", "planner"), "1", {}))

    def test_external_config_is_rejected(self):
        for url in ("https://example.com/v1", "http://192.168.1.1/v1", "http://127.0.0.1@evil.invalid/v1"):
            with self.assertRaises(ProviderError):
                VLLMConfig(base_url=url)

    def test_transport_timeout_and_connection_refusal(self):
        self.delay = 0.35
        config = VLLMConfig(base_url=self.config.base_url, timeout=0.05)
        with self.assertRaisesRegex(ProviderError, "timed out"):
            asyncio.run(VLLMProvider(config).run(Task("p", "planning", "planner"), "1", {}))
        with socket.socket() as reserved:
            reserved.bind(("127.0.0.1", 0))
            config = VLLMConfig(base_url=f"http://127.0.0.1:{reserved.getsockname()[1]}/v1")
            with self.assertRaisesRegex(ProviderError, "connection failed"):
                asyncio.run(VLLMProvider(config).run(Task("p", "planning", "planner"), "1", {}))

