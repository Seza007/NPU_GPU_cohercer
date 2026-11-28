"""The gate's cloud request body must be a plain OpenAI chat-completions request.

Synthetic data only. The wire test talks to a localhost fake server; the
injected-post test never opens a socket. The default ``api.example.invalid``
endpoint is never contacted because every test supplies its own base_url.
"""

from __future__ import annotations

import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from common.config import load
from common.schemas import ModVerdict, OutboundRequest
from gate.cloud import CloudClient
from gate.pipeline import run as run_pipeline


ROOT = Path(__file__).resolve().parents[2]
KEY_ENV = "SYNTHETIC_CLOUD_KEY_FOR_TEST"
KEY_VALUE = "synthetic-key-only"
OPENAI_CHAT_ROLES = {"system", "developer", "user", "assistant", "tool"}


def _config(base_url: str) -> dict:
    cfg = load(ROOT / "common" / "config.toml")
    cfg["cloud"] = {"base_url": base_url, "model": "synthetic-cloud", "api_key_env": KEY_ENV}
    return cfg


def _request() -> OutboundRequest:
    return OutboundRequest(
        problem_class="debugging",
        abstract_setup="A generic synthetic service has a bounded queue.",
        question="How should retries remain bounded?",
        constraints=["Keep retry state bounded.", "Prefer fixed budgets."],
    ).validate()


def _approved_via_pipeline(cloud):
    """Drive the real pipeline so ``cloud`` receives a genuine ApprovedRequest."""
    return run_pipeline(
        _request(),
        mod=lambda _request: ModVerdict(leaky=False, suspect_spans=[], rewrite=None),
        approve=lambda _request: True,
        cloud=cloud,
        denylist=[],
        audit=lambda *_args, **_kwargs: None,
    )


class CloudRequestShapeTests(unittest.TestCase):
    def _capture_injected(self, base_url: str):
        captured: dict = {}

        def post(url, headers, body, timeout=60.0):
            del timeout
            captured.update(url=url, headers=headers, body=body)
            return {"choices": [{"message": {"content": "synthetic advice"}}]}

        cfg = _config(base_url)
        client = CloudClient(config=cfg, post=post, env={KEY_ENV: KEY_VALUE})
        result = _approved_via_pipeline(client.send)
        self.assertEqual(result.status, "sent")
        return captured, cfg

    def test_body_has_exactly_the_openai_chat_completion_fields(self):
        captured, cfg = self._capture_injected("https://cloud.synthetic.invalid/v1")
        body = captured["body"]

        self.assertEqual(set(body), {"model", "messages"})
        self.assertEqual(body["model"], cfg["cloud"]["model"])
        self.assertIsInstance(body["messages"], list)
        self.assertEqual(len(body["messages"]), 1)

        message = body["messages"][0]
        self.assertEqual(set(message), {"role", "content"})
        self.assertIn(message["role"], OPENAI_CHAT_ROLES)
        self.assertEqual(message["role"], "user")
        self.assertIsInstance(message["content"], str)
        self.assertTrue(message["content"].strip())

        # The whole body must survive a JSON round trip unchanged.
        self.assertEqual(json.loads(json.dumps(body)), body)

    def test_content_carries_only_the_sanitized_request_fields(self):
        captured, _cfg = self._capture_injected("https://cloud.synthetic.invalid/v1")
        content = captured["body"]["messages"][0]["content"]

        self.assertIn("Problem class: debugging", content)
        self.assertIn("Setup: A generic synthetic service has a bounded queue.", content)
        self.assertIn("Question: How should retries remain bounded?", content)
        self.assertIn("- Keep retry state bounded.", content)
        self.assertIn("- Prefer fixed budgets.", content)
        # The prompt template itself is fixed; nothing else is interpolated.
        self.assertTrue(content.startswith("You are a helpful technical advisor."))
        self.assertEqual(content.count("Problem class:"), 1)
        self.assertEqual(content.count("Question:"), 1)

    def test_endpoint_is_base_url_plus_chat_completions_with_bearer_auth(self):
        captured, _cfg = self._capture_injected("https://cloud.synthetic.invalid/v1")
        self.assertEqual(captured["url"], "https://cloud.synthetic.invalid/v1/chat/completions")
        self.assertEqual(captured["headers"]["Authorization"], f"Bearer {KEY_VALUE}")
        self.assertEqual(captured["headers"]["Content-Type"], "application/json")

        trailing, _cfg = self._capture_injected("https://cloud.synthetic.invalid/v1/")
        self.assertEqual(trailing["url"], "https://cloud.synthetic.invalid/v1/chat/completions")

    def test_localhost_wire_bytes_match_the_injected_body_and_return_the_response(self):
        response = {
            "id": "synthetic-1",
            "object": "chat.completion",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "synthetic advice"}}],
        }
        seen: dict = {}

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802 - required BaseHTTPRequestHandler name
                length = int(self.headers.get("Content-Length", "0"))
                seen["path"] = self.path
                seen["auth"] = self.headers.get("Authorization")
                seen["content_type"] = self.headers.get("Content-Type")
                seen["body"] = json.loads(self.rfile.read(length))
                data = json.dumps(response).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, _format, *_args):
                pass

        try:
            server = HTTPServer(("127.0.0.1", 0), Handler)
        except PermissionError:
            self.skipTest("sandbox forbids local binds; injected-post test still covers the body")

        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            base_url = f"http://127.0.0.1:{server.server_port}/v1"
            cfg = _config(base_url)
            client = CloudClient(config=cfg, env={KEY_ENV: KEY_VALUE})
            approved_holder: list = []
            result = _approved_via_pipeline(lambda approved: approved_holder.append(approved) or {"captured": True})
            self.assertEqual(result.status, "sent")
            self.assertEqual(len(approved_holder), 1)

            returned = client.send(approved_holder[0])
        finally:
            server.shutdown()
            thread.join(timeout=5)
            server.server_close()

        self.assertEqual(seen["path"], "/v1/chat/completions")
        self.assertEqual(seen["auth"], f"Bearer {KEY_VALUE}")
        self.assertEqual(seen["content_type"], "application/json")
        self.assertEqual(set(seen["body"]), {"model", "messages"})
        self.assertEqual(seen["body"]["model"], "synthetic-cloud")
        self.assertEqual(seen["body"]["messages"][0]["role"], "user")
        self.assertEqual(returned, {"raw": response})


if __name__ == "__main__":
    unittest.main()
