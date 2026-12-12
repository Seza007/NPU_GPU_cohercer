"""Tests for the WP-L2a agent-trace replay (``bench/v3/moe/agent_trace/replay.py``).

A local ``http.server`` stub answers the requests, so no model, GPU, or external
network is involved.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

GGML_XDNA_ROOT = Path(__file__).resolve().parents[2]
REPLAY_SCRIPT = GGML_XDNA_ROOT / "bench" / "v3" / "moe" / "agent_trace" / "replay.py"
SAMPLE_TRACE = REPLAY_SCRIPT.parent / "sample_trace.jsonl"


def _load_replay():
    name = "agent_trace_replay"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, REPLAY_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {REPLAY_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _timings_response(
    prompt_n: int = 10, predicted_n: int = 20, draft_n: int = 5, accepted: int = 3
) -> dict:
    return {
        "content": "ok",
        "stop": True,
        "timings": {
            "prompt_n": prompt_n,
            "prompt_ms": 100.0,
            "predicted_n": predicted_n,
            "predicted_ms": 1000.0,
            "predicted_per_token_ms": 50.0,
            "predicted_per_second": 20.0,
            "draft_n": draft_n,
            "draft_n_accepted": accepted,
        },
    }


class _StubServer:
    """Tiny llama-server stand-in that records request bodies."""

    def __init__(self, responder=None):
        self.requests: list[dict] = []
        self.responder = responder or (lambda path, body: (200, _timings_response()))
        outer = self

        class _Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802 (http.server API)
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length else b"{}"
                try:
                    body = json.loads(raw)
                except json.JSONDecodeError:
                    body = {"_raw": raw.decode("utf-8", "replace")}
                outer.requests.append({"path": self.path, "body": body})
                status, payload = outer.responder(self.path, body)
                data = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, format, *args) -> None:  # noqa: A002
                pass

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        self.base_url = f"http://127.0.0.1:{self._httpd.server_address[1]}"

    def close(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=5)


class _Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.replay = _load_replay()

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def _write_trace(self, entries: list[dict], name: str = "trace.jsonl") -> Path:
        path = self.tmp / name
        path.write_text("\n".join(json.dumps(entry) for entry in entries) + "\n", encoding="utf-8")
        return path

    def _run(self, argv: list[str]) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = self.replay.main(argv)
        return rc, out.getvalue(), err.getvalue()


class SampleTraceTests(_Base):
    def test_sample_trace_is_valid_jsonl(self) -> None:
        entries = self.replay.load_trace(SAMPLE_TRACE)
        self.assertGreaterEqual(len(entries), 3)
        ids = [entry.get("id") for entry in entries]
        self.assertEqual(len(ids), len(set(ids)))
        for entry in entries:
            self.assertIn("messages", entry)
            self.assertTrue(entry["messages"])


class DryRunTests(_Base):
    def test_dry_run_prints_requests_without_network(self) -> None:
        server = _StubServer()
        self.addCleanup(server.close)
        trace = self._write_trace(
            [{"id": "one", "messages": [{"role": "user", "content": "hello"}]}]
        )
        rc, out, err = self._run([
            "--trace", str(trace), "--base-url", server.base_url, "--dry-run",
            "--endpoint", "chat", "--n-predict", "32", "--seed", "7",
        ])
        self.assertEqual(rc, 0, err)
        self.assertEqual(server.requests, [])
        result = json.loads(out)
        self.assertTrue(result["dry_run"])
        self.assertEqual(result["endpoint"], server.base_url + "/v1/chat/completions")
        body = result["requests"][0]["body"]
        self.assertEqual(body["temperature"], 0.0)
        self.assertEqual(body["seed"], 7)
        self.assertEqual(body["max_tokens"], 32)
        self.assertFalse(body["stream"])
        self.assertEqual(body["messages"][0]["content"], "hello")


class ReplayTests(_Base):
    def test_reports_per_request_and_aggregate(self) -> None:
        server = _StubServer()
        self.addCleanup(server.close)
        trace = self._write_trace(
            [{"id": "one", "messages": [{"role": "user", "content": "hi"}]}]
        )
        output = self.tmp / "result.json"
        rc, out, err = self._run([
            "--trace", str(trace), "--base-url", server.base_url, "--output", str(output),
        ])
        self.assertEqual(rc, 0, err)
        self.assertEqual(len(server.requests), 1)
        self.assertEqual(server.requests[0]["path"], "/v1/chat/completions")

        result = json.loads(output.read_text(encoding="utf-8"))
        row = result["requests"][0]
        self.assertEqual(row["id"], "one")
        self.assertEqual((row["prompt_tokens"], row["gen_tokens"]), (10, 20))
        self.assertAlmostEqual(row["tg_tokens_per_s"], 20.0)
        # prompt eval 100 ms plus one 50 ms decode step.
        self.assertAlmostEqual(row["ttft_ms"], 150.0)
        self.assertAlmostEqual(row["draft_accept_rate"], 0.6)

        aggregate = result["aggregate"]
        self.assertEqual(
            (aggregate["requests"], aggregate["prompt_tokens"], aggregate["gen_tokens"]),
            (1, 10, 20),
        )
        self.assertAlmostEqual(aggregate["tg_tokens_per_s"], 20.0)
        self.assertAlmostEqual(aggregate["ttft_ms_mean"], 150.0)
        self.assertAlmostEqual(aggregate["draft_accept_rate"], 0.6)
        self.assertEqual(json.loads(out)["requests"][0]["id"], "one")

    def test_requests_cycle_and_extra_json_is_merged(self) -> None:
        server = _StubServer()
        self.addCleanup(server.close)
        trace = self._write_trace([
            {"id": "a", "messages": [{"role": "user", "content": "first"}]},
            {"id": "b", "messages": [{"role": "user", "content": "second"}]},
        ])
        rc, out, err = self._run([
            "--trace", str(trace), "--base-url", server.base_url, "--requests", "3",
            "--extra-json", '{"speculative": {"n_max": 2}}',
        ])
        self.assertEqual(rc, 0, err)
        self.assertEqual(len(server.requests), 3)
        self.assertEqual(
            [request["body"]["messages"][0]["content"] for request in server.requests],
            ["first", "second", "first"],
        )
        for request in server.requests:
            self.assertEqual(request["body"]["temperature"], 0.0)
            self.assertEqual(request["body"]["seed"], 0)
            self.assertEqual(request["body"]["speculative"], {"n_max": 2})
        result = json.loads(out)
        self.assertEqual(result["aggregate"]["requests"], 3)
        self.assertEqual(result["aggregate"]["prompt_tokens"], 30)
        self.assertEqual(result["aggregate"]["gen_tokens"], 60)

    def test_completion_endpoint_renders_messages(self) -> None:
        server = _StubServer()
        self.addCleanup(server.close)
        trace = self._write_trace([{
            "id": "c",
            "messages": [
                {"role": "system", "content": "be brief"},
                {"role": "user", "content": "explain the bug"},
            ],
        }])
        rc, _, err = self._run([
            "--trace", str(trace), "--base-url", server.base_url,
            "--endpoint", "completion", "--n-predict", "64",
        ])
        self.assertEqual(rc, 0, err)
        self.assertEqual(server.requests[0]["path"], "/completion")
        body = server.requests[0]["body"]
        self.assertEqual(body["n_predict"], 64)
        self.assertNotIn("max_tokens", body)
        self.assertIn("system: be brief", body["prompt"])
        self.assertIn("user: explain the bug", body["prompt"])

    def test_chat_endpoint_wraps_a_bare_prompt(self) -> None:
        server = _StubServer()
        self.addCleanup(server.close)
        trace = self._write_trace([{"id": "d", "prompt": "fix the import"}])
        rc, _, err = self._run([
            "--trace", str(trace), "--base-url", server.base_url, "--endpoint", "chat",
        ])
        self.assertEqual(rc, 0, err)
        self.assertEqual(
            server.requests[0]["body"]["messages"],
            [{"role": "user", "content": "fix the import"}],
        )

    def test_missing_timings_falls_back_to_usage_and_wall(self) -> None:
        row = self.replay.summarize_response(
            {"usage": {"prompt_tokens": 7, "completion_tokens": 3}},
            index=0,
            entry_id=None,
            wall_ms=2000.0,
        )
        self.assertEqual((row["prompt_tokens"], row["gen_tokens"]), (7, 3))
        self.assertAlmostEqual(row["tg_tokens_per_s"], 1.5)
        self.assertAlmostEqual(row["ttft_ms"], 2000.0)
        self.assertIsNone(row["draft_accept_rate"])

    def test_http_error_is_reported(self) -> None:
        server = _StubServer(responder=lambda path, body: (500, {"error": "boom"}))
        self.addCleanup(server.close)
        trace = self._write_trace(
            [{"id": "e", "messages": [{"role": "user", "content": "fail"}]}]
        )
        rc, _, err = self._run(["--trace", str(trace), "--base-url", server.base_url])
        self.assertEqual(rc, 1)
        self.assertIn("HTTP 500", err)


if __name__ == "__main__":
    unittest.main()
