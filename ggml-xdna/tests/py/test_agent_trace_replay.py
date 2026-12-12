"""Tests for the WP-L2a agent-trace replay (``bench/v3/moe/agent_trace/replay.py``).

A local ``http.server`` stub answers the requests, so no model, GPU, or external
network is involved.
"""

from __future__ import annotations

import contextlib
import hashlib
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
        self.assertEqual(row["decode_steps"], 19)
        self.assertAlmostEqual(row["tg_tokens_per_s"], 20.0)
        self.assertEqual(row["tg_source"], "server")
        # Server TTFT semantics: the first token comes from the prompt logits.
        self.assertAlmostEqual(row["ttft_ms"], 100.0)
        self.assertEqual(row["ttft_source"], "prompt_ms")
        self.assertAlmostEqual(row["draft_accept_rate"], 0.6)
        self.assertTrue(row["complete"])
        self.assertEqual(row["missing"], [])
        self.assertEqual(row["output_text"], "ok")
        self.assertIsNotNone(row["output_sha256"])

        aggregate = result["aggregate"]
        self.assertEqual(
            (aggregate["requests"], aggregate["prompt_tokens"], aggregate["gen_tokens"]),
            (1, 10, 20),
        )
        self.assertEqual(aggregate["decode_steps"], 19)
        # 19 decode steps per 1000 ms, not 20 generated tokens.
        self.assertAlmostEqual(aggregate["tg_tokens_per_s"], 19.0)
        self.assertEqual(aggregate["tg_source"], "decode_steps/predicted_ms")
        self.assertAlmostEqual(aggregate["ttft_ms_mean"], 100.0)
        self.assertAlmostEqual(aggregate["draft_accept_rate"], 0.6)
        self.assertTrue(aggregate["complete"])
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
        self.assertEqual(result["aggregate"]["decode_steps"], 57)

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
        # Two decode steps (the first token is free) over the whole request.
        self.assertAlmostEqual(row["tg_tokens_per_s"], 1.0)
        self.assertEqual(row["tg_source"], "decode_steps/wall_ms_includes_prompt")
        # No prompt timing: TTFT is not derivable and is never wall-clock inflated.
        self.assertIsNone(row["ttft_ms"])
        self.assertIsNone(row["ttft_source"])
        self.assertIsNone(row["draft_accept_rate"])
        self.assertFalse(row["complete"])
        self.assertEqual(row["missing"], ["prompt_ms", "predicted_ms"])

    def test_http_error_is_reported(self) -> None:
        server = _StubServer(responder=lambda path, body: (500, {"error": "boom"}))
        self.addCleanup(server.close)
        trace = self._write_trace(
            [{"id": "e", "messages": [{"role": "user", "content": "fail"}]}]
        )
        rc, _, err = self._run(["--trace", str(trace), "--base-url", server.base_url])
        self.assertEqual(rc, 1)
        self.assertIn("HTTP 500", err)


class DecodeStepSemanticsTests(_Base):
    """WP-L2a review: throughput/TTFT must follow the server's own definitions."""

    def test_throughput_fallback_uses_decode_steps(self) -> None:
        row = self.replay.summarize_response(
            {"content": "x", "timings": {"prompt_n": 10, "predicted_n": 20,
                                         "prompt_ms": 100.0, "predicted_ms": 1000.0}},
            index=0, entry_id=None, wall_ms=5000.0,
        )
        self.assertEqual(row["decode_steps"], 19)
        self.assertAlmostEqual(row["tg_tokens_per_s"], 19.0)
        self.assertEqual(row["tg_source"], "decode_steps/predicted_ms")
        aggregate = self.replay.aggregate_rows([row])
        self.assertAlmostEqual(aggregate["tg_tokens_per_s"], 19.0)

    def test_single_token_generation_has_no_decode_steps(self) -> None:
        row = self.replay.summarize_response(
            {"timings": {"prompt_n": 10, "predicted_n": 1,
                         "prompt_ms": 100.0, "predicted_ms": 50.0}},
            index=0, entry_id=None, wall_ms=200.0,
        )
        self.assertEqual(row["decode_steps"], 0)
        self.assertIsNone(row["tg_tokens_per_s"])
        self.assertEqual(self.replay.aggregate_rows([row])["tg_tokens_per_s"], None)

    def test_aggregate_throughput_never_exceeds_server_rate(self) -> None:
        rows = [
            self.replay.summarize_response(
                {"timings": {"prompt_n": 10, "predicted_n": 20, "prompt_ms": 100.0,
                             "predicted_ms": 1000.0, "predicted_per_second": 19.0}},
                index=index, entry_id=None, wall_ms=1200.0,
            )
            for index in range(2)
        ]
        aggregate = self.replay.aggregate_rows(rows)
        self.assertAlmostEqual(aggregate["tg_tokens_per_s"], 19.0)
        self.assertEqual(aggregate["decode_steps"], 38)

    def test_ttft_is_prompt_completion_time(self) -> None:
        row = self.replay.summarize_response(
            {"timings": {"prompt_n": 10, "predicted_n": 20, "prompt_ms": 100.0,
                         "predicted_ms": 1000.0, "predicted_per_token_ms": 50.0}},
            index=0, entry_id=None, wall_ms=1200.0,
        )
        # No extra decode step: the first token came out of the prompt batch.
        self.assertAlmostEqual(row["ttft_ms"], 100.0)
        self.assertEqual(row["ttft_source"], "prompt_ms")


class OutputRetentionTests(_Base):
    """WP-L2a review / WP-L2b: keep greedy output text and token IDs."""

    def test_completion_output_text_and_tokens_are_retained(self) -> None:
        payload = {"content": "hello world", "tokens": [1, 2, 3], "stop": True,
                   "timings": {"prompt_n": 5, "predicted_n": 3, "prompt_ms": 10.0,
                               "predicted_ms": 20.0}}
        row = self.replay.summarize_response(
            payload, index=2, entry_id="r2", wall_ms=40.0
        )
        self.assertEqual(row["output_text"], "hello world")
        self.assertEqual(row["output_tokens"], [1, 2, 3])
        self.assertEqual(
            row["output_sha256"],
            hashlib.sha256(b"hello world").hexdigest(),
        )
        self.assertEqual(
            row["output_tokens_sha256"],
            hashlib.sha256(b"1,2,3").hexdigest(),
        )

    def test_chat_output_content_is_retained(self) -> None:
        row = self.replay.summarize_response(
            {
                "choices": [{"message": {"role": "assistant", "content": "fixed"},
                             "finish_reason": "stop"}],
                "timings": {"prompt_n": 5, "predicted_n": 2, "prompt_ms": 10.0,
                            "predicted_ms": 20.0},
            },
            index=0, entry_id="chat", wall_ms=30.0,
        )
        self.assertEqual(row["output_text"], "fixed")
        self.assertIsNone(row["output_tokens"])
        self.assertEqual(row["finish_reason"], "stop")

    def test_run_emits_comparison_outputs(self) -> None:
        server = _StubServer(
            responder=lambda path, body: (200, {**_timings_response(), "content": "same"})
        )
        self.addCleanup(server.close)
        trace = self._write_trace([{"id": "g", "prompt": "go"}])
        rc, out, err = self._run([
            "--trace", str(trace), "--base-url", server.base_url, "--endpoint", "completion",
        ])
        self.assertEqual(rc, 0, err)
        result = json.loads(out)
        self.assertEqual(result["requests"][0]["output_text"], "same")
        outputs = result["outputs"]
        self.assertEqual(len(outputs), 1)
        self.assertEqual(outputs[0]["id"], "g")
        self.assertEqual(outputs[0]["output_sha256"], result["requests"][0]["output_sha256"])
        self.assertEqual(outputs[0]["gen_tokens"], 20)


class CompletenessTests(_Base):
    """WP-L2a review: missing timing fields are marked, not zero-substituted."""

    def test_missing_draft_stats_mark_the_run_incomplete(self) -> None:
        def responder(path, body):
            if body["prompt"] == "with-draft":
                return 200, _timings_response()
            return 200, {
                "content": "plain",
                "timings": {"prompt_n": 10, "predicted_n": 20,
                            "prompt_ms": 100.0, "predicted_ms": 1000.0},
            }

        server = _StubServer(responder=responder)
        self.addCleanup(server.close)
        trace = self._write_trace([
            {"id": "a", "prompt": "with-draft"},
            {"id": "b", "prompt": "no-draft"},
        ])
        rc, out, err = self._run([
            "--trace", str(trace), "--base-url", server.base_url, "--endpoint", "completion",
        ])
        self.assertEqual(rc, 0, err)
        result = json.loads(out)
        self.assertTrue(result["require_draft"])
        rows = result["requests"]
        self.assertTrue(rows[0]["complete"])
        self.assertFalse(rows[1]["complete"])
        self.assertEqual(rows[1]["missing"], ["draft_n", "draft_n_accepted"])
        aggregate = result["aggregate"]
        self.assertFalse(aggregate["complete"])
        self.assertEqual(aggregate["incomplete_requests"], [1])
        self.assertEqual(aggregate["missing_fields"], ["draft_n", "draft_n_accepted"])

    def test_require_draft_flag_marks_a_draftless_run_incomplete(self) -> None:
        server = _StubServer(
            responder=lambda path, body: (
                200,
                {"content": "x", "timings": {"prompt_n": 4, "predicted_n": 2,
                                             "prompt_ms": 10.0, "predicted_ms": 20.0}},
            )
        )
        self.addCleanup(server.close)
        trace = self._write_trace([{"id": "r", "prompt": "p"}])
        rc, out, err = self._run([
            "--trace", str(trace), "--base-url", server.base_url, "--endpoint", "completion",
            "--require-draft",
        ])
        self.assertEqual(rc, 0, err)
        result = json.loads(out)
        self.assertTrue(result["require_draft"])
        self.assertFalse(result["aggregate"]["complete"])
        self.assertEqual(
            result["aggregate"]["missing_fields"], ["draft_n", "draft_n_accepted"]
        )
        self.assertIn("incomplete", err)


if __name__ == "__main__":
    unittest.main()
