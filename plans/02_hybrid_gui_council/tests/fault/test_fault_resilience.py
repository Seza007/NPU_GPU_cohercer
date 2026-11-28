"""Fault-injection and resilience checks.

Every file and endpoint used here is synthetic.  Runtime fixtures are created
under this directory so this suite never consults the configured user paths.

Expected failures are genuine defects. Each carries a ``# BUG`` comment with
the file:line, and is reproduced in the fault report. Anything else that
looks like a defect was either fixed in the test (test mistake) or pinned as
intentional behaviour with a comment explaining why.
"""

from __future__ import annotations

import contextlib
import errno
import gc
import http.client
import io
import json
import multiprocessing
import os
import signal
import socket
import sqlite3
import tempfile
import threading
import time
import tracemalloc
import unittest
import urllib.error
import warnings
from collections import deque
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

from brain.client import ChatError, chat, post_json
from common import config as config_module
from common.schemas import ModVerdict, OutboundRequest
from gate.brain_request import BrainClient, BrainRequestError
from gate.brain_request import _default_post as brain_default_post
from gate.cloud import CloudClient, _approved_after_gate
from gate.cloud import _default_post as cloud_default_post
from gate.mod import ModClient
from gate.mod import _default_post as mod_default_post
from gate.pipeline import run as run_gate
from gate.scrub import load_denylist
from hands import runner as runner_module
from hands.audit import AuditLog
from hands.audit_tail import main as audit_tail_main
from hands.failures import append_failure as append_hands_failure
from hands.runner import run as run_command
from memory.compaction import endpoint_tokenizer, estimate_tokens
from memory.embed import EmbeddingClient, EmbeddingError
from memory.index import Index
from memory import state as memory_state
from memory.slots import SlotError, restore, save


# Remaining package-caused leak (memory/embed.py:39): urllib HTTPError responses
# are not closed on the embedding error path, so GC reports them. The brain
# transport now closes its HTTPError responses; its closure is pinned by
# test_brain_http_error_response_is_closed_promptly, which records every
# ResourceWarning itself. This filter only silences the GC noise elsewhere.
warnings.filterwarnings(
    "ignore", message=r"Implicitly cleaning up <HTTPError", category=ResourceWarning
)

FAULT_ROOT = Path(__file__).resolve().parent
TEN_MIB = 10 * 1024 * 1024


def _request() -> OutboundRequest:
    return OutboundRequest(
        problem_class="debugging",
        abstract_setup="A synthetic service has a generic failure.",
        question="What diagnostic sequence should be used?",
        constraints=["Use only portable techniques."],
    )


def _clean_mod(_: OutboundRequest) -> ModVerdict:
    return ModVerdict(leaky=False, suspect_spans=[], rewrite=None)


def _enforces_permissions() -> bool:
    """chmod cannot block reads for root, so permission tests need a non-root uid."""
    return hasattr(os, "geteuid") and os.geteuid() != 0


def _closed_port() -> int:
    """A localhost port with nothing listening (connection refused)."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def _chunk_count(db_path: Path) -> int:
    with contextlib.closing(sqlite3.connect(db_path)) as conn:
        return conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]


def _pid_state(pid: int) -> str | None:
    try:
        with open(f"/proc/{pid}/stat", encoding="utf-8") as stat:
            return stat.read().rsplit(")", 1)[1].split()[0]
    except (FileNotFoundError, ProcessLookupError):
        return None


def _pid_alive(pid: int) -> bool:
    state = _pid_state(pid)
    return state is not None and state != "Z"  # a zombie has exited


def _wait_until_dead(pid: int, seconds: float) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if not _pid_alive(pid):
            return True
        time.sleep(0.05)
    return not _pid_alive(pid)


def _wait_for_file(path: Path, seconds: float) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if path.exists():
            return True
        time.sleep(0.02)
    return path.exists()


def _kill_quietly(pid: int) -> None:
    try:
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


class _Response:
    def __init__(self, payload: bytes):
        self.payload = payload

    def read(self) -> bytes:
        return self.payload

    def __enter__(self):
        return self

    def __exit__(self, *unused):
        return False


class _FaultHandler(BaseHTTPRequestHandler):
    """Per-request programmable localhost-only fault server."""

    protocol_version = "HTTP/1.1"

    def do_POST(self):  # noqa: N802 - BaseHTTPRequestHandler API
        length = int(self.headers.get("Content-Length", "0"))
        self.rfile.read(length)
        with self.server.event_lock:
            event = self.server.events.popleft() if self.server.events else {
                "status": 500, "body": b"synthetic missing event"
            }
            self.server.requests.append({"path": self.path, "headers": dict(self.headers)})
        delay = event.get("delay", 0.0)
        if delay:
            time.sleep(delay)
        if event.get("reset"):
            self.connection.shutdown(2)
            self.connection.close()
            return
        body = event.get("body", b"")
        self.send_response(event.get("status", 200))
        for name, value in event.get("headers", {}).items():
            self.send_header(name, value)
        declared = event.get("declared_length", len(body))
        self.send_header("Content-Length", str(declared))
        self.end_headers()
        if body:
            try:
                self.wfile.write(body)
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass
        if event.get("truncate"):
            self.connection.shutdown(2)
            self.connection.close()

    def log_message(self, *unused):
        pass


class _FaultServer:
    def __init__(self):
        self.server: ThreadingHTTPServer | None = None
        self.thread: threading.Thread | None = None

    def __enter__(self):
        try:
            self.server = ThreadingHTTPServer(("127.0.0.1", 0), _FaultHandler)
        except PermissionError as exc:
            raise unittest.SkipTest("localhost socket binding is not permitted") from exc
        self.server.daemon_threads = True
        self.server.events = deque()
        self.server.requests = []
        self.server.event_lock = threading.Lock()
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        return self

    @property
    def base_url(self) -> str:
        assert self.server is not None
        return f"http://127.0.0.1:{self.server.server_port}/v1"

    @property
    def root_url(self) -> str:
        assert self.server is not None
        return f"http://127.0.0.1:{self.server.server_port}"

    def enqueue(self, status: int = 200, body: bytes = b"", **kwargs) -> None:
        assert self.server is not None
        event = {"status": status, "body": body, **kwargs}
        with self.server.event_lock:
            self.server.events.append(event)

    @property
    def requests(self) -> list[dict]:
        assert self.server is not None
        with self.server.event_lock:
            return list(self.server.requests)

    def __exit__(self, *unused):
        assert self.server is not None and self.thread is not None
        self.server.shutdown()
        self.thread.join(timeout=2)
        self.server.server_close()


class _GoodEmbedder:
    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[float((len(text) % 7) + 1), 1.0] for text in texts]


class _WrongCountEmbedder:
    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] for _ in texts[:-1]]


class _MixedDimensionEmbedder:
    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[1.0] if index == 0 else [1.0, 0.0] for index, _ in enumerate(texts)]


def _mp_context():
    try:
        return multiprocessing.get_context("fork")
    except ValueError as exc:
        raise unittest.SkipTest("fork multiprocessing is unavailable") from exc


def _audit_writer(path: str, worker: int, count: int) -> None:
    log = AuditLog(path)
    for item in range(count):
        log.write("sent", {"worker": worker, "item": item}, {}, True)


def _state_writer(path: str, worker: int) -> None:
    memory_state.append_fact(f"memory-worker-{worker}", path)


def _state_burst(path: str, worker: int, count: int) -> None:
    for item in range(count):
        memory_state.append_fact(f"burst-{worker}-{item}", path)


def _racing_hands_writer(path: str, worker: int, barrier) -> None:
    """Release all hands writers together, then append through the shared lock."""
    barrier.wait(timeout=10)
    append_hands_failure(f"hands-worker-{worker}", path)


def _index_or_search_worker(db_path: str, source: str, action: str, queue) -> None:
    try:
        index = Index(db_path, _GoodEmbedder())
        if action == "index":
            index.index_directories([source])
        else:
            index.search("synthetic concurrent query")
        queue.put(None)
    except Exception as exc:  # passed back as data, not raised in the worker
        queue.put(f"{type(exc).__name__}: {exc}")


class _ParkOnSecondFile:
    """Embeds the first file, then parks so a parent can SIGKILL mid-transaction."""

    def __init__(self, ready):
        self.ready = ready
        self.calls = 0

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        if self.calls == 2:
            self.ready.set()
            while True:
                time.sleep(1)
        return [[1.0, 0.0] for _ in texts]


def _blocking_reindex(db_path: str, source: str, ready) -> None:
    Index(db_path, _ParkOnSecondFile(ready)).index_directories([source])


def _partial_audit_then_wait(path: str, ready) -> None:
    import hands.audit as audit_module

    original = os.write

    def partial_write(fd, data):
        original(fd, bytes(data[:19]))
        ready.set()
        while True:
            time.sleep(1)

    audit_module.os.write = partial_write
    AuditLog(path).write("sent", {"question": "synthetic"}, {}, True)


def _state_killed_before_replace(path: str, ready, signum: int) -> None:
    """Kill at ``os.replace``: the temp file is fully written and fsynced, the
    original file has not been swapped yet."""
    import memory.state as state_module

    target = Path(path).resolve()
    original_replace = os.replace

    def killing_replace(src, dst, *args, **kwargs):
        if Path(dst) == target:
            ready.set()
            os.kill(os.getpid(), signum)
        return original_replace(src, dst, *args, **kwargs)

    state_module.os.replace = killing_replace
    state_module.append_fact("synthetic entry that must never land", target)


def _state_killed_mid_temp_write(path: str, ready, signum: int) -> None:
    """Kill after only half the temp file content has been written."""
    import memory.state as state_module

    original_fdopen = os.fdopen

    class _HalfWrittenFile:
        def __init__(self, wrapped):
            self._wrapped = wrapped

        def __enter__(self):
            return self

        def __exit__(self, *exc_info):
            return self._wrapped.__exit__(*exc_info)

        def write(self, data):
            half = data[: max(1, len(data) // 2)]
            self._wrapped.write(half)
            self._wrapped.flush()
            os.fsync(self._wrapped.fileno())
            ready.set()
            os.kill(os.getpid(), signum)
            return len(half)

        def __getattr__(self, name):
            return getattr(self._wrapped, name)

    def killing_fdopen(fd, *args, **kwargs):
        return _HalfWrittenFile(original_fdopen(fd, *args, **kwargs))

    state_module.os.fdopen = killing_fdopen
    state_module.append_fact("synthetic entry that must never land", path)


class FaultCase(unittest.TestCase):
    """Give every package a temporary, explicit ADMIN_AGENT_CONFIG."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=FAULT_ROOT, prefix=".fault-")
        self.root = Path(self.temp.name)
        self.config_path = self.root / "config.toml"
        self.config_path.write_text(
            "\n".join(
                [
                    '[brain]', 'base_url = "http://127.0.0.1:9/v1"', 'model = "synthetic-brain"', 'ctx_size = 256',
                    '[npu]', 'base_url = "http://127.0.0.1:9/v1"', 'mod_model = "synthetic-mod"', 'embed_model = "synthetic-embed"',
                    '[cloud]', 'base_url = "http://127.0.0.1:9/v1"', 'model = "synthetic-cloud"', 'api_key_env = "FAULT_CLOUD_KEY"',
                    '[paths]',
                    f'state_dir = "{self.root / "state"}"',
                    f'project_state = "{self.root / "state" / "project_state.md"}"',
                    f'audit_log = "{self.root / "state" / "audit.jsonl"}"',
                    f'denylist = "{self.root / "denylist.txt"}"',
                    f'rag_index = "{self.root / "state" / "rag.sqlite"}"',
                    "",
                ]
            ),
            encoding="utf-8",
        )
        self.environment = mock.patch.dict(
            os.environ, {"ADMIN_AGENT_CONFIG": str(self.config_path)}, clear=False
        )
        self.environment.start()

    def tearDown(self):
        self.environment.stop()
        self.temp.cleanup()


class HttpFaultTests(FaultCase):
    def test_brain_client_statuses_and_timeout_are_bounded(self):
        with _FaultServer() as server:
            for status in (500, 503, 429):
                server.enqueue(status, b'{"error":"synthetic"}', headers={"Retry-After": "0"})
                started = time.monotonic()
                with self.assertRaises(ChatError):
                    chat(server.base_url, "synthetic", [{"role": "user", "content": "ping"}], timeout=0.2)
                self.assertLess(time.monotonic() - started, 0.5)
            server.enqueue(200, b'{"choices":', declared_length=100, truncate=True)
            with self.assertRaises(ChatError):
                chat(server.base_url, "synthetic", [{"role": "user", "content": "truncated"}], timeout=0.2)
            server.enqueue(200, b"<html>synthetic error</html>")
            with self.assertRaises(ChatError):
                chat(server.base_url, "synthetic", [{"role": "user", "content": "html"}], timeout=0.2)
            server.enqueue(200, b"", declared_length=0)
            with self.assertRaises(ChatError):
                chat(server.base_url, "synthetic", [{"role": "user", "content": "empty"}], timeout=0.2)
            server.enqueue(200, b'{"choices": []}')
            with self.assertRaises(ChatError):
                chat(server.base_url, "synthetic", [{"role": "user", "content": "shape"}], timeout=0.2)
            server.enqueue(200, b'{"choices":[]}', delay=0.30)
            started = time.monotonic()
            with self.assertRaises(ChatError):
                chat(server.base_url, "synthetic", [{"role": "user", "content": "slow"}], timeout=0.05)
            self.assertLess(time.monotonic() - started, 0.25)

    def test_brain_client_rejects_ten_mib_body(self):
        huge = json.dumps({"padding": "x" * TEN_MIB}).encode()
        with _FaultServer() as server:
            server.enqueue(200, huge)
            with self.assertRaises(ChatError):
                post_json(server.base_url + "/chat/completions", {}, {}, timeout=1)

    # brain/client.py closes urllib HTTPError responses on the error path. The
    # memory/embed transport still does not, which is why the module-level
    # filter at the top remains; this test records every ResourceWarning itself.
    def test_brain_http_error_response_is_closed_promptly(self):
        with _FaultServer() as server:
            server.enqueue(503, b"synthetic")
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ResourceWarning)
                with self.assertRaises(ChatError):
                    chat(server.base_url, "synthetic", [{"role": "user", "content": "leak"}], timeout=0.2)
                gc.collect()
            leaks = [w for w in caught if issubclass(w.category, ResourceWarning)]
        self.assertEqual(leaks, [])

    def test_cloud_default_transport_http_and_network_faults_raise_once(self):
        with _FaultServer() as server:
            config = {"cloud": {"base_url": server.base_url, "model": "synthetic", "api_key_env": "KEY"}}
            for status in (500, 503, 429):
                server.enqueue(status, b"<html>synthetic</html>", headers={"Retry-After": "0"})
                before = len(server.requests)
                with self.assertRaises(RuntimeError):
                    CloudClient(config=config, env={"KEY": "synthetic-key"}).send(_approved_after_gate(_request()))
                self.assertEqual(len(server.requests) - before, 1, f"status={status} was retried")
            server.enqueue(200, b'{"choices":', declared_length=100, truncate=True)
            with self.assertRaises((http.client.HTTPException, ValueError, OSError)):
                CloudClient(config=config, env={"KEY": "synthetic-key"}).send(_approved_after_gate(_request()))
            server.enqueue(200, b"<html>synthetic</html>")
            with self.assertRaises(ValueError):
                CloudClient(config=config, env={"KEY": "synthetic-key"}).send(_approved_after_gate(_request()))
            server.enqueue(200, b"", reset=True)
            with self.assertRaises((OSError, http.client.HTTPException)):
                CloudClient(config=config, env={"KEY": "synthetic-key"}).send(_approved_after_gate(_request()))

    def test_cloud_and_brain_default_transports_honour_timeouts(self):
        with _FaultServer() as server:
            for _ in range(3):
                server.enqueue(200, b'{"choices":[]}', delay=0.5)
            body = {"model": "synthetic", "messages": []}
            url = server.base_url + "/chat/completions"
            started = time.monotonic()
            with self.assertRaises(OSError):
                cloud_default_post(url, {}, body, timeout=0.2)
            self.assertLess(time.monotonic() - started, 0.45)
            started = time.monotonic()
            with self.assertRaises(OSError):
                mod_default_post(url, {}, body, timeout=0.2)
            self.assertLess(time.monotonic() - started, 0.45)
            started = time.monotonic()
            with self.assertRaises(BrainRequestError):
                brain_default_post(url, {}, body, timeout=0.2)
            self.assertLess(time.monotonic() - started, 0.45)

    def test_cloud_default_transport_rejects_ten_mib_body(self):
        huge = json.dumps({"padding": "x" * TEN_MIB}).encode()
        with _FaultServer() as server:
            server.enqueue(200, huge)
            config = {"cloud": {"base_url": server.base_url, "model": "synthetic", "api_key_env": "KEY"}}
            with self.assertRaises(RuntimeError):
                CloudClient(config=config, env={"KEY": "synthetic-key"}).send(_approved_after_gate(_request()))

    def test_refused_connection_fails_closed_for_every_client(self):
        port = _closed_port()
        base = f"http://127.0.0.1:{port}/v1"
        cloud_config = {"cloud": {"base_url": base, "model": "synthetic", "api_key_env": "KEY"}}
        cases = [
            ("brain chat", ChatError,
             lambda: chat(base, "synthetic", [{"role": "user", "content": "x"}], timeout=2)),
            ("embeddings", EmbeddingError,
             lambda: EmbeddingClient(base, "synthetic", timeout=2, max_retries=1).embed(["x"])),
            ("slots", SlotError,
             lambda: restore(f"http://127.0.0.1:{port}", 1, "synthetic.bin")),
            ("tokenizer", OSError,
             lambda: endpoint_tokenizer(base)([{"role": "user", "content": "x"}])),
            ("cloud", OSError,
             lambda: CloudClient(config=cloud_config, env={"KEY": "k"}).send(_approved_after_gate(_request()))),
            ("brain request", BrainRequestError,
             lambda: BrainClient(config={"brain": {"base_url": base, "model": "synthetic"}}).request(
                 "p", grammar="root ::= object")),
        ]
        for name, error, call in cases:
            with self.subTest(client=name), self.assertRaises(error):
                call()
        verdict = ModClient(config={"npu": {"base_url": base, "mod_model": "synthetic"}}).judge(_request())
        self.assertTrue(verdict.leaky)

    def test_embedding_retries_are_bounded_for_http_faults(self):
        with _FaultServer() as server:
            for status in (500, 503, 429):
                for _ in range(3):
                    server.enqueue(status, b'{"error":"synthetic"}', headers={"Retry-After": "0"})
                client = EmbeddingClient(server.base_url, "synthetic", timeout=0.2, max_retries=3)
                started = time.monotonic()
                with self.assertRaises(EmbeddingError):
                    client.embed(["synthetic input"])
                elapsed = time.monotonic() - started
                self.assertLess(elapsed, 1.8, f"status={status} elapsed={elapsed:.3f}")
            self.assertEqual(len(server.requests), 9)

    def test_embedding_fault_shapes_timeout_and_connection_reset_raise(self):
        malformed = (b'{"data":', b"<html>synthetic</html>", b"", b"[]", b'{"data": {}}')
        with _FaultServer() as server:
            for body in malformed:
                server.enqueue(200, body)
                client = EmbeddingClient(server.base_url, "synthetic", timeout=0.1, max_retries=1)
                with self.assertRaises(EmbeddingError):
                    client.embed(["synthetic input"])
            server.enqueue(200, b'{"data":[]}', delay=0.30)
            server.enqueue(200, b'{"data":[]}', delay=0.30)
            client = EmbeddingClient(server.base_url, "synthetic", timeout=0.05, max_retries=2)
            started = time.monotonic()
            with self.assertRaises(EmbeddingError):
                client.embed(["slow"])
            self.assertLess(time.monotonic() - started, 1.0)
            server.enqueue(200, b'{"data":', declared_length=50, truncate=True)
            client = EmbeddingClient(server.base_url, "synthetic", timeout=0.1, max_retries=1)
            with self.assertRaises(EmbeddingError):
                client.embed(["reset"])

    def test_embedding_rejects_ten_mib_body(self):
        huge = json.dumps(
            {"data": [{"index": 0, "embedding": [1.0, 0.0]}], "padding": "x" * TEN_MIB}
        ).encode()
        with _FaultServer() as server:
            server.enqueue(200, huge)
            with self.assertRaises(EmbeddingError):
                EmbeddingClient(server.base_url, "synthetic", max_retries=1).embed(["synthetic"])

    def test_embedding_rejects_short_or_empty_data(self):
        replies = (
            b'{"data": []}',
            json.dumps({"data": [{"index": 0, "embedding": [1.0]}]}).encode(),
        )
        with _FaultServer() as server:
            for body in replies:
                with self.subTest(body=body[:20]):
                    server.enqueue(200, body)
                    with self.assertRaises(EmbeddingError):
                        EmbeddingClient(server.base_url, "synthetic", max_retries=1).embed(["one", "two"])

    def test_tokenizer_uses_fixed_timeout_and_estimate_falls_back(self):
        seen = {}

        def timeout_transport(url, data, timeout):
            seen.update(url=url, data=data, timeout=timeout)
            raise TimeoutError("synthetic timeout")

        tokenizer = endpoint_tokenizer("http://127.0.0.1:9/v1", timeout_transport)
        messages = [{"role": "user", "content": "abcd" * 11}]
        with self.assertRaises(TimeoutError):
            tokenizer(messages)
        self.assertEqual(seen["url"], "http://127.0.0.1:9/tokenize")
        self.assertEqual(seen["timeout"], 30.0)
        self.assertEqual(estimate_tokens(messages, tokenizer), 11)
        for body in (b"{}", b'{"tokens":{}}', b"<html>synthetic</html>", b""):
            with self.assertRaises((ValueError, json.JSONDecodeError)):
                endpoint_tokenizer("http://127.0.0.1:9/v1", lambda *_: body)(messages)

    def test_tokenizer_http_fault_falls_back_to_estimate(self):
        messages = [{"role": "user", "content": "abcd" * 11}]
        with _FaultServer() as server:
            server.enqueue(503, b"<html>synthetic</html>", headers={"Retry-After": "0"})
            tokenizer = endpoint_tokenizer(server.root_url + "/v1")
            with self.assertRaises(OSError):
                tokenizer(messages)
            server.enqueue(200, b"", reset=True)
            with self.assertRaises(OSError):
                tokenizer(messages)
            def failing_tokenizer(_messages):
                raise OSError("synthetic tokenizer outage")

            self.assertEqual(estimate_tokens(messages, failing_tokenizer), 11)

    def test_slots_rejects_valid_json_with_wrong_shape(self):
        with mock.patch("memory.slots.urllib.request.urlopen", return_value=_Response(b"[]")):
            with self.assertRaises(SlotError):
                save("http://127.0.0.1:9", 3, "synthetic.bin")

    def test_slots_network_and_parse_faults_raise_slot_error(self):
        http_error = urllib.error.HTTPError("http://127.0.0.1", 503, "synthetic", {}, None)
        self.addCleanup(http_error.close)
        for outcome in (http_error, OSError("synthetic reset"), _Response(b"{"), _Response(b"<html>")):
            with self.subTest(outcome=type(outcome).__name__), mock.patch(
                "memory.slots.urllib.request.urlopen", side_effect=outcome
            ):
                with self.assertRaises(SlotError):
                    restore("http://127.0.0.1:9", 3, "synthetic.bin")
        with mock.patch("memory.slots.urllib.request.urlopen", return_value=_Response(b"")):
            self.assertEqual(save("http://127.0.0.1:9", 3, "synthetic.bin"), {})

    def test_mod_faults_fail_closed(self):
        config = {"npu": {"base_url": "http://127.0.0.1:9/v1", "mod_model": "synthetic"}}
        bad_replies = [
            OSError("synthetic reset"),
            TimeoutError("synthetic timeout"),
            {"choices": [{"message": {"content": "{"}}]},
            {"choices": [{"message": {"content": "[]"}}]},
            {"choices": []},
        ]
        for reply in bad_replies:
            def post(*_args, reply=reply, **_kwargs):
                if isinstance(reply, Exception):
                    raise reply
                return reply

            verdict = ModClient(config=config, post=post).judge(_request())
            self.assertTrue(verdict.leaky)
        with _FaultServer() as server:
            for status in (500, 503, 429):
                server.enqueue(status, b"<html>synthetic</html>", headers={"Retry-After": "0"})
                verdict = ModClient(config={"npu": {"base_url": server.base_url, "mod_model": "synthetic"}}).judge(_request())
                self.assertTrue(verdict.leaky)

    def test_mod_default_transport_truncation_schema_and_timeout_fail_closed(self):
        with _FaultServer() as server:
            config = {"npu": {"base_url": server.base_url, "mod_model": "synthetic"}}
            server.enqueue(200, b'{"choices":', declared_length=100, truncate=True)
            self.assertTrue(ModClient(config=config).judge(_request()).leaky)
            server.enqueue(200, b"<html>synthetic</html>")
            self.assertTrue(ModClient(config=config).judge(_request()).leaky)
            missing_fields = json.dumps({"choices": [{"message": {"content": json.dumps({"leaky": False})}}]})
            server.enqueue(200, missing_fields.encode())
            self.assertTrue(ModClient(config=config).judge(_request()).leaky)
            server.enqueue(200, b'{"choices":[]}', delay=0.5)
            slow = ModClient(config=config, post=lambda u, h, b: mod_default_post(u, h, b, timeout=0.2))
            started = time.monotonic()
            self.assertTrue(slow.judge(_request()).leaky)
            self.assertLess(time.monotonic() - started, 0.45)
            # Oversized but well-formed: must still fail closed rather than crash.
            huge = json.dumps({"choices": [{"message": {"content": "{}"}}], "padding": "x" * TEN_MIB})
            server.enqueue(200, huge.encode())
            self.assertTrue(ModClient(config=config).judge(_request()).leaky)

    def test_brain_request_fault_produces_no_outbound_capability(self):
        calls = []

        def broken_post(*args, **kwargs):
            calls.append((args, kwargs))
            raise OSError("synthetic connection refused")

        client = BrainClient(
            config={"brain": {"base_url": "http://127.0.0.1:9/v1", "model": "synthetic"}},
            post=broken_post,
        )
        with self.assertRaises(OSError):
            client.request("synthetic", grammar="root ::= object")
        self.assertEqual(len(calls), 1)

    def test_brain_request_default_transport_wraps_http_faults(self):
        with _FaultServer() as server:
            for status in (500, 503, 429):
                server.enqueue(status, b"<html>synthetic</html>", headers={"Retry-After": "0"})
                client = BrainClient(config={"brain": {"base_url": server.base_url, "model": "synthetic"}})
                with self.assertRaises(BrainRequestError):
                    client.request("synthetic", grammar="root ::= object")

    def test_brain_request_default_transport_truncation_and_html_raise_brain_error(self):
        with _FaultServer() as server:
            client = BrainClient(config={"brain": {"base_url": server.base_url, "model": "synthetic"}})
            server.enqueue(200, b'{"choices":', declared_length=100, truncate=True)
            with self.assertRaises(BrainRequestError):
                client.request("synthetic", grammar="root ::= object")
            server.enqueue(200, b"<html>synthetic</html>")
            with self.assertRaises(BrainRequestError):
                client.request("synthetic", grammar="root ::= object")

    def test_brain_request_rejects_non_object_content_with_brain_request_error(self):
        for content in (None, "5"):
            with self.subTest(content=content):
                client = BrainClient(
                    config={"brain": {"base_url": "http://127.0.0.1:9/v1", "model": "synthetic"}},
                    post=lambda *_a, c=content, **_k: {"choices": [{"message": {"content": c}}]},
                )
                with self.assertRaises(BrainRequestError):
                    client.request("synthetic", grammar="root ::= object")

    # gate/cloud.py reports only the HTTP status, so an upstream body that echoes
    # the Authorization header cannot put the key into logs or the console.
    def test_cloud_http_error_never_reflects_api_key(self):
        key = "synthetic-private-key"
        with _FaultServer() as server:
            server.enqueue(503, f"upstream reflected Bearer {key}".encode(), headers={"Retry-After": "0"})
            client = CloudClient(
                config={"cloud": {"base_url": server.base_url, "model": "synthetic", "api_key_env": "KEY"}},
                env={"KEY": key},
            )
            with self.assertRaises(RuntimeError) as raised:
                client.send(_approved_after_gate(_request()))
        self.assertNotIn(key, str(raised.exception))

    def test_cloud_fault_has_one_attempt_and_does_not_include_key(self):
        calls = []

        def broken_post(*args):
            calls.append(args)
            raise RuntimeError("synthetic cloud 503")

        key = "synthetic-private-key"
        client = CloudClient(
            config={"cloud": {"base_url": "http://127.0.0.1:9/v1", "model": "synthetic", "api_key_env": "KEY"}},
            post=broken_post,
            env={"KEY": key},
        )
        with self.assertRaises(RuntimeError) as raised:
            client.send(_approved_after_gate(_request()))
        self.assertEqual(len(calls), 1)
        self.assertNotIn(key, str(raised.exception))

    # gate/cloud.py rejects any reply that is not a JSON object, matching the
    # brain client's shape check.
    def test_cloud_rejects_valid_json_with_wrong_shape(self):
        client = CloudClient(
            config={"cloud": {"base_url": "http://127.0.0.1:9/v1", "model": "synthetic", "api_key_env": "KEY"}},
            post=lambda *_: [],
            env={"KEY": "synthetic-key"},
        )
        with self.assertRaises(RuntimeError):
            client.send(_approved_after_gate(_request()))


class AuditAndGateFaultTests(FaultCase):
    def _run_with_failing_audit(self, failed_stage: str):
        cloud_calls = []
        stages = []

        def audit(stage, *_args):
            stages.append(stage)
            if stage == failed_stage:
                raise OSError(errno.ENOSPC, "synthetic disk full")

        with self.assertRaises(OSError):
            run_gate(
                _request(), mod=_clean_mod, approve=lambda _: True,
                cloud=lambda approved: cloud_calls.append(approved) or {"ok": True},
                denylist=[], audit=audit,
            )
        self.assertIn(failed_stage, stages)
        self.assertEqual(cloud_calls, [])

    def test_audit_failure_at_approval_fails_closed_before_cloud(self):
        self._run_with_failing_audit("approval")

    def test_audit_failure_at_sent_fails_closed_before_cloud(self):
        self._run_with_failing_audit("sent")

    def test_audit_failure_at_any_pre_send_stage_fails_closed(self):
        for stage in ("scrub1", "mod", "scrub2"):
            with self.subTest(stage=stage):
                self._run_with_failing_audit(stage)

    def test_unwritable_default_audit_sink_blocks_cloud_send(self):
        sink = self.root / "state" / "audit.jsonl"
        sink.mkdir(parents=True)  # a directory where the audit file should be
        sent = []
        with self.assertRaises(OSError):
            run_gate(
                _request(), mod=_clean_mod, approve=lambda _: True,
                cloud=lambda approved: sent.append(approved) or {"ok": True},
                denylist=[],
            )
        self.assertEqual(sent, [])

    def test_mod_exception_blocks_send_without_rebrief(self):
        def broken_mod(_):
            raise RuntimeError("synthetic mod down")

        sent = []
        result = run_gate(
            _request(), mod=broken_mod, approve=lambda _: True,
            cloud=lambda approved: sent.append(approved) or {"ok": True},
            denylist=[], audit=lambda *_args: None,
        )
        self.assertEqual(result.status, "blocked")
        self.assertEqual(sent, [])

    def test_denylisted_name_is_redacted_before_cloud_send(self):
        draft = OutboundRequest(
            problem_class="debugging",
            abstract_setup="Quartzline Foundry runs a synthetic service.",
            question="What diagnostic sequence should be used?",
            constraints=["Use only portable techniques."],
        )
        sent = []
        result = run_gate(
            draft, mod=_clean_mod, approve=lambda _: True,
            cloud=lambda approved: sent.append(approved.request) or {"ok": True},
            denylist=["Quartzline Foundry"], audit=lambda *_args: None,
        )
        self.assertEqual(result.status, "sent")
        self.assertEqual(len(sent), 1)
        self.assertNotIn("quartzline", json.dumps(sent[0].to_dict()).lower())

    def test_audit_enospc_and_fsync_errors_propagate_without_poisoning_log(self):
        path = self.root / "audit.jsonl"
        with mock.patch("hands.audit.os.write", side_effect=OSError(errno.ENOSPC, "synthetic disk full")):
            with self.assertRaises(OSError):
                AuditLog(path).write("approval", None, {}, True)
        with mock.patch("hands.audit.os.fsync", side_effect=OSError(errno.ENOSPC, "synthetic disk full")):
            with self.assertRaises(OSError):
                AuditLog(path).write("sent", None, {}, True)
        AuditLog(path).write("response", None, {}, True)
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(rows[-1]["stage"], "response")

    # hands/audit.py truncates a failed short write back to the pre-write size,
    # and audit_tail tolerates unparseable lines, so the next append stays a
    # whole parseable record.
    def test_append_after_torn_tail_keeps_new_record_parseable(self):
        path = self.root / "torn-audit.jsonl"
        real_write = os.write

        def short_then_enospc(fd, view):
            real_write(fd, bytes(view[:19]))
            raise OSError(errno.ENOSPC, "synthetic disk full")

        with mock.patch("hands.audit.os.write", side_effect=short_then_enospc):
            with self.assertRaises(OSError):
                AuditLog(path).write("sent", {"question": "synthetic"}, {}, True)
        AuditLog(path).write("response", None, {}, True)
        stages = []
        for line in path.read_text(encoding="utf-8").splitlines():
            stages.append(json.loads(line)["stage"])  # must parse
        self.assertEqual(stages[-1], "response")

    def test_sigkill_during_audit_write_tears_only_the_final_record(self):
        context = _mp_context()
        path = self.root / "killed-audit.jsonl"
        ready = context.Event()
        process = context.Process(target=_partial_audit_then_wait, args=(str(path), ready))
        process.start()
        self.assertTrue(ready.wait(5))
        os.kill(process.pid, signal.SIGKILL)
        process.join(5)
        self.assertEqual(process.exitcode, -signal.SIGKILL)
        text = path.read_text(encoding="utf-8")
        self.assertFalse(text.endswith("\n"), "the torn record must be the final, unterminated one")
        for line in text.splitlines()[:-1]:
            json.loads(line)

    def test_concurrent_audit_append_and_tail_have_no_lost_or_corrupt_records(self):
        context = _mp_context()
        path = self.root / "parallel-audit.jsonl"
        processes = [context.Process(target=_audit_writer, args=(str(path), worker, 12)) for worker in range(4)]
        for process in processes:
            process.start()
        reader_errors = []
        while any(process.is_alive() for process in processes):
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(audit_tail_main([str(path)]), 0)
            except Exception as exc:  # audit_tail must tolerate concurrent records
                reader_errors.append(exc)
            time.sleep(0.002)
        for process in processes:
            process.join(10)
        self.assertTrue(all(process.exitcode == 0 for process in processes))
        self.assertEqual(reader_errors, [])
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(rows), 48)
        self.assertEqual({(row["request"]["worker"], row["request"]["item"]) for row in rows},
                         {(worker, item) for worker in range(4) for item in range(12)})


class StateAndIndexFaultTests(FaultCase):
    def test_state_binary_corruption_is_not_overwritten_and_missing_headers_are_rebuilt(self):
        binary = self.root / "binary-state.md"
        binary.write_bytes(b"\xff\x00synthetic")
        before = binary.read_bytes()
        with self.assertRaises(UnicodeDecodeError):
            memory_state.append_fact("must not overwrite", binary)
        self.assertEqual(binary.read_bytes(), before)
        partial = self.root / "partial-state.md"
        partial.write_text("introductory synthetic text\n## Facts\n- retained\n", encoding="utf-8")
        memory_state.append_decision("reconstructed heading", partial)
        text = partial.read_text(encoding="utf-8")
        self.assertIn("## Facts\n- retained", text)
        self.assertIn("## Decisions", text)

    def test_state_write_follows_operator_symlink_by_design(self):
        """Pinned behaviour, not a defect: the state path is operator config and may
        be a symlink. No allowlisted hands tool creates links (hands/allowlist.toml),
        so this needs operator action. Revisit if the allowlist ever grows link tools."""
        target = self.root / "other.md"
        target.write_text("## Facts\n", encoding="utf-8")
        link = self.root / "project_state.md"
        try:
            link.symlink_to(target)
        except (NotImplementedError, OSError) as exc:
            self.skipTest(f"symlinks are unavailable: {exc}")
        memory_state.append_fact("written through link", link)
        self.assertIn("written through link", target.read_text(encoding="utf-8"))

    def test_state_summary_of_oversized_file_is_bounded_in_output(self):
        path = self.root / "large-state.md"
        path.write_text("## Facts\n" + ("x" * (1024 * 1024)), encoding="utf-8")
        self.assertLessEqual(len(memory_state.summary(path, max_chars=256)), 256)

    def test_state_summary_reads_oversized_file_in_bounded_memory(self):
        path = self.root / "huge-state.md"
        path.write_text("## Facts\n" + ("x" * TEN_MIB), encoding="utf-8")
        tracemalloc.start()
        try:
            memory_state.summary(path, max_chars=256)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertLess(peak, 4 * 1024 * 1024, f"peak={peak} bytes")

    # hands/failures.py delegates to memory.state's flock-protected section
    # writer, so concurrent writers from both modules cannot lose updates. The
    # barrier still releases the hands writers together.
    def test_memory_and_hands_concurrent_state_appends_have_no_lost_writes(self):
        context = _mp_context()
        path = self.root / "shared-state.md"
        memory_state.append_decision("initial synthetic state", path)
        barrier = context.Barrier(4)
        processes = [
            context.Process(target=_state_writer, args=(str(path), worker)) for worker in range(4)
        ] + [
            context.Process(target=_racing_hands_writer, args=(str(path), worker, barrier)) for worker in range(4)
        ]
        for process in processes:
            process.start()
        for process in processes:
            process.join(15)
        self.assertTrue(all(process.exitcode == 0 for process in processes))
        text = path.read_text(encoding="utf-8")
        for worker in range(4):
            self.assertIn(f"memory-worker-{worker}", text)
            self.assertIn(f"hands-worker-{worker}", text)
        for heading in ("## Decisions", "## Facts", "## Failures", "## Open questions"):
            self.assertIn(heading, text)

    def test_concurrent_memory_state_appends_are_serialized(self):
        context = _mp_context()
        path = self.root / "burst-state.md"
        memory_state.append_decision("initial synthetic state", path)
        processes = [context.Process(target=_state_burst, args=(str(path), worker, 10)) for worker in range(4)]
        for process in processes:
            process.start()
        for process in processes:
            process.join(15)
        self.assertTrue(all(process.exitcode == 0 for process in processes))
        text = path.read_text(encoding="utf-8")
        for worker in range(4):
            for item in range(10):
                self.assertIn(f"burst-{worker}-{item}", text)

    # memory/state.py writes through a same-directory temp file, fsyncs it, then
    # os.replace()s it over the target under a sidecar flock. A kill before the
    # replace therefore leaves the old file whole; any leftover temp file is
    # never read by state readers and does not block the next append.
    def test_sigterm_or_sigkill_during_state_write_preserves_parseable_state(self):
        context = _mp_context()
        headings = ("## Decisions", "## Facts", "## Failures", "## Open questions")
        variants = (
            ("before-replace", _state_killed_before_replace),
            ("mid-temp-write", _state_killed_mid_temp_write),
        )
        for signum in (signal.SIGTERM, signal.SIGKILL):
            for label, inject in variants:
                with self.subTest(signal=signum.name, stage=label):
                    path = self.root / f"killed-state-{signum.name}-{label}.md"
                    path.write_text(
                        "## Decisions\n"
                        "- 2026-01-01T00:00:00+00:00 prior decision\n\n"
                        "## Facts\n"
                        "- 2026-01-01T00:00:00+00:00 prior fact\n\n"
                        "## Failures\n"
                        "- 2026-01-01T00:00:00+00:00 prior failure\n\n"
                        "## Open questions\n"
                        "- 2026-01-01T00:00:00+00:00 prior question\n",
                        encoding="utf-8",
                    )
                    original = path.read_text(encoding="utf-8")
                    expected_summary = memory_state.summary(path)

                    ready = context.Event()
                    process = context.Process(target=inject, args=(str(path), ready, signum))
                    process.start()
                    try:
                        self.assertTrue(ready.wait(5), "the injected write never reached its kill point")
                        process.join(5)
                    finally:
                        if process.is_alive():
                            os.kill(process.pid, signal.SIGKILL)
                            process.join(5)
                    self.assertEqual(process.exitcode, -signum)

                    # (a) the original file is byte-for-byte intact and parseable.
                    self.assertEqual(path.read_text(encoding="utf-8"), original)
                    for heading in headings:
                        self.assertIn(heading, original)
                    self.assertIn("prior decision", original)
                    self.assertIn("prior fact", original)

                    # The kill happened after the temp file existed, so one is left.
                    leftovers = sorted(path.parent.glob(f".{path.name}.tmp.*"))
                    self.assertTrue(leftovers, "the interrupted write left no temp file")
                    self.assertTrue(all(item.is_file() for item in leftovers))

                    # (b) readers ignore the leftover temp file entirely.
                    self.assertEqual(memory_state.summary(path), expected_summary)
                    self.assertNotIn(
                        "synthetic entry that must never land",
                        memory_state.summary(path),
                    )

                    # (c) a subsequent normal append still succeeds.
                    memory_state.append_fact("after the interrupted write", path)
                    text = path.read_text(encoding="utf-8")
                    self.assertIn("after the interrupted write", text)
                    self.assertIn("prior decision", text)
                    self.assertIn("prior fact", text)
                    for heading in headings:
                        self.assertIn(heading, text)

    def test_unwritable_state_directory_fails_without_partial_state(self):
        if not _enforces_permissions():
            self.skipTest("root bypasses directory permissions")
        folder = self.root / "ro-state"
        folder.mkdir()
        target = folder / "project_state.md"
        folder.chmod(0o500)
        try:
            with self.assertRaises(PermissionError):
                memory_state.append_fact("must not be written", target)
        finally:
            folder.chmod(0o700)
        self.assertFalse(target.exists())

    def test_embedding_count_failure_rolls_back_existing_index(self):
        source = self.root / "docs"
        source.mkdir()
        document = source / "synthetic.md"
        document.write_text("\n".join(f"line {number}" for number in range(100)), encoding="utf-8")
        db_path = self.root / "rag.sqlite"
        good = Index(db_path, _GoodEmbedder())
        self.assertGreater(good.index_directories([source]), 0)
        before = _chunk_count(db_path)
        document.write_text(document.read_text(encoding="utf-8") + "\nchanged", encoding="utf-8")
        bad = Index(db_path, _WrongCountEmbedder())
        with self.assertRaisesRegex(RuntimeError, "vectors"):
            bad.index_directories([source])
        self.assertEqual(_chunk_count(db_path), before)

    def test_sigkill_mid_index_transaction_rolls_back_cleanly(self):
        context = _mp_context()
        source = self.root / "kill-docs"
        source.mkdir()
        (source / "first.md").write_text("\n".join(f"alpha {n}" for n in range(100)), encoding="utf-8")
        (source / "second.md").write_text("\n".join(f"beta {n}" for n in range(100)), encoding="utf-8")
        db_path = self.root / "kill.sqlite"
        Index(db_path, _GoodEmbedder()).index_directories([source])
        before = _chunk_count(db_path)
        (source / "first.md").write_text("changed alpha\n" * 100, encoding="utf-8")
        (source / "second.md").write_text("changed beta\n" * 100, encoding="utf-8")
        ready = context.Event()
        process = context.Process(target=_blocking_reindex, args=(str(db_path), str(source), ready))
        process.start()
        self.assertTrue(ready.wait(5))
        os.kill(process.pid, signal.SIGKILL)
        process.join(5)
        self.assertEqual(process.exitcode, -signal.SIGKILL)
        with contextlib.closing(sqlite3.connect(db_path)) as conn:
            self.assertEqual(conn.execute("PRAGMA integrity_check").fetchone()[0], "ok")
        self.assertEqual(_chunk_count(db_path), before)
        self.assertTrue(Index(db_path, _GoodEmbedder()).search("synthetic concurrent query") is not None)

    def test_unwritable_index_database_raises_and_keeps_existing_rows(self):
        if not _enforces_permissions():
            self.skipTest("root bypasses file permissions")
        source = self.root / "readonly-docs"
        source.mkdir()
        document = source / "synthetic.md"
        document.write_text("\n".join(f"line {n}" for n in range(100)), encoding="utf-8")
        db_path = self.root / "readonly.sqlite"
        Index(db_path, _GoodEmbedder()).index_directories([source])
        before = _chunk_count(db_path)
        document.write_text("changed\n" * 100, encoding="utf-8")
        db_path.chmod(0o400)
        try:
            with self.assertRaises(sqlite3.Error):
                Index(db_path, _GoodEmbedder()).index_directories([source])
        finally:
            db_path.chmod(0o600)
        self.assertEqual(_chunk_count(db_path), before)

    def test_index_rejects_mixed_embedding_dimensions_before_persisting(self):
        source = self.root / "dimension-docs"
        source.mkdir()
        (source / "synthetic.md").write_text("\n".join(f"line {number}" for number in range(100)), encoding="utf-8")
        index = Index(self.root / "dimensions.sqlite", _MixedDimensionEmbedder())
        with self.assertRaises(RuntimeError):
            index.index_directories([source])

    def test_corrupt_and_locked_sqlite_db_raise_instead_of_silently_replacing_data(self):
        corrupt = self.root / "corrupt.sqlite"
        corrupt.write_bytes(b"not a sqlite database\x00synthetic")
        with self.assertRaises(sqlite3.DatabaseError):
            Index(corrupt, _GoodEmbedder())
        locked = self.root / "locked.sqlite"
        Index(locked, _GoodEmbedder())
        holder = sqlite3.connect(locked, timeout=0)
        holder.execute("BEGIN EXCLUSIVE")
        started = time.monotonic()
        try:
            with self.assertRaises(sqlite3.OperationalError):
                Index(locked, _GoodEmbedder())
        finally:
            holder.rollback()
            holder.close()
        self.assertLess(time.monotonic() - started, 6.5)

    def test_parallel_reindex_and_search_complete_without_sqlite_corruption(self):
        context = _mp_context()
        source = self.root / "parallel-docs"
        source.mkdir()
        (source / "synthetic.md").write_text("\n".join(f"line {number}" for number in range(100)), encoding="utf-8")
        db_path = self.root / "parallel.sqlite"
        Index(db_path, _GoodEmbedder()).index_directories([source])
        queue = context.Queue()
        processes = [
            context.Process(target=_index_or_search_worker, args=(str(db_path), str(source), action, queue))
            for action in ("index", "search", "index", "search")
        ]
        for process in processes:
            process.start()
        for process in processes:
            process.join(15)
        outcomes = [queue.get(timeout=2) for _ in processes]
        self.assertTrue(all(process.exitcode == 0 for process in processes))
        self.assertEqual(outcomes, [None] * len(processes))
        rows = Index(db_path, _GoodEmbedder()).search("synthetic concurrent query")
        self.assertTrue(rows)


class RunnerAndConfigFaultTests(FaultCase):
    def test_runner_kills_sigterm_ignoring_child_and_grandchild_and_bounds_output(self):
        marker = self.root / "grandchild.pid"
        code = (
            "import os,signal,sys,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
            "pid=os.fork(); "
            "(open(sys.argv[1],'w').write(str(os.getpid())) if pid == 0 else None); "
            "(sys.stdout.write('x'*200000),sys.stdout.flush(),time.sleep(30))"
        )
        result = run_command(
            ["python3", "-c", code, str(marker)], self.root, timeout=1.5, output_cap=4096,
            approver=lambda _: True,
        )
        self.assertTrue(result["timed_out"])
        self.assertTrue(result["truncated"])
        self.assertLessEqual(len(result["stdout"].encode()) + len(result["stderr"].encode()), 4096)
        # Not vacuous: the grandchild must have started before the timeout killed the tree.
        self.assertTrue(_wait_for_file(marker, 2.0), "grandchild never started")
        grandchild = int(marker.read_text(encoding="utf-8"))
        self.addCleanup(_kill_quietly, grandchild)
        self.assertTrue(_wait_until_dead(grandchild, 2.0), "grandchild survived the timeout kill")

    # hands/runner.py SIGKILLs the child's process group on every exit path, so a
    # forked grandchild that closed its stdout/stderr cannot outlive run().
    def test_runner_leaves_no_orphan_after_normal_exit(self):
        marker = self.root / "orphan.pid"
        code = (
            "import os, sys, time\n"
            "marker = sys.argv[1]\n"
            "pid = os.fork()\n"
            "if pid == 0:\n"
            "    os.close(1)\n"
            "    os.close(2)\n"
            "    with open(marker + '.tmp', 'w') as handle:\n"
            "        handle.write(str(os.getpid()))\n"
            "    os.replace(marker + '.tmp', marker)\n"
            "    time.sleep(20)\n"
            "    os._exit(0)\n"
            "deadline = time.monotonic() + 5\n"
            "while not os.path.exists(marker) and time.monotonic() < deadline:\n"
            "    time.sleep(0.01)\n"
            "print('leader done')\n"
        )
        result = run_command(
            ["python3", "-c", code, str(marker)], self.root, timeout=10, approver=lambda _: True,
        )
        self.assertEqual(result["returncode"], 0)
        self.assertTrue(marker.exists())
        grandchild = int(marker.read_text(encoding="utf-8"))
        self.addCleanup(_kill_quietly, grandchild)
        self.assertTrue(_wait_until_dead(grandchild, 0.5), "grandchild outlived run()")

    def test_runner_handles_early_stdout_close(self):
        result = run_command(
            ["python3", "-c", "import os,time; os.close(1); time.sleep(.05)"], self.root,
            timeout=1, approver=lambda _: True,
        )
        self.assertFalse(result["timed_out"])
        self.assertEqual(result["returncode"], 0)

    def test_runner_child_env_drops_cloud_key_with_valid_config(self):
        with mock.patch.dict(os.environ, {"FAULT_CLOUD_KEY": "synthetic-private-key"}):
            self.assertNotIn("FAULT_CLOUD_KEY", runner_module._child_env())

    # hands/runner.py _child_env is a fixed allowlist that never reads config, so
    # a malformed config cannot widen the environment a child receives.
    def test_runner_child_env_drops_cloud_key_even_when_config_is_malformed(self):
        malformed = self.root / "bad-runner-config.toml"
        malformed.write_text("[brain\n", encoding="utf-8")
        with mock.patch.dict(os.environ, {
            "ADMIN_AGENT_CONFIG": str(malformed),
            "FAULT_CLOUD_KEY": "synthetic-private-key",
        }):
            self.assertNotIn("FAULT_CLOUD_KEY", runner_module._child_env())

    def test_malformed_config_has_clear_configuration_error(self):
        malformed = self.root / "malformed.toml"
        malformed.write_text("[brain\nbase_url = 'broken'\n", encoding="utf-8")
        with mock.patch.dict(os.environ, {"ADMIN_AGENT_CONFIG": str(malformed)}, clear=False):
            with self.assertRaises(ValueError) as raised:
                config_module.load()
        self.assertIn(str(malformed), str(raised.exception))

    def test_missing_config_sections_fail_at_load_with_clear_error(self):
        missing = self.root / "missing-sections.toml"
        missing.write_text('[brain]\nbase_url = "http://127.0.0.1:9/v1"\n', encoding="utf-8")
        with mock.patch.dict(os.environ, {"ADMIN_AGENT_CONFIG": str(missing)}, clear=False):
            with self.assertRaisesRegex(ValueError, "(?i)(config|section|cloud|paths)"):
                config_module.load()

    def test_nonexistent_config_env_var_fails_at_the_named_path(self):
        missing = self.root / "does-not-exist.toml"
        with mock.patch.dict(os.environ, {"ADMIN_AGENT_CONFIG": str(missing)}, clear=False):
            with self.assertRaises(FileNotFoundError) as raised:
                config_module.load()
        self.assertIn(str(missing), str(raised.exception))

    def test_missing_denylist_emits_warning_before_using_empty_list(self):
        missing = self.root / "missing-denylist.txt"
        with self.assertWarnsRegex(UserWarning, "denylist"):
            self.assertEqual(load_denylist(str(missing)), [])

    def test_unreadable_configured_denylist_is_an_error_not_silent_disable(self):
        if not _enforces_permissions():
            self.skipTest("root bypasses file permissions")
        configured = self.root / "configured-denylist.txt"
        configured.write_text("synthetic-name\n", encoding="utf-8")
        configured.chmod(0)
        try:
            if os.access(configured, os.R_OK):
                self.skipTest("file remained readable after chmod")
            with self.assertRaises(PermissionError):
                load_denylist(str(configured))
        finally:
            configured.chmod(0o600)

    def test_denylist_in_unsearchable_directory_is_an_error_not_silent_disable(self):
        if not _enforces_permissions():
            self.skipTest("root bypasses directory permissions")
        folder = self.root / "locked-dir"
        folder.mkdir()
        target = folder / "denylist.txt"
        target.write_text("synthetic-name\n", encoding="utf-8")
        folder.chmod(0)
        try:
            if os.access(target, os.R_OK):
                self.skipTest("file remained readable after chmod")
            with self.assertRaises(PermissionError):
                load_denylist(str(target))
        finally:
            folder.chmod(0o700)


if __name__ == "__main__":
    unittest.main()
