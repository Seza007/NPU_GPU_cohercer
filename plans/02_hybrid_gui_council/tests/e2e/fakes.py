"""Standalone localhost fakes used by the subprocess end-to-end suite.

Run one fake per process.  Each request is recorded as JSONL, which lets tests
assert the actual HTTP boundary without importing package implementation code.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import signal
import sys
import threading
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit


DIMENSION = 128
STOPWORDS = frozenset(
    "a an the is are was be of in on to for and or how what which where who does do "
    "you should used use file contains this that it with by from as at".split()
)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
        stream.flush()


def _vector(text: str) -> list[float]:
    """Deterministic hashed bag-of-words vector; deliberately model-free."""
    values = [0.0] * DIMENSION
    for token in re.findall(r"[A-Za-z0-9]+", text.lower()):
        if len(token) < 3 or token in STOPWORDS:
            continue
        stem = token[:7]
        index = int.from_bytes(hashlib.sha256(stem.encode("utf-8")).digest()[:4], "big") % DIMENSION
        values[index] += 1.0
    return values


def _chat_response(message: dict) -> dict:
    return {"choices": [{"index": 0, "message": message, "finish_reason": "stop"}]}


def _outbound_from_prompt(body: dict) -> dict:
    messages = body.get("messages") or []
    content = ""
    if messages and isinstance(messages[-1], dict):
        content = str(messages[-1].get("content") or "")
    candidate = content.rsplit("\n", 1)[-1]
    try:
        value = json.loads(candidate)
    except json.JSONDecodeError:
        value = {}
    if not isinstance(value, dict) or set(value) != {
        "problem_class", "abstract_setup", "question", "constraints"
    }:
        value = {
            "problem_class": "debugging",
            "abstract_setup": "A synthetic service has a bounded queue.",
            "question": "How should retries remain bounded?",
            "constraints": ["Use synthetic fixtures only."],
        }
    return value


class _Server(HTTPServer):
    allow_reuse_address = True

    def __init__(self, address, handler, *, role: str, log_path: Path, tool_mode: str, mod_mode: str):
        super().__init__(address, handler)
        self.role = role
        self.log_path = log_path
        self.tool_mode = tool_mode
        self.mod_mode = mod_mode
        self.slots: dict[str, bool] = {}

    def record(self, *, event: str, method: str, path: str, body=None, **extra) -> None:
        record = {
            "ts": _now(),
            "event": event,
            "role": self.role,
            "method": method,
            "path": path,
        }
        if body is not None:
            record["body"] = body
        record.update(extra)
        _write_jsonl(self.log_path, record)


class _Handler(BaseHTTPRequestHandler):
    server: _Server

    def log_message(self, _format: str, *_args) -> None:
        return

    def _read_body(self):
        raw = self.rfile.read(int(self.headers.get("Content-Length", "0")))
        if not raw:
            return {}
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return {"_invalid_json": raw.decode("utf-8", "replace")}

    def _send(self, status: int, payload: dict) -> None:
        encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def _llama_completion(self, body: dict) -> dict:
        messages = body.get("messages") or []
        prompt = ""
        if messages and isinstance(messages[-1], dict):
            prompt = str(messages[-1].get("content") or "")
        if body.get("tools"):
            if "List" in prompt:
                name, arguments = "ls", {"path": "."}
            elif "Replace" in prompt:
                if self.server.tool_mode == "partial":
                    name, arguments = "read_file", {"path": "note.txt"}
                else:
                    name, arguments = "edit_file", {
                        "path": "note.txt",
                        "old": "amber",
                        "new": "violet",
                    }
            else:
                name, arguments = "read_file", {"path": "note.txt"}
            return _chat_response(
                {
                    "tool_calls": [
                        {
                            "id": "synthetic-tool-call",
                            "type": "function",
                            "function": {"name": name, "arguments": json.dumps(arguments)},
                        }
                    ]
                }
            )
        return _chat_response({"content": json.dumps(_outbound_from_prompt(body))})

    def _flm_completion(self, _body: dict) -> dict:
        if self.server.mod_mode == "leaky":
            verdict = {"leaky": True, "suspect_spans": ["synthetic marker"], "rewrite": None}
        else:
            verdict = {"leaky": False, "suspect_spans": [], "rewrite": None}
        return _chat_response({"content": json.dumps(verdict)})

    def do_GET(self) -> None:  # noqa: N802 - required by BaseHTTPRequestHandler
        parsed = urlsplit(self.path)
        self.server.record(event="request", method="GET", path=self.path)
        if parsed.path == "/health":
            self._send(200, {"status": "ok", "role": self.server.role})
            return
        if parsed.path.startswith("/slots/"):
            slot = parsed.path.rsplit("/", 1)[-1]
            action = parse_qs(parsed.query).get("action", [""])[0]
            if action == "save":
                self.server.slots[slot] = True
                self._send(200, {"id": slot, "action": "save", "ok": True})
                return
            if action == "restore":
                self._send(200, {"id": slot, "action": "restore", "ok": slot in self.server.slots})
                return
        self._send(404, {"error": "unknown synthetic endpoint"})

    def do_POST(self) -> None:  # noqa: N802 - required by BaseHTTPRequestHandler
        body = self._read_body()
        self.server.record(event="request", method="POST", path=self.path, body=body)
        path = urlsplit(self.path).path
        if path == "/v1/embeddings" and self.server.role == "flm":
            inputs = body.get("input", []) if isinstance(body, dict) else []
            if isinstance(inputs, str):
                inputs = [inputs]
            if not isinstance(inputs, list):
                self._send(400, {"error": "input must be a string or list"})
                return
            self._send(
                200,
                {
                    "object": "list",
                    "model": body.get("model", "synthetic-embed"),
                    "data": [
                        {"object": "embedding", "index": i, "embedding": _vector(str(text))}
                        for i, text in enumerate(inputs)
                    ],
                },
            )
            return
        if path == "/tokenize" and self.server.role == "llama":
            content = str(body.get("content", body.get("prompt", ""))) if isinstance(body, dict) else ""
            self._send(200, {"tokens": list(range(len(re.findall(r"\S+", content))))})
            return
        if path == "/v1/chat/completions":
            if self.server.role == "llama":
                self._send(200, self._llama_completion(body))
                return
            if self.server.role == "flm":
                self._send(200, self._flm_completion(body))
                return
            if self.server.role == "cloud":
                self._send(200, _chat_response({"content": "synthetic generic advice"}))
                return
        self._send(404, {"error": "unknown synthetic endpoint"})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run a standalone synthetic local endpoint.")
    parser.add_argument("role", choices=("llama", "flm", "cloud"))
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--ready-file", required=True)
    parser.add_argument("--log", required=True)
    parser.add_argument("--tool-mode", choices=("all-pass", "partial"), default="all-pass")
    parser.add_argument("--mod-mode", choices=("clean", "leaky"), default="clean")
    args = parser.parse_args(argv)

    ready = Path(args.ready_file)
    log_path = Path(args.log)
    try:
        server = _Server(
            ("127.0.0.1", args.port),
            _Handler,
            role=args.role,
            log_path=log_path,
            tool_mode=args.tool_mode,
            mod_mode=args.mod_mode,
        )
    except PermissionError:
        _write_jsonl(log_path, {"ts": _now(), "event": "bind_denied", "role": args.role})
        return 75

    ready.parent.mkdir(parents=True, exist_ok=True)
    ready.write_text(
        json.dumps({"role": args.role, "port": server.server_port, "pid": os.getpid()}),
        encoding="utf-8",
    )
    server.record(event="started", method="", path="", pid=os.getpid(), port=server.server_port)

    stopping = False

    def stop(_signum, _frame) -> None:
        nonlocal stopping
        if stopping:
            return
        stopping = True
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        server.serve_forever(poll_interval=0.05)
    finally:
        server.server_close()
        server.record(event="stopped", method="", path="", pid=os.getpid())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
