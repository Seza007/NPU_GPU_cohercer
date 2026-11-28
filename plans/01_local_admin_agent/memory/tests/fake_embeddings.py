"""Deterministic fake OpenAI-compatible embeddings server for tests."""
from __future__ import annotations

import hashlib
import json
import math
import re
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread


DIM = 2048

STOPWORDS = frozenset("""a an the is are was be of in on to for and or how what which where who does do you
should used use file contains this that it with by from as at project""".split())


def vector_for(text: str, dim: int = DIM) -> list[float]:
    """Hash-based bag-of-words vector, L2-normalized."""
    vec = [0.0] * dim
    tokens = re.findall(r"[A-Za-z]+", text.lower())
    for token in tokens:
        if token in STOPWORDS or len(token) < 3:
            continue
        token = token[:5]  # crude stemming: shipment/shipments, deploy/deployed
        idx = int(hashlib.sha256(token.encode()).hexdigest(), 16) % dim
        vec[idx] += 1.0
    norm = math.sqrt(sum(v * v for v in vec))
    if norm == 0:
        return vec
    return [v / norm for v in vec]


class FakeEmbeddingHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def do_POST(self):
        if not self.path.endswith("/embeddings"):
            self.send_response(404)
            self.end_headers()
            return
        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length)
        payload = json.loads(body)
        inputs = payload.get("input", [])
        if isinstance(inputs, str):
            inputs = [inputs]
        vectors = [vector_for(text) for text in inputs]
        data = [
            {"object": "embedding", "embedding": vec, "index": i}
            for i, vec in enumerate(vectors)
        ]
        response = {
            "object": "list",
            "data": data,
            "model": payload.get("model", "fake"),
            "usage": {
                "prompt_tokens": sum(len(re.findall(r"[A-Za-z]+", t)) for t in inputs),
                "total_tokens": sum(len(re.findall(r"[A-Za-z]+", t)) for t in inputs),
            },
        }
        encoded = json.dumps(response).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)


def start_server() -> tuple[HTTPServer, str]:
    server = HTTPServer(("127.0.0.1", 0), FakeEmbeddingHandler)
    port = server.server_address[1]
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{port}/v1"
