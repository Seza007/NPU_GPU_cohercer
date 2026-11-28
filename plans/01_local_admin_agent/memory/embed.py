"""OpenAI-compatible embeddings client (stdlib urllib) with batching, retry and timeout."""
from __future__ import annotations

import json
import math
import time
import urllib.error
import urllib.request
from typing import Callable


MAX_RESPONSE_BYTES = 4 * 1024 * 1024  # 4 MiB cap for response bodies


class EmbeddingError(RuntimeError):
    pass


def _validate_vectors(items: list, expected: int) -> list[list[float]]:
    """Validate an OpenAI-style ``data`` list and return vectors ordered by index."""
    if len(items) != expected:
        raise EmbeddingError(f"expected {expected} embeddings, got {len(items)}")
    by_index: dict[int, list[float]] = {}
    dimension: int | None = None
    for position, item in enumerate(items):
        if not isinstance(item, dict):
            raise EmbeddingError(f"embedding item at position {position} is not an object")
        index = item.get("index")
        if type(index) is not int:
            raise EmbeddingError(
                f"embedding item at position {position} has non-integer index {index!r}"
            )
        if not 0 <= index < expected:
            raise EmbeddingError(f"embedding index {index} out of range 0..{expected - 1}")
        if index in by_index:
            raise EmbeddingError(f"duplicate embedding index {index}")
        embedding = item.get("embedding")
        if not isinstance(embedding, list):
            raise EmbeddingError(f"embedding index {index} is not a list")
        if not embedding:
            raise EmbeddingError(f"embedding index {index} is empty")
        if dimension is None:
            dimension = len(embedding)
        elif len(embedding) != dimension:
            raise EmbeddingError(
                f"embedding index {index} has width {len(embedding)}, expected {dimension}"
            )
        vector: list[float] = []
        for offset, value in enumerate(embedding):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise EmbeddingError(
                    f"embedding index {index} element {offset} is not a number: {value!r}"
                )
            try:
                number = float(value)
            except (OverflowError, ValueError):
                raise EmbeddingError(
                    f"embedding index {index} element {offset} is not finite"
                ) from None
            if not math.isfinite(number):
                raise EmbeddingError(
                    f"embedding index {index} element {offset} is not finite: {value!r}"
                )
            vector.append(number)
        by_index[index] = vector
    return [by_index[i] for i in range(expected)]


class EmbeddingClient:
    """Talk to an OpenAI-style `/embeddings` endpoint."""

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        timeout: float = 30.0,
        max_retries: int = 3,
        batch_size: int = 32,
        transport: Callable[[str, bytes, float], bytes] | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.max_retries = max_retries
        self.batch_size = batch_size
        self.transport = transport or self._http_transport

    @staticmethod
    def _http_transport(url: str, data: bytes, timeout: float) -> bytes:
        req = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                content_length = resp.headers.get("Content-Length")
                if content_length is not None:
                    try:
                        if int(content_length) > MAX_RESPONSE_BYTES:
                            raise EmbeddingError(
                                f"embedding response Content-Length {content_length} exceeds limit {MAX_RESPONSE_BYTES}"
                            )
                    except ValueError:
                        pass
                payload = resp.read(MAX_RESPONSE_BYTES + 1)
                if len(payload) > MAX_RESPONSE_BYTES:
                    raise EmbeddingError(
                        f"embedding response body exceeds size limit of {MAX_RESPONSE_BYTES} bytes"
                    )
                return payload
        except urllib.error.HTTPError as exc:
            raise EmbeddingError(f"HTTP error {exc.code}: {exc.reason}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise EmbeddingError(f"transport error: {exc}") from exc

    def embed(self, texts: list[str]) -> list[list[float]]:
        if isinstance(texts, str):
            texts = [texts]
        if not texts:
            return []
        results: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            results.extend(self._embed_batch(batch))
        return results

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        body = {"model": self.model, "input": texts}
        data = json.dumps(body, ensure_ascii=False).encode()
        url = f"{self.base_url}/embeddings"
        last_exc: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                raw = self.transport(url, data, self.timeout)
                if len(raw) > MAX_RESPONSE_BYTES:
                    raise EmbeddingError(
                        f"embedding response exceeds {MAX_RESPONSE_BYTES} bytes"
                    )
                payload = json.loads(raw)
                if not isinstance(payload, dict):
                    raise EmbeddingError("expected JSON object in embedding response")
                items = payload.get("data")
                if not isinstance(items, list):
                    raise EmbeddingError("expected 'data' list in embedding response")
                return _validate_vectors(items, len(texts))
            except Exception as exc:
                last_exc = exc
                if attempt + 1 < self.max_retries:
                    time.sleep(0.2 * (attempt + 1))
        raise EmbeddingError(
            f"embedding request failed after {self.max_retries} attempts: {last_exc}"
        ) from last_exc
