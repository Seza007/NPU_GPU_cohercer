"""Client that asks the brain to produce an OutboundRequest.

Supports either a GBNF grammar or ``response_format: json_schema``.
"""

from __future__ import annotations
import json
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable
from brain.client import ChatError, post_json
from common.config import load
from common.schemas import OutboundRequest, SchemaError, OUTBOUND_JSON_SCHEMA


class BrainRequestError(Exception):
    """Raised when the brain client cannot obtain a valid OutboundRequest."""


MAX_BRAIN_BYTES = 1 << 20


class _CappedResponse:
    """Context-manager wrapper that refuses to return more than MAX_BRAIN_BYTES."""

    def __init__(self, resp):
        self._resp = resp

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self._resp.close()
        return False

    def read(self, *_args) -> bytes:
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = self._resp.read(65536)
            if not chunk:
                break
            total += len(chunk)
            if total > MAX_BRAIN_BYTES:
                raise BrainRequestError("brain response exceeds size limit")
            chunks.append(chunk)
        return b"".join(chunks)


def _capped_urlopen(req, timeout):
    """urlopen replacement: status-only HTTP errors, closed responses, capped bodies."""
    try:
        resp = urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as exc:
        exc.close()
        raise BrainRequestError(f"brain returned HTTP {exc.code}") from None
    return _CappedResponse(resp)


def _default_post(
    url: str, headers: dict[str, str], body: dict, timeout: float = 30.0
) -> dict:
    """Use the brain package's shared OpenAI-compatible JSON transport, size-capped."""
    try:
        return post_json(url, headers, body, timeout, transport=_capped_urlopen)
    except BrainRequestError:
        raise
    except ChatError as exc:
        raise BrainRequestError(f"brain request failed: {exc}") from exc


class BrainClient:
    def __init__(
        self,
        config: dict | None = None,
        post: Callable[[str, dict[str, str], dict], dict] | None = None,
    ):
        self.config = config or load()
        self._post = post or _default_post

    def request(
        self,
        prompt: str,
        *,
        grammar: str | None = None,
        response_format: dict | None = None,
    ) -> OutboundRequest:
        """Ask the brain for an sanitized OutboundRequest.

        Exactly one of *grammar* or *response_format* should be supplied.
        *grammar* is a literal GBNF grammar string; *response_format* is the
        OpenAI ``response_format`` object (e.g. ``{"type": "json_schema", ...}``).
        """
        body: dict = {
            "model": self.config["brain"]["model"],
            "messages": [{"role": "user", "content": prompt}],
        }
        if grammar is not None and response_format is not None:
            raise BrainRequestError("supply grammar or response_format, not both")
        if grammar is not None:
            body["grammar"] = grammar
        elif response_format is not None:
            body["response_format"] = response_format
        else:
            raise BrainRequestError("supply grammar or response_format")

        url = self.config["brain"]["base_url"].rstrip("/") + "/chat/completions"
        raw = self._post(url, {"Content-Type": "application/json"}, body)
        # Every malformed reply surfaces as BrainRequestError. Messages never
        # echo the reply, so bad output does not end up in logs.
        try:
            content = raw["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise BrainRequestError("malformed brain response") from exc
        if not isinstance(content, str):
            raise BrainRequestError("brain reply content is not a string")
        try:
            data = json.loads(content)
        except (ValueError, RecursionError) as exc:
            raise BrainRequestError("brain did not return JSON") from exc
        if not isinstance(data, dict):
            raise BrainRequestError("brain reply is not a JSON object")
        try:
            return OutboundRequest.from_dict(data)
        except (SchemaError, TypeError, ValueError) as exc:
            raise BrainRequestError("brain returned invalid OutboundRequest") from exc


def from_prompt(
    prompt: str,
    *,
    grammar_path: str | None = None,
    use_response_format: bool = False,
) -> OutboundRequest:
    """Convenience wrapper that reads config and asks the brain."""
    client = BrainClient()
    grammar = None
    response_format = None
    if grammar_path:
        grammar = Path(grammar_path).read_text(encoding="utf-8")
    if use_response_format:
        response_format = {
            "type": "json_schema",
            "json_schema": {
                "name": "outbound_request",
                "schema": OUTBOUND_JSON_SCHEMA,
                "strict": True,
            },
        }
    return client.request(prompt, grammar=grammar, response_format=response_format)
