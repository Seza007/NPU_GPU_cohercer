"""NPU mod client: judge an OutboundRequest for leaks."""

from __future__ import annotations
import json
import http.client
import urllib.parse
from typing import Callable
from common.config import load
from common.schemas import OutboundRequest, ModVerdict, MOD_VERDICT_JSON_SCHEMA


class ModError(Exception):
    """Raised when the mod client cannot communicate with the NPU endpoint."""


_SYSTEM_PROMPT = (
    "You are a privacy gate. Examine the outbound request below. "
    "Return a JSON object with exactly three fields: "
    "\"leaky\" (boolean), \"suspect_spans\" (list of strings), and "
    "\"rewrite\" (a cleaned OutboundRequest or null). "
    "If the request contains project-specific names, paths, IPs, emails, "
    "hostnames, part numbers, secrets, or identifiers, set leaky=true. "
    "If you can rewrite the request to remove the leak while keeping the "
    "technical question intact, put the rewrite in the rewrite field. "
    "Return only the JSON object, no commentary."
)


MAX_REPLY_BYTES = 1 << 20


def _read_capped(resp) -> bytes:
    """Read a reply body, failing as soon as it exceeds MAX_REPLY_BYTES."""
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = resp.read(65536)
        if not chunk:
            break
        total += len(chunk)
        if total > MAX_REPLY_BYTES:
            raise ModError("mod reply exceeds size limit")
        chunks.append(chunk)
    return b"".join(chunks)


def _default_post(
    url: str, headers: dict[str, str], body: dict, timeout: float = 30.0
) -> dict:
    """POST JSON to *url* and return the decoded JSON reply.

    Errors report only the HTTP status, never the reply body.
    """
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme == "https":
        conn: http.client.HTTPConnection = http.client.HTTPSConnection(
            parsed.hostname, parsed.port or 443, timeout=timeout
        )
    else:
        conn = http.client.HTTPConnection(
            parsed.hostname, parsed.port or 80, timeout=timeout
        )
    try:
        conn.request(
            "POST",
            parsed.path or "/",
            body=json.dumps(body, ensure_ascii=False).encode(),
            headers=headers,
        )
        resp = conn.getresponse()
        try:
            if resp.status != 200:
                raise ModError(f"mod returned HTTP {resp.status}")
            data = _read_capped(resp)
        finally:
            resp.close()
        return json.loads(data.decode("utf-8"))
    finally:
        conn.close()


class ModClient:
    """Client for the local NPU mod model."""

    def __init__(
        self,
        config: dict | None = None,
        post: Callable[[str, dict[str, str], dict], dict] | None = None,
    ):
        self.config = config or load()
        self._post = post or _default_post

    def judge(self, request: OutboundRequest) -> ModVerdict:
        """Return the mod's verdict on *request*.

        A malformed reply is treated as leaky (fail-closed).
        """
        body = {
            "model": self.config["npu"]["mod_model"],
            "messages": [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": request.to_json()},
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "mod_verdict",
                    "schema": MOD_VERDICT_JSON_SCHEMA,
                    "strict": True,
                },
            },
        }
        url = self.config["npu"]["base_url"].rstrip("/") + "/chat/completions"
        try:
            raw = self._post(url, {"Content-Type": "application/json"}, body)
            content = raw["choices"][0]["message"]["content"]
            data = json.loads(content)
        except Exception:
            # Fail closed: any malformed or unreachable mod is treated as leaky.
            return ModVerdict(leaky=True, suspect_spans=["<mod parse error>"], rewrite=None)

        try:
            return ModVerdict.from_dict(data)
        except Exception:
            return ModVerdict(leaky=True, suspect_spans=["<mod schema error>"], rewrite=None)
