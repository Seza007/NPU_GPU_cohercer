"""Cloud client: send only an ApprovedRequest in a fixed generic prompt.

An ApprovedRequest is issued by the pipeline from one canonical JSON string
(``OutboundRequest.to_json()``) taken after scrub#2 and before approval.
``CloudClient.send`` re-verifies the stored SHA-256 and builds the prompt only
from those verified bytes, so mutating the approver's copy or the request
object after approval cannot change what leaves the machine.
"""

from __future__ import annotations
import hashlib
import json
import http.client
import os
import urllib.parse
from typing import Callable
from common.config import load
from common.schemas import OutboundRequest


_APPROVAL_CAPABILITY = object()

# Upper bound on a cloud reply body. Anything larger is rejected unparsed.
MAX_RESPONSE_BYTES = 1 << 20


class CloudError(RuntimeError):
    """Cloud transport or reply failure.

    Messages carry status codes and fixed text only. They never include the
    upstream response body or the API key.
    """


class CloudTransportError(CloudError, OSError):
    """Network-level failure (refused/reset/timeout). Message never carries upstream text."""


class CloudDecodeError(CloudError, ValueError):
    """The reply was not valid JSON. Message never carries upstream text."""


def _digest(payload: str) -> str:
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class ApprovedRequest:
    """Pipeline-issued capability for a request cleared by scrub#2 and approval."""

    __slots__ = ("_payload", "_sha256", "_capability")

    def __init__(self, request: OutboundRequest, *, _capability=None,
                 _expected_json: str | None = None):
        if _capability is not _APPROVAL_CAPABILITY:
            raise TypeError("ApprovedRequest can only be issued by the gate pipeline")
        payload = request.to_json()
        if _expected_json is not None and payload != _expected_json:
            raise ValueError("request does not match the bytes that were approved")
        object.__setattr__(self, "_payload", payload)
        object.__setattr__(self, "_sha256", _digest(payload))
        object.__setattr__(self, "_capability", _capability)

    @property
    def request(self) -> OutboundRequest:
        # Return a fresh schema-validated snapshot so callers cannot mutate the
        # request after the gate has approved it.
        return OutboundRequest.from_dict(json.loads(self._payload))

    @property
    def sha256(self) -> str:
        """SHA-256 (hex) of the exact approved JSON bytes."""
        return self._sha256

    def __setattr__(self, name, value):
        raise AttributeError("ApprovedRequest is immutable")

    def __copy__(self):
        raise TypeError("ApprovedRequest cannot be copied")

    def __deepcopy__(self, memo):
        raise TypeError("ApprovedRequest cannot be copied")

    def __reduce__(self):
        raise TypeError("ApprovedRequest cannot be pickled")


def _approved_after_gate(request: OutboundRequest, *,
                         expected_json: str | None = None) -> ApprovedRequest:
    return ApprovedRequest(request, _capability=_APPROVAL_CAPABILITY,
                           _expected_json=expected_json)


def _read_capped(resp) -> bytes:
    """Read a response body, failing as soon as it exceeds MAX_RESPONSE_BYTES."""
    chunks: list[bytes] = []
    total = 0
    while True:
        try:
            chunk = resp.read(65536)
        except TypeError:
            # File-like objects whose read() takes no size argument: read once and
            # let the cap below reject an oversize body.
            chunk = resp.read()
            if not chunk:
                break
            total += len(chunk)
            if total > MAX_RESPONSE_BYTES:
                raise CloudError("cloud response exceeds size limit")
            chunks.append(chunk)
            break
        if not chunk:
            break
        total += len(chunk)
        if total > MAX_RESPONSE_BYTES:
            raise CloudError("cloud response exceeds size limit")
        chunks.append(chunk)
    return b"".join(chunks)


def _default_post(
    url: str, headers: dict[str, str], body: dict, timeout: float = 60.0
) -> dict:
    """POST JSON to *url* and return the decoded JSON reply.

    Raises CloudError (a RuntimeError) on a non-200 status or an oversize body,
    reporting only the status. Invalid JSON raises ValueError.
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
                raise CloudError(f"cloud returned HTTP {resp.status}")
            data = _read_capped(resp)
        finally:
            resp.close()
        return json.loads(data.decode("utf-8"))
    finally:
        conn.close()


class CloudClient:
    """OpenAI-compatible client that sends only a generic prompt."""

    def __init__(
        self,
        config: dict | None = None,
        post: Callable[[str, dict[str, str], dict], dict] | None = None,
        env: dict[str, str] | None = None,
    ):
        self.config = config or load()
        self._post = post or _default_post
        self._env = env if env is not None else os.environ

    def _api_key(self) -> str:
        env_var = self.config["cloud"]["api_key_env"]
        key = self._env.get(env_var)
        if not key:
            raise CloudError("cloud API key is unavailable")
        return key

    def _prompt(self, request: OutboundRequest) -> str:
        lines = [
            "You are a helpful technical advisor. Answer only the generic question below.",
            "Do not use any project-specific context.",
            "",
            f"Problem class: {request.problem_class}",
            f"Setup: {request.abstract_setup}",
            f"Question: {request.question}",
        ]
        if request.constraints:
            lines.append("Constraints:")
            for constraint in request.constraints:
                lines.append(f"- {constraint}")
        return "\n".join(lines)

    def send(self, approved: ApprovedRequest) -> dict:
        """Send the approved request to the cloud.

        Raises:
            TypeError: if *approved* is not an :class:`ApprovedRequest` issued
                by the pipeline.
            CloudError: if the approved bytes fail their hash check, the API
                key is missing, the transport fails, or the reply is not a
                JSON object. CloudError is a RuntimeError.
        """
        if (not isinstance(approved, ApprovedRequest)
                or getattr(approved, "_capability", None) is not _APPROVAL_CAPABILITY):
            raise TypeError("cloud.send requires an ApprovedRequest")

        payload = approved._payload
        digest = getattr(approved, "_sha256", None)
        if digest is not None and _digest(payload) != digest:
            raise CloudError("approved request changed after approval; not sent")

        # The prompt is derived only from the verified approved bytes.
        request = OutboundRequest.from_dict(json.loads(payload))
        key = self._api_key()
        body = {
            "model": self.config["cloud"]["model"],
            "messages": [{"role": "user", "content": self._prompt(request)}],
        }
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {key}",
        }
        url = self.config["cloud"]["base_url"].rstrip("/") + "/chat/completions"
        try:
            raw = self._post(url, headers, body)
        except CloudError:
            raise
        except ValueError:
            # Includes JSONDecodeError/UnicodeDecodeError. Fixed message: never
            # echo upstream text, which could contain credentials.
            raise CloudDecodeError("cloud reply is not valid JSON") from None
        except (OSError, http.client.HTTPException):
            raise CloudTransportError("cloud request failed") from None
        except Exception:
            raise CloudError("cloud request failed") from None
        # The reply must be a JSON object. Callers read what they need from "raw";
        # requiring a specific provider layout here would break OpenAI-compatible
        # servers that differ slightly.
        if not isinstance(raw, dict):
            raise CloudError("cloud reply has invalid shape")
        return {"raw": raw}
