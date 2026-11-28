"""Helpers for llama-server slot save/restore."""
from __future__ import annotations

import json
import urllib.request


MAX_RESPONSE_BYTES = 4 * 1024 * 1024


class SlotError(RuntimeError):
    pass


def _slot_request(base_url: str, slot_id: int | str, action: str, filename: str) -> dict:
    url = f"{base_url.rstrip('/')}/slots/{slot_id}?action={action}"
    data = json.dumps({"filename": filename}, ensure_ascii=False).encode()
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=30.0) as resp:
            try:
                payload = resp.read(MAX_RESPONSE_BYTES + 1)
            except TypeError:
                payload = resp.read()
            if len(payload) > MAX_RESPONSE_BYTES:
                raise SlotError(f"slot {action} response exceeds limit of {MAX_RESPONSE_BYTES} bytes")
    except SlotError:
        raise
    except Exception as exc:
        raise SlotError(f"slot {action} failed: {exc}") from exc
    if not payload:
        return {}
    try:
        decoded = json.loads(payload)
    except json.JSONDecodeError as exc:
        raise SlotError("invalid JSON from slot endpoint") from exc
    if not isinstance(decoded, dict):
        raise SlotError(f"expected JSON object from slot endpoint, got {type(decoded).__name__}")
    return decoded


def save(base_url: str, slot_id: int | str, filename: str) -> dict:
    return _slot_request(base_url, slot_id, "save", filename)


def restore(base_url: str, slot_id: int | str, filename: str) -> dict:
    return _slot_request(base_url, slot_id, "restore", filename)
