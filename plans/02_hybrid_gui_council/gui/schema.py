"""Strict GUI action parsing, GBNF loader, and per-step action-token budgeting.

Python 3.14 stdlib only. Enforces <= 60 action tokens/step (plan.md §4 Step 2.2)
and validates against common.gui_schemas.GuiAction / GUI_ACTION_JSON_SCHEMA.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re

from common.gui_schemas import (
    GUI_ACTION_JSON_SCHEMA,
    MAX_ACTION_TOKENS_DEFAULT,
    GuiAction,
    SchemaError,
)

ACTION_GBNF_PATH = Path(__file__).with_name("action.gbnf")

_TOKEN_CHUNK_RE = re.compile(r"[A-Za-z0-9_]{1,6}|[^\sA-Za-z0-9_]{1,2}")


def load_action_gbnf() -> str:
    """Return the literal GBNF grammar string from gui/action.gbnf."""
    return ACTION_GBNF_PATH.read_text(encoding="utf-8")


def estimate_action_tokens(raw: str) -> int:
    """Deterministic conservative stdlib token estimator for short JSON payloads."""
    if not isinstance(raw, str):
        raise SchemaError("raw action payload must be a string")
    if not raw:
        return 0
    chunk_count = len(_TOKEN_CHUNK_RE.findall(raw))
    char_floor = len(raw) // 5
    return max(chunk_count, char_floor)


@dataclass(frozen=True)
class ActionTokenBudget:
    """Enforces the per-step action-token cap (default 60 tokens/step)."""

    max_tokens: int = MAX_ACTION_TOKENS_DEFAULT

    def check(self, raw_json: str, actual_tokens: int | None = None) -> None:
        if self.max_tokens <= 0:
            raise SchemaError("max_tokens must be positive")
        if actual_tokens is not None and actual_tokens > self.max_tokens:
            raise SchemaError(
                f"actual action token count {actual_tokens} exceeds budget {self.max_tokens}"
            )
        estimated = estimate_action_tokens(raw_json)
        if estimated > self.max_tokens:
            raise SchemaError(
                f"estimated action token count {estimated} exceeds budget {self.max_tokens}"
            )


def _validate_schema_bounds(data: dict) -> None:
    """Enforce GUI_ACTION_JSON_SCHEMA numeric bounds and non-bool integer checks."""
    for coord, limit in (("x", 7680), ("y", 4320)):
        val = data.get(coord)
        if val is not None:
            if isinstance(val, bool) or not isinstance(val, int) or not (0 <= val <= limit):
                raise SchemaError(f"{coord} must be an integer in 0..{limit}")

    for delta in ("scroll_dx", "scroll_dy"):
        val = data.get(delta)
        if val is not None:
            if isinstance(val, bool) or not isinstance(val, int) or not (-50 <= val <= 50):
                raise SchemaError(f"{delta} must be an integer in -50..50")

    keys = data.get("keys")
    if keys is not None:
        if not isinstance(keys, list) or not all(isinstance(k, str) and len(k) <= 24 for k in keys):
            raise SchemaError("keys must be strings <= 24 chars")

    window_title = data.get("window_title")
    if window_title is not None:
        if not isinstance(window_title, str) or len(window_title) > 120:
            raise SchemaError("window_title must be a string <= 120 chars")


def parse_action_json(raw: str) -> GuiAction:
    """Parse strict single-object GUI action JSON, rejecting prose or markdown fences."""
    if not isinstance(raw, str):
        raise SchemaError("GUI action payload must be a string")
    stripped = raw.strip()
    if not stripped or "```" in stripped:
        raise SchemaError("GUI action must not be empty or contain markdown fences")
    if not (stripped.startswith("{") and stripped.endswith("}")):
        raise SchemaError("GUI action must be a single JSON object without surrounding prose")

    try:
        data = json.loads(stripped)
    except (json.JSONDecodeError, RecursionError, ValueError) as exc:
        raise SchemaError(f"invalid GUI action JSON: {exc}") from exc

    if not isinstance(data, dict):
        raise SchemaError("GUI action JSON must decode to an object")

    _validate_schema_bounds(data)
    return GuiAction.from_dict(data)


def validate_action_budget(
    raw: str,
    max_tokens: int = MAX_ACTION_TOKENS_DEFAULT,
    actual_tokens: int | None = None,
) -> GuiAction:
    """Enforce ActionTokenBudget and return the validated GuiAction."""
    ActionTokenBudget(max_tokens=max_tokens).check(raw, actual_tokens=actual_tokens)
    return parse_action_json(raw)


def openai_response_format() -> dict:
    """Strict OpenAI response_format payload compatible with llama-server and flm serve."""
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "gui_action",
            "schema": GUI_ACTION_JSON_SCHEMA,
            "strict": True,
        },
    }
