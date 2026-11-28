"""Core GUI capture, action-schema budgeting, and input dispatch primitives.

Intentionally keeps policy/loop imports out of module initialization so core
primitives stay decoupled from higher-level policy and orchestration layers.
"""
from __future__ import annotations

from gui.capture import (
    CapturedFrame,
    ScreenCapture,
    compute_roi_box,
    map_roi_to_screen,
    visual_tokens_for,
)
from gui.input import DispatchResult, InputDispatcher
from gui.schema import (
    ACTION_GBNF_PATH,
    ActionTokenBudget,
    estimate_action_tokens,
    load_action_gbnf,
    openai_response_format,
    parse_action_json,
    validate_action_budget,
)

__all__ = [
    "ACTION_GBNF_PATH",
    "ActionTokenBudget",
    "CapturedFrame",
    "DispatchResult",
    "InputDispatcher",
    "ScreenCapture",
    "compute_roi_box",
    "estimate_action_tokens",
    "load_action_gbnf",
    "map_roi_to_screen",
    "openai_response_format",
    "parse_action_json",
    "validate_action_budget",
    "visual_tokens_for",
]
