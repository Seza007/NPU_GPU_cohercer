"""Shared wire schemas for GUI computer-use actions, safety policy, and parity checks.

Python 3.14 stdlib only. Imported by gui/, parity/, and bench/ so contracts stay unified.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from common.schemas import OutboundRequest, SchemaError

VALID_GUI_ACTIONS = (
    "click",
    "double_click",
    "right_click",
    "type_text",
    "hotkey",
    "scroll",
    "wait",
    "escalate_cloud",
    "done",
)

MAX_GUI_TEXT_LEN = 240
MAX_TARGET_LABEL_LEN = 120
MAX_REASONING_BRIEF_LEN = 120
MAX_ACTION_TOKENS_DEFAULT = 60

GUI_ACTION_JSON_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["action", "target_label", "frame_sha256", "step_id"],
    "properties": {
        "action": {"type": "string", "enum": list(VALID_GUI_ACTIONS)},
        "x": {"anyOf": [{"type": "integer", "minimum": 0, "maximum": 7680}, {"type": "null"}]},
        "y": {"anyOf": [{"type": "integer", "minimum": 0, "maximum": 4320}, {"type": "null"}]},
        "text": {"anyOf": [{"type": "string", "maxLength": MAX_GUI_TEXT_LEN}, {"type": "null"}]},
        "keys": {
            "anyOf": [
                {"type": "array", "maxItems": 4, "items": {"type": "string", "maxLength": 24}},
                {"type": "null"},
            ]
        },
        "scroll_dx": {"anyOf": [{"type": "integer", "minimum": -50, "maximum": 50}, {"type": "null"}]},
        "scroll_dy": {"anyOf": [{"type": "integer", "minimum": -50, "maximum": 50}, {"type": "null"}]},
        "target_label": {"type": "string", "maxLength": MAX_TARGET_LABEL_LEN},
        "frame_sha256": {"type": "string", "minLength": 16, "maxLength": 64},
        "step_id": {"type": "integer", "minimum": 1},
        "reasoning_brief": {"anyOf": [{"type": "string", "maxLength": MAX_REASONING_BRIEF_LEN}, {"type": "null"}]},
        "window_title": {"anyOf": [{"type": "string", "maxLength": 120}, {"type": "null"}]},
    },
}


@dataclass(frozen=True)
class FrameStamp:
    """Immutable identity of one captured desktop frame (prevents stale-frame actions)."""
    frame_sha256: str
    step_id: int
    width: int
    height: int
    ts: str
    mode: str = "1080p"  # "1080p" | "720p_overview" | "roi_crop"
    window_title: str = ""
    roi_origin: tuple[int, int] = (0, 0)

    def visual_token_estimate(self) -> int:
        """Inkling 2 Mini ViT geometry: 20x20 patches with 2x2 merge = 40 px/token (V11/V22)."""
        cols = (self.width + 39) // 40
        rows = (self.height + 39) // 40
        return cols * rows


@dataclass(frozen=True)
class GuiAction:
    """One bounded GUI step action emitted by the local VLM."""
    action: str
    target_label: str
    frame_sha256: str
    step_id: int
    x: int | None = None
    y: int | None = None
    text: str | None = None
    keys: list[str] | None = None
    scroll_dx: int | None = None
    scroll_dy: int | None = None
    reasoning_brief: str | None = None
    window_title: str | None = None
    escalation: OutboundRequest | None = None

    def validate(self) -> "GuiAction":
        if self.action not in VALID_GUI_ACTIONS:
            raise SchemaError(f"bad GUI action {self.action!r}")
        if not isinstance(self.target_label, str) or len(self.target_label) > MAX_TARGET_LABEL_LEN:
            raise SchemaError("bad target_label")
        if not isinstance(self.frame_sha256, str) or not (16 <= len(self.frame_sha256) <= 64):
            raise SchemaError("bad frame_sha256")
        if not isinstance(self.step_id, int) or isinstance(self.step_id, bool) or self.step_id < 1:
            raise SchemaError("bad step_id")
        if self.action in {"click", "double_click", "right_click"}:
            if not isinstance(self.x, int) or not isinstance(self.y, int) or self.x < 0 or self.y < 0:
                raise SchemaError(f"{self.action} requires non-negative integer x, y")
        if self.action == "type_text":
            if not isinstance(self.text, str) or not self.text or len(self.text) > MAX_GUI_TEXT_LEN:
                raise SchemaError("type_text requires non-empty text <= 240 chars")
        if self.action == "hotkey":
            if not isinstance(self.keys, list) or not (1 <= len(self.keys) <= 4):
                raise SchemaError("hotkey requires 1..4 key names")
        if self.reasoning_brief is not None and len(self.reasoning_brief) > MAX_REASONING_BRIEF_LEN:
            raise SchemaError("reasoning_brief exceeds max length")
        if self.escalation is not None:
            self.escalation.validate()
        return self

    @classmethod
    def from_dict(cls, d: dict) -> "GuiAction":
        allowed = {
            "action", "target_label", "frame_sha256", "step_id",
            "x", "y", "text", "keys", "scroll_dx", "scroll_dy",
            "reasoning_brief", "window_title", "escalation",
        }
        extra = set(d) - allowed
        if extra:
            raise SchemaError(f"unexpected GuiAction fields {sorted(extra)}")
        data = dict(d)
        if data.get("escalation") is not None and not isinstance(data["escalation"], OutboundRequest):
            data["escalation"] = OutboundRequest.from_dict(data["escalation"])
        try:
            return cls(**data).validate()
        except TypeError as exc:
            raise SchemaError(str(exc)) from exc

    def to_dict(self) -> dict:
        d = asdict(self)
        if self.escalation is None:
            d.pop("escalation", None)
        return d

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True)


@dataclass(frozen=True)
class PolicyDecision:
    allowed: bool
    needs_confirmation: bool
    risk_class: str  # "safe" | "destructive" | "blocked_injection" | "blocked_secret" | "blocked_window" | "blocked_stale"
    reason: str


@dataclass(frozen=True)
class BoundingBox:
    x1: int
    y1: int
    x2: int
    y2: int

    def contains(self, x: int, y: int) -> bool:
        return self.x1 <= x <= self.x2 and self.y1 <= y <= self.y2


@dataclass(frozen=True)
class ParitySummary:
    total_screenshots: int
    click_matches: int
    click_agreement: float
    tool_runs: int
    tool_regressions: int
    task_gate_passed: bool
    embedding_rel_l2: float | None = None
    embedding_cosine: float | None = None
    canary_baseline_rel_l2: float | None = None
    canary_passed: bool = True
    notes: list[str] = field(default_factory=list)
