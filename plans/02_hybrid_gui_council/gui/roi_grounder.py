"""Playbook F1: Two-Stage 720p Overview + 480x480 ROI Precision Grounder.

Python 3.14 stdlib only (plus internal ``common`` and ``gui`` modules).
Implements plan.md §5 Playbook F1:
  Stage 1: Capture 720p_overview (1280x720 -> 576 visual tokens) for coarse selection.
  Stage 2: For positional actions, capture 480x480 roi_crop (144 visual tokens)
           centered on the scaled coarse target for precision coordinate refinement.
Total: 576 + 144 = 720 visual tokens vs 1,296 at 1080p (~44.44% token savings),
or 576 tokens (~55.56% savings) when non-positional actions short-circuit Stage 2.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable

from common.gui_schemas import FrameStamp, GuiAction, SchemaError
from gui.capture import (
    CapturedFrame,
    ScreenCapture,
    compute_roi_box,
    map_roi_to_screen,
    visual_tokens_for,
)

POSITIONAL_ACTIONS = frozenset({"click", "double_click", "right_click"})
NON_POSITIONAL_ACTIONS = frozenset(
    {"done", "wait", "hotkey", "type_text", "escalate_cloud", "scroll"}
)


@dataclass(frozen=True)
class TwoStageResult:
    """Outcome and exact visual-token accounting of a Playbook F1 grounding pass."""

    final_action: GuiAction
    overview_stamp: FrameStamp
    roi_stamp: FrameStamp | None
    roi_box: tuple[int, int, int, int] | None
    overview_tokens: int
    roi_tokens: int
    total_visual_tokens: int
    baseline_1080p_tokens: int
    token_savings_pct: float


def scale_overview_to_screen(
    ox: int,
    oy: int,
    *,
    overview_width: int = 1280,
    overview_height: int = 720,
    screen_width: int = 1920,
    screen_height: int = 1080,
) -> tuple[int, int]:
    """Map coarse 720p overview coordinates (ox, oy) to clamped 1080p screen (sx, sy)."""
    if (
        isinstance(ox, bool)
        or isinstance(oy, bool)
        or not isinstance(ox, int)
        or not isinstance(oy, int)
    ):
        raise ValueError("overview coordinates ox and oy must be integers")
    if (
        overview_width <= 0
        or overview_height <= 0
        or screen_width <= 0
        or screen_height <= 0
    ):
        raise ValueError("overview and screen dimensions must be positive")

    raw_x = round(ox * screen_width / overview_width)
    raw_y = round(oy * screen_height / overview_height)
    sx = max(0, min(raw_x, screen_width - 1))
    sy = max(0, min(raw_y, screen_height - 1))
    return (sx, sy)


def _coerce_gui_action(value: object) -> GuiAction:
    if isinstance(value, GuiAction):
        return value.validate()
    if isinstance(value, dict):
        return GuiAction.from_dict(value)
    raise TypeError(
        f"vision_fn must return GuiAction or dict, got {type(value).__name__}"
    )


class TwoStageRoiGrounder:
    """Two-stage 720p overview + 480x480 ROI crop precision grounder (Playbook F1)."""

    def __init__(
        self,
        capture: ScreenCapture,
        vision_fn: Callable[[CapturedFrame], GuiAction],
        *,
        screen_width: int = 1920,
        screen_height: int = 1080,
        crop_size: int = 480,
    ) -> None:
        if not callable(vision_fn):
            raise TypeError("vision_fn must be callable")
        if screen_width <= 0 or screen_height <= 0 or crop_size <= 0:
            raise ValueError("screen_width, screen_height, and crop_size must be positive")
        self.capture = capture
        self.vision_fn = vision_fn
        self.screen_width = int(screen_width)
        self.screen_height = int(screen_height)
        self.crop_size = int(crop_size)

    def ground(self, *, window_title: str = "", ocr_text: str = "") -> TwoStageResult:
        """Execute Playbook F1 two-stage grounding and return TwoStageResult."""
        baseline_1080p_tokens = visual_tokens_for(self.screen_width, self.screen_height)

        # Stage 1: 720p overview capture (1280x720 -> 576 Inkling ViT tokens)
        overview_frame = self.capture.capture(
            mode="720p_overview",
            window_title=window_title,
            ocr_text=ocr_text,
        )
        overview_tokens = overview_frame.stamp.visual_token_estimate()
        coarse_action = _coerce_gui_action(self.vision_fn(overview_frame))

        if coarse_action.action not in POSITIONAL_ACTIONS:
            final_window = (
                coarse_action.window_title
                if coarse_action.window_title is not None
                else (window_title or None)
            )
            final_action = replace(
                coarse_action,
                frame_sha256=overview_frame.stamp.frame_sha256,
                step_id=overview_frame.stamp.step_id,
                window_title=final_window,
            ).validate()
            total_visual_tokens = overview_tokens
            token_savings_pct = (
                (baseline_1080p_tokens - total_visual_tokens) / baseline_1080p_tokens
            ) * 100.0
            return TwoStageResult(
                final_action=final_action,
                overview_stamp=overview_frame.stamp,
                roi_stamp=None,
                roi_box=None,
                overview_tokens=overview_tokens,
                roi_tokens=0,
                total_visual_tokens=total_visual_tokens,
                baseline_1080p_tokens=baseline_1080p_tokens,
                token_savings_pct=token_savings_pct,
            )

        # Stage 2: Map coarse 720p coordinates to 1080p and capture 480x480 ROI crop
        assert coarse_action.x is not None and coarse_action.y is not None
        cx, cy = scale_overview_to_screen(
            coarse_action.x,
            coarse_action.y,
            overview_width=overview_frame.stamp.width,
            overview_height=overview_frame.stamp.height,
            screen_width=self.screen_width,
            screen_height=self.screen_height,
        )
        roi_box = compute_roi_box(
            cx,
            cy,
            self.screen_width,
            self.screen_height,
            self.crop_size,
        )

        roi_frame = self.capture.capture(
            mode="roi_crop",
            roi=roi_box,
            window_title=window_title,
            ocr_text=ocr_text,
        )
        roi_tokens = roi_frame.stamp.visual_token_estimate()
        refined_action = _coerce_gui_action(self.vision_fn(roi_frame))

        if refined_action.action not in POSITIONAL_ACTIONS:
            raise SchemaError(
                f"Stage 2 ROI vision output must be positional, got {refined_action.action!r}"
            )
        if refined_action.x is None or refined_action.y is None:
            raise SchemaError("Stage 2 ROI vision output must include integer x, y")

        raw_sx, raw_sy = map_roi_to_screen(
            refined_action.x,
            refined_action.y,
            roi_frame.stamp.roi_origin,
        )
        sx = max(0, min(raw_sx, self.screen_width - 1))
        sy = max(0, min(raw_sy, self.screen_height - 1))

        final_window = (
            refined_action.window_title
            if refined_action.window_title is not None
            else (
                coarse_action.window_title
                if coarse_action.window_title is not None
                else (window_title or None)
            )
        )
        final_action = GuiAction(
            action=refined_action.action,
            target_label=refined_action.target_label or coarse_action.target_label,
            frame_sha256=roi_frame.stamp.frame_sha256,
            step_id=roi_frame.stamp.step_id,
            x=sx,
            y=sy,
            text=refined_action.text,
            keys=refined_action.keys,
            scroll_dx=refined_action.scroll_dx,
            scroll_dy=refined_action.scroll_dy,
            reasoning_brief=refined_action.reasoning_brief or coarse_action.reasoning_brief,
            window_title=final_window,
            escalation=refined_action.escalation,
        ).validate()

        total_visual_tokens = overview_tokens + roi_tokens
        token_savings_pct = (
            (baseline_1080p_tokens - total_visual_tokens) / baseline_1080p_tokens
        ) * 100.0
        return TwoStageResult(
            final_action=final_action,
            overview_stamp=overview_frame.stamp,
            roi_stamp=roi_frame.stamp,
            roi_box=roi_box,
            overview_tokens=overview_tokens,
            roi_tokens=roi_tokens,
            total_visual_tokens=total_visual_tokens,
            baseline_1080p_tokens=baseline_1080p_tokens,
            token_savings_pct=token_savings_pct,
        )
