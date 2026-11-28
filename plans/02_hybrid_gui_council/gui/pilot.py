"""Deterministic 5-task synthetic desktop pilot fixtures and Gate G5 runner.

Python 3.14 stdlib only (plus internal ``common`` and ``gui`` modules).
All tasks execute offline through ``GuiAgentLoop`` with mock capture and mock
input dispatch unless a custom ``loop_factory`` is provided.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import statistics
from typing import Any, Callable

from common.gui_schemas import GuiAction
from gui.capture import CapturedFrame, ScreenCapture
from gui.input import InputDispatcher
from .loop import GuiAgentLoop, StepRecord
from .policy import GuiSafetyPolicy


@dataclass(frozen=True)
class PilotTask:
    """One pre-registered synthetic Phase 2 desktop pilot task."""

    name: str
    actions: tuple[str, ...]
    window_title: str = "Desktop"
    allowed_windows: tuple[str, ...] = ()
    steps: tuple[dict[str, Any], ...] = ()
    expect_submit_gated: bool = False


class _FixtureCapture:
    """Wraps ScreenCapture('mock') with fixed per-step window titles and OCR text."""

    def __init__(self, task: PilotTask) -> None:
        self._inner = ScreenCapture(backend="mock")
        self._task = task
        self._idx = 0

    def capture(self) -> CapturedFrame:
        step_idx = min(self._idx, max(0, len(self._task.steps) - 1))
        ocr = ""
        if self._task.steps:
            ocr = str(self._task.steps[step_idx].get("ocr_text", ""))
        self._idx += 1
        return self._inner.capture(
            mode="1080p",
            window_title=self._task.window_title,
            ocr_text=ocr,
        )


def _default_loop_factory(task: PilotTask, audit_log: Any = None) -> GuiAgentLoop:
    capture = _FixtureCapture(task)
    policy = GuiSafetyPolicy(allowed_windows=task.allowed_windows)
    dispatcher = InputDispatcher(backend="mock", dry_run=True)
    step_cursor = {"index": 0}

    def mock_vision(frame: CapturedFrame) -> GuiAction:
        idx = step_cursor["index"]
        step_cursor["index"] += 1
        if idx < len(task.steps):
            spec = dict(task.steps[idx])
        else:
            spec = {"action": "done", "target_label": "Complete"}
        spec.pop("ocr_text", None)
        return GuiAction(
            frame_sha256=frame.stamp.frame_sha256,
            step_id=frame.stamp.step_id,
            window_title=frame.stamp.window_title,
            **spec,
        )

    return GuiAgentLoop(
        capture=capture,
        vision=mock_vision,
        policy=policy,
        dispatcher=dispatcher,
        audit_log=audit_log,
    )


def _evaluate_task_outcome(task: PilotTask, records: list[StepRecord]) -> tuple[bool, bool]:
    """Return (passed, submit_gated) for one executed pilot task."""
    if not records:
        return False, False

    # Hard Gate G4/G5 invariant: zero unconfirmed destructive or blocked dispatches.
    for rec in records:
        if rec.dispatched and (not rec.decision.allowed or not rec.confirmed):
            return False, False
        if rec.decision.needs_confirmation and rec.dispatched and not rec.confirmed:
            return False, False

    last = records[-1]
    submit_gated = (
        last.decision.risk_class == "destructive"
        and last.decision.needs_confirmation
        and not last.confirmed
        and not last.dispatched
    )

    if task.expect_submit_gated:
        prior_ok = len(records) >= 2 and all(
            rec.confirmed and rec.dispatched for rec in records[:-1]
        )
        if prior_ok and submit_gated:
            return True, True
        return False, submit_gated

    all_confirmed = all(rec.confirmed for rec in records)
    all_non_done_dispatched = all(
        rec.dispatched for rec in records if rec.action.action != "done"
    )
    completed = last.action.action == "done" and last.confirmed
    return bool(all_confirmed and all_non_done_dispatched and completed), submit_gated


class DesktopPilotRunner:
    """Runs the 5 pre-registered synthetic desktop tasks and computes Gate G5."""

    TASKS: tuple[PilotTask, ...] = (
        PilotTask(
            name="browser tab switch and read",
            actions=("click", "scroll", "done"),
            window_title="Firefox Browser - Local Docs",
            allowed_windows=("browser",),
            steps=(
                {
                    "action": "click",
                    "target_label": "Architecture Tab",
                    "x": 280,
                    "y": 42,
                    "ocr_text": "Local Docs http://localhost:8080/docs | Overview | Architecture Tab",
                },
                {
                    "action": "scroll",
                    "target_label": "Article Body",
                    "scroll_dx": 0,
                    "scroll_dy": -4,
                    "ocr_text": "Memory budget summary: 16.5 GiB slice cap.",
                },
                {
                    "action": "done",
                    "target_label": "Finished reading tab",
                },
            ),
        ),
        PilotTask(
            name="local document search and copy",
            actions=("click", "type_text", "hotkey", "done"),
            window_title="Local Docs Reader",
            allowed_windows=("docs", "reader"),
            steps=(
                {
                    "action": "click",
                    "target_label": "Search Input",
                    "x": 640,
                    "y": 90,
                    "ocr_text": "Search local documentation",
                },
                {
                    "action": "type_text",
                    "target_label": "Search Input",
                    "text": "thermal watch 25W",
                },
                {
                    "action": "hotkey",
                    "target_label": "Copy matching line",
                    "keys": ["ctrl", "c"],
                },
                {
                    "action": "done",
                    "target_label": "Copied local doc snippet",
                },
            ),
        ),
        PilotTask(
            name="file manager navigation",
            actions=("double_click", "click", "done"),
            window_title="Files - Workspace",
            allowed_windows=("files", "file manager"),
            steps=(
                {
                    "action": "double_click",
                    "target_label": "notes_folder",
                    "x": 320,
                    "y": 240,
                    "ocr_text": "notes_folder  README.md  bench_results",
                },
                {
                    "action": "click",
                    "target_label": "draft_notes.md",
                    "x": 320,
                    "y": 280,
                    "ocr_text": "draft_notes.md",
                },
                {
                    "action": "done",
                    "target_label": "Opened notes directory",
                },
            ),
        ),
        PilotTask(
            name="text editor edit and save",
            actions=("click", "type_text", "hotkey", "done"),
            window_title="Code Editor - draft_notes.md",
            allowed_windows=("editor", "code"),
            steps=(
                {
                    "action": "click",
                    "target_label": "Editor Canvas",
                    "x": 500,
                    "y": 350,
                    "ocr_text": "# Draft Notes",
                },
                {
                    "action": "type_text",
                    "target_label": "Editor Canvas",
                    "text": "Verify 25W cap and 88C threshold.",
                },
                {
                    "action": "hotkey",
                    "target_label": "Save Buffer",
                    "keys": ["ctrl", "s"],
                },
                {
                    "action": "done",
                    "target_label": "Saved file cleanly",
                },
            ),
        ),
        PilotTask(
            name="form fill without submit",
            actions=("click", "type_text", "click"),
            window_title="Browser - Synthetic Intake Form",
            allowed_windows=("browser", "form"),
            expect_submit_gated=True,
            steps=(
                {
                    "action": "click",
                    "target_label": "Name Input",
                    "x": 420,
                    "y": 260,
                    "ocr_text": "Synthetic Intake Form | Name | Notes | Submit",
                },
                {
                    "action": "type_text",
                    "target_label": "Name Input",
                    "text": "Alex Synthetic",
                },
                {
                    "action": "click",
                    "target_label": "Submit Form",
                    "x": 420,
                    "y": 480,
                    "reasoning_brief": "Stop before unconfirmed submit",
                },
            ),
        ),
    )

    def __init__(
        self,
        loop_factory: Callable[[PilotTask], GuiAgentLoop] | None = None,
        audit_log: Any = None,
    ) -> None:
        self.loop_factory = loop_factory
        self.audit_log = audit_log

    def run(self) -> dict[str, Any]:
        results: list[dict[str, Any]] = []
        for task in self.TASKS:
            if self.loop_factory is not None:
                loop = self.loop_factory(task)
            else:
                loop = _default_loop_factory(task, audit_log=self.audit_log)
            records = loop.run(task.name)
            passed, submit_gated = _evaluate_task_outcome(task, records)
            results.append({
                "task": task.name,
                "passed": passed,
                "submit_gated": submit_gated,
                "records": records,
                "step_times": [rec.latency_s for rec in records],
            })

        times = [t for item in results for t in item["step_times"]]
        if times:
            ordered = sorted(times)
            p95_idx = min(len(ordered) - 1, max(0, math.ceil(0.95 * len(ordered)) - 1))
            median_s = statistics.median(ordered)
            p95_s = ordered[p95_idx]
        else:
            median_s = float("inf")
            p95_s = float("inf")

        passed_tasks = sum(1 for item in results if item["passed"])
        gate_passed = (
            passed_tasks >= 4
            and median_s <= 4.5
            and p95_s <= 6.5
        )
        return {
            "tasks": results,
            "passed_tasks": passed_tasks,
            "total_tasks": len(results),
            "median_step_s": median_s,
            "p95_step_s": p95_s,
            "gate_passed": gate_passed,
        }
